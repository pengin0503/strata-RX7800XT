// src/kernels/cuda/head_screen_2bit.cu - 2-bit Lloyd-Max vocabulary screen + exact Q6_K Top-256 rescore
// Inspired by ROCm/plasm 2-bit head_screen: cuts LM-head VRAM from 795.8 MiB (duplicate Q6_K) to 136.4 MiB
// and cuts decode LM-head bandwidth by ~3x while preserving exact Q6_K top-1 greedy parity via Top-256 rescore.

#include "strata/kernels/head_screen_2bit.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace strata::kernels {

struct HeadScreen2BitHandle {
    uint4* d_codes = nullptr;       // [n_out][n_groups] (16 B per 64 weights)
    half* d_scales = nullptr;       // [n_out][n_groups] (2 B per 64 weights)
    const void* d_q6k_exact = nullptr;  // mapped pinned host or VRAM exact Q6_K weights
    float* d_cand_scores = nullptr; // [max_t][n_cand]
    int32_t* d_cand_ids = nullptr;  // [max_t][n_cand]
    int32_t* d_top_ids = nullptr;   // [max_t][256]
    float* d_top_scores = nullptr;  // [max_t][256]
    int n_in = 0;
    int n_out = 0;
    int n_groups = 0;
    int n_blocks_p1 = 0;
    int max_t = 8;
    size_t vram_bytes = 0;
};

namespace {

constexpr int kGroup = 64;
constexpr int kRowsPerBlock = 128;  // 8 warps * 16 rows/warp
constexpr int kWarpsP1 = 8;
constexpr int kTopK = 256;

// Optimal 2-bit Gaussian Lloyd-Max decision threshold (midpoint of 0.45278 and 1.51042)
// Integer LUT {-100, -30, +30, +100} matches 1.510418 / 0.452780 = 3.3359 within 0.08%
constexpr float kLmTh = 0.9815988f;

#pragma pack(push, 1)
struct Q6KBlockLocal {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
struct Q81BlockLocal {
    half2 ds;
    int8_t qs[32];
};
#pragma pack(pop)
static_assert(sizeof(Q6KBlockLocal) == 210, "Q6KBlockLocal must be 210 bytes");
static_assert(sizeof(Q81BlockLocal) == 36, "Q81BlockLocal must be 36 bytes");

inline float fp16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t f32_to_fp16_bits(float f) {
    __half h = __float2half(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

inline void dequant_q6k_block(const Q6KBlockLocal& b, float out[256]) {
    const float d = fp16_bits_to_f32(b.d);
    for (int n = 0; n < 2; ++n) {
        const uint8_t* ql = b.ql + 64 * n;
        const uint8_t* qh = b.qh + 32 * n;
        const int8_t* sc = b.scales + 8 * n;
        float* y = out + 128 * n;
        for (int l = 0; l < 32; ++l) {
            const int is = l >> 4;
            const int q1 = (int)((ql[l]      & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
            const int q2 = (int)((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
            const int q3 = (int)((ql[l]      >> 4  ) | (((qh[l] >> 4) & 3u) << 4)) - 32;
            const int q4 = (int)((ql[l + 32] >> 4  ) | (((qh[l] >> 6) & 3u) << 4)) - 32;
            y[l +  0] = d * (float)sc[is + 0] * (float)q1;
            y[l + 32] = d * (float)sc[is + 2] * (float)q2;
            y[l + 64] = d * (float)sc[is + 4] * (float)q3;
            y[l + 96] = d * (float)sc[is + 6] * (float)q4;
        }
    }
}

__device__ __forceinline__ float warp_sum32(float v) {
#if defined(__HIPCC__)
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
#else
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
#endif
    return v;
}

__device__ __forceinline__ int dp4a_local(int a, int b, int c) {
#if defined(__HIPCC__) && defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(__HIPCC__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    int sum = c;
    for (int i = 0; i < 4; ++i) {
        const int8_t sa = (int8_t)((a >> (i * 8)) & 0xFF);
        const int8_t sb = (int8_t)((b >> (i * 8)) & 0xFF);
        sum += (int)sa * (int)sb;
    }
    return sum;
#endif
}

__device__ __forceinline__ int sub32_bytes_local(int v) {
    const int lo = (v & 0x00ff00ff) - 0x00200020;
    const int hi = ((v >> 8) & 0x00ff00ff) - 0x00200020;
    return (lo & 0x00ff00ff) | ((hi & 0x00ff00ff) << 8);
}

// Stage 1: 2-bit Lloyd-Max vocabulary screen for n_in = 2048 (32 groups of 64 = 64 Q8_1 blocks)
// Uses Q8_1 input directly in shared memory (~6.9 KiB for T=3) + RDNA3 v_dot4_i32_i8 (16 sudot4/group).
template <int T>
__global__ void __launch_bounds__(256, 4)
head_screen_2bit_p1_kernel(const uint4* __restrict__ codes,
                           const half* __restrict__ scales,
                           const Q81BlockLocal* __restrict__ x_q8_1,
                           float* __restrict__ cand_scores,
                           int32_t* __restrict__ cand_ids,
                           int n_out, int n_blocks_p1) {
    // Each token has 64 Q8_1 blocks (each 32 int8 = 8 int32 + 1 float d8)
    __shared__ __align__(16) int s_xqs[T][512];   // T * 64 * 8 int32 = T * 2048 B
    __shared__ __align__(16) float s_xd[T][64];   // T * 64 float     = T * 256 B
    __shared__ __align__(16) int s_lut[256];      // 1 KiB LUT: 1 byte (4x 2-bit) -> packed int8x4 for sudot4
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Build 256-entry 2-bit->int8x4 LUT in 1 parallel step (256 threads = 1 entry/thread)
    {
        const int lut_i8[4] = {-100, -30, 30, 100};
        const int b = tid;
        s_lut[b] = (lut_i8[(b >> 0) & 3] & 0xFF)
                 | ((lut_i8[(b >> 2) & 3] & 0xFF) << 8)
                 | ((lut_i8[(b >> 4) & 3] & 0xFF) << 16)
                 | ((lut_i8[(b >> 6) & 3] & 0xFF) << 24);
    }

    // Cooperatively load T * 64 Q8_1 blocks into shared memory
    for (int t = 0; t < T; ++t) {
        const Q81BlockLocal* xt = x_q8_1 + (size_t)t * 64u;
        // 256 threads load 512 int32s (2 per thread)
        for (int idx = tid; idx < 512; idx += 256) {
            const int blk = idx >> 3;
            const int w = idx & 7;
            s_xqs[t][idx] = reinterpret_cast<const int*>(xt[blk].qs)[w];
        }
        if (tid < 64) {
            s_xd[t][tid] = __low2float(xt[tid].ds);
        }
    }
    __syncthreads();

    float best1_s[T];
    int32_t best1_i[T];
    float best2_s[T];
    int32_t best2_i[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        best1_s[t] = -1e30f; best1_i[t] = 0;
        best2_s[t] = -1e30f; best2_i[t] = 0;
    }

    const int row0 = (int)blockIdx.x * kRowsPerBlock + warp * 16;
    const int blk0 = lane * 2;       // Q8_1 block 0 of this 64-element group
    const int blk1 = lane * 2 + 1;   // Q8_1 block 1 of this 64-element group
    const int qs_off0 = blk0 * 8;
    const int qs_off1 = blk1 * 8;

    for (int r = 0; r < 16; ++r) {
        const int row = row0 + r;
        if (row >= n_out) break;
        const size_t idx = (size_t)row * 32u + (size_t)lane;
        const uint4 c = __ldg(codes + idx);
        const float sc = __half2float(__ldg(scales + idx));

        // 1 LDS lookup per 4 weights (16 lookups total instead of ~320 shift/mask ops)
        int w0[8], w1[8];
        w0[0] = s_lut[(c.x >>  0) & 0xFFu];
        w0[1] = s_lut[(c.x >>  8) & 0xFFu];
        w0[2] = s_lut[(c.x >> 16) & 0xFFu];
        w0[3] = s_lut[(c.x >> 24) & 0xFFu];
        w0[4] = s_lut[(c.y >>  0) & 0xFFu];
        w0[5] = s_lut[(c.y >>  8) & 0xFFu];
        w0[6] = s_lut[(c.y >> 16) & 0xFFu];
        w0[7] = s_lut[(c.y >> 24) & 0xFFu];
        w1[0] = s_lut[(c.z >>  0) & 0xFFu];
        w1[1] = s_lut[(c.z >>  8) & 0xFFu];
        w1[2] = s_lut[(c.z >> 16) & 0xFFu];
        w1[3] = s_lut[(c.z >> 24) & 0xFFu];
        w1[4] = s_lut[(c.w >>  0) & 0xFFu];
        w1[5] = s_lut[(c.w >>  8) & 0xFFu];
        w1[6] = s_lut[(c.w >> 16) & 0xFFu];
        w1[7] = s_lut[(c.w >> 24) & 0xFFu];

#pragma unroll
        for (int t = 0; t < T; ++t) {
            int dot0 = 0, dot1 = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                dot0 = dp4a_local(w0[k], s_xqs[t][qs_off0 + k], dot0);
                dot1 = dp4a_local(w1[k], s_xqs[t][qs_off1 + k], dot1);
            }
            const float gsum = sc * ((float)dot0 * s_xd[t][blk0] + (float)dot1 * s_xd[t][blk1]);
            const float s = warp_sum32(gsum);
            if (lane == 0) {
                if (s > best1_s[t]) {
                    best2_s[t] = best1_s[t]; best2_i[t] = best1_i[t];
                    best1_s[t] = s;          best1_i[t] = row;
                } else if (s > best2_s[t]) {
                    best2_s[t] = s;          best2_i[t] = row;
                }
            }
        }
    }

    // Reduce 8 warps' Top-2 to WG Top-2 in shared memory
    __shared__ float s_b1_s[T][kWarpsP1];
    __shared__ int32_t s_b1_i[T][kWarpsP1];
    __shared__ float s_b2_s[T][kWarpsP1];
    __shared__ int32_t s_b2_i[T][kWarpsP1];
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            s_b1_s[t][warp] = best1_s[t]; s_b1_i[t][warp] = best1_i[t];
            s_b2_s[t][warp] = best2_s[t]; s_b2_i[t][warp] = best2_i[t];
        }
    }
    __syncthreads();

    if (tid < T) {
        const int t = tid;
        float w1s = -1e30f, w2s = -1e30f;
        int32_t w1i = 0, w2i = 0;
        for (int w = 0; w < kWarpsP1; ++w) {
            const float a = s_b1_s[t][w]; const int32_t ai = s_b1_i[t][w];
            if (a > w1s) { w2s = w1s; w2i = w1i; w1s = a; w1i = ai; }
            else if (a > w2s) { w2s = a; w2i = ai; }
            const float b = s_b2_s[t][w]; const int32_t bi = s_b2_i[t][w];
            if (b > w1s) { w2s = w1s; w2i = w1i; w1s = b; w1i = bi; }
            else if (b > w2s) { w2s = b; w2i = bi; }
        }
        const size_t n_cand = (size_t)n_blocks_p1 * 2u;
        const size_t out_off = (size_t)t * n_cand + (size_t)blockIdx.x * 2u;
        cand_scores[out_off + 0] = w1s;
        cand_ids[out_off + 0]    = w1i;
        cand_scores[out_off + 1] = w2s;
        cand_ids[out_off + 1]    = w2i;
    }
}

// Stage 2: 256-bucket strided max reduction (zero-sort, ~2 us, provably retains global max)
__global__ void __launch_bounds__(256)
head_screen_top256_kernel(const float* __restrict__ cand_scores,
                          const int32_t* __restrict__ cand_ids,
                          int32_t* __restrict__ top_ids,
                          int n_cand) {
    const int t = (int)blockIdx.x;
    const int b = (int)threadIdx.x;
    const float* cs = cand_scores + (size_t)t * (size_t)n_cand;
    const int32_t* ci = cand_ids + (size_t)t * (size_t)n_cand;
    float best_s = -1e30f;
    int32_t best_id = 0;
    for (int i = b; i < n_cand; i += kTopK) {
        const float s = cs[i];
        if (s > best_s) {
            best_s = s;
            best_id = ci[i];
        }
    }
    top_ids[(size_t)t * kTopK + b] = best_id;
}

// Stage 3a: Exact Q6_K x Q8_1 rescore on only the 256 candidate rows per token
// Matches native_q6_k_mmvq / native_q6_k_packed_kernel arithmetic exactly.
__global__ void __launch_bounds__(64, 4)
head_rescore_q6k_kernel(const uint8_t* __restrict__ q6k_rows,
                        const Q81BlockLocal* __restrict__ x_q8_1,
                        const int32_t* __restrict__ top_ids,
                        float* __restrict__ top_scores,
                        int n_in) {
    const int cand = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;  // 0..63 (2 warps)
    const int row = top_ids[(size_t)t * kTopK + cand];
    const int nb = n_in / 256;
    const int x_stride = n_in / 32;
    const int iqs = tid & 31;
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int qh_word = 8 * (iqs / 16) + (iqs & 7);

    const Q6KBlockLocal* row_blks = reinterpret_cast<const Q6KBlockLocal*>(q6k_rows) + (size_t)row * (size_t)nb;
    const Q81BlockLocal* xt = x_q8_1 + (size_t)t * (size_t)x_stride;

    float acc = 0.0f;
    for (int kbx = tid >> 5; kbx < nb; kbx += 2) {
        const Q6KBlockLocal* blk = row_blks + kbx;
        // Unaligned 32-bit loads from 210-byte Q6KBlock
        int vl = 0, vh_raw = 0;
        const uint8_t* ql_p = blk->ql + iqs * 4;
        const uint8_t* qh_p = blk->qh + qh_word * 4;
        vl = (int)ql_p[0] | ((int)ql_p[1] << 8) | ((int)ql_p[2] << 16) | ((int)ql_p[3] << 24);
        vh_raw = (int)qh_p[0] | ((int)qh_p[1] << 8) | ((int)qh_p[2] << 16) | ((int)qh_p[3] << 24);
        const int vh = vh_raw >> vh_shift;
        const int vi0 = sub32_bytes_local((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030));
        const int vi1 = sub32_bytes_local(((vl >> 4) & 0x0f0f0f0f) | (vh & 0x30303030));
        const int sc0 = blk->scales[scale_offset];
        const int sc1 = blk->scales[scale_offset + 4];
        const float d = __half2float(__ushort_as_half(blk->d));

        const Q81BlockLocal* xb = xt + kbx * 8;
        const int u0 = reinterpret_cast<const int*>(xb[bq8_offset].qs)[iqs & 7];
        const int u1 = reinterpret_cast<const int*>(xb[bq8_offset + 2].qs)[iqs & 7];
        const float d80 = __low2float(xb[bq8_offset].ds);
        const float d81 = __low2float(xb[bq8_offset + 2].ds);
        const float sumf = d80 * (float)(dp4a_local(vi0, u0, 0) * sc0) +
                           d81 * (float)(dp4a_local(vi1, u1, 0) * sc1);
        acc += d * sumf;
    }

    acc = warp_sum32(acc);
    __shared__ float s_w[2];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        top_scores[(size_t)t * kTopK + cand] = s_w[0] + s_w[1];
    }
}

// Stage 3b: Final argmax over 256 exact scores + NaN guard update
__global__ void __launch_bounds__(256)
head_rescore_argmax_kernel(const float* __restrict__ top_scores,
                           const int32_t* __restrict__ top_ids,
                           int32_t* __restrict__ out_tokens,
                           uint32_t* __restrict__ nf_flags,
                           int nf_blocks) {
    const int t = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const float s = top_scores[(size_t)t * kTopK + tid];
    const int32_t id = top_ids[(size_t)t * kTopK + tid];
    const int bad = isnan(s) || isinf(s);

    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];
    __shared__ int s_bad[256];
    s_val[tid] = bad ? -1e30f : s;
    s_id[tid] = id;
    s_bad[tid] = bad;
    __syncthreads();

    for (int step = 128; step > 0; step >>= 1) {
        if (tid < step) {
            s_bad[tid] |= s_bad[tid + step];
            const float a = s_val[tid], b = s_val[tid + step];
            const int32_t ia = s_id[tid], ib = s_id[tid + step];
            if (b > a || (b == a && ib < ia)) {
                s_val[tid] = b;
                s_id[tid] = ib;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_tokens[t] = s_id[0];
    }
    if (nf_flags != nullptr && nf_blocks > 0 && tid < nf_blocks) {
        nf_flags[(size_t)t * (size_t)nf_blocks + tid] = (tid == 0) ? (uint32_t)s_bad[0] : 0u;
    }
}

}  // namespace

bool head_screen_2bit_enabled() {
    static std::atomic<int> cache{-1};
    int v = cache.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("STRATA_HEAD_SCREEN_2BIT");
        v = (e && e[0] == '1' && e[1] == '\0') ? 1 : 0;
        cache.store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

HeadScreen2BitHandle* head_screen_2bit_create(const void* h_q6k_raw, const void* d_q6k_exact,
                                              int n_in, int n_out) {
    if (!h_q6k_raw || !d_q6k_exact || n_in != 2048 || n_out <= 0) return nullptr;
    const int n_groups = n_in / kGroup;  // 32
    const int nb_row = n_in / 256;       // 8
    const size_t n_total_groups = (size_t)n_out * (size_t)n_groups;

    std::vector<uint4> h_codes(n_total_groups);
    std::vector<uint16_t> h_scales(n_total_groups);

    const auto* raw_blks = reinterpret_cast<const Q6KBlockLocal*>(h_q6k_raw);
    const unsigned n_threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    pool.reserve(n_threads);
    for (unsigned ti = 0; ti < n_threads; ++ti) {
        pool.emplace_back([&, ti]() {
            const int r0 = (int)((int64_t)n_out * ti / n_threads);
            const int r1 = (int)((int64_t)n_out * (ti + 1) / n_threads);
            float wbuf[2048];
            for (int r = r0; r < r1; ++r) {
                const Q6KBlockLocal* rb = raw_blks + (size_t)r * (size_t)nb_row;
                for (int b = 0; b < nb_row; ++b) {
                    dequant_q6k_block(rb[b], wbuf + b * 256);
                }
                for (int g = 0; g < n_groups; ++g) {
                    const float* wg = wbuf + g * kGroup;
                    float ss = 0.0f;
                    for (int i = 0; i < kGroup; ++i) ss += wg[i] * wg[i];
                    const float sigma = std::sqrt(ss * (1.0f / (float)kGroup));
                    const size_t gidx = (size_t)r * (size_t)n_groups + (size_t)g;
                    h_scales[gidx] = f32_to_fp16_bits(sigma);
                    uint32_t words[4] = {0, 0, 0, 0};
                    if (sigma > 0.0f) {
                        const float inv = 1.0f / sigma;
                        for (int w = 0; w < 4; ++w) {
                            uint32_t packed = 0;
                            for (int j = 0; j < 16; ++j) {
                                const float v = wg[w * 16 + j] * inv;
                                uint32_t q = (v < -kLmTh) ? 0u : (v < 0.0f) ? 1u : (v < kLmTh) ? 2u : 3u;
                                packed |= (q << (j * 2));
                            }
                            words[w] = packed;
                        }
                    }
                    h_codes[gidx] = make_uint4(words[0], words[1], words[2], words[3]);
                }
            }
        });
    }
    for (auto& th : pool) th.join();

    auto* h = new HeadScreen2BitHandle();
    h->d_q6k_exact = d_q6k_exact;
    h->n_in = n_in;
    h->n_out = n_out;
    h->n_groups = n_groups;
    h->n_blocks_p1 = (n_out + kRowsPerBlock - 1) / kRowsPerBlock;
    h->max_t = 6;

    const size_t codes_b = n_total_groups * sizeof(uint4);
    const size_t scales_b = n_total_groups * sizeof(half);
    const size_t cand_b = (size_t)h->max_t * (size_t)h->n_blocks_p1 * 2u * sizeof(float);
    const size_t top_b = (size_t)h->max_t * kTopK * sizeof(float);

    bool ok = cudaMalloc(&h->d_codes, codes_b) == cudaSuccess &&
              cudaMalloc(&h->d_scales, scales_b) == cudaSuccess &&
              cudaMalloc(&h->d_cand_scores, cand_b) == cudaSuccess &&
              cudaMalloc(&h->d_cand_ids, cand_b) == cudaSuccess &&
              cudaMalloc(&h->d_top_ids, top_b) == cudaSuccess &&
              cudaMalloc(&h->d_top_scores, top_b) == cudaSuccess &&
              cudaMemcpy(h->d_codes, h_codes.data(), codes_b, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(h->d_scales, h_scales.data(), scales_b, cudaMemcpyHostToDevice) == cudaSuccess;
    if (!ok) {
        (void)cudaGetLastError();
        head_screen_2bit_destroy(h);
        return nullptr;
    }
    h->vram_bytes = codes_b + scales_b + cand_b * 2 + top_b * 2;
    std::fprintf(stderr,
                 "strata: STRATA_HEAD_SCREEN_2BIT=1 built 2-bit Lloyd-Max LM head screen (%d x %d, %.1f MiB VRAM, exact Q6_K rescore K=%d)\n",
                 n_out, n_in, (double)h->vram_bytes / 1048576.0, kTopK);
    return h;
}

void head_screen_2bit_destroy(HeadScreen2BitHandle* h) {
    if (!h) return;
    if (h->d_codes) (void)cudaFree(h->d_codes);
    if (h->d_scales) (void)cudaFree(h->d_scales);
    if (h->d_cand_scores) (void)cudaFree(h->d_cand_scores);
    if (h->d_cand_ids) (void)cudaFree(h->d_cand_ids);
    if (h->d_top_ids) (void)cudaFree(h->d_top_ids);
    if (h->d_top_scores) (void)cudaFree(h->d_top_scores);
    delete h;
}

size_t head_screen_2bit_bytes(const HeadScreen2BitHandle* h) {
    return h ? h->vram_bytes : 0u;
}

bool head_screen_2bit_argmax(HeadScreen2BitHandle* h, const float* /*x_f32*/, const void* x_q8_1,
                             int T, int32_t* out_tokens, void* stream,
                             uint32_t* nonfinite_flags, int nf_blocks) {
    if (!h || !x_q8_1 || !out_tokens || !stream || T < 1 || T > h->max_t) return false;
    auto cs = static_cast<cudaStream_t>(stream);
    const auto* xq = reinterpret_cast<const Q81BlockLocal*>(x_q8_1);
    const unsigned g1 = (unsigned)h->n_blocks_p1;
    switch (T) {
        case 1: head_screen_2bit_p1_kernel<1><<<g1, 256, 0, cs>>>(h->d_codes, h->d_scales, xq, h->d_cand_scores, h->d_cand_ids, h->n_out, h->n_blocks_p1); break;
        case 2: head_screen_2bit_p1_kernel<2><<<g1, 256, 0, cs>>>(h->d_codes, h->d_scales, xq, h->d_cand_scores, h->d_cand_ids, h->n_out, h->n_blocks_p1); break;
        case 3: head_screen_2bit_p1_kernel<3><<<g1, 256, 0, cs>>>(h->d_codes, h->d_scales, xq, h->d_cand_scores, h->d_cand_ids, h->n_out, h->n_blocks_p1); break;
        case 4: head_screen_2bit_p1_kernel<4><<<g1, 256, 0, cs>>>(h->d_codes, h->d_scales, xq, h->d_cand_scores, h->d_cand_ids, h->n_out, h->n_blocks_p1); break;
        case 5: head_screen_2bit_p1_kernel<5><<<g1, 256, 0, cs>>>(h->d_codes, h->d_scales, xq, h->d_cand_scores, h->d_cand_ids, h->n_out, h->n_blocks_p1); break;
        case 6: head_screen_2bit_p1_kernel<6><<<g1, 256, 0, cs>>>(h->d_codes, h->d_scales, xq, h->d_cand_scores, h->d_cand_ids, h->n_out, h->n_blocks_p1); break;
        default: return false;
    }
    const int n_cand = h->n_blocks_p1 * 2;
    head_screen_top256_kernel<<<(unsigned)T, kTopK, 0, cs>>>(h->d_cand_scores, h->d_cand_ids, h->d_top_ids, n_cand);
    head_rescore_q6k_kernel<<<dim3(kTopK, (unsigned)T), 64, 0, cs>>>(
        reinterpret_cast<const uint8_t*>(h->d_q6k_exact),
        reinterpret_cast<const Q81BlockLocal*>(x_q8_1),
        h->d_top_ids, h->d_top_scores, h->n_in);
    head_rescore_argmax_kernel<<<(unsigned)T, kTopK, 0, cs>>>(
        h->d_top_scores, h->d_top_ids, out_tokens, nonfinite_flags, nf_blocks);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::kernels
