// src/kernels/cuda/head_screen_2bit.cu - 2-bit Lloyd-Max vocabulary screen + Q6_K candidate rescore
// Inspired by ROCm/plasm 2-bit head_screen: cuts LM-head VRAM from 795.8 MiB (duplicate Q6_K) to 136.4 MiB
// The screen is approximate: a true full-Q6_K winner can be absent from its bucket shortlist.

#if defined(__HIP_PLATFORM_AMD__)
#include "../../spec/swift_df2_overlap_w3_gfx1101.hpp"
#endif
#include "strata/kernels/head_screen_2bit.hpp"
#include "strata/kernels/head_screen_math.hpp"
#include "head_screen_parity.hpp"
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
#include "../../q4lite/swift_w7_q4lite_callsite_bridge_gfx1101.hpp"
#endif
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/hip_wave32_primitives.cuh"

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
    uint4* d_codes = nullptr;       // [n_out][n_groups] (16 B per 64 weights, byte-striped 2-bit)
    half* d_scales = nullptr;       // [n_out][n_groups] (2 B per 64 weights)
    const void* d_q6k_exact = nullptr;  // mapped pinned host or VRAM exact Q6_K weights
    const int32_t* d_vocab_map = nullptr;  // optional [n_out] local-row -> full-vocab token id (non-owning)
    float* d_cand_scores = nullptr; // [max_t][n_cand]
    int32_t* d_cand_ids = nullptr;  // [max_t][n_cand]
    int32_t* d_top_ids = nullptr;   // [max_t][top_k]
    float* d_top_scores = nullptr;  // [max_t][top_k]
    int n_in = 0;
    int n_out = 0;
    int n_groups = 0;
    int n_blocks_p1 = 0;
    int top_k = 256;
    int max_t = 8;
    bool owns_weights = true;
    bool wave_rescore = false;
    bool wave_pick = false;
    bool cache_x = false;
    int swift_route = 0;
    size_t vram_bytes = 0;
};

namespace {

constexpr int kGroup = 64;
constexpr int kRowsPerWarp = 32;
constexpr int kWarpsP1 = 8;
constexpr int kRowsPerBlock = kWarpsP1 * kRowsPerWarp;  // 256 rows/block -> 970 blocks
constexpr int kCandsPerBlock = 4;                       // Top-4 per block (3880 candidates total)
constexpr int kBuckets = 256;

// Optimal 2-bit symmetric uniform Gaussian threshold for levels {-3, -1, +1, +3} (2*q - 3, q in {0,1,2,3}):
// Eliminates LDS LUT & bank conflicts entirely: unpack is 1 shift + 1 AND -> direct dp4a/sudot4.
constexpr float kLmTh = 0.9957f;

inline int head_screen_topk_config() {
    static std::atomic<int> cache{-1};
    int v = cache.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("STRATA_HEAD_SCREEN_TOPK");
        long parsed = 0;
        if (e != nullptr && e[0] != '\0') {
            char* end = nullptr;
            const long val = std::strtol(e, &end, 10);
            if (end != e) parsed = val;
        }
        v = (parsed >= 512L) ? 512 : 256;
        cache.store(v, std::memory_order_relaxed);
    }
    return v;
}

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
    // Bit-exact descending butterfly (16 -> 8 -> 4 -> 2 -> 1): v_permlanex16_b32 + safe GFX11/12 DPP
    // (old=0, bound_ctrl=true) on Wave32, eliminating 5 ds_bpermute_b32 LDS round-trips per row.
    return ::strata::core::wave32_reduce_sum_f32(v);
}

__device__ __forceinline__ int hs_dpp_sum_i32_8(int v) {
#if STRATA_HIP_DEVICE_WAVE32 && (STRATA_HIP_DEVICE_GFX11 || STRATA_HIP_DEVICE_GFX12)
    v += __builtin_amdgcn_update_dpp(0, v, 0x164, 0xF, 0xF, true);
    v += __builtin_amdgcn_update_dpp(0, v, 0x162, 0xF, 0xF, true);
    v += __builtin_amdgcn_update_dpp(0, v, 0x161, 0xF, 0xF, true);
#elif defined(__HIPCC__)
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
#else
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
#endif
    return v;
}

__device__ __forceinline__ int dp4a_local(int a, int b, int c) {
#if defined(__HIPCC__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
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

typedef uint32_t hs_u32x4 __attribute__((ext_vector_type(4)));

// RDNA3 (gfx1101 / 64 MiB MALL): 2-bit vocabulary screen (~136.7 MiB) exceeds MALL;
// nontemporal streaming loads prevent evicting hot KV/GDN state from MALL.
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1200__) || defined(__gfx1201__))
__device__ __forceinline__ uint4 hs_ntload_u4(const uint4* p) {
    const hs_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const hs_u32x4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ uint16_t hs_ntload_u16(const uint16_t* p) {
    return __builtin_nontemporal_load(p);
}
#elif defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
__device__ __forceinline__ uint4 hs_ntload_u4(const uint4* p) { return *p; }
__device__ __forceinline__ uint16_t hs_ntload_u16(const uint16_t* p) { return *p; }
#else
__device__ __forceinline__ uint4 hs_ntload_u4(const uint4* p) { return __ldg(p); }
__device__ __forceinline__ uint16_t hs_ntload_u16(const uint16_t* p) { return __ldg(p); }
#endif

// Stage 1: Zero-LUT, zero-bank-conflict 2-bit vocabulary screen for n_in = 2048 (32 groups of 64 = 64 Q8_1 blocks).
// Weights are byte-striped 2-bit codes q in {0,1,2,3} representing symmetric levels (2*q - 3) in {-3,-1,+1,+3}.
// Dot product per 32-elem block: d8 * (2 * sum(q_i * x_i) - 3 * sum(x_i)), using RDNA3 v_dot4_i32_i8 directly.
// For T <= 2, x_q8_1 lives entirely in lane registers (0 LDS reads in row loop).
// For T >= 3 (e.g. DFlash2 B=8), x_q8_1 lives in bank-conflict-free transposed LDS s_xqs[T][16][32].
// CacheX retains the bias-pass fragments across all 32 rows without
// changing the cooperative global loads. More live VGPRs can cost occupancy.
template <int T, bool CacheX = false, bool Coop = false>
__global__ void __launch_bounds__(256, (T <= 3 ? 4 : 2))
head_screen_2bit_p1_kernel(const uint4* __restrict__ codes,
                           const half* __restrict__ scales,
                           const Q81BlockLocal* __restrict__ x_q8_1,
                           float* __restrict__ cand_scores,
                           int32_t* __restrict__ cand_ids,
                           int n_out, int n_blocks_p1) {
    constexpr bool kRegX = (T <= 2);
    constexpr bool keep = kRegX || CacheX;
    __shared__ __align__(16) int s_xqs[kRegX ? 1 : T][kRegX ? 1 : 16][kRegX ? 1 : 32];
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int rx0[keep ? T : 1][8];
    int rx1[keep ? T : 1][8];
    float d0_2[T];
    float d1_2[T];
    float bias[T];

    const int blk0 = lane * 2;

    if constexpr (kRegX) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const Q81BlockLocal* xt0 = x_q8_1 + (size_t)t * 64u + blk0;
            const Q81BlockLocal* xt1 = xt0 + 1;
            const int* q0p = reinterpret_cast<const int*>(xt0->qs);
            const int* q1p = reinterpret_cast<const int*>(xt1->qs);
            int sx0 = 0, sx1 = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int v0 = __ldg(q0p + k);
                const int v1 = __ldg(q1p + k);
                rx0[t][k] = v0;
                rx1[t][k] = v1;
                sx0 = dp4a_local(0x01010101, v0, sx0);
                sx1 = dp4a_local(0x01010101, v1, sx1);
            }
            const float d0 = __low2float(__ldg(&xt0->ds));
            const float d1 = __low2float(__ldg(&xt1->ds));
            d0_2[t] = 2.0f * d0;
            d1_2[t] = 2.0f * d1;
            bias[t] = -3.0f * fmaf((float)sx0, d0, (float)sx1 * d1);
        }
#if defined(__HIP_PLATFORM_AMD__)
    } else if constexpr (Coop) {
        // One 8-lane team stages one pair of Q8 blocks, with a local,
        // integer-only reduction of each activation sum. Publish its bias
        // and both scales alongside the cache tile before the same barrier.
        static_assert(CacheX && T >= 3 && T <= 6);
        __shared__ __align__(16) float params[T][3][32];
        const int group = tid >> 3, word = lane & 7;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const auto* xt = x_q8_1 + t * 64 + group * 2;
            const int x0 = __ldg(reinterpret_cast<const int*>(xt[0].qs) + word);
            const int x1 = __ldg(reinterpret_cast<const int*>(xt[1].qs) + word);
            const int slot = head_screen::tile_lane(group, word);
            s_xqs[t][word][slot] = x0;
            s_xqs[t][word + 8][slot] = x1;
            int sx0 = dp4a_local(0x01010101, x0, 0);
            int sx1 = dp4a_local(0x01010101, x1, 0);
            sx0 = hs_dpp_sum_i32_8(sx0);
            sx1 = hs_dpp_sum_i32_8(sx1);
            if (word == 0) {
                const float d0 = __low2float(__ldg(&xt[0].ds));
                const float d1 = __low2float(__ldg(&xt[1].ds));
                params[t][0][group] = 2.0f * d0;
                params[t][1][group] = 2.0f * d1;
                params[t][2][group] = -3.0f * fmaf((float)sx0, d0, (float)sx1 * d1);
            }
        }
        STRATA_HIP_LDS_BARRIER();
#pragma unroll
        for (int t = 0; t < T; ++t) {
            d0_2[t] = params[t][0][lane];
            d1_2[t] = params[t][1][lane];
            bias[t] = params[t][2][lane];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int slot = head_screen::tile_lane(lane, k);
                rx0[t][k] = s_xqs[t][k][slot];
                rx1[t][k] = s_xqs[t][k + 8][slot];
            }
        }
#endif
    } else {
        // Transposed for conflict-free reads by lane.
        for (int t = 0; t < T; ++t) {
            const Q81BlockLocal* xt = x_q8_1 + (size_t)t * 64u;
            for (int idx = tid; idx < 512; idx += 256) {
                const int ln = idx >> 4;   // 0..31
                const int kk = idx & 15;   // 0..15 (0..7 = blk0, 8..15 = blk1)
                const int blk = ln * 2 + (kk >> 3);
                const int w = kk & 7;
                s_xqs[t][kk][ln] = __ldg(reinterpret_cast<const int*>(xt[blk].qs) + w);
            }
        }
        STRATA_HIP_LDS_BARRIER();
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const Q81BlockLocal* xt0 = x_q8_1 + (size_t)t * 64u + blk0;
            const Q81BlockLocal* xt1 = xt0 + 1;
            int sx0 = 0, sx1 = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int x0 = s_xqs[t][k][lane];
                const int x1 = s_xqs[t][k + 8][lane];
                if constexpr (CacheX) {
                    rx0[t][k] = x0;
                    rx1[t][k] = x1;
                }
                sx0 = dp4a_local(0x01010101, x0, sx0);
                sx1 = dp4a_local(0x01010101, x1, sx1);
            }
            const float d0 = __low2float(__ldg(&xt0->ds));
            const float d1 = __low2float(__ldg(&xt1->ds));
            d0_2[t] = 2.0f * d0;
            d1_2[t] = 2.0f * d1;
            bias[t] = -3.0f * fmaf((float)sx0, d0, (float)sx1 * d1);
        }
    }

    float best1_s[T];
    int32_t best1_i[T];
    float best2_s[T];
    int32_t best2_i[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        best1_s[t] = -1e30f; best1_i[t] = 0;
        best2_s[t] = -1e30f; best2_i[t] = 0;
    }

    const int row0 = (int)blockIdx.x * kRowsPerBlock + warp * kRowsPerWarp;
    const uint16_t* scales_u16 = reinterpret_cast<const uint16_t*>(scales);

    for (int r = 0; r < kRowsPerWarp; ++r) {
        const int row = row0 + r;
        if (row >= n_out) break;
        const size_t idx = (size_t)row * 32u + (size_t)lane;
        const uint4 c = hs_ntload_u4(codes + idx);
        const float sc = __half2float(__ushort_as_half(hs_ntload_u16(scales_u16 + idx)));

        // Half 0 (c.x, c.y -> 32 elems -> dot0[T]): decode 8 words once, reuse across all T tokens
        int dot0[T];
        {
            const int q0 = (int)( c.x        & 0x03030303u);
            const int q1 = (int)((c.x >> 2)  & 0x03030303u);
            const int q2 = (int)((c.x >> 4)  & 0x03030303u);
            const int q3 = (int)((c.x >> 6)  & 0x03030303u);
            const int q4 = (int)( c.y        & 0x03030303u);
            const int q5 = (int)((c.y >> 2)  & 0x03030303u);
            const int q6 = (int)((c.y >> 4)  & 0x03030303u);
            const int q7 = (int)((c.y >> 6)  & 0x03030303u);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                int d = 0;
                if constexpr (keep) {
                    d = dp4a_local(q0, rx0[t][0], d);
                    d = dp4a_local(q1, rx0[t][1], d);
                    d = dp4a_local(q2, rx0[t][2], d);
                    d = dp4a_local(q3, rx0[t][3], d);
                    d = dp4a_local(q4, rx0[t][4], d);
                    d = dp4a_local(q5, rx0[t][5], d);
                    d = dp4a_local(q6, rx0[t][6], d);
                    d = dp4a_local(q7, rx0[t][7], d);
                } else {
                    d = dp4a_local(q0, s_xqs[t][0][lane], d);
                    d = dp4a_local(q1, s_xqs[t][1][lane], d);
                    d = dp4a_local(q2, s_xqs[t][2][lane], d);
                    d = dp4a_local(q3, s_xqs[t][3][lane], d);
                    d = dp4a_local(q4, s_xqs[t][4][lane], d);
                    d = dp4a_local(q5, s_xqs[t][5][lane], d);
                    d = dp4a_local(q6, s_xqs[t][6][lane], d);
                    d = dp4a_local(q7, s_xqs[t][7][lane], d);
                }
                dot0[t] = d;
            }
        }
        // Half 1 (c.z, c.w -> 32 elems -> dot1) + reduction + Top-2 update (reuses q0..q7 VGPRs -> 0 scratch spill)
        {
            const int q0 = (int)( c.z        & 0x03030303u);
            const int q1 = (int)((c.z >> 2)  & 0x03030303u);
            const int q2 = (int)((c.z >> 4)  & 0x03030303u);
            const int q3 = (int)((c.z >> 6)  & 0x03030303u);
            const int q4 = (int)( c.w        & 0x03030303u);
            const int q5 = (int)((c.w >> 2)  & 0x03030303u);
            const int q6 = (int)((c.w >> 4)  & 0x03030303u);
            const int q7 = (int)((c.w >> 6)  & 0x03030303u);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                int dot1 = 0;
                if constexpr (keep) {
                    dot1 = dp4a_local(q0, rx1[t][0], dot1);
                    dot1 = dp4a_local(q1, rx1[t][1], dot1);
                    dot1 = dp4a_local(q2, rx1[t][2], dot1);
                    dot1 = dp4a_local(q3, rx1[t][3], dot1);
                    dot1 = dp4a_local(q4, rx1[t][4], dot1);
                    dot1 = dp4a_local(q5, rx1[t][5], dot1);
                    dot1 = dp4a_local(q6, rx1[t][6], dot1);
                    dot1 = dp4a_local(q7, rx1[t][7], dot1);
                } else {
                    dot1 = dp4a_local(q0, s_xqs[t][8][lane], dot1);
                    dot1 = dp4a_local(q1, s_xqs[t][9][lane], dot1);
                    dot1 = dp4a_local(q2, s_xqs[t][10][lane], dot1);
                    dot1 = dp4a_local(q3, s_xqs[t][11][lane], dot1);
                    dot1 = dp4a_local(q4, s_xqs[t][12][lane], dot1);
                    dot1 = dp4a_local(q5, s_xqs[t][13][lane], dot1);
                    dot1 = dp4a_local(q6, s_xqs[t][14][lane], dot1);
                    dot1 = dp4a_local(q7, s_xqs[t][15][lane], dot1);
                }
                const float gsum = sc * fmaf((float)dot0[t], d0_2[t], fmaf((float)dot1, d1_2[t], bias[t]));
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
    }

    // Reduce 8 warps' Top-2 (16 candidates) to WG Top-4 in shared memory
    __shared__ __align__(16) float s_b1_s[T][kWarpsP1];
    __shared__ __align__(16) int32_t s_b1_i[T][kWarpsP1];
    __shared__ __align__(16) float s_b2_s[T][kWarpsP1];
    __shared__ __align__(16) int32_t s_b2_i[T][kWarpsP1];
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            s_b1_s[t][warp] = best1_s[t]; s_b1_i[t][warp] = best1_i[t];
            s_b2_s[t][warp] = best2_s[t]; s_b2_i[t][warp] = best2_i[t];
        }
    }
    STRATA_HIP_LDS_BARRIER();

    if (tid < T) {
        const int t = tid;
        float top_s[kCandsPerBlock] = {-1e30f, -1e30f, -1e30f, -1e30f};
        int32_t top_i[kCandsPerBlock] = {0, 0, 0, 0};
        for (int w = 0; w < kWarpsP1; ++w) {
            head_screen::insert_four(top_s, top_i, s_b1_s[t][w], s_b1_i[t][w]);
            head_screen::insert_four(top_s, top_i, s_b2_s[t][w], s_b2_i[t][w]);
        }
        const size_t n_cand = (size_t)n_blocks_p1 * (size_t)kCandsPerBlock;
        const size_t out_off = (size_t)t * n_cand + (size_t)blockIdx.x * (size_t)kCandsPerBlock;
#pragma unroll
        for (int c = 0; c < kCandsPerBlock; ++c) {
            cand_scores[out_off + c] = top_s[c];
            cand_ids[out_off + c]    = top_i[c];
        }
    }
}

// Stage 2: 256-bucket strided Top-1 (K=256) or Top-2 (K=512) reduction (zero-sort, provably retains global max)
template <int PER_BUCKET>
__global__ void __launch_bounds__(256)
head_screen_topk_kernel(const float* __restrict__ cand_scores,
                        const int32_t* __restrict__ cand_ids,
                        int32_t* __restrict__ top_ids,
                        int n_cand, int top_k) {
    const int t = (int)blockIdx.x;
    const int b = (int)threadIdx.x;
    const float* cs = cand_scores + (size_t)t * (size_t)n_cand;
    const int32_t* ci = cand_ids + (size_t)t * (size_t)n_cand;
    float best1_s = -1e30f, best2_s = -1e30f;
    int32_t best1_id = 0, best2_id = 0;
    for (int i = b; i < n_cand; i += kBuckets) {
        const float s = cs[i];
        const int32_t id = ci[i];
        if (s > best1_s) {
            best2_s = best1_s; best2_id = best1_id;
            best1_s = s;       best1_id = id;
        } else if constexpr (PER_BUCKET >= 2) {
            if (s > best2_s) {
                best2_s = s; best2_id = id;
            }
        }
    }
    int32_t* out = top_ids + (size_t)t * (size_t)top_k;
    out[b] = best1_id;
    if constexpr (PER_BUCKET >= 2) {
        out[kBuckets + b] = best2_id;
    }
}

// Stage 3a: Q6_K x Q8_1 on the bucket shortlist. Match native Q6 signed
// codes and per-lane products; the two even/odd FP32 reduction chains are
// specific to this screen, not a claim about all native MMVQ layouts.
// One wave accumulates the same two chains instead of exchanging two
// wave sums through LDS. This changes neither the shortlist nor the tree.
template<bool OneWave>
__global__ void __launch_bounds__(OneWave ? 32 : 64, 4)
head_rescore_q6k_kernel(const uint8_t* __restrict__ q6k_rows,
                        const Q81BlockLocal* __restrict__ x_q8_1,
                        const int32_t* __restrict__ top_ids,
                        float* __restrict__ top_scores,
                        int n_in, int top_k) {
    const int cand = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int row = top_ids[(size_t)t * (size_t)top_k + cand];
    if (row < 0) {
        if (tid == 0) top_scores[(size_t)t * (size_t)top_k + cand] = -INFINITY;
        return;
    }
    const int nb = n_in / 256;
    const int x_stride = n_in / 32;
    const int iqs = tid & 31;
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int qh_word = 8 * (iqs / 16) + (iqs & 7);

    const Q6KBlockLocal* row_blks = reinterpret_cast<const Q6KBlockLocal*>(q6k_rows) + (size_t)row * (size_t)nb;
    const Q81BlockLocal* xt = x_q8_1 + (size_t)t * (size_t)x_stride;

    float acc[OneWave ? 2 : 1] = {};
    for (int base = 0; base < nb; base += 2) {
#pragma unroll
        for (int part = 0; part < (OneWave ? 2 : 1); ++part) {
            const int kbx = base + (OneWave ? part : tid >> 5);  // n_in=2048, exactly eight blocks
            const Q6KBlockLocal* blk = row_blks + kbx;
            // Unaligned 32-bit loads from 210-byte Q6KBlock
            const uint8_t* ql_p = blk->ql + iqs * 4;
            const uint8_t* qh_p = blk->qh + qh_word * 4;
            const uint32_t vl = uint32_t(ql_p[0]) | (uint32_t(ql_p[1]) << 8) |
                                (uint32_t(ql_p[2]) << 16) | (uint32_t(ql_p[3]) << 24);
            const uint32_t vh_raw = uint32_t(qh_p[0]) | (uint32_t(qh_p[1]) << 8) |
                                    (uint32_t(qh_p[2]) << 16) | (uint32_t(qh_p[3]) << 24);
            const uint32_t vh = vh_raw >> vh_shift;
            const int vi0 = int(head_screen::center_q6((vl & 0x0f0f0f0fu) | ((vh << 4) & 0x30303030u)));
            const int vi1 = int(head_screen::center_q6(((vl >> 4) & 0x0f0f0f0fu) | (vh & 0x30303030u)));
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
            acc[part] += d * sumf;
        }
    }

    const float even = warp_sum32(acc[0]);
    if constexpr (OneWave) {
        const float odd = warp_sum32(acc[1]);
        if (tid == 0) top_scores[(size_t)t * (size_t)top_k + cand] = even + odd;
    } else {
        __shared__ __align__(16) float s_w[2];
        if ((tid & 31) == 0) s_w[tid >> 5] = even;
        STRATA_HIP_LDS_BARRIER();
        if (tid == 0) top_scores[(size_t)t * (size_t)top_k + cand] = s_w[0] + s_w[1];
    }
}

#if defined(__HIP_PLATFORM_AMD__)
// Swift has exactly eight 210-byte Q6_K blocks per output row. Keep the
// screened reference's even/odd FP32 chains (not the ordinary GEMV order)
// and its dot0 FMA over a separately rounded dot1 product on gfx1101.
__device__ __forceinline__ float swift_screen_row(const uint8_t* rows, const Q81BlockLocal* x,
                                                  int row, int t, int lane) {
    const int x_off = 4 * (lane / 16) + (lane % 16) / 8;
    const int vh_shift = 2 * ((lane % 16) / 8);
    float acc[2] = {};
#pragma unroll 1
    for (int base = 0; base < 8; base += 2) {
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int block = base + part;
            const uint8_t* p = rows + (row * 8 + block) * sizeof(Q6KBlockLocal);
            using Octet = unsigned long long __attribute__((aligned(2), may_alias));
            unsigned long long payload = 0;
            if (lane < 27) payload = *reinterpret_cast<const Octet*>(p + head_screen::payload_offset(lane));
            const auto f = head_screen::fragment(lane, [=](int owner) { return __shfl(payload, owner, 32); });
            const uint32_t vh = f.qh >> vh_shift;
            const int vi0 = int(head_screen::center_q6((f.ql & 0x0f0f0f0fu) | ((vh << 4) & 0x30303030u)));
            const int vi1 = int(head_screen::center_q6(((f.ql >> 4) & 0x0f0f0f0fu) | (vh & 0x30303030u)));
            const auto* xb = x + t * 64 + block * 8 + x_off;
            const int u0 = reinterpret_cast<const int*>(xb[0].qs)[lane & 7];
            const int u1 = reinterpret_cast<const int*>(xb[2].qs)[lane & 7];
            const float sum = fmaf(__low2float(xb[0].ds), float(dp4a_local(vi0, u0, 0) * f.sc0),
                                   __low2float(xb[2].ds) * float(dp4a_local(vi1, u1, 0) * f.sc1));
            acc[part] = fmaf(__half2float(__ushort_as_half(f.d)), sum, acc[part]);
        }
    }
    return warp_sum32(acc[0]) + warp_sum32(acc[1]);
}

// A Swift bucket contains at most 16 scores: ceil(3880/256). A single
// wave can both select and rescore its one or two rows, keeping the IDs
// live until the PCIe reads. The final pick still needs every ID and score.
template<int PerBucket>
__global__ void __launch_bounds__(32, 4)
swift_screen_rescore_kernel(const uint8_t* __restrict__ rows, const Q81BlockLocal* __restrict__ x,
                            const float* __restrict__ scores, const int32_t* __restrict__ ids,
                            int32_t* __restrict__ top_ids, float* __restrict__ top_scores,
                            int count, int top_k) {
    const int t = int(blockIdx.y), lane = int(threadIdx.x), bucket = int(blockIdx.x);
    if constexpr (PerBucket == 0) {
        const int row = top_ids[t * top_k + bucket];
        if (row < 0) {
            if (lane == 0) top_scores[t * top_k + bucket] = -INFINITY;
            return;
        }
        const float score = swift_screen_row(rows, x, row, t, lane);
        if (lane == 0) top_scores[t * top_k + bucket] = score;
    } else {
        const int i = bucket + lane * kBuckets;
        const float v = i < count ? scores[t * count + i] : -1e30f;
        const int id = i < count ? ids[t * count + i] : 0;
        const int rank = head_screen::bucket_rank(v, lane, [=](int j) { return __shfl(v, j, 32); });
#pragma unroll 1
        for (int order = 0; order < PerBucket; ++order) {
            const unsigned mask = unsigned(__ballot(rank == order));
            const int pos = mask ? __ffs(mask) - 1 : 0;
            const int chosen = __shfl(id, pos, 32);
            const int row = mask ? chosen : 0;  // same sentinel as head_screen_topk_kernel
            const int cand = bucket + order * kBuckets;
            if (lane == 0) top_ids[t * top_k + cand] = row;
            const float score = swift_screen_row(rows, x, row, t, lane);
            if (lane == 0) top_scores[t * top_k + cand] = score;
        }
    }
}

// All 256 lanes carry a valid candidate (K=256 or 512), so no dummy
// candidate can win a tie. A wave-local butterfly plus one cross-wave
// exchange replaces the 256-way LDS tree, preserving the same comparison.
template <int Delta>
__device__ __forceinline__ int screen_xor_i32(int x) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1101__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32))
    if constexpr (Delta == 16) {
        return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false);
    } else {
        // Identity self-fill (old = x, bound_ctrl = false): zero-fill would corrupt negative-score argmax!
        return __builtin_amdgcn_update_dpp(x, x, 0x160 | Delta, 0xF, 0xF, false);
    }
#else
    return __shfl_xor(x, Delta, 32);
#endif
}

template <int Delta>
__device__ __forceinline__ head_screen::Winner screen_wave_max_step(head_screen::Winner a) {
    const head_screen::Winner b = {
        __int_as_float(screen_xor_i32<Delta>(__float_as_int(a.score))),
        screen_xor_i32<Delta>(a.id),
        static_cast<uint32_t>(screen_xor_i32<Delta>(static_cast<int>(a.bad)))};
    return head_screen::combine(a, b);
}

// Wave s11p35: Replace 15x DS-pipe __shfl_xor with RDNA3 permlanex16 + in-register DPP (old=x, bound_ctrl=false).
template <int StartDelta = 16>
__device__ __forceinline__ head_screen::Winner screen_wave_max(head_screen::Winner a) {
    if constexpr (StartDelta >= 16) a = screen_wave_max_step<16>(a);
    if constexpr (StartDelta >= 8)  a = screen_wave_max_step<8>(a);
    if constexpr (StartDelta >= 4)  a = screen_wave_max_step<4>(a);
    if constexpr (StartDelta >= 2)  a = screen_wave_max_step<2>(a);
    if constexpr (StartDelta >= 1)  a = screen_wave_max_step<1>(a);
    return a;
}

__global__ void __launch_bounds__(256)
head_rescore_wave_pick(const float* __restrict__ top_scores,
                       const int32_t* __restrict__ top_ids,
                       int32_t* __restrict__ out_tokens,
                       uint32_t* __restrict__ nf_flags,
                       int nf_blocks, int top_k) {
    const int t = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    head_screen::Winner best{};
    for (int i = tid; i < top_k; i += 256) {
        const int idx = t * top_k + i;
        const float score = top_scores[idx];
        const bool bad = isnan(score) || isinf(score);
        const head_screen::Winner item{bad ? -1e30f : score, top_ids[idx], uint32_t(bad)};
        best = i == tid ? item : head_screen::combine(best, item);
    }
    __shared__ __align__(16) head_screen::Winner winners[8];
    best = screen_wave_max(best);
    if (lane == 0) winners[wave] = best;
    STRATA_HIP_LDS_BARRIER();
    if (wave == 0) {
        // Four copies of the same eight winners; 8-lane butterfly (4 -> 2 -> 1) suffices.
        best = screen_wave_max<4>(winners[lane & 7]);
        if (lane == 0) {
            out_tokens[t] = best.id;
            if (nf_flags && nf_blocks > 0) nf_flags[(size_t)t * nf_blocks] = best.bad;
        }
    }
    if (nf_flags && nf_blocks > 0) {
        for (int i = tid + 1; i < nf_blocks; i += 256) nf_flags[(size_t)t * nf_blocks + i] = 0u;
    }
}
#endif

// Stage 3b: Final argmax over top_k (256 or 512) rescored candidates + NaN guard update
__global__ void __launch_bounds__(256)
head_rescore_argmax_kernel(const float* __restrict__ top_scores,
                           const int32_t* __restrict__ top_ids,
                           int32_t* __restrict__ out_tokens,
                           uint32_t* __restrict__ nf_flags,
                           int nf_blocks, int top_k) {
    const int t = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const float* ts = top_scores + (size_t)t * (size_t)top_k;
    const int32_t* ti = top_ids + (size_t)t * (size_t)top_k;

    float best_s = -INFINITY;
    int32_t best_id = 0x7fffffff;
    int bad = 0;
    for (int i = tid; i < top_k; i += 256) {
        const float s = ts[i];
        const int32_t id = ti[i];
        const int b = isnan(s) || isinf(s);
        bad |= b;
        const float sv = b ? -1e30f : s;
        if (i == tid || sv > best_s || (sv == best_s && id < best_id)) {
            best_s = sv;
            best_id = id;
        }
    }

    __shared__ __align__(16) float s_val[256];
    __shared__ __align__(16) int32_t s_id[256];
    __shared__ __align__(16) int s_bad[256];
    s_val[tid] = best_s;
    s_id[tid] = best_id;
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
    if (nf_flags != nullptr && nf_blocks > 0) {
        for (int i = tid; i < nf_blocks; i += 256) {
            nf_flags[(size_t)t * (size_t)nf_blocks + i] = (i == 0) ? (uint32_t)s_bad[0] : 0u;
        }
    }
}

// GPU gather of a pruned vocabulary subset from an existing full-vocab 2-bit screen (Lean Theorem 54).
__global__ void __launch_bounds__(256)
head_screen_gather_rows_kernel(const uint4* __restrict__ src_codes,
                               const half* __restrict__ src_scales,
                               const int32_t* __restrict__ vocab_map,
                               uint4* __restrict__ dst_codes,
                               half* __restrict__ dst_scales,
                               int n_sub) {
    const size_t idx = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    const size_t total = (size_t)n_sub * 32u;
    if (idx >= total) return;
    const int r = (int)(idx >> 5);
    const int g = (int)(idx & 31u);
    const int src_row = vocab_map[r];
    const size_t src_idx = (size_t)src_row * 32u + (size_t)g;
    dst_codes[idx] = src_codes[src_idx];
    dst_scales[idx] = src_scales[src_idx];
}

// Stage 2 (DFlash2 Top-K variant): K-bucket strided Top-1 (K in {64, 128, 256}) with optional vocab map.
__global__ void __launch_bounds__(256)
head_screen_topk_mapped_kernel(const float* __restrict__ cand_scores,
                               const int32_t* __restrict__ cand_ids,
                               const int32_t* __restrict__ vocab_map,
                               int32_t* __restrict__ top_ids,
                               int n_cand, int top_k) {
    const int t = (int)blockIdx.x;
    const int b = (int)threadIdx.x;
    if (b >= top_k) return;
    const float* cs = cand_scores + (size_t)t * (size_t)n_cand;
    const int32_t* ci = cand_ids + (size_t)t * (size_t)n_cand;
    float best_s = -1e30f;
    int32_t best_id = -1;
    for (int i = b; i < n_cand; i += top_k) {
        const float s = cs[i];
        const int32_t id = ci[i];
        if (s > best_s) {
            best_s = s;
            best_id = id;
        }
    }
    const int32_t tok = (best_id >= 0 && best_s > -1e29f)
        ? (vocab_map ? vocab_map[best_id] : best_id)
        : -1;
    top_ids[(size_t)t * (size_t)top_k + b] = tok;
}

template <int O>
__device__ __forceinline__ void hs_topk_step3(float& bv, int32_t& bi, int32_t& bp) {
    const float ov = ::strata::core::wave32_shfl_xor_f32<O>(bv);
    const int32_t oi = ::strata::core::wave32_shfl_xor_i32<O>(bi);
    const int32_t op = ::strata::core::wave32_shfl_xor_i32<O>(bp);
    if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
        bp = op;
    }
}

// Stage 3b (DFlash2 Top-16): Extract descending exact Top-16 (value, token_id) from top_k <= 256 rescored candidates.
// Tie-break matches df2_topk (lower token_id wins); deduplicates token IDs defensively.
__global__ void __launch_bounds__(256)
head_rescore_topk16_kernel(const float* __restrict__ top_scores,
                           const int32_t* __restrict__ top_ids,
                           float* __restrict__ out_val,
                           int32_t* __restrict__ out_tok,
                           int top_k) {
    constexpr int kOutK = 16;
    __shared__ __align__(16) float sv[256];
    __shared__ __align__(16) int32_t si[256];
    __shared__ __align__(16) float wv[8];
    __shared__ __align__(16) int32_t wi[8];
    __shared__ __align__(16) int32_t wp[8];
    __shared__ int32_t picked_id;

    const int t = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (tid < top_k) {
        const float s = top_scores[(size_t)t * (size_t)top_k + tid];
        const int32_t id = top_ids[(size_t)t * (size_t)top_k + tid];
        const bool ok = (id >= 0) && !isnan(s) && !isinf(s);
        sv[tid] = ok ? s : -INFINITY;
        si[tid] = ok ? id : -1;
    } else {
        sv[tid] = -INFINITY;
        si[tid] = -1;
    }
    STRATA_HIP_LDS_BARRIER();

    for (int k = 0; k < kOutK; ++k) {
        const int32_t cur_id = si[tid];
        float bv = (cur_id >= 0) ? sv[tid] : -INFINITY;
        int32_t bi = (cur_id >= 0) ? cur_id : 0x7fffffff;
        int32_t bp = (cur_id >= 0) ? tid : -1;
        hs_topk_step3<16>(bv, bi, bp);
        hs_topk_step3<8>(bv, bi, bp);
        hs_topk_step3<4>(bv, bi, bp);
        hs_topk_step3<2>(bv, bi, bp);
        hs_topk_step3<1>(bv, bi, bp);
        if (lane == 0) {
            wv[warp] = bv;
            wi[warp] = bi;
            wp[warp] = bp;
        }
        STRATA_HIP_LDS_BARRIER();
        if (tid < 32) {
            float v = (tid < 8) ? wv[tid] : -INFINITY;
            int32_t ix = (tid < 8) ? wi[tid] : 0x7fffffff;
            int32_t p = (tid < 8) ? wp[tid] : -1;
            hs_topk_step3<4>(v, ix, p);
            hs_topk_step3<2>(v, ix, p);
            hs_topk_step3<1>(v, ix, p);
            if (tid == 0) {
                out_val[(size_t)t * kOutK + k] = v;
                out_tok[(size_t)t * kOutK + k] = (p >= 0) ? ix : 0;
                picked_id = (p >= 0) ? ix : -1;
                if (p >= 0) si[p] = -1;
            }
        }
        STRATA_HIP_LDS_BARRIER();
        const int32_t pid = picked_id;
        if (pid >= 0 && si[tid] == pid) si[tid] = -1;
        STRATA_HIP_LDS_BARRIER();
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
                                              int n_in, int n_out, bool swift_iq3) {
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
                        // Byte-striped packing: word w holds 4 chunks k=0..3 of 4 bytes b=0..3
                        // so (word >> (k*2)) & 0x03030303u yields packed uint8x4 codes directly for sudot4.
                        for (int w = 0; w < 4; ++w) {
                            uint32_t packed = 0;
                            const float* base = wg + w * 16;
                            for (int k = 0; k < 4; ++k) {
                                for (int b = 0; b < 4; ++b) {
                                    const float v = base[k * 4 + b] * inv;
                                    const uint32_t q = (v < -kLmTh) ? 0u : (v < 0.0f) ? 1u : (v < kLmTh) ? 2u : 3u;
                                    packed |= (q << (b * 8 + k * 2));
                                }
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
    h->top_k = head_screen_topk_config();
    h->max_t = 8;
#if defined(__HIP_PLATFORM_AMD__)
    // Resolve once, before graph capture. On gfx1101, wave_rescore + wave_pick + cache_x + swift_route=3
    // are 0 ULP bit-exact (-11.2 us at T=6 on 248K vocab); opt out via env =0.
    auto env_default_on = [](const char* name) {
        const char* v = std::getenv(name);
        if (v == nullptr || v[0] == '\0') return true;
        return !(v[0] == '0' && v[1] == '\0');
    };
    const bool wave_rescore = env_default_on("STRATA_HEAD_SCREEN_WAVE_RESCORE");
    const bool wave_pick = env_default_on("STRATA_HEAD_SCREEN_WAVE_PICK");
    const bool cache_x = env_default_on("STRATA_HEAD_SCREEN_X_CACHE");
    if (wave_rescore || wave_pick || cache_x) {
        int dev = -1;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess) {
            (void)hipGetLastError();
        } else if (prop.warpSize == 32 && gfx_arch_is(prop.gcnArchName, "gfx1101")) {
            h->wave_rescore = wave_rescore;
            h->wave_pick = wave_pick;
            h->cache_x = cache_x;
            const char* route_env = std::getenv("STRATA_SWIFT_SCREEN_ROUTE");
            h->swift_route = head_screen::swift_route(
                (route_env != nullptr && route_env[0] != '\0') ? route_env : "3",
                swift_iq3 && n_out == 248320 && !(reinterpret_cast<uintptr_t>(d_q6k_exact) & 1u), wave_rescore);
        }
    }
#endif

    const size_t codes_b = n_total_groups * sizeof(uint4);
    const size_t scales_b = n_total_groups * sizeof(half);
    const size_t cand_b = (size_t)h->max_t * (size_t)h->n_blocks_p1 * (size_t)kCandsPerBlock * sizeof(float);
    const size_t top_b = (size_t)h->max_t * (size_t)h->top_k * sizeof(float);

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
                 "strata: STRATA_HEAD_SCREEN_2BIT=1 built zero-LUT 2-bit LM head screen (%d x %d, %.1f MiB VRAM, approximate shortlist, Q6_K rescore K=%d, maxT=%d)\n",
                 n_out, n_in, (double)h->vram_bytes / 1048576.0, h->top_k, h->max_t);
    return h;
}

void head_screen_2bit_destroy(HeadScreen2BitHandle* h) {
    if (!h) return;
    if (h->owns_weights) {
        if (h->d_codes) (void)cudaFree(h->d_codes);
        if (h->d_scales) (void)cudaFree(h->d_scales);
    }
    if (h->d_cand_scores) (void)cudaFree(h->d_cand_scores);
    if (h->d_cand_ids) (void)cudaFree(h->d_cand_ids);
    if (h->d_top_ids) (void)cudaFree(h->d_top_ids);
    if (h->d_top_scores) (void)cudaFree(h->d_top_scores);
    delete h;
}

HeadScreen2BitHandle* head_screen_2bit_create_view(const HeadScreen2BitHandle* parent,
                                                   const int32_t* d_vocab_map,
                                                   int n_sub, int top_k, void* stream) {
    if (!parent || !parent->d_codes || !parent->d_scales || !parent->d_q6k_exact || parent->n_in != 2048) {
        return nullptr;
    }
    const bool pruned = (d_vocab_map != nullptr && n_sub > 0);
    const int n_out = pruned ? n_sub : parent->n_out;
    if (n_out < 16 || (pruned && n_sub > parent->n_out)) return nullptr;
    const int clamped_k = (top_k <= 64) ? 64 : (top_k <= 128) ? 128 : 256;

    auto* h = new HeadScreen2BitHandle();
    h->d_q6k_exact = parent->d_q6k_exact;
    h->d_vocab_map = pruned ? d_vocab_map : parent->d_vocab_map;
    h->n_in = parent->n_in;
    h->n_out = n_out;
    h->n_groups = parent->n_groups;
    h->n_blocks_p1 = (n_out + kRowsPerBlock - 1) / kRowsPerBlock;
    h->top_k = clamped_k;
    h->max_t = 8;
    h->owns_weights = pruned;
    h->wave_rescore = parent->wave_rescore;
    h->wave_pick = parent->wave_pick;
    h->cache_x = parent->cache_x;
    h->swift_route = pruned ? (parent->swift_route == 3 ? 3 : 0) : parent->swift_route;

    const size_t n_total_groups = (size_t)n_out * (size_t)h->n_groups;
    const size_t codes_b = pruned ? (n_total_groups * sizeof(uint4)) : 0u;
    const size_t scales_b = pruned ? (n_total_groups * sizeof(half)) : 0u;
    const size_t cand_b = (size_t)h->max_t * (size_t)h->n_blocks_p1 * (size_t)kCandsPerBlock * sizeof(float);
    const size_t top_b = (size_t)h->max_t * (size_t)h->top_k * sizeof(float);

    bool ok = true;
    if (pruned) {
        ok = cudaMalloc(&h->d_codes, codes_b) == cudaSuccess &&
             cudaMalloc(&h->d_scales, scales_b) == cudaSuccess;
        if (ok) {
            auto cs = static_cast<cudaStream_t>(stream);
            const unsigned grid = (unsigned)((n_total_groups + 255u) / 256u);
            head_screen_gather_rows_kernel<<<grid, 256, 0, cs>>>(
                parent->d_codes, parent->d_scales, d_vocab_map, h->d_codes, h->d_scales, n_out);
            ok = cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(cs) == cudaSuccess;
        }
    } else {
        h->d_codes = parent->d_codes;
        h->d_scales = parent->d_scales;
    }
    if (ok) {
        ok = cudaMalloc(&h->d_cand_scores, cand_b) == cudaSuccess &&
             cudaMalloc(&h->d_cand_ids, cand_b) == cudaSuccess &&
             cudaMalloc(&h->d_top_ids, top_b) == cudaSuccess &&
             cudaMalloc(&h->d_top_scores, top_b) == cudaSuccess;
    }
    if (!ok) {
        (void)cudaGetLastError();
        head_screen_2bit_destroy(h);
        return nullptr;
    }
    h->vram_bytes = codes_b + scales_b + cand_b * 2u + top_b * 2u;
    return h;
}

head_screen::CandidateView head_screen::parity_view(const HeadScreen2BitHandle* h) {
    if (!h) return {};
    return {h->d_cand_scores, h->d_cand_ids, h->n_blocks_p1 * kCandsPerBlock, h->d_top_scores, h->d_top_ids};
}

size_t head_screen_2bit_bytes(const HeadScreen2BitHandle* h) {
    return h ? h->vram_bytes : 0u;
}

bool head_screen_2bit_argmax(HeadScreen2BitHandle* h, const float* /*x_f32*/, const void* x_q8_1,
                             int T, int32_t* out_tokens, void* stream,
                             uint32_t* nonfinite_flags, int nf_blocks, uint8_t* route) {
    if (route) *route = 0;
    if (!h || !x_q8_1 || !out_tokens || !stream || T < 1 || T > h->max_t) return false;
    auto cs = static_cast<cudaStream_t>(stream);
    const auto* xq = reinterpret_cast<const Q81BlockLocal*>(x_q8_1);
    const unsigned g1 = (unsigned)h->n_blocks_p1;
#if defined(__HIP_PLATFORM_AMD__)
    const bool cached = head_screen::cache_x(h->cache_x, T);
    const int mode = head_screen::active_route(h->swift_route, cached);
    if (cached) {
        auto launch = [&]<int N>() {
            if (mode == 3)
                head_screen_2bit_p1_kernel<N, true, true><<<g1, 256, 0, cs>>>(
                    h->d_codes, h->d_scales, xq, h->d_cand_scores, h->d_cand_ids, h->n_out, h->n_blocks_p1);
            else
                head_screen_2bit_p1_kernel<N, true><<<g1, 256, 0, cs>>>(
                    h->d_codes, h->d_scales, xq, h->d_cand_scores, h->d_cand_ids, h->n_out, h->n_blocks_p1);
        };
        switch (T) {
            case 3: launch.template operator()<3>(); break;
            case 4: launch.template operator()<4>(); break;
            case 5: launch.template operator()<5>(); break;
            case 6: launch.template operator()<6>(); break;
            default: return false;
        }
    } else
#else
    constexpr bool cached = false;
    constexpr int mode = 0;
#endif
    switch (T) {
        case 1: head_screen_2bit_p1_kernel<1><<<g1, 256, 0, cs>>>(h->d_codes, h->d_scales, xq, h->d_cand_scores, h->d_cand_ids, h->n_out, h->n_blocks_p1); break;
        case 2: head_screen_2bit_p1_kernel<2><<<g1, 256, 0, cs>>>(h->d_codes, h->d_scales, xq, h->d_cand_scores, h->d_cand_ids, h->n_out, h->n_blocks_p1); break;
        case 3: head_screen_2bit_p1_kernel<3><<<g1, 256, 0, cs>>>(h->d_codes, h->d_scales, xq, h->d_cand_scores, h->d_cand_ids, h->n_out, h->n_blocks_p1); break;
        case 4: head_screen_2bit_p1_kernel<4><<<g1, 256, 0, cs>>>(h->d_codes, h->d_scales, xq, h->d_cand_scores, h->d_cand_ids, h->n_out, h->n_blocks_p1); break;
        case 5: head_screen_2bit_p1_kernel<5><<<g1, 256, 0, cs>>>(h->d_codes, h->d_scales, xq, h->d_cand_scores, h->d_cand_ids, h->n_out, h->n_blocks_p1); break;
        case 6: head_screen_2bit_p1_kernel<6><<<g1, 256, 0, cs>>>(h->d_codes, h->d_scales, xq, h->d_cand_scores, h->d_cand_ids, h->n_out, h->n_blocks_p1); break;
        case 7: head_screen_2bit_p1_kernel<7><<<g1, 256, 0, cs>>>(h->d_codes, h->d_scales, xq, h->d_cand_scores, h->d_cand_ids, h->n_out, h->n_blocks_p1); break;
        case 8: head_screen_2bit_p1_kernel<8><<<g1, 256, 0, cs>>>(h->d_codes, h->d_scales, xq, h->d_cand_scores, h->d_cand_ids, h->n_out, h->n_blocks_p1); break;
        default: return false;
    }
    const int n_cand = h->n_blocks_p1 * kCandsPerBlock;
    if (mode != 2 && h->top_k >= 512) {
        head_screen_topk_kernel<2><<<(unsigned)T, kBuckets, 0, cs>>>(h->d_cand_scores, h->d_cand_ids, h->d_top_ids, n_cand, h->top_k);
    } else if (mode != 2) {
        head_screen_topk_kernel<1><<<(unsigned)T, kBuckets, 0, cs>>>(h->d_cand_scores, h->d_cand_ids, h->d_top_ids, n_cand, h->top_k);
    }
    const auto* rows = reinterpret_cast<const uint8_t*>(h->d_q6k_exact);
    const dim3 grid((unsigned)h->top_k, (unsigned)T);
#if defined(__HIP_PLATFORM_AMD__)
    if (mode == 1 || mode == 2) {
        auto submit = [&]<int PerBucket>() {
            const dim3 g(PerBucket ? unsigned(kBuckets) : unsigned(h->top_k), unsigned(T));
            swift_screen_rescore_kernel<PerBucket><<<g, 32, 0, cs>>>(
                rows, xq, h->d_cand_scores, h->d_cand_ids, h->d_top_ids, h->d_top_scores, n_cand, h->top_k);
        };
        if (mode == 1) submit.template operator()<0>();
        else if (h->top_k == 512) submit.template operator()<2>();
        else submit.template operator()<1>();
    } else if (h->wave_rescore)
        head_rescore_q6k_kernel<true><<<grid, 32, 0, cs>>>(rows, xq, h->d_top_ids, h->d_top_scores, h->n_in, h->top_k);
    else
#endif
        head_rescore_q6k_kernel<false><<<grid, 64, 0, cs>>>(rows, xq, h->d_top_ids, h->d_top_scores, h->n_in, h->top_k);
#if defined(__HIP_PLATFORM_AMD__)
    if (h->wave_pick)
        head_rescore_wave_pick<<<(unsigned)T, 256, 0, cs>>>(
            h->d_top_scores, h->d_top_ids, out_tokens, nonfinite_flags, nf_blocks, h->top_k);
    else
#endif
        head_rescore_argmax_kernel<<<(unsigned)T, 256, 0, cs>>>(
            h->d_top_scores, h->d_top_ids, out_tokens, nonfinite_flags, nf_blocks, h->top_k);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (route) *route = head_screen::route(h->top_k, h->wave_rescore, h->wave_pick, cached, mode);
    return true;
}

bool head_screen_2bit_topk16(HeadScreen2BitHandle* h, const void* x_q8_1, int T,
                             float* out_val, int32_t* out_tok, void* stream) {
    if (!h || !x_q8_1 || !out_val || !out_tok || !stream || T < 1 || T > h->max_t || h->top_k > 256) {
        return false;
    }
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
        case 7: head_screen_2bit_p1_kernel<7><<<g1, 256, 0, cs>>>(h->d_codes, h->d_scales, xq, h->d_cand_scores, h->d_cand_ids, h->n_out, h->n_blocks_p1); break;
        case 8: head_screen_2bit_p1_kernel<8><<<g1, 256, 0, cs>>>(h->d_codes, h->d_scales, xq, h->d_cand_scores, h->d_cand_ids, h->n_out, h->n_blocks_p1); break;
        default: return false;
    }
    const int n_cand = h->n_blocks_p1 * kCandsPerBlock;
    head_screen_topk_mapped_kernel<<<(unsigned)T, (unsigned)h->top_k, 0, cs>>>(
        h->d_cand_scores, h->d_cand_ids, h->d_vocab_map, h->d_top_ids, n_cand, h->top_k);
    const auto* rows = reinterpret_cast<const uint8_t*>(h->d_q6k_exact);
    const dim3 grid((unsigned)h->top_k, (unsigned)T);
#if defined(__HIP_PLATFORM_AMD__)
    if (h->n_in == 2048 && !(reinterpret_cast<uintptr_t>(rows) & 1u)) {
        swift_screen_rescore_kernel<0><<<grid, 32, 0, cs>>>(
            rows, xq, h->d_cand_scores, h->d_cand_ids, h->d_top_ids, h->d_top_scores, n_cand, h->top_k);
    } else
#endif
    {
        head_rescore_q6k_kernel<false><<<grid, 64, 0, cs>>>(
            rows, xq, h->d_top_ids, h->d_top_scores, h->n_in, h->top_k);
    }
#if defined(__HIP_PLATFORM_AMD__)
    if (strata::spec::swift_df2_overlap_w3_enabled() &&
        strata::spec::Df2ScreenTop16FusedPlan::is_supported_k(h->top_k) &&
        strata::spec::Df2ScreenTop16FusedPlan::is_supported_slots(T)) {
        strata::spec::launch_df2_rescore_topk16_fused_w32(
            h->d_top_scores, h->d_top_ids, out_val, out_tok, h->top_k, T, cs);
    } else
#endif
    {
        head_rescore_topk16_kernel<<<(unsigned)T, 256, 0, cs>>>(
            h->d_top_scores, h->d_top_ids, out_val, out_tok, h->top_k);
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::kernels
