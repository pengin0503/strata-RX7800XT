// src/kernels/cuda/kv_q4.cu - see include/strata/kernels/kv_q4.hpp. Q4_0 KV with Walsh-Hadamard rotation
// (from PR #21 by code-martin; KV-streaming integration and the deterministic group maximum added on merge).
// PR #19 Lane 02: hardened scale clamping against zero/subnormal/NaN/Inf, Wave32 coalesced loads &
// ROCm 10.2 (gfx1101) 64-bit warp-mask portability without HIP Graphs.
// Wave 23: RDNA3/RDNA4 (gfx11/gfx12) in-register Wave32 DPP (permlanex16 + row_xmask + readfirstlane).
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/octave_kv_gfx1101.hpp"

#include <cuda_runtime.h>
#include "strata/core/hip_wave32_primitives.cuh"
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

// ROCm 6.3+ / 10.2 HIP warp-sync builtins require 64-bit lane masks even on Wave32 (gfx1101).
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_DEVICE_COMPILE__)
constexpr unsigned long long kWarpFullMask = 0xffffffffull;
#define STRATA_KVQ4_LB(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
constexpr unsigned int kWarpFullMask = 0xffffffffu;
#define STRATA_KVQ4_LB(MAX_T, MIN_B) __launch_bounds__((MAX_T))
#endif

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "kv_q4.cu requires Wave32 (gfx1101)");
#endif

#if defined(__HIP_DEVICE_COMPILE__)
#define STRATA_KVQ4_DPP_W32 1
#else
#define STRATA_KVQ4_DPP_W32 0
#endif

template <int O>
__device__ __forceinline__ float kvq4_shfl_xor_f32(float v) {
    return strata::core::wave32_shfl_xor_f32<O>(v);
}

__device__ __forceinline__ unsigned int kvq4_shfl_down16_u32(unsigned int v) {
#if STRATA_KVQ4_DPP_W32
    const int x = (int) v;
    // Exchanges lanes [0..15] <-> [16..31] with identity intra-row mapping; for lane < 16 this yields lane + 16.
    return (unsigned int) __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false);
#else
    return __shfl_down_sync(kWarpFullMask, v, 16, 32);
#endif
}

__device__ __forceinline__ float kvq4_bcast_lane0_f32(float v) {
#if STRATA_KVQ4_DPP_W32
    return __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(v)));
#else
    return __shfl_sync(kWarpFullMask, v, 0, 32);
#endif
}

template <int H, int EL_W>
__device__ __forceinline__ void kvq4_fwht_lane_stage(float (&reg)[EL_W], int lane) {
    const bool lo = (lane & H) == 0;
#pragma unroll
    for (int j = 0; j < EL_W; ++j) {
        const float val = reg[j];
        const float val2 = kvq4_shfl_xor_f32<H>(val);
        reg[j] = lo ? (val + val2) : (val2 - val);
    }
}

template <int O>
__device__ __forceinline__ void kvq4_absmax_step(float& amax, float& mval) {
    const float a = kvq4_shfl_xor_f32<O>(amax);
    const float v = kvq4_shfl_xor_f32<O>(mval);
    if (a > amax || (a == amax && v > mval)) {
        amax = a;
        mval = v;
    }
}

// FP16 representable finite bounds for Q4_0 block scale `d`:
// - kQ4Fp16MinSubnormal = 2^-24 (smallest positive fp16 subnormal); anything below flushes to 0
//   so `1.0f / d` never overflows fp32 and `f16_from_f32(d)` never silently truncates a non-zero scale to 0.
// - kQ4Fp16MaxFinite = 8188.0f so 8 * |d| <= 65504.0f (max finite fp16 on dequantization).
constexpr float kQ4Fp16MinSubnormal = 5.960464477539063e-8f;
constexpr float kQ4Fp16MaxFinite    = 8188.0f;   // 8 * 8188 == 65504 (max finite fp16 on dequant)

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_q4: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ float sanitize_finite(float x) {
    return isfinite(x) ? x : 0.0f;
}

__device__ __forceinline__ float clamp_q4_scale(float d) {
    if (!isfinite(d)) return 0.0f;
    const float ad = fabsf(d);
    if (ad < kQ4Fp16MinSubnormal) return 0.0f;
    if (ad > kQ4Fp16MaxFinite) return d > 0.0f ? kQ4Fp16MaxFinite : -kQ4Fp16MaxFinite;
    return d;
}

// Fast Walsh-Hadamard Transform for N = 256: one Wave32 per row, 8 values per lane in registers.
// Orthonormal (scale 1/sqrt(256) = 1/16), so it is its own inverse.
__global__ void STRATA_KVQ4_LB(128, 4)
fwht256_kernel(const float* __restrict__ src, float* __restrict__ dst, int64_t n_rows, float scale) {
    constexpr int warp_size = 32;
    constexpr int N = 256;
    constexpr int el_w = N / warp_size;   // 8

    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= n_rows) return;

    const float* row_src = src + r * N;
    float* row_dst = dst + r * N;

    float reg[el_w];
    const int lane = threadIdx.x;

    // Coalesced 128-byte Wave32 loads across lanes 0..31.
#pragma unroll
    for (int i = 0; i < el_w; ++i) reg[i] = __ldg(row_src + i * warp_size + lane) * scale;

    // the low 5 index bits live across lanes (DPP row_xmask 1,2,4,8 + permlanex16 on gfx11/gfx12)
    kvq4_fwht_lane_stage<1>(reg, lane);
    kvq4_fwht_lane_stage<2>(reg, lane);
    kvq4_fwht_lane_stage<4>(reg, lane);
    kvq4_fwht_lane_stage<8>(reg, lane);
    kvq4_fwht_lane_stage<16>(reg, lane);

    // the high 3 bits across each lane's registers
#pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k] = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < el_w; ++i) row_dst[i * warp_size + lane] = reg[i];
}

// One 32-value group in one Wave32 (lane = element), ggml's q4_0: d = (the value of largest |x|) / -8,
// q = clamp(trunc(x / d + 8.5), 0, 15). Returns the scale bits; `byte` is lane t's packed byte for t < 16
// (element t in the low nibble, t + 16 in the high one). Ties in |x| resolve to the larger value in EVERY lane,
// so all lanes agree on d (a plain `a > amax` could leave lanes with opposite signs and one block two scales).
// Hardened: non-finite inputs sanitize to 0, and `d` is clamped to finite representable fp16 range.
__device__ __forceinline__ uint16_t q4_group(float x, uint8_t& byte) {
    const float xf = sanitize_finite(x);
    float amax = fabsf(xf), mval = xf;
    kvq4_absmax_step<16>(amax, mval);
    kvq4_absmax_step<8>(amax, mval);
    kvq4_absmax_step<4>(amax, mval);
    kvq4_absmax_step<2>(amax, mval);
    kvq4_absmax_step<1>(amax, mval);
    const float d = clamp_q4_scale(mval * -0.125f);
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    const int q = __float2int_rz(xf * id + 8.5f);
    const uint8_t qc = (uint8_t) (q < 0 ? 0 : (q > 15 ? 15 : q));
    const uint8_t qhi = (uint8_t) kvq4_shfl_down16_u32((unsigned int) qc);
    byte = (uint8_t) (qc | (qhi << 4));
    return f16_from_f32(d);
}

// Opt-in (default OFF, ΔKLD=0.0 when off): FP32-only 4-bit Gaussian Lloyd-Max V quantization for K8+TQ4(V).
bool kv_v_tq4_enabled() {
    const char* v = std::getenv("STRATA_KV_V_TQ4");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// Lane 16 (Shelf KV Append + Q4 fusion port to RDNA3 gfx1101): default ON on HIP, opt-out via STRATA_SHELF_KV_FUSE=0.
bool shelf_kv_fuse_enabled() noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_acquire);
    if (v < 0) {
        const char* e = std::getenv("STRATA_SHELF_KV_FUSE");
        if (e == nullptr || e[0] == '\0') {
            v = 1;
        } else {
            char* end = nullptr;
            const long parsed = std::strtol(e, &end, 10);
            v = (end != e && parsed == 0) ? 0 : 1;
        }
        cached.store(v, std::memory_order_release);
    }
    return v != 0;
#else
    return false;
#endif
}

#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
#if defined(__has_builtin) && __has_builtin(__builtin_nontemporal_store)
#define STRATA_KVQ4_HAS_NT_STORE 1
#endif
#endif
#ifndef STRATA_KVQ4_HAS_NT_STORE
#define STRATA_KVQ4_HAS_NT_STORE 0
#endif

template <typename T>
__device__ __forceinline__ void kvq4_nt_store(T* ptr, T val) {
#if STRATA_KVQ4_HAS_NT_STORE
    __builtin_nontemporal_store(val, ptr);
#else
    *ptr = val;
#endif
}

// One 32-value group in one Wave32 (lane = element): FP32-only 4-bit Gaussian Lloyd-Max quantization
// with norm-preserving scale (x . x_hat == ||x||_2^2) stored as fp16(eff_scale * kLutOne) in block_q4_0.
__device__ __forceinline__ uint16_t q4_tq4_group(float x, uint8_t& byte) {
    const float xf = sanitize_finite(x);
    const float s2 = strata::core::wave32_reduce_sum_f32(xf * xf);

    uint8_t qc = 8u;
    float stored_scale = 0.0f;
    if (s2 > 0.0f && isfinite(s2)) {
        const float rms = fmaxf(sqrtf(s2 * (1.0f / 32.0f)), 1e-12f);
        const float y = xf * (octave_gfx1101::kLutMult4 / rms);
        qc = octave_gfx1101::quantize_lut4_code(y);
        const float q_val = (float) octave_gfx1101::lut4_val(qc);
        const float dot_num = strata::core::wave32_reduce_sum_f32(xf * q_val);
        if (dot_num > 0.0f && isfinite(dot_num)) {
            const float raw_scale = (s2 / dot_num) * octave_gfx1101::kLutOne;
            constexpr float kTq4ScaleFp16MaxFinite = 33264.0f;  // 126 * (33264 / 64) == 65488.5 <= 65504 (max finite fp16 on dequant)
            if (isfinite(raw_scale) && raw_scale >= octave_gfx1101::kScaleFp16MinSubnormal) {
                stored_scale = (raw_scale > kTq4ScaleFp16MaxFinite) ? kTq4ScaleFp16MaxFinite : raw_scale;
            }
        }
    }
    const uint8_t qhi = (uint8_t) kvq4_shfl_down16_u32((unsigned int) qc);
    byte = (uint8_t) (qc | (qhi << 4));
    return f16_from_f32(stored_scale);
}

__device__ __forceinline__ void q4_store(uint8_t* pool, long long row, int b, int lane, uint16_t d, uint8_t byte) {
    block_q4_0* blk = reinterpret_cast<block_q4_0*>(pool + row * (long long) sizeof(block_q4_0) * 8) + b;
    if (lane == 0) blk->d = d;
    if (lane < 16) blk->qs[lane] = byte;
}

// Shelf-inspired Wave32 coalesced 16-bit packed Q4 store (block_q4_0 is 18 B, so blk->qs is strictly 2 B aligned).
// Uses non-temporal stores for write-only PCIe host/staging mirrors so they do not pollute the 64 MiB MALL.
template <bool NT = false>
__device__ __forceinline__ void q4_store_vec16(uint8_t* pool, long long row, int b, int lane, uint16_t d, uint8_t byte) {
    block_q4_0* blk = reinterpret_cast<block_q4_0*>(pool + row * (long long) sizeof(block_q4_0) * 8) + b;
    const uint8_t byte_hi = (uint8_t) strata::core::wave32_shfl_xor_u32<1>((unsigned int) byte);
    if (lane == 0) {
        if constexpr (NT) kvq4_nt_store(&blk->d, d);
        else blk->d = d;
    }
    if (lane < 16 && (lane & 1) == 0) {
        const uint16_t pair = (uint16_t) byte | ((uint16_t) byte_hi << 8);
        uint16_t* dst = reinterpret_cast<uint16_t*>(blk->qs) + (lane >> 1);
        if constexpr (NT) kvq4_nt_store(dst, pair);
        else *dst = pair;
    }
}

__device__ __forceinline__ void q4_page_loc(long long pos, int page_size, const int32_t* __restrict__ table,
                                            long long& pg_idx, long long& pg_off, long long& page) {
    pg_idx = (page_size == 4) ? (pos >> 2) : (pos / page_size);
    pg_off = (page_size == 4) ? (pos & 3)  : (pos % page_size);
    page = (long long) __ldg(table + pg_idx);
}

// One block = one 32-value group of one KV head of K (plane 0) or V (plane 1) for token step_idx; 32 threads.
__global__ void STRATA_KVQ4_LB(32, 8)
kv_append_q4_kernel(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                    const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                    int step_stride, int planes, bool v_only,
                    const float* __restrict__ kcur, const float* __restrict__ vcur,
                    int kv_heads, int head_dim, int page_size, KvHostPools host, bool use_tq4) {
    const int step_idx = (int) (blockIdx.z / (unsigned) planes);
    const bool is_v = v_only || ((blockIdx.z % (unsigned) planes) == 1u);
    const long long pos = (long long) __ldg(step + (long long) step_idx * step_stride + kStepPos);
    if (pos < 0) return;
    const int h = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const float* src = is_v ? vcur : kcur;
    const float x = __ldg(src + (long long) step_idx * kv_heads * head_dim + h * head_dim + b * QK4_0 + t);
    uint8_t byte;
    const uint16_t d = use_tq4 ? q4_tq4_group(x, byte) : q4_group(x, byte);
    long long pg_idx, pg_off, page;
    q4_page_loc(pos, page_size, table, pg_idx, pg_off, page);
    if (page >= 0) q4_store(is_v ? v_q4 : k_q4, (page * kv_heads + h) * page_size + pg_off, b, t, d, byte);
    uint8_t* const hq4 = is_v ? host.v_q4 : host.k_q4;
    if (hq4 != nullptr) q4_store(hq4, (pg_idx * kv_heads + h) * page_size + pg_off, b, t, d, byte);
}

// The prompt path: grid (T, kv_heads, groups), K then V; also into the staging pool (identity layout) when given.
__global__ void STRATA_KVQ4_LB(32, 8)
kv_append_q4_batch_kernel(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                          const int32_t* __restrict__ table, int64_t pos0,
                          const float* __restrict__ K, const float* __restrict__ V,
                          int kv_heads, int head_dim, int page_size, int is_v_grid, KvHostPools host,
                          KvHostPools stage, bool use_tq4) {
    const long long t = blockIdx.x;
    const long long pos = pos0 + t;
    if (pos < 0) return;
    const int h = blockIdx.y, b = blockIdx.z, th = threadIdx.x;
    const bool is_v = is_v_grid != 0;
    const float* src = is_v ? V : K;
    const float x = __ldg(src + t * (kv_heads * head_dim) + h * head_dim + b * QK4_0 + th);
    uint8_t byte;
    const uint16_t d = use_tq4 ? q4_tq4_group(x, byte) : q4_group(x, byte);
    long long pg_idx, pg_off, page;
    q4_page_loc(pos, page_size, table, pg_idx, pg_off, page);
    const long long row_id = (pg_idx * kv_heads + h) * page_size + pg_off;
    if (page >= 0) q4_store(is_v ? v_q4 : k_q4, (page * kv_heads + h) * page_size + pg_off, b, th, d, byte);
    uint8_t* const hq4 = is_v ? host.v_q4 : host.k_q4;
    uint8_t* const sq4 = is_v ? stage.v_q4 : stage.k_q4;
    if (hq4 != nullptr) q4_store(hq4, row_id, b, th, d, byte);
    if (sq4 != nullptr) q4_store(sq4, row_id, b, th, d, byte);
}

// Gather step[kStepWidth] cells into FP16 scratch (the non-fused attention paths).
// Wave32-coalesced: 1 warp per 32-value block, broadcast block scales via readfirstlane/shuffle, guard invalid pages/scales.
__global__ void STRATA_KVQ4_LB(128, 4)
kv_gather_q4_kernel(const uint8_t* __restrict__ k_q4, const uint8_t* __restrict__ v_q4,
                    const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                    const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                    uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch, bool use_tq4_v) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const int blocks_per_head = head_dim / QK4_0;                        // 8
    const int bytes_per_head = blocks_per_head * (int) sizeof(block_q4_0);    // 144
    const long long total_blocks = n_ids * kv_heads * blocks_per_head;

    const long long blk_idx = (long long) blockIdx.x * blockDim.y + threadIdx.y;
    if (blk_idx >= total_blocks) return;

    const int t = threadIdx.x;
    const long long id = blk_idx / (kv_heads * blocks_per_head);
    const int rem = (int) (blk_idx % (kv_heads * blocks_per_head));
    const int h = rem / blocks_per_head;
    const int b = rem % blocks_per_head;
    const long long dst_offset = ((id * kv_heads + h) * head_dim) + (b * QK4_0 + t);

    const int cell = __ldg(ids + id);
    const int c_pg = (page_size == 4) ? (cell >> 2) : (cell / page_size);
    const int c_off = (page_size == 4) ? (cell & 3) : (cell % page_size);
    const long long page = (cell >= 0) ? (long long) __ldg(table + c_pg) : -1LL;
    if (page < 0) {
        k_scratch[dst_offset] = 0u;
        v_scratch[dst_offset] = 0u;
        return;
    }
    const long long row = (page * kv_heads + h) * page_size + c_off;

    const block_q4_0* v_blk = reinterpret_cast<const block_q4_0*>(v_q4 + row * bytes_per_head) + b;
    const int j = t & 15;
    if (use_tq4_v) {
        float vd = 0.0f;
        if (t == 0) vd = sanitize_finite(f32_from_f16(__ldg(&v_blk->d)));
        vd = kvq4_bcast_lane0_f32(vd);
        const uint8_t v_byte = __ldg(&v_blk->qs[j]);
        const uint8_t vc = (t < 16) ? (v_byte & 0x0Fu) : (v_byte >> 4);
        const float vv = (float) octave_gfx1101::lut4_val(vc) * (vd * (1.0f / octave_gfx1101::kLutOne));
        const uint16_t vf16 = f16_from_f32(vv);
        k_scratch[dst_offset] = vf16;
        v_scratch[dst_offset] = vf16;
    } else {
        const block_q4_0* k_blk = reinterpret_cast<const block_q4_0*>(k_q4 + row * bytes_per_head) + b;
        // Load scale once on lane 0 and broadcast across Wave32 (v_readfirstlane_b32 on gfx11/gfx12).
        float kd = 0.0f, vd = 0.0f;
        if (t == 0) {
            kd = sanitize_finite(f32_from_f16(__ldg(&k_blk->d)));
            vd = sanitize_finite(f32_from_f16(__ldg(&v_blk->d)));
        }
        kd = kvq4_bcast_lane0_f32(kd);
        vd = kvq4_bcast_lane0_f32(vd);
        const uint8_t k_byte = __ldg(&k_blk->qs[j]);
        const uint8_t v_byte = __ldg(&v_blk->qs[j]);
        const int kq = (t < 16) ? ((k_byte & 0x0F) - 8) : ((k_byte >> 4) - 8);
        const int vq = (t < 16) ? ((v_byte & 0x0F) - 8) : ((v_byte >> 4) - 8);
        k_scratch[dst_offset] = f16_from_f32((float) kq * kd);
        v_scratch[dst_offset] = f16_from_f32((float) vq * vd);
    }
}

// Shelf kv_append_rotg4_kernel port (gfx1101 Wave32): 64-thread (2-Wave32) CTA fuses K (warp 0) and V (warp 1)
// with 0 B LDS and 0 __syncthreads(). GROUPS_PER_CTA == 8 handles all 8 Q4_0 groups of a 256-dim head per CTA
// (cutting grid size & page-table loads by 16x); GROUPS_PER_CTA == 1 keeps 32-wave occupancy on single-token decode.
template <int GROUPS_PER_CTA>
__global__ void STRATA_KVQ4_LB(64, 4)
kv_append_q4_shelf_fused_kernel(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                                const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                int step_stride, const float* __restrict__ kcur, const float* __restrict__ vcur,
                                int kv_heads, int head_dim, int page_size, KvHostPools host, bool use_tq4) {
    static_assert(GROUPS_PER_CTA == 1 || GROUPS_PER_CTA == 8, "GROUPS_PER_CTA must be 1 or 8");
    const int step_idx = (int) blockIdx.z;
    const long long pos = (long long) __ldg(step + (long long) step_idx * step_stride + kStepPos);
    if (pos < 0) return;
    const int h = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const bool is_v = (tid >= 32);
    const int lane = tid & 31;
    const float* src_head = (is_v ? vcur : kcur) + (long long) step_idx * kv_heads * head_dim + h * head_dim;
    long long pg_idx, pg_off, page;
    q4_page_loc(pos, page_size, table, pg_idx, pg_off, page);
    uint8_t* const vram_pool = is_v ? v_q4 : k_q4;
    uint8_t* const host_pool = is_v ? host.v_q4 : host.k_q4;
    const long long vram_row = (page >= 0) ? ((page * kv_heads + h) * page_size + pg_off) : -1LL;
    const long long host_row = (pg_idx * kv_heads + h) * page_size + pg_off;
    if constexpr (GROUPS_PER_CTA == 8) {
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const float x = __ldg(src_head + b * QK4_0 + lane);
            uint8_t byte;
            const uint16_t d = use_tq4 ? q4_tq4_group(x, byte) : q4_group(x, byte);
            if (page >= 0) q4_store_vec16<false>(vram_pool, vram_row, b, lane, d, byte);
            if (host_pool != nullptr) q4_store_vec16<true>(host_pool, host_row, b, lane, d, byte);
        }
    } else {
        const int b = (int) blockIdx.y;
        const float x = __ldg(src_head + b * QK4_0 + lane);
        uint8_t byte;
        const uint16_t d = use_tq4 ? q4_tq4_group(x, byte) : q4_group(x, byte);
        if (page >= 0) q4_store_vec16<false>(vram_pool, vram_row, b, lane, d, byte);
        if (host_pool != nullptr) q4_store_vec16<true>(host_pool, host_row, b, lane, d, byte);
    }
}

// Single-launch K+V fused prompt batch append (eliminates the 2-launch K/V loop in kv_append_q4).
template <int GROUPS_PER_CTA>
__global__ void STRATA_KVQ4_LB(64, 4)
kv_append_q4_batch_shelf_fused_kernel(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                                      const int32_t* __restrict__ table, int64_t pos0,
                                      const float* __restrict__ K, const float* __restrict__ V,
                                      int kv_heads, int head_dim, int page_size, KvHostPools host,
                                      KvHostPools stage, bool use_tq4) {
    static_assert(GROUPS_PER_CTA == 1 || GROUPS_PER_CTA == 8, "GROUPS_PER_CTA must be 1 or 8");
    const long long t = (long long) blockIdx.x;
    const long long pos = pos0 + t;
    if (pos < 0) return;
    const int h = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const bool is_v = (tid >= 32);
    const int lane = tid & 31;
    const float* src_head = (is_v ? V : K) + t * (kv_heads * head_dim) + h * head_dim;
    long long pg_idx, pg_off, page;
    q4_page_loc(pos, page_size, table, pg_idx, pg_off, page);
    uint8_t* const vram_pool = is_v ? v_q4 : k_q4;
    uint8_t* const hq4 = is_v ? host.v_q4 : host.k_q4;
    uint8_t* const sq4 = is_v ? stage.v_q4 : stage.k_q4;
    const long long vram_row = (page >= 0) ? ((page * kv_heads + h) * page_size + pg_off) : -1LL;
    const long long row_id = (pg_idx * kv_heads + h) * page_size + pg_off;
    if constexpr (GROUPS_PER_CTA == 8) {
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const float x = __ldg(src_head + b * QK4_0 + lane);
            uint8_t byte;
            const uint16_t d = use_tq4 ? q4_tq4_group(x, byte) : q4_group(x, byte);
            if (page >= 0) q4_store_vec16<false>(vram_pool, vram_row, b, lane, d, byte);
            if (hq4 != nullptr) q4_store_vec16<true>(hq4, row_id, b, lane, d, byte);
            if (sq4 != nullptr) q4_store_vec16<true>(sq4, row_id, b, lane, d, byte);
        }
    } else {
        const int b = (int) blockIdx.z;
        const float x = __ldg(src_head + b * QK4_0 + lane);
        uint8_t byte;
        const uint16_t d = use_tq4 ? q4_tq4_group(x, byte) : q4_group(x, byte);
        if (page >= 0) q4_store_vec16<false>(vram_pool, vram_row, b, lane, d, byte);
        if (hq4 != nullptr) q4_store_vec16<true>(hq4, row_id, b, lane, d, byte);
        if (sq4 != nullptr) q4_store_vec16<true>(sq4, row_id, b, lane, d, byte);
    }
}

// Head-level Q4 gather: 1 CTA (32 x 8 = 256 threads = 8 Wave32s) per (id, kv_head) loads ids/page_table
// once per head (8x fewer indirections) and deduplicates single-plane K8V4 gathers (v_q4 == k_q4).
template <bool SINGLE_PLANE>
__global__ void STRATA_KVQ4_LB(256, 2)
kv_gather_q4_shelf_fused_kernel(const uint8_t* __restrict__ k_q4, const uint8_t* __restrict__ v_q4,
                                const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                                uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch, bool use_tq4_v) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const long long id = (long long) blockIdx.x;
    if (id >= n_ids) return;
    const int h = (int) blockIdx.y;
    const int t = (int) threadIdx.x;
    const int b = (int) threadIdx.y;
    const int bytes_per_head = 8 * (int) sizeof(block_q4_0);  // 144
    const long long dst_offset = ((id * kv_heads + h) * head_dim) + (b * QK4_0 + t);

    const int cell = __ldg(ids + id);
    const int c_pg = (page_size == 4) ? (cell >> 2) : (cell / page_size);
    const int c_off = (page_size == 4) ? (cell & 3) : (cell % page_size);
    const long long page = (cell >= 0) ? (long long) __ldg(table + c_pg) : -1LL;
    if (page < 0) {
        k_scratch[dst_offset] = 0u;
        if constexpr (!SINGLE_PLANE) v_scratch[dst_offset] = 0u;
        return;
    }
    const long long row = (page * kv_heads + h) * page_size + c_off;
    const block_q4_0* v_blk = reinterpret_cast<const block_q4_0*>(v_q4 + row * bytes_per_head) + b;
    const int j = t & 15;
    if (use_tq4_v) {
        float vd = 0.0f;
        if (t == 0) vd = sanitize_finite(f32_from_f16(__ldg(&v_blk->d)));
        vd = kvq4_bcast_lane0_f32(vd);
        const uint8_t v_byte = __ldg(&v_blk->qs[j]);
        const uint8_t vc = (t < 16) ? (v_byte & 0x0Fu) : (v_byte >> 4);
        const float vv = (float) octave_gfx1101::lut4_val(vc) * (vd * (1.0f / octave_gfx1101::kLutOne));
        const uint16_t vf16 = f16_from_f32(vv);
        k_scratch[dst_offset] = vf16;
        if constexpr (!SINGLE_PLANE) v_scratch[dst_offset] = vf16;
    } else if constexpr (SINGLE_PLANE) {
        float vd = 0.0f;
        if (t == 0) vd = sanitize_finite(f32_from_f16(__ldg(&v_blk->d)));
        vd = kvq4_bcast_lane0_f32(vd);
        const uint8_t v_byte = __ldg(&v_blk->qs[j]);
        const int vq = (t < 16) ? ((v_byte & 0x0F) - 8) : ((v_byte >> 4) - 8);
        k_scratch[dst_offset] = f16_from_f32((float) vq * vd);
    } else {
        const block_q4_0* k_blk = reinterpret_cast<const block_q4_0*>(k_q4 + row * bytes_per_head) + b;
        float kd = 0.0f, vd = 0.0f;
        if (t == 0) {
            kd = sanitize_finite(f32_from_f16(__ldg(&k_blk->d)));
            vd = sanitize_finite(f32_from_f16(__ldg(&v_blk->d)));
        }
        kd = kvq4_bcast_lane0_f32(kd);
        vd = kvq4_bcast_lane0_f32(vd);
        const uint8_t k_byte = __ldg(&k_blk->qs[j]);
        const uint8_t v_byte = __ldg(&v_blk->qs[j]);
        const int kq = (t < 16) ? ((k_byte & 0x0F) - 8) : ((k_byte >> 4) - 8);
        const int vq = (t < 16) ? ((v_byte & 0x0F) - 8) : ((v_byte >> 4) - 8);
        k_scratch[dst_offset] = f16_from_f32((float) kq * kd);
        v_scratch[dst_offset] = f16_from_f32((float) vq * vd);
    }
}

void need_256(const QsaShapes& s, const char* what) {
    if (s.head_dim != 256 || s.n_head_kv <= 0 || s.page_size <= 0) {
        std::fprintf(stderr, "%s: head_dim must be 256 (the Hadamard transform's size), n_head_kv/page_size > 0\n",
                     what);
        std::exit(1);
    }
}

}  // namespace

void fwht256_cuda(const float* src, float* dst, int64_t n_rows, void* stream) {
    if (n_rows <= 0) return;
    const int rows_per_block = 4;
    const int64_t num_blocks = (n_rows + rows_per_block - 1) / rows_per_block;
    fwht256_kernel<<<dim3((unsigned) num_blocks), dim3(32, rows_per_block), 0, (cudaStream_t) stream>>>(
        src, dst, n_rows, 1.0f / 16.0f);
    check("fwht256 launch");
}

void kv_append_q4_steps(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                        int step_stride, int n_steps, const float* kcur, const float* vcur, const QsaShapes& s,
                        void* stream, const KvHostPools* host) {
    if (n_steps <= 0) return;
    need_256(s, "kv_append_q4");
    const bool v_only = (v_q4 != nullptr && v_q4 == k_q4 && vcur == kcur);
    const int planes = (v_q4 == nullptr || v_only) ? 1 : 2;
    if ((int64_t) n_steps * planes > 65535) {
        std::fprintf(stderr, "kv_append_q4: n_steps * planes (%lld) exceeds 65535 grid.z limit\n",
                     (long long) ((int64_t) n_steps * planes));
        std::exit(1);
    }
    const bool use_tq4 = v_only && kv_v_tq4_enabled();
    if (planes == 2 && shelf_kv_fuse_enabled()) {
        const KvHostPools h = host ? *host : KvHostPools{};
        if ((int64_t) n_steps * s.n_head_kv >= 16) {
            const dim3 grid((unsigned) s.n_head_kv, 1u, (unsigned) n_steps);
            kv_append_q4_shelf_fused_kernel<8><<<grid, 64, 0, (cudaStream_t) stream>>>(
                k_q4, v_q4, page_table, step, step_stride, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
                (int) s.page_size, h, use_tq4);
        } else {
            const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0), (unsigned) n_steps);
            kv_append_q4_shelf_fused_kernel<1><<<grid, 64, 0, (cudaStream_t) stream>>>(
                k_q4, v_q4, page_table, step, step_stride, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
                (int) s.page_size, h, use_tq4);
        }
        check("kv_append_q4 shelf fused launch");
        return;
    }
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0), (unsigned) (n_steps * planes));
    kv_append_q4_kernel<<<grid, 32, 0, (cudaStream_t) stream>>>(
        k_q4, v_q4, page_table, step, step_stride, planes, v_only, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{}, use_tq4);
    check("kv_append_q4 launch");
}

void kv_append_q4_step(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                       const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                       const KvHostPools* host) {
    kv_append_q4_steps(k_q4, v_q4, page_table, step, 0, 1, kcur, vcur, s, stream, host);
}

void kv_append_q4(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, int64_t pos0, int64_t T, const float* K,
                  const float* V, const QsaShapes& s, void* stream, const KvHostPools* host, const KvHostPools* stage) {
    if (T <= 0) return;
    need_256(s, "kv_append_q4");
    cudaStream_t cs = (cudaStream_t) stream;
    const KvHostPools h = host ? *host : KvHostPools{}, st = stage ? *stage : KvHostPools{};
    const bool v_only = (v_q4 != nullptr && v_q4 == k_q4 && V == K);
    const bool use_tq4 = v_only && kv_v_tq4_enabled();
    if (v_q4 != nullptr && !v_only && shelf_kv_fuse_enabled()) {
        if (T * s.n_head_kv >= 16) {
            const dim3 grid((unsigned) T, (unsigned) s.n_head_kv, 1u);
            kv_append_q4_batch_shelf_fused_kernel<8><<<grid, 64, 0, cs>>>(
                k_q4, v_q4, page_table, pos0, K, V, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, h, st,
                use_tq4);
        } else {
            const dim3 grid((unsigned) T, (unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0));
            kv_append_q4_batch_shelf_fused_kernel<1><<<grid, 64, 0, cs>>>(
                k_q4, v_q4, page_table, pos0, K, V, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, h, st,
                use_tq4);
        }
        check("kv_append_q4 batch shelf fused launch");
        return;
    }
    const dim3 grid((unsigned) T, (unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0));
    const int end_plane = (v_q4 == nullptr) ? 1 : 2;
    for (int is_v = v_only ? 1 : 0; is_v < end_plane; ++is_v)
        kv_append_q4_batch_kernel<<<grid, 32, 0, cs>>>(k_q4, v_q4, page_table, pos0, K, V, (int) s.n_head_kv,
                                                       (int) s.head_dim, (int) s.page_size, is_v, h, st, use_tq4);
    check("kv_append_q4 batch launch");
}

void kv_gather_q4_step(const uint8_t* k_q4, const uint8_t* v_q4, const int32_t* page_table, const int32_t* ids,
                       const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                       uint16_t* v_scratch, void* stream) {
    if (max_ids <= 0) return;
    need_256(s, "kv_gather_q4");
    if (!k_q4 || !page_table || !ids || !step || !k_scratch) {
        std::fprintf(stderr, "kv_gather_q4: null pointer\n");
        std::exit(1);
    }
    const bool use_tq4_v = (v_q4 != nullptr && v_q4 == k_q4) && kv_v_tq4_enabled();
    if (shelf_kv_fuse_enabled()) {
        const bool single_plane = (v_q4 == k_q4 && v_scratch == k_scratch);
        const dim3 grid((unsigned) max_ids, (unsigned) s.n_head_kv);
        const dim3 block(32u, (unsigned) (s.head_dim / QK4_0));
        if (single_plane) {
            kv_gather_q4_shelf_fused_kernel<true><<<grid, block, 0, (cudaStream_t) stream>>>(
                k_q4, v_q4, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, k_scratch,
                v_scratch, use_tq4_v);
        } else {
            kv_gather_q4_shelf_fused_kernel<false><<<grid, block, 0, (cudaStream_t) stream>>>(
                k_q4, v_q4, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, k_scratch,
                v_scratch, use_tq4_v);
        }
        check("kv_gather_q4 shelf fused launch");
        return;
    }
    const int blocks_per_head = (int) (s.head_dim / QK4_0);
    const int64_t total_blocks = max_ids * s.n_head_kv * blocks_per_head;
    const int rows_per_block = 4;
    const unsigned num_blocks = (unsigned) ((total_blocks + rows_per_block - 1) / rows_per_block);
    kv_gather_q4_kernel<<<dim3(num_blocks), dim3(32, rows_per_block), 0, (cudaStream_t) stream>>>(
        k_q4, v_q4, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, k_scratch,
        v_scratch, use_tq4_v);
    check("kv_gather_q4 launch");
}

}  // namespace strata::kernels
