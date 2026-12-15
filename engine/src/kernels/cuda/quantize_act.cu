// src/kernels/cuda/quantize_act.cu - P2.S2: quantize an activation the way ggml converts src1.
//
// WHY THIS EXISTS AT ALL.  `ggml_mul_mat` converts the ACTIVATION (src1) to the weight's `vec_dot_type`
// before the dot product - the rule established over rounds 119-136 and written into `ref/quant.py` as
// `apply_src1`.  The CPU expert path already honours it (`bench/micro/cpu_s2.cpp` quantizes to int8 and uses
// `vpdpbusd`), and its P0.T2 parity passes at 1.461e-06.  The GPU kernels added in rounds 166-177 take FP16
// activations instead.  **Left that way, the two paths would compute different numbers for different experts
// of the SAME token** - not a tolerance question, an inconsistency inside one forward pass.
//
// Q2_0 IS THE CASE THAT MATTERS: the routed experts are all Q2_0, `Q2_0 -> Q8_0`, and that is 31.64 GiB of the
// 38 GiB pack.  Q8_K (for the K-quants and IQ4_XS) is the other half of the table and is not here yet.
//
// THE THREE SUBTLETIES, each of which was paid for once already and is transcribed rather than recalled:
//
//   1. `d32 = amax / 127.0f` is computed in FP32, and the QUANTIZED INTEGERS divide by **d32**, not by the
//      fp16-rounded value that gets stored.  Conflating the two shifts every quant near a rounding boundary -
//      measured against ggml's own bytes, 18 of 80 blocks differed, and because Q2_0 experts convert to Q8_0
//      the error landed in all 48 MoE blocks and made the end-to-end KL WORSE.
//   2. The reference divides in FLOAT64 (`blk.astype(np.float64) / float(np.float32(d32))`) and rounds with
//      `rint` - half to even.  This kernel therefore divides in double too: an FP32 division followed by
//      `rintf` differs from the reference wherever the f32 quotient rounds across a .5 boundary.
//   3. The DEQUANTIZED value is `q * d16`, the fp16 scale, not `q * d32`.  The block stores fp16 and that is
//      what a reader multiplies by.
#include "strata/kernels/quantize_act.hpp"
#include "strata/common/rdna3_wave32_primitives.hpp"
#include "strata/core/hip_wave32_primitives.cuh"
#include "strata/kernels/quantize_act_dev.cuh"
#include "strata/kernels/swiglu.cuh"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int QK8_0 = 32;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
constexpr unsigned long long kWarpFullMask = 0xFFFFFFFFull;
#else
constexpr unsigned kWarpFullMask = 0xFFFFFFFFu;
#endif

#if defined(__gfx1101__) || defined(__HIP_PLATFORM_AMD__)
#define STRATA_QA_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
#define STRATA_QA_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T))
#endif

// Host+device consistent selector for warp-per-block Q8_0 kernel and its launch grid.
// Never gate launch geometry on device-only __gfx*__ macros (undefined in hipcc host pass).
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
#define STRATA_QA_WARP_Q8_0 1
#else
#define STRATA_QA_WARP_Q8_0 0
#endif

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_QA_DPP_WAVE32 1
#else
#define STRATA_QA_DPP_WAVE32 0
#endif

#if STRATA_QA_DPP_WAVE32 && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "quantize_act RDNA3/RDNA4 path requires Wave32");
#endif

inline bool qa_env_flag(const char* name, bool default_val = false) {
    const int state = strata::common::detail::env_flag_tristate(name);
    return state >= 0 ? (state == 1) : default_val;
}

inline bool shelf_norm_rope_enabled() noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return strata::common::detail::env_flag_tristate("STRATA_SHELF_NORM_ROPE") != 0;
#else
    return strata::common::detail::env_flag_tristate("STRATA_SHELF_NORM_ROPE") == 1;
#endif
}

__device__ __forceinline__ void qa_lds_barrier() {
    STRATA_HIP_LDS_BARRIER();
}

template <int O>
__device__ __forceinline__ int wave32_xor_i32(int x) {
#if STRATA_QA_DPP_WAVE32
    if constexpr (O == 16) {
        return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false);
    } else {
        static_assert(O == 1 || O == 2 || O == 4 || O == 8, "invalid DPP row_xmask");
        return __builtin_amdgcn_update_dpp(x, x, 0x160 | O, 0xF, 0xF, false);
    }
#else
    return __shfl_xor_sync(kWarpFullMask, x, O);
#endif
}

template <int O>
__device__ __forceinline__ float wave32_xor_f32(float v) {
    return __int_as_float(wave32_xor_i32<O>(__float_as_int(v)));
}

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, wave32_xor_f32<16>(v));
    v = fmaxf(v, wave32_xor_f32<8>(v));
    v = fmaxf(v, wave32_xor_f32<4>(v));
    v = fmaxf(v, wave32_xor_f32<2>(v));
    v = fmaxf(v, wave32_xor_f32<1>(v));
    return v;
}

__device__ __forceinline__ float wave32_max_sub8(float v) {
    v = fmaxf(v, wave32_xor_f32<4>(v));
    v = fmaxf(v, wave32_xor_f32<2>(v));
    v = fmaxf(v, wave32_xor_f32<1>(v));
    return v;
}

__device__ __forceinline__ float wave32_max_sub4(float v) {
    v = fmaxf(v, wave32_xor_f32<2>(v));
    v = fmaxf(v, wave32_xor_f32<1>(v));
    return v;
}

// THE fp16 CONVERSION LIVES IN `strata/kernels/f16_bits.hpp`, and this file used to carry its own copy.
//
// Round 198 found the private copy wrong in a way no fixture here could see: it tested `if (exp >= 31)` to
// detect an out-of-range exponent, which conflates an f32 INF/NAN (raw exponent 255) with a FINITE value too
// large for fp16.  Every finite overflow - 1e30, 65536, 1e45 - came back as a NaN instead of saturating to
// inf, and this file's fixture is O(1) throughout, so it passed.  A numpy-generated oracle caught it on its
// first run.  Three copies of a converter whose failure mode is silent wrong bits was two copies too many.

#if STRATA_QA_WARP_Q8_0
// HIP Wave32: coalesced 128-byte lane-parallel Q8_0 quantization (in-register DPP on RDNA3/RDNA4, shuffle fallback otherwise).
__global__ void STRATA_QA_LAUNCH_BOUNDS(128, 4) quantize_q8_0_kernel(const float* __restrict__ x, uint8_t* __restrict__ blocks,
                                     long long n_blocks) {
    const long long b = ((long long) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = (int) (threadIdx.x & 31);
    if (b >= n_blocks) return;
    const float xi = x[b * QK8_0 + lane];
    uint8_t* out = blocks + b * 34;
    const float amax = wave32_max(fmaxf(0.0f, fabsf(xi)));
    if (amax == 0.0f) {
        if (lane == 0) { out[0] = 0; out[1] = 0; }
        out[2 + lane] = 0;
        return;
    }
    const float d32 = amax / 127.0f;
    if (lane == 0) {
        const uint16_t d16bits = f16_from_f32(d32);
        out[0] = (uint8_t) (d16bits & 0xFF);
        out[1] = (uint8_t) (d16bits >> 8);
    }
    double q = rint((double) xi / (double) d32);
    if (q > 127.0) q = 127.0;
    if (q < -128.0) q = -128.0;
    out[2 + lane] = (uint8_t) (int8_t) (isfinite(q) ? q : 0.0);
}

// HIP Wave32 float4-vectorized Q8_0 quantization: 8 lanes/block (4 blocks/Wave32), 3-op DPP absmax, packed 32-bit store (bit-exact).
__global__ void STRATA_QA_LAUNCH_BOUNDS(128, 4) quantize_q8_0_vec4_kernel(const float* __restrict__ x, uint8_t* __restrict__ blocks,
                                          long long n_blocks) {
    const long long tid = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (((tid & ~31LL) >> 3) >= n_blocks) return;  // warp-uniform exit for safe shuffle/DPP
    const long long b = tid >> 3;
    const int sub = (int) (tid & 7);
    const bool active = b < n_blocks;
    const float4 v = active ? reinterpret_cast<const float4*>(x + b * QK8_0)[sub] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float local_max = fmaxf(fmaxf(0.0f, fabsf(v.x)), fmaxf(fabsf(v.y), fmaxf(fabsf(v.z), fabsf(v.w))));
    const float amax = wave32_max_sub8(local_max);
    if (!active) return;
    uint8_t* out = blocks + b * 34;
    if (amax == 0.0f) {
        if (sub == 0) { out[0] = 0; out[1] = 0; }
        const uint32_t zero4 = 0u;
        __builtin_memcpy(out + 2 + sub * 4, &zero4, 4);
        return;
    }
    const float d32 = amax / 127.0f;
    if (sub == 0) {
        const uint16_t d16bits = f16_from_f32(d32);
        out[0] = (uint8_t) (d16bits & 0xFF);
        out[1] = (uint8_t) (d16bits >> 8);
    }
    auto qbyte = [d32](float xi) -> uint32_t {
        double q = rint((double) xi / (double) d32);
        if (q > 127.0) q = 127.0;
        if (q < -128.0) q = -128.0;
        return (uint32_t) (uint8_t) (int8_t) (isfinite(q) ? q : 0.0);
    };
    const uint32_t packed = qbyte(v.x) | (qbyte(v.y) << 8) | (qbyte(v.z) << 16) | (qbyte(v.w) << 24);
    __builtin_memcpy(out + 2 + sub * 4, &packed, 4);
}
#else
__global__ void STRATA_QA_LAUNCH_BOUNDS(128, 2) quantize_q8_0_kernel(const float* __restrict__ x, uint8_t* __restrict__ blocks,
                                     long long n_blocks) {
    const long long b = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    quantize_q8_0_block(x + b * QK8_0, blocks + b * 34);
}
#endif

/// **THE HIT PATH'S QUANTIZER, AND IT EXISTS TO REPRODUCE `act_quant_q8_1` EXACTLY (R4.2h, round 331).**
///
/// The engine computes every routed expert twice.  MISSES go through `cpu/expert.cpp:138 act_quant_q8_1`
/// into the VNNI kernel; HITS went through `quantize_q8_0` above.  **Those are not the same quantization**,
/// and round 330 measured the difference with both real implementations linked
/// (`bench/micro/act_quant_parity.cu`):
///
///     int8 activations differing : 0 of 2560                       <- this rule's ties are measure-zero
///     chunks whose SCALE differs : 80 of 80, max rel 4.761e-04     <- 2^-11: fp32 vs the block's fp16
///
/// The scale is the difference that matters: `ActQ::scale` is `float` and the CPU kernel multiplies by it
/// (`expert.cpp:92`), while `row_dot_s2_q8` read `f16_at(xb)` out of the `block_q8_0`.  So this variant
/// writes the SAME 34-byte blocks (the kernel's indexing is unchanged) **and** a parallel fp32 scale array
/// carrying `d32` unrounded.
///
/// It also adopts the CPU's ROUNDING RULE - multiply by the reciprocal, round half AWAY FROM ZERO - rather
/// than this file's `rint`.  That is deliberate and it is the opposite of the direction the comment above
/// argues for.  `quantize_q8_0` was tuned to match **ggml's Q8_0 bytes**, which is right for the pack and for
/// `moe_hit_parity`.  This function's job is different: it must match **this engine's own CPU reference**,
/// because a hit and a miss for the same expert on the same layer have to produce the same number.  The CPU
/// path is the reference - C1 passes on it - so the hit path is brought to it, not the reverse.
__global__ void STRATA_QA_LAUNCH_BOUNDS(128, 2) quantize_q8_0_scaled_thread_kernel(const float* __restrict__ x, uint8_t* __restrict__ blocks,
                                                   float* __restrict__ scales, long long n_blocks) {
    const long long b = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    quantize_q8_0_scaled_block(x + b * QK8_0, blocks + b * 34, scales + b);
}

// A warp a block, lane i on value i: the block's |max| is a max over the same values (0 for none above it, as the
// serial scan from 0 through fmaxf), so every byte is the per-thread loop's.
__global__ void STRATA_QA_LAUNCH_BOUNDS(128, 4) quantize_q8_0_scaled_kernel(const float* __restrict__ x, uint8_t* __restrict__ blocks,
                                            float* __restrict__ scales, long long n_blocks) {
    const long long b = ((long long) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int i = (int) (threadIdx.x & 31);
    if (b >= n_blocks) return;
    const float xi = x[b * QK8_0 + i];
    uint8_t* out = blocks + b * 34;

    float amax = fmaxf(0.0f, fabsf(xi));
    amax = wave32_max(amax);
    // VERBATIM from `cpu/expert.cpp:144-145`, including the `amax > 0` guard, so the fp32 value written here
    // is bit-identical to the `s` the CPU path used.
    const float s = amax > 0.f ? amax / 127.f : 0.f;
    const float inv = s > 0.f ? 1.f / s : 0.f;
    if (i == 0) {
        scales[b] = s;
        const uint16_t d16bits = f16_from_f32(s);
        out[0] = (uint8_t) (d16bits & 0xFF);
        out[1] = (uint8_t) (d16bits >> 8);
    }
    // VERBATIM from `cpu/expert.cpp:159-162`: reciprocal multiply, then `t + copysign(0.5, t)` truncated
    // toward zero, which is `lround`'s rule - round half away from zero (NaN/Inf-guarded).
    const float t = xi * inv;
    const float r = isfinite(t) ? (t + (t >= 0.f ? 0.5f : -0.5f)) : 0.f;
    int v = (int) r;
    v = v < -127 ? -127 : (v > 127 ? 127 : v);
    out[2 + i] = (uint8_t) (int8_t) v;
}

__global__ void STRATA_QA_LAUNCH_BOUNDS(128, 4) quantize_q8_0_scaled_vec4_kernel(const float* __restrict__ x, uint8_t* __restrict__ blocks,
                                                 float* __restrict__ scales, long long n_blocks) {
    const long long tid = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (((tid & ~31LL) >> 3) >= n_blocks) return;  // warp-uniform exit for safe shuffle/DPP
    const long long b = tid >> 3;
    const int sub = (int) (tid & 7);
    const bool active = b < n_blocks;
    const float4 v = active ? reinterpret_cast<const float4*>(x + b * QK8_0)[sub] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float local_max = fmaxf(fmaxf(0.0f, fabsf(v.x)), fmaxf(fabsf(v.y), fmaxf(fabsf(v.z), fabsf(v.w))));
    const float amax = wave32_max_sub8(local_max);
    if (!active) return;
    uint8_t* out = blocks + b * 34;
    const float s = amax > 0.f ? amax / 127.f : 0.f;
    const float inv = s > 0.f ? 1.f / s : 0.f;
    if (sub == 0) {
        scales[b] = s;
        const uint16_t d16bits = f16_from_f32(s);
        out[0] = (uint8_t) (d16bits & 0xFF);
        out[1] = (uint8_t) (d16bits >> 8);
    }
    auto qbyte = [inv](float xi) -> uint32_t {
        const float t = xi * inv;
        const float r = isfinite(t) ? (t + (t >= 0.f ? 0.5f : -0.5f)) : 0.f;
        int q = (int) r;
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        return (uint32_t) (uint8_t) (int8_t) q;
    };
    const uint32_t packed = qbyte(v.x) | (qbyte(v.y) << 8) | (qbyte(v.z) << 16) | (qbyte(v.w) << 24);
    __builtin_memcpy(out + 2 + sub * 4, &packed, 4);
}

__global__ void STRATA_QA_LAUNCH_BOUNDS(128, 4) dequant_q8_0_kernel(const uint8_t* __restrict__ blocks, float* __restrict__ x,
                                    long long n_blocks) {
    const long long b = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const uint8_t* blk = blocks + b * 34;
    const uint16_t dbits = (uint16_t) (blk[0] | (blk[1] << 8));
    const float d = f32_from_f16(dbits);
    float* out = x + b * QK8_0;
#if defined(__HIP_PLATFORM_AMD__)
    if ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u) {
        float4* out4 = reinterpret_cast<float4*>(out);
#pragma unroll 4
        for (int i = 0; i < QK8_0 / 4; ++i) {
            uint32_t w;
            memcpy(&w, blk + 2 + i * 4, 4);
            out4[i] = make_float4((float) (int8_t) (w & 0xFFu) * d,
                                  (float) (int8_t) ((w >> 8) & 0xFFu) * d,
                                  (float) (int8_t) ((w >> 16) & 0xFFu) * d,
                                  (float) (int8_t) (w >> 24) * d);
        }
        return;
    }
#endif
    for (int i = 0; i < QK8_0; ++i) out[i] = (float) (int8_t) blk[2 + i] * d;
}

// ===================== Q8_K =====================
//
// `block_q8_K` = { float d ; int8_t qs[256] ; int16_t bsums[16] } = 292 bytes, no padding
// (`static_assert` in ggml-common.h).  QK_K = 256.

constexpr int QK_K = 256;
constexpr int Q8K_BYTES = 292;

// `nearest_int_dev` and the per-block quantizers live in `quantize_act_dev.cuh` (shared with the fused
// kernels); the comment that used to justify this copy is there.

__global__ void STRATA_QA_LAUNCH_BOUNDS(64, 4) quantize_q8_K_kernel(const float* __restrict__ x, uint8_t* __restrict__ blocks,
                                     long long n_blocks) {
    const long long b = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    quantize_q8_K_block(x + b * QK_K, blocks + b * Q8K_BYTES);
}

// Wave32-per-block float4 Q8_K quantizer: 32 lanes x 8 elems (two float4 loads), exact tie-preserving DPP max,
// packed aligned uint32_t qs stores, 1-op DPP xor1 bsums (100% bit-exact with quantize_q8_K_block).
__global__ void STRATA_QA_LAUNCH_BOUNDS(128, 4) quantize_q8_K_w32_kernel(const float* __restrict__ x, uint8_t* __restrict__ blocks,
                                         long long n_blocks) {
    const long long b = ((long long) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = (int) (threadIdx.x & 31);
    if (b >= n_blocks) return;
    const float4* x4 = reinterpret_cast<const float4*>(x + b * QK_K);
    const float4 v0 = x4[lane * 2];
    const float4 v1 = x4[lane * 2 + 1];
    const float vals[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    float amax = 0.0f;
    float maxv = 0.0f;
    int best_idx = QK_K;
    const int base = lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float ax = fabsf(vals[i]);
        if (ax > amax) {
            amax = ax;
            maxv = vals[i];
            best_idx = base + i;
        }
    }
    auto merge_dpp = [&](float o_amax, float o_maxv, int o_idx) {
        if (o_amax > amax || (o_amax == amax && o_idx < best_idx)) {
            amax = o_amax;
            maxv = o_maxv;
            best_idx = o_idx;
        }
    };
    merge_dpp(wave32_xor_f32<16>(amax), wave32_xor_f32<16>(maxv), wave32_xor_i32<16>(best_idx));
    merge_dpp(wave32_xor_f32<8>(amax), wave32_xor_f32<8>(maxv), wave32_xor_i32<8>(best_idx));
    merge_dpp(wave32_xor_f32<4>(amax), wave32_xor_f32<4>(maxv), wave32_xor_i32<4>(best_idx));
    merge_dpp(wave32_xor_f32<2>(amax), wave32_xor_f32<2>(maxv), wave32_xor_i32<2>(best_idx));
    merge_dpp(wave32_xor_f32<1>(amax), wave32_xor_f32<1>(maxv), wave32_xor_i32<1>(best_idx));

    uint8_t* out = blocks + b * Q8K_BYTES;
    uint32_t* qs32 = reinterpret_cast<uint32_t*>(out + 4);
    int16_t* bsums = reinterpret_cast<int16_t*>(out + 4 + QK_K);
    if (amax == 0.0f) {
        if (lane == 0) *reinterpret_cast<float*>(out) = 0.0f;
        qs32[lane * 2] = 0u;
        qs32[lane * 2 + 1] = 0u;
        if ((lane & 1) == 0) bsums[lane >> 1] = 0;
        return;
    }
    const float iscale = -127.0f / maxv;
    int8_t q[8];
    int sum8 = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int qi = nearest_int_dev(__fmul_rn(iscale, vals[i]));
        q[i] = (int8_t) min(127, qi);
        sum8 += (int) q[i];
    }
    qs32[lane * 2] = (uint32_t) (uint8_t) q[0] | ((uint32_t) (uint8_t) q[1] << 8) |
                     ((uint32_t) (uint8_t) q[2] << 16) | ((uint32_t) (uint8_t) q[3] << 24);
    qs32[lane * 2 + 1] = (uint32_t) (uint8_t) q[4] | ((uint32_t) (uint8_t) q[5] << 8) |
                         ((uint32_t) (uint8_t) q[6] << 16) | ((uint32_t) (uint8_t) q[7] << 24);
    const int sum16 = sum8 + wave32_xor_i32<1>(sum8);
    if ((lane & 1) == 0) bsums[lane >> 1] = (int16_t) sum16;
    if (lane == 0) *reinterpret_cast<float*>(out) = 1.0f / iscale;
}

__global__ void STRATA_QA_LAUNCH_BOUNDS(64, 4) dequant_q8_K_kernel(const uint8_t* __restrict__ blocks, float* __restrict__ x,
                                    long long n_blocks) {
    const long long b = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const uint8_t* blk = blocks + b * Q8K_BYTES;
    float d;
    memcpy(&d, blk, 4);
    const int8_t* qs = (const int8_t*) (blk + 4);
    float* out = x + b * QK_K;
#if defined(__HIP_PLATFORM_AMD__)
    if ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u) {
        float4* out4 = reinterpret_cast<float4*>(out);
#pragma unroll 4
        for (int i = 0; i < QK_K / 4; ++i) {
            uint32_t w;
            memcpy(&w, qs + i * 4, 4);
            out4[i] = make_float4((float) (int8_t) (w & 0xFFu) * d,
                                  (float) (int8_t) ((w >> 8) & 0xFFu) * d,
                                  (float) (int8_t) ((w >> 16) & 0xFFu) * d,
                                  (float) (int8_t) (w >> 24) * d);
        }
        return;
    }
#endif
    for (int i = 0; i < QK_K; ++i) out[i] = (float) qs[i] * d;
}

// ===================== fused silu(gate) * up + quantize =====================
//
// ONE kernel where two ran: `swiglu_kernel` wrote the products and the quantizer read them back.  The
// products land in `gate_out` exactly as the standalone kernels stored them and the blocks are the same
// bytes the standalone quantizers produced - the quantizer bodies (`quantize_act_dev.cuh`) run verbatim over
// the shared products.  The swilu is PARALLEL (one lane per element): the first version ran 32 exp calls
// serially per thread and measured SLOWER than the two kernels it replaced (M=8: +22.9%).
//
// `SwiluKind` selects the expression because the engine really has three (see `swiglu.cuh`); each is the
// verbatim expression of the standalone kernel that this replaces.

template <int KIND>
__device__ __forceinline__ float swilu_apply(float g, float u) {
    if constexpr (KIND == 0) return swilu_legacy(g, u);
    else if constexpr (KIND == 1) return swilu_fast(g, u);
    else return swilu_native(g, u);
}

// One WARP per 32-element block of pairs: lane j computes pair j (parallel exp), the products stage through
// shared memory, then the quantizer body runs on them exactly as `quantize_q8_0_kernel` did.
template <int KIND, bool SCALED>
__global__ void STRATA_QA_LAUNCH_BOUNDS(128, 4) swilu_quantize_q8_0_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                           float* __restrict__ gate_out, uint8_t* __restrict__ blocks,
                                           float* __restrict__ scales, long long n_blocks) {
#if STRATA_QA_DPP_WAVE32
    // gfx1101 Wave32: zero-LDS, zero-barrier lane-parallel DPP quantization (bit-exact).
    const int warps_per_block = (int) (blockDim.x >> 5);
    const long long b = (long long) blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const long long i0 = b * Q8_0_BLOCK;
    const float v = swilu_apply<KIND>(gate[i0 + lane], up[i0 + lane]);
    gate_out[i0 + lane] = v;
    uint8_t* out = blocks + b * 34;
    const float amax = wave32_max(fmaxf(0.0f, fabsf(v)));
    if constexpr (SCALED) {
        const float s = amax > 0.f ? amax / 127.f : 0.f;
        const float inv = s > 0.f ? 1.f / s : 0.f;
        if (lane == 0) {
            scales[b] = s;
            const uint16_t d16bits = f16_from_f32(s);
            out[0] = (uint8_t) (d16bits & 0xFF);
            out[1] = (uint8_t) (d16bits >> 8);
        }
        const float t = v * inv;
        const float r = isfinite(t) ? (t + (t >= 0.f ? 0.5f : -0.5f)) : 0.f;
        int q = (int) r;
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        out[2 + lane] = (uint8_t) (int8_t) q;
    } else {
        if (amax == 0.0f) {
            if (lane == 0) { out[0] = 0; out[1] = 0; }
            out[2 + lane] = 0;
            return;
        }
        const float d32 = amax / 127.0f;
        if (lane == 0) {
            const uint16_t d16bits = f16_from_f32(d32);
            out[0] = (uint8_t) (d16bits & 0xFF);
            out[1] = (uint8_t) (d16bits >> 8);
        }
        double q = rint((double) v / (double) d32);
        if (q > 127.0) q = 127.0;
        if (q < -128.0) q = -128.0;
        out[2 + lane] = (uint8_t) (int8_t) (isfinite(q) ? q : 0.0);
    }
#else
    __shared__ __align__(16) float p[4][Q8_0_BLOCK];                     // one row per warp (4 warps per block)
    const int warps_per_block = (int) (blockDim.x >> 5);
    const long long b = (long long) blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (b >= n_blocks) return;
    const long long i0 = b * Q8_0_BLOCK;
    const float v = swilu_apply<KIND>(gate[i0 + lane], up[i0 + lane]);
    gate_out[i0 + lane] = v;
    p[warp][lane] = v;
    __syncwarp();
    if (lane == 0) {
        if constexpr (SCALED) quantize_q8_0_scaled_block(p[warp], blocks + b * 34, scales + b);
        else quantize_q8_0_block(p[warp], blocks + b * 34);
    }
#endif
}

// Shelf Wave32 float4 fused silu(gate)*up + Q8_0: 8 lanes/block (4 blocks/Wave32), 128-bit float4 loads/stores,
// 3-op DPP wave32_max_sub8, packed 32-bit qs store, zero LDS, zero barriers (100% bit-exact).
template <int KIND, bool SCALED>
__global__ void STRATA_QA_LAUNCH_BOUNDS(128, 4) swilu_quantize_q8_0_vec4_kernel(
    const float* __restrict__ gate, const float* __restrict__ up,
    float* __restrict__ gate_out, uint8_t* __restrict__ blocks,
    float* __restrict__ scales, long long n_blocks) {
    const long long tid = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (((tid & ~31LL) >> 3) >= n_blocks) return;  // warp-uniform exit for safe DPP/shuffle
    const long long b = tid >> 3;
    const int sub = (int) (tid & 7);
    const bool active = b < n_blocks;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active) {
        const float4 g = reinterpret_cast<const float4*>(gate + b * Q8_0_BLOCK)[sub];
        const float4 u = reinterpret_cast<const float4*>(up + b * Q8_0_BLOCK)[sub];
        v = make_float4(swilu_apply<KIND>(g.x, u.x), swilu_apply<KIND>(g.y, u.y),
                        swilu_apply<KIND>(g.z, u.z), swilu_apply<KIND>(g.w, u.w));
        reinterpret_cast<float4*>(gate_out + b * Q8_0_BLOCK)[sub] = v;
    }
    const float local_max = fmaxf(fmaxf(0.0f, fabsf(v.x)), fmaxf(fabsf(v.y), fmaxf(fabsf(v.z), fabsf(v.w))));
    const float amax = wave32_max_sub8(local_max);
    if (!active) return;
    uint8_t* out = blocks + b * 34;
    if constexpr (SCALED) {
        const float s = amax > 0.f ? amax / 127.f : 0.f;
        const float inv = s > 0.f ? 1.f / s : 0.f;
        if (sub == 0) {
            scales[b] = s;
            const uint16_t d16bits = f16_from_f32(s);
            out[0] = (uint8_t) (d16bits & 0xFF);
            out[1] = (uint8_t) (d16bits >> 8);
        }
        auto qbyte = [inv](float xi) -> uint32_t {
            const float t = xi * inv;
            const float r = isfinite(t) ? (t + (t >= 0.f ? 0.5f : -0.5f)) : 0.f;
            int q = (int) r;
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
            return (uint32_t) (uint8_t) (int8_t) q;
        };
        const uint32_t packed = qbyte(v.x) | (qbyte(v.y) << 8) | (qbyte(v.z) << 16) | (qbyte(v.w) << 24);
        __builtin_memcpy(out + 2 + sub * 4, &packed, 4);
    } else {
        if (amax == 0.0f) {
            if (sub == 0) { out[0] = 0; out[1] = 0; }
            const uint32_t zero4 = 0u;
            __builtin_memcpy(out + 2 + sub * 4, &zero4, 4);
            return;
        }
        const float d32 = amax / 127.0f;
        if (sub == 0) {
            const uint16_t d16bits = f16_from_f32(d32);
            out[0] = (uint8_t) (d16bits & 0xFF);
            out[1] = (uint8_t) (d16bits >> 8);
        }
        auto qbyte = [d32](float xi) -> uint32_t {
            double q = rint((double) xi / (double) d32);
            if (q > 127.0) q = 127.0;
            if (q < -128.0) q = -128.0;
            return (uint32_t) (uint8_t) (int8_t) (isfinite(q) ? q : 0.0);
        };
        const uint32_t packed = qbyte(v.x) | (qbyte(v.y) << 8) | (qbyte(v.z) << 16) | (qbyte(v.w) << 24);
        __builtin_memcpy(out + 2 + sub * 4, &packed, 4);
    }
}

// Shelf Wave32 float4 fused silu(gate)*up + Q8_K: 1 Wave32 per 256-elem block (4 blocks/CTA),
// two 128-bit float4 loads of gate & up, zero LDS, zero barrier, tie-preserving DPP max, 1-op xor1 bsums.
template <int KIND>
__global__ void STRATA_QA_LAUNCH_BOUNDS(128, 4) swilu_quantize_q8_K_w32_kernel(
    const float* __restrict__ gate, const float* __restrict__ up,
    float* __restrict__ gate_out, uint8_t* __restrict__ blocks, long long n_blocks) {
    const long long b = ((long long) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = (int) (threadIdx.x & 31);
    if (b >= n_blocks) return;
    const float4* g4 = reinterpret_cast<const float4*>(gate + b * QK_K);
    const float4* u4 = reinterpret_cast<const float4*>(up + b * QK_K);
    float4* go4 = reinterpret_cast<float4*>(gate_out + b * QK_K);
    const float4 gv0 = g4[lane * 2], gv1 = g4[lane * 2 + 1];
    const float4 uv0 = u4[lane * 2], uv1 = u4[lane * 2 + 1];
    const float4 r0 = make_float4(swilu_apply<KIND>(gv0.x, uv0.x), swilu_apply<KIND>(gv0.y, uv0.y),
                                  swilu_apply<KIND>(gv0.z, uv0.z), swilu_apply<KIND>(gv0.w, uv0.w));
    const float4 r1 = make_float4(swilu_apply<KIND>(gv1.x, uv1.x), swilu_apply<KIND>(gv1.y, uv1.y),
                                  swilu_apply<KIND>(gv1.z, uv1.z), swilu_apply<KIND>(gv1.w, uv1.w));
    go4[lane * 2] = r0;
    go4[lane * 2 + 1] = r1;
    const float vals[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
    float amax = 0.0f, maxv = 0.0f;
    int best_idx = QK_K;
    const int base = lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float ax = fabsf(vals[i]);
        if (ax > amax) { amax = ax; maxv = vals[i]; best_idx = base + i; }
    }
    auto merge_dpp = [&](float o_amax, float o_maxv, int o_idx) {
        if (o_amax > amax || (o_amax == amax && o_idx < best_idx)) {
            amax = o_amax; maxv = o_maxv; best_idx = o_idx;
        }
    };
    merge_dpp(wave32_xor_f32<16>(amax), wave32_xor_f32<16>(maxv), wave32_xor_i32<16>(best_idx));
    merge_dpp(wave32_xor_f32<8>(amax), wave32_xor_f32<8>(maxv), wave32_xor_i32<8>(best_idx));
    merge_dpp(wave32_xor_f32<4>(amax), wave32_xor_f32<4>(maxv), wave32_xor_i32<4>(best_idx));
    merge_dpp(wave32_xor_f32<2>(amax), wave32_xor_f32<2>(maxv), wave32_xor_i32<2>(best_idx));
    merge_dpp(wave32_xor_f32<1>(amax), wave32_xor_f32<1>(maxv), wave32_xor_i32<1>(best_idx));

    uint8_t* out = blocks + b * Q8K_BYTES;
    uint32_t* qs32 = reinterpret_cast<uint32_t*>(out + 4);
    int16_t* bsums = reinterpret_cast<int16_t*>(out + 4 + QK_K);
    if (amax == 0.0f) {
        if (lane == 0) *reinterpret_cast<float*>(out) = 0.0f;
        qs32[lane * 2] = 0u;
        qs32[lane * 2 + 1] = 0u;
        if ((lane & 1) == 0) bsums[lane >> 1] = 0;
        return;
    }
    const float iscale = -127.0f / maxv;
    int8_t q[8];
    int sum8 = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int qi = nearest_int_dev(__fmul_rn(iscale, vals[i]));
        q[i] = (int8_t) min(127, qi);
        sum8 += (int) q[i];
    }
    qs32[lane * 2] = (uint32_t) (uint8_t) q[0] | ((uint32_t) (uint8_t) q[1] << 8) |
                     ((uint32_t) (uint8_t) q[2] << 16) | ((uint32_t) (uint8_t) q[3] << 24);
    qs32[lane * 2 + 1] = (uint32_t) (uint8_t) q[4] | ((uint32_t) (uint8_t) q[5] << 8) |
                         ((uint32_t) (uint8_t) q[6] << 16) | ((uint32_t) (uint8_t) q[7] << 24);
    const int sum16 = sum8 + wave32_xor_i32<1>(sum8);
    if ((lane & 1) == 0) bsums[lane >> 1] = (int16_t) sum16;
    if (lane == 0) *reinterpret_cast<float*>(out) = 1.0f / iscale;
}

// The same for the Q8_K contract (the shared expert's down projection): one warp per 256-element block,
// lane j taking pairs j, j+32, ... so the 256 exp calls spread over the warp.
template <int KIND>
__global__ void STRATA_QA_LAUNCH_BOUNDS(64, 4) swilu_quantize_q8_K_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                           float* __restrict__ gate_out, uint8_t* __restrict__ blocks,
                                           long long n_blocks) {
#if defined(__HIP_PLATFORM_AMD__)
    __shared__ __align__(16) float p[2][QK_K + 1];                       // +1 bank-conflict-free LDS padding on gfx1101
    const int warps_per_block = (int) (blockDim.x >> 5);
    const long long b = (long long) blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (b < n_blocks) {
        const long long i0 = b * QK_K;
#pragma unroll
        for (int j = lane; j < QK_K; j += 32) {
            const float v = swilu_apply<KIND>(gate[i0 + j], up[i0 + j]);
            gate_out[i0 + j] = v;
            p[warp][j] = v;
        }
    }
    qa_lds_barrier();  // WGP-safe LDS-only barrier (no early warp return before barrier)
    if (b < n_blocks && lane == 0) quantize_q8_K_block(p[warp], blocks + b * Q8K_BYTES);
#else
    __shared__ __align__(16) float p[2][QK_K];                           // one row per warp (2 warps per block)
    const int warps_per_block = (int) (blockDim.x >> 5);
    const long long b = (long long) blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (b >= n_blocks) return;
    const long long i0 = b * QK_K;
    for (int j = lane; j < QK_K; j += 32) {
        const float v = swilu_apply<KIND>(gate[i0 + j], up[i0 + j]);
        gate_out[i0 + j] = v;
        p[warp][j] = v;
    }
    __syncwarp();
    if (lane == 0) quantize_q8_K_block(p[warp], blocks + b * Q8K_BYTES);
#endif
}

void require_multiple(const char* what, int64_t n, int mult) {
    if (n % mult != 0) {
        std::fprintf(stderr, "%s: n %lld is not a multiple of %d\n", what, (long long) n, mult);
        std::exit(1);
    }
}

void check_launch(const char* what, void* stream) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s launch: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
    if (stream == nullptr) {
        const cudaError_t se = cudaDeviceSynchronize();
        if (se != cudaSuccess) {
            std::fprintf(stderr, "%s sync: %s\n", what, cudaGetErrorString(se));
            std::exit(1);
        }
    }
}

template <int KIND>
void swilu_quantize_q8_0_launch(const float* gate, const float* up, float* gate_out, int64_t n, uint8_t* blocks,
                                float* scales, void* stream) {
    const long long nb = n / QK8_0;
    const int threads = 128;                                 // 4 warps = 4 blocks of 32 pairs
    const bool use_vec4 = STRATA_QA_WARP_Q8_0 && shelf_norm_rope_enabled() && qa_env_flag("STRATA_QA_VEC4", true) &&
                          ((reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(up) |
                            reinterpret_cast<uintptr_t>(gate_out)) & 15u) == 0u;
    if (use_vec4) {
        const unsigned grid = (unsigned) ((nb * 8 + threads - 1) / threads);
        if (scales != nullptr)
            swilu_quantize_q8_0_vec4_kernel<KIND, true><<<grid, threads, 0, (cudaStream_t) stream>>>(
                gate, up, gate_out, blocks, scales, nb);
        else
            swilu_quantize_q8_0_vec4_kernel<KIND, false><<<grid, threads, 0, (cudaStream_t) stream>>>(
                gate, up, gate_out, blocks, nullptr, nb);
    } else {
        const unsigned grid = (unsigned) ((nb + 3) / 4);
        if (scales != nullptr)
            swilu_quantize_q8_0_kernel<KIND, true><<<grid, threads, 0, (cudaStream_t) stream>>>(
                gate, up, gate_out, blocks, scales, nb);
        else
            swilu_quantize_q8_0_kernel<KIND, false><<<grid, threads, 0, (cudaStream_t) stream>>>(
                gate, up, gate_out, blocks, nullptr, nb);
    }
    check_launch("swilu_quantize_q8_0", stream);
}

void swilu_quantize_q8_0_dispatch(const float* gate, const float* up, float* gate_out, int64_t n, int swilu_kind,
                                  uint8_t* blocks, float* scales, void* stream) {
    switch (swilu_kind) {
        case 0: swilu_quantize_q8_0_launch<0>(gate, up, gate_out, n, blocks, scales, stream); break;
        case 1: swilu_quantize_q8_0_launch<1>(gate, up, gate_out, n, blocks, scales, stream); break;
        default: swilu_quantize_q8_0_launch<2>(gate, up, gate_out, n, blocks, scales, stream); break;
    }
}

// ===================== every activation image of x in ONE pass =====================
//
// The layer start quantized `x` with two or three kernels (Q8_0, Q8_K, bf16) - three reads of the same
// buffer and three launches, per layer.  One kernel here produces whichever images the caller asks for;
// every image's bytes are what its standalone kernel produced (the per-block math is shared, and each block
// reads the same `x` values).  Null pointers skip that image.
__global__ void STRATA_QA_LAUNCH_BOUNDS(128, 2) quantize_images_kernel(const float* __restrict__ x, uint8_t* __restrict__ b80,
                                       uint8_t* __restrict__ bK, uint16_t* __restrict__ b16, long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    const long long nb80 = n / Q8_0_BLOCK;                       // 32-element blocks
    if (i < nb80) {
        if (b80 != nullptr) quantize_q8_0_block(x + i * Q8_0_BLOCK, b80 + i * Q8_0_BLOCK_BYTES);
        if (b16 != nullptr)
            for (int j = 0; j < Q8_0_BLOCK; ++j) b16[i * Q8_0_BLOCK + j] = bf16_from_f32(x[i * Q8_0_BLOCK + j]);
    }
    // q8_K blocks are 256 wide: the thread whose 32-block starts a super-block computes it (256 values in
    // one thread, exactly as `quantize_q8_K_kernel` did).
    if (bK != nullptr && (i % (Q8_K_BLOCK / Q8_0_BLOCK)) == 0) {
        const long long k = i / (Q8_K_BLOCK / Q8_0_BLOCK);
        if (i < nb80 && k < n / Q8_K_BLOCK) quantize_q8_K_block(x + k * Q8_K_BLOCK, bK + k * Q8_K_BLOCK_BYTES);
    }
}

// Device helper: emit Q8_0 (4 lanes/block), Q8_K (32 lanes/block), and BF16 (128-bit uint4) from
// 8 register-resident floats per Wave32 lane (256 floats/Wave32, zero LDS, zero barriers, bit-exact).
__device__ __forceinline__ void emit_images_from_wave32_regs(
    const float4 v0, const float4 v1, int lane, long long super_blk,
    uint8_t* __restrict__ b80, uint8_t* __restrict__ bK, uint16_t* __restrict__ b16) {
    const float vals[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};

    if (b16 != nullptr) {
        uint4 packed16 = make_uint4(
            (uint32_t) bf16_from_f32(v0.x) | ((uint32_t) bf16_from_f32(v0.y) << 16),
            (uint32_t) bf16_from_f32(v0.z) | ((uint32_t) bf16_from_f32(v0.w) << 16),
            (uint32_t) bf16_from_f32(v1.x) | ((uint32_t) bf16_from_f32(v1.y) << 16),
            (uint32_t) bf16_from_f32(v1.z) | ((uint32_t) bf16_from_f32(v1.w) << 16));
        uint16_t* dst16 = b16 + super_blk * QK_K + lane * 8;
        if ((reinterpret_cast<uintptr_t>(dst16) & 15u) == 0u) {
            *reinterpret_cast<uint4*>(dst16) = packed16;
        } else {
            __builtin_memcpy(dst16, &packed16, 16);
        }
    }

    if (b80 != nullptr) {
        // 4 lanes x 8 elems = 32 elems = 1 Q8_0 block (8 Q8_0 blocks per Wave32)
        const int sub4 = lane & 3;
        const long long q80_idx = super_blk * 8 + (lane >> 2);
        float lmax = fmaxf(fmaxf(0.0f, fabsf(v0.x)), fmaxf(fabsf(v0.y), fmaxf(fabsf(v0.z), fabsf(v0.w))));
        lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float amax80 = wave32_max_sub4(lmax);
        uint8_t* out80 = b80 + q80_idx * Q8_0_BLOCK_BYTES;
        if (amax80 == 0.0f) {
            if (sub4 == 0) { out80[0] = 0; out80[1] = 0; }
            const uint64_t zero8 = 0ull;
            __builtin_memcpy(out80 + 2 + sub4 * 8, &zero8, 8);
        } else {
            const float d32 = amax80 / 127.0f;
            if (sub4 == 0) {
                const uint16_t d16bits = f16_from_f32(d32);
                out80[0] = (uint8_t) (d16bits & 0xFF);
                out80[1] = (uint8_t) (d16bits >> 8);
            }
            auto qbyte = [d32](float xi) -> uint32_t {
                double q = rint((double) xi / (double) d32);
                if (q > 127.0) q = 127.0;
                if (q < -128.0) q = -128.0;
                return (uint32_t) (uint8_t) (int8_t) (isfinite(q) ? q : 0.0);
            };
            const uint32_t p0 = qbyte(v0.x) | (qbyte(v0.y) << 8) | (qbyte(v0.z) << 16) | (qbyte(v0.w) << 24);
            const uint32_t p1 = qbyte(v1.x) | (qbyte(v1.y) << 8) | (qbyte(v1.z) << 16) | (qbyte(v1.w) << 24);
            __builtin_memcpy(out80 + 2 + sub4 * 8, &p0, 4);
            __builtin_memcpy(out80 + 2 + sub4 * 8 + 4, &p1, 4);
        }
    }

    if (bK != nullptr) {
        float amax = 0.0f, maxv = 0.0f;
        int best_idx = QK_K;
        const int base = lane * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float ax = fabsf(vals[i]);
            if (ax > amax) { amax = ax; maxv = vals[i]; best_idx = base + i; }
        }
        auto merge_dpp = [&](float o_amax, float o_maxv, int o_idx) {
            if (o_amax > amax || (o_amax == amax && o_idx < best_idx)) {
                amax = o_amax; maxv = o_maxv; best_idx = o_idx;
            }
        };
        merge_dpp(wave32_xor_f32<16>(amax), wave32_xor_f32<16>(maxv), wave32_xor_i32<16>(best_idx));
        merge_dpp(wave32_xor_f32<8>(amax), wave32_xor_f32<8>(maxv), wave32_xor_i32<8>(best_idx));
        merge_dpp(wave32_xor_f32<4>(amax), wave32_xor_f32<4>(maxv), wave32_xor_i32<4>(best_idx));
        merge_dpp(wave32_xor_f32<2>(amax), wave32_xor_f32<2>(maxv), wave32_xor_i32<2>(best_idx));
        merge_dpp(wave32_xor_f32<1>(amax), wave32_xor_f32<1>(maxv), wave32_xor_i32<1>(best_idx));

        uint8_t* outK = bK + super_blk * Q8K_BYTES;
        uint32_t* qs32 = reinterpret_cast<uint32_t*>(outK + 4);
        int16_t* bsums = reinterpret_cast<int16_t*>(outK + 4 + QK_K);
        if (amax == 0.0f) {
            if (lane == 0) *reinterpret_cast<float*>(outK) = 0.0f;
            qs32[lane * 2] = 0u;
            qs32[lane * 2 + 1] = 0u;
            if ((lane & 1) == 0) bsums[lane >> 1] = 0;
        } else {
            const float iscale = -127.0f / maxv;
            int8_t q[8];
            int sum8 = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int qi = nearest_int_dev(__fmul_rn(iscale, vals[i]));
                q[i] = (int8_t) min(127, qi);
                sum8 += (int) q[i];
            }
            qs32[lane * 2] = (uint32_t) (uint8_t) q[0] | ((uint32_t) (uint8_t) q[1] << 8) |
                             ((uint32_t) (uint8_t) q[2] << 16) | ((uint32_t) (uint8_t) q[3] << 24);
            qs32[lane * 2 + 1] = (uint32_t) (uint8_t) q[4] | ((uint32_t) (uint8_t) q[5] << 8) |
                                 ((uint32_t) (uint8_t) q[6] << 16) | ((uint32_t) (uint8_t) q[7] << 24);
            const int sum16 = sum8 + wave32_xor_i32<1>(sum8);
            if ((lane & 1) == 0) bsums[lane >> 1] = (int16_t) sum16;
            if (lane == 0) *reinterpret_cast<float*>(outK) = 1.0f / iscale;
        }
    }
}

// Shelf Wave32 float4 quantize_act_images: 1 Wave32 per 256-elem super-block (4 blocks/CTA), zero LDS/barriers.
__global__ void STRATA_QA_LAUNCH_BOUNDS(128, 4) quantize_images_w32_kernel(
    const float* __restrict__ x, uint8_t* __restrict__ b80, uint8_t* __restrict__ bK,
    uint16_t* __restrict__ b16, long long n_super) {
    const long long sb = ((long long) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = (int) (threadIdx.x & 31);
    if (sb >= n_super) return;
    const float4* x4 = reinterpret_cast<const float4*>(x + sb * QK_K);
    emit_images_from_wave32_regs(x4[lane * 2], x4[lane * 2 + 1], lane, sb, b80, bK, b16);
}

// Shelf `launch_boundary_fast.hip` port: fused residual-add + RMSNorm + activation images (Q8_0/Q8_K/BF16).
// 1 CTA (256 threads = 8 Wave32s) per row; each Wave32 processes 256-elem super-blocks (2x float4/lane),
// register-caching up to 4 super-blocks/wave (= 8192 cols/row) so HBM is read ONCE.
__global__ void STRATA_QA_LAUNCH_BOUNDS(256, 2) residual_rms_norm_quantize_images_w32_kernel(
    const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ gamma,
    float* __restrict__ residual_out, float* __restrict__ norm_out,
    uint8_t* __restrict__ b80, uint8_t* __restrict__ bK, uint16_t* __restrict__ b16,
    int n_cols, float eps) {
    constexpr int kWaves = 8;
    constexpr int kSuperCap = 4;  // 4 * 8 waves * 256 = 8192 cols register-cached
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const long long row = blockIdx.x;
    const int n_super = n_cols >> 8;  // n_cols / 256

    const float4* a4 = reinterpret_cast<const float4*>(a + row * n_cols);
    const float4* b4 = b ? reinterpret_cast<const float4*>(b + row * n_cols) : nullptr;
    const float4* g4 = gamma ? reinterpret_cast<const float4*>(gamma) : nullptr;
    float4* res4 = residual_out ? reinterpret_cast<float4*>(residual_out + row * n_cols) : nullptr;
    float4* nrm4 = norm_out ? reinterpret_cast<float4*>(norm_out + row * n_cols) : nullptr;

    float4 cache0[kSuperCap], cache1[kSuperCap];
    const bool cached = (n_super <= kWaves * kSuperCap);
    float sum0 = 0.0f, sum1 = 0.0f;
    int slot = 0;
    for (int sb = wave; sb < n_super; sb += kWaves, ++slot) {
        const int idx0 = (sb << 6) + lane * 2;
        float4 v0 = a4[idx0];
        float4 v1 = a4[idx0 + 1];
        if (b4 != nullptr) {
            const float4 u0 = b4[idx0], u1 = b4[idx0 + 1];
            v0 = make_float4(v0.x + u0.x, v0.y + u0.y, v0.z + u0.z, v0.w + u0.w);
            v1 = make_float4(v1.x + u1.x, v1.y + u1.y, v1.z + u1.z, v1.w + u1.w);
        }
        if (res4 != nullptr) { res4[idx0] = v0; res4[idx0 + 1] = v1; }
        if (cached && slot < kSuperCap) { cache0[slot] = v0; cache1[slot] = v1; }
        sum0 = fmaf(v0.x, v0.x, sum0); sum1 = fmaf(v0.y, v0.y, sum1);
        sum0 = fmaf(v0.z, v0.z, sum0); sum1 = fmaf(v0.w, v0.w, sum1);
        sum0 = fmaf(v1.x, v1.x, sum0); sum1 = fmaf(v1.y, v1.y, sum1);
        sum0 = fmaf(v1.z, v1.z, sum0); sum1 = fmaf(v1.w, v1.w, sum1);
    }

    __shared__ __align__(16) float wave_sums[kWaves];
    float wsum = strata::core::wave32_reduce_sum_f32(sum0 + sum1);
    if (lane == 0) wave_sums[wave] = wsum;
    qa_lds_barrier();
    const float total = strata::core::wave32_reduce_sum_f32(lane < kWaves ? wave_sums[lane] : 0.0f);
    const float denom = total / float(n_cols) + eps;
    const float inv = (denom > 0.0f && isfinite(denom)) ? rsqrtf(denom) : 0.0f;

    slot = 0;
    const long long row_super_base = row * n_super;
    for (int sb = wave; sb < n_super; sb += kWaves, ++slot) {
        const int idx0 = (sb << 6) + lane * 2;
        float4 v0, v1;
        if (cached && slot < kSuperCap) {
            v0 = cache0[slot]; v1 = cache1[slot];
        } else if (res4 != nullptr) {
            v0 = res4[idx0]; v1 = res4[idx0 + 1];
        } else {
            v0 = a4[idx0]; v1 = a4[idx0 + 1];
            if (b4 != nullptr) {
                const float4 u0 = b4[idx0], u1 = b4[idx0 + 1];
                v0 = make_float4(v0.x + u0.x, v0.y + u0.y, v0.z + u0.z, v0.w + u0.w);
                v1 = make_float4(v1.x + u1.x, v1.y + u1.y, v1.z + u1.z, v1.w + u1.w);
            }
        }
        if (g4 != nullptr) {
            const float4 gm0 = __ldg(g4 + idx0), gm1 = __ldg(g4 + idx0 + 1);
            v0 = make_float4((inv * v0.x) * gm0.x, (inv * v0.y) * gm0.y, (inv * v0.z) * gm0.z, (inv * v0.w) * gm0.w);
            v1 = make_float4((inv * v1.x) * gm1.x, (inv * v1.y) * gm1.y, (inv * v1.z) * gm1.z, (inv * v1.w) * gm1.w);
        } else {
            v0 = make_float4(inv * v0.x, inv * v0.y, inv * v0.z, inv * v0.w);
            v1 = make_float4(inv * v1.x, inv * v1.y, inv * v1.z, inv * v1.w);
        }
        if (nrm4 != nullptr) { nrm4[idx0] = v0; nrm4[idx0 + 1] = v1; }
        if (b80 != nullptr || bK != nullptr || b16 != nullptr) {
            emit_images_from_wave32_regs(v0, v1, lane, row_super_base + sb, b80, bK, b16);
        }
    }
}

}  // namespace

void swilu_quantize_q8_0(const float* gate, const float* up, float* gate_out, int64_t n, int swilu_kind,
                         uint8_t* blocks, void* stream) {
    if (n <= 0) return;
    require_multiple("swilu_quantize_q8_0", n, QK8_0);
    swilu_quantize_q8_0_dispatch(gate, up, gate_out, n, swilu_kind, blocks, nullptr, stream);
}

void swilu_quantize_q8_0_scaled(const float* gate, const float* up, float* gate_out, int64_t n, int swilu_kind,
                                uint8_t* blocks, float* scales, void* stream) {
    if (n <= 0) return;
    require_multiple("swilu_quantize_q8_0_scaled", n, QK8_0);
    if (scales == nullptr) {
        std::fprintf(stderr, "swilu_quantize_q8_0_scaled: scales is null\n");
        std::exit(1);
    }
    swilu_quantize_q8_0_dispatch(gate, up, gate_out, n, swilu_kind, blocks, scales, stream);
}

void swilu_quantize_q8_K(const float* gate, const float* up, float* gate_out, int64_t n, int swilu_kind,
                         uint8_t* blocks, void* stream) {
    if (n <= 0) return;
    require_multiple("swilu_quantize_q8_K", n, QK_K);
    const long long nb = n / QK_K;
    const bool use_w32 = STRATA_QA_WARP_Q8_0 && shelf_norm_rope_enabled() && qa_env_flag("STRATA_Q8K_WAVE32", true) &&
                         ((reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(up) |
                           reinterpret_cast<uintptr_t>(gate_out)) & 15u) == 0u &&
                         (reinterpret_cast<uintptr_t>(blocks) & 3u) == 0u;
    if (use_w32) {
        const int threads = 128;                             // 4 Wave32s = 4 Q8_K blocks per CTA, zero LDS
        const unsigned grid = (unsigned) ((nb + 3) / 4);
        switch (swilu_kind) {
            case 0: swilu_quantize_q8_K_w32_kernel<0><<<grid, threads, 0, (cudaStream_t) stream>>>(gate, up, gate_out, blocks, nb); break;
            case 1: swilu_quantize_q8_K_w32_kernel<1><<<grid, threads, 0, (cudaStream_t) stream>>>(gate, up, gate_out, blocks, nb); break;
            default: swilu_quantize_q8_K_w32_kernel<2><<<grid, threads, 0, (cudaStream_t) stream>>>(gate, up, gate_out, blocks, nb); break;
        }
    } else {
        const int threads = 64;                              // 2 warps = 2 blocks of 256 pairs
        const unsigned grid = (unsigned) ((nb + 1) / 2);
        switch (swilu_kind) {
            case 0: swilu_quantize_q8_K_kernel<0><<<grid, threads, 0, (cudaStream_t) stream>>>(gate, up, gate_out, blocks, nb); break;
            case 1: swilu_quantize_q8_K_kernel<1><<<grid, threads, 0, (cudaStream_t) stream>>>(gate, up, gate_out, blocks, nb); break;
            default: swilu_quantize_q8_K_kernel<2><<<grid, threads, 0, (cudaStream_t) stream>>>(gate, up, gate_out, blocks, nb); break;
        }
    }
    check_launch("swilu_quantize_q8_K", stream);
}

void quantize_q8_0(const float* x, uint8_t* blocks, int64_t n, void* stream) {
    if (n <= 0) return;
    require_multiple("quantize_q8_0", n, QK8_0);
    const long long nb = n / QK8_0;
    const int threads = 128;
#if STRATA_QA_WARP_Q8_0
    if ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u && qa_env_flag("STRATA_QA_VEC4", true)) {
        const unsigned grid = (unsigned) ((nb * 8 + threads - 1) / threads);
        quantize_q8_0_vec4_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(x, blocks, nb);
    } else {
        const unsigned grid = (unsigned) ((nb + 3) / 4);
        quantize_q8_0_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(x, blocks, nb);
    }
#else
    const unsigned grid = (unsigned) ((nb + threads - 1) / threads);
    quantize_q8_0_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(x, blocks, nb);
#endif
    check_launch("quantize_q8_0", stream);
}

/// See `quantize_q8_0_scaled_kernel`.  Writes the same 34-byte `block_q8_0` layout as `quantize_q8_0`, plus
/// `scales[n/32]` carrying the fp32 `s` the CPU path used - so a hit can be computed with the CPU's
/// multiplier instead of the block's fp16 `d`.  `scales` must not be null.
void quantize_q8_0_scaled(const float* x, uint8_t* blocks, float* scales, int64_t n, void* stream) {
    if (n <= 0) return;
    require_multiple("quantize_q8_0_scaled", n, QK8_0);
    if (scales == nullptr) {
        std::fprintf(stderr, "quantize_q8_0_scaled: scales is null\n");
        std::exit(1);
    }
    const long long nb = n / QK8_0;
    const int threads = 128;
    const bool old_q80 = qa_env_flag("STRATA_OLD_Q80_SCALED", false);
    if (old_q80) {
        const unsigned grid = (unsigned) ((nb + threads - 1) / threads);
        quantize_q8_0_scaled_thread_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(x, blocks, scales, nb);
    } else if (STRATA_QA_WARP_Q8_0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u &&
               qa_env_flag("STRATA_QA_VEC4", true)) {
        const unsigned grid = (unsigned) ((nb * 8 + threads - 1) / threads);
        quantize_q8_0_scaled_vec4_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(x, blocks, scales, nb);
    } else {
        const unsigned grid = (unsigned) ((nb + threads / 32 - 1) / (threads / 32));   // a warp a block
        quantize_q8_0_scaled_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(x, blocks, scales, nb);
    }
    check_launch("quantize_q8_0_scaled", stream);
}

static void launch_dequant_q8_0(const uint8_t* blocks, float* x, int64_t n, void* stream) {
    const long long nb = n / QK8_0;
    const int threads = 128;
    const unsigned grid = (unsigned) ((nb + threads - 1) / threads);
    dequant_q8_0_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(blocks, x, nb);
}

bool enqueue_dequant_q8_0(const uint8_t* blocks, float* x, int64_t n, void* stream) {
    if (!blocks || !x || n <= 0 || n % QK8_0 || n / QK8_0 > INT32_MAX * 128LL) return false;
    launch_dequant_q8_0(blocks, x, n, stream);
    return cudaGetLastError() == cudaSuccess;
}

void dequant_q8_0(const uint8_t* blocks, float* x, int64_t n, void* stream) {
    if (n <= 0) return;
    require_multiple("dequant_q8_0", n, QK8_0);
    launch_dequant_q8_0(blocks, x, n, stream);
    check_launch("dequant_q8_0", stream);
}

void quantize_q8_K(const float* x, uint8_t* blocks, int64_t n, void* stream) {
    if (n <= 0) return;
    require_multiple("quantize_q8_K", n, QK_K);
    const long long nb = n / QK_K;
    if (STRATA_QA_WARP_Q8_0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(blocks) & 3u) == 0u && qa_env_flag("STRATA_Q8K_WAVE32", true)) {
        const int threads = 128;                  // 4 Wave32s = 4 Q8_K blocks per CTA
        const unsigned grid = (unsigned) ((nb + 3) / 4);
        quantize_q8_K_w32_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(x, blocks, nb);
    } else {
        const int threads = 64;                   // one block per thread, and a block is 256 elements
        const unsigned grid = (unsigned) ((nb + threads - 1) / threads);
        quantize_q8_K_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(x, blocks, nb);
    }
    check_launch("quantize_q8_K", stream);
}

void dequant_q8_K(const uint8_t* blocks, float* x, int64_t n, void* stream) {
    if (n <= 0) return;
    require_multiple("dequant_q8_K", n, QK_K);
    const long long nb = n / QK_K;
    const int threads = 64;
    const unsigned grid = (unsigned) ((nb + threads - 1) / threads);
    dequant_q8_K_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(blocks, x, nb);
    check_launch("dequant_q8_K", stream);
}

void quantize_act_images(const float* x, int64_t n, uint8_t* q8_0_blocks, uint8_t* q8_K_blocks,
                         uint16_t* bf16, void* stream) {
    if (n <= 0) return;
    if (q8_0_blocks == nullptr && q8_K_blocks == nullptr && bf16 == nullptr) return;
    if (n % Q8_0_BLOCK != 0 || (q8_K_blocks != nullptr && n % QK_K != 0)) {
        std::fprintf(stderr, "quantize_act_images: n %lld must be a multiple of %d (and %d for Q8_K)\n",
                     (long long) n, Q8_0_BLOCK, QK_K);
        std::exit(1);
    }
    const bool use_w32 = STRATA_QA_WARP_Q8_0 && shelf_norm_rope_enabled() &&
                         (n % QK_K == 0) && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u &&
                         (q8_K_blocks == nullptr || (reinterpret_cast<uintptr_t>(q8_K_blocks) & 3u) == 0u);
    if (use_w32) {
        const long long n_super = n / QK_K;
        const int threads = 128;  // 4 Wave32s = 4 super-blocks (1024 elems) per CTA
        const unsigned grid = (unsigned) ((n_super + 3) / 4);
        quantize_images_w32_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(
            x, q8_0_blocks, q8_K_blocks, bf16, n_super);
    } else {
        const long long nb = n / Q8_0_BLOCK;
        const int threads = 128;
        const unsigned grid = (unsigned) ((nb + threads - 1) / threads);
        quantize_images_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(x, q8_0_blocks, q8_K_blocks, bf16, n);
    }
    check_launch("quantize_act_images", stream);
}

void residual_rms_norm_quantize_images(const float* a, const float* b, const float* gamma,
                                       float* residual_out, float* norm_out,
                                       uint8_t* q8_0_blocks, uint8_t* q8_K_blocks, uint16_t* bf16,
                                       int64_t n_cols, int64_t n_rows, float eps, void* stream) {
    if (n_rows <= 0 || n_cols <= 0) return;
    require_multiple("residual_rms_norm_quantize_images", n_cols, QK_K);
    if (a == nullptr || ((reinterpret_cast<uintptr_t>(a) & 15u) != 0u) ||
        (b != nullptr && (reinterpret_cast<uintptr_t>(b) & 15u) != 0u) ||
        (gamma != nullptr && (reinterpret_cast<uintptr_t>(gamma) & 15u) != 0u) ||
        (residual_out != nullptr && (reinterpret_cast<uintptr_t>(residual_out) & 15u) != 0u) ||
        (norm_out != nullptr && (reinterpret_cast<uintptr_t>(norm_out) & 15u) != 0u) ||
        (q8_K_blocks != nullptr && (reinterpret_cast<uintptr_t>(q8_K_blocks) & 3u) != 0u)) {
        std::fprintf(stderr, "residual_rms_norm_quantize_images: requires 16-byte aligned F32 buffers and 4-byte aligned Q8_K\n");
        std::exit(1);
    }
    residual_rms_norm_quantize_images_w32_kernel<<<(unsigned) n_rows, 256, 0, (cudaStream_t) stream>>>(
        a, b, gamma, residual_out, norm_out, q8_0_blocks, q8_K_blocks, bf16, (int) n_cols, eps);
    check_launch("residual_rms_norm_quantize_images", stream);
}

}  // namespace strata::kernels
