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
#include "strata/kernels/element_launch_geometry.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/common/rdna3_wave32_primitives.hpp"
#include "strata/core/hip_wave32_primitives.cuh"
#include "strata/kernels/quantize_act_dev.cuh"
#include "strata/kernels/swiglu.cuh"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#if defined(__HIP_PLATFORM_AMD__)
#include "../hip/gfx1101_cuh_prefill_gdp_swiglu_bridge.hpp"
#endif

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

#if defined(__HIP_PLATFORM_AMD__) && !STRATA_QA_WARP_Q8_0
constexpr bool kQaWave32 = false;
#else
constexpr bool kQaWave32 = true;
#endif

inline bool qa_env_flag(const char* name, bool default_val = false) {
    const int state = strata::common::detail::env_flag_tristate(name);
    return state >= 0 ? (state == 1) : default_val;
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
    const float inv_d = (d32 > 0.0f && isfinite(d32)) ? (1.0f / d32) : 0.0f;
    float q = rintf(xi * inv_d);
    if (q > 127.0f) q = 127.0f;
    if (q < -128.0f) q = -128.0f;
    out[2 + lane] = (uint8_t) (int8_t) (isfinite(q) ? q : 0.0f);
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
    const float inv_d = (d32 > 0.0f && isfinite(d32)) ? (1.0f / d32) : 0.0f;
    auto qbyte = [inv_d](float xi) -> uint32_t {
        float q = rintf(xi * inv_d);
        if (q > 127.0f) q = 127.0f;
        if (q < -128.0f) q = -128.0f;
        return (uint32_t) (uint8_t) (int8_t) (isfinite(q) ? q : 0.0f);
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
template <bool REFERENCE>
__device__ __forceinline__ void q8_K_wave_values(const float (&vals)[8], int lane, uint8_t* out) {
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
        q[i] = (int8_t) (REFERENCE ? min(127, qi) : max(-127, min(127, qi)));
        sum8 += (int) q[i];
    }
    qs32[lane * 2] = (uint32_t) (uint8_t) q[0] | ((uint32_t) (uint8_t) q[1] << 8) |
                     ((uint32_t) (uint8_t) q[2] << 16) | ((uint32_t) (uint8_t) q[3] << 24);
    qs32[lane * 2 + 1] = (uint32_t) (uint8_t) q[4] | ((uint32_t) (uint8_t) q[5] << 8) |
                         ((uint32_t) (uint8_t) q[6] << 16) | ((uint32_t) (uint8_t) q[7] << 24);
    const int sum16 = sum8 + wave32_xor_i32<1>(sum8);
    if ((lane & 1) == 0) bsums[lane >> 1] = (int16_t) sum16;
    if (lane == 0) *reinterpret_cast<float*>(out) =
        REFERENCE ? (1.0f / iscale) : ((iscale != 0.0f && isfinite(iscale)) ? (1.0f / iscale) : 0.0f);
}

__global__ void STRATA_QA_LAUNCH_BOUNDS(128, 4) quantize_q8_K_w32_kernel(const float* __restrict__ x, uint8_t* __restrict__ blocks,
                                         long long n_blocks) {
    const long long b = ((long long) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = (int) (threadIdx.x & 31);
    if (b >= n_blocks) return;
    const float4* x4 = reinterpret_cast<const float4*>(x + b * QK_K);
    const float4 v0 = x4[lane * 2];
    const float4 v1 = x4[lane * 2 + 1];
    const float vals[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    q8_K_wave_values<!STRATA_QA_WARP_Q8_0>(vals, lane, blocks + b * Q8K_BYTES);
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
template <int KIND, bool SCALED, bool WRITE_PRODUCT>
__global__ void STRATA_QA_LAUNCH_BOUNDS(128, 4) swilu_quantize_q8_0_kernel(const float* gate, const float* __restrict__ up,
                                           float* gate_out, uint8_t* __restrict__ blocks,
                                           float* __restrict__ scales, long long n_blocks) {
#if STRATA_QA_WARP_Q8_0
    // gfx1101 Wave32: zero-LDS, zero-barrier lane-parallel DPP quantization (bit-exact).
    const int warps_per_block = (int) (blockDim.x >> 5);
    const long long b = (long long) blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const long long i0 = b * Q8_0_BLOCK;
    const float v = swilu_apply<KIND>(gate[i0 + lane], up[i0 + lane]);
    if constexpr (WRITE_PRODUCT) gate_out[i0 + lane] = v;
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
        const float inv_d = (d32 > 0.0f && isfinite(d32)) ? (1.0f / d32) : 0.0f;
        float q = rintf(v * inv_d);
        if (q > 127.0f) q = 127.0f;
        if (q < -128.0f) q = -128.0f;
        out[2 + lane] = (uint8_t) (int8_t) (isfinite(q) ? q : 0.0f);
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
    if constexpr (WRITE_PRODUCT) gate_out[i0 + lane] = v;
    p[warp][lane] = v;
    __syncwarp();
    if (lane == 0) {
        if constexpr (SCALED) quantize_q8_0_scaled_block(p[warp], blocks + b * 34, scales + b);
        else quantize_q8_0_block(p[warp], blocks + b * 34);
    }
#endif
}

// The same for the Q8_K contract (the shared expert's down projection): one warp per 256-element block,
// lane j taking pairs j, j+32, ... so the 256 exp calls spread over the warp.
template <int KIND, bool WRITE_PRODUCT>
__global__ void STRATA_QA_LAUNCH_BOUNDS(64, 4) swilu_quantize_q8_K_kernel(const float* gate, const float* __restrict__ up,
                                           float* gate_out, uint8_t* __restrict__ blocks,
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
            if constexpr (WRITE_PRODUCT) gate_out[i0 + j] = v;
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
        if constexpr (WRITE_PRODUCT) gate_out[i0 + j] = v;
        p[warp][j] = v;
    }
    __syncwarp();
    if (lane == 0) quantize_q8_K_block(p[warp], blocks + b * Q8K_BYTES);
#endif
}

// Register-only fused Q8_K: 32 lanes * 8 contiguous elements. Preserve
// the scalar reference's signed first-max tie and integer bsums.
template <int KIND, bool WRITE_PRODUCT, bool REFERENCE>
__global__ void STRATA_QA_LAUNCH_BOUNDS(128, 4)
swilu_quantize_q8_K_wave_kernel(const float* gate, const float* __restrict__ up,
                                float* gate_out, uint8_t* __restrict__ blocks, int64_t nb) {
    const int64_t b = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const int64_t i0 = b * QK_K + lane * 8;
    float vals[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        vals[j] = swilu_apply<KIND>(gate[i0 + j], up[i0 + j]);
        if constexpr (WRITE_PRODUCT) gate_out[i0+j] = vals[j];
    }
    q8_K_wave_values<REFERENCE>(vals, lane, blocks + b * Q8K_BYTES);
}

// A warp reads the stored scale once and writes one contiguous segment.
// Unlike a flat int4 source, q8_0's 34-byte blocks need not be aligned.
template <bool K>
__global__ void STRATA_QA_LAUNCH_BOUNDS(128, 4)
dequant_wave_kernel(const uint8_t* __restrict__ blocks, float* __restrict__ x, int64_t nb) {
    const int64_t b = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    constexpr int B = K ? QK_K : QK8_0;
    const uint8_t* blk = blocks + b * (K ? Q8K_BYTES : 34);
    float d = 0.0f;
    if (lane == 0) {
        if constexpr (K) __builtin_memcpy(&d, blk, 4);
        else d = f32_from_f16(uint16_t(blk[0] | (blk[1] << 8)));
    }
    d = __shfl_sync(kWarpFullMask, d, 0, 32);
#pragma unroll
    for (int j = lane; j < B; j += 32)
        x[b * B + j] = (float)(int8_t)blk[(K ? 4 : 2) + j] * d;
}

// One input load per value produces BOTH dot contracts. Each four-lane
// group owns one q8_0 block; the entire warp owns the q8_K superblock.
// Use the same backend-specific q8_0 rounding and q8_K selection as the
// individual dispatches. BF16, when requested, consumes the same registers.
template <bool REFERENCE_K>
__global__ void STRATA_QA_LAUNCH_BOUNDS(128, 4)
quantize_pair_images_wave_kernel(const float* __restrict__ x, uint8_t* __restrict__ q80,
                                  uint8_t* __restrict__ q8k, uint16_t* __restrict__ b16, int64_t nb) {
    const int64_t b = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const int64_t at = b * QK_K + lane * 8;
    const float4 a = reinterpret_cast<const float4*>(x + at)[0];
    const float4 c = reinterpret_cast<const float4*>(x + at)[1];
    const float v[8] = {a.x,a.y,a.z,a.w,c.x,c.y,c.z,c.w};
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        amax = fmaxf(amax, fabsf(v[j]));
        if (b16) b16[at+j] = bf16_from_f32(v[j]);
    }
    amax = fmaxf(amax, wave32_xor_f32<2>(amax));
    amax = fmaxf(amax, wave32_xor_f32<1>(amax));
    const float d = amax / 127.0f;
    uint8_t* out = q80 + (b * 8 + lane / 4) * Q8_0_BLOCK_BYTES;
    if ((lane & 3) == 0) {
        const uint16_t h = f16_from_f32(d);
        out[0] = uint8_t(h);
        out[1] = uint8_t(h >> 8);
    }
#if STRATA_QA_WARP_Q8_0
    const float inv = d > 0.0f && isfinite(d) ? 1.0f / d : 0.0f;
#endif
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#if STRATA_QA_WARP_Q8_0
        float q = amax == 0.0f ? 0.0f : rintf(v[j] * inv);
#else
        double q = amax == 0.0f ? 0.0 : rint(double(v[j]) / double(d));
        if (isnan(q)) q = 0.0;
#endif
        q = q > 127 ? 127 : (q < -128 ? -128 : q);
#if STRATA_QA_WARP_Q8_0
        q = isfinite(q) ? q : 0.0f;
#endif
        out[2 + (lane & 3) * 8 + j] = uint8_t(int8_t(q));
    }
    q8_K_wave_values<REFERENCE_K>(v, lane, q8k + b * Q8K_BYTES);
}

// Partial activation image paths. Read each activation exactly once even
// when only one quantized representation plus BF16 is requested.
__global__ void STRATA_QA_LAUNCH_BOUNDS(128,4)
quantize_q80_bf16_kernel(const float* x,uint8_t* q80,uint16_t* bf,int64_t nb) {
    const int64_t b=(int64_t(blockIdx.x)*blockDim.x+threadIdx.x)>>5;
    const int lane=threadIdx.x&31;
    if(b>=nb) return;
    const float v=x[b*QK8_0+lane];
    bf[b*QK8_0+lane]=bf16_from_f32(v);
    const float amax=wave32_max(fmaxf(0.0f,fabsf(v)));
    uint8_t* out=q80+b*Q8_0_BLOCK_BYTES;
    const float d=amax/127.0f;
    if(!lane) { const uint16_t h=f16_from_f32(d); out[0]=uint8_t(h); out[1]=uint8_t(h>>8); }
#if STRATA_QA_WARP_Q8_0
    const float inv=d>0.0f && isfinite(d)?1.0f/d:0.0f;
    float q=amax==0.0f?0.0f:rintf(v*inv);
    q=q>127?127:(q<-128?-128:q);
    if(!isfinite(q)) q=0.0f;
#else
    double q=amax==0.0f?0.0:rint(double(v)/double(d));
    if(isnan(q)) q=0.0;
    q=q>127?127:(q<-128?-128:q);
#endif
    out[2+lane]=uint8_t(int8_t(q));
}
template<bool Reference>
__global__ void STRATA_QA_LAUNCH_BOUNDS(128,4)
quantize_q8k_bf16_kernel(const float* x,uint8_t* qb,uint16_t* bf,int64_t nb) {
    const int64_t b=(int64_t(blockIdx.x)*blockDim.x+threadIdx.x)>>5;
    const int lane=threadIdx.x&31;
    if(b>=nb) return;
    const int64_t at=b*QK_K+lane*8;
    const float4 a=reinterpret_cast<const float4*>(x+at)[0],c=reinterpret_cast<const float4*>(x+at)[1];
    const float v[8]={a.x,a.y,a.z,a.w,c.x,c.y,c.z,c.w};
    if((uintptr_t(bf)&15u)==0u) {
        const auto pair=[&](int j) {return uint32_t(bf16_from_f32(v[j]))|(uint32_t(bf16_from_f32(v[j+1]))<<16);};
        reinterpret_cast<uint4*>(bf+at)[0]=make_uint4(pair(0),pair(2),pair(4),pair(6));
    } else {
#pragma unroll
        for(int j=0;j<8;++j) bf[at+j]=bf16_from_f32(v[j]);
    }
    q8_K_wave_values<Reference>(v,lane,qb+b*Q8K_BYTES);
}
unsigned quant_grid(int64_t blocks, int per_cta, const char* what) {
    const unsigned grid = element_grid(blocks, per_cta);
    if (!grid) {
        std::fprintf(stderr, "%s: invalid or overflowing X-grid\n", what);
        std::exit(1);
    }
    return grid;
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
    const unsigned grid = quant_grid(nb, 4, "swilu_quantize_q8_0");
    if (scales != nullptr) {
        if (gate_out) swilu_quantize_q8_0_kernel<KIND, true, true><<<grid, threads, 0, (cudaStream_t) stream>>>(gate, up, gate_out, blocks, scales, nb);
        else swilu_quantize_q8_0_kernel<KIND, true, false><<<grid, threads, 0, (cudaStream_t) stream>>>(gate, up, nullptr, blocks, scales, nb);
    } else {
        if (gate_out) swilu_quantize_q8_0_kernel<KIND, false, true><<<grid, threads, 0, (cudaStream_t) stream>>>(gate, up, gate_out, blocks, nullptr, nb);
        else swilu_quantize_q8_0_kernel<KIND, false, false><<<grid, threads, 0, (cudaStream_t) stream>>>(gate, up, nullptr, blocks, nullptr, nb);
    }
    check_launch("swilu_quantize_q8_0", stream);
}

template <int KIND>
void swilu_quantize_q8_K_launch(const float* gate, const float* up, float* gate_out, int64_t nb,
                                uint8_t* blocks, void* stream) {
    // The ordinary HIP Q8_K producer already uses its historical wave
    // contract when aligned. Match it for the new dead-product route; legacy
    // callers with a materialized product retain the old reference policy.
    const bool aligned = (reinterpret_cast<uintptr_t>(blocks) & 3u) == 0u &&
                         (reinterpret_cast<uintptr_t>(gate) & 15u) == 0u;
    const bool hip_wave = STRATA_QA_WARP_Q8_0 && aligned && qa_env_flag("STRATA_Q8K_WAVE32", true);
    const bool wave = kQaWave32 && (qa_env_flag("STRATA_QA_SWILU_Q8K_WAVE") || (!gate_out && hip_wave)) &&
                      (reinterpret_cast<uintptr_t>(blocks) & 3u) == 0u;
    if (wave) {
        const unsigned grid = quant_grid(nb, 4, "swilu_quantize_q8_K_wave");
        if (!gate_out && hip_wave)
            swilu_quantize_q8_K_wave_kernel<KIND, false, false><<<grid, 128, 0, (cudaStream_t) stream>>>(gate, up, nullptr, blocks, nb);
        else if (gate_out)
            swilu_quantize_q8_K_wave_kernel<KIND, true, true><<<grid, 128, 0, (cudaStream_t) stream>>>(gate, up, gate_out, blocks, nb);
        else
            swilu_quantize_q8_K_wave_kernel<KIND, false, true><<<grid, 128, 0, (cudaStream_t) stream>>>(gate, up, nullptr, blocks, nb);
    } else {
        const unsigned grid = quant_grid(nb, 2, "swilu_quantize_q8_K");
        if (gate_out) swilu_quantize_q8_K_kernel<KIND, true><<<grid, 64, 0, (cudaStream_t) stream>>>(gate, up, gate_out, blocks, nb);
        else swilu_quantize_q8_K_kernel<KIND, false><<<grid, 64, 0, (cudaStream_t) stream>>>(gate, up, nullptr, blocks, nb);
    }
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

}  // namespace

void swilu_quantize_q8_0(const float* gate, const float* up, float* gate_out, int64_t n, int swilu_kind,
                         uint8_t* blocks, void* stream) {
    if (n <= 0) return;
    require_multiple("swilu_quantize_q8_0", n, QK8_0);
    if (!gate || !up || !blocks) { std::fprintf(stderr, "swilu_quantize_q8_0: null pointer\n"); std::exit(1); }
    swilu_quantize_q8_0_dispatch(gate, up, gate_out, n, swilu_kind, blocks, nullptr, stream);
}

void swilu_quantize_q8_0_scaled(const float* gate, const float* up, float* gate_out, int64_t n, int swilu_kind,
                                uint8_t* blocks, float* scales, void* stream) {
    if (n <= 0) return;
    require_multiple("swilu_quantize_q8_0_scaled", n, QK8_0);
    if (!gate || !up || !blocks || scales == nullptr) {
        std::fprintf(stderr, "swilu_quantize_q8_0_scaled: null pointer\n");
        std::exit(1);
    }
    swilu_quantize_q8_0_dispatch(gate, up, gate_out, n, swilu_kind, blocks, scales, stream);
}

void swilu_quantize_q8_K(const float* gate, const float* up, float* gate_out, int64_t n, int swilu_kind,
                         uint8_t* blocks, void* stream) {
    if (n <= 0) return;
    require_multiple("swilu_quantize_q8_K", n, QK_K);
    if (!gate || !up || !blocks) { std::fprintf(stderr, "swilu_quantize_q8_K: null pointer\n"); std::exit(1); }
    const long long nb = n / QK_K;
    switch (swilu_kind) {
        case 0: swilu_quantize_q8_K_launch<0>(gate, up, gate_out, nb, blocks, stream); break;
        case 1: swilu_quantize_q8_K_launch<1>(gate, up, gate_out, nb, blocks, stream); break;
        default: swilu_quantize_q8_K_launch<2>(gate, up, gate_out, nb, blocks, stream); break;
    }
    check_launch("swilu_quantize_q8_K", stream);
}

void quantize_q8_0(const float* x, uint8_t* blocks, int64_t n, void* stream) {
    if (n <= 0) return;
    require_multiple("quantize_q8_0", n, QK8_0);
    if (!x || !blocks) { std::fprintf(stderr, "quantize_q8_0: null pointer\n"); std::exit(1); }
    const long long nb = n / QK8_0;
    const int threads = 128;
#if STRATA_QA_WARP_Q8_0
    if ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u && qa_env_flag("STRATA_QA_VEC4", true)) {
        const unsigned grid = quant_grid(nb, threads / 8, "quantize_act_vec4");
        quantize_q8_0_vec4_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(x, blocks, nb);
    } else {
        const unsigned grid = quant_grid(nb, 4, "quantize_act_wave");
        quantize_q8_0_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(x, blocks, nb);
    }
#else
    const unsigned grid = quant_grid(nb, threads, "quantize_act");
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
    if (!x || !blocks || scales == nullptr) {
        std::fprintf(stderr, "quantize_q8_0_scaled: null pointer\n");
        std::exit(1);
    }
    const long long nb = n / QK8_0;
    const int threads = 128;
    const bool old_q80 = qa_env_flag("STRATA_OLD_Q80_SCALED", false);
    if (old_q80) {
        const unsigned grid = quant_grid(nb, threads, "quantize_act");
        quantize_q8_0_scaled_thread_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(x, blocks, scales, nb);
    } else if (STRATA_QA_WARP_Q8_0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u &&
               qa_env_flag("STRATA_QA_VEC4", true)) {
        const unsigned grid = quant_grid(nb, threads / 8, "quantize_act_vec4");
        quantize_q8_0_scaled_vec4_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(x, blocks, scales, nb);
    } else {
        const unsigned grid = quant_grid(nb, threads / 32, "quantize_act_scaled_wave");   // a warp a block
        quantize_q8_0_scaled_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(x, blocks, scales, nb);
    }
    check_launch("quantize_q8_0_scaled", stream);
}

static void launch_dequant_q8_0(const uint8_t* blocks, float* x, int64_t n, void* stream) {
    const long long nb = n / QK8_0;
    if (kQaWave32 && qa_env_flag("STRATA_QA_DEQUANT_WAVE") && element_grid(nb, 4))
        dequant_wave_kernel<false><<<element_grid(nb, 4), 128, 0, (cudaStream_t) stream>>>(blocks, x, nb);
    else
        dequant_q8_0_kernel<<<quant_grid(nb, 128, "dequant_q8_0"), 128, 0, (cudaStream_t) stream>>>(blocks, x, nb);
}

bool enqueue_dequant_q8_0(const uint8_t* blocks, float* x, int64_t n, void* stream) {
    if (!blocks || !x || n <= 0 || n % QK8_0 || n / QK8_0 > INT32_MAX * 128LL) return false;
    launch_dequant_q8_0(blocks, x, n, stream);
    return cudaGetLastError() == cudaSuccess;
}

void dequant_q8_0(const uint8_t* blocks, float* x, int64_t n, void* stream) {
    if (n <= 0) return;
    require_multiple("dequant_q8_0", n, QK8_0);
    if (!blocks || !x) { std::fprintf(stderr, "dequant_q8_0: null pointer\n"); std::exit(1); }
    launch_dequant_q8_0(blocks, x, n, stream);
    check_launch("dequant_q8_0", stream);
}

void quantize_q8_K(const float* x, uint8_t* blocks, int64_t n, void* stream) {
    if (n <= 0) return;
    require_multiple("quantize_q8_K", n, QK_K);
    if (!x || !blocks) { std::fprintf(stderr, "quantize_q8_K: null pointer\n"); std::exit(1); }
    const long long nb = n / QK_K;
    const bool wave = STRATA_QA_WARP_Q8_0 ? qa_env_flag("STRATA_Q8K_WAVE32", true)
                                         : kQaWave32 && qa_env_flag("STRATA_CUDA_Q8K_WAVE32");
    if (wave && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(blocks) & 3u) == 0u) {
        const int threads = 128;                  // 4 Wave32s = 4 Q8_K blocks per CTA
        const unsigned grid = quant_grid(nb, 4, "quantize_act_wave");
        quantize_q8_K_w32_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(x, blocks, nb);
    } else {
        const int threads = 64;                   // one block per thread, and a block is 256 elements
        const unsigned grid = quant_grid(nb, threads, "quantize_act");
        quantize_q8_K_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(x, blocks, nb);
    }
    check_launch("quantize_q8_K", stream);
}

void dequant_q8_K(const uint8_t* blocks, float* x, int64_t n, void* stream) {
    if (n <= 0) return;
    require_multiple("dequant_q8_K", n, QK_K);
    if (!blocks || !x) { std::fprintf(stderr, "dequant_q8_K: null pointer\n"); std::exit(1); }
    const long long nb = n / QK_K;
    if (kQaWave32 && qa_env_flag("STRATA_QA_DEQUANT_WAVE") && element_grid(nb, 4))
        dequant_wave_kernel<true><<<element_grid(nb, 4), 128, 0, (cudaStream_t) stream>>>(blocks, x, nb);
    else
        dequant_q8_K_kernel<<<quant_grid(nb, 64, "dequant_q8_K"), 64, 0, (cudaStream_t) stream>>>(blocks, x, nb);
    check_launch("dequant_q8_K", stream);
}

bool quantize_pair_images_try(const float* x, int64_t n, uint8_t* q80, uint8_t* q8k,
                              uint16_t* bf16, void* stream) {
    if (!kQaWave32 || !qa_env_flag("STRATA_QA_PAIR_IMAGES") || !x || !q80 || !q8k ||
        n <= 0 || n % QK_K || (reinterpret_cast<uintptr_t>(x) & 15u) ||
        (reinterpret_cast<uintptr_t>(q8k) & 3u)) return false;
    const auto nb = n / QK_K;
    const unsigned grid = element_grid(nb, 4);
    if (!grid) return false;
    const bool reference_k = !STRATA_QA_WARP_Q8_0 || !qa_env_flag("STRATA_Q8K_WAVE32", true);
    if (reference_k)
        quantize_pair_images_wave_kernel<true><<<grid, 128, 0, (cudaStream_t) stream>>>(x, q80, q8k, bf16, nb);
    else
        quantize_pair_images_wave_kernel<false><<<grid, 128, 0, (cudaStream_t) stream>>>(x, q80, q8k, bf16, nb);
    check_launch("quantize_pair_images", stream);
    return true;
}
bool swilu_quantize_no_product_enabled() { return qa_env_flag("STRATA_QA_SWILU_NO_PRODUCT"); }

void quantize_act_images(const float* x, int64_t n, uint8_t* q8_0_blocks, uint8_t* q8_K_blocks,
                         uint16_t* bf16, void* stream) {
    if (n <= 0) return;
    if (q8_0_blocks == nullptr && q8_K_blocks == nullptr && bf16 == nullptr) return;
    if (!x) { std::fprintf(stderr, "quantize_act_images: null input\n"); std::exit(1); }
    if (!q8_0_blocks && !q8_K_blocks) {
        f32_to_bf16_bulk(x, bf16, n, stream);
        return;
    }
    if (n % Q8_0_BLOCK != 0 || (q8_K_blocks != nullptr && n % QK_K != 0)) {
        std::fprintf(stderr, "quantize_act_images: n %lld must be a multiple of %d (and %d for Q8_K)\n",
                     (long long) n, Q8_0_BLOCK, QK_K);
        std::exit(1);
    }
    // The standalone producer is the same byte contract and uses every
    // configured thread for its only requested image.
    if (!bf16 && !q8_K_blocks) { quantize_q8_0(x,q8_0_blocks,n,stream); return; }
    if (!bf16 && !q8_0_blocks) { quantize_q8_K(x,q8_K_blocks,n,stream); return; }
    if (kQaWave32 && bf16 && qa_env_flag("STRATA_QA_PARTIAL_IMAGES")) {
        if (q8_0_blocks && !q8_K_blocks) {
            const auto nb=n/QK8_0;
            const unsigned grid=element_grid(nb,4);
            if(grid) {
                quantize_q80_bf16_kernel<<<grid,128,0,(cudaStream_t)stream>>>(x,q8_0_blocks,bf16,nb);
                check_launch("quantize_partial_q80_bf16",stream); return;
            }
        } else if(q8_K_blocks && !q8_0_blocks && (uintptr_t(x)&15u)==0u &&
                  (uintptr_t(q8_K_blocks)&3u)==0u) {
            const auto nb=n/QK_K;
            const unsigned grid=element_grid(nb,4);
            if(grid) {
                const bool ref=!STRATA_QA_WARP_Q8_0 || !qa_env_flag("STRATA_Q8K_WAVE32",true);
                if(ref) quantize_q8k_bf16_kernel<true><<<grid,128,0,(cudaStream_t)stream>>>(x,q8_K_blocks,bf16,nb);
                else quantize_q8k_bf16_kernel<false><<<grid,128,0,(cudaStream_t)stream>>>(x,q8_K_blocks,bf16,nb);
                check_launch("quantize_partial_q8k_bf16",stream); return;
            }
        }
    }
    if (quantize_pair_images_try(x, n, q8_0_blocks, q8_K_blocks, bf16, stream)) return;
#if STRATA_QA_WARP_Q8_0
    // The old serial image uses CUDA's double q8_0 quotient; do not silently
    // mix activation byte contracts on HIP when the shared wave route is off.
    if (q8_0_blocks) quantize_q8_0(x, q8_0_blocks, n, stream);
    if (q8_K_blocks) quantize_q8_K(x, q8_K_blocks, n, stream);
    if (bf16) f32_to_bf16_bulk(x, bf16, n, stream);
    return;
#endif
    const long long nb = n / Q8_0_BLOCK;
    const int threads = 128;
    const unsigned grid = quant_grid(nb, threads, "quantize_act");
    quantize_images_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(x, q8_0_blocks, q8_K_blocks, bf16, n);
    check_launch("quantize_act_images", stream);
}

#if defined(__HIP_PLATFORM_AMD__)
// Track 4: Real runtime callsite hooks into gfx1101_cuh_prefill_gdp_swiglu_bridge.hpp
// (fused SwiGLU + Wave32 DPP absmax + dynamic Q8_1 quantizer).
std::size_t gfx1101_swiglu_q8_1_row_bytes(std::size_t inter_dim) noexcept {
    return strata::gfx1101::cuh_bridge_a::q8_1_row_bytes(inter_dim);
}

bool gfx1101_swiglu_q8_1_dispatch_fp16(std::span<const uint16_t> gate_bits,
                                       std::span<const uint16_t> up_bits,
                                       std::span<uint8_t> dst_bytes,
                                       std::size_t rows,
                                       std::size_t inter_dim) noexcept {
    namespace b = strata::gfx1101::cuh_bridge_a;
    return b::fused_swiglu_q8_1_host_wave32<b::InputDType::FP16>(
        gate_bits, up_bits, dst_bytes, rows, inter_dim);
}

bool gfx1101_swiglu_q8_1_dispatch_bf16(std::span<const uint16_t> gate_bits,
                                       std::span<const uint16_t> up_bits,
                                       std::span<uint8_t> dst_bytes,
                                       std::size_t rows,
                                       std::size_t inter_dim) noexcept {
    namespace b = strata::gfx1101::cuh_bridge_a;
    return b::fused_swiglu_q8_1_host_wave32<b::InputDType::BF16>(
        gate_bits, up_bits, dst_bytes, rows, inter_dim);
}
#endif

}  // namespace strata::kernels
