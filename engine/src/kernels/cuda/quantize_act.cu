// src/kernels/cuda/quantize_act.cu - P2.S2 + Wave 2 Lane 4: gfx1101 Wave32 roofline activation quantization & superfusion.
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
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/quantize_act_dev.cuh"
#include "strata/kernels/swiglu.cuh"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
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

inline int qa_strtol_env(const char* name, int default_val) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return default_val;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    return (end != v) ? static_cast<int>(parsed) : default_val;
}

inline bool qa_env_flag(const char* name, bool default_val = false) {
    const int state = strata::common::detail::env_flag_tristate(name);
    if (state >= 0) return state == 1;
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return default_val;
    return qa_strtol_env(name, default_val ? 1 : 0) != 0;
}

inline bool qa_is_gfx1101(int dev) {
#if defined(__HIP_PLATFORM_AMD__)
    static std::atomic<int8_t> per_dev[64]{};  // 0 unknown, 1 no, 2 yes
    if (dev < 0 || dev >= 64) return false;
    int8_t v = per_dev[dev].load(std::memory_order_acquire);
    if (!v) {
        cudaDeviceProp p{};
        const bool ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
        v = (ok && strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1101")) ? 2 : 1;
        per_dev[dev].store(v, std::memory_order_release);
    }
    return v == 2;
#else
    (void) dev;
    return false;
#endif
}

// STRATA_GFX11_ACT_SUPERFUSE: default ON on gfx1101 via lock-free std::atomic + std::strtol parser.
inline bool qa_act_superfuse_enabled() {
    static std::atomic<int> env_cache{-2};  // -2 uninitialized, -1 unset, 0 off, 1 on
    int env = env_cache.load(std::memory_order_relaxed);
    if (env == -2) {
        const int tri = strata::common::detail::env_flag_tristate("STRATA_GFX11_ACT_SUPERFUSE");
        if (tri >= 0) {
            env = tri;
        } else {
            const char* raw = std::getenv("STRATA_GFX11_ACT_SUPERFUSE");
            env = (raw != nullptr && raw[0] != '\0')
                      ? (qa_strtol_env("STRATA_GFX11_ACT_SUPERFUSE", 1) != 0 ? 1 : 0)
                      : -1;
        }
        env_cache.store(env, std::memory_order_relaxed);
    }
    if (env >= 0) return env != 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return qa_is_gfx1101(dev);
}

inline bool qa_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

inline bool qa_aligned4(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 3u) == 0u;
}

__device__ __forceinline__ void qa_lds_barrier() {
    STRATA_HIP_LDS_BARRIER();
}

// Safe Wave32 butterfly XOR exchange: bound_ctrl=true (never bound_ctrl=false) on GFX11/12 DPP.
template <int O>
__device__ __forceinline__ int wave32_xor_i32(int x) {
#if STRATA_QA_DPP_WAVE32
    if constexpr (O == 16) {
        return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false);
    } else {
        static_assert(O == 1 || O == 2 || O == 4 || O == 8, "invalid DPP row_xmask");
        return __builtin_amdgcn_update_dpp(x, x, 0x160 | O, 0xF, 0xF, true);
    }
#else
    return __shfl_xor_sync(kWarpFullMask, x, O);
#endif
}

template <int O>
__device__ __forceinline__ float wave32_xor_f32(float v) {
    return __int_as_float(wave32_xor_i32<O>(__float_as_int(v)));
}

template <int O>
__device__ __forceinline__ float wave32_xor_f32_zero(float v) {
#if STRATA_QA_DPP_WAVE32
    if constexpr (O == 16) {
        return __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v),
                                                           0x76543210u, 0xfedcba98u, false, false));
    } else {
        static_assert(O == 1 || O == 2 || O == 4 || O == 8, "invalid DPP row_xmask");
        return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 | O, 0xF, 0xF, true));
    }
#else
    return __shfl_xor_sync(kWarpFullMask, v, O);
#endif
}

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, wave32_xor_f32_zero<16>(v));
    v = fmaxf(v, wave32_xor_f32_zero<8>(v));
    v = fmaxf(v, wave32_xor_f32_zero<4>(v));
    v = fmaxf(v, wave32_xor_f32_zero<2>(v));
    v = fmaxf(v, wave32_xor_f32_zero<1>(v));
    return v;
}

__device__ __forceinline__ float wave32_max_sub8(float v) {
    v = fmaxf(v, wave32_xor_f32_zero<4>(v));
    v = fmaxf(v, wave32_xor_f32_zero<2>(v));
    v = fmaxf(v, wave32_xor_f32_zero<1>(v));
    return v;
}

__device__ __forceinline__ float wave32_max_sub4(float v) {
    v = fmaxf(v, wave32_xor_f32_zero<2>(v));
    v = fmaxf(v, wave32_xor_f32_zero<1>(v));
    return v;
}

__device__ __forceinline__ float wave32_sum_sub8(float v) {
    v += wave32_xor_f32_zero<4>(v);
    v += wave32_xor_f32_zero<2>(v);
    v += wave32_xor_f32_zero<1>(v);
    return v;
}

struct alignas(4) QaBlockQ81 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(QaBlockQ81) == 36, "QaBlockQ81 must match 36-byte block_q8_1 layout");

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
    if (gate_out != nullptr) gate_out[i0 + lane] = v;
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
    if (gate_out != nullptr) gate_out[i0 + lane] = v;
    p[warp][lane] = v;
    __syncwarp();
    if (lane == 0) {
        if constexpr (SCALED) quantize_q8_0_scaled_block(p[warp], blocks + b * 34, scales + b);
        else quantize_q8_0_block(p[warp], blocks + b * 34);
    }
#endif
}

// Wave 2 Lane 4: 1-read/1-write float4-vectorized silu(gate)*up -> block_q8_0 (8 lanes/block, 4 blocks/Wave32, zero LDS).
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
        if (gate_out != nullptr) {
            reinterpret_cast<float4*>(gate_out + b * Q8_0_BLOCK)[sub] = v;
        }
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

// Wave 2 Lane 4: 1-read/1-write fused silu(gate) * up -> block_q8_1 (36-byte {half2 ds; int8_t qs[32]}).
// When gate_out == nullptr, skips FP32 intermediate write entirely for true 1-read/1-write roofline fusion.
template <int KIND>
__global__ void STRATA_QA_LAUNCH_BOUNDS(128, 4) swilu_quantize_q8_1_vec4_kernel(
    const float* __restrict__ gate, const float* __restrict__ up,
    float* __restrict__ gate_out, uint8_t* __restrict__ q8_1_blocks, long long n_blocks) {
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
        if (gate_out != nullptr) {
            reinterpret_cast<float4*>(gate_out + b * Q8_0_BLOCK)[sub] = v;
        }
    }
    const float local_max = fmaxf(fmaxf(0.0f, fabsf(v.x)), fmaxf(fabsf(v.y), fmaxf(fabsf(v.z), fabsf(v.w))));
    const float local_sum = (v.x + v.y) + (v.z + v.w);
    const float amax = wave32_max_sub8(local_max);
    const float sum = wave32_sum_sub8(local_sum);
    if (!active) return;
    QaBlockQ81* blk = reinterpret_cast<QaBlockQ81*>(q8_1_blocks) + b;
    const float d = q8_1_finite(amax / 127.0f);
    if (sub == 0) {
        blk->ds = q8_1_ds(d, sum);
    }
    const uint32_t packed =
        (uint32_t) (uint8_t) q8_1_quant(v.x, d, amax) |
        ((uint32_t) (uint8_t) q8_1_quant(v.y, d, amax) << 8) |
        ((uint32_t) (uint8_t) q8_1_quant(v.z, d, amax) << 16) |
        ((uint32_t) (uint8_t) q8_1_quant(v.w, d, amax) << 24);
    __builtin_memcpy(blk->qs + sub * 4, &packed, 4);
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

// Wave 2 Lane 4: Zero-LDS Wave32-per-block float4 silu(gate)*up -> block_q8_K (bit-exact tie-preserving DPP).
template <int KIND>
__global__ void STRATA_QA_LAUNCH_BOUNDS(128, 4) swilu_quantize_q8_K_vec4_kernel(
    const float* __restrict__ gate, const float* __restrict__ up,
    float* __restrict__ gate_out, uint8_t* __restrict__ blocks, long long n_blocks) {
    const long long b = ((long long) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = (int) (threadIdx.x & 31);
    if (b >= n_blocks) return;
    const float4* g4 = reinterpret_cast<const float4*>(gate + b * QK_K);
    const float4* u4 = reinterpret_cast<const float4*>(up + b * QK_K);
    const float4 gv0 = g4[lane * 2];
    const float4 gv1 = g4[lane * 2 + 1];
    const float4 uv0 = u4[lane * 2];
    const float4 uv1 = u4[lane * 2 + 1];
    const float4 v0 = make_float4(swilu_apply<KIND>(gv0.x, uv0.x), swilu_apply<KIND>(gv0.y, uv0.y),
                                  swilu_apply<KIND>(gv0.z, uv0.z), swilu_apply<KIND>(gv0.w, uv0.w));
    const float4 v1 = make_float4(swilu_apply<KIND>(gv1.x, uv1.x), swilu_apply<KIND>(gv1.y, uv1.y),
                                  swilu_apply<KIND>(gv1.z, uv1.z), swilu_apply<KIND>(gv1.w, uv1.w));
    if (gate_out != nullptr) {
        float4* o4 = reinterpret_cast<float4*>(gate_out + b * QK_K);
        o4[lane * 2] = v0;
        o4[lane * 2 + 1] = v1;
    }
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
    if (qa_act_superfuse_enabled() && qa_aligned16(gate) && qa_aligned16(up) &&
        (gate_out == nullptr || qa_aligned16(gate_out))) {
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

// Wave 2 Lane 4: 1-read Wave32-per-256-elem float4/uint4 vectorized multi-image quantizer (Q8_0 + Q8_K + BF16).
__global__ void STRATA_QA_LAUNCH_BOUNDS(128, 4) quantize_images_vec4_kernel(
    const float* __restrict__ x, uint8_t* __restrict__ b80,
    uint8_t* __restrict__ bK, uint16_t* __restrict__ b16, long long n_kblocks) {
    const long long k = ((long long) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = (int) (threadIdx.x & 31);
    if (k >= n_kblocks) return;

    const float4* x4 = reinterpret_cast<const float4*>(x + k * QK_K);
    const float4 v0 = x4[lane * 2];
    const float4 v1 = x4[lane * 2 + 1];
    const float vals[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};

    if (b16 != nullptr) {
        uint4* b16_u4 = reinterpret_cast<uint4*>(b16 + k * QK_K);
        const uint32_t w0 = (uint32_t) bf16_from_f32(v0.x) | ((uint32_t) bf16_from_f32(v0.y) << 16);
        const uint32_t w1 = (uint32_t) bf16_from_f32(v0.z) | ((uint32_t) bf16_from_f32(v0.w) << 16);
        const uint32_t w2 = (uint32_t) bf16_from_f32(v1.x) | ((uint32_t) bf16_from_f32(v1.y) << 16);
        const uint32_t w3 = (uint32_t) bf16_from_f32(v1.z) | ((uint32_t) bf16_from_f32(v1.w) << 16);
        b16_u4[lane] = make_uint4(w0, w1, w2, w3);
    }

    if (b80 != nullptr) {
        // 4 consecutive lanes x 8 elems = 32-element block_q8_0 (8 blocks per Wave32).
        const long long b = k * 8 + (lane >> 2);
        const int sub4 = lane & 3;
        float lmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) lmax = fmaxf(lmax, fabsf(vals[i]));
        const float amax80 = wave32_max_sub4(lmax);
        uint8_t* out80 = b80 + b * Q8_0_BLOCK_BYTES;
        if (amax80 == 0.0f) {
            if (sub4 == 0) { out80[0] = 0; out80[1] = 0; }
            const uint32_t z = 0u;
            __builtin_memcpy(out80 + 2 + sub4 * 8, &z, 4);
            __builtin_memcpy(out80 + 2 + sub4 * 8 + 4, &z, 4);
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

        uint8_t* outK = bK + k * Q8K_BYTES;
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

void swilu_quantize_q8_1_superfuse(const float* gate, const float* up, float* gate_out, int64_t n, int swilu_kind,
                                   uint8_t* q8_1_blocks, void* stream) {
    if (n <= 0 || q8_1_blocks == nullptr) return;
    require_multiple("swilu_quantize_q8_1_superfuse", n, QK8_0);
    if (!qa_act_superfuse_enabled() || !qa_aligned16(gate) || !qa_aligned16(up) ||
        (gate_out != nullptr && !qa_aligned16(gate_out)) || !qa_aligned4(q8_1_blocks)) {
        std::fprintf(stderr, "swilu_quantize_q8_1_superfuse: requires 16B-aligned gate/up and 4B-aligned q8_1_blocks\n");
        std::exit(1);
    }
    const long long nb = n / QK8_0;
    const int threads = 128;
    const unsigned grid = (unsigned) ((nb * 8 + threads - 1) / threads);
    switch (swilu_kind) {
        case 0: swilu_quantize_q8_1_vec4_kernel<0><<<grid, threads, 0, (cudaStream_t) stream>>>(gate, up, gate_out, q8_1_blocks, nb); break;
        case 1: swilu_quantize_q8_1_vec4_kernel<1><<<grid, threads, 0, (cudaStream_t) stream>>>(gate, up, gate_out, q8_1_blocks, nb); break;
        default: swilu_quantize_q8_1_vec4_kernel<2><<<grid, threads, 0, (cudaStream_t) stream>>>(gate, up, gate_out, q8_1_blocks, nb); break;
    }
    check_launch("swilu_quantize_q8_1_superfuse", stream);
}

void swilu_quantize_q8_K(const float* gate, const float* up, float* gate_out, int64_t n, int swilu_kind,
                         uint8_t* blocks, void* stream) {
    if (n <= 0) return;
    require_multiple("swilu_quantize_q8_K", n, QK_K);
    const long long nb = n / QK_K;
    if (qa_act_superfuse_enabled() && qa_aligned16(gate) && qa_aligned16(up) &&
        (gate_out == nullptr || qa_aligned16(gate_out)) && qa_aligned4(blocks)) {
        const int threads = 128;                                 // 4 Wave32s = 4 Q8_K blocks per CTA
        const unsigned grid = (unsigned) ((nb + 3) / 4);
        switch (swilu_kind) {
            case 0: swilu_quantize_q8_K_vec4_kernel<0><<<grid, threads, 0, (cudaStream_t) stream>>>(gate, up, gate_out, blocks, nb); break;
            case 1: swilu_quantize_q8_K_vec4_kernel<1><<<grid, threads, 0, (cudaStream_t) stream>>>(gate, up, gate_out, blocks, nb); break;
            default: swilu_quantize_q8_K_vec4_kernel<2><<<grid, threads, 0, (cudaStream_t) stream>>>(gate, up, gate_out, blocks, nb); break;
        }
    } else {
        const int threads = 64;                                  // 2 warps = 2 blocks of 256 pairs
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
    if (qa_aligned16(x) && (qa_act_superfuse_enabled() || qa_env_flag("STRATA_QA_VEC4", true))) {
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
    } else if (STRATA_QA_WARP_Q8_0 && qa_aligned16(x) &&
               (qa_act_superfuse_enabled() || qa_env_flag("STRATA_QA_VEC4", true))) {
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
    if (STRATA_QA_WARP_Q8_0 && qa_aligned16(x) && qa_aligned4(blocks) &&
        (qa_act_superfuse_enabled() || qa_env_flag("STRATA_Q8K_WAVE32", true))) {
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
    if (qa_act_superfuse_enabled() && (n % QK_K == 0) && qa_aligned16(x) &&
        (bf16 == nullptr || qa_aligned16(bf16)) && (q8_K_blocks == nullptr || qa_aligned4(q8_K_blocks))) {
        const long long nbK = n / QK_K;
        const int threads = 128;                                 // 4 Wave32s = 4 superblocks per CTA
        const unsigned grid = (unsigned) ((nbK + 3) / 4);
        quantize_images_vec4_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(x, q8_0_blocks, q8_K_blocks, bf16, nbK);
    } else {
        const long long nb = n / Q8_0_BLOCK;
        const int threads = 128;
        const unsigned grid = (unsigned) ((nb + threads - 1) / threads);
        quantize_images_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(x, q8_0_blocks, q8_K_blocks, bf16, n);
    }
    check_launch("quantize_act_images", stream);
}

}  // namespace strata::kernels
