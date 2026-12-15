// Split module from engine/src/prefill/kernels.cu: common constants, Wave32 DPP reductions, and conversion helpers.
#pragma once

constexpr int N = strata::core::kCompiledGeometry.n_embd, HC = strata::core::kCompiledGeometry.hc, D = N * HC, LR = strata::core::kCompiledGeometry.hc_lr;
constexpr int KU = strata::core::kCompiledGeometry.n_expert_used;   // routed experts per token (10 for Flash-Next)
constexpr int64_t FFC = strata::core::kCompiledGeometry.n_ff;   // the routed (and shared) expert width: 640 for Flash-Next
constexpr int S = strata::core::kCompiledGeometry.ssm_state_size, HK = strata::core::kCompiledGeometry.ssm_k_heads, HV = strata::core::kCompiledGeometry.ssm_v_heads, C = strata::core::kCompiledGeometry.ssm_conv_channels;

#if defined(__HIPCC__)
constexpr int kGfx1101CUs = 60;
constexpr int kGfx1101WaveSize = 32;
#endif

#if defined(__HIP_DEVICE_COMPILE__) && !defined(STRATA_HIP_GFX906) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_PF_DPP_WAVE32 1
#else
#define STRATA_PF_DPP_WAVE32 0
#endif

template <int O>
__device__ __forceinline__ float warp_xor_f32(float v) {
#if STRATA_PF_DPP_WAVE32
    const int x = __float_as_int(v);
    if constexpr (O == 16)
        return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false));
    else
        return __int_as_float(__builtin_amdgcn_update_dpp(x, x, 0x160 | O, 0xF, 0xF, false));
#else
    return __shfl_xor_sync(0xffffffffu, v, O);
#endif
}
template <int O>
__device__ __forceinline__ int warp_xor_i32(int v) {
#if STRATA_PF_DPP_WAVE32
    if constexpr (O == 16)
        return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
    else
        return __builtin_amdgcn_update_dpp(v, v, 0x160 | O, 0xF, 0xF, false);
#else
    return __shfl_xor_sync(0xffffffffu, v, O);
#endif
}
__device__ __forceinline__ float warp_sum(float v) {
#if STRATA_PF_DPP_WAVE32
    v += warp_xor_f32<16>(v);
    v += warp_xor_f32<8>(v);
    v += warp_xor_f32<4>(v);
    v += warp_xor_f32<2>(v);
    v += warp_xor_f32<1>(v);
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
#endif
}
__device__ __forceinline__ float warp_sum16(float v) {
#if STRATA_PF_DPP_WAVE32
    v += warp_xor_f32<1>(v);
    v += warp_xor_f32<2>(v);
    v += warp_xor_f32<4>(v);
    v += warp_xor_f32<8>(v);
    return v;
#else
#pragma unroll
    for (int m = 1; m < 16; m <<= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
#endif
}
__device__ __forceinline__ float warp_max(float v) {
#if STRATA_PF_DPP_WAVE32
    v = fmaxf(v, warp_xor_f32<16>(v));
    v = fmaxf(v, warp_xor_f32<8>(v));
    v = fmaxf(v, warp_xor_f32<4>(v));
    v = fmaxf(v, warp_xor_f32<2>(v));
    v = fmaxf(v, warp_xor_f32<1>(v));
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
#endif
}
__device__ __forceinline__ uint16_t bf(float f) {
    uint32_t u = __float_as_uint(f);
    // a NaN stays a quiet NaN, as in bf16_bits.hpp: the rounding add would carry it into -0 or inf
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 64u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
// The BF16 GEMMs' second operand (STRATA_PREFILL_BF16X2): what the BF16 image `hi` left out of f, itself in BF16.
// W.hi + W.lo carries ~16 mantissa bits of the activation - the decode path's FP32 x to within ~1e-5.
__device__ __forceinline__ uint16_t bf_lo(float f, uint16_t hi) { return bf(f - __uint_as_float((uint32_t) hi << 16)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint16_t hf(float f) { return __half_as_ushort(__float2half_rn(f)); }
// A SwiGLU product for an FP16 GEMM: saturated, so a token with a massive activation cannot turn into inf and then
// NaN in the down projection (decode's q8_1 has room to ~8e6; FP16 ends at 65504).  A NaN stays NaN (fminf/fmaxf
// would make it -65504 and hide where it came from); finite values below 65504 round exactly as before.
// STRATA_F16_RANGE=1 (set_f16_range): what reaches FP16's range on this device - the largest |value| the activation
// images converted (hf_sat is their one funnel) and how many were beyond 65504 or NaN; W and Y are counted in gemm.cu.
// Off, the cost is one flag read per value.  The max is kept as float bits (positive floats order as unsigned ints),
// and a thread takes the atomic only when it beats the value it read, so the atomics stop once the max has settled.
#if defined(__HIPCC__)   // HIP only: the CUDA kernels stay exactly as they were (no flag read in hf_sat)
__device__ int g_f16_range_on = 0;
__device__ unsigned g_f16_range_max = 0;
__device__ unsigned long long g_f16_range_over = 0;
__device__ __forceinline__ void f16_range_note(float f) {
    const float a = fabsf(f);
    const unsigned bits = __float_as_uint(a);
    if (bits > g_f16_range_max) atomicMax(&g_f16_range_max, bits);
    if (a > 65504.0f || isnan(f)) atomicAdd(&g_f16_range_over, 1ull);
}
#endif
__device__ __forceinline__ uint16_t hf_sat_value(float f) {
    return hf(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f));
}
__device__ __forceinline__ uint16_t hf_sat(float f) {
#if defined(__HIPCC__)
    if (g_f16_range_on) f16_range_note(f);
#endif
    return hf_sat_value(f);
}

// Turing's FP16 image of the hyper-connection's xn16 (gemm.cu's bf16_to_f16_kernel applied to a BF16 value): the
// writers store what the BF16 tensor-core path would convert, so the GEMM reads it without a conversion pass
__device__ __forceinline__ uint16_t bf_to_hf_conv(uint16_t b) {
    float f = __uint_as_float((uint32_t) b << 16);
    if (f > 65504.0f && !isinf(f)) f = 65504.0f;
    else if (f < -65504.0f && !isinf(f)) f = -65504.0f;
    return __half_as_ushort(__float2half_rn(f));
}
// The prompt path's 16-bit activation image for the BF16-weight GEMMs: BF16, or FP16 where the GEMM library is fast
// only in FP16 (prompt_f16() in gemm.cu: rocBLAS on gfx103x).  Set once per device before the first prompt.
#if defined(__HIPCC__)   // HIP only (#835): the CUDA kernels stay exactly as they were, they never read the flag
__device__ int g_act_f16 = 0;
__device__ __forceinline__ uint16_t act16(float f) { return g_act_f16 ? hf_sat(f) : bf(f); }

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
using pf_bf16_v16_short = short __attribute__((ext_vector_type(16)));
using pf_bf16_v16_bf16  = __bf16 __attribute__((ext_vector_type(16)));

template <typename A, typename B, typename C>
__device__ __forceinline__ auto pf_wmma_bf16_w32_adapt(A a, B b, C c, int)
    -> decltype(__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c)) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

template <typename A, typename B, typename C>
__device__ __forceinline__ C pf_wmma_bf16_w32_adapt(A a, B b, C c, long) {
    using AltT = typename std::conditional<std::is_same<A, pf_bf16_v16_short>::value,
                                           pf_bf16_v16_bf16, pf_bf16_v16_short>::type;
    AltT aa, bb;
    __builtin_memcpy(&aa, &a, sizeof(aa));
    __builtin_memcpy(&bb, &b, sizeof(bb));
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(aa, bb, c);
}

template <typename A, typename B, typename C>
__device__ __forceinline__ C pf_wmma_bf16_w32(A a, B b, C c) {
    return pf_wmma_bf16_w32_adapt(a, b, c, 0);
}
#endif

// 16 x 16-bit (two 16B uint4 halves) loaded from an 8-half XOR-swizzled LDS row.
// q0 is even (ks >> 3), so the two logical 8-half groups are q0 and (q0 | 1) == q0 + 1.
// Applying (q ^ (rr & 7)) to each group independently preserves logical pair order for odd rr.
template <typename Vec>
__device__ __forceinline__ Vec pf_frag_lds_t(const uint16_t* row, int q0, int rr) {
    const int sw = rr & 7;
    const uint4 a = *reinterpret_cast<const uint4*>(row + 8 * (q0 ^ sw));
    const uint4 b = *reinterpret_cast<const uint4*>(row + 8 * ((q0 | 1) ^ sw));
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(Vec, w);
}
#else
__device__ __forceinline__ uint16_t act16(float f) { return bf(f); }
#endif
// block-wide sum for blockDim.x <= 1024, result broadcast
__device__ __forceinline__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sh[w] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    float t = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
    if (w == 0) {
#if STRATA_PF_DPP_WAVE32
        // On gfx1101 Wave32 with <= 256 threads (nw <= 8), only 3 single-cycle DPP steps are needed
        // instead of 5 (skips permlanex16 and row_xmask 8 with identical reduction order).
        if (nw <= 8) {
            t += warp_xor_f32<4>(t);
            t += warp_xor_f32<2>(t);
            t += warp_xor_f32<1>(t);
        } else {
            t = warp_sum(t);
        }
#else
        t = warp_sum(t);
#endif
    }
    if (threadIdx.x == 0) sh[0] = t;
    __syncthreads();
    return sh[0];
}
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {   // #6054: under --serve an ERR line and an immediate end, not a teardown that can hang
        char name[160];
        std::snprintf(name, sizeof name, "prefill %s", what);
        strata::core::exit_device_error(name, cudaGetErrorString(e));
    }
}
unsigned blocks_for(int64_t n, int t = 256) { return (unsigned) ((n + t - 1) / t); }
