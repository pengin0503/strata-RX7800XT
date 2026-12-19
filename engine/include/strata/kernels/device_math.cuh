#pragma once

// Canonical cross-backend (CUDA + HIP + Host) FP32 activation & math helpers.
// Header-only; matches Strata's numerical contracts across elementwise, GDN,
// MoE SwiGLU (including Ling clamped forms), and vision GELU kernels.

#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_DMATH_HD __host__ __device__ __forceinline__
#else
#define STRATA_DMATH_HD inline
#endif

namespace strata::kernels {

/// Logistic sigmoid: 1 / (1 + exp(-x)).
STRATA_DMATH_HD float sigmoid_f32(float x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return 1.0f / (1.0f + expf(-x));
#else
    return 1.0f / (1.0f + std::exp(-x));
#endif
}

/// SiLU / Swish activation: x / (1 + exp(-x)), returning 0 for -Inf.
STRATA_DMATH_HD float silu_f32(float x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    if (isinf(x) && x < 0.0f) return 0.0f;
    return x / (1.0f + expf(-x));
#else
    if (std::isinf(x) && x < 0.0f) return 0.0f;
    return x / (1.0f + std::exp(-x));
#endif
}

/// Numerically stable softplus: log(1 + exp(x)) with linear branch for x > 20
/// and explicit NaN / +/-inf handling.
STRATA_DMATH_HD float softplus_f32(float x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    if (isnan(x)) return x;
    if (!isfinite(x)) return x > 0.0f ? x : 0.0f;
    return x > 20.0f ? x : log1pf(expf(x));
#else
    if (std::isnan(x)) return x;
    if (!std::isfinite(x)) return x > 0.0f ? x : 0.0f;
    return x > 20.0f ? x : std::log1p(std::exp(x));
#endif
}

/// SwiGLU with optional Ling-style clamping:
///   - lim <= 0: silu(g) * u
///   - lim > 0 && post_silu: min(silu(g), lim) * clamp(u, -lim, lim)
///   - lim > 0 && !post_silu: silu(min(g, lim)) * clamp(u, -lim, lim)
STRATA_DMATH_HD float swiglu_clamped_f32(float g, float u, float lim = 0.0f, bool post_silu = false) {
    if (lim > 0.0f) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        const float gg = post_silu ? fminf(silu_f32(g), lim) : silu_f32(fminf(g, lim));
        return gg * fmaxf(-lim, fminf(u, lim));
#else
        const float gg = post_silu ? std::fmin(silu_f32(g), lim) : silu_f32(std::fmin(g, lim));
        return gg * std::fmax(-lim, std::fmin(u, lim));
#endif
    }
    return silu_f32(g) * u;
}

/// GELU (tanh approximation): 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))).
STRATA_DMATH_HD float gelu_tanh_f32(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * fmaf(kCoeff * x * x, x, x)));
#else
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * std::fma(kCoeff * x * x, x, x)));
#endif
}

/// Exact GELU (erf): 0.5 * x * (1 + erf(x / sqrt(2))).
STRATA_DMATH_HD float gelu_erf_f32(float x) {
    constexpr float kInvSqrt2 = 0.7071067811865476f;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
#else
    return 0.5f * x * (1.0f + std::erf(x * kInvSqrt2));
#endif
}

}  // namespace strata::kernels

#undef STRATA_DMATH_HD