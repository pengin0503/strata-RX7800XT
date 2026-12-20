#pragma once

// Canonical cross-backend (CUDA + HIP + Host) FP32 activation & math helpers.
// Header-only; matches Strata's numerical contracts across elementwise, GDN,
// MoE SwiGLU (including Ling clamped forms), and vision GELU kernels.

#include <cmath>
#include <cstdint>
#include <cstring>

#pragma push_macro("STRATA_DMATH_HD")
#undef STRATA_DMATH_HD
#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_DMATH_HD __host__ __device__ __forceinline__
#else
#define STRATA_DMATH_HD inline
#endif

namespace strata::kernels {

namespace detail {

// IEEE-754 bit-level classification helpers so -ffast-math / --use_fast_math
// cannot fold away NaN / Inf guards.
STRATA_DMATH_HD std::uint32_t f32_bits(float x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return static_cast<std::uint32_t>(__float_as_uint(x));
#else
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
#endif
}

STRATA_DMATH_HD bool is_nan_f32(float x) {
    const std::uint32_t b = f32_bits(x);
    return (b & 0x7f800000u) == 0x7f800000u && (b & 0x007fffffu) != 0u;
}

STRATA_DMATH_HD bool is_neg_inf_f32(float x) {
    return f32_bits(x) == 0xff800000u;
}

STRATA_DMATH_HD bool is_pos_inf_f32(float x) {
    return f32_bits(x) == 0x7f800000u;
}

STRATA_DMATH_HD bool is_inf_f32(float x) {
    return (f32_bits(x) & 0x7fffffffu) == 0x7f800000u;
}

STRATA_DMATH_HD float clamp_max_prop_nan(float x, float hi) {
    if (is_nan_f32(x) || is_nan_f32(hi)) return x + hi;
    return (x > hi) ? hi : x;
}

STRATA_DMATH_HD float clamp_prop_nan(float x, float lo, float hi) {
    if (is_nan_f32(x) || is_nan_f32(lo) || is_nan_f32(hi)) return x + lo + hi;
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

}  // namespace detail

/// Logistic sigmoid: 1 / (1 + exp(-x)), preserving NaN and avoiding exp overflow.
STRATA_DMATH_HD float sigmoid_f32(float x) {
    if (detail::is_nan_f32(x)) return x;
    if (x < -88.0f) return 0.0f;
    if (x > 88.0f) return 1.0f;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return 1.0f / (1.0f + expf(-x));
#else
    return 1.0f / (1.0f + std::exp(-x));
#endif
}

/// SiLU / Swish activation: x / (1 + exp(-x)), returning 0 for x < -88 (including -Inf).
STRATA_DMATH_HD float silu_f32(float x) {
    if (detail::is_nan_f32(x)) return x;
    if (detail::is_neg_inf_f32(x) || x < -88.0f) return 0.0f;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return x / (1.0f + expf(-x));
#else
    return x / (1.0f + std::exp(-x));
#endif
}

/// Numerically stable softplus: log(1 + exp(x)) with linear branch for x > 20
/// and explicit bit-level NaN / +/-inf handling (safe under -ffast-math).
STRATA_DMATH_HD float softplus_f32(float x) {
    if (detail::is_nan_f32(x)) return x;
    if (detail::is_pos_inf_f32(x)) return x;
    if (detail::is_neg_inf_f32(x) || x < -88.0f) return 0.0f;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return x > 20.0f ? x : log1pf(expf(x));
#else
    return x > 20.0f ? x : std::log1p(std::exp(x));
#endif
}

/// SwiGLU with optional Ling-style clamping (propagating NaN in g, u, or lim):
///   - lim <= 0: silu(g) * u
///   - lim > 0 && post_silu: min(silu(g), lim) * clamp(u, -lim, lim)
///   - lim > 0 && !post_silu: silu(min(g, lim)) * clamp(u, -lim, lim)
STRATA_DMATH_HD float swiglu_clamped_f32(float g, float u, float lim = 0.0f, bool post_silu = false) {
    if (detail::is_nan_f32(lim)) return lim;
    if (lim > 0.0f) {
        if (detail::is_nan_f32(g) || detail::is_nan_f32(u)) return g + u;
        const float gg = post_silu ? detail::clamp_max_prop_nan(silu_f32(g), lim)
                                   : silu_f32(detail::clamp_max_prop_nan(g, lim));
        return gg * detail::clamp_prop_nan(u, -lim, lim);
    }
    return silu_f32(g) * u;
}

/// GELU (tanh approximation): 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))).
/// Returns 0 for -Inf instead of -Inf * 0 = NaN.
STRATA_DMATH_HD float gelu_tanh_f32(float x) {
    if (detail::is_nan_f32(x)) return x;
    if (detail::is_neg_inf_f32(x)) return 0.0f;
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * fmaf(kCoeff * x * x, x, x)));
#else
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * std::fma(kCoeff * x * x, x, x)));
#endif
}

/// Exact GELU (erf): 0.5 * x * (1 + erf(x / sqrt(2))).
/// Returns 0 for -Inf instead of -Inf * 0 = NaN.
STRATA_DMATH_HD float gelu_erf_f32(float x) {
    if (detail::is_nan_f32(x)) return x;
    if (detail::is_neg_inf_f32(x)) return 0.0f;
    constexpr float kInvSqrt2 = 0.7071067811865476f;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
#else
    return 0.5f * x * (1.0f + std::erf(x * kInvSqrt2));
#endif
}

}  // namespace strata::kernels

#pragma pop_macro("STRATA_DMATH_HD")
