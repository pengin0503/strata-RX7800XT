#pragma once
// ============================================================================
// Strata Engine Shared Device/Host Safe Math & Alignment Primitives (SSOT)
//
// Canonical header for engine/src/{kernels,prefill,q4lite,glimmer,...}.
// DO NOT copy-paste safe_sigmoid / safe_silu / safe_exp / safe_rsqrt /
// is_aligned16 into individual .cu/.cuh/.hip/.hpp files; #include this header
// and delegate here (see docs/MODEL_DEDUP_ARCHITECTURE.md).
// ============================================================================

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_SRC_HD __host__ __device__ __forceinline__
#else
#define STRATA_SRC_HD inline
#endif

namespace strata::src_common {

// ----------------------------------------------------------------------------
// Alignment helpers
// ----------------------------------------------------------------------------
STRATA_SRC_HD bool is_aligned16(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

template <typename... Ptrs>
STRATA_SRC_HD bool all_aligned16(const Ptrs*... ptrs) noexcept {
    std::uintptr_t mask = 0u;
    ((mask |= reinterpret_cast<std::uintptr_t>(ptrs)), ...);
    return (mask & 15u) == 0u;
}

// ----------------------------------------------------------------------------
// Safe exponential helpers
// ----------------------------------------------------------------------------
STRATA_SRC_HD float safe_exp_f32(float x, float lo = -80.0f, float hi = 80.0f) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    if (!isfinite(x)) return 0.0f;
    const float xc = fminf(fmaxf(x, lo), hi);
    return __expf(xc);
#else
    if (!std::isfinite(x)) return 0.0f;
    const float xc = std::fmin(std::fmax(x, lo), hi);
    return std::exp(xc);
#endif
}

STRATA_SRC_HD float safe_decay_exp_f32(float g) noexcept {
    return safe_exp_f32(g, -80.0f, 0.0f);
}

// ----------------------------------------------------------------------------
// Safe sigmoid / SiLU helpers
//   - *_88: IEEE expf with [-88, 88] clamp (used by q4lite HC / MTP / GDN)
//   - *_80_fast: fast __expf with [-80, 80] clamp (used by prefill / fused_gdn)
// ----------------------------------------------------------------------------
STRATA_SRC_HD float safe_sigmoid_88(float x) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    if (!isfinite(x)) return x > 0.0f ? 1.0f : 0.0f;
    const float xc = fminf(fmaxf(x, -88.0f), 88.0f);
    return 1.0f / (1.0f + expf(-xc));
#else
    if (!std::isfinite(x)) return x > 0.0f ? 1.0f : 0.0f;
    const float xc = std::fmin(std::fmax(x, -88.0f), 88.0f);
    return 1.0f / (1.0f + std::exp(-xc));
#endif
}

STRATA_SRC_HD float safe_silu_88(float x) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    if (!isfinite(x)) return 0.0f;
    const float xc = fminf(fmaxf(x, -88.0f), 88.0f);
    return x / (1.0f + expf(-xc));
#else
    if (!std::isfinite(x)) return 0.0f;
    const float xc = std::fmin(std::fmax(x, -88.0f), 88.0f);
    return x / (1.0f + std::exp(-xc));
#endif
}

STRATA_SRC_HD float safe_sigmoid_80_fast(float x) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    if (!isfinite(x)) return 0.5f;
    const float xc = fminf(fmaxf(x, -80.0f), 80.0f);
    return 1.0f / (1.0f + __expf(-xc));
#else
    if (!std::isfinite(x)) return 0.5f;
    const float xc = std::fmin(std::fmax(x, -80.0f), 80.0f);
    return 1.0f / (1.0f + std::exp(-xc));
#endif
}

STRATA_SRC_HD float safe_silu_80_fast(float x) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    if (!isfinite(x)) return 0.0f;
    const float xc = fminf(fmaxf(x, -80.0f), 80.0f);
    return xc / (1.0f + __expf(-xc));
#else
    if (!std::isfinite(x)) return 0.0f;
    const float xc = std::fmin(std::fmax(x, -80.0f), 80.0f);
    return xc / (1.0f + std::exp(-xc));
#endif
}

// ----------------------------------------------------------------------------
// Safe reciprocal square root helpers
// ----------------------------------------------------------------------------
STRATA_SRC_HD float safe_rsqrt_f32(float denom) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return (denom > 0.0f && isfinite(denom)) ? rsqrtf(denom) : 0.0f;
#else
    return (denom > 0.0f && std::isfinite(denom)) ? (1.0f / std::sqrt(denom)) : 0.0f;
#endif
}

STRATA_SRC_HD float safe_rsqrt_norm_f32(float ss, float eps) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const float d = ss + fmaxf(eps, 1e-12f);
    return (d > 0.0f && isfinite(d)) ? rsqrtf(d) : 0.0f;
#else
    const float d = ss + std::fmax(eps, 1e-12f);
    return (d > 0.0f && std::isfinite(d)) ? (1.0f / std::sqrt(d)) : 0.0f;
#endif
}

}  // namespace strata::src_common
