// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
// @strata-tier: A
// @strata-lane: L8
//
// engine/include/strata/gfx1101/fast_math_asm.cuh
// Canonical AMD RDNA3 (gfx1101) single-instruction transcendental inline ISA
// helpers (v_rsq_f32, v_exp_f32, v_sin_f32, v_cos_f32 with exact turns range
// reduction) and NaN/Inf-guarded activations with bit-accurate C++20 host
// fallbacks.
#pragma once

#include <cmath>
#include <cstdint>

#include "strata/gfx1101/arch_and_mem.cuh"

namespace strata::gfx1101::math {

// Exact RDNA3 turns normalization constants:
// v_sin_f32 and v_cos_f32 on gfx11 take input in turns (angle / (2*pi)), NOT radians.
inline constexpr float  kInvTwoPiF32  = 0.15915494309189533577f;
inline constexpr double kInvTwoPiF64  = 0.15915494309189533577;
inline constexpr double kTwoPiF64     = 6.28318530717958647692;
inline constexpr float  kLog2EF32     = 1.44269504088896340736f;
inline constexpr float  kDefaultRsqClamp = 1.0e-30f;

// ============================================================================
// 1. Finite Sanitization
// ============================================================================

/// Returns `x` if finite, otherwise `fallback` (default `0.0f`).
STRATA_GFX1101_HD float sanitize_finite_f32(float x, float fallback = 0.0f) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return isfinite(x) ? x : fallback;
#else
    return std::isfinite(x) ? x : fallback;
#endif
}

// ============================================================================
// 2. Single-Instruction RDNA3 Transcendentals (v_rsq_f32, v_exp_f32)
// ============================================================================

/// Fast RDNA3 reciprocal square root (`v_rsq_f32`) with non-positive/non-finite
/// input guard (`min_clamp` default `1e-30f`).
STRATA_GFX1101_HD float rsq_f32(float x, float min_clamp = kDefaultRsqClamp) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const float safe_clamp = (isfinite(min_clamp) && min_clamp > 0.0f) ? min_clamp : kDefaultRsqClamp;
    const float safe_x = (isfinite(x) && x > safe_clamp) ? x : safe_clamp;
#if defined(__GFX11__)
    float inv = 0.0f;
    __asm__("v_rsq_f32 %0, %1" : "=v"(inv) : "v"(safe_x));
    return inv;
#else
    return rsqrtf(safe_x);
#endif
#else
    const float safe_clamp = (std::isfinite(min_clamp) && min_clamp > 0.0f) ? min_clamp : kDefaultRsqClamp;
    const float safe_x = (std::isfinite(x) && x > safe_clamp) ? x : safe_clamp;
    return 1.0f / std::sqrt(safe_x);
#endif
}

/// Raw IEEE-754 RDNA3 reciprocal square root (`v_rsq_f32`) without clamping
/// (preserves +Inf/NaN for non-positive or non-finite inputs).
STRATA_GFX1101_HD float rsq_f32_raw(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    float inv = 0.0f;
    __asm__("v_rsq_f32 %0, %1" : "=v"(inv) : "v"(x));
    return inv;
#elif defined(__HIP_DEVICE_COMPILE__)
    return rsqrtf(x);
#else
    return 1.0f / std::sqrt(x);
#endif
}

/// Fast RDNA3 base-2 exponential (`v_exp_f32`) for online softmax & decay gates.
STRATA_GFX1101_HD float exp2_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    float out = 0.0f;
    __asm__("v_exp_f32 %0, %1" : "=v"(out) : "v"(x));
    return out;
#elif defined(__HIP_DEVICE_COMPILE__)
    return exp2f(x);
#else
    return std::exp2(x);
#endif
}

/// Fast RDNA3 natural exponential via `exp2_f32(x * log2(e))` on GFX11,
/// `expf` on other device targets, and `std::exp` on host.
STRATA_GFX1101_HD float exp_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    return exp2_f32(x * kLog2EF32);
#elif defined(__HIP_DEVICE_COMPILE__)
    return expf(x);
#else
    return std::exp(x);
#endif
}

// ============================================================================
// 3. Exact Turns Range Reduction & RDNA3 v_sin_f32 / v_cos_f32
// ============================================================================

/// Converts an FP32 radian angle to RDNA3 turns: `turns = angle * (1 / (2*pi))`.
STRATA_GFX1101_HD float angle_f32_to_turns(float angle_rad) noexcept {
    return sanitize_finite_f32(angle_rad) * kInvTwoPiF32;
}

/// Range-reduces a 1M-context FP64 radian angle to fractional turns in [0.0f, 1.0f)
/// so `v_sin_f32` / `v_cos_f32` retain full 24-bit mantissa phase precision at pos = 1M+.
STRATA_GFX1101_HD float angle_f64_to_frac_turns(double angle_rad) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    if (!isfinite(angle_rad)) {
        return 0.0f;
    }
    const double raw_turns = angle_rad * kInvTwoPiF64;
    const float frac = static_cast<float>(raw_turns - floor(raw_turns));
    return (frac >= 1.0f) ? 0.0f : frac;
#else
    if (!std::isfinite(angle_rad)) {
        return 0.0f;
    }
    const double raw_turns = angle_rad * kInvTwoPiF64;
    const float frac = static_cast<float>(raw_turns - std::floor(raw_turns));
    return (frac >= 1.0f) ? 0.0f : frac;
#endif
}

/// Single-instruction RDNA3 transcendental sin/cos taking normalized turns (`angle / (2*pi)`).
/// Reduces `turns` to fractional turns in [0, 1) and guards non-finite inputs.
STRATA_GFX1101_HD void sincos_turns_f32(float turns, float& out_sin, float& out_cos) noexcept {
    float safe_turns = sanitize_finite_f32(turns);
#if defined(__HIP_DEVICE_COMPILE__)
    safe_turns -= floorf(safe_turns);
#else
    safe_turns -= std::floor(safe_turns);
#endif
    if (safe_turns >= 1.0f) {
        safe_turns = 0.0f;
    }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    float s = 0.0f;
    float c = 1.0f;
    __asm__("v_sin_f32 %0, %1" : "=v"(s) : "v"(safe_turns));
    __asm__("v_cos_f32 %0, %1" : "=v"(c) : "v"(safe_turns));
    out_sin = s;
    out_cos = c;
#elif defined(__HIP_DEVICE_COMPILE__)
    const double rad = static_cast<double>(safe_turns) * kTwoPiF64;
    double sd = 0.0;
    double cd = 1.0;
    sincos(rad, &sd, &cd);
    out_sin = static_cast<float>(sd);
    out_cos = static_cast<float>(cd);
#else
    const double rad = static_cast<double>(safe_turns) * kTwoPiF64;
    out_sin = static_cast<float>(std::sin(rad));
    out_cos = static_cast<float>(std::cos(rad));
#endif
}

/// Convenience RDNA3 sin/cos helper from FP32 radians using exact turns normalization.
STRATA_GFX1101_HD void sincos_rad_f32(float angle_rad, float& out_sin, float& out_cos) noexcept {
    const float turns = angle_f32_to_turns(angle_rad);
    sincos_turns_f32(turns, out_sin, out_cos);
}

// ============================================================================
// 4. Numerically Safe Activations (Sigmoid, SiLU, Softplus, Clamped ReLU^2)
// ============================================================================

/// Overflow- and NaN-safe logistic sigmoid: `1 / (1 + exp(-x))`.
STRATA_GFX1101_HD float safe_sigmoid_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    if (!isfinite(x)) {
        return (x != x) ? 0.5f : ((x > 0.0f) ? 1.0f : 0.0f);
    }
    const float xc = fminf(fmaxf(x, -88.0f), 88.0f);
#else
    if (!std::isfinite(x)) {
        return (x != x) ? 0.5f : ((x > 0.0f) ? 1.0f : 0.0f);
    }
    const float xc = (x < -88.0f) ? -88.0f : ((x > 88.0f) ? 88.0f : x);
#endif
    return 1.0f / (1.0f + exp_f32(-xc));
}

/// Overflow- and NaN-safe SiLU (Swish): `x * sigmoid(x)`.
STRATA_GFX1101_HD float safe_silu_f32(float x) noexcept {
    const float sx = sanitize_finite_f32(x, 0.0f);
    if (sx < -88.0f) {
        return 0.0f;
    }
    return sx * safe_sigmoid_f32(sx);
}

/// Overflow- and NaN-safe Softplus: `(1 / beta) * log(1 + exp(beta * x))`,
/// switching to linear `x` when `beta * x > threshold` (default 20.0f).
STRATA_GFX1101_HD float safe_softplus_f32(
    float x,
    float beta = 1.0f,
    float threshold = 20.0f) noexcept {
    const float sx = sanitize_finite_f32(x, 0.0f);
    const float raw_b = sanitize_finite_f32(beta, 1.0f);
    const float sb = (raw_b >= 1.0e-30f) ? raw_b : 1.0f;
    const float raw_t = sanitize_finite_f32(threshold, 20.0f);
    const float st = (raw_t < 0.0f) ? 0.0f : ((raw_t > 88.0f) ? 88.0f : raw_t);
    const float bx = sb * sx;
    if (bx > st) {
        return sx;
    }
    if (bx < -88.0f) {
        return 0.0f;
    }
#if defined(__HIP_DEVICE_COMPILE__)
    return log1pf(exp_f32(bx)) / sb;
#else
    return std::log1p(exp_f32(bx)) / sb;
#endif
}

/// Clamped squared ReLU: `min(max(0, x)^2, max_val)` with non-finite guard
/// (default `max_val = 65504.0f` for FP16 downstream safety).
STRATA_GFX1101_HD float clamped_relu2_f32(float x, float max_val = 65504.0f) noexcept {
    const float sx = sanitize_finite_f32(x, 0.0f);
    const float safe_max = sanitize_finite_f32(max_val, 0.0f);
    if (sx <= 0.0f || safe_max <= 0.0f) {
        return 0.0f;
    }
    const float sq = sx * sx;
    return (sq > safe_max) ? safe_max : sq;
}

}  // namespace strata::gfx1101::math
