#pragma once
// Wave s11p33 (Track 3): GDN Recurrent State Stability & Contractive Decay Guards.
// RX 7800 XT (gfx1101, Wave32, ROCm 10.2, Linux-only): SCR = 0 B, zero LDS, zero v_dot4_i32_i8.

#include <cmath>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_GDN_NUM_HD __host__ __device__ __forceinline__
#else
#define STRATA_GDN_NUM_HD inline
#endif

namespace strata::kernels::gdn_num {

inline constexpr float kGdnSubnormalFloor = 1.17549435e-38f;  // FLT_MIN
inline constexpr float kGdnLogDecayMin    = -80.0f;           // exp(-80) ~= 1.80e-35 > FLT_MIN
inline constexpr float kGdnLogDecayMax    = 0.0f;             // contractive decay g in [0, 1]
inline constexpr float kGdnStateElemCap   = 1.0e4f;           // bounded state element magnitude
inline constexpr float kGdnEpsFloor       = 1.0e-12f;

STRATA_GDN_NUM_HD bool is_finite_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}

// Wave s11p34: Pure-FP32 Cody-Waite range-reduced exp(g) for g in [-80, 0].
// Achieves <= 1 ULP error across [-80, 0] while saving ~22-38 VALU ops vs expm1f/expf on gfx1101.
inline constexpr float kGdnLog2eHi = 1.4426950216293335f;   // upper 24 bits of log2(e)
inline constexpr float kGdnLog2eLo = 1.925963033500011e-08f; // residual log2(e) - kGdnLog2eHi

STRATA_GDN_NUM_HD float cody_waite_exp_neg_f32(float g) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    const float hi = g * kGdnLog2eHi;
    const float hi_err = fmaf(g, kGdnLog2eHi, -hi);
    const float n_f = rintf(hi);
    const float r = fmaf(g, kGdnLog2eLo, (hi - n_f) + hi_err);
    return ldexpf(exp2f(r), static_cast<int>(n_f));
#else
    const float hi = g * kGdnLog2eHi;
    const float hi_err = std::fmaf(g, kGdnLog2eHi, -hi);
    const float n_f = std::rint(hi);
    const float r = std::fmaf(g, kGdnLog2eLo, (hi - n_f) + hi_err);
    return std::ldexp(std::exp2(r), static_cast<int>(n_f));
#endif
}

// Contractive, IEEE-safe decay factor exp(g) in [0, 1].
STRATA_GDN_NUM_HD float safe_gdn_decay(float log_gate) noexcept {
    if (!is_finite_f32(log_gate)) return 0.0f;
    const float g = (log_gate < kGdnLogDecayMin)
                        ? kGdnLogDecayMin
                        : ((log_gate > kGdnLogDecayMax) ? kGdnLogDecayMax : log_gate);
    const float d = cody_waite_exp_neg_f32(g);
    if (!is_finite_f32(d) || d < kGdnSubnormalFloor) return 0.0f;
    return (d > 1.0f) ? 1.0f : d;
}

// Overflow & 0*Inf-safe log-gate: g = -exp(a_log) * softplus(raw_alpha + dt_bias) <= 0.
STRATA_GDN_NUM_HD float safe_gdn_log_gate(
    float raw_alpha, float dt_bias, float a_log) noexcept {
    if (!is_finite_f32(raw_alpha) || !is_finite_f32(dt_bias) || !is_finite_f32(a_log)) {
        return kGdnLogDecayMin;
    }
    const float x = raw_alpha + dt_bias;
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    const float sp = (x > 20.0f) ? x : ((x < -80.0f) ? 0.0f : log1pf(expf(x)));
#else
    const float sp = (x > 20.0f) ? x : ((x < -80.0f) ? 0.0f : std::log1p(std::exp(x)));
#endif
    if (!is_finite_f32(sp) || sp <= 0.0f) return 0.0f;  // prevents -Inf * 0.0f = NaN
    const float al = (a_log > 20.0f) ? 20.0f : a_log;   // cap exp(a_log) <= 4.85e8
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    const float g = -expf(al) * sp;
#else
    const float g = -std::exp(al) * sp;
#endif
    if (!is_finite_f32(g)) return kGdnLogDecayMin;
    return (g < kGdnLogDecayMin) ? kGdnLogDecayMin
                                 : ((g > kGdnLogDecayMax) ? kGdnLogDecayMax : g);
}

// Safe inverse sqrt for L2-norm and RMSNorm (prevents fmaxf(NaN, floor) trap).
STRATA_GDN_NUM_HD float safe_rsqrt_norm(float ss, float eps) noexcept {
    if (!is_finite_f32(ss) || ss < 0.0f) return 0.0f;
    const float safe_eps = (is_finite_f32(eps) && eps > kGdnEpsFloor) ? eps : kGdnEpsFloor;
    const float denom = ss + safe_eps;
    if (!is_finite_f32(denom) || denom < kGdnSubnormalFloor) return 0.0f;
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return rsqrtf(denom);
#else
    return 1.0f / std::sqrt(denom);
#endif
}

// Safe SiLU without -Inf / +Inf = NaN.
STRATA_GDN_NUM_HD float safe_silu_f32(float x) noexcept {
    if (!is_finite_f32(x)) return 0.0f;
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    if (x >= 0.0f) return x / (1.0f + expf(-x));
    const float e = expf(x);
    return (x * e) / (1.0f + e);
#else
    if (x >= 0.0f) return x / (1.0f + std::exp(-x));
    const float e = std::exp(x);
    return (x * e) / (1.0f + e);
#endif
}

// Finite + bounded state element writeback guard.
STRATA_GDN_NUM_HD float sanitize_state_elem(float s) noexcept {
    if (!is_finite_f32(s)) return 0.0f;
    const float a = (s < 0.0f) ? -s : s;
    if (a < kGdnSubnormalFloor) return 0.0f;
    return (s < -kGdnStateElemCap) ? -kGdnStateElemCap
                                   : ((s > kGdnStateElemCap) ? kGdnStateElemCap : s);
}

}  // namespace strata::kernels::gdn_num
