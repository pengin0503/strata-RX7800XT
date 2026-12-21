#pragma once
// Wave s11p33 (Track 10): Unified Cross-Engine Numerical Quality Contract.
// Pure C++20 host+device header-only primitives & quality thresholds for RX 7800 XT (gfx1101).
// Zero edits to engine/include/strata/ or engine/src/mix/; SCR = 0 B; zero v_dot4_i32_i8.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::core::quality {

// ---- Shared numerical safety constants ----
inline constexpr float  kFp16MaxFinite          = 65504.0f;
inline constexpr float  kQ8ScaleCeiling         = 515.5f;
inline constexpr double kRouterRenormFloor      = 6.103515625e-5;  // 2^-14
inline constexpr float  kSoftmaxExpUnderflow    = -103.972077f;    // ln(FLT_TRUE_MIN)
inline constexpr double kRopeMaxPhaseErr1M      = 1.0e-6;          // rad at pos = 1,000,000
inline constexpr double kSpecVerifyMaxTvd       = 1.0e-12;         // exact FP64 marginal
inline constexpr double kLogprobRecenterThresh  = 1.0e-16;         // widens DBL_MIN guard
inline constexpr double kQsaNeumaierMaxDrift1M  = 1.0e-6;

// ---- Track 1: Safe clamped online-softmax exp & division ----
[[nodiscard]] inline float safe_softmax_exp_f32(float diff) noexcept {
    if (!std::isfinite(diff)) return (diff > 0.0f) ? 1.0f : 0.0f;
    if (diff > 0.0f) return 1.0f;
    if (diff < kSoftmaxExpUnderflow) return 0.0f;
    return std::exp(diff);
}

[[nodiscard]] inline float safe_softmax_norm_f32(float acc, float denom) noexcept {
    return (denom > 0.0f && std::isfinite(denom) && std::isfinite(acc)) ? (acc / denom) : 0.0f;
}

inline void neumaier_add_f64(double& sum, double& comp, double val) noexcept {
    const double t = sum + val;
    comp += (std::fabs(sum) >= std::fabs(val)) ? ((sum - t) + val) : ((val - t) + sum);
    sum = t;
}

inline void neumaier_fma_f32(float& sum, float& comp, float a, float b) noexcept {
    const float prod = a * b;
    const float t = sum + prod;
    comp += (std::fabs(sum) >= std::fabs(prod)) ? ((sum - t) + prod) : ((prod - t) + sum);
    sum = t;
}

// ---- Track 2: FP64 range-reduced RoPE (eliminates 1M-token FP32 phase drift) ----
inline void rope_cs_f64_reduced(
    int64_t pos, int pair, int n_rot, double freq_base,
    double freq_scale, double corr_low, double corr_high,
    double ext_factor, double attn_factor,
    float& c_out, float& s_out) noexcept {
    constexpr double kTwoPi    = 6.283185307179586476925286766559;
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    const double safe_base = (freq_base > 1.0 && std::isfinite(freq_base)) ? freq_base : 1.0e7;
    const int safe_nrot = (n_rot > 0) ? n_rot : 64;
    const double inv = std::pow(safe_base, -2.0 * static_cast<double>(pair) / static_cast<double>(safe_nrot));
    const double extrap = static_cast<double>(pos) * inv;
    double theta = freq_scale * extrap;
    double ms = attn_factor;
    if (ext_factor != 0.0 && freq_scale > 0.0 && std::isfinite(freq_scale)) {
        const double span = (corr_high - corr_low > 0.001) ? (corr_high - corr_low) : 0.001;
        double y = (static_cast<double>(pair) - corr_low) / span;
        y = (y < 0.0) ? 0.0 : ((y > 1.0) ? 1.0 : y);
        const double ramp = (1.0 - y) * ext_factor;
        theta = theta * (1.0 - ramp) + extrap * ramp;
        ms *= 1.0 + 0.1 * std::log(1.0 / freq_scale);
    }
    const double k = std::nearbyint(theta * kInvTwoPi);
    const double r = std::fma(-k, kTwoPi, theta);
    const float cf = static_cast<float>(std::cos(r) * ms);
    const float sf = static_cast<float>(std::sin(r) * ms);
    c_out = std::isfinite(cf) ? cf : 1.0f;
    s_out = std::isfinite(sf) ? sf : 0.0f;
}

// Overflow/underflow-safe amax-scaled RMSNorm inverse scale.
[[nodiscard]] inline float safe_rmsnorm_inv_scale(const float* x, size_t n, float eps) noexcept {
    if (!x || n == 0) return 0.0f;
    float amax = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(x[i])) return 0.0f;
        const float a = std::fabs(x[i]);
        if (a > amax) amax = a;
    }
    const float eps_safe = (std::isfinite(eps) && eps >= 0.0f) ? eps : 0.0f;
    if (amax == 0.0f) {
        return (eps_safe > 0.0f) ? (1.0f / std::sqrt(eps_safe)) : 0.0f;
    }
    double ss_scaled = 0.0;
    const double inv_amax = 1.0 / static_cast<double>(amax);
    for (size_t i = 0; i < n; ++i) {
        const double u = static_cast<double>(x[i]) * inv_amax;
        ss_scaled += u * u;
    }
    const double mean_sq_scaled = ss_scaled / static_cast<double>(n);
    const double eps_scaled = static_cast<double>(eps_safe) * inv_amax * inv_amax;
    const double inv_rms = (1.0 / std::sqrt(mean_sq_scaled + eps_scaled)) * inv_amax;
    return std::isfinite(inv_rms) ? static_cast<float>(inv_rms) : 0.0f;
}

// ---- Track 4: MoE Router safe renormalization ----
[[nodiscard]] inline double safe_router_renorm_denom(double sum) noexcept {
    return (std::isfinite(sum) && sum > kRouterRenormFloor) ? sum : kRouterRenormFloor;
}

// ---- Track 7: Exact FP64 speculative rejection acceptance probability ----
[[nodiscard]] inline double exact_spec_accept_prob_f64(double p_tok, double q_tok) noexcept {
    if (!std::isfinite(p_tok) || p_tok <= 0.0) return 0.0;
    if (!std::isfinite(q_tok) || q_tok <= 0.0) return 0.0;
    return (p_tok < q_tok) ? (p_tok / q_tok) : 1.0;
}

// ---- Reference quality metrics (RMSE & Cosine Similarity) ----
[[nodiscard]] inline double compute_rmse_f64(const float* ref, const float* test, size_t n) noexcept {
    if (!ref || !test || n == 0) return 0.0;
    double sum_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(ref[i]) - static_cast<double>(test[i]);
        sum_sq += d * d;
    }
    return std::sqrt(sum_sq / static_cast<double>(n));
}

[[nodiscard]] inline double compute_cosine_sim_f64(const float* a, const float* b, size_t n) noexcept {
    if (!a || !b || n == 0) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    return (denom > 0.0 && std::isfinite(denom)) ? (dot / denom) : 0.0;
}

}  // namespace strata::core::quality
