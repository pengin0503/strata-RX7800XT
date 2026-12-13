#pragma once
// Sink-Aware Attention & Fast RDNA 3 Wave32 [13/6] Rational Minimax Logit Softcap Planner.
// Dynamic env toggle STRATA_SINK_SOFTCAP_ATTN (default OFF, never cached).

#include "sota_common_primitives.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::core {

inline constexpr const char* kEnvSinkSoftcapAttn = "STRATA_SINK_SOFTCAP_ATTN";

inline constexpr float kGemmaAttnLogitSoftcap = 50.0f;
inline constexpr float kGemmaFinalLogitSoftcap = 30.0f;
inline constexpr float kGrokAttnLogitSoftcap = 30.0f;
inline constexpr float kWave32TanhClampThreshold = 9.0f;

inline bool sink_softcap_attn_enabled() noexcept {
    return env_flag_enabled(kEnvSinkSoftcapAttn);
}

namespace sink_softcap_detail {

// [13/6] odd rational minimax approximant for tanh(x) on [-9, 9] (9 FMAs + 1 div).
inline constexpr float kAlpha13 = -2.76076847742355e-16f;
inline constexpr float kAlpha11 =  2.00018790482477e-13f;
inline constexpr float kAlpha9  = -8.60467152213735e-11f;
inline constexpr float kAlpha7  =  5.12229709037114e-08f;
inline constexpr float kAlpha5  =  1.48572235717979e-05f;
inline constexpr float kAlpha3  =  6.37261928875436e-04f;
inline constexpr float kAlpha1  =  4.89352455891786e-03f;

inline constexpr float kBeta6   =  1.19825839466702e-06f;
inline constexpr float kBeta4   =  1.18534705686654e-04f;
inline constexpr float kBeta2   =  2.26843463243900e-03f;
inline constexpr float kBeta0   =  4.89352518554385e-03f;

inline bool is_neg_inf(float x) noexcept { return std::isinf(x) && x < 0.0f; }
inline bool is_pos_inf(float x) noexcept { return std::isinf(x) && x > 0.0f; }
inline bool is_valid_softcap(float cap) noexcept { return std::isfinite(cap) && cap > 0.0f; }

inline float eval_minimax_tanh_core(float x) noexcept {
    const float x2 = x * x;
    float p = std::fma(kAlpha13, x2, kAlpha11);
    p = std::fma(p, x2, kAlpha9);
    p = std::fma(p, x2, kAlpha7);
    p = std::fma(p, x2, kAlpha5);
    p = std::fma(p, x2, kAlpha3);
    p = std::fma(p, x2, kAlpha1);

    float q = std::fma(kBeta6, x2, kBeta4);
    q = std::fma(q, x2, kBeta2);
    q = std::fma(q, x2, kBeta0);

    return std::clamp((x * p) / q, -1.0f, 1.0f);
}

inline void zero_fill(float* out, std::size_t n) noexcept {
    if (out == nullptr) return;
    for (std::size_t i = 0u; i < n; ++i) out[i] = 0.0f;
}

}  // namespace sink_softcap_detail

inline float fast_wave32_tanh(float x) noexcept {
    if (std::isnan(x)) return x;
    if (x >= kWave32TanhClampThreshold) return 1.0f;
    if (x <= -kWave32TanhClampThreshold) return -1.0f;
    return sink_softcap_detail::eval_minimax_tanh_core(x);
}

inline void apply_logit_softcap_inplace(float* logits,
                                        std::size_t n,
                                        float cap,
                                        bool use_fast_tanh = true) noexcept {
    if (logits == nullptr || n == 0u || !sink_softcap_detail::is_valid_softcap(cap)) return;
    const float inv_cap = 1.0f / cap;
    const bool use_inv_cap = std::isnormal(inv_cap);
    for (std::size_t i = 0u; i < n; ++i) {
        const float x = logits[i];
        if (std::isnan(x) || sink_softcap_detail::is_neg_inf(x)) continue;
        if (sink_softcap_detail::is_pos_inf(x)) { logits[i] = cap; continue; }
        const float scaled = use_inv_cap ? (x * inv_cap) : (x / cap);
        const float t = use_fast_tanh ? fast_wave32_tanh(scaled) : std::tanh(scaled);
        logits[i] = std::clamp(cap * t, -cap, cap);
    }
}

inline float sink_aware_softmax_f32(const float* logits,
                                    std::size_t n,
                                    float virtual_sink_logit,
                                    float softcap,
                                    float* out_probs,
                                    bool use_fast_tanh = true) noexcept {
    if (std::isnan(virtual_sink_logit)) {
        sink_softcap_detail::zero_fill(out_probs, n);
        return 0.0f;
    }
    if (n == 0u) return sink_softcap_detail::is_neg_inf(virtual_sink_logit) ? 0.0f : 1.0f;
    if (logits == nullptr || out_probs == nullptr) {
        sink_softcap_detail::zero_fill(out_probs, n);
        return 0.0f;
    }

    const bool apply_cap = sink_softcap_detail::is_valid_softcap(softcap);
    const float inv_cap = apply_cap ? (1.0f / softcap) : 0.0f;
    const bool use_inv_cap = apply_cap && std::isnormal(inv_cap);

    auto effective_logit = [&](float raw) noexcept -> float {
        if (!apply_cap || sink_softcap_detail::is_neg_inf(raw)) return raw;
        if (sink_softcap_detail::is_pos_inf(raw)) return softcap;
        const float scaled = use_inv_cap ? (raw * inv_cap) : (raw / softcap);
        const float t = use_fast_tanh ? fast_wave32_tanh(scaled) : std::tanh(scaled);
        return std::clamp(softcap * t, -softcap, softcap);
    };

    std::size_t pos_inf_count = sink_softcap_detail::is_pos_inf(virtual_sink_logit) ? 1u : 0u;
    float max_val = std::isfinite(virtual_sink_logit)
                        ? virtual_sink_logit
                        : -std::numeric_limits<float>::infinity();

    for (std::size_t i = 0u; i < n; ++i) {
        const float raw = logits[i];
        if (std::isnan(raw)) {
            sink_softcap_detail::zero_fill(out_probs, n);
            return 0.0f;
        }
        const float eff = effective_logit(raw);
        if (sink_softcap_detail::is_pos_inf(eff)) ++pos_inf_count;
        else if (std::isfinite(eff) && eff > max_val) max_val = eff;
    }

    if (pos_inf_count > 0u) {
        const float share = 1.0f / static_cast<float>(pos_inf_count);
        for (std::size_t i = 0u; i < n; ++i) {
            out_probs[i] = sink_softcap_detail::is_pos_inf(effective_logit(logits[i])) ? share : 0.0f;
        }
        return sink_softcap_detail::is_pos_inf(virtual_sink_logit) ? share : 0.0f;
    }
    if (sink_softcap_detail::is_neg_inf(max_val)) {
        sink_softcap_detail::zero_fill(out_probs, n);
        return 0.0f;
    }

    const double max_d = static_cast<double>(max_val);
    double sum_exp = 0.0;
    for (std::size_t i = 0u; i < n; ++i) {
        const float eff = effective_logit(logits[i]);
        if (sink_softcap_detail::is_neg_inf(eff)) {
            out_probs[i] = 0.0f;
        } else {
            const double w = std::exp(static_cast<double>(eff) - max_d);
            out_probs[i] = static_cast<float>(w);
            sum_exp += w;
        }
    }

    const double sink_w = sink_softcap_detail::is_neg_inf(virtual_sink_logit)
                              ? 0.0
                              : std::exp(static_cast<double>(virtual_sink_logit) - max_d);
    const double denom = sum_exp + sink_w;
    if (!(denom > 0.0) || !std::isfinite(denom)) {
        sink_softcap_detail::zero_fill(out_probs, n);
        return 0.0f;
    }

    const double inv_denom = 1.0 / denom;
    for (std::size_t i = 0u; i < n; ++i) {
        if (out_probs[i] != 0.0f)
            out_probs[i] = static_cast<float>(static_cast<double>(out_probs[i]) * inv_denom);
    }
    return static_cast<float>(sink_w * inv_denom);
}

enum class SinkSoftcapArch : std::uint8_t {
    Gfx1101Rdna3Wave32 = 0,
    Sm86AmpereWarp32 = 1,
    GenericHostScalar = 2
};

inline constexpr bool is_valid_sink_softcap_arch(SinkSoftcapArch arch) noexcept {
    return arch == SinkSoftcapArch::Gfx1101Rdna3Wave32 ||
           arch == SinkSoftcapArch::Sm86AmpereWarp32 ||
           arch == SinkSoftcapArch::GenericHostScalar;
}

struct SinkSoftcapAttentionConfig {
    SinkSoftcapArch arch = SinkSoftcapArch::Gfx1101Rdna3Wave32;
    float attn_logit_softcap = 0.0f;
    float virtual_sink_logit = -std::numeric_limits<float>::infinity();
    std::uint32_t seq_len = 0u;
    bool prefer_fast_wave32_tanh = true;

    bool is_valid() const noexcept {
        return is_valid_sink_softcap_arch(arch) &&
               !std::isnan(attn_logit_softcap) &&
               !std::isnan(virtual_sink_logit);
    }

    static constexpr SinkSoftcapAttentionConfig gemma_attention(
        std::uint32_t seq_len_tokens,
        float sink_logit = -std::numeric_limits<float>::infinity()) noexcept {
        SinkSoftcapAttentionConfig cfg{};
        cfg.attn_logit_softcap = kGemmaAttnLogitSoftcap;
        cfg.virtual_sink_logit = sink_logit;
        cfg.seq_len = seq_len_tokens;
        return cfg;
    }

    static constexpr SinkSoftcapAttentionConfig streaming_sink_attention(
        std::uint32_t seq_len_tokens,
        float sink_logit,
        float softcap = 0.0f) noexcept {
        SinkSoftcapAttentionConfig cfg{};
        cfg.attn_logit_softcap = softcap;
        cfg.virtual_sink_logit = sink_logit;
        cfg.seq_len = seq_len_tokens;
        return cfg;
    }
};

struct SinkSoftcapAttentionPlan {
    bool env_enabled = false;
    bool softcap_active = false;
    bool virtual_sink_active = false;
    bool use_fast_wave32_tanh = false;
    float effective_softcap = 0.0f;
    float effective_sink_logit = -std::numeric_limits<float>::infinity();
    std::uint32_t wave_width = sota_common::kRx7800XtWaveSize;
    std::uint32_t estimated_transcendental_ops_avoided = 0u;
};

inline SinkSoftcapAttentionPlan plan_sink_softcap_attention(
    const SinkSoftcapAttentionConfig& cfg) noexcept {
    SinkSoftcapAttentionPlan plan{};
    plan.env_enabled = sink_softcap_attn_enabled();

    if (!is_valid_sink_softcap_arch(cfg.arch)) {
        plan.wave_width = 1u;
        return plan;
    }

    switch (cfg.arch) {
        case SinkSoftcapArch::Gfx1101Rdna3Wave32: plan.wave_width = sota_common::kRx7800XtWaveSize; break;
        case SinkSoftcapArch::Sm86AmpereWarp32:   plan.wave_width = sota_common::kRtx3060WarpSize; break;
        case SinkSoftcapArch::GenericHostScalar:  plan.wave_width = 1u; break;
    }

    plan.softcap_active = sink_softcap_detail::is_valid_softcap(cfg.attn_logit_softcap);
    plan.effective_softcap = plan.softcap_active ? cfg.attn_logit_softcap : 0.0f;
    plan.virtual_sink_active =
        !std::isnan(cfg.virtual_sink_logit) && !sink_softcap_detail::is_neg_inf(cfg.virtual_sink_logit);
    plan.effective_sink_logit =
        plan.virtual_sink_active ? cfg.virtual_sink_logit : -std::numeric_limits<float>::infinity();
    plan.use_fast_wave32_tanh =
        plan.env_enabled && plan.softcap_active && cfg.prefer_fast_wave32_tanh;

    if (plan.use_fast_wave32_tanh) {
        constexpr std::uint32_t kMaxHalf = std::numeric_limits<std::uint32_t>::max() / 2u;
        plan.estimated_transcendental_ops_avoided =
            (cfg.seq_len > kMaxHalf) ? std::numeric_limits<std::uint32_t>::max()
                                     : (cfg.seq_len * 2u);
    }
    return plan;
}

}  // namespace strata::core
