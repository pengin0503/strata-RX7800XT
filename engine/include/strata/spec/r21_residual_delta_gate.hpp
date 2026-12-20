#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace strata::spec {

inline constexpr std::uint32_t kDefaultFullVocabSize = 248320u;

enum class KillSwitchReason : std::uint8_t {
    None = 0,
    KldBudgetExceeded = 1,
    NeedleCheckFailed = 2,
    NonFiniteMetric = 3,
    ManualTrip = 4,
};

// Track B (opt-in experimental arm) configuration.
// Safety rail: ALL experimental switches default to OFF (false).
// Zero environment variable reads; zero unchecked DPP / wave flags.
struct TrackBConfig {
    bool enable_track_b_opt_in = false;
    bool enable_residual_delta_gate = false;
    bool enable_entropy_shortlist_gate = false;

    // Model topology & anchor protection (hard floor of 1 first + 1 last layer).
    std::uint32_t num_layers = 0;
    std::uint32_t anchor_prefix_layers = 2;
    std::uint32_t anchor_suffix_layers = 2;

    // Residual-delta saturation parameters.
    float residual_norm_eps = 1e-6f;
    float saturation_threshold = 0.03f;
    float ema_alpha = 0.25f;
    std::uint32_t min_consecutive_saturated_steps = 2;
    std::uint32_t max_consecutive_bypassed_layers = 1;

    // Online quality guardrail budget (Track B opt-in ceiling).
    float max_kld_budget = 0.015f;

    // Entropy-aware draft shortlist parameters (nats).
    std::uint32_t full_vocab_size = kDefaultFullVocabSize;
    float low_entropy_threshold = 0.50f;
    float mid_entropy_threshold = 1.50f;
    float high_entropy_fallback_threshold = 2.50f;
    std::uint32_t k_short_low = 256u;
    std::uint32_t k_short_mid = 1024u;
    std::uint32_t k_short_high = 4096u;

    [[nodiscard]] constexpr bool is_track_b_active() const noexcept {
        return enable_track_b_opt_in;
    }
};

class ResidualDeltaGate {
public:
    enum class BlockReason : std::uint8_t {
        Allowed = 0,
        TrackBDisabled,
        GateDisabled,
        KillSwitchTripped,
        OutOfRangeLayer,
        AnchorLayerProtected,
        QsaLayerProtected,
        NonFiniteNorm,
        AboveSaturationThreshold,
        InsufficientConsecutiveSaturation,
        ConsecutiveLayerBypassCap,
        KldBudgetExceeded,
    };

    struct GateDecision {
        bool permit_moe_ffn_bypass = false;
        float relative_residual_norm = 0.0f;
        BlockReason reason = BlockReason::TrackBDisabled;
    };

    struct LayerStats {
        bool is_anchor = false;
        bool is_qsa = false;
        bool has_observation = false;
        float last_relative_delta = 1.0f;
        float ema_relative_delta = 1.0f;
        std::uint32_t consecutive_saturated = 0;
        std::uint64_t total_observations = 0;
        std::uint64_t total_bypasses = 0;
    };

    explicit ResidualDeltaGate(const TrackBConfig& cfg = TrackBConfig{})
        : config_(cfg), layers_(cfg.num_layers) {
        if (config_.num_layers > 0) {
            const std::uint32_t prefix = (std::max)(1u, config_.anchor_prefix_layers);
            const std::uint32_t suffix = (std::max)(1u, config_.anchor_suffix_layers);
            const std::uint32_t prefix_end = (std::min)(prefix, config_.num_layers);
            const std::uint32_t suffix_start =
                (suffix >= config_.num_layers) ? 0u : (config_.num_layers - suffix);

            for (std::uint32_t i = 0; i < prefix_end; ++i) {
                layers_[i].is_anchor = true;
            }
            for (std::uint32_t i = suffix_start; i < config_.num_layers; ++i) {
                layers_[i].is_anchor = true;
            }
        }
    }

    void mark_anchor_layer(std::uint32_t layer_idx) noexcept {
        if (layer_idx < layers_.size()) {
            layers_[layer_idx].is_anchor = true;
        }
    }

    void mark_qsa_layer(std::uint32_t layer_idx) noexcept {
        if (layer_idx < layers_.size()) {
            layers_[layer_idx].is_qsa = true;
        }
    }

    [[nodiscard]] bool is_protected_layer(std::uint32_t layer_idx) const noexcept {
        if (layer_idx >= layers_.size()) {
            return true;
        }
        if (layer_idx == 0u || (layer_idx + 1u) >= layers_.size()) {
            return true;
        }
        return layers_[layer_idx].is_anchor || layers_[layer_idx].is_qsa;
    }

    void begin_token_step() noexcept {
        current_step_consecutive_bypasses_ = 0;
    }

    void report_kld(float kld_value) noexcept {
        if (!std::isfinite(kld_value) || kld_value < 0.0f) {
            trip_kill_switch(KillSwitchReason::NonFiniteMetric);
            return;
        }
        latest_kld_ = kld_value;
        if (latest_kld_ > config_.max_kld_budget) {
            trip_kill_switch(KillSwitchReason::KldBudgetExceeded);
        }
    }

    void report_needle_check(bool passed) noexcept {
        needle_passed_ = passed;
        if (!passed) {
            trip_kill_switch(KillSwitchReason::NeedleCheckFailed);
        }
    }

    void trip_kill_switch(KillSwitchReason reason = KillSwitchReason::ManualTrip) noexcept {
        kill_switch_tripped_ = true;
        if (kill_switch_reason_ == KillSwitchReason::None) {
            kill_switch_reason_ = reason;
        }
    }

    void reset_kill_switch_after_revalidation() noexcept {
        kill_switch_tripped_ = false;
        kill_switch_reason_ = KillSwitchReason::None;
        latest_kld_ = 0.0f;
        needle_passed_ = true;
        current_step_consecutive_bypasses_ = 0;
        for (auto& layer : layers_) {
            layer.consecutive_saturated = 0;
        }
    }

    [[nodiscard]] bool kill_switch_tripped() const noexcept {
        return kill_switch_tripped_;
    }

    [[nodiscard]] KillSwitchReason kill_switch_reason() const noexcept {
        return kill_switch_reason_;
    }

    [[nodiscard]] float latest_kld() const noexcept {
        return latest_kld_;
    }

    [[nodiscard]] const LayerStats* layer_stats(std::uint32_t layer_idx) const noexcept {
        if (layer_idx >= layers_.size()) {
            return nullptr;
        }
        return &layers_[layer_idx];
    }

    [[nodiscard]] static float compute_relative_residual_norm(
        std::span<const float> h_l,
        std::span<const float> delta_l,
        float eps = 1e-6f) noexcept {
        if (h_l.empty() || h_l.size() != delta_l.size()) {
            return std::numeric_limits<float>::quiet_NaN();
        }
        if (!std::isfinite(eps) || eps <= 0.0f) {
            return std::numeric_limits<float>::quiet_NaN();
        }

        double h_sq = 0.0;
        double d_sq = 0.0;
        for (std::size_t i = 0; i < h_l.size(); ++i) {
            const float hv = h_l[i];
            const float dv = delta_l[i];
            if (!std::isfinite(hv) || !std::isfinite(dv)) {
                return std::numeric_limits<float>::quiet_NaN();
            }
            h_sq += static_cast<double>(hv) * static_cast<double>(hv);
            d_sq += static_cast<double>(dv) * static_cast<double>(dv);
        }

        const double h_norm = std::sqrt(h_sq);
        const double d_norm = std::sqrt(d_sq);
        return static_cast<float>(d_norm / (h_norm + static_cast<double>(eps)));
    }

    [[nodiscard]] GateDecision evaluate(
        std::uint32_t layer_idx,
        std::span<const float> h_l,
        std::span<const float> delta_l) noexcept {
        if (!config_.enable_track_b_opt_in) {
            return GateDecision{false, 0.0f, BlockReason::TrackBDisabled};
        }
        if (!config_.enable_residual_delta_gate) {
            return GateDecision{false, 0.0f, BlockReason::GateDisabled};
        }
        if (kill_switch_tripped_) {
            return GateDecision{false, 0.0f, BlockReason::KillSwitchTripped};
        }
        if (!needle_passed_) {
            trip_kill_switch(KillSwitchReason::NeedleCheckFailed);
            return GateDecision{false, 0.0f, BlockReason::KillSwitchTripped};
        }
        if (!(latest_kld_ <= config_.max_kld_budget)) {
            trip_kill_switch(KillSwitchReason::KldBudgetExceeded);
            return GateDecision{false, 0.0f, BlockReason::KldBudgetExceeded};
        }

        const float rel_norm =
            compute_relative_residual_norm(h_l, delta_l, config_.residual_norm_eps);
        return evaluate_relative_norm(layer_idx, rel_norm);
    }

    [[nodiscard]] GateDecision evaluate_from_norms(
        std::uint32_t layer_idx,
        float h_l2_norm,
        float delta_l2_norm) noexcept {
        if (!config_.enable_track_b_opt_in) {
            return GateDecision{false, 0.0f, BlockReason::TrackBDisabled};
        }
        if (!config_.enable_residual_delta_gate) {
            return GateDecision{false, 0.0f, BlockReason::GateDisabled};
        }
        if (kill_switch_tripped_) {
            return GateDecision{false, 0.0f, BlockReason::KillSwitchTripped};
        }
        if (!needle_passed_) {
            trip_kill_switch(KillSwitchReason::NeedleCheckFailed);
            return GateDecision{false, 0.0f, BlockReason::KillSwitchTripped};
        }
        if (!(latest_kld_ <= config_.max_kld_budget)) {
            trip_kill_switch(KillSwitchReason::KldBudgetExceeded);
            return GateDecision{false, 0.0f, BlockReason::KldBudgetExceeded};
        }

        if (!std::isfinite(h_l2_norm) || !std::isfinite(delta_l2_norm) ||
            h_l2_norm < 0.0f || delta_l2_norm < 0.0f ||
            !std::isfinite(config_.residual_norm_eps) || config_.residual_norm_eps <= 0.0f) {
            trip_kill_switch(KillSwitchReason::NonFiniteMetric);
            current_step_consecutive_bypasses_ = 0;
            return GateDecision{false, std::numeric_limits<float>::quiet_NaN(),
                                BlockReason::NonFiniteNorm};
        }

        const float safe_eps = (std::max)(config_.residual_norm_eps, 1e-12f);
        const float rel_norm = delta_l2_norm / (h_l2_norm + safe_eps);
        return evaluate_relative_norm(layer_idx, rel_norm);
    }

private:
    [[nodiscard]] GateDecision evaluate_relative_norm(
        std::uint32_t layer_idx,
        float rel_norm) noexcept {
        if (layer_idx >= layers_.size()) {
            current_step_consecutive_bypasses_ = 0;
            return GateDecision{false, 0.0f, BlockReason::OutOfRangeLayer};
        }

        LayerStats& st = layers_[layer_idx];

        // Hard protection: first/last anchor layers and explicit anchors.
        if (st.is_anchor || layer_idx == 0u || (layer_idx + 1u) >= layers_.size()) {
            current_step_consecutive_bypasses_ = 0;
            return GateDecision{false, 0.0f, BlockReason::AnchorLayerProtected};
        }

        // Hard protection: QSA attention layers are strictly non-bypassable.
        if (st.is_qsa) {
            current_step_consecutive_bypasses_ = 0;
            return GateDecision{false, 0.0f, BlockReason::QsaLayerProtected};
        }

        if (!std::isfinite(rel_norm) || rel_norm < 0.0f) {
            trip_kill_switch(KillSwitchReason::NonFiniteMetric);
            st.consecutive_saturated = 0;
            current_step_consecutive_bypasses_ = 0;
            return GateDecision{false, rel_norm, BlockReason::NonFiniteNorm};
        }

        st.last_relative_delta = rel_norm;
        if (!st.has_observation) {
            st.ema_relative_delta = rel_norm;
            st.has_observation = true;
        } else {
            const float alpha = std::isfinite(config_.ema_alpha) ? std::clamp(config_.ema_alpha, 0.0f, 1.0f) : 0.0f;
            st.ema_relative_delta = alpha * rel_norm + (1.0f - alpha) * st.ema_relative_delta;
        }
        ++st.total_observations;

        if (!(rel_norm < config_.saturation_threshold)) {
            st.consecutive_saturated = 0;
            current_step_consecutive_bypasses_ = 0;
            return GateDecision{false, rel_norm, BlockReason::AboveSaturationThreshold};
        }

        ++st.consecutive_saturated;
        const std::uint32_t min_steps = (std::max)(1u, config_.min_consecutive_saturated_steps);
        if (st.consecutive_saturated < min_steps) {
            current_step_consecutive_bypasses_ = 0;
            return GateDecision{false, rel_norm, BlockReason::InsufficientConsecutiveSaturation};
        }

        if (current_step_consecutive_bypasses_ >= config_.max_consecutive_bypassed_layers) {
            current_step_consecutive_bypasses_ = 0;
            return GateDecision{false, rel_norm, BlockReason::ConsecutiveLayerBypassCap};
        }

        ++st.total_bypasses;
        ++current_step_consecutive_bypasses_;
        return GateDecision{true, rel_norm, BlockReason::Allowed};
    }

    TrackBConfig config_{};
    std::vector<LayerStats> layers_{};
    float latest_kld_ = 0.0f;
    bool needle_passed_ = true;
    bool kill_switch_tripped_ = false;
    KillSwitchReason kill_switch_reason_ = KillSwitchReason::None;
    std::uint32_t current_step_consecutive_bypasses_ = 0;
};

class EntropyDraftShortlistGate {
public:
    enum class DecisionReason : std::uint8_t {
        TrackBDisabled = 0,
        GateDisabled,
        KillSwitchTripped,
        NonFiniteEntropy,
        HighEntropyFullFallback,
        TierLowEntropy,
        TierMidEntropy,
        TierHighEntropy,
    };

    struct ShortlistDecision {
        std::uint32_t shortlist_size = kDefaultFullVocabSize;
        bool is_full_vocab_fallback = true;
        float entropy_nats = 0.0f;
        DecisionReason reason = DecisionReason::TrackBDisabled;
    };

    explicit EntropyDraftShortlistGate(const TrackBConfig& cfg = TrackBConfig{})
        : config_(cfg) {}

    void report_kld(float kld_value) noexcept {
        if (!std::isfinite(kld_value) || kld_value < 0.0f) {
            trip_kill_switch(KillSwitchReason::NonFiniteMetric);
            return;
        }
        latest_kld_ = kld_value;
        if (latest_kld_ > config_.max_kld_budget) {
            trip_kill_switch(KillSwitchReason::KldBudgetExceeded);
        }
    }

    void report_needle_check(bool passed) noexcept {
        needle_passed_ = passed;
        if (!passed) {
            trip_kill_switch(KillSwitchReason::NeedleCheckFailed);
        }
    }

    void trip_kill_switch(KillSwitchReason reason = KillSwitchReason::ManualTrip) noexcept {
        kill_switch_tripped_ = true;
        if (kill_switch_reason_ == KillSwitchReason::None) {
            kill_switch_reason_ = reason;
        }
    }

    void reset_kill_switch_after_revalidation() noexcept {
        kill_switch_tripped_ = false;
        kill_switch_reason_ = KillSwitchReason::None;
        latest_kld_ = 0.0f;
        needle_passed_ = true;
    }

    [[nodiscard]] bool kill_switch_tripped() const noexcept {
        return kill_switch_tripped_;
    }

    [[nodiscard]] KillSwitchReason kill_switch_reason() const noexcept {
        return kill_switch_reason_;
    }

    [[nodiscard]] static float compute_shannon_entropy_from_logits(
        std::span<const float> logits) noexcept {
        if (logits.empty()) {
            return std::numeric_limits<float>::quiet_NaN();
        }

        double max_logit = -std::numeric_limits<double>::infinity();
        for (float v : logits) {
            if (!std::isfinite(v)) {
                return std::numeric_limits<float>::quiet_NaN();
            }
            if (static_cast<double>(v) > max_logit) {
                max_logit = static_cast<double>(v);
            }
        }

        double sum_exp = 0.0;
        for (float v : logits) {
            sum_exp += std::exp(static_cast<double>(v) - max_logit);
        }
        if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) {
            return std::numeric_limits<float>::quiet_NaN();
        }

        const double log_z = max_logit + std::log(sum_exp);
        double entropy = 0.0;
        for (float v : logits) {
            const double log_p = static_cast<double>(v) - log_z;
            const double p = std::exp(log_p);
            if (p > 0.0) {
                entropy -= p * log_p;
            }
        }
        return static_cast<float>((std::max)(0.0, entropy));
    }

    [[nodiscard]] ShortlistDecision select_from_entropy(float entropy_nats) noexcept {
        const std::uint32_t full_vocab =
            (config_.full_vocab_size == 0u) ? kDefaultFullVocabSize : config_.full_vocab_size;

        if (!config_.enable_track_b_opt_in) {
            return ShortlistDecision{full_vocab, true, entropy_nats,
                                     DecisionReason::TrackBDisabled};
        }
        if (!config_.enable_entropy_shortlist_gate) {
            return ShortlistDecision{full_vocab, true, entropy_nats,
                                     DecisionReason::GateDisabled};
        }
        if (kill_switch_tripped_ || !needle_passed_ || !(latest_kld_ <= config_.max_kld_budget)) {
            if (!kill_switch_tripped_) {
                trip_kill_switch(!needle_passed_ ? KillSwitchReason::NeedleCheckFailed
                                                 : KillSwitchReason::KldBudgetExceeded);
            }
            return ShortlistDecision{full_vocab, true, entropy_nats,
                                     DecisionReason::KillSwitchTripped};
        }
        if (!std::isfinite(entropy_nats) || entropy_nats < 0.0f) {
            trip_kill_switch(KillSwitchReason::NonFiniteMetric);
            return ShortlistDecision{full_vocab, true, entropy_nats,
                                     DecisionReason::NonFiniteEntropy};
        }

        if (!(entropy_nats <= config_.high_entropy_fallback_threshold)) {
            return ShortlistDecision{full_vocab, true, entropy_nats,
                                     DecisionReason::HighEntropyFullFallback};
        }

        if (entropy_nats <= config_.low_entropy_threshold) {
            const std::uint32_t k = std::clamp(config_.k_short_low, 1u, full_vocab);
            return ShortlistDecision{k, k >= full_vocab, entropy_nats,
                                     DecisionReason::TierLowEntropy};
        }

        if (entropy_nats <= config_.mid_entropy_threshold) {
            const std::uint32_t k = std::clamp(config_.k_short_mid, 1u, full_vocab);
            return ShortlistDecision{k, k >= full_vocab, entropy_nats,
                                     DecisionReason::TierMidEntropy};
        }

        const std::uint32_t k = std::clamp(config_.k_short_high, 1u, full_vocab);
        return ShortlistDecision{k, k >= full_vocab, entropy_nats,
                                 DecisionReason::TierHighEntropy};
    }

    [[nodiscard]] ShortlistDecision select_from_logits(
        std::span<const float> logits) noexcept {
        const float entropy = compute_shannon_entropy_from_logits(logits);
        return select_from_entropy(entropy);
    }

private:
    TrackBConfig config_{};
    float latest_kld_ = 0.0f;
    bool needle_passed_ = true;
    bool kill_switch_tripped_ = false;
    KillSwitchReason kill_switch_reason_ = KillSwitchReason::None;
};

}  // namespace strata::spec
