#pragma once
// 3-Tier Speculative Cascade Router: N-gram/Lookahead -> MTP/EAGLE-3 -> Direct Autoregressive.
// Dynamic env toggle STRATA_SPEC_CASCADE_ROUTER (default OFF, never cached).

#include "sota_common_primitives.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::core {

inline constexpr const char* kEnvSpecCascadeRouter = "STRATA_SPEC_CASCADE_ROUTER";

inline bool spec_cascade_router_enabled() noexcept {
    return env_flag_enabled(kEnvSpecCascadeRouter);
}

enum class SpecCascadeTier : std::uint8_t {
    ZeroCostNgramLookahead = 0,
    FastMtpEagleDraft = 1,
    DirectAutoregressive = 2,
};

inline constexpr std::size_t kSpecCascadeTierCount = 3u;

inline constexpr const char* spec_cascade_tier_name(SpecCascadeTier tier) noexcept {
    switch (tier) {
        case SpecCascadeTier::ZeroCostNgramLookahead: return "ZeroCostNgramLookahead";
        case SpecCascadeTier::FastMtpEagleDraft:      return "FastMtpEagleDraft";
        case SpecCascadeTier::DirectAutoregressive:   return "DirectAutoregressive";
    }
    return "DirectAutoregressive";
}

enum class SpecCascadeReason : std::uint8_t {
    RouterDisabled = 0,
    ColdStartPrior = 1,
    HighestThroughput = 2,
    HysteresisHold = 3,
    NgramMissFallbackToTier1 = 4,
    NgramMissFallbackToTier2 = 5,
    DemotedBelowBreakeven = 6,
    PeriodicProbeRecovery = 7,
};

inline constexpr const char* spec_cascade_reason_name(SpecCascadeReason reason) noexcept {
    switch (reason) {
        case SpecCascadeReason::RouterDisabled:           return "RouterDisabled";
        case SpecCascadeReason::ColdStartPrior:           return "ColdStartPrior";
        case SpecCascadeReason::HighestThroughput:        return "HighestThroughput";
        case SpecCascadeReason::HysteresisHold:           return "HysteresisHold";
        case SpecCascadeReason::NgramMissFallbackToTier1: return "NgramMissFallbackToTier1";
        case SpecCascadeReason::NgramMissFallbackToTier2: return "NgramMissFallbackToTier2";
        case SpecCascadeReason::DemotedBelowBreakeven:    return "DemotedBelowBreakeven";
        case SpecCascadeReason::PeriodicProbeRecovery:    return "PeriodicProbeRecovery";
    }
    return "RouterDisabled";
}

namespace spec_cascade_detail {

inline constexpr double kMinStepTimeUs = 1.0;
inline constexpr double kMaxStepTimeUs = 60'000'000.0;
inline constexpr double kMinAcceptedTokens = 0.0;
inline constexpr double kMaxAcceptedTokens = 1024.0;
inline constexpr double kMaxTotalStepTimeUs = 1.0e15;
inline constexpr double kMinEmaAlpha = 1.0e-3;
inline constexpr double kMaxEmaAlpha = 1.0;
inline constexpr double kMinSpeedupThreshold = 1.0;
inline constexpr double kMaxSpeedupThreshold = 10.0;
inline constexpr double kMinHysteresisMargin = 0.0;
inline constexpr double kMaxHysteresisMargin = 2.0;

inline constexpr std::size_t tier_index(SpecCascadeTier tier) noexcept {
    const auto idx = static_cast<std::size_t>(tier);
    return idx < kSpecCascadeTierCount ? idx : (kSpecCascadeTierCount - 1u);
}

inline bool is_valid_tier(SpecCascadeTier tier) noexcept {
    return static_cast<std::size_t>(tier) < kSpecCascadeTierCount;
}

inline bool is_finite_positive(double v) noexcept { return std::isfinite(v) && v > 0.0; }
inline bool is_finite_non_negative(double v) noexcept { return std::isfinite(v) && v >= 0.0; }

inline double sanitize_range(double v, double lo, double hi, double fallback) noexcept {
    return std::isfinite(v) ? std::clamp(v, lo, hi) : sota_common::sanitize_finite_f64(fallback, lo);
}

inline double safe_div(double num, double den, double fallback) noexcept {
    if (!std::isfinite(num) || !std::isfinite(den) || den <= 0.0) return fallback;
    const double q = num / den;
    return std::isfinite(q) ? q : fallback;
}

inline double ema_blend(double current, double sample, double alpha, double lo, double hi) noexcept {
    const double a = sanitize_range(alpha, kMinEmaAlpha, kMaxEmaAlpha, 0.20);
    const double c = sanitize_range(current, lo, hi, lo);
    const double s = sanitize_range(sample, lo, hi, lo);
    return sanitize_range((1.0 - a) * c + a * s, lo, hi, c);
}

inline double saturating_add_time(double acc, double delta) noexcept {
    if (!is_finite_non_negative(acc)) acc = 0.0;
    if (!is_finite_non_negative(delta)) return acc;
    const double sum = acc + delta;
    return (!std::isfinite(sum) || sum > kMaxTotalStepTimeUs) ? kMaxTotalStepTimeUs : sum;
}

}  // namespace spec_cascade_detail

struct SpecCascadeConfig {
    double ema_alpha = 0.20;
    double probe_recovery_alpha = 0.50;
    double min_speedup_threshold = 1.05;
    double hysteresis_margin = 0.05;
    std::uint32_t hysteresis_cooldown_steps = 4u;
    std::uint32_t probe_interval_steps = 16u;
    std::uint32_t min_samples_before_demote = 3u;
    std::uint32_t min_ngram_match_len = 1u;

    double prior_tier0_accepted = 3.5;
    double prior_tier0_step_us = 10500.0;
    double prior_tier1_accepted = 2.6;
    double prior_tier1_step_us = 12000.0;
    double prior_tier2_accepted = 1.0;
    double prior_tier2_step_us = 10000.0;
};

struct SpecCascadeStepInput {
    bool ngram_match_available = false;
    std::uint32_t ngram_match_len = 0u;
    bool mtp_eagle_available = true;
};

struct SpecCascadeTierStats {
    double ema_accepted_tokens = 1.0;
    double ema_step_time_us = 10000.0;
    std::uint64_t sample_count = 0u;
    std::uint64_t total_accepted_tokens = 0u;
    double total_step_time_us = 0.0;

    double expected_throughput_tok_per_us() const noexcept {
        if (!spec_cascade_detail::is_finite_non_negative(ema_accepted_tokens)) return 0.0;
        return spec_cascade_detail::safe_div(ema_accepted_tokens, ema_step_time_us, 0.0);
    }

    double expected_tokens_per_sec() const noexcept {
        const double tps = expected_throughput_tok_per_us() * 1.0e6;
        return std::isfinite(tps) ? tps : 0.0;
    }
};

struct SpecCascadeDecision {
    SpecCascadeTier tier = SpecCascadeTier::DirectAutoregressive;
    SpecCascadeReason reason = SpecCascadeReason::ColdStartPrior;
    bool is_probe = false;
    double expected_throughput_tok_per_us = 0.0;
    double expected_speedup_vs_tier2 = 1.0;
    double tier0_speedup = 0.0;
    double tier1_speedup = 0.0;
    double tier2_speedup = 1.0;
    std::uint32_t cooldown_remaining = 0u;
};

struct SpecCascadeTelemetry {
    std::uint64_t total_decisions = 0u;
    std::array<std::uint64_t, kSpecCascadeTierCount> tier_selections{0u, 0u, 0u};
    std::uint64_t ngram_miss_fallbacks = 0u;
    std::uint64_t tier2_demotions = 0u;
    std::uint64_t probe_attempts = 0u;
    std::uint64_t probe_recoveries = 0u;
    std::uint64_t hysteresis_holds = 0u;
    std::uint64_t rejected_invalid_outcomes = 0u;
};

class SpeculativeCascadeRouter {
public:
    explicit SpeculativeCascadeRouter(SpecCascadeConfig cfg = {}) noexcept
        : config_(sanitize_config(cfg)) {
        reset();
    }

    void reset() noexcept {
        stats_[0] = SpecCascadeTierStats{config_.prior_tier0_accepted, config_.prior_tier0_step_us, 0u, 0u, 0.0};
        stats_[1] = SpecCascadeTierStats{config_.prior_tier1_accepted, config_.prior_tier1_step_us, 0u, 0u, 0.0};
        stats_[2] = SpecCascadeTierStats{config_.prior_tier2_accepted, config_.prior_tier2_step_us, 0u, 0u, 0.0};

        telemetry_ = SpecCascadeTelemetry{};
        active_tier_ = SpecCascadeTier::FastMtpEagleDraft;
        has_routed_once_ = false;
        tier1_demoted_ = false;
        probe_in_flight_ = false;
        last_decision_was_ngram_miss_ = false;
        cooldown_remaining_ = 0u;
        steps_in_tier2_since_probe_ = 0u;
    }

    const SpecCascadeConfig& config() const noexcept { return config_; }
    SpecCascadeTier active_tier() const noexcept { return active_tier_; }
    bool is_tier1_demoted() const noexcept { return tier1_demoted_; }
    bool is_probe_in_flight() const noexcept { return probe_in_flight_; }
    std::uint32_t cooldown_remaining() const noexcept { return cooldown_remaining_; }
    const SpecCascadeTelemetry& telemetry() const noexcept { return telemetry_; }

    const SpecCascadeTierStats& tier_stats(SpecCascadeTier tier) const noexcept {
        return stats_[spec_cascade_detail::tier_index(tier)];
    }

    double expected_throughput_tok_per_us(SpecCascadeTier tier) const noexcept {
        if (!spec_cascade_detail::is_valid_tier(tier)) return 0.0;
        return stats_[spec_cascade_detail::tier_index(tier)].expected_throughput_tok_per_us();
    }

    double expected_speedup(SpecCascadeTier tier) const noexcept {
        if (!spec_cascade_detail::is_valid_tier(tier)) return 0.0;
        if (tier == SpecCascadeTier::DirectAutoregressive) return 1.0;
        return spec_cascade_detail::safe_div(
            expected_throughput_tok_per_us(tier),
            expected_throughput_tok_per_us(SpecCascadeTier::DirectAutoregressive),
            0.0);
    }

    bool record_tier_outcome(SpecCascadeTier tier,
                             double accepted_tokens,
                             double step_time_us) noexcept {
        const bool tier2_zero_accepted =
            (tier == SpecCascadeTier::DirectAutoregressive) && !(accepted_tokens > 0.0);
        if (!spec_cascade_detail::is_valid_tier(tier) ||
            !spec_cascade_detail::is_finite_non_negative(accepted_tokens) ||
            tier2_zero_accepted ||
            !spec_cascade_detail::is_finite_positive(step_time_us)) {
            telemetry_.rejected_invalid_outcomes =
                sota_common::saturating_add_u64(telemetry_.rejected_invalid_outcomes, 1u);
            return false;
        }

        const double min_acc = (tier == SpecCascadeTier::DirectAutoregressive)
                                   ? 1.0 : spec_cascade_detail::kMinAcceptedTokens;
        const double clamped_acc = std::clamp(accepted_tokens, min_acc, spec_cascade_detail::kMaxAcceptedTokens);
        const double clamped_us = std::clamp(step_time_us, spec_cascade_detail::kMinStepTimeUs, spec_cascade_detail::kMaxStepTimeUs);

        SpecCascadeTierStats& st = stats_[spec_cascade_detail::tier_index(tier)];
        const bool is_tier1_probe_outcome = probe_in_flight_ && (tier == SpecCascadeTier::FastMtpEagleDraft);
        if (is_tier1_probe_outcome) probe_in_flight_ = false;

        double alpha = is_tier1_probe_outcome
                           ? (std::max)(config_.ema_alpha, config_.probe_recovery_alpha)
                           : config_.ema_alpha;
        const double eff_alpha = (st.sample_count == 0u) ? (std::max)(alpha, 0.50) : alpha;
        st.ema_accepted_tokens = spec_cascade_detail::ema_blend(
            st.ema_accepted_tokens, clamped_acc, eff_alpha, min_acc, spec_cascade_detail::kMaxAcceptedTokens);
        st.ema_step_time_us = spec_cascade_detail::ema_blend(
            st.ema_step_time_us, clamped_us, eff_alpha, spec_cascade_detail::kMinStepTimeUs, spec_cascade_detail::kMaxStepTimeUs);

        st.sample_count = sota_common::saturating_add_u64(st.sample_count, 1u);
        st.total_accepted_tokens = sota_common::saturating_add_u64(
            st.total_accepted_tokens, static_cast<std::uint64_t>(std::llround(clamped_acc)));
        st.total_step_time_us = spec_cascade_detail::saturating_add_time(st.total_step_time_us, clamped_us);

        if (tier == SpecCascadeTier::FastMtpEagleDraft || tier == SpecCascadeTier::DirectAutoregressive) {
            const double t1_speedup = expected_speedup(SpecCascadeTier::FastMtpEagleDraft);
            if (tier1_demoted_) {
                if (t1_speedup >= config_.min_speedup_threshold) {
                    tier1_demoted_ = false;
                    steps_in_tier2_since_probe_ = 0u;
                    active_tier_ = SpecCascadeTier::FastMtpEagleDraft;
                    cooldown_remaining_ = config_.hysteresis_cooldown_steps;
                    if (is_tier1_probe_outcome) {
                        telemetry_.probe_recoveries = sota_common::saturating_add_u64(telemetry_.probe_recoveries, 1u);
                    }
                }
            } else if (is_tier1_probe_outcome && t1_speedup >= config_.min_speedup_threshold) {
                steps_in_tier2_since_probe_ = 0u;
                active_tier_ = SpecCascadeTier::FastMtpEagleDraft;
                cooldown_remaining_ = config_.hysteresis_cooldown_steps;
                telemetry_.probe_recoveries = sota_common::saturating_add_u64(telemetry_.probe_recoveries, 1u);
            } else if (stats_[1].sample_count >= config_.min_samples_before_demote &&
                       t1_speedup < config_.min_speedup_threshold) {
                tier1_demoted_ = true;
                steps_in_tier2_since_probe_ = 0u;
                cooldown_remaining_ = 0u;
                telemetry_.tier2_demotions = sota_common::saturating_add_u64(telemetry_.tier2_demotions, 1u);
            }
        }
        return true;
    }

    SpecCascadeDecision select_tier(const SpecCascadeStepInput& input) noexcept {
        const double s0 = expected_speedup(SpecCascadeTier::ZeroCostNgramLookahead);
        const double s1 = expected_speedup(SpecCascadeTier::FastMtpEagleDraft);
        const double s2 = 1.0;

        const bool tier0_has_match =
            input.ngram_match_available &&
            (input.ngram_match_len == 0u ? (config_.min_ngram_match_len <= 1u)
                                         : (input.ngram_match_len >= config_.min_ngram_match_len));
        const bool tier0_healthy = tier0_has_match && (s0 >= config_.min_speedup_threshold);
        const bool tier1_in_warmup =
            input.mtp_eagle_available && !tier1_demoted_ &&
            stats_[1].sample_count > 0u && stats_[1].sample_count < config_.min_samples_before_demote;
        const bool tier1_healthy =
            input.mtp_eagle_available && !tier1_demoted_ &&
            (s1 >= config_.min_speedup_threshold || tier1_in_warmup);
        const bool tier0_was_preferred =
            (active_tier_ == SpecCascadeTier::ZeroCostNgramLookahead) ||
            (s0 >= config_.min_speedup_threshold && s0 > s1);

        SpecCascadeTier best_tier = SpecCascadeTier::DirectAutoregressive;
        double best_speedup = s2;
        if (tier1_healthy && (s1 > best_speedup || tier1_in_warmup)) {
            best_tier = SpecCascadeTier::FastMtpEagleDraft;
            best_speedup = s1;
        }
        if (tier0_healthy && s0 >= best_speedup) {
            best_tier = SpecCascadeTier::ZeroCostNgramLookahead;
            best_speedup = s0;
        }

        if (best_tier == SpecCascadeTier::DirectAutoregressive &&
            (tier1_demoted_ || s1 < config_.min_speedup_threshold) &&
            input.mtp_eagle_available) {
            ++steps_in_tier2_since_probe_;
            if (steps_in_tier2_since_probe_ >= config_.probe_interval_steps) {
                steps_in_tier2_since_probe_ = 0u;
                probe_in_flight_ = true;
                telemetry_.probe_attempts = sota_common::saturating_add_u64(telemetry_.probe_attempts, 1u);
                return finalize_decision(SpecCascadeTier::FastMtpEagleDraft,
                                         SpecCascadeReason::PeriodicProbeRecovery, true, s0, s1, s2, false);
            }
        }

        if (best_tier == SpecCascadeTier::DirectAutoregressive && tier1_demoted_) {
            if (!tier0_has_match && active_tier_ == SpecCascadeTier::ZeroCostNgramLookahead) {
                telemetry_.ngram_miss_fallbacks = sota_common::saturating_add_u64(telemetry_.ngram_miss_fallbacks, 1u);
            }
            active_tier_ = SpecCascadeTier::DirectAutoregressive;
            cooldown_remaining_ = 0u;
            return finalize_decision(SpecCascadeTier::DirectAutoregressive,
                                     SpecCascadeReason::DemotedBelowBreakeven, false, s0, s1, s2, false);
        }

        if (!tier0_has_match && tier0_was_preferred &&
            (active_tier_ == SpecCascadeTier::ZeroCostNgramLookahead || !has_routed_once_)) {
            telemetry_.ngram_miss_fallbacks = sota_common::saturating_add_u64(telemetry_.ngram_miss_fallbacks, 1u);
            const SpecCascadeTier chosen = tier1_healthy ? SpecCascadeTier::FastMtpEagleDraft
                                                         : SpecCascadeTier::DirectAutoregressive;
            const SpecCascadeReason reason = tier1_healthy ? SpecCascadeReason::NgramMissFallbackToTier1
                                                           : SpecCascadeReason::NgramMissFallbackToTier2;
            active_tier_ = chosen;
            return finalize_decision(chosen, reason, false, s0, s1, s2, true);
        }

        if (!has_routed_once_) {
            active_tier_ = best_tier;
            cooldown_remaining_ = config_.hysteresis_cooldown_steps;
            return finalize_decision(best_tier, SpecCascadeReason::ColdStartPrior, false, s0, s1, s2, false);
        }

        if (last_decision_was_ngram_miss_ && best_tier == SpecCascadeTier::ZeroCostNgramLookahead) {
            active_tier_ = SpecCascadeTier::ZeroCostNgramLookahead;
            cooldown_remaining_ = config_.hysteresis_cooldown_steps;
            return finalize_decision(SpecCascadeTier::ZeroCostNgramLookahead,
                                     SpecCascadeReason::HighestThroughput, false, s0, s1, s2, false);
        }

        const bool active_eligible =
            (active_tier_ == SpecCascadeTier::ZeroCostNgramLookahead && tier0_healthy) ||
            (active_tier_ == SpecCascadeTier::FastMtpEagleDraft && tier1_healthy) ||
            (active_tier_ == SpecCascadeTier::DirectAutoregressive);
        if (!active_eligible) {
            active_tier_ = best_tier;
            cooldown_remaining_ = config_.hysteresis_cooldown_steps;
            return finalize_decision(best_tier, SpecCascadeReason::HighestThroughput, false, s0, s1, s2, false);
        }

        if (best_tier == active_tier_) {
            if (cooldown_remaining_ > 0u) --cooldown_remaining_;
            return finalize_decision(active_tier_, SpecCascadeReason::HighestThroughput, false, s0, s1, s2, false);
        }

        const double active_tp = expected_throughput_tok_per_us(active_tier_);
        const double best_tp = expected_throughput_tok_per_us(best_tier);
        if (cooldown_remaining_ > 0u) {
            --cooldown_remaining_;
            telemetry_.hysteresis_holds = sota_common::saturating_add_u64(telemetry_.hysteresis_holds, 1u);
            return finalize_decision(active_tier_, SpecCascadeReason::HysteresisHold, false, s0, s1, s2, false);
        }
        if (best_tp < active_tp * (1.0 + config_.hysteresis_margin)) {
            telemetry_.hysteresis_holds = sota_common::saturating_add_u64(telemetry_.hysteresis_holds, 1u);
            return finalize_decision(active_tier_, SpecCascadeReason::HysteresisHold, false, s0, s1, s2, false);
        }

        active_tier_ = best_tier;
        cooldown_remaining_ = config_.hysteresis_cooldown_steps;
        return finalize_decision(best_tier, SpecCascadeReason::HighestThroughput, false, s0, s1, s2, false);
    }

    SpecCascadeDecision select_tier_if_enabled(
        const SpecCascadeStepInput& input,
        SpecCascadeTier disabled_fallback = SpecCascadeTier::DirectAutoregressive) noexcept {
        if (!spec_cascade_router_enabled()) {
            const SpecCascadeTier safe_fb = spec_cascade_detail::is_valid_tier(disabled_fallback)
                                                ? disabled_fallback
                                                : SpecCascadeTier::DirectAutoregressive;
            SpecCascadeDecision d{};
            d.tier = safe_fb;
            d.reason = SpecCascadeReason::RouterDisabled;
            d.expected_throughput_tok_per_us = expected_throughput_tok_per_us(safe_fb);
            d.expected_speedup_vs_tier2 = expected_speedup(safe_fb);
            d.tier0_speedup = expected_speedup(SpecCascadeTier::ZeroCostNgramLookahead);
            d.tier1_speedup = expected_speedup(SpecCascadeTier::FastMtpEagleDraft);
            d.tier2_speedup = 1.0;
            d.cooldown_remaining = cooldown_remaining_;
            return d;
        }
        return select_tier(input);
    }

private:
    static SpecCascadeConfig sanitize_config(SpecCascadeConfig cfg) noexcept {
        using namespace spec_cascade_detail;
        cfg.ema_alpha = sanitize_range(cfg.ema_alpha, kMinEmaAlpha, kMaxEmaAlpha, 0.20);
        cfg.probe_recovery_alpha = sanitize_range(
            cfg.probe_recovery_alpha, cfg.ema_alpha, kMaxEmaAlpha, (std::max)(cfg.ema_alpha, 0.50));
        cfg.min_speedup_threshold = sanitize_range(
            cfg.min_speedup_threshold, kMinSpeedupThreshold, kMaxSpeedupThreshold, 1.05);
        cfg.hysteresis_margin = sanitize_range(
            cfg.hysteresis_margin, kMinHysteresisMargin, kMaxHysteresisMargin, 0.05);
        if (cfg.probe_interval_steps == 0u) cfg.probe_interval_steps = 1u;
        if (cfg.min_samples_before_demote == 0u) cfg.min_samples_before_demote = 1u;
        cfg.prior_tier0_accepted = sanitize_range(cfg.prior_tier0_accepted, kMinAcceptedTokens, kMaxAcceptedTokens, 3.5);
        cfg.prior_tier0_step_us = sanitize_range(cfg.prior_tier0_step_us, kMinStepTimeUs, kMaxStepTimeUs, 10500.0);
        cfg.prior_tier1_accepted = sanitize_range(cfg.prior_tier1_accepted, kMinAcceptedTokens, kMaxAcceptedTokens, 2.6);
        cfg.prior_tier1_step_us = sanitize_range(cfg.prior_tier1_step_us, kMinStepTimeUs, kMaxStepTimeUs, 12000.0);
        cfg.prior_tier2_accepted = sanitize_range(cfg.prior_tier2_accepted, 1.0, kMaxAcceptedTokens, 1.0);
        cfg.prior_tier2_step_us = sanitize_range(cfg.prior_tier2_step_us, kMinStepTimeUs, kMaxStepTimeUs, 10000.0);
        return cfg;
    }

    SpecCascadeDecision finalize_decision(SpecCascadeTier chosen,
                                          SpecCascadeReason reason,
                                          bool is_probe,
                                          double s0,
                                          double s1,
                                          double s2,
                                          bool is_ngram_miss) noexcept {
        has_routed_once_ = true;
        last_decision_was_ngram_miss_ = is_ngram_miss;

        const std::size_t idx = spec_cascade_detail::tier_index(chosen);
        telemetry_.total_decisions = sota_common::saturating_add_u64(telemetry_.total_decisions, 1u);
        telemetry_.tier_selections[idx] = sota_common::saturating_add_u64(telemetry_.tier_selections[idx], 1u);

        SpecCascadeDecision d{};
        d.tier = chosen;
        d.reason = reason;
        d.is_probe = is_probe;
        d.expected_throughput_tok_per_us = expected_throughput_tok_per_us(chosen);
        d.expected_speedup_vs_tier2 = expected_speedup(chosen);
        d.tier0_speedup = s0;
        d.tier1_speedup = s1;
        d.tier2_speedup = s2;
        d.cooldown_remaining = cooldown_remaining_;
        return d;
    }

    SpecCascadeConfig config_{};
    std::array<SpecCascadeTierStats, kSpecCascadeTierCount> stats_{};
    SpecCascadeTelemetry telemetry_{};
    SpecCascadeTier active_tier_ = SpecCascadeTier::FastMtpEagleDraft;
    bool has_routed_once_ = false;
    bool tier1_demoted_ = false;
    bool probe_in_flight_ = false;
    bool last_decision_was_ngram_miss_ = false;
    std::uint32_t cooldown_remaining_ = 0u;
    std::uint32_t steps_in_tier2_since_probe_ = 0u;
};

}  // namespace strata::core
