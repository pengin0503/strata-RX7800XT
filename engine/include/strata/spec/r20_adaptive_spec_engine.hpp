#pragma once

// ============================================================================
// Strata RX 7800 XT (gfx1101, ROCm 10.2) — Track B Opt-In Algorithm Co-Design
// Lane 06 (Pillar #4): Adaptive Speculative Decoding & Confidence-Gated Draft
//
// Hard Invariants:
//   - Track B opt-in arm: default-OFF (AdaptiveSpecConfig::enabled == false).
//   - Zero tampering with target verification logits, acceptance criterion,
//     or reasoning/thinking token budgets (exact lossless Delta-KLD == 0.0).
//   - Automatic rollback to fixed T=3 on realized tok/s regression or
//     acceptance variance spike.
//   - Zero static env-var caching and zero unsafe raw env-to-int parsing.
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::spec::r20 {

inline constexpr std::array<int, 5> kCandidateHorizons = {1, 2, 3, 4, 6};
inline constexpr int kBaselineFixedT = 3;

enum class RollbackReason : std::uint8_t {
    None = 0,
    ThroughputRegression = 1,
    AcceptanceVarianceSpike = 2,
    InvalidConfig = 3,
};

inline constexpr const char* rollback_reason_str(RollbackReason reason) noexcept {
    switch (reason) {
        case RollbackReason::None:
            return "none";
        case RollbackReason::ThroughputRegression:
            return "throughput_regression";
        case RollbackReason::AcceptanceVarianceSpike:
            return "acceptance_variance_spike";
        case RollbackReason::InvalidConfig:
            return "invalid_config";
    }
    return "unknown";
}

struct AdaptiveSpecConfig {
    // Track B opt-in master switch: MUST default to OFF.
    bool enabled = false;

    // Safe fixed baseline horizon for warmup, default-OFF, and rollback.
    int baseline_fixed_t = kBaselineFixedT;

    // RX 7800 XT (gfx1101) Roofline cost model parameters.
    // Defaults reflect a 3B-active MoE / compact target (~2.4 GB active read),
    // 160 MB per draft-head step, and 624 GB/s peak (520 GB/s sustained) GDDR6
    // with 64 MiB MALL Infinity Cache.
    double target_verify_base_bytes = 2.4e9;   // Base target verify weight + KV read (bytes)
    double draft_step_bytes = 160.0e6;         // 160 MB draft-head weight read per step
    double verify_per_token_bytes = 40.0e6;    // Incremental KV/activation verify read per draft tok
    double effective_bandwidth_gbps = 520.0;   // Sustained RX 7800 XT memory bandwidth (GB/s)
    double draft_step_launch_us = 25.0;        // Per-step HIP kernel launch/sync overhead (us)
    double mall_cache_hit_ratio = 0.08;        // Conservative 64 MiB MALL reuse credit on draft reads

    // Online unbiased ratio-EWMA acceptance & throughput tracking.
    double ewma_alpha_decay = 0.08;            // EWMA smoothing for accepted / tested ratio
    double ewma_tok_decay = 0.05;              // Slower EWMA smoothing for noisy round tok/s
    double ewma_var_decay = 0.20;              // EWMA smoothing for micro-window variance
    double initial_alpha = 0.65;               // Neutral initial acceptance prior
    std::size_t warmup_rounds = 16;            // Fixed T=3 warmup rounds to anchor baseline tok/s
    std::size_t variance_window_rounds = 8;    // Rounds per variance observation window

    // Per-step draft confidence / margin early-cutoff.
    // Skips remaining 160 MB draft-head reads when step confidence or cumulative
    // survival probability falls below break-even thresholds.
    bool enable_confidence_cutoff = true;
    double min_top1_prob = 0.22;               // Skip remaining draft steps if top-1 prob < threshold
    double min_logit_margin = 0.45;            // Skip if (top1_logit - top2_logit) < threshold
    double min_cumulative_prob = 0.20;         // Skip if prod(top1_prob) < threshold
    int min_draft_steps_before_cutoff = 1;     // Minimum executed draft steps before cutoff can fire

    // Hysteresis to prevent horizon thrashing.
    double min_hysteresis_gain = 0.015;        // Require >=1.5% modeled B(T)/E[commits] gain to switch

    // Automatic rollback safety rails.
    double throughput_regression_ratio = 0.88; // Roll back if EWMA tok/s < 0.88 * baseline tok/s
    std::size_t regression_patience = 8;       // Consecutive regressed rounds before rollback
    double max_acceptance_stddev = 0.28;       // Roll back if micro-window alpha stddev exceeds cap
    std::size_t variance_spike_patience = 2;   // Consecutive spiked windows before rollback
    std::size_t rollback_cooldown_rounds = 32; // Rounds pinned to T=3 before optional recovery
    bool sticky_rollback = false;              // If true, remain pinned to T=3 until explicit reset()

    // Non-negotiable Track B safety invariants (must remain false).
    bool allow_target_verify_mutation = false;
    bool allow_reasoning_budget_mutation = false;
};

struct DraftStepSignal {
    double top1_prob = 1.0;      // Softmax probability of chosen draft token in [0, 1]
    double logit_margin = 5.0;   // Top-1 minus Top-2 pre-softmax logit margin
    double entropy = 0.0;        // Optional informational draft distribution entropy (nats)
};

struct DraftCutoffDecision {
    bool continue_draft = false;
    int next_step_index = 0;     // 1-indexed next draft step if continue_draft == true
    double cumulative_prob = 1.0;
    const char* reason = "unspecified";
};

struct RoundFeedback {
    int planned_t = kBaselineFixedT;
    int executed_draft_steps = 0;  // Actual draft steps run (<= planned_t)
    int committed_tokens = 1;      // Target-verified commits in [1, executed_draft_steps + 1]
    double round_duration_ms = 0.0;
    double realized_bytes = 0.0;   // Optional measured/modeled bytes for telemetry
};

struct RooflineEstimate {
    int horizon_t = kBaselineFixedT;
    double expected_commits = 1.0;
    double modeled_bytes = 0.0;
    double bytes_per_commit = 0.0;
};

struct TelemetrySnapshot {
    bool enabled = false;
    bool rolled_back = false;
    RollbackReason rollback_reason = RollbackReason::None;
    int active_t = kBaselineFixedT;
    double ewma_alpha = 0.65;
    double ewma_alpha_stddev = 0.0;
    double ewma_tok_per_sec = 0.0;
    double baseline_tok_per_sec = 0.0;
    std::uint64_t total_rounds = 0;
    std::uint64_t total_draft_steps_planned = 0;
    std::uint64_t total_draft_steps_executed = 0;
    std::uint64_t total_cutoff_skips = 0;
    std::uint64_t total_committed_tokens = 0;
    std::uint64_t rollback_count = 0;
};

class AdaptiveSpecEngine {
public:
    explicit AdaptiveSpecEngine(const AdaptiveSpecConfig& cfg = {}) noexcept
        : cfg_(cfg) {
        reset();
    }

    // Validates invariants and config bounds. Never mutates target verification
    // or reasoning budgets.
    static bool validate_config(const AdaptiveSpecConfig& cfg) noexcept {
        if (cfg.allow_target_verify_mutation || cfg.allow_reasoning_budget_mutation) {
            return false;
        }
        if (cfg.baseline_fixed_t < 1 || cfg.baseline_fixed_t > 6) {
            return false;
        }
        if (!std::isfinite(cfg.target_verify_base_bytes) || !(cfg.target_verify_base_bytes > 0.0) ||
            !std::isfinite(cfg.draft_step_bytes) || !(cfg.draft_step_bytes >= 0.0) ||
            !std::isfinite(cfg.verify_per_token_bytes) || !(cfg.verify_per_token_bytes >= 0.0) ||
            !std::isfinite(cfg.effective_bandwidth_gbps) || !(cfg.effective_bandwidth_gbps > 0.0) ||
            !std::isfinite(cfg.draft_step_launch_us) || !(cfg.draft_step_launch_us >= 0.0)) {
            return false;
        }
        if (!std::isfinite(cfg.mall_cache_hit_ratio) ||
            cfg.mall_cache_hit_ratio < 0.0 || cfg.mall_cache_hit_ratio >= 1.0) {
            return false;
        }
        if (!std::isfinite(cfg.initial_alpha) || cfg.initial_alpha < 0.0 || cfg.initial_alpha > 1.0) {
            return false;
        }
        if (!std::isfinite(cfg.ewma_alpha_decay) || cfg.ewma_alpha_decay <= 0.0 || cfg.ewma_alpha_decay > 1.0 ||
            !std::isfinite(cfg.ewma_tok_decay) || cfg.ewma_tok_decay <= 0.0 || cfg.ewma_tok_decay > 1.0 ||
            !std::isfinite(cfg.ewma_var_decay) || cfg.ewma_var_decay <= 0.0 || cfg.ewma_var_decay > 1.0) {
            return false;
        }
        if (cfg.variance_window_rounds == 0) {
            return false;
        }
        if (!std::isfinite(cfg.min_hysteresis_gain) || cfg.min_hysteresis_gain < 0.0 || cfg.min_hysteresis_gain >= 1.0) {
            return false;
        }
        if (!std::isfinite(cfg.min_top1_prob) || cfg.min_top1_prob < 0.0 || cfg.min_top1_prob > 1.0 ||
            !std::isfinite(cfg.min_logit_margin) || cfg.min_logit_margin < 0.0 ||
            !std::isfinite(cfg.min_cumulative_prob) || cfg.min_cumulative_prob < 0.0 || cfg.min_cumulative_prob > 1.0) {
            return false;
        }
        if (!std::isfinite(cfg.throughput_regression_ratio) ||
            cfg.throughput_regression_ratio <= 0.0 || cfg.throughput_regression_ratio > 1.0) {
            return false;
        }
        if (!std::isfinite(cfg.max_acceptance_stddev) || cfg.max_acceptance_stddev <= 0.0) {
            return false;
        }
        return true;
    }

    void reset() noexcept {
        config_valid_ = validate_config(cfg_);
        rolled_back_ = !config_valid_;
        rollback_reason_ = config_valid_ ? RollbackReason::None : RollbackReason::InvalidConfig;
        active_t_ = config_valid_ ? cfg_.baseline_fixed_t : kBaselineFixedT;

        const double init_a = std::clamp(cfg_.initial_alpha, 0.01, 0.99);
        // Seed unbiased ratio-EWMA with prior weight = 2.0 tested tokens.
        ewma_accepted_ = 2.0 * init_a;
        ewma_tested_ = 2.0;
        ewma_alpha_ = init_a;

        window_accepted_ = 0.0;
        window_tested_ = 0.0;
        window_rounds_accum_ = 0;
        ewma_window_mean_ = init_a;
        ewma_window_var_ = 0.0;
        has_window_sample_ = false;

        baseline_tok_per_sec_ = 0.0;
        baseline_tok_sum_ = 0.0;
        baseline_samples_ = 0;
        ewma_tok_per_sec_ = 0.0;

        consecutive_regressions_ = 0;
        consecutive_var_spikes_ = 0;
        rounds_since_rollback_ = 0;

        round_cumulative_prob_ = 1.0;

        total_rounds_ = 0;
        total_draft_steps_planned_ = 0;
        total_draft_steps_executed_ = 0;
        total_cutoff_skips_ = 0;
        total_committed_tokens_ = 0;
        rollback_count_ = config_valid_ ? 0 : 1;
    }

    // Exact geometric expectation of committed tokens (including target bonus token):
    //   E[commits(T; alpha)] = (1 - alpha^(T+1)) / (1 - alpha)
    static double expected_commits(int t, double alpha) noexcept {
        if (t <= 0) {
            return 1.0;
        }
        if (!std::isfinite(alpha)) {
            return 1.0;
        }
        const double a = std::clamp(alpha, 0.0, 1.0);
        if (a > 0.999999) {
            return static_cast<double>(t + 1);
        }
        if (a < 1e-9) {
            return 1.0;
        }
        return (1.0 - std::pow(a, static_cast<double>(t + 1))) / (1.0 - a);
    }

    // Marginal RX 7800 XT effective memory cost of 1 additional draft step (bytes).
    double marginal_draft_step_bytes() const noexcept {
        const double effective_draft_step =
            cfg_.draft_step_bytes * (1.0 - cfg_.mall_cache_hit_ratio);
        const double launch_equiv_bytes =
            (cfg_.draft_step_launch_us * 1e-6) * (cfg_.effective_bandwidth_gbps * 1e9);
        return effective_draft_step + cfg_.verify_per_token_bytes + launch_equiv_bytes;
    }

    // Modeled RX 7800 XT effective memory traffic B(T) in bytes for a round of T draft steps.
    double modeled_round_bytes(int t) const noexcept {
        const int steps = (std::max)(0, t);
        return cfg_.target_verify_base_bytes +
               static_cast<double>(steps) * marginal_draft_step_bytes();
    }

    RooflineEstimate evaluate_horizon(int t, double alpha) const noexcept {
        RooflineEstimate est{};
        est.horizon_t = t;
        est.expected_commits = expected_commits(t, alpha);
        est.modeled_bytes = modeled_round_bytes(t);
        est.bytes_per_commit = est.modeled_bytes / (std::max)(est.expected_commits, 1.0);
        return est;
    }

    // Minimizes B(T) / E[commits(T)] over T in {1, 2, 3, 4, 6}.
    RooflineEstimate select_optimal_horizon(double alpha) const noexcept {
        RooflineEstimate best = evaluate_horizon(kCandidateHorizons[0], alpha);
        for (std::size_t i = 1; i < kCandidateHorizons.size(); ++i) {
            const RooflineEstimate cand = evaluate_horizon(kCandidateHorizons[i], alpha);
            if (cand.bytes_per_commit < best.bytes_per_commit) {
                best = cand;
            }
        }
        return best;
    }

    // Plans the draft horizon T for the upcoming speculative round.
    // Returns fixed T=3 whenever Track B is OFF, invalid, warming up, or rolled back.
    int plan_draft_horizon() const noexcept {
        if (!cfg_.enabled || !config_valid_ || rolled_back_) {
            return cfg_.baseline_fixed_t;
        }
        if (total_rounds_ < cfg_.warmup_rounds) {
            return cfg_.baseline_fixed_t;
        }
        const RooflineEstimate best = select_optimal_horizon(ewma_alpha_);
        const RooflineEstimate current = evaluate_horizon(active_t_, ewma_alpha_);
        if (best.horizon_t != active_t_) {
            const double rel_gain =
                (current.bytes_per_commit - best.bytes_per_commit) /
                (std::max)(current.bytes_per_commit, 1.0);
            if (rel_gain >= cfg_.min_hysteresis_gain) {
                return best.horizon_t;
            }
        }
        return active_t_;
    }

    // Resets per-round cumulative confidence state before drafting begins.
    void begin_round() noexcept {
        round_cumulative_prob_ = 1.0;
    }

    // Confidence/margin early-cutoff gate called after draft step `completed_step` (1-indexed).
    // Decides whether to execute step `completed_step + 1` or stop early to avoid
    // wasting a 160 MB draft-head read on low-confidence continuations.
    // Never modifies draft or target token distributions.
    DraftCutoffDecision should_continue_draft(
        int completed_step,
        int planned_t,
        const DraftStepSignal& signal) noexcept {
        DraftCutoffDecision dec{};
        const bool finite_prob = std::isfinite(signal.top1_prob);
        const bool finite_margin = std::isfinite(signal.logit_margin);
        const double p = finite_prob ? std::clamp(signal.top1_prob, 0.0, 1.0) : 0.0;
        round_cumulative_prob_ *= p;
        dec.cumulative_prob = round_cumulative_prob_;

        if (completed_step >= planned_t) {
            dec.continue_draft = false;
            dec.next_step_index = completed_step;
            dec.reason = "horizon_reached";
            return dec;
        }

        // Bypass early cutoff when Track B is disabled, rolled back, or warming up.
        if (!cfg_.enabled || !config_valid_ || rolled_back_ ||
            !cfg_.enable_confidence_cutoff || total_rounds_ < cfg_.warmup_rounds) {
            dec.continue_draft = true;
            dec.next_step_index = completed_step + 1;
            dec.reason = "bypassed";
            return dec;
        }

        if (completed_step < cfg_.min_draft_steps_before_cutoff) {
            dec.continue_draft = true;
            dec.next_step_index = completed_step + 1;
            dec.reason = "min_steps_guard";
            return dec;
        }

        if (!finite_prob || p < cfg_.min_top1_prob) {
            total_cutoff_skips_ += static_cast<std::uint64_t>(planned_t - completed_step);
            dec.continue_draft = false;
            dec.next_step_index = completed_step;
            dec.reason = "low_top1_prob";
            return dec;
        }

        if (!finite_margin || signal.logit_margin < cfg_.min_logit_margin) {
            total_cutoff_skips_ += static_cast<std::uint64_t>(planned_t - completed_step);
            dec.continue_draft = false;
            dec.next_step_index = completed_step;
            dec.reason = "low_logit_margin";
            return dec;
        }

        if (round_cumulative_prob_ < cfg_.min_cumulative_prob) {
            total_cutoff_skips_ += static_cast<std::uint64_t>(planned_t - completed_step);
            dec.continue_draft = false;
            dec.next_step_index = completed_step;
            dec.reason = "low_cumulative_prob";
            return dec;
        }

        dec.continue_draft = true;
        dec.next_step_index = completed_step + 1;
        dec.reason = "confident";
        return dec;
    }

    // Updates online acceptance, variance, throughput, and safety-rail rollback state
    // after target verification completes.
    void record_round(const RoundFeedback& fb) noexcept {
        ++total_rounds_;
        const int planned = (std::max)(0, fb.planned_t);
        const int executed = std::clamp(fb.executed_draft_steps, 0, planned);
        const int committed = std::clamp(fb.committed_tokens, 1, executed + 1);

        total_draft_steps_planned_ += static_cast<std::uint64_t>(planned);
        total_draft_steps_executed_ += static_cast<std::uint64_t>(executed);
        total_committed_tokens_ += static_cast<std::uint64_t>(committed);

        // Unbiased geometric ratio estimator:
        //   accepted = committed - 1 in [0, executed]
        //   tested   = min(accepted + 1, executed)
        // Guarantees E[accepted] / E[tested] == alpha for every T >= 1.
        if (executed > 0) {
            const int accepted = committed - 1;
            const int tested = (std::min)(accepted + 1, executed);
            const double lam = cfg_.ewma_alpha_decay;
            ewma_accepted_ = (1.0 - lam) * ewma_accepted_ + lam * static_cast<double>(accepted);
            ewma_tested_ = (1.0 - lam) * ewma_tested_ + lam * static_cast<double>(tested);
            ewma_alpha_ = std::clamp(ewma_accepted_ / (std::max)(ewma_tested_, 1e-6), 0.0, 0.995);

            // Micro-window acceptance variance tracking.
            window_accepted_ += static_cast<double>(accepted);
            window_tested_ += static_cast<double>(tested);
            ++window_rounds_accum_;

            if (window_rounds_accum_ >= cfg_.variance_window_rounds) {
                const double w_alpha =
                    std::clamp(window_accepted_ / (std::max)(window_tested_, 1e-6), 0.0, 1.0);
                if (!has_window_sample_) {
                    ewma_window_mean_ = w_alpha;
                    ewma_window_var_ = 0.0;
                    has_window_sample_ = true;
                } else {
                    const double vlam = cfg_.ewma_var_decay;
                    const double diff = w_alpha - ewma_window_mean_;
                    ewma_window_mean_ += vlam * diff;
                    ewma_window_var_ = (1.0 - vlam) * (ewma_window_var_ + vlam * diff * diff);
                }
                window_accepted_ = 0.0;
                window_tested_ = 0.0;
                window_rounds_accum_ = 0;

                // Evaluate variance-spike safety rail (only when active & past warmup).
                if (cfg_.enabled && config_valid_ && !rolled_back_ &&
                    total_rounds_ > cfg_.warmup_rounds) {
                    const double stddev = std::sqrt((std::max)(ewma_window_var_, 0.0));
                    if (stddev > cfg_.max_acceptance_stddev) {
                        ++consecutive_var_spikes_;
                        if (consecutive_var_spikes_ >= cfg_.variance_spike_patience) {
                            trigger_rollback(RollbackReason::AcceptanceVarianceSpike);
                        }
                    } else {
                        consecutive_var_spikes_ = 0;
                    }
                }
            }
        }

        // Realized committed tok/s tracking & regression guard.
        if (std::isfinite(fb.round_duration_ms) && fb.round_duration_ms > 1e-9) {
            const double tok_s = static_cast<double>(committed) / (fb.round_duration_ms * 1e-3);
            if (!std::isfinite(tok_s)) {
                return;
            }
            if (total_rounds_ <= cfg_.warmup_rounds) {
                baseline_tok_sum_ += tok_s;
                ++baseline_samples_;
                baseline_tok_per_sec_ = baseline_tok_sum_ / static_cast<double>(baseline_samples_);
                ewma_tok_per_sec_ = baseline_tok_per_sec_;
            } else {
                const double tlam = cfg_.ewma_tok_decay;
                ewma_tok_per_sec_ = (baseline_samples_ == 0 && ewma_tok_per_sec_ == 0.0)
                    ? tok_s
                    : ((1.0 - tlam) * ewma_tok_per_sec_ + tlam * tok_s);

                if (cfg_.enabled && config_valid_ && !rolled_back_ &&
                    baseline_tok_per_sec_ > 0.0) {
                    if (ewma_tok_per_sec_ < cfg_.throughput_regression_ratio * baseline_tok_per_sec_) {
                        ++consecutive_regressions_;
                        if (consecutive_regressions_ >= cfg_.regression_patience) {
                            trigger_rollback(RollbackReason::ThroughputRegression);
                        }
                    } else {
                        consecutive_regressions_ = 0;
                    }
                }
            }
        }

        // Update active horizon or cooldown recovery.
        if (!cfg_.enabled || !config_valid_) {
            active_t_ = cfg_.baseline_fixed_t;
        } else if (rolled_back_) {
            active_t_ = cfg_.baseline_fixed_t;
            ++rounds_since_rollback_;
            if (!cfg_.sticky_rollback && rounds_since_rollback_ >= cfg_.rollback_cooldown_rounds) {
                const double stddev = std::sqrt((std::max)(ewma_window_var_, 0.0));
                const bool var_ok = stddev <= cfg_.max_acceptance_stddev * 0.85;
                const bool tp_ok = (baseline_tok_per_sec_ <= 0.0) ||
                                   (ewma_tok_per_sec_ >= cfg_.throughput_regression_ratio * baseline_tok_per_sec_);
                if (var_ok && tp_ok) {
                    rolled_back_ = false;
                    rollback_reason_ = RollbackReason::None;
                    consecutive_regressions_ = 0;
                    consecutive_var_spikes_ = 0;
                    rounds_since_rollback_ = 0;
                }
            }
        } else {
            active_t_ = plan_draft_horizon();
        }
    }

    const AdaptiveSpecConfig& config() const noexcept { return cfg_; }
    bool is_enabled() const noexcept { return cfg_.enabled && config_valid_; }
    bool is_rolled_back() const noexcept { return rolled_back_; }
    RollbackReason rollback_reason() const noexcept { return rollback_reason_; }
    int active_horizon() const noexcept { return active_t_; }
    double ewma_alpha() const noexcept { return ewma_alpha_; }
    double ewma_alpha_stddev() const noexcept { return std::sqrt((std::max)(ewma_window_var_, 0.0)); }

    TelemetrySnapshot snapshot() const noexcept {
        TelemetrySnapshot s{};
        s.enabled = cfg_.enabled && config_valid_;
        s.rolled_back = rolled_back_;
        s.rollback_reason = rollback_reason_;
        s.active_t = active_t_;
        s.ewma_alpha = ewma_alpha_;
        s.ewma_alpha_stddev = ewma_alpha_stddev();
        s.ewma_tok_per_sec = ewma_tok_per_sec_;
        s.baseline_tok_per_sec = baseline_tok_per_sec_;
        s.total_rounds = total_rounds_;
        s.total_draft_steps_planned = total_draft_steps_planned_;
        s.total_draft_steps_executed = total_draft_steps_executed_;
        s.total_cutoff_skips = total_cutoff_skips_;
        s.total_committed_tokens = total_committed_tokens_;
        s.rollback_count = rollback_count_;
        return s;
    }

private:
    void trigger_rollback(RollbackReason reason) noexcept {
        rolled_back_ = true;
        rollback_reason_ = reason;
        active_t_ = cfg_.baseline_fixed_t;
        rounds_since_rollback_ = 0;
        ++rollback_count_;
    }

    AdaptiveSpecConfig cfg_{};
    bool config_valid_ = true;
    bool rolled_back_ = false;
    RollbackReason rollback_reason_ = RollbackReason::None;
    int active_t_ = kBaselineFixedT;

    double ewma_accepted_ = 0.0;
    double ewma_tested_ = 0.0;
    double ewma_alpha_ = 0.65;

    double window_accepted_ = 0.0;
    double window_tested_ = 0.0;
    std::size_t window_rounds_accum_ = 0;
    double ewma_window_mean_ = 0.65;
    double ewma_window_var_ = 0.0;
    bool has_window_sample_ = false;

    double baseline_tok_per_sec_ = 0.0;
    double baseline_tok_sum_ = 0.0;
    std::size_t baseline_samples_ = 0;
    double ewma_tok_per_sec_ = 0.0;

    std::size_t consecutive_regressions_ = 0;
    std::size_t consecutive_var_spikes_ = 0;
    std::size_t rounds_since_rollback_ = 0;

    double round_cumulative_prob_ = 1.0;

    std::uint64_t total_rounds_ = 0;
    std::uint64_t total_draft_steps_planned_ = 0;
    std::uint64_t total_draft_steps_executed_ = 0;
    std::uint64_t total_cutoff_skips_ = 0;
    std::uint64_t total_committed_tokens_ = 0;
    std::uint64_t rollback_count_ = 0;
};

}  // namespace strata::spec::r20
