#pragma once
// engine/include/strata/core/entropy_adaptive_spec_depth.hpp
// Wave32-Entropy-Spec: Single-pass Wave32 associative entropy estimator & adaptive speculative depth controller.

#include "strata/core/sota_common_primitives.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#if __cplusplus >= 202002L
#include <span>
#endif
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvEntropySpecDepth = "STRATA_ENTROPY_SPEC_DEPTH";
inline constexpr const char* kEnvSwiftDynSpecDepth = "STRATA_SWIFT_DYN_SPEC_DEPTH";

inline constexpr std::uint32_t kEntropySpecWaveSize = sota_common::kRx7800XtWaveSize;
inline constexpr std::uint32_t kEntropySpecMinDepth = 1u;
inline constexpr std::uint32_t kEntropySpecMaxDepth = 12u;
inline constexpr std::uint32_t kEntropySpecMinBeamWidth = 1u;
inline constexpr std::uint32_t kEntropySpecMaxBeamWidth = 4u;
inline constexpr std::uint32_t kEntropySpecMaxVerifyNodeBudget = 64u;

// Dynamic env toggles: default OFF; ONLY exact "1" enables (never cached).
inline bool entropy_spec_depth_enabled() noexcept {
    return env_flag_enabled(kEnvEntropySpecDepth);
}

inline bool swift_dyn_spec_depth_enabled() noexcept {
    return env_flag_enabled(kEnvSwiftDynSpecDepth);
}

enum class EntropySpecNumericStatus : std::uint8_t {
    Ok = 0,
    EmptyInput = 1,
    NaNDetected = 2,
    PosInfDetected = 3,
    PosInfTieFallback = 4,
    AllNegInfFallback = 5,
    InvalidTemperature = 6
};

enum class EntropySpecRegime : std::uint8_t {
    LowEntropyExpand = 0,
    BalancedAdaptive = 1,
    HighEntropyShrink = 2,
    EmaThrottled = 3,
    NumericFallback = 4,
    EnvDisabledFixed = 5
};

enum class EntropySpecHaltReason : std::uint8_t {
    Continue = 0,
    NonFiniteInput = 1,
    DepthCapReached = 2,
    LowCumulativeProb = 3,
    HighStepEntropy = 4,
    CombinedDecay = 5,
    EmaCollapse = 6
};

struct Wave32EntropyLaneState {
    double max_logit = -std::numeric_limits<double>::infinity();
    double sum_exp = 0.0;
    double sum_x_exp = 0.0;
    double top1_logit = -std::numeric_limits<double>::infinity();
    double top2_logit = -std::numeric_limits<double>::infinity();
    std::int32_t top1_index = -1;
    std::int32_t top2_index = -1;
    std::size_t finite_count = 0u;
    std::size_t pos_inf_count = 0u;
    std::int32_t first_pos_inf_index = -1;
    std::int32_t second_pos_inf_index = -1;
    bool has_nan = false;

    void push_top2(double val, std::int32_t idx) noexcept {
        if (idx < 0 || !std::isfinite(val)) return;
        if (val > top1_logit) {
            top2_logit = top1_logit;
            top2_index = top1_index;
            top1_logit = val;
            top1_index = idx;
        } else if (val > top2_logit) {
            top2_logit = val;
            top2_index = idx;
        }
    }

    void observe(double x, std::int32_t idx, double temperature = 1.0) noexcept {
        if (std::isnan(x)) { has_nan = true; return; }
        if (!std::isfinite(temperature) || temperature <= 0.0) { has_nan = true; return; }
        if (std::isinf(x)) {
            if (x > 0.0) {
                ++pos_inf_count;
                if (first_pos_inf_index < 0) first_pos_inf_index = idx;
                else if (second_pos_inf_index < 0) second_pos_inf_index = idx;
            }
            return;
        }

        ++finite_count;
        push_top2(x, idx);

        if (sum_exp == 0.0) {
            max_logit = x;
            sum_exp = 1.0;
            sum_x_exp = 0.0;
            return;
        }

        if (x > max_logit) {
            const double raw_delta = max_logit - x;
            const double delta = (temperature == 1.0) ? raw_delta : (raw_delta / temperature);
            if (std::isfinite(delta)) {
                const double scale = std::exp(delta);
                if (scale > 0.0) {
                    sum_x_exp = scale * (sum_x_exp + sum_exp * delta);
                    sum_exp = scale * sum_exp + 1.0;
                } else {
                    sum_x_exp = 0.0;
                    sum_exp = 1.0;
                }
            } else {
                sum_x_exp = 0.0;
                sum_exp = 1.0;
            }
            max_logit = x;
        } else {
            const double raw_diff = x - max_logit;
            const double diff = (temperature == 1.0) ? raw_diff : (raw_diff / temperature);
            if (std::isfinite(diff)) {
                const double w = std::exp(diff);
                if (w > 0.0) {
                    sum_exp += w;
                    sum_x_exp += w * diff;
                }
            }
        }
    }

    static Wave32EntropyLaneState merge(const Wave32EntropyLaneState& a,
                                        const Wave32EntropyLaneState& b,
                                        double temperature = 1.0) noexcept {
        Wave32EntropyLaneState out{};
        out.has_nan = a.has_nan || b.has_nan;
        out.finite_count = a.finite_count + b.finite_count;
        out.pos_inf_count = a.pos_inf_count + b.pos_inf_count;
        out.first_pos_inf_index = a.first_pos_inf_index;
        out.second_pos_inf_index = a.second_pos_inf_index;

        auto push_pos_inf = [&](std::int32_t idx) noexcept {
            if (idx < 0) return;
            if (out.first_pos_inf_index < 0) out.first_pos_inf_index = idx;
            else if (out.second_pos_inf_index < 0 && idx != out.first_pos_inf_index)
                out.second_pos_inf_index = idx;
        };
        push_pos_inf(b.first_pos_inf_index);
        push_pos_inf(b.second_pos_inf_index);

        out.top1_logit = a.top1_logit;
        out.top1_index = a.top1_index;
        out.top2_logit = a.top2_logit;
        out.top2_index = a.top2_index;
        out.push_top2(b.top1_logit, b.top1_index);
        out.push_top2(b.top2_logit, b.top2_index);

        if (a.sum_exp == 0.0 && b.sum_exp == 0.0) return out;
        if (a.sum_exp == 0.0) {
            out.max_logit = b.max_logit; out.sum_exp = b.sum_exp; out.sum_x_exp = b.sum_x_exp;
            return out;
        }
        if (b.sum_exp == 0.0) {
            out.max_logit = a.max_logit; out.sum_exp = a.sum_exp; out.sum_x_exp = a.sum_x_exp;
            return out;
        }

        const double temp = (std::isfinite(temperature) && temperature > 0.0) ? temperature : 1.0;
        const double m = std::max(a.max_logit, b.max_logit);
        out.max_logit = m;
        const double da = (temp == 1.0) ? (a.max_logit - m) : ((a.max_logit - m) / temp);
        const double db = (temp == 1.0) ? (b.max_logit - m) : ((b.max_logit - m) / temp);

        double d_total = 0.0, s_total = 0.0;
        if (std::isfinite(da)) {
            const double alpha = std::exp(da);
            if (alpha > 0.0) {
                d_total += alpha * a.sum_exp;
                s_total += alpha * (a.sum_x_exp + a.sum_exp * da);
            }
        }
        if (std::isfinite(db)) {
            const double beta = std::exp(db);
            if (beta > 0.0) {
                d_total += beta * b.sum_exp;
                s_total += beta * (b.sum_x_exp + b.sum_exp * db);
            }
        }
        out.sum_exp = d_total;
        out.sum_x_exp = s_total;
        return out;
    }
};

struct DraftLogitEntropyMetrics {
    double shannon_entropy = 0.0;
    double normalized_entropy = 1.0;
    double top1_prob = 0.0;
    double top2_prob = 0.0;
    double top1_top2_margin = 0.0;
    double max_logit = -std::numeric_limits<double>::infinity();
    std::int32_t top1_index = -1;
    std::int32_t top2_index = -1;
    std::size_t vocab_size = 0u;
    std::size_t finite_count = 0u;
    EntropySpecNumericStatus status = EntropySpecNumericStatus::EmptyInput;
    bool valid = false;
};

struct EntropyAdaptiveSpecConfig {
    std::uint32_t min_depth = kEntropySpecMinDepth;
    std::uint32_t max_depth = kEntropySpecMaxDepth;
    std::uint32_t min_beam_width = kEntropySpecMinBeamWidth;
    std::uint32_t max_beam_width = kEntropySpecMaxBeamWidth;
    std::uint32_t max_verify_node_budget = kEntropySpecMaxVerifyNodeBudget;
    std::uint32_t fixed_fallback_depth = 4u;
    std::uint32_t fixed_fallback_beam_width = 1u;

    double ema_alpha = 0.25;
    double initial_ema_acceptance = 0.85;
    double ema_throttle_threshold = 0.40;
    double ema_emergency_halt_threshold = 0.15;

    double verify_base_latency_us = 850.0;
    double draft_step_latency_us = 45.0;
    double verify_node_latency_us = 12.0;

    // Partial-residency miss overhead & measured cost tracking (default 0 preserves legacy curves).
    double residency_miss_base_us = 0.0;
    double residency_miss_per_node_us = 0.0;
    double latency_ema_alpha = 0.20;
    double min_step_latency_us = 1.0;

    // Anti-oscillation hysteresis for stateful plan_step_hysteresis().
    double hysteresis_margin = 0.03;
    std::uint32_t switch_cooldown_steps = 2u;

    double min_cumulative_prob = 0.05;
    double halt_step_entropy_nats = 3.0;
    double moderate_cum_prob_threshold = 0.20;
    double moderate_entropy_nats = 1.8;

    /// Preset calibrated for RX 7800 XT (gfx1101, 15360 MiB cap, ~94-96% partial residency)
    /// running Swift Qwen4 Heretic IQ3_XXS + MTP Q4 + 95K JA/Code draft vocab (K in 1..6).
    static EntropyAdaptiveSpecConfig for_rx7800xt_swift() noexcept {
        EntropyAdaptiveSpecConfig cfg{};
        cfg.min_depth = 1u;
        cfg.max_depth = 6u;
        cfg.min_beam_width = 1u;
        cfg.max_beam_width = 1u;
        cfg.max_verify_node_budget = 8u;
        cfg.fixed_fallback_depth = 3u;
        cfg.fixed_fallback_beam_width = 1u;
        cfg.ema_alpha = 0.18;
        cfg.initial_ema_acceptance = 0.65;
        cfg.verify_base_latency_us = 4800.0;
        cfg.draft_step_latency_us = 350.0;
        cfg.verify_node_latency_us = 280.0;
        cfg.residency_miss_base_us = 400.0;
        cfg.residency_miss_per_node_us = 60.0;
        cfg.latency_ema_alpha = 0.20;
        cfg.hysteresis_margin = 0.03;
        cfg.switch_cooldown_steps = 2u;
        return cfg;
    }
};

struct EntropyAdaptiveSpecPlan {
    std::uint32_t target_depth = kEntropySpecMinDepth;
    std::uint32_t target_beam_width = kEntropySpecMinBeamWidth;
    std::uint32_t verify_node_budget = 2u;
    double estimated_step_accept_prob = 0.0;
    double expected_accepted_tokens = 1.0;
    double expected_step_latency_us = 907.0;
    double expected_tokens_per_us = 0.0;
    double ema_acceptance_rate = 0.85;
    DraftLogitEntropyMetrics metrics{};
    EntropySpecRegime regime = EntropySpecRegime::BalancedAdaptive;
    bool env_enabled = false;
};

struct EntropySpecHaltDecision {
    bool should_halt = false;
    EntropySpecHaltReason reason = EntropySpecHaltReason::Continue;
};

struct EntropyAdaptiveSpecTelemetry {
    std::uint64_t verify_steps = 0u;
    std::uint64_t total_drafted = 0u;
    std::uint64_t total_accepted = 0u;
    double ema_acceptance_rate = 0.85;
    double last_step_acceptance_rate = 0.85;
    std::uint32_t consecutive_low_accept_steps = 0u;
};

class EntropyAdaptiveSpecController {
public:
    EntropyAdaptiveSpecController() noexcept
        : EntropyAdaptiveSpecController(EntropyAdaptiveSpecConfig{}) {}

    explicit EntropyAdaptiveSpecController(const EntropyAdaptiveSpecConfig& cfg) noexcept
        : config_(sanitize_config(cfg)),
          ema_acceptance_rate_(config_.initial_ema_acceptance),
          last_step_acceptance_rate_(config_.initial_ema_acceptance),
          measured_verify_base_us_(config_.verify_base_latency_us),
          measured_miss_base_us_(config_.residency_miss_base_us),
          last_hysteresis_depth_(config_.fixed_fallback_depth) {}

    template <typename FloatT>
    static DraftLogitEntropyMetrics compute_logit_entropy_wave32(
        const FloatT* logits, std::size_t vocab_size, double temperature = 1.0) noexcept {
        DraftLogitEntropyMetrics out{};
        out.vocab_size = vocab_size;
        if (logits == nullptr || vocab_size == 0u) {
            out.status = EntropySpecNumericStatus::EmptyInput;
            return out;
        }
        if (!std::isfinite(temperature) || temperature <= 0.0) {
            out.status = EntropySpecNumericStatus::InvalidTemperature;
            return out;
        }

        std::array<Wave32EntropyLaneState, kEntropySpecWaveSize> lanes{};
        for (std::size_t i = 0u; i < vocab_size; ++i) {
            const std::int32_t idx =
                (i <= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
                    ? static_cast<std::int32_t>(i)
                    : std::numeric_limits<std::int32_t>::max();
            lanes[i & (kEntropySpecWaveSize - 1u)].observe(
                static_cast<double>(logits[i]), idx, temperature);
        }

        for (std::uint32_t stride = kEntropySpecWaveSize >> 1u; stride > 0u; stride >>= 1u) {
            for (std::uint32_t lane = 0u; lane < stride; ++lane) {
                lanes[lane] =
                    Wave32EntropyLaneState::merge(lanes[lane], lanes[lane + stride], temperature);
            }
        }

        const Wave32EntropyLaneState& r = lanes[0];
        out.finite_count = r.finite_count;
        const double max_entropy =
            (vocab_size > 1u) ? std::log(static_cast<double>(vocab_size)) : 0.0;

        if (r.has_nan) {
            out.status = EntropySpecNumericStatus::NaNDetected;
            out.shannon_entropy = max_entropy;
            out.normalized_entropy = (vocab_size > 1u) ? 1.0 : 0.0;
            return out;
        }

        if (r.pos_inf_count > 0u) {
            out.max_logit = std::numeric_limits<double>::infinity();
            out.top1_index = r.first_pos_inf_index;
            out.valid = true;
            if (r.pos_inf_count == 1u) {
                out.status = EntropySpecNumericStatus::PosInfDetected;
                out.normalized_entropy = 0.0;
                out.top1_prob = 1.0;
                out.top1_top2_margin = 1.0;
                out.top2_index = r.top1_index;
            } else {
                const double k = static_cast<double>(r.pos_inf_count);
                out.status = EntropySpecNumericStatus::PosInfTieFallback;
                out.shannon_entropy = clamp_unit_range(std::log(k), 0.0, max_entropy);
                out.normalized_entropy =
                    (max_entropy > 0.0) ? clamp_unit_range(out.shannon_entropy / max_entropy, 0.0, 1.0)
                                        : 0.0;
                out.top1_prob = 1.0 / k;
                out.top2_prob = 1.0 / k;
                out.top2_index = r.second_pos_inf_index;
            }
            return out;
        }

        if (r.finite_count == 0u || r.sum_exp <= 0.0 || !std::isfinite(r.sum_exp)) {
            out.status = EntropySpecNumericStatus::AllNegInfFallback;
            out.shannon_entropy = max_entropy;
            out.normalized_entropy = (vocab_size > 1u) ? 1.0 : 0.0;
            const double inv_v = 1.0 / static_cast<double>(vocab_size);
            out.top1_prob = inv_v;
            out.top2_prob = (vocab_size > 1u) ? inv_v : 0.0;
            return out;
        }

        double h = std::log(r.sum_exp) - (r.sum_x_exp / r.sum_exp);
        if (!std::isfinite(h) || h < 0.0) h = 0.0;
        if (max_entropy > 0.0 && h > max_entropy) h = max_entropy;

        auto top_prob = [&](std::int32_t idx, double logit) noexcept {
            if (idx < 0 || !std::isfinite(logit)) return 0.0;
            const double d = (temperature == 1.0) ? (logit - r.max_logit)
                                                  : ((logit - r.max_logit) / temperature);
            return std::isfinite(d) ? clamp_unit_range(std::exp(d) / r.sum_exp, 0.0, 1.0) : 0.0;
        };

        const double p1 = top_prob(r.top1_index, r.top1_logit);
        const double p2 = top_prob(r.top2_index, r.top2_logit);
        out.shannon_entropy = h;
        out.normalized_entropy =
            (max_entropy > 0.0) ? clamp_unit_range(h / max_entropy, 0.0, 1.0) : 0.0;
        out.top1_prob = p1;
        out.top2_prob = p2;
        out.top1_top2_margin = clamp_unit_range(p1 - p2, 0.0, 1.0);
        out.max_logit = r.max_logit;
        out.top1_index = r.top1_index;
        out.top2_index = r.top2_index;
        out.status = EntropySpecNumericStatus::Ok;
        out.valid = true;
        return out;
    }

#if __cplusplus >= 202002L
    static DraftLogitEntropyMetrics compute_logit_entropy_wave32(
        std::span<const float> logits, double temperature = 1.0) noexcept {
        return compute_logit_entropy_wave32(logits.data(), logits.size(), temperature);
    }
#endif

    static DraftLogitEntropyMetrics compute_logit_entropy_wave32(
        const std::vector<float>& logits, double temperature = 1.0) noexcept {
        return compute_logit_entropy_wave32(logits.data(), logits.size(), temperature);
    }

    void record_verify_outcome(std::uint32_t drafted, std::uint32_t accepted) noexcept {
        if (drafted == 0u) return;
        const std::uint32_t clamped = std::min(accepted, drafted);
        const double step_rate = static_cast<double>(clamped) / static_cast<double>(drafted);

        ++verify_steps_;
        total_drafted_ += drafted;
        total_accepted_ += clamped;
        last_step_acceptance_rate_ = step_rate;
        ema_acceptance_rate_ = clamp_unit_range(
            config_.ema_alpha * step_rate + (1.0 - config_.ema_alpha) * ema_acceptance_rate_,
            0.0, 1.0);
        consecutive_low_accept_steps_ =
            (step_rate < config_.ema_throttle_threshold) ? (consecutive_low_accept_steps_ + 1u) : 0u;
    }

    /// Records acceptance outcome together with measured round verification cost and
    /// partial-residency miss overhead (microseconds). Zero/negative/non-finite costs are ignored.
    void record_verify_outcome_with_cost(std::uint32_t drafted,
                                         std::uint32_t accepted,
                                         double measured_verify_us,
                                         double measured_miss_us = 0.0) noexcept {
        record_verify_outcome(drafted, accepted);
        const double la = config_.latency_ema_alpha;
        const double current_miss_us =
            (std::isfinite(measured_miss_us) && measured_miss_us >= 0.0) ? measured_miss_us : 0.0;
        if (std::isfinite(measured_miss_us) && measured_miss_us >= 0.0) {
            const double next_miss =
                (1.0 - la) * measured_miss_base_us_ + la * current_miss_us;
            if (std::isfinite(next_miss) && next_miss >= 0.0) {
                measured_miss_base_us_ = next_miss;
            }
        }
        if (std::isfinite(measured_verify_us) && measured_verify_us > 0.0) {
            const double extra_nodes = static_cast<double>(drafted);
            const double marginal = extra_nodes *
                                    (config_.verify_node_latency_us + config_.residency_miss_per_node_us);
            const double implied_base =
                std::max(config_.min_step_latency_us, measured_verify_us - marginal - current_miss_us);
            const double next_base =
                (1.0 - la) * measured_verify_base_us_ + la * implied_base;
            if (std::isfinite(next_base) && next_base >= config_.min_step_latency_us) {
                measured_verify_base_us_ = next_base;
            }
        }
    }

    EntropyAdaptiveSpecPlan plan_step(const DraftLogitEntropyMetrics& metrics) const noexcept {
        EntropyAdaptiveSpecPlan plan{};
        plan.metrics = metrics;
        plan.ema_acceptance_rate = ema_acceptance_rate_;
        plan.env_enabled = entropy_spec_depth_enabled() || swift_dyn_spec_depth_enabled();

        const bool metrics_finite =
            std::isfinite(metrics.shannon_entropy) &&
            std::isfinite(metrics.normalized_entropy) &&
            std::isfinite(metrics.top1_prob) &&
            std::isfinite(metrics.top2_prob) &&
            std::isfinite(metrics.top1_top2_margin);
        if (!metrics.valid || !metrics_finite) {
            if (!metrics_finite) {
                plan.metrics.valid = false;
                plan.metrics.shannon_entropy = 0.0;
                plan.metrics.normalized_entropy = 1.0;
                plan.metrics.top1_prob = 0.0;
                plan.metrics.top2_prob = 0.0;
                plan.metrics.top1_top2_margin = 0.0;
            }
            plan.target_depth = config_.min_depth;
            plan.target_beam_width = config_.min_beam_width;
            plan.verify_node_budget = compute_node_budget(plan.target_depth, plan.target_beam_width);
            plan.estimated_step_accept_prob = 0.05;
            plan.expected_accepted_tokens =
                expected_accepted_geometric(plan.estimated_step_accept_prob, plan.target_depth);
            plan.expected_step_latency_us =
                estimate_step_latency_us(plan.target_depth, plan.verify_node_budget);
            plan.expected_tokens_per_us =
                plan.expected_accepted_tokens / plan.expected_step_latency_us;
            plan.regime = EntropySpecRegime::NumericFallback;
            return plan;
        }

        const double entropy_conf = clamp_unit_range(1.0 - metrics.normalized_entropy, 0.0, 1.0);
        const double p_live = clamp_unit_range(
            0.55 * entropy_conf + 0.30 * metrics.top1_prob + 0.15 * metrics.top1_top2_margin,
            0.02, 0.99);
        const double ema_clamped = clamp_unit_range(ema_acceptance_rate_, 0.05, 0.99);
        const double p_base =
            clamp_unit_range(std::pow(p_live, 0.65) * std::pow(ema_clamped, 0.35), 0.02, 0.99);

        double best_score = -1.0;
        std::uint32_t best_depth = config_.min_depth;
        std::uint32_t best_beam = config_.min_beam_width;
        std::uint32_t best_nodes = compute_node_budget(best_depth, best_beam);
        double best_p_eff = p_base;
        double best_expected_accepted = 1.0;
        double best_latency_us = estimate_step_latency_us(best_depth, best_nodes);

        const double safe_top2_prob = clamp_unit_range(metrics.top2_prob, 0.0, 1.0);
        const double per_extra_beam_gain = std::min(safe_top2_prob * 0.70, p_base * 0.35);

        // Precompute p_eff per beam once (eliminates repeated std::log1p and std::pow in inner loop).
        for (std::uint32_t beam = config_.min_beam_width; beam <= config_.max_beam_width; ++beam) {
            const double beam_boost =
                (beam > 1u && per_extra_beam_gain > 0.0)
                    ? (per_extra_beam_gain * std::log1p(static_cast<double>(beam - 1u)))
                    : 0.0;
            const double p_eff = clamp_unit_range(p_base + beam_boost, 0.02, 0.995);
            double exp_acc = 1.0;
            double p_pow = 1.0;
            for (std::uint32_t depth = 1u; depth <= config_.max_depth; ++depth) {
                p_pow *= p_eff;
                exp_acc += p_pow;
                if (depth < config_.min_depth) continue;
                const std::uint64_t raw_nodes =
                    1ull + static_cast<std::uint64_t>(depth) * static_cast<std::uint64_t>(beam);
                if (raw_nodes > static_cast<std::uint64_t>(config_.max_verify_node_budget)) break;
                const std::uint32_t nodes = static_cast<std::uint32_t>(raw_nodes);
                const double lat_us = estimate_step_latency_us(depth, nodes);
                const double score = exp_acc / lat_us;
                if (score > best_score) {
                    best_score = score;
                    best_depth = depth;
                    best_beam = beam;
                    best_nodes = nodes;
                    best_p_eff = p_eff;
                    best_expected_accepted = exp_acc;
                    best_latency_us = lat_us;
                }
            }
        }

        plan.target_depth = best_depth;
        plan.target_beam_width = best_beam;
        plan.verify_node_budget = best_nodes;
        plan.estimated_step_accept_prob = best_p_eff;
        plan.expected_accepted_tokens = best_expected_accepted;
        plan.expected_step_latency_us = best_latency_us;
        plan.expected_tokens_per_us = best_score;

        if (verify_steps_ > 0u && ema_acceptance_rate_ < config_.ema_throttle_threshold) {
            plan.regime = EntropySpecRegime::EmaThrottled;
        } else if (best_depth >= 8u) {
            plan.regime = EntropySpecRegime::LowEntropyExpand;
        } else if (best_depth <= 2u) {
            plan.regime = EntropySpecRegime::HighEntropyShrink;
        } else {
            plan.regime = EntropySpecRegime::BalancedAdaptive;
        }
        return plan;
    }

    /// Stateful plan_step with anti-oscillation hysteresis (relative gain deadband + cooldown).
    EntropyAdaptiveSpecPlan plan_step_hysteresis(const DraftLogitEntropyMetrics& metrics) noexcept {
        EntropyAdaptiveSpecPlan plan = plan_step(metrics);
        if (plan.regime == EntropySpecRegime::NumericFallback) {
            last_hysteresis_depth_ = plan.target_depth;
            steps_since_depth_switch_ = 0u;
            return plan;
        }

        const std::uint32_t prev_d =
            std::clamp(last_hysteresis_depth_, config_.min_depth, config_.max_depth);
        if (plan.target_depth == prev_d) {
            if (steps_since_depth_switch_ < config_.switch_cooldown_steps) ++steps_since_depth_switch_;
            return plan;
        }

        auto fit_beam = [&](std::uint32_t d, std::uint32_t beam) noexcept {
            const std::uint32_t max_b = (config_.max_verify_node_budget - 1u) / std::max<std::uint32_t>(1u, d);
            return std::clamp(beam, config_.min_beam_width, std::max(config_.min_beam_width, max_b));
        };
        const std::uint32_t prev_beam = fit_beam(prev_d, plan.target_beam_width);
        const std::uint32_t prev_nodes = compute_node_budget(prev_d, prev_beam);
        const double prev_acc = expected_accepted_geometric(plan.estimated_step_accept_prob, prev_d);
        const double prev_lat = estimate_step_latency_us(prev_d, prev_nodes);
        const double prev_score = prev_acc / prev_lat;
        const double rel_gain = (prev_score > 0.0 && std::isfinite(prev_score))
                                    ? ((plan.expected_tokens_per_us - prev_score) / prev_score)
                                    : 1.0;

        if (steps_since_depth_switch_ < config_.switch_cooldown_steps ||
            rel_gain < config_.hysteresis_margin) {
            if (steps_since_depth_switch_ < config_.switch_cooldown_steps) ++steps_since_depth_switch_;
            plan.target_depth = prev_d;
            plan.target_beam_width = prev_beam;
            plan.verify_node_budget = prev_nodes;
            plan.expected_accepted_tokens = prev_acc;
            plan.expected_step_latency_us = prev_lat;
            plan.expected_tokens_per_us = prev_score;
        } else {
            // Smooth step by at most +/-1 per transition to prevent thrashing.
            const std::uint32_t next_d =
                (plan.target_depth > prev_d) ? (prev_d + 1u) : (prev_d - 1u);
            last_hysteresis_depth_ = std::clamp(next_d, config_.min_depth, config_.max_depth);
            steps_since_depth_switch_ = 0u;
            ++hysteresis_switches_;
            if (last_hysteresis_depth_ != plan.target_depth) {
                plan.target_depth = last_hysteresis_depth_;
                plan.target_beam_width = fit_beam(plan.target_depth, plan.target_beam_width);
                plan.verify_node_budget =
                    compute_node_budget(plan.target_depth, plan.target_beam_width);
                plan.expected_accepted_tokens =
                    expected_accepted_geometric(plan.estimated_step_accept_prob, plan.target_depth);
                plan.expected_step_latency_us =
                    estimate_step_latency_us(plan.target_depth, plan.verify_node_budget);
                plan.expected_tokens_per_us =
                    plan.expected_accepted_tokens / plan.expected_step_latency_us;
            }
        }
        return plan;
    }

    template <typename FloatT>
    EntropyAdaptiveSpecPlan plan_step(const FloatT* logits, std::size_t vocab_size,
                                      double temperature = 1.0) const noexcept {
        return plan_step(compute_logit_entropy_wave32(logits, vocab_size, temperature));
    }

    EntropyAdaptiveSpecPlan plan_step(const std::vector<float>& logits,
                                      double temperature = 1.0) const noexcept {
        return plan_step(logits.data(), logits.size(), temperature);
    }

    template <typename FloatT>
    EntropyAdaptiveSpecPlan plan_step_gated(const FloatT* logits, std::size_t vocab_size,
                                            double temperature = 1.0) const noexcept {
        const bool enabled = entropy_spec_depth_enabled() || swift_dyn_spec_depth_enabled();
        if (!enabled) {
            EntropyAdaptiveSpecPlan fixed{};
            fixed.target_depth = config_.fixed_fallback_depth;
            fixed.target_beam_width = config_.fixed_fallback_beam_width;
            fixed.verify_node_budget =
                compute_node_budget(fixed.target_depth, fixed.target_beam_width);
            fixed.ema_acceptance_rate = ema_acceptance_rate_;
            fixed.estimated_step_accept_prob = ema_acceptance_rate_;
            fixed.expected_accepted_tokens =
                expected_accepted_geometric(fixed.estimated_step_accept_prob, fixed.target_depth);
            fixed.expected_step_latency_us =
                estimate_step_latency_us(fixed.target_depth, fixed.verify_node_budget);
            fixed.expected_tokens_per_us =
                fixed.expected_accepted_tokens / fixed.expected_step_latency_us;
            fixed.regime = EntropySpecRegime::EnvDisabledFixed;
            return fixed;
        }
        EntropyAdaptiveSpecPlan plan = plan_step(logits, vocab_size, temperature);
        plan.env_enabled = enabled;
        return plan;
    }

    EntropySpecHaltDecision evaluate_early_stop(std::uint32_t current_depth,
                                                double cumulative_prob,
                                                double step_entropy) const noexcept {
        if (!std::isfinite(cumulative_prob) || !std::isfinite(step_entropy) ||
            cumulative_prob < 0.0 || step_entropy < 0.0) {
            return {true, EntropySpecHaltReason::NonFiniteInput};
        }
        if (current_depth >= config_.max_depth) return {true, EntropySpecHaltReason::DepthCapReached};
        if (cumulative_prob < config_.min_cumulative_prob)
            return {true, EntropySpecHaltReason::LowCumulativeProb};
        if (step_entropy > config_.halt_step_entropy_nats)
            return {true, EntropySpecHaltReason::HighStepEntropy};
        if (current_depth >= 2u && cumulative_prob < config_.moderate_cum_prob_threshold &&
            step_entropy > config_.moderate_entropy_nats) {
            return {true, EntropySpecHaltReason::CombinedDecay};
        }
        if (verify_steps_ >= 3u && current_depth >= 2u &&
            ema_acceptance_rate_ < config_.ema_emergency_halt_threshold) {
            return {true, EntropySpecHaltReason::EmaCollapse};
        }
        return {false, EntropySpecHaltReason::Continue};
    }

    bool should_halt_draft_expansion(std::uint32_t current_depth, double cumulative_prob,
                                     double step_entropy) const noexcept {
        return evaluate_early_stop(current_depth, cumulative_prob, step_entropy).should_halt;
    }

    void reset() noexcept {
        verify_steps_ = 0u;
        total_drafted_ = 0u;
        total_accepted_ = 0u;
        ema_acceptance_rate_ = config_.initial_ema_acceptance;
        last_step_acceptance_rate_ = config_.initial_ema_acceptance;
        consecutive_low_accept_steps_ = 0u;
        measured_verify_base_us_ = config_.verify_base_latency_us;
        measured_miss_base_us_ = config_.residency_miss_base_us;
        last_hysteresis_depth_ = config_.fixed_fallback_depth;
        steps_since_depth_switch_ = 0u;
        hysteresis_switches_ = 0u;
    }

    const EntropyAdaptiveSpecConfig& config() const noexcept { return config_; }
    double ema_acceptance_rate() const noexcept { return ema_acceptance_rate_; }
    double measured_verify_base_us() const noexcept { return measured_verify_base_us_; }
    double measured_miss_base_us() const noexcept { return measured_miss_base_us_; }
    std::uint64_t hysteresis_switches() const noexcept { return hysteresis_switches_; }

    EntropyAdaptiveSpecTelemetry telemetry() const noexcept {
        return {verify_steps_, total_drafted_, total_accepted_,
                ema_acceptance_rate_, last_step_acceptance_rate_, consecutive_low_accept_steps_};
    }

private:
    static double clamp_unit_range(double v, double lo, double hi) noexcept {
        return std::clamp(sota_common::sanitize_finite_f64(v, lo), lo, hi);
    }

    static double sanitize_positive(double v, double fallback) noexcept {
        const double f = sota_common::sanitize_finite_f64(v, fallback);
        return (f > 0.0) ? f : fallback;
    }

    static double sanitize_nonneg(double v, double fallback) noexcept {
        const double f = sota_common::sanitize_finite_f64(v, fallback);
        return (f >= 0.0) ? f : fallback;
    }

    static EntropyAdaptiveSpecConfig sanitize_config(EntropyAdaptiveSpecConfig cfg) noexcept {
        cfg.min_depth = std::clamp(cfg.min_depth, kEntropySpecMinDepth, kEntropySpecMaxDepth);
        cfg.max_depth = std::clamp(cfg.max_depth, cfg.min_depth, kEntropySpecMaxDepth);
        cfg.min_beam_width =
            std::clamp(cfg.min_beam_width, kEntropySpecMinBeamWidth, kEntropySpecMaxBeamWidth);
        cfg.max_beam_width =
            std::clamp(cfg.max_beam_width, cfg.min_beam_width, kEntropySpecMaxBeamWidth);
        const std::uint32_t budget_floor =
            std::max<std::uint32_t>(2u, 1u + cfg.min_depth * cfg.min_beam_width);
        cfg.max_verify_node_budget =
            std::clamp(cfg.max_verify_node_budget, budget_floor, kEntropySpecMaxVerifyNodeBudget);
        cfg.fixed_fallback_depth =
            std::clamp(cfg.fixed_fallback_depth, cfg.min_depth, cfg.max_depth);
        cfg.fixed_fallback_beam_width =
            std::clamp(cfg.fixed_fallback_beam_width, cfg.min_beam_width, cfg.max_beam_width);
        if (1u + cfg.fixed_fallback_depth * cfg.fixed_fallback_beam_width >
            cfg.max_verify_node_budget) {
            const std::uint32_t max_fb_depth =
                (cfg.max_verify_node_budget - 1u) / cfg.fixed_fallback_beam_width;
            if (max_fb_depth >= cfg.min_depth) {
                cfg.fixed_fallback_depth = max_fb_depth;
            } else {
                cfg.fixed_fallback_depth = cfg.min_depth;
                cfg.fixed_fallback_beam_width = cfg.min_beam_width;
            }
        }

        cfg.ema_alpha = clamp_unit_range(cfg.ema_alpha, 0.01, 1.0);
        cfg.initial_ema_acceptance = clamp_unit_range(cfg.initial_ema_acceptance, 0.05, 0.99);
        cfg.ema_throttle_threshold = clamp_unit_range(cfg.ema_throttle_threshold, 0.05, 0.95);
        cfg.ema_emergency_halt_threshold =
            clamp_unit_range(cfg.ema_emergency_halt_threshold, 0.01, cfg.ema_throttle_threshold);
        cfg.verify_base_latency_us = sanitize_positive(cfg.verify_base_latency_us, 850.0);
        cfg.draft_step_latency_us = sanitize_positive(cfg.draft_step_latency_us, 45.0);
        cfg.verify_node_latency_us = sanitize_positive(cfg.verify_node_latency_us, 12.0);
        cfg.residency_miss_base_us = sanitize_nonneg(cfg.residency_miss_base_us, 0.0);
        cfg.residency_miss_per_node_us = sanitize_nonneg(cfg.residency_miss_per_node_us, 0.0);
        cfg.latency_ema_alpha = clamp_unit_range(cfg.latency_ema_alpha, 0.01, 1.0);
        cfg.min_step_latency_us = sanitize_positive(cfg.min_step_latency_us, 1.0);
        cfg.hysteresis_margin = clamp_unit_range(cfg.hysteresis_margin, 0.0, 0.50);
        cfg.switch_cooldown_steps = std::min<std::uint32_t>(cfg.switch_cooldown_steps, 64u);
        cfg.min_cumulative_prob = clamp_unit_range(cfg.min_cumulative_prob, 1e-6, 0.99);
        cfg.halt_step_entropy_nats = sanitize_positive(cfg.halt_step_entropy_nats, 3.0);
        cfg.moderate_cum_prob_threshold =
            clamp_unit_range(cfg.moderate_cum_prob_threshold, cfg.min_cumulative_prob, 0.99);
        cfg.moderate_entropy_nats = sanitize_positive(cfg.moderate_entropy_nats, 1.8);
        return cfg;
    }

    std::uint32_t compute_node_budget(std::uint32_t depth, std::uint32_t beam_width) const noexcept {
        const std::uint64_t raw =
            1ull + static_cast<std::uint64_t>(depth) * static_cast<std::uint64_t>(beam_width);
        return static_cast<std::uint32_t>(
            std::min<std::uint64_t>(raw, config_.max_verify_node_budget));
    }

    static double expected_accepted_geometric(double p, std::uint32_t depth) noexcept {
        const double pc = clamp_unit_range(p, 0.0, 1.0);
        double acc = 1.0;
        double term = 1.0;
        for (std::uint32_t i = 0u; i < depth; ++i) {
            term *= pc;
            acc += term;
        }
        return acc;
    }

    double estimate_step_latency_us(std::uint32_t depth, std::uint32_t nodes) const noexcept {
        const double extra_nodes = (nodes > 1u) ? static_cast<double>(nodes - 1u) : 0.0;
        const double total =
            measured_verify_base_us_ +
            measured_miss_base_us_ +
            static_cast<double>(depth) * config_.draft_step_latency_us +
            extra_nodes * (config_.verify_node_latency_us + config_.residency_miss_per_node_us);
        if (!std::isfinite(total)) {
            return std::max(config_.min_step_latency_us, config_.verify_base_latency_us);
        }
        if (total < config_.min_step_latency_us) {
            return config_.min_step_latency_us;
        }
        return total;
    }

    EntropyAdaptiveSpecConfig config_{};
    double ema_acceptance_rate_ = 0.85;
    double last_step_acceptance_rate_ = 0.85;
    std::uint64_t verify_steps_ = 0u;
    std::uint64_t total_drafted_ = 0u;
    std::uint64_t total_accepted_ = 0u;
    std::uint32_t consecutive_low_accept_steps_ = 0u;
    double measured_verify_base_us_ = 850.0;
    double measured_miss_base_us_ = 0.0;
    std::uint32_t last_hysteresis_depth_ = 4u;
    std::uint32_t steps_since_depth_switch_ = 0u;
    std::uint64_t hysteresis_switches_ = 0u;
};

}  // namespace strata::core
