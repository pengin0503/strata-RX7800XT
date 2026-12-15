// include/strata/spec/controller.hpp - plan v0.3 P6 + RX7800XT Arch Redesign:
// which drafter, and how many draft tokens, this step.
//
// Each step the controller maximizes  E[tokens committed] / T(step)  over the choices
//     none (k = 0) | suffix lookup with k <= its proposal | MTP with k <= K_MAX
// using running estimates of per-position acceptance and a cost model of a (k+1)-token verify pass. It keeps
// k = 0 unless the best choice beats plain decoding by `min_gain` (plan: 5%).
//
// Acceptance: for MTP, position i's conditional acceptance p_i (EMA). For lookup, one conditional acceptance per
// match-length bucket (a long match is far more reliable than a trigram), also an EMA. `observe` updates them
// from how many drafted tokens the verify pass accepted.
//
// Cost: T(n tokens) = dense(n) + experts(n) + sync + draft. The defaults are the 23 Sep measurements:
// dense ratio per token count from native MMVQ (bench/results/2026-09-23-mmvq-multi), distinct experts per window
// from the routing trace (2026-09-23-spec-economics), extra-token CPU cost 0.2-0.35 (2026-09-23-cpu-expert-multi).
// Replace them with in-engine measurements through `CostModel`.
//
// Arch Redesign (Priority S): `SpecDepthCostController` provides a throughput-optimal dynamic speculative depth
// controller (`STRATA_SPEC_ADAPTIVE_COST`, default ON via lock-free `std::atomic` + `std::strtol`) that tracks
// EWMA `accepted_tokens`, `round_ms`, MTP top-1 confidence, and suffix hit confidence, selecting `k in [1, max_spec]`
// that maximizes `E[accepted(k)] / E[round_ms(k)]` with hysteresis to prevent oscillation.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace strata::spec {

inline constexpr int K_MAX = 8;

/// Lock-free atomic override for `STRATA_SPEC_ADAPTIVE_COST` (-1 = read env / default ON, 0 = OFF, 1 = ON).
inline std::atomic<int>& spec_adaptive_cost_override_atomic() noexcept {
    static std::atomic<int> state{-1};
    return state;
}

inline void set_spec_adaptive_cost_override(int mode) noexcept {
    spec_adaptive_cost_override_atomic().store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

/// Dynamic toggle for `SpecDepthCostController` (`STRATA_SPEC_ADAPTIVE_COST`, default ON).
/// Evaluated lock-free via `std::atomic` + `std::strtol` (never `static const ... std::getenv` or `std::atoi`).
inline bool spec_adaptive_cost_enabled() noexcept {
    const int ov = spec_adaptive_cost_override_atomic().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const char* v = std::getenv("STRATA_SPEC_ADAPTIVE_COST");
    if (v == nullptr || *v == '\0') return true;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v) return true;
    return parsed != 0;
}

/// Throughput-optimal dynamic speculative depth controller.
/// Tracks EWMA `accepted_tokens`, `round_ms`, MTP top-1 confidence, and suffix hit confidence,
/// choosing `k in [1, max_spec]` to maximize `E[accepted(k)] / E[round_ms(k)]` with hysteresis.
/// Only selects draft depth `k`; target verifier distribution and rejection sampling remain exact (Delta-KLD = 0.0).
class SpecDepthCostController {
public:
    static constexpr int kMaxSpec = K_MAX;

    struct Config {
        int max_spec = 4;
        double ewma_alpha = 0.20;
        double hysteresis_margin = 0.03;   ///< minimum relative tok/ms gain to switch depth
        int cooldown_rounds = 2;           ///< minimum rounds between consecutive depth changes
        int min_streak = 2;                ///< consecutive rounds preferring same direction before switching
        double base_round_ms = 8.0;        ///< baseline verify + sync round time (ms)
        double per_draft_ms = 1.6;         ///< marginal cost per speculative draft token (ms)
        double mtp_conf_weight = 0.25;     ///< blend weight for EWMA MTP top-1 confidence
        double suffix_conf_weight = 0.20;  ///< blend weight for EWMA suffix hit confidence
    };

    struct Observation {
        int proposed_k = 1;
        int accepted_tokens = 0;           ///< accepted draft tokens in [0, proposed_k]
        double round_ms = 0.0;             ///< measured round wall-clock ms (> 0 when valid)
        double mtp_top1_conf = -1.0;       ///< MTP top-1 probability in [0, 1], or < 0 if unavailable
        double suffix_hit_conf = -1.0;     ///< suffix match confidence in [0, 1], or < 0 if unavailable
    };

    struct Decision {
        int k = 1;
        double expected_accepted = 1.0;
        double expected_round_ms = 9.6;
        double tok_per_ms = 0.0;
        bool switched = false;
    };

    SpecDepthCostController() noexcept : cfg_(Config{}) {
        reset(std::clamp(cfg_.max_spec, 1, kMaxSpec));
    }

    explicit SpecDepthCostController(const Config& cfg) noexcept : cfg_(sanitize_config(cfg)) {
        reset(std::clamp(cfg_.max_spec, 1, kMaxSpec));
    }

    void reset(int initial_k = 1) noexcept {
        const int cap = std::clamp(cfg_.max_spec, 1, kMaxSpec);
        current_k_ = std::clamp(initial_k, 1, cap);
        ewma_accepted_ = 0.0;
        ewma_accept_rate_ = 0.65;
        ewma_round_ms_ = cfg_.base_round_ms + cfg_.per_draft_ms * static_cast<double>(current_k_);
        ewma_mtp_conf_ = 0.65;
        ewma_suffix_conf_ = 0.0;
        has_mtp_conf_ = false;
        has_suffix_conf_ = false;
        depth_ms_.fill(0.0);
        depth_n_.fill(0);
        rounds_ = 0;
        cooldown_ = 0;
        pending_dir_ = 0;
        pending_streak_ = 0;
    }

    void observe(const Observation& obs) noexcept {
        const int k_prop = std::clamp(obs.proposed_k, 1, kMaxSpec);
        const int acc = std::clamp(obs.accepted_tokens, 0, k_prop);
        const double inst_rate = static_cast<double>(acc) / static_cast<double>(k_prop);
        const double a = cfg_.ewma_alpha;

        if (rounds_ == 0) {
            ewma_accepted_ = static_cast<double>(acc);
            ewma_accept_rate_ = inst_rate;
        } else {
            ewma_accepted_ = (1.0 - a) * ewma_accepted_ + a * static_cast<double>(acc);
            ewma_accept_rate_ = (1.0 - a) * ewma_accept_rate_ + a * inst_rate;
        }

        if (std::isfinite(obs.round_ms) && obs.round_ms > 1e-4) {
            if (rounds_ == 0 || !has_any_depth_ms()) {
                ewma_round_ms_ = obs.round_ms;
            } else {
                ewma_round_ms_ = (1.0 - a) * ewma_round_ms_ + a * obs.round_ms;
            }
            auto& dms = depth_ms_[static_cast<size_t>(k_prop)];
            auto& dn = depth_n_[static_cast<size_t>(k_prop)];
            dms = (dn == 0) ? obs.round_ms : ((1.0 - a) * dms + a * obs.round_ms);
            if (dn < 1000000) ++dn;
        }

        if (std::isfinite(obs.mtp_top1_conf) && obs.mtp_top1_conf >= 0.0) {
            const double c = std::clamp(obs.mtp_top1_conf, 0.0, 1.0);
            ewma_mtp_conf_ = has_mtp_conf_ ? ((1.0 - a) * ewma_mtp_conf_ + a * c) : c;
            has_mtp_conf_ = true;
        }

        if (std::isfinite(obs.suffix_hit_conf) && obs.suffix_hit_conf >= 0.0) {
            const double c = std::clamp(obs.suffix_hit_conf, 0.0, 1.0);
            ewma_suffix_conf_ = has_suffix_conf_ ? ((1.0 - a) * ewma_suffix_conf_ + a * c) : c;
            has_suffix_conf_ = true;
        }

        if (rounds_ < 1000000000) ++rounds_;
        if (cooldown_ > 0) --cooldown_;
    }

    double effective_accept_prob() const noexcept {
        double p = std::clamp(ewma_accept_rate_, 0.0, 1.0);
        if (has_mtp_conf_) {
            const double wm = cfg_.mtp_conf_weight;
            p = (1.0 - wm) * p + wm * std::clamp(ewma_mtp_conf_, 0.0, 1.0);
        }
        if (has_suffix_conf_) {
            const double ws = cfg_.suffix_conf_weight;
            p = (1.0 - ws) * p + ws * std::clamp(ewma_suffix_conf_, 0.0, 1.0);
        }
        return std::clamp(p, 0.0, 0.995);
    }

    double expected_accepted(int k) const noexcept {
        const int kc = std::clamp(k, 1, kMaxSpec);
        const double p = effective_accept_prob();
        double e = 1.0;
        double run = 1.0;
        for (int i = 0; i < kc; ++i) {
            run *= p;
            e += run;
        }
        return std::isfinite(e) ? e : 1.0;
    }

    double expected_round_ms(int k) const noexcept {
        const int kc = std::clamp(k, 1, kMaxSpec);
        double prev = 0.0;
        const double min_step = std::max(1e-3, 0.05 * cfg_.per_draft_ms);
        for (int i = 1; i <= kc; ++i) {
            double ms = raw_depth_ms(i);
            if (!std::isfinite(ms) || ms <= 1e-4) ms = prior_ms(i);
            if (i > 1 && ms < prev + min_step) ms = prev + min_step;
            prev = ms;
        }
        return prev;
    }

    /// Pure evaluation of the throughput-maximizing depth in `[1, max_spec]` without mutating hysteresis state.
    Decision evaluate(int max_spec) const noexcept {
        const int cap = std::clamp(max_spec, 1, kMaxSpec);
        Decision best{};
        best.k = 1;
        best.expected_accepted = expected_accepted(1);
        best.expected_round_ms = expected_round_ms(1);
        best.tok_per_ms = best.expected_accepted / best.expected_round_ms;
        for (int k = 2; k <= cap; ++k) {
            const double e = expected_accepted(k);
            const double t = expected_round_ms(k);
            const double tps = e / t;
            if (std::isfinite(tps) && tps > best.tok_per_ms) {
                best.k = k;
                best.expected_accepted = e;
                best.expected_round_ms = t;
                best.tok_per_ms = tps;
            }
        }
        return best;
    }

    /// Select depth `k in [1, max_spec]` maximizing `E[accepted(k)] / E[round_ms(k)]` with hysteresis.
    Decision choose_depth(int max_spec) noexcept {
        const int cap = std::clamp(max_spec, 1, kMaxSpec);
        if (!spec_adaptive_cost_enabled()) {
            const double e = expected_accepted(cap);
            const double t = expected_round_ms(cap);
            current_k_ = cap;
            return Decision{cap, e, t, e / t, false};
        }

        current_k_ = std::clamp(current_k_, 1, cap);
        const Decision best = evaluate(cap);
        const double cur_e = expected_accepted(current_k_);
        const double cur_t = expected_round_ms(current_k_);
        const double cur_tps = cur_e / cur_t;

        if (best.k == current_k_ || best.tok_per_ms < cur_tps * (1.0 + cfg_.hysteresis_margin)) {
            pending_dir_ = 0;
            pending_streak_ = 0;
            return Decision{current_k_, cur_e, cur_t, cur_tps, false};
        }

        const int dir = (best.k > current_k_) ? 1 : -1;
        if (dir == pending_dir_) {
            ++pending_streak_;
        } else {
            pending_dir_ = dir;
            pending_streak_ = 1;
        }

        if (cooldown_ == 0 && pending_streak_ >= cfg_.min_streak) {
            current_k_ = std::clamp(current_k_ + dir, 1, cap);
            cooldown_ = cfg_.cooldown_rounds;
            pending_dir_ = 0;
            pending_streak_ = 0;
            const double ne = expected_accepted(current_k_);
            const double nt = expected_round_ms(current_k_);
            return Decision{current_k_, ne, nt, ne / nt, true};
        }

        return Decision{current_k_, cur_e, cur_t, cur_tps, false};
    }

    int choose_k(int max_spec) noexcept {
        if (max_spec <= 0) return 0;
        return choose_depth(max_spec).k;
    }

    int current_k() const noexcept { return current_k_; }
    double ewma_accepted() const noexcept { return ewma_accepted_; }
    double ewma_accept_rate() const noexcept { return ewma_accept_rate_; }
    double ewma_round_ms() const noexcept { return ewma_round_ms_; }
    double ewma_mtp_conf() const noexcept { return ewma_mtp_conf_; }
    double ewma_suffix_conf() const noexcept { return ewma_suffix_conf_; }
    int64_t rounds_observed() const noexcept { return rounds_; }
    const Config& config() const noexcept { return cfg_; }

private:
    static Config sanitize_config(Config c) noexcept {
        c.max_spec = std::clamp(c.max_spec, 1, kMaxSpec);
        c.ewma_alpha = (std::isfinite(c.ewma_alpha) && c.ewma_alpha > 0.0) ? std::clamp(c.ewma_alpha, 0.01, 1.0) : 0.20;
        c.hysteresis_margin = (std::isfinite(c.hysteresis_margin) && c.hysteresis_margin >= 0.0)
                                  ? std::clamp(c.hysteresis_margin, 0.0, 0.5)
                                  : 0.03;
        c.cooldown_rounds = std::clamp(c.cooldown_rounds, 0, 16);
        c.min_streak = std::clamp(c.min_streak, 1, 16);
        c.base_round_ms = (std::isfinite(c.base_round_ms) && c.base_round_ms > 0.1) ? c.base_round_ms : 8.0;
        c.per_draft_ms = (std::isfinite(c.per_draft_ms) && c.per_draft_ms > 0.05) ? c.per_draft_ms : 1.6;
        c.mtp_conf_weight = std::isfinite(c.mtp_conf_weight) ? std::clamp(c.mtp_conf_weight, 0.0, 0.5) : 0.25;
        c.suffix_conf_weight = std::isfinite(c.suffix_conf_weight) ? std::clamp(c.suffix_conf_weight, 0.0, 0.5) : 0.20;
        return c;
    }

    double prior_ms(int k) const noexcept {
        return cfg_.base_round_ms + cfg_.per_draft_ms * static_cast<double>(k);
    }

    bool has_any_depth_ms() const noexcept {
        for (int k = 1; k <= kMaxSpec; ++k) {
            if (depth_n_[static_cast<size_t>(k)] > 0) return true;
        }
        return false;
    }

    double raw_depth_ms(int k) const noexcept {
        if (depth_n_[static_cast<size_t>(k)] > 0) return depth_ms_[static_cast<size_t>(k)];
        int nearest = 0;
        int best_dist = kMaxSpec + 1;
        for (int j = 1; j <= kMaxSpec; ++j) {
            if (depth_n_[static_cast<size_t>(j)] > 0) {
                const int d = std::abs(j - k);
                if (d < best_dist) {
                    best_dist = d;
                    nearest = j;
                }
            }
        }
        if (nearest > 0) {
            const double scale = depth_ms_[static_cast<size_t>(nearest)] / prior_ms(nearest);
            if (std::isfinite(scale) && scale > 0.0) return prior_ms(k) * scale;
        }
        return prior_ms(k);
    }

    Config cfg_{};
    int current_k_ = 1;
    double ewma_accepted_ = 0.0;
    double ewma_accept_rate_ = 0.65;
    double ewma_round_ms_ = 9.6;
    double ewma_mtp_conf_ = 0.65;
    double ewma_suffix_conf_ = 0.0;
    bool has_mtp_conf_ = false;
    bool has_suffix_conf_ = false;
    std::array<double, kMaxSpec + 1> depth_ms_{};
    std::array<int, kMaxSpec + 1> depth_n_{};
    int64_t rounds_ = 0;
    int cooldown_ = 0;
    int pending_dir_ = 0;
    int pending_streak_ = 0;
};

struct CostModel {
    double dense_ms = 11.0;                                  // one-token dense pass (plan P3 target)
    std::array<double, K_MAX + 1> dense_ratio{1.0, 1.05, 1.3, 1.45, 1.85, 2.2, 2.6, 3.0, 3.3};   // by n = k+1 (index n-1)
    double cpu_all_miss_ms = 15.8;                           // 480 experts on the CPU
    double hit_rate = 0.55;                                  // share of distinct experts served from VRAM
    std::array<double, K_MAX + 1> distinct_ratio{1.0, 1.70, 2.31, 2.88, 3.40, 3.89, 4.35, 4.80, 5.2};  // U(n)/U(1)
    double extra_use_cost = 0.25;                            // each extra token on an expert, fraction of a read
    double sync_ms = 2.4;
    double mtp_draft_ms = 1.2;                               // per MTP draft token
    double lookup_draft_ms = 0.01;

    /// Step time for verifying n = k + 1 tokens, plus drafting k tokens with the given source.
    double step_ms(int k, bool mtp) const;
};

enum class Source { None, Lookup, Mtp };

struct Choice {
    Source source = Source::None;
    int k = 0;
    double expected_tokens = 1.0;
    double tokens_per_ms = 0.0;
};

class Controller {
public:
    explicit Controller(CostModel cost = {}, double min_gain = 0.05, double ema = 0.05);

    /// `lookup_available` tokens the suffix drafter can propose now, from a match of `lookup_match` tokens.
    Choice choose(int lookup_available, int lookup_match, bool mtp_ready) const;

    /// After verification: `accepted` of the `k` drafted tokens matched (a prefix).
    void observe(const Choice& c, int accepted, int lookup_match);

    /// Cost-aware dynamic depth selection backed by `SpecDepthCostController` (`STRATA_SPEC_ADAPTIVE_COST`, default ON).
    SpecDepthCostController::Decision choose_adaptive_depth(int max_spec) noexcept {
        return depth_ctrl_.choose_depth(max_spec);
    }
    void observe_adaptive_depth(const SpecDepthCostController::Observation& obs) noexcept {
        depth_ctrl_.observe(obs);
    }
    SpecDepthCostController& depth_controller() noexcept { return depth_ctrl_; }
    const SpecDepthCostController& depth_controller() const noexcept { return depth_ctrl_; }

    double mtp_accept(int position) const { return mtp_p_[position]; }     // position 0 = first draft token
    double lookup_accept(int match) const { return lookup_q_[bucket(match)]; }
    const CostModel& cost() const { return cost_; }

private:
    static int bucket(int match) { return match >= 16 ? 3 : match >= 8 ? 2 : match >= 5 ? 1 : 0; }
    static double expected(const double* p, int k, bool conditional_same);

    CostModel cost_;
    double min_gain_, ema_;
    std::array<double, K_MAX> mtp_p_{};
    std::array<double, 4> lookup_q_{};
    SpecDepthCostController depth_ctrl_{};
};

}  // namespace strata::spec
