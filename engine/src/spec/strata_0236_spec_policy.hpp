// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 pengin0503 and the strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Strata 0.2.36 speculative decoding policy ported to strata-RX7800XT (Track E):
//   - ConfidenceCalibrator8Bin: 8-bin online empirical acceptance-rate calibrator
//   - RenewalRewardDraftGate: renewal-reward draft/verify depth gating with spent draft time
//   - should_skip_spec_rollback: skip redundant KV/state rollback on full-accept rounds
//   - spec_allow_cpu_experts: adaptive CPU-expert speculative policy with STRATA_SPEC_CPU=0|1 override
//
// Upstream references (Niko1221/Strata):
//   - Commit 3f5560e1cfdced571d88902453067c1e22a56c13
//     ("ncx: unlock full-MTP depth 1-6, fused cluster wide_step, K=12288 dp4a, and adaptive CPU-expert spec2")
//   - Commit 2fd1fd7abfdd047864030018f3bdba99c589da91
//     ("ncx/hip: VRAM reclaim + pp-pool 4096, MTP hipGraphs, skip full-accept rollback, serve telemetry, and direct-pin option")
//
// Destination: engine/src/spec/strata_0236_spec_policy.hpp
// Locked constraints: zero edits to engine/include/strata/; header-only C++20.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace strata::spec {

/// 8-bin online empirical acceptance-rate calibrator mapping draft confidence [0, 1]
/// to a Beta-smoothed calibrated acceptance probability p_hat.
/// Mirrors `Spec2::mp` / `prob_bin` / `mp_prior` from Strata 0.2.36 `ncx_spec2.inc`.
class ConfidenceCalibrator8Bin {
public:
    static constexpr int kNumBins = 8;
    static constexpr int kDepthGroups = 2;  // 0 = depth 0 (trunk hidden), 1 = depth >= 1 (chained MTP hidden)
    static constexpr double kDefaultPriorStrength = 8.0;
    static constexpr double kDefaultDecay = 0.98;

    static constexpr std::array<float, kNumBins - 1> kEdges = {
        0.25f, 0.45f, 0.65f, 0.78f, 0.88f, 0.94f, 0.975f,
    };

    struct Bin {
        double acc = 0.0;
        double dr = 0.0;
    };

    ConfidenceCalibrator8Bin() noexcept = default;

    explicit ConfidenceCalibrator8Bin(double prior_strength, double decay = kDefaultDecay) noexcept
        : prior_strength_(std::isfinite(prior_strength) && prior_strength > 0.0
                              ? prior_strength : kDefaultPriorStrength),
          decay_(std::isfinite(decay) ? std::clamp(decay, 0.0, 1.0) : kDefaultDecay) {}

    /// Map a raw draft confidence probability p in [0, 1] to bin index in [0, 7].
    /// NaN and values below 0.25 map safely to bin 0; values >= 0.975 map to bin 7.
    static constexpr int bin_index(float p) noexcept {
        int b = 0;
        while (b < kNumBins - 1 && p >= kEdges[static_cast<std::size_t>(b)]) {
            ++b;
        }
        return b;
    }

    static constexpr std::array<std::array<double, kNumBins>, kDepthGroups> kPriors = {{
        {0.16, 0.36, 0.56, 0.72, 0.84, 0.91, 0.96, 0.985},  // depth 0 (trunk hidden)
        {0.12, 0.32, 0.52, 0.68, 0.80, 0.89, 0.94, 0.975},  // depth >= 1 (chained MTP hidden)
    }};

    /// Prior acceptance probability for depth group (0 = trunk hidden, >=1 = chained) and bin [0, 7].
    static constexpr double prior(int depth, int bin) noexcept {
        const std::size_t dg = (depth <= 0) ? 0u : 1u;
        const std::size_t bi = static_cast<std::size_t>(std::clamp(bin, 0, kNumBins - 1));
        return kPriors[dg][bi];
    }

    /// Calibrated acceptance probability for an explicit depth and bin index.
    double calibrated_bin(int depth, int bin) const noexcept {
        const std::size_t dg = (depth <= 0) ? 0u : 1u;
        const std::size_t bi = static_cast<std::size_t>(std::clamp(bin, 0, kNumBins - 1));
        const Bin& slot = bins_[dg][bi];
        return (slot.acc + prior(depth, bin) * prior_strength_) / (slot.dr + prior_strength_);
    }

    /// Calibrated acceptance probability p_hat for depth and raw draft confidence p.
    double calibrate(int depth, float p) const noexcept {
        return calibrated_bin(depth, bin_index(p));
    }

    /// Maximum calibrated acceptance probability across all chained-depth bins.
    double best_chain_prob() const noexcept {
        double hi = 0.0;
        for (int b = 0; b < kNumBins; ++b) {
            hi = std::max(hi, calibrated_bin(1, b));
        }
        return hi;
    }

    /// Online EMA update for an observed draft token at (depth, bin).
    void update(int depth, int bin, bool accepted) noexcept {
        const std::size_t dg = (depth <= 0) ? 0u : 1u;
        const std::size_t bi = static_cast<std::size_t>(std::clamp(bin, 0, kNumBins - 1));
        Bin& slot = bins_[dg][bi];
        slot.acc = decay_ * slot.acc + (accepted ? 1.0 : 0.0);
        slot.dr = decay_ * slot.dr + 1.0;
    }

    /// Online EMA update using raw draft confidence p.
    void update_prob(int depth, float p, bool accepted) noexcept {
        update(depth, bin_index(p), accepted);
    }

    /// Reset all empirical bin counts back to pure priors.
    void reset() noexcept {
        for (auto& group : bins_) {
            for (auto& slot : group) {
                slot = Bin{};
            }
        }
    }

    const Bin& bin(int depth, int b) const noexcept {
        const std::size_t dg = (depth <= 0) ? 0u : 1u;
        const std::size_t bi = static_cast<std::size_t>(std::clamp(b, 0, kNumBins - 1));
        return bins_[dg][bi];
    }

    double prior_strength() const noexcept { return prior_strength_; }
    double decay() const noexcept { return decay_; }

private:
    double prior_strength_ = kDefaultPriorStrength;
    double decay_ = kDefaultDecay;
    std::array<std::array<Bin, kNumBins>, kDepthGroups> bins_{};
};

/// Renewal-reward draft/verify gating policy for speculative depth extension d -> d + 1.
/// Mirrors the exact renewal-reward check in Strata 0.2.36 `ncx_spec2.inc` (`mtp_chain`):
///   r_cur  = E_cur / (verify_cur_ms + spent_draft_ms)
///   r_next = (E_cur + survival_cur * p_hat_next) / (verify_next_ms + spent_draft_ms + step_draft_ms)
/// Continues when marginal expected tokens/ms improves (r_next > r_cur), or when probing
/// an unmeasured window size with strong survival probability.
class RenewalRewardDraftGate {
public:
    struct Decision {
        bool continue_drafting = false;
        bool probing_unmeasured = false;
        double rate_current = 0.0;
        double rate_next = 0.0;
    };

    static constexpr double kDefaultProbeSurvivalMin = 0.45;
    static constexpr double kDefaultStepDraftMs = 0.20;

    explicit RenewalRewardDraftGate(double probe_survival_min = kDefaultProbeSurvivalMin,
                                    double step_draft_ms = kDefaultStepDraftMs) noexcept
        : probe_survival_min_(std::isfinite(probe_survival_min)
                                  ? std::clamp(probe_survival_min, 0.0, 1.0)
                                  : kDefaultProbeSurvivalMin),
          step_draft_ms_(std::isfinite(step_draft_ms) && step_draft_ms >= 0.0 ? step_draft_ms : 0.0) {}

    /// Renewal-reward throughput rate: expected emitted tokens per ms including spent draft time.
    static constexpr double throughput_rate(double expected_tokens,
                                            double verify_ms,
                                            double spent_draft_ms) noexcept {
        const double denom = verify_ms + spent_draft_ms;
        if (!(denom > 0.0) || !(expected_tokens >= 0.0)) return 0.0;
        return expected_tokens / denom;
    }

    /// Evaluate whether extending from depth d to d + 1 improves expected tokens/ms.
    static constexpr Decision evaluate(double expected_tokens_cur,
                                       double survival_cur,
                                       double p_hat_next,
                                       double spent_draft_ms,
                                       double step_draft_ms,
                                       double verify_cur_ms,
                                       double verify_next_ms,
                                       bool next_size_fresh = true,
                                       double probe_survival_min = kDefaultProbeSurvivalMin) noexcept {
        Decision out{};
        const double safe_spent = (std::isfinite(spent_draft_ms) && spent_draft_ms > 0.0) ? spent_draft_ms : 0.0;
        const double safe_step = (std::isfinite(step_draft_ms) && step_draft_ms > 0.0) ? step_draft_ms : 0.0;
        const double safe_surv = (std::isfinite(survival_cur) && survival_cur > 0.0) ? survival_cur : 0.0;
        const double safe_p = std::isfinite(p_hat_next) ? std::clamp(p_hat_next, 0.0, 1.0) : 0.0;

        out.rate_current = throughput_rate(expected_tokens_cur, verify_cur_ms, safe_spent);
        out.rate_next = throughput_rate(expected_tokens_cur + safe_surv * safe_p,
                                        verify_next_ms,
                                        safe_spent + safe_step);
        out.probing_unmeasured = (!next_size_fresh) && (safe_surv >= probe_survival_min);
        out.continue_drafting = (out.rate_next > out.rate_current) || out.probing_unmeasured;
        return out;
    }

    /// Instance convenience check using configured probe threshold and step draft time.
    bool should_continue(double expected_tokens_cur,
                         double survival_cur,
                         double p_hat_next,
                         double spent_draft_ms,
                         double verify_cur_ms,
                         double verify_next_ms,
                         bool next_size_fresh = true) const noexcept {
        return evaluate(expected_tokens_cur,
                        survival_cur,
                        p_hat_next,
                        spent_draft_ms,
                        step_draft_ms_,
                        verify_cur_ms,
                        verify_next_ms,
                        next_size_fresh,
                        probe_survival_min_)
            .continue_drafting;
    }

    /// Select k in [0, min(n_drafts, max_depth)] maximizing E_k / (verify_ms_by_k[k - 1] + spent_draft_ms).
    /// Returns 0 if no draft depth produces a positive rate.
    static int select_best_depth(const double* calibrated_probs,
                                 int n_drafts,
                                 const double* verify_ms_by_k,
                                 double spent_draft_ms,
                                 int max_depth,
                                 double* best_rate_out = nullptr) noexcept {
        if (calibrated_probs == nullptr || verify_ms_by_k == nullptr || n_drafts <= 0 || max_depth <= 0) {
            if (best_rate_out != nullptr) *best_rate_out = 0.0;
            return 0;
        }
        const int limit = std::min(n_drafts, max_depth);
        const double safe_spent = (std::isfinite(spent_draft_ms) && spent_draft_ms > 0.0) ? spent_draft_ms : 0.0;
        double e_tokens = 1.0;
        double survival = 1.0;
        double best_rate = 0.0;
        int best_k = 0;

        for (int k = 1; k <= limit; ++k) {
            const double raw_q = calibrated_probs[k - 1];
            const double qk = std::isfinite(raw_q) ? std::clamp(raw_q, 0.0, 1.0) : 0.0;
            survival *= qk;
            e_tokens += survival;
            const double r = throughput_rate(e_tokens, verify_ms_by_k[k - 1], safe_spent);
            if (r > best_rate) {
                best_rate = r;
                best_k = k;
            }
        }
        if (best_rate_out != nullptr) *best_rate_out = best_rate;
        return best_k;
    }

    void update_step_ms(double observed_step_ms) noexcept {
        if (std::isfinite(observed_step_ms) && observed_step_ms >= 0.0) {
            step_draft_ms_ = 0.8 * step_draft_ms_ + 0.2 * observed_step_ms;
        }
    }

    double probe_survival_min() const noexcept { return probe_survival_min_; }
    double step_draft_ms() const noexcept { return step_draft_ms_; }

private:
    double probe_survival_min_ = kDefaultProbeSurvivalMin;
    double step_draft_ms_ = kDefaultStepDraftMs;
};

/// Skip redundant KV / recurrent-state rollback when every proposed draft token was accepted.
/// Ported from Strata 0.2.36 commit 2fd1fd7a (`if (K > 0 && n_acc < K) nc_rollback_copy(...)`).
inline constexpr bool should_skip_spec_rollback(uint32_t accepted_draft_tokens,
                                                uint32_t proposed_draft_tokens) noexcept {
    return accepted_draft_tokens == proposed_draft_tokens;
}

/// Read STRATA_SPEC_CPU environment override:
///   - returns 0 for "0"
///   - returns 1 for "1"
///   - returns -1 when unset or not explicitly 0/1
inline int spec_cpu_env_override() noexcept {
    static const int cached = []() noexcept {
        const char* v = std::getenv("STRATA_SPEC_CPU");
        if (v == nullptr || v[0] == '\0' || v[1] != '\0') return -1;
        if (v[0] == '0') return 0;
        if (v[0] == '1') return 1;
        return -1;
    }();
    return cached;
}

/// Strata 0.2.36 adaptive CPU-expert speculative policy (`spec_allow_cpu_experts`).
/// - Explicit `env_override == 0` always returns `false` (STRATA_SPEC_CPU=0).
/// - Explicit `env_override == 1` always returns `true`  (STRATA_SPEC_CPU=1).
/// - Otherwise (heuristic): requires active CPU expert pool and partial GPU expert
///   coverage strictly below full-resident threshold (< 0.85) so calibrated concurrent
///   CPU miss compute stays active on 14-16 GB tight-VRAM pools while guarding invalid
///   or fully-resident configurations.
inline constexpr bool spec_allow_cpu_experts(float gpu_expert_coverage,
                                             bool cpu_experts_active,
                                             int env_override = -1) noexcept {
    if (env_override == 0) return false;
    if (env_override == 1) return true;
    if (!cpu_experts_active) return false;
    // Reject NaN and negative coverage safely; enable on partial-coverage pool cards (0 < cov < 0.85).
    constexpr float kMaxCoverageForCpuSpec = 0.85f;
    return (gpu_expert_coverage > 0.0f) && (gpu_expert_coverage < kMaxCoverageForCpuSpec);
}

}  // namespace strata::spec
