#ifndef STRATA_SPEC_DFLASH2_BLOCK_DRAFT_PLANNER_HPP
#define STRATA_SPEC_DFLASH2_BLOCK_DRAFT_PLANNER_HPP

// =============================================================================
// Strata Engine - Wave O Package O1 + PR19 Lane 06 Hardening
// DFlash-2 Parallel Block-Diffusion Speculative Decoding Planner
// with Automatic EAGLE-3 / Vanilla Fallback, EWMA Adaptive Depth Throttling,
// MTP Cum-Window Edge-Case Scheduler, & Exact Rejection Sampling Verifier
//
// Target Repo Path: engine/include/strata/spec/dflash2_block_draft_planner.hpp
// Target Hardware : Single stock-clocked AMD Radeon RX 7800 XT (gfx1101)
//                   16 GB VRAM / Safe HIP Cap 14848 MiB, 64 MiB MALL,
//                   624 GB/s GDDR6 (no OC) + Ryzen 7 9700X (Windows 11)
// Opt-in Gates    : STRATA_DFLASH2_BLOCK_DRAFT="1" (default OFF, Delta-KLD = 0)
//                   STRATA_SPEC_EWMA_THROTTLE="1"  (default OFF, Delta-KLD = 0)
// =============================================================================

#include "strata/common/rdna3_wave32_primitives.hpp"
#include "strata/common/rx7800xt_env_guard.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace strata::spec {

// Hardware & drafter footprint constants for stock RX 7800 XT (gfx1101)
inline constexpr double kRx7800XtTotalVramMiB = 16384.0;
inline constexpr double kRx7800XtSafeHipCapMiB = static_cast<double>(strata::common::kWin11WddmVramCapMiB);
#ifndef STRATA_SPEC_K_RX7800XT_MALL_MIB_DEFINED
#define STRATA_SPEC_K_RX7800XT_MALL_MIB_DEFINED
inline constexpr double kRx7800XtMallMiB = static_cast<double>(strata::common::Gfx1101HardwareSpec::kMallBytes / (1024ULL * 1024ULL));
#endif
inline constexpr double kRx7800XtBandwidthGBs = strata::common::Gfx1101HardwareSpec::kGddr6PeakBandwidthGBs;

inline constexpr double kDFlash2DrafterQ4KMiB = 680.0;
inline constexpr double kDFlash2ScratchMiB = 48.0;
inline constexpr double kEagle3FallbackQ4KMMiB = 780.0;
inline constexpr double kEagle3ScratchMiB = 40.0;

inline constexpr const char* kDFlash2EnvVar = "STRATA_DFLASH2_BLOCK_DRAFT";
inline constexpr const char* kSpecEwmaThrottleEnvVar = "STRATA_SPEC_EWMA_THROTTLE";

enum class TargetModelFamily {
    Qwen4_27B_Dense_Gold_IQ3M,
    Qwen4_27B_Dense_Silver_IQ3S,
    Qwen4_35B_A3B_MoE_Gold_PR18,
    Qwen4_35B_A3B_MoE_Silver_PR18,
    Custom
};

enum class SpecDraftMode {
    Disabled,
    DFlash2ParallelBlock,
    Eagle3SequentialFallback
};

struct TargetModelProfile {
    TargetModelFamily family = TargetModelFamily::Qwen4_27B_Dense_Gold_IQ3M;
    const char* name = "Qwen4-27B-Dense-Gold-IQ3_M";
    double base_weights_mib = 12100.0;
    double kv_and_runtime_mib = 1650.0;
    double baseline_tok_per_sec = 32.5;
    double target_verify_overhead = 1.12;   // Parallel verification cost vs 1-tok decode
    double dflash2_pass_ratio = 0.16;       // Single parallel block-diffusion pass / target 1-tok
    double eagle3_step_ratio = 0.085;       // Single sequential EAGLE-3 step / target 1-tok
    double dflash2_expected_accepted = 4.55;// Expected accepted tokens/step in [4.2, 4.8]
    double eagle3_expected_accepted = 3.10; // Expected accepted tokens/step for EAGLE-3
    int dflash2_n_max = 7;                  // Block size 8 => 7 draft tokens + 1 anchor
    int eagle3_n_max = 5;                   // Sequential autoregressive draft depth

    double base_vram_mib() const noexcept {
        const double w = (std::isfinite(base_weights_mib) && base_weights_mib > 0.0) ? base_weights_mib : 0.0;
        const double kv = (std::isfinite(kv_and_runtime_mib) && kv_and_runtime_mib > 0.0) ? kv_and_runtime_mib : 0.0;
        return w + kv;
    }
};

inline TargetModelProfile make_target_profile(TargetModelFamily family) noexcept {
    TargetModelProfile p{};
    p.family = family;
    switch (family) {
        case TargetModelFamily::Qwen4_27B_Dense_Gold_IQ3M:
            p.name = "Qwen4-27B-Dense-Gold-IQ3_M (Wave L2 100% VRAM)";
            p.base_weights_mib = 12100.0;
            p.kv_and_runtime_mib = 1650.0; // Total 13750 MiB, headroom 1098 MiB
            p.baseline_tok_per_sec = 32.5;
            p.target_verify_overhead = 1.12;
            p.dflash2_pass_ratio = 0.16;
            p.eagle3_step_ratio = 0.085;
            p.dflash2_expected_accepted = 4.55;
            p.eagle3_expected_accepted = 3.10;
            p.dflash2_n_max = 7;
            p.eagle3_n_max = 5;
            break;
        case TargetModelFamily::Qwen4_27B_Dense_Silver_IQ3S:
            p.name = "Qwen4-27B-Dense-Silver-IQ3_S (Wave L2 100% VRAM)";
            p.base_weights_mib = 11150.0;
            p.kv_and_runtime_mib = 1650.0; // Total 12800 MiB, headroom 2048 MiB
            p.baseline_tok_per_sec = 35.8;
            p.target_verify_overhead = 1.11;
            p.dflash2_pass_ratio = 0.16;
            p.eagle3_step_ratio = 0.085;
            p.dflash2_expected_accepted = 4.45;
            p.eagle3_expected_accepted = 3.05;
            p.dflash2_n_max = 7;
            p.eagle3_n_max = 5;
            break;
        case TargetModelFamily::Qwen4_35B_A3B_MoE_Gold_PR18:
            p.name = "Qwen4-35B-A3B-MoE-Gold (PR#16+PR#18)";
            p.base_weights_mib = 12450.0;
            p.kv_and_runtime_mib = 1150.0; // Total 13600 MiB, headroom 1248 MiB
            p.baseline_tok_per_sec = 92.0;
            p.target_verify_overhead = 1.24; // MoE routing expands slightly with verify width
            p.dflash2_pass_ratio = 0.24;
            p.eagle3_step_ratio = 0.12;
            p.dflash2_expected_accepted = 4.40;
            p.eagle3_expected_accepted = 2.95;
            p.dflash2_n_max = 7;
            p.eagle3_n_max = 5;
            break;
        case TargetModelFamily::Qwen4_35B_A3B_MoE_Silver_PR18:
            p.name = "Qwen4-35B-A3B-MoE-Silver (PR#16+PR#18)";
            p.base_weights_mib = 11850.0;
            p.kv_and_runtime_mib = 1150.0; // Total 13000 MiB, headroom 1848 MiB
            p.baseline_tok_per_sec = 104.0;
            p.target_verify_overhead = 1.22;
            p.dflash2_pass_ratio = 0.24;
            p.eagle3_step_ratio = 0.12;
            p.dflash2_expected_accepted = 4.35;
            p.eagle3_expected_accepted = 2.90;
            p.dflash2_n_max = 7;
            p.eagle3_n_max = 5;
            break;
        case TargetModelFamily::Custom:
        default:
            p.name = "Custom";
            break;
    }
    return p;
}

struct DFlash2PlannerRequest {
    TargetModelProfile target{};
    double safe_hip_cap_mib = kRx7800XtSafeHipCapMiB;
    double dflash2_drafter_mib = kDFlash2DrafterQ4KMiB;
    double dflash2_scratch_mib = kDFlash2ScratchMiB;
    double eagle3_drafter_mib = kEagle3FallbackQ4KMMiB;
    double eagle3_scratch_mib = kEagle3ScratchMiB;
    bool dflash2_checkpoint_available = true;
    bool allow_eagle3_fallback = true;
    double vram_headroom_margin_mib = 0.0;  // Optional extra safety reserve inside safe_hip_cap_mib
};

struct DFlash2Plan {
    bool env_enabled = false;
    bool active = false;
    bool vram_fit = false;
    SpecDraftMode mode = SpecDraftMode::Disabled;

    double safe_hip_cap_mib = kRx7800XtSafeHipCapMiB;
    double base_vram_mib = 0.0;
    double drafter_vram_mib = 0.0;
    double peak_vram_mib = 0.0;
    double remaining_headroom_mib = 0.0;

    int draft_n_max = 0;
    int draft_forward_passes_per_step = 0; // 1 for DFlash-2 parallel block; n_max for EAGLE-3
    double expected_accepted_tokens = 1.0;
    double projected_speedup = 1.0;
    double sequential_eagle3_speedup = 1.0;
    double baseline_tok_per_sec = 0.0;
    double projected_tok_per_sec = 0.0;

    // Guaranteed 0.0 via exact rejection sampling (or when disabled)
    double delta_kld = 0.0;
    std::string reason;
};

// Strictly opt-in: ONLY exact string "1" enables; unset / "0" / any other value => OFF.
inline bool is_dflash2_env_enabled(const char* env_value_override = nullptr) noexcept {
    return strata::common::is_exact_one(env_value_override ? env_value_override : strata::common::default_env_lookup(kDFlash2EnvVar));
}

inline bool is_spec_ewma_throttle_enabled(const char* env_value_override = nullptr) noexcept {
    return strata::common::is_exact_one(env_value_override ? env_value_override : strata::common::default_env_lookup(kSpecEwmaThrottleEnvVar));
}

inline double compute_spec_speedup(double expected_accepted,
                                   double draft_cost_ratio,
                                   double verify_overhead) noexcept {
    if (!std::isfinite(expected_accepted) || !std::isfinite(draft_cost_ratio) || !std::isfinite(verify_overhead)) {
        return 1.0;
    }
    const double step_cost = (std::max)(0.0, draft_cost_ratio) + (std::max)(0.0, verify_overhead);
    if (step_cost <= 0.0) {
        return 1.0;
    }
    const double sp = expected_accepted / step_cost;
    return std::isfinite(sp) ? (std::max)(1.0, sp) : 1.0;
}

inline DFlash2Plan plan_dflash2_spec_decode(const DFlash2PlannerRequest& req,
                                            const char* env_value_override = nullptr) {
    DFlash2Plan plan{};
    const double safe_cap = (std::isfinite(req.safe_hip_cap_mib) && req.safe_hip_cap_mib > 0.0)
                                ? req.safe_hip_cap_mib
                                : kRx7800XtSafeHipCapMiB;
    const double margin = (std::isfinite(req.vram_headroom_margin_mib) && req.vram_headroom_margin_mib > 0.0)
                              ? req.vram_headroom_margin_mib
                              : 0.0;
    const double effective_cap = (std::max)(0.0, safe_cap - margin);

    plan.safe_hip_cap_mib = safe_cap;
    plan.base_vram_mib = req.target.base_vram_mib();
    plan.peak_vram_mib = plan.base_vram_mib;
    plan.remaining_headroom_mib = safe_cap - plan.peak_vram_mib;
    plan.baseline_tok_per_sec = (std::isfinite(req.target.baseline_tok_per_sec) && req.target.baseline_tok_per_sec > 0.0)
                                    ? req.target.baseline_tok_per_sec
                                    : 0.0;
    plan.projected_tok_per_sec = plan.baseline_tok_per_sec;
    plan.delta_kld = 0.0;

    // Reference sequential EAGLE-3 speedup for comparison
    const int eagle3_n = (std::max)(0, req.target.eagle3_n_max);
    const int dflash2_n = (std::max)(0, req.target.dflash2_n_max);
    const double eagle3_seq_cost =
        static_cast<double>(eagle3_n) * (std::max)(0.0, req.target.eagle3_step_ratio);
    plan.sequential_eagle3_speedup = compute_spec_speedup(
        req.target.eagle3_expected_accepted, eagle3_seq_cost, req.target.target_verify_overhead);

    plan.env_enabled = is_dflash2_env_enabled(env_value_override);
    if (!plan.env_enabled) {
        plan.active = false;
        plan.vram_fit = (plan.base_vram_mib <= effective_cap);
        plan.mode = SpecDraftMode::Disabled;
        plan.reason = "Disabled by default (set STRATA_DFLASH2_BLOCK_DRAFT=1 to opt in)";
        return plan;
    }

    const double dflash2_total_add =
        (std::max)(0.0, std::isfinite(req.dflash2_drafter_mib) ? req.dflash2_drafter_mib : 0.0) +
        (std::max)(0.0, std::isfinite(req.dflash2_scratch_mib) ? req.dflash2_scratch_mib : 0.0);
    const double eagle3_total_add =
        (std::max)(0.0, std::isfinite(req.eagle3_drafter_mib) ? req.eagle3_drafter_mib : 0.0) +
        (std::max)(0.0, std::isfinite(req.eagle3_scratch_mib) ? req.eagle3_scratch_mib : 0.0);

    // 1. Primary path: DFlash-2 single-pass parallel block-diffusion drafter
    if (req.dflash2_checkpoint_available && dflash2_n > 0 &&
        std::isfinite(dflash2_total_add) &&
        std::isfinite(plan.base_vram_mib + dflash2_total_add) &&
        (plan.base_vram_mib + dflash2_total_add) <= effective_cap) {
        plan.active = true;
        plan.vram_fit = true;
        plan.mode = SpecDraftMode::DFlash2ParallelBlock;
        plan.drafter_vram_mib = dflash2_total_add;
        plan.peak_vram_mib = plan.base_vram_mib + dflash2_total_add;
        plan.remaining_headroom_mib = safe_cap - plan.peak_vram_mib;
        plan.draft_n_max = dflash2_n;
        plan.draft_forward_passes_per_step = 1; // Single parallel block-diffusion pass
        plan.expected_accepted_tokens = req.target.dflash2_expected_accepted;
        plan.projected_speedup = compute_spec_speedup(
            req.target.dflash2_expected_accepted,
            req.target.dflash2_pass_ratio,
            req.target.target_verify_overhead);
        plan.projected_tok_per_sec = plan.baseline_tok_per_sec * plan.projected_speedup;
        plan.delta_kld = 0.0;
        plan.reason = "DFlash-2 parallel block draft active within RX 7800 XT Safe HIP Cap";
        return plan;
    }

    // 2. Automatic fallback: EAGLE-3 sequential drafter (~0.75 GiB Q4_K_M / Q8_0)
    if (req.allow_eagle3_fallback && eagle3_n > 0 &&
        std::isfinite(eagle3_total_add) &&
        std::isfinite(plan.base_vram_mib + eagle3_total_add) &&
        (plan.base_vram_mib + eagle3_total_add) <= effective_cap) {
        plan.active = true;
        plan.vram_fit = true;
        plan.mode = SpecDraftMode::Eagle3SequentialFallback;
        plan.drafter_vram_mib = eagle3_total_add;
        plan.peak_vram_mib = plan.base_vram_mib + eagle3_total_add;
        plan.remaining_headroom_mib = safe_cap - plan.peak_vram_mib;
        plan.draft_n_max = eagle3_n;
        plan.draft_forward_passes_per_step = eagle3_n;
        plan.expected_accepted_tokens = req.target.eagle3_expected_accepted;
        plan.projected_speedup = plan.sequential_eagle3_speedup;
        plan.projected_tok_per_sec = plan.baseline_tok_per_sec * plan.projected_speedup;
        plan.delta_kld = 0.0;
        plan.reason = req.dflash2_checkpoint_available
                          ? "Fallback to EAGLE-3 drafter within Safe HIP Cap"
                          : "DFlash-2 checkpoint unavailable; automatic EAGLE-3 fallback active";
        return plan;
    }

    // 3. Safe cap protection: never exceed 14848 MiB (vanilla lossless fallback)
    plan.active = false;
    plan.vram_fit = false;
    plan.mode = SpecDraftMode::Disabled;
    plan.drafter_vram_mib = 0.0;
    plan.peak_vram_mib = plan.base_vram_mib;
    plan.remaining_headroom_mib = safe_cap - plan.peak_vram_mib;
    plan.draft_n_max = 0;
    plan.draft_forward_passes_per_step = 0;
    plan.expected_accepted_tokens = 1.0;
    plan.projected_speedup = 1.0;
    plan.projected_tok_per_sec = plan.baseline_tok_per_sec;
    plan.delta_kld = 0.0;
    plan.reason = "Insufficient VRAM headroom inside RX 7800 XT 14848 MiB Safe HIP Cap; vanilla fallback";
    return plan;
}

// =============================================================================
// Opt-in EWMA Adaptive Draft Depth Controller (STRATA_SPEC_EWMA_THROTTLE=1)
// Prevents negative-speedup thrashing on hard prompts via asymmetric EWMA
// decay + hysteresis cooldown while maintaining lossless Delta-KLD == 0.0.
// =============================================================================

struct AdaptiveDepthConfig {
    int n_max = 7;
    double initial_alpha = 0.78;
    double ema_up = 0.12;              // Smooth recovery on easy spans
    double ema_down = 0.30;            // Fast throttle on hard prompts to stop thrashing
    double min_speedup_gain = 1.04;    // Require >= +4% projected speedup over vanilla
    double draft_pass_ratio = 0.16;    // Fixed pass overhead for parallel DFlash-2 (or per-tok for seq)
    double verify_base_overhead = 1.03;// Base verify overhead at k=1
    double verify_per_tok_slope = 0.015;
    int widen_cooldown_steps = 3;      // Hysteresis: steps of sustained gain before widening
    bool parallel_block_draft = true;  // true = DFlash-2 1-pass; false = sequential EAGLE-3/MTP
};

class AdaptiveDraftDepthController {
public:
    explicit AdaptiveDraftDepthController(AdaptiveDepthConfig cfg = {},
                                          const char* env_override = nullptr) noexcept
        : cfg_(cfg),
          enabled_(is_spec_ewma_throttle_enabled(env_override)),
          ewma_alpha_(std::clamp(std::isfinite(cfg.initial_alpha) ? cfg.initial_alpha : 0.78, 0.0, 1.0)),
          current_depth_((std::max)(0, cfg.n_max)) {
        cfg_.n_max = (std::max)(0, cfg_.n_max);
        cfg_.ema_up = std::clamp(std::isfinite(cfg_.ema_up) ? cfg_.ema_up : 0.12, 0.01, 1.0);
        cfg_.ema_down = std::clamp(std::isfinite(cfg_.ema_down) ? cfg_.ema_down : 0.30, 0.01, 1.0);
        cfg_.min_speedup_gain = (std::isfinite(cfg_.min_speedup_gain) && cfg_.min_speedup_gain >= 1.0)
                                    ? cfg_.min_speedup_gain
                                    : 1.04;
        cfg_.draft_pass_ratio = (std::isfinite(cfg_.draft_pass_ratio) && cfg_.draft_pass_ratio >= 0.0)
                                    ? cfg_.draft_pass_ratio
                                    : 0.16;
        cfg_.verify_base_overhead = (std::isfinite(cfg_.verify_base_overhead) && cfg_.verify_base_overhead >= 1.0)
                                        ? cfg_.verify_base_overhead
                                        : 1.03;
        cfg_.verify_per_tok_slope = (std::isfinite(cfg_.verify_per_tok_slope) && cfg_.verify_per_tok_slope >= 0.0)
                                        ? cfg_.verify_per_tok_slope
                                        : 0.015;
        cfg_.widen_cooldown_steps = (std::max)(0, cfg_.widen_cooldown_steps);
        if (enabled_) {
            current_depth_ = select_optimal_depth(ewma_alpha_);
        }
    }

    bool enabled() const noexcept { return enabled_; }
    double ewma_alpha() const noexcept { return ewma_alpha_; }
    int recommended_depth() const noexcept { return enabled_ ? current_depth_ : cfg_.n_max; }
    double delta_kld() const noexcept { return 0.0; }  // Depth choice never alters exact rejection sampling

    // Observe one verify step. If EOS was hit mid-block at 0-based `eos_pos` (< proposed),
    // only the prefix up to `eos_pos + 1` is scored so EOS never artificially depresses EWMA.
    void observe_step(int proposed, int accepted, bool eos_hit = false, int eos_pos = -1) noexcept {
        if (!enabled_ || cfg_.n_max <= 0) {
            return;
        }
        int eff_proposed = std::clamp(proposed, 0, cfg_.n_max);
        if (eos_hit && eos_pos >= 0 && eos_pos < eff_proposed) {
            eff_proposed = eos_pos + 1;
        }
        if (eff_proposed <= 0) {
            // Vanilla step (k == 0): slowly probe back toward k=1 after cooldown so we don't lock out forever
            ++vanilla_probe_steps_;
            const int64_t probe_thresh = (std::max<int64_t>)(4, static_cast<int64_t>(cfg_.widen_cooldown_steps) * 2);
            if (static_cast<int64_t>(vanilla_probe_steps_) >= probe_thresh) {
                vanilla_probe_steps_ = 0;
                ewma_alpha_ = (std::min)(0.55, ewma_alpha_ + 0.10);
                current_depth_ = (std::min)(1, cfg_.n_max);
            }
            return;
        }
        vanilla_probe_steps_ = 0;
        const int eff_accepted = std::clamp(accepted, 0, eff_proposed);
        const double step_rate = static_cast<double>(eff_accepted) / static_cast<double>(eff_proposed);
        const double eta = (step_rate < ewma_alpha_) ? cfg_.ema_down : cfg_.ema_up;
        ewma_alpha_ = std::clamp(ewma_alpha_ + eta * (step_rate - ewma_alpha_), 0.0, 1.0);

        const int target_k = select_optimal_depth(ewma_alpha_);
        if (target_k < current_depth_) {
            // Immediate downward throttle to stop negative-speedup thrashing
            current_depth_ = target_k;
            widen_streak_ = 0;
        } else if (target_k > current_depth_) {
            // Hysteresis before widening to avoid oscillation on spiky prompts
            ++widen_streak_;
            if (widen_streak_ >= cfg_.widen_cooldown_steps) {
                current_depth_ = (std::min)(current_depth_ + 1, target_k);
                widen_streak_ = 0;
            }
        } else {
            widen_streak_ = 0;
        }
    }

    double expected_tokens_for_depth(int k, double alpha) const noexcept {
        const int ke = std::clamp(k, 0, cfg_.n_max);
        const double a = std::clamp(std::isfinite(alpha) ? alpha : 0.0, 0.0, 1.0);
        double e = 1.0;
        double run = 1.0;
        for (int i = 0; i < ke; ++i) {
            run *= a;
            e += run;
        }
        return e;
    }

    double projected_speedup_for_depth(int k, double alpha) const noexcept {
        if (k <= 0) {
            return 1.0;
        }
        const double e = expected_tokens_for_depth(k, alpha);
        const double draft_cost = cfg_.parallel_block_draft
                                      ? (std::max)(0.0, cfg_.draft_pass_ratio)
                                      : static_cast<double>(k) * (std::max)(0.0, cfg_.draft_pass_ratio);
        const double verify_cost = (std::max)(1.0, cfg_.verify_base_overhead +
                                                     static_cast<double>(k - 1) * (std::max)(0.0, cfg_.verify_per_tok_slope));
        return e / (std::max)(1e-6, draft_cost + verify_cost);
    }

private:
    int select_optimal_depth(double alpha) const noexcept {
        int best_k = 0;
        double best_speedup = 1.0;
        for (int k = 1; k <= cfg_.n_max; ++k) {
            const double sp = projected_speedup_for_depth(k, alpha);
            if (sp > best_speedup) {
                best_speedup = sp;
                best_k = k;
            }
        }
        return (best_speedup >= cfg_.min_speedup_gain) ? best_k : 0;
    }

    AdaptiveDepthConfig cfg_{};
    bool enabled_ = false;
    double ewma_alpha_ = 0.78;
    int current_depth_ = 0;
    int widen_streak_ = 0;
    int64_t vanilla_probe_steps_ = 0;
};

// =============================================================================
// MTP Cumulative-Window Edge-Case Scheduler (Pure C++17, Win11 Portable)
// Hardens zero/max draft tokens, context limit clamping, and EOS mid-block.
// =============================================================================

struct MtpCumWindowPlan {
    int max_steps = 0;          // Clamped to [0, min(max_t - 1, max_drafts, max_cells - (pos + accepted))]
    int emitted_drafts = 0;     // Drafts kept before EOS (inclusive of EOS if hit mid-block)
    bool eos_truncated = false; // True when EOS occurred before max_steps
    int eos_index = -1;         // 0-based index of EOS inside emitted drafts, or -1
};

inline MtpCumWindowPlan plan_mtp_cum_window(int max_t,
                                            int max_drafts,
                                            int64_t pos,
                                            int accepted_row,
                                            int64_t max_cells,
                                            const std::vector<int32_t>& draft_tokens,
                                            int32_t eos_token = -1) noexcept {
    MtpCumWindowPlan out{};
    if (max_t < 1 || max_drafts <= 0 || pos < 0 || accepted_row < 0 || max_cells <= 0) {
        return out;
    }
    if (pos >= max_cells) {
        return out;
    }
    const int64_t room = (max_cells - pos) - static_cast<int64_t>(accepted_row);
    const int64_t lim = (std::min<int64_t>)(
        static_cast<int64_t>((std::min)(max_t - 1, max_drafts)),
        room);
    out.max_steps = static_cast<int>((std::max<int64_t>)(0, lim));
    if (out.max_steps == 0 || draft_tokens.empty()) {
        return out;
    }
    const int avail = static_cast<int>((std::min<std::size_t>)(
        static_cast<std::size_t>(out.max_steps), draft_tokens.size()));
    for (int i = 0; i < avail; ++i) {
        out.emitted_drafts = i + 1;
        if (eos_token >= 0 && draft_tokens[static_cast<std::size_t>(i)] == eos_token) {
            out.eos_truncated = true;
            out.eos_index = i;
            break;
        }
    }
    return out;
}

// =============================================================================
// Deterministic Exact Rejection Sampling Verifier Simulation
// Proves lossless output distribution (exact analytical Delta-KLD == 0.0)
// and simulates multi-token block acceptance & speedup.
// =============================================================================

struct RejectionSamplingResult {
    double exact_analytical_delta_kld = 0.0; // KL(p || p_out) where p_out is exact rejection marginal
    double max_marginal_abs_diff = 0.0;      // max_x |p_out(x) - p(x)|
    double empirical_tv_distance = 0.0;      // 0.5 * sum_x |p_emp(x) - p(x)|
    double mean_accepted_tokens_per_step = 0.0; // Includes guaranteed bonus/resampled token
    double mean_draft_accept_rate = 0.0;
    double simulated_speedup = 1.0;
    uint64_t total_steps = 0;
    uint64_t total_emitted_tokens = 0;
};

// Computes exact output marginal p_out(x) of Leviathan/Chen rejection sampling:
//   p_out(x) = q(x) * min(1, p(x)/q(x)) + (1 - alpha) * max(0, p(x) - q(x)) / Z
// where alpha = sum_y min(p(y), q(y)) and Z = sum_y max(0, p(y) - q(y)) = 1 - alpha.
// Analytically p_out(x) == p(x) identically => Delta-KLD == 0.0.
namespace detail {

inline double finite_pos_or_zero(double x) noexcept {
    return (std::isfinite(x) && x > 0.0) ? x : 0.0;
}

inline void verify_exact_rejection_marginal_span(const double* p,
                                                 const double* q,
                                                 std::size_t vocab,
                                                 double& out_delta_kld,
                                                 double& out_max_abs_diff) noexcept {
    out_delta_kld = 0.0;
    out_max_abs_diff = 0.0;
    if (p == nullptr || q == nullptr || vocab == 0) {
        return;
    }
    double p_sum = 0.0;
    double q_sum = 0.0;
    for (std::size_t i = 0; i < vocab; ++i) {
        p_sum += finite_pos_or_zero(p[i]);
        q_sum += finite_pos_or_zero(q[i]);
    }
    if (p_sum <= 0.0 || q_sum <= 0.0 || !std::isfinite(p_sum) || !std::isfinite(q_sum)) {
        return;
    }
    const double inv_p = 1.0 / p_sum;
    const double inv_q = 1.0 / q_sum;
    if (!std::isfinite(inv_p) || !std::isfinite(inv_q)) {
        return;
    }

    double alpha = 0.0;
    double z_residual = 0.0;
    for (std::size_t i = 0; i < vocab; ++i) {
        const double pi = finite_pos_or_zero(p[i]) * inv_p;
        const double qi = finite_pos_or_zero(q[i]) * inv_q;
        alpha += (std::min)(pi, qi);
        z_residual += (std::max)(0.0, pi - qi);
    }

    const double inv_z = (z_residual > 0.0) ? ((1.0 - alpha) / z_residual) : 0.0;
    if (!std::isfinite(inv_z)) {
        return;
    }
    double kld = 0.0;
    double max_diff = 0.0;
    for (std::size_t i = 0; i < vocab; ++i) {
        const double pi = finite_pos_or_zero(p[i]) * inv_p;
        const double qi = finite_pos_or_zero(q[i]) * inv_q;
        const double accept_prob = (qi > 0.0) ? (std::min)(1.0, pi / qi) : 0.0;
        const double p_accept = qi * accept_prob;
        const double p_resample = (std::max)(0.0, pi - qi) * inv_z;
        const double p_out = p_accept + p_resample;

        const double diff = std::abs(p_out - pi);
        if (!std::isfinite(diff)) return;
        max_diff = (std::max)(max_diff, diff);
        if (pi > 0.0 && p_out > 0.0) {
            const double term = pi * std::log(pi / p_out);
            if (!std::isfinite(term)) return;
            kld += term;
        }
    }
    if (!std::isfinite(kld)) return;

    // Clamp tiny floating-point rounding below 1e-14 to exact 0.0
    out_delta_kld = (std::abs(kld) < 1e-14) ? 0.0 : (std::max)(0.0, kld);
    out_max_abs_diff = max_diff;
}

}  // namespace detail

inline void verify_exact_rejection_marginal(const std::vector<double>& p,
                                            const std::vector<double>& q,
                                            double& out_delta_kld,
                                            double& out_max_abs_diff) {
    out_delta_kld = 0.0;
    out_max_abs_diff = 0.0;
    if (p.empty() || p.size() != q.size()) {
        return;
    }
    detail::verify_exact_rejection_marginal_span(
        p.data(), q.data(), p.size(), out_delta_kld, out_max_abs_diff);
}

inline RejectionSamplingResult run_exact_rejection_sampling_sim(
    int n_max = 7,
    uint64_t num_steps = 4000,
    double target_draft_overlap = 0.80, // Yields ~4.4-4.6 accepted tokens/step for n_max=7
    double draft_pass_ratio = 0.16,
    double verify_overhead = 1.12,
    uint64_t seed = 20261206ULL) {
    RejectionSamplingResult res{};
    res.total_steps = num_steps;
    const int n_eff = (std::max)(0, n_max);

    // Construct a realistic peaked target distribution p over vocab size V=16
    constexpr std::size_t kVocab = 16;
    std::array<double, kVocab> p{};
    double p_sum = 0.0;
    for (std::size_t i = 0; i < kVocab; ++i) {
        p[i] = std::exp(-0.45 * static_cast<double>(i));
        p_sum += p[i];
    }
    for (double& x : p) {
        x /= p_sum;
    }

    // Construct draft distribution q with controlled overlap (1 - TV(p, q) ~= target_draft_overlap)
    // Mixing p with a shifted distribution keeps exact support and realistic acceptance probability.
    const double mix = std::clamp(std::isfinite(target_draft_overlap) ? target_draft_overlap : 0.80, 0.1, 0.99);
    std::array<double, kVocab> q{};
    double q_sum = 0.0;
    for (std::size_t i = 0; i < kVocab; ++i) {
        q[i] = mix * p[i] + (1.0 - mix) * p[(i + 5) % kVocab];
        q_sum += q[i];
    }
    for (double& x : q) {
        x /= q_sum;
    }

    // 1. Exact analytical proof: p_out == p => Delta-KLD == 0.0
    detail::verify_exact_rejection_marginal_span(
        p.data(), q.data(), kVocab, res.exact_analytical_delta_kld, res.max_marginal_abs_diff);

    if (num_steps == 0) {
        res.mean_accepted_tokens_per_step = 1.0;
        res.simulated_speedup = 1.0;
        return res;
    }

    // Precompute residual distribution norm(max(0, p - q))
    std::array<double, kVocab> residual{};
    double z_res = 0.0;
    for (std::size_t i = 0; i < kVocab; ++i) {
        residual[i] = (std::max)(0.0, p[i] - q[i]);
        z_res += residual[i];
    }
    if (z_res > 0.0) {
        for (double& r : residual) {
            r /= z_res;
        }
    } else {
        residual = p;
    }

    // 2. Deterministic Monte Carlo block verification simulation
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::discrete_distribution<std::size_t> dist_p(p.begin(), p.end());
    std::discrete_distribution<std::size_t> dist_q(q.begin(), q.end());
    std::discrete_distribution<std::size_t> dist_res(residual.begin(), residual.end());

    std::array<uint64_t, kVocab> emp_counts{};
    uint64_t total_draft_proposed = 0;
    uint64_t total_draft_accepted = 0;
    uint64_t total_emitted = 0;

    for (uint64_t step = 0; step < num_steps; ++step) {
        int accepted_in_block = 0;
        bool rejected = false;

        for (int pos = 0; pos < n_eff; ++pos) {
            const std::size_t draft_tok = dist_q(rng);
            ++total_draft_proposed;

            const double ratio = (q[draft_tok] > 0.0) ? (p[draft_tok] / q[draft_tok]) : 0.0;
            const double accept_prob = (std::min)(1.0, ratio);
            if (u01(rng) < accept_prob) {
                ++accepted_in_block;
                ++total_draft_accepted;
                ++emp_counts[draft_tok];
            } else {
                // Exact rejection resampling from norm(max(0, p - q))
                const std::size_t resampled_tok = dist_res(rng);
                ++emp_counts[resampled_tok];
                rejected = true;
                break;
            }
        }

        if (!rejected) {
            // All n_eff draft tokens accepted (or n_eff == 0 vanilla) => draw 1 bonus token from p
            const std::size_t bonus_tok = dist_p(rng);
            ++emp_counts[bonus_tok];
        }

        // Every verify step emits (accepted_in_block + 1) lossless tokens
        total_emitted += static_cast<uint64_t>(accepted_in_block) + 1ULL;
    }

    res.total_emitted_tokens = total_emitted;
    res.mean_accepted_tokens_per_step =
        static_cast<double>(total_emitted) / static_cast<double>(num_steps);
    res.mean_draft_accept_rate =
        (total_draft_proposed > 0)
            ? static_cast<double>(total_draft_accepted) / static_cast<double>(total_draft_proposed)
            : 0.0;

    // Empirical total variation distance against exact target p
    double tv = 0.0;
    for (std::size_t i = 0; i < kVocab; ++i) {
        const double p_emp =
            static_cast<double>(emp_counts[i]) / static_cast<double>(total_emitted);
        tv += std::abs(p_emp - p[i]);
    }
    res.empirical_tv_distance = 0.5 * tv;

    res.simulated_speedup = (n_eff > 0)
                                ? compute_spec_speedup(
                                      res.mean_accepted_tokens_per_step, draft_pass_ratio, verify_overhead)
                                : 1.0;

    return res;
}

} // namespace strata::spec

#endif  // STRATA_SPEC_DFLASH2_BLOCK_DRAFT_PLANNER_HPP
