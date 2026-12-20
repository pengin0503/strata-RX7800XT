#pragma once
#ifndef STRATA_CORE_MIXED_COLD_QUANT_PLANNER_HPP
#define STRATA_CORE_MIXED_COLD_QUANT_PLANNER_HPP
// engine/include/strata/core/mixed_cold_quant_planner.hpp
//
// PR #18 Package K2 + PR #19 Lane 03 Overhaul:
// Hot-Untouched + Cold-Tail Mixed-Precision Allocation Planner & Fixed-Baseline KLD Gate
// Target: AMD Radeon RX 7800 XT (gfx1101, Safe HIP Cap 14848 MiB)
//         + Qwen4-35B-A3B (MoE) & Qwen4-27B Dense
//
// Safety & Quality Contract:
//   - Strictly opt-in, default OFF via env var STRATA_MIXED_COLD_QUANT.
//     Only "1" enables; unset, "", "0", or any other value -> disabled (Delta-KLD = 0.0).
//   - Keeps Attention, Shared Expert, GDN, Embeddings, and top hot routed/dense slabs at
//     full precision (4.85 bpw Q4_K / 8.50 bpw Q8_0).
//   - Assigns mid/cold tail experts or dense FFN slabs to IQ3_M (3.70 bpw) or IQ3_S (3.50 bpw)
//     ONLY within the fixed-baseline KLD budget (<= 0.001 Gold target or <= 0.005 Silver cap).
//   - NEVER permits IQ2 quantization (IQ2_Forbidden, IQ2_XXS, IQ2_XS, IQ2_S hard-blocked).

#include "cold_dynamic_topk.hpp"
#include "strata/common/rx7800xt_env_guard.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <cstdint>

namespace strata::core {

constexpr double kRx7800XtSafeHipCapMiB = static_cast<double>(strata::common::kWin11WddmVramCapMiB);
constexpr double kFullPrecisionQ4KBpw = 4.85;
constexpr double kFullPrecisionQ80Bpw = 8.50;
constexpr double kColdQuantIq3MBpw = 3.70;
constexpr double kColdQuantIq3SBpw = 3.50;

// GGUF ggml_type IDs for IQ2 variants (strictly forbidden under Fixed-Baseline KLD policy).
constexpr std::int32_t kGgufTypeIq2Xxs = 16;
constexpr std::int32_t kGgufTypeIq2Xs = 17;
constexpr std::int32_t kGgufTypeIq2S = 22;

enum class ExpertQuantFormat : std::uint8_t {
    Q4_K_Full = 0,     // 4.85 bpw (hot routed experts / full baseline)
    Q8_0_Full = 1,     // 8.50 bpw (sensitive attention / GDN / shared anchors)
    IQ3_M = 2,         // 3.70 bpw (Gold-safe cold-tail compression)
    IQ3_S = 3,         // 3.50 bpw (Silver-safe cold-tail compression)
    IQ2_Forbidden = 4, // Strictly prohibited (never allowed)
};

enum class ModelQuantProfile : std::uint8_t {
    Qwen4_35B_A3B_MoE = 0,
    Qwen4_27B_Dense = 1,
};

enum class KldGatePolicy : std::uint8_t {
    GoldOnly = 0,   // Accepts only Delta-KLD <= 0.001 (GoldAutoAccept)
    SilverMax = 1,  // Accepts Delta-KLD <= 0.005 (GoldAutoAccept or SilverAcceptable)
};

struct KldGateDecision {
    bool accepted = false;
    bool iq2_blocked = false;
    FixedBaselineKldTier tier = FixedBaselineKldTier::Reject;
    double clamped_delta_kld = 0.0;
    const char* reason = "rejected";
};

inline const char* expert_quant_format_name(ExpertQuantFormat fmt) noexcept {
    switch (fmt) {
        case ExpertQuantFormat::Q4_K_Full:
            return "Q4_K_Full(4.85bpw)";
        case ExpertQuantFormat::Q8_0_Full:
            return "Q8_0_Full(8.50bpw)";
        case ExpertQuantFormat::IQ3_M:
            return "IQ3_M(3.70bpw)";
        case ExpertQuantFormat::IQ3_S:
            return "IQ3_S(3.50bpw)";
        case ExpertQuantFormat::IQ2_Forbidden:
            return "IQ2_FORBIDDEN";
    }
    return "UNKNOWN";
}

constexpr double expert_quant_format_bpw(ExpertQuantFormat fmt) noexcept {
    switch (fmt) {
        case ExpertQuantFormat::Q4_K_Full:
            return kFullPrecisionQ4KBpw;
        case ExpertQuantFormat::Q8_0_Full:
            return kFullPrecisionQ80Bpw;
        case ExpertQuantFormat::IQ3_M:
            return kColdQuantIq3MBpw;
        case ExpertQuantFormat::IQ3_S:
            return kColdQuantIq3SBpw;
        case ExpertQuantFormat::IQ2_Forbidden:
            return 2.50;
    }
    return kFullPrecisionQ4KBpw;
}

constexpr bool is_quant_format_strictly_forbidden(ExpertQuantFormat fmt) noexcept {
    return fmt == ExpertQuantFormat::IQ2_Forbidden;
}

constexpr bool is_gguf_quant_type_iq2(std::int32_t ggml_type) noexcept {
    return ggml_type == kGgufTypeIq2Xxs ||
           ggml_type == kGgufTypeIq2Xs ||
           ggml_type == kGgufTypeIq2S;
}

constexpr bool is_gguf_quant_type_allowed_by_kld_gate(std::int32_t ggml_type) noexcept {
    return !is_gguf_quant_type_iq2(ggml_type);
}

constexpr bool is_cold_quant_format_allowed(ExpertQuantFormat fmt) noexcept {
    return fmt == ExpertQuantFormat::Q4_K_Full ||
           fmt == ExpertQuantFormat::IQ3_M ||
           fmt == ExpertQuantFormat::IQ3_S;
}

// Strict Fixed-Baseline KLD Gate evaluator:
//   - Hard-blocks IQ2 unconditionally regardless of delta_kld or policy.
//   - Rejects non-finite values and any delta_kld > 0.005.
//   - GoldOnly accepts <= 0.001; SilverMax accepts <= 0.005.
inline KldGateDecision evaluate_kld_gate(double delta_kld,
                                         ExpertQuantFormat fmt,
                                         KldGatePolicy policy = KldGatePolicy::SilverMax) noexcept {
    KldGateDecision d;
    if (is_quant_format_strictly_forbidden(fmt) || !is_cold_quant_format_allowed(fmt)) {
        d.accepted = false;
        d.iq2_blocked = (fmt == ExpertQuantFormat::IQ2_Forbidden);
        d.tier = FixedBaselineKldTier::Reject;
        d.clamped_delta_kld = std::isfinite(delta_kld) ? std::max(0.0, delta_kld) : 1.0;
        d.reason = d.iq2_blocked ? "IQ2 quantization is strictly forbidden" : "quant format not allowed";
        return d;
    }
    if (!std::isfinite(delta_kld)) {
        d.accepted = false;
        d.iq2_blocked = false;
        d.tier = FixedBaselineKldTier::Reject;
        d.clamped_delta_kld = 1.0;
        d.reason = "non-finite delta_kld rejected";
        return d;
    }
    d.clamped_delta_kld = (delta_kld < 0.0) ? 0.0 : delta_kld;
    d.tier = classify_fixed_baseline_kld(d.clamped_delta_kld);
    if (d.tier == FixedBaselineKldTier::GoldAutoAccept) {
        d.accepted = true;
        d.reason = "GoldAutoAccept (delta_kld <= 0.001)";
    } else if (d.tier == FixedBaselineKldTier::SilverAcceptable) {
        d.accepted = (policy == KldGatePolicy::SilverMax);
        d.reason = d.accepted ? "SilverAcceptable (delta_kld <= 0.005)"
                              : "SilverAcceptable rejected by GoldOnly policy";
    } else {
        d.accepted = false;
        d.reason = "Reject (delta_kld > 0.005)";
    }
    return d;
}

inline bool mixed_cold_quant_enabled() noexcept {
    return strata::common::is_exact_one(strata::common::default_env_lookup("STRATA_MIXED_COLD_QUANT"));
}

struct MixedColdQuantConfig {
    bool enabled = false;
    ModelQuantProfile profile = ModelQuantProfile::Qwen4_35B_A3B_MoE;

    // Hardware budget: RX 7800 XT Safe HIP Cap (14848 MiB)
    double safe_hip_cap_mib = kRx7800XtSafeHipCapMiB;
    bool enforce_rx7800xt_cap = true;

    // Fixed full-precision VRAM residents (Attention + Shared Expert + GDN + Embeddings + KV + HIP scratch)
    double attention_and_gdn_mib = 1480.0;
    double shared_expert_and_embed_mib = 920.0;
    double kv_cache_and_scratch_mib = 1448.0;

    // Qwen4-35B-A3B routed expert topology (40 layers x 128 routed experts = 5120 total)
    int num_layers = 40;
    int experts_per_layer = 128;
    double full_precision_expert_mib = 3.50;  // 6.05M params/expert @ 4.85 bpw

    // Hot-untouched preservation & cold-tail quantization target
    double hot_expert_preserve_fraction = 0.30;  // Fraction of baseline VRAM experts kept at 4.85 bpw
    ExpertQuantFormat cold_tail_format = ExpertQuantFormat::IQ3_M;
    double kld_budget = kFixedBaselineKldGoldCap;  // Default Gold (<= 0.001); Silver allows <= 0.005

    // Roofline anchors for MTP-off decode tok/s projection (RX 7800 XT + host DDR5)
    double gddr6_effective_gbps = 486.72;     // 624 GB/s * 0.78 efficiency
    double cpu_ddr5_effective_gbps = 53.75;   // Host DDR5 effective GEMV bandwidth
    double active_bytes_per_tok_gb = 1.81875; // 3.0B active params @ 4.85 bpw
    double dense_and_shared_fraction = 0.30;  // Always VRAM-resident dense/shared share
    double zipf_exponent = 0.72;              // Routed expert access skew

    static MixedColdQuantConfig from_env() noexcept {
        MixedColdQuantConfig cfg;
        cfg.enabled = mixed_cold_quant_enabled();
        return cfg;
    }

    // Qwen4-35B-A3B MoE preset targeting RX 7800 XT (14848 MiB Safe HIP Cap).
    static MixedColdQuantConfig for_qwen4_35b_a3b(bool enable = false) noexcept {
        MixedColdQuantConfig cfg;
        cfg.enabled = enable;
        cfg.profile = ModelQuantProfile::Qwen4_35B_A3B_MoE;
        return cfg;
    }

    // Qwen4-27B Dense preset targeting RX 7800 XT (14848 MiB Safe HIP Cap):
    //   - Attention + Norms + Embeddings + LM-head + KV/Scratch remain 100% full precision (4048 MiB).
    //   - 64 layers x 4 FFN/MLP cold-tierable slabs = 256 slabs @ 47.42 MiB full Q4_K (12139.5 MiB).
    //   - Uniform Q4_K spills 29 slabs to host DDR5; mixed cold-tier IQ3_M fits 256/256 slabs (100% VRAM)
    //     within 14848 MiB at GoldAutoAccept (Delta-KLD <= 0.001) with zero IQ2.
    static MixedColdQuantConfig for_qwen4_27b_dense(bool enable = false) noexcept {
        MixedColdQuantConfig cfg;
        cfg.enabled = enable;
        cfg.profile = ModelQuantProfile::Qwen4_27B_Dense;
        cfg.safe_hip_cap_mib = kRx7800XtSafeHipCapMiB;
        cfg.enforce_rx7800xt_cap = true;
        cfg.attention_and_gdn_mib = 2150.0;
        cfg.shared_expert_and_embed_mib = 650.0;
        cfg.kv_cache_and_scratch_mib = 1248.0;
        cfg.num_layers = 64;
        cfg.experts_per_layer = 4;            // 256 FFN slabs across 64 dense layers
        cfg.full_precision_expert_mib = 47.42;
        cfg.hot_expert_preserve_fraction = 0.35;
        cfg.cold_tail_format = ExpertQuantFormat::IQ3_M;
        cfg.kld_budget = kFixedBaselineKldGoldCap;
        cfg.gddr6_effective_gbps = 486.72;
        cfg.cpu_ddr5_effective_gbps = 53.75;
        cfg.active_bytes_per_tok_gb = 16.36875;  // 27.0B active params @ 4.85 bpw
        cfg.dense_and_shared_fraction = 0.22;    // Attention + Embeddings always full precision
        cfg.zipf_exponent = 0.50;                // Flatter sensitivity across dense FFN layers
        return cfg;
    }
};

struct MixedColdQuantPlan {
    bool enabled = false;
    bool plan_valid = true;
    bool iq2_strictly_blocked = true;
    ModelQuantProfile profile = ModelQuantProfile::Qwen4_35B_A3B_MoE;

    // Full-precision anchors (always untouched)
    bool attention_full_precision = true;
    bool shared_expert_full_precision = true;
    bool gdn_full_precision = true;

    ExpertQuantFormat applied_cold_format = ExpertQuantFormat::Q4_K_Full;

    int total_model_experts = 0;
    int baseline_vram_experts = 0;
    int hot_full_precision_experts = 0;
    int cold_compressed_vram_experts = 0;
    int planned_vram_experts = 0;
    int extra_vram_experts_gained = 0;
    double extra_vram_experts_pct = 0.0;
    bool full_vram_residency = false;

    double fixed_vram_mib = 0.0;
    double hot_experts_vram_mib = 0.0;
    double cold_experts_vram_mib = 0.0;
    double total_vram_mib = 0.0;
    double vram_headroom_mib = 0.0;

    double baseline_hit_rate = 0.0;
    double planned_hit_rate = 0.0;
    double hit_rate_uplift = 0.0;

    double estimated_delta_kld = 0.0;
    FixedBaselineKldTier kld_tier = FixedBaselineKldTier::GoldAutoAccept;

    double baseline_mtp_off_tok_s = 0.0;
    double projected_mtp_off_tok_s = 0.0;
    double mtp_off_tok_s_uplift_pct = 0.0;
};

namespace detail {

// Computes cumulative Zipfian hit rate for placing the top `k` of `n` experts in VRAM.
inline double zipf_cumulative_hit_rate(int k, int n, double s) noexcept {
    if (n <= 0 || k <= 0) {
        return 0.0;
    }
    if (k >= n) {
        return 1.0;
    }
    double num = 0.0;
    double den = 0.0;
    for (int rank = 1; rank <= n; ++rank) {
        const double w = 1.0 / std::pow(static_cast<double>(rank), s);
        den += w;
        if (rank <= k) {
            num += w;
        }
    }
    return (den > 0.0) ? (num / den) : 0.0;
}

inline double project_mtp_off_tok_s(double hit_rate,
                                    double active_bytes_per_tok_gb,
                                    double dense_and_shared_fraction,
                                    double gddr6_effective_gbps,
                                    double cpu_ddr5_effective_gbps,
                                    double cold_vram_bpw_ratio) noexcept {
    if (!std::isfinite(hit_rate) || !std::isfinite(active_bytes_per_tok_gb) ||
        !std::isfinite(dense_and_shared_fraction) || !std::isfinite(gddr6_effective_gbps) ||
        !std::isfinite(cpu_ddr5_effective_gbps) || !std::isfinite(cold_vram_bpw_ratio) ||
        gddr6_effective_gbps <= 0.0 || cpu_ddr5_effective_gbps <= 0.0 || active_bytes_per_tok_gb <= 0.0 ||
        cold_vram_bpw_ratio < 0.0) {
        return 0.0;
    }
    const double clamped_hit = std::clamp(hit_rate, 0.0, 1.0);
    const double clamped_dense = std::clamp(dense_and_shared_fraction, 0.0, 1.0);
    const double routed_fraction = 1.0 - clamped_dense;
    const double dense_gb = active_bytes_per_tok_gb * clamped_dense;
    // VRAM-resident routed experts benefit slightly from lower cold-tail bpw on GDDR6.
    const double routed_vram_gb =
        active_bytes_per_tok_gb * routed_fraction * clamped_hit * cold_vram_bpw_ratio;
    const double routed_cpu_gb =
        active_bytes_per_tok_gb * routed_fraction * (1.0 - clamped_hit);

    const double vram_time_s = (dense_gb + routed_vram_gb) / gddr6_effective_gbps;
    const double cpu_time_s = routed_cpu_gb / cpu_ddr5_effective_gbps;
    const double total_time_s = vram_time_s + cpu_time_s;
    return (total_time_s > 0.0) ? (1.0 / total_time_s) : 0.0;
}

}  // namespace detail

inline MixedColdQuantPlan plan_mixed_cold_quant(const MixedColdQuantConfig& cfg) noexcept {
    MixedColdQuantPlan plan;
    plan.enabled = cfg.enabled;
    plan.profile = cfg.profile;
    plan.iq2_strictly_blocked = true;
    plan.attention_full_precision = true;
    plan.shared_expert_full_precision = true;
    plan.gdn_full_precision = true;

    // Validate critical numeric configuration invariants (fail closed on NaN/Inf/non-positive budgets).
    const bool valid_inputs =
        std::isfinite(cfg.safe_hip_cap_mib) && cfg.safe_hip_cap_mib > 0.0 &&
        std::isfinite(cfg.attention_and_gdn_mib) && cfg.attention_and_gdn_mib >= 0.0 &&
        std::isfinite(cfg.shared_expert_and_embed_mib) && cfg.shared_expert_and_embed_mib >= 0.0 &&
        std::isfinite(cfg.kv_cache_and_scratch_mib) && cfg.kv_cache_and_scratch_mib >= 0.0 &&
        std::isfinite(cfg.full_precision_expert_mib) && cfg.full_precision_expert_mib > 0.0 &&
        std::isfinite(cfg.kld_budget) && cfg.kld_budget >= 0.0 &&
        std::isfinite(cfg.zipf_exponent) && cfg.zipf_exponent >= 0.0 &&
        std::isfinite(cfg.hot_expert_preserve_fraction) &&
        std::isfinite(cfg.active_bytes_per_tok_gb) &&
        std::isfinite(cfg.dense_and_shared_fraction) &&
        std::isfinite(cfg.gddr6_effective_gbps) &&
        std::isfinite(cfg.cpu_ddr5_effective_gbps) &&
        cfg.num_layers > 0 && cfg.experts_per_layer > 0 &&
        static_cast<std::int64_t>(cfg.num_layers) <=
            static_cast<std::int64_t>((std::numeric_limits<int>::max)()) /
                static_cast<std::int64_t>(cfg.experts_per_layer);
    if (!valid_inputs) {
        plan.plan_valid = false;
        plan.kld_tier = FixedBaselineKldTier::Reject;
        plan.estimated_delta_kld = 1.0;
        return plan;
    }

    // Enforce RX 7800 XT Safe HIP Cap (14848 MiB) ceiling when enforce_rx7800xt_cap is active.
    const double effective_hip_cap_mib = cfg.enforce_rx7800xt_cap
                                             ? std::min(cfg.safe_hip_cap_mib, kRx7800XtSafeHipCapMiB)
                                             : cfg.safe_hip_cap_mib;

    plan.total_model_experts = (std::max)(1, static_cast<int>(
        static_cast<std::int64_t>(cfg.num_layers) * static_cast<std::int64_t>(cfg.experts_per_layer)));
    plan.fixed_vram_mib =
        cfg.attention_and_gdn_mib + cfg.shared_expert_and_embed_mib + cfg.kv_cache_and_scratch_mib;
    if (!std::isfinite(plan.fixed_vram_mib)) {
        plan.plan_valid = false;
        plan.kld_tier = FixedBaselineKldTier::Reject;
        plan.estimated_delta_kld = 1.0;
        return plan;
    }

    auto bounded_floor_to_int = [](double num, double den, int cap) noexcept -> int {
        if (cap <= 0 || num <= 0.0 || !std::isfinite(den) || den <= 0.0) return 0;
        const double q = std::floor(num / den);
        if (!std::isfinite(q) || q >= static_cast<double>(cap)) return cap;
        if (q <= 0.0) return 0;
        return static_cast<int>(q);
    };

    const double expert_budget_mib = (std::max)(0.0, effective_hip_cap_mib - plan.fixed_vram_mib);
    plan.baseline_vram_experts = bounded_floor_to_int(
        expert_budget_mib, cfg.full_precision_expert_mib, plan.total_model_experts);

    plan.baseline_hit_rate = detail::zipf_cumulative_hit_rate(
        plan.baseline_vram_experts, plan.total_model_experts, cfg.zipf_exponent);
    plan.baseline_mtp_off_tok_s = detail::project_mtp_off_tok_s(
        plan.baseline_hit_rate,
        cfg.active_bytes_per_tok_gb,
        cfg.dense_and_shared_fraction,
        cfg.gddr6_effective_gbps,
        cfg.cpu_ddr5_effective_gbps,
        1.0);

    // Strictly opt-in OFF path: exact uniform 4.85 bpw baseline, Delta-KLD = 0.0.
    if (!cfg.enabled) {
        plan.applied_cold_format = ExpertQuantFormat::Q4_K_Full;
        plan.hot_full_precision_experts = plan.baseline_vram_experts;
        plan.cold_compressed_vram_experts = 0;
        plan.planned_vram_experts = plan.baseline_vram_experts;
        plan.extra_vram_experts_gained = 0;
        plan.extra_vram_experts_pct = 0.0;
        plan.full_vram_residency = (plan.planned_vram_experts >= plan.total_model_experts);
        plan.hot_experts_vram_mib =
            static_cast<double>(plan.hot_full_precision_experts) * cfg.full_precision_expert_mib;
        plan.cold_experts_vram_mib = 0.0;
        plan.total_vram_mib = plan.fixed_vram_mib + plan.hot_experts_vram_mib;
        plan.vram_headroom_mib = effective_hip_cap_mib - plan.total_vram_mib;
        plan.planned_hit_rate = plan.baseline_hit_rate;
        plan.hit_rate_uplift = 0.0;
        plan.estimated_delta_kld = 0.0;
        plan.kld_tier = FixedBaselineKldTier::GoldAutoAccept;
        plan.projected_mtp_off_tok_s = plan.baseline_mtp_off_tok_s;
        plan.mtp_off_tok_s_uplift_pct = 0.0;
        plan.plan_valid = (plan.total_vram_mib <= effective_hip_cap_mib + 1e-9);
        return plan;
    }

    // Hard guard: IQ2 is strictly prohibited regardless of requested budget.
    if (is_quant_format_strictly_forbidden(cfg.cold_tail_format) ||
        !is_cold_quant_format_allowed(cfg.cold_tail_format)) {
        plan.plan_valid = false;
        plan.applied_cold_format = cfg.cold_tail_format;
        plan.estimated_delta_kld = 0.025;  // Representative IQ2 degradation (> 0.005 Reject)
        plan.kld_tier = FixedBaselineKldTier::Reject;
        plan.total_vram_mib = plan.fixed_vram_mib;
        plan.vram_headroom_mib = effective_hip_cap_mib - plan.total_vram_mib;
        return plan;
    }

    const double cold_bpw = expert_quant_format_bpw(cfg.cold_tail_format);
    const double cold_expert_mib =
        cfg.full_precision_expert_mib * (cold_bpw / kFullPrecisionQ4KBpw);

    const double clamped_hot_frac = std::clamp(cfg.hot_expert_preserve_fraction, 0.10, 1.0);
    plan.hot_full_precision_experts = std::min(
        plan.baseline_vram_experts,
        static_cast<int>(std::round(static_cast<double>(plan.baseline_vram_experts) *
                                    clamped_hot_frac)));
    plan.hot_experts_vram_mib =
        static_cast<double>(plan.hot_full_precision_experts) * cfg.full_precision_expert_mib;

    const double remaining_vram_for_cold_mib =
        std::max(0.0, expert_budget_mib - plan.hot_experts_vram_mib);
    const int max_remaining_model_experts =
        std::max(0, plan.total_model_experts - plan.hot_full_precision_experts);
    plan.cold_compressed_vram_experts = bounded_floor_to_int(
        remaining_vram_for_cold_mib, cold_expert_mib, max_remaining_model_experts);

    plan.cold_experts_vram_mib =
        static_cast<double>(plan.cold_compressed_vram_experts) * cold_expert_mib;
    plan.planned_vram_experts =
        plan.hot_full_precision_experts + plan.cold_compressed_vram_experts;
    plan.extra_vram_experts_gained =
        std::max(0, plan.planned_vram_experts - plan.baseline_vram_experts);
    plan.full_vram_residency = (plan.planned_vram_experts >= plan.total_model_experts);
    if (plan.baseline_vram_experts > 0) {
        plan.extra_vram_experts_pct =
            100.0 * static_cast<double>(plan.extra_vram_experts_gained) /
            static_cast<double>(plan.baseline_vram_experts);
    }

    plan.total_vram_mib =
        plan.fixed_vram_mib + plan.hot_experts_vram_mib + plan.cold_experts_vram_mib;
    plan.vram_headroom_mib = effective_hip_cap_mib - plan.total_vram_mib;
    plan.applied_cold_format = cfg.cold_tail_format;

    // Zipfian hit-rate uplift from additional VRAM-resident experts/slabs.
    plan.planned_hit_rate = detail::zipf_cumulative_hit_rate(
        plan.planned_vram_experts, plan.total_model_experts, cfg.zipf_exponent);
    plan.hit_rate_uplift = plan.planned_hit_rate - plan.baseline_hit_rate;

    // Fixed-baseline Delta-KLD model:
    //   Attention, Shared Expert, GDN, and top hot experts/slabs are 100% untouched.
    //   Only the mid/cold VRAM tail mass (hit_rate(planned) - hit_rate(hot)) incurs
    //   quantization error relative to 4.85 bpw Q4_K.
    const double hot_mass = detail::zipf_cumulative_hit_rate(
        plan.hot_full_precision_experts, plan.total_model_experts, cfg.zipf_exponent);
    const double compressed_tail_mass = std::max(0.0, plan.planned_hit_rate - hot_mass);

    double format_base_kld_coeff = 0.0;
    if (cfg.cold_tail_format == ExpertQuantFormat::IQ3_M) {
        format_base_kld_coeff = 0.0020;  // Cold-tail IQ3_M sensitivity coefficient
    } else if (cfg.cold_tail_format == ExpertQuantFormat::IQ3_S) {
        format_base_kld_coeff = 0.0080;  // Cold-tail IQ3_S sensitivity coefficient
    }
    plan.estimated_delta_kld = format_base_kld_coeff * compressed_tail_mass;
    plan.kld_tier = classify_fixed_baseline_kld(plan.estimated_delta_kld);

    // Validate against both RX 7800 XT Safe HIP Cap and caller's KLD budget (hard-capped at Silver 0.005).
    const double effective_kld_cap = std::min(cfg.kld_budget, kFixedBaselineKldSilverCap);
    const KldGatePolicy gate_policy =
        (effective_kld_cap <= kFixedBaselineKldGoldCap + 1e-12) ? KldGatePolicy::GoldOnly
                                                                : KldGatePolicy::SilverMax;
    const KldGateDecision gate =
        evaluate_kld_gate(plan.estimated_delta_kld, cfg.cold_tail_format, gate_policy);
    plan.plan_valid = (plan.total_vram_mib <= effective_hip_cap_mib + 1e-9) &&
                      (plan.estimated_delta_kld <= effective_kld_cap + 1e-12) &&
                      gate.accepted;

    // Weighted average bpw ratio for VRAM-resident routed experts/slabs.
    const double hot_share_of_vram_mass =
        (plan.planned_hit_rate > 0.0) ? (hot_mass / plan.planned_hit_rate) : 1.0;
    const double cold_share_of_vram_mass = 1.0 - hot_share_of_vram_mass;
    const double avg_vram_bpw_ratio =
        hot_share_of_vram_mass * 1.0 +
        cold_share_of_vram_mass * (cold_bpw / kFullPrecisionQ4KBpw);

    plan.projected_mtp_off_tok_s = detail::project_mtp_off_tok_s(
        plan.planned_hit_rate,
        cfg.active_bytes_per_tok_gb,
        cfg.dense_and_shared_fraction,
        cfg.gddr6_effective_gbps,
        cfg.cpu_ddr5_effective_gbps,
        avg_vram_bpw_ratio);
    if (plan.baseline_mtp_off_tok_s > 0.0) {
        plan.mtp_off_tok_s_uplift_pct =
            100.0 * (plan.projected_mtp_off_tok_s - plan.baseline_mtp_off_tok_s) /
            plan.baseline_mtp_off_tok_s;
    }

    return plan;
}

// Selects the highest-VRAM-packing cold-tier plan among strictly allowed formats
// (IQ3_S, IQ3_M, Q4_K_Full — NEVER IQ2) that satisfies both <= 14848 MiB and the
// requested Fixed-Baseline KLD policy. When `!base_cfg.enabled`, returns the exact
// zero-overhead OFF baseline (Delta-KLD = 0.0).
inline MixedColdQuantPlan select_best_kld_safe_cold_plan(
    const MixedColdQuantConfig& base_cfg,
    KldGatePolicy policy = KldGatePolicy::GoldOnly) noexcept {
    if (!base_cfg.enabled) {
        return plan_mixed_cold_quant(base_cfg);
    }

    const double budget = (policy == KldGatePolicy::GoldOnly) ? kFixedBaselineKldGoldCap
                                                              : kFixedBaselineKldSilverCap;
    constexpr std::array<ExpertQuantFormat, 3> kAllowedOrder = {
        ExpertQuantFormat::IQ3_S,
        ExpertQuantFormat::IQ3_M,
        ExpertQuantFormat::Q4_K_Full,
    };

    MixedColdQuantPlan best;
    bool has_best = false;
    for (ExpertQuantFormat fmt : kAllowedOrder) {
        MixedColdQuantConfig trial = base_cfg;
        trial.cold_tail_format = fmt;
        trial.kld_budget = budget;
        const MixedColdQuantPlan cand = plan_mixed_cold_quant(trial);
        if (!cand.plan_valid) continue;
        if (!has_best || cand.planned_vram_experts > best.planned_vram_experts ||
            (cand.planned_vram_experts == best.planned_vram_experts &&
             cand.estimated_delta_kld < best.estimated_delta_kld)) {
            best = cand;
            has_best = true;
        }
    }
    if (has_best) {
        return best;
    }

    MixedColdQuantConfig fallback = base_cfg;
    fallback.cold_tail_format = ExpertQuantFormat::Q4_K_Full;
    fallback.kld_budget = budget;
    return plan_mixed_cold_quant(fallback);
}

}  // namespace strata::core

#endif  // STRATA_CORE_MIXED_COLD_QUANT_PLANNER_HPP
