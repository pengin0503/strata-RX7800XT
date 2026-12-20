#pragma once
#ifndef STRATA_CORE_ELASTIC_VRAM_REBALANCER_HPP
#define STRATA_CORE_ELASTIC_VRAM_REBALANCER_HPP
// engine/include/strata/core/elastic_vram_rebalancer.hpp
//
// Wave L Package L1 + PR #19 Lane 07 VRAM Safety Hardening:
// Pure Lossless Elastic VRAM Rebalancer (MoE Expert Cache Pool <-> INT8 KV Cache Pool)
// + Joint KLD-Speed Optimizer (PR #16 Zero-KLD Pack + PR #18 K1 + PR #18 K2)
//
// Target: AMD Radeon RX 7800 XT (gfx1101, Safe HIP Cap 14848 MiB = 14.50 GiB, 624 GB/s GDDR6)
// Safety: Strictly opt-in, default OFF via STRATA_ELASTIC_VRAM_REBALANCE="1" (Delta-KLD = 0.0).

#include "strata/common/rx7800xt_env_guard.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace strata::core {

inline constexpr double kWaveLRx7800XtSafeHipCapMiB = static_cast<double>(strata::common::kWin11WddmVramCapMiB);
inline constexpr double kRx7800XtHardVramCeilingMiB = kWaveLRx7800XtSafeHipCapMiB;
inline constexpr double kWaveLRx7800XtGddr6EffGBps = 486.72;  // 624 GB/s * 0.78 efficiency
inline constexpr double kWaveLRyzen9700XDdr5EffGBps = 53.75;  // Host DDR5 effective GEMV bandwidth

inline constexpr std::uint32_t kElasticMinContextTokens = 4096u;
inline constexpr std::uint32_t kElasticMaxContextTokens = 1048576u;
inline constexpr std::uint64_t kHostDdr5MinOsHeadroomBytes = 4ull << 30;  // >= 4 GiB OS/WDDM headroom (0-SSD-wear)
inline constexpr double kWaveLK1MeasuredDeltaKld = 0.000013;              // PR #18 K1 Cold-Miss Dynamic Top-K

inline constexpr std::array<std::uint32_t, 5> kSupportedElasticContextLengths = {
    4096u, 32768u, 131072u, 262144u, 1048576u,
};

constexpr std::uint32_t clamp_elastic_context_tokens(std::uint32_t context_tokens) noexcept {
    if (context_tokens < kElasticMinContextTokens) return kElasticMinContextTokens;
    if (context_tokens > kElasticMaxContextTokens) return kElasticMaxContextTokens;
    return context_tokens;
}

inline double clamp_safe_hip_cap_mib(double requested_cap_mib) noexcept {
    if (!std::isfinite(requested_cap_mib) || requested_cap_mib <= 0.0) return 0.0;
    return (requested_cap_mib > kRx7800XtHardVramCeilingMiB) ? kRx7800XtHardVramCeilingMiB : requested_cap_mib;
}

/// Safe pinned host memory budget (0-SSD-wear): <= 75% of physical RAM, >= 4 GiB OS/WDDM headroom.
inline std::uint64_t compute_safe_host_pin_cap_bytes(std::uint64_t total_phys_bytes) noexcept {
    if (total_phys_bytes == 0) return 0;
    if (total_phys_bytes <= kHostDdr5MinOsHeadroomBytes) return total_phys_bytes / 2;
    const std::uint64_t by_headroom = total_phys_bytes - kHostDdr5MinOsHeadroomBytes;
    const std::uint64_t by_fraction = (total_phys_bytes / 4) * 3;
    return (by_fraction < by_headroom) ? by_fraction : by_headroom;
}

enum class JointColdQuantFormat : std::uint8_t {
    Q4_K_Full = 0,      // 4.85 bpw (lossless baseline)
    IQ3_M = 1,          // 3.70 bpw (Gold-safe cold-tail quant)
    IQ3_S = 2,          // 3.50 bpw (Silver-safe cold-tail quant)
    IQ2_Forbidden = 3,  // Strictly prohibited
};

constexpr double joint_cold_quant_bpw(JointColdQuantFormat fmt) noexcept {
    switch (fmt) {
        case JointColdQuantFormat::Q4_K_Full: return 4.85;
        case JointColdQuantFormat::IQ3_M: return 3.70;
        case JointColdQuantFormat::IQ3_S: return 3.50;
        case JointColdQuantFormat::IQ2_Forbidden: return 2.50;
    }
    return 4.85;
}

constexpr bool is_joint_cold_quant_allowed(JointColdQuantFormat fmt) noexcept {
    return fmt == JointColdQuantFormat::Q4_K_Full ||
           fmt == JointColdQuantFormat::IQ3_M ||
           fmt == JointColdQuantFormat::IQ3_S;
}

inline bool elastic_vram_rebalance_enabled() noexcept {
    return strata::common::is_exact_one(
        strata::common::default_env_lookup("STRATA_ELASTIC_VRAM_REBALANCE"));
}

/// Diagnostic audit of RX 7800 XT (gfx1101) Windows 11 + ROCm 10.2 hard safety invariants.
struct Win11Gfx1101SafetyAudit {
    bool gpu_max_hw_queues_set = false;
    bool hip_graph_enabled = false;
    bool elastic_rebalance_enabled = false;
    double requested_vram_cap_mib = kRx7800XtHardVramCeilingMiB;
    double effective_vram_cap_mib = kRx7800XtHardVramCeilingMiB;
    bool vram_cap_clamped = false;

    constexpr bool is_safe() const noexcept {
        return !gpu_max_hw_queues_set &&
               !hip_graph_enabled &&
               effective_vram_cap_mib > 0.0 &&
               effective_vram_cap_mib <= kRx7800XtHardVramCeilingMiB;
    }

    static Win11Gfx1101SafetyAudit from_env(double requested_cap_mib = kRx7800XtHardVramCeilingMiB) noexcept {
        Win11Gfx1101SafetyAudit a;
        const char* hwq = strata::common::default_env_lookup(strata::common::kForbiddenEnvGpuMaxHwQueues);
        a.gpu_max_hw_queues_set = (hwq != nullptr);
        a.hip_graph_enabled = strata::common::is_exact_one(
            strata::common::default_env_lookup(strata::common::kWin11HipGraphEnv));
        a.elastic_rebalance_enabled = elastic_vram_rebalance_enabled();
        a.requested_vram_cap_mib = requested_cap_mib;
        a.effective_vram_cap_mib = clamp_safe_hip_cap_mib(requested_cap_mib);
        a.vram_cap_clamped = std::isfinite(requested_cap_mib) && (requested_cap_mib > kRx7800XtHardVramCeilingMiB);
        return a;
    }
};

struct ElasticVramConfig {
    bool enabled = false;
    double safe_hip_cap_mib = kWaveLRx7800XtSafeHipCapMiB;
    double attention_and_gdn_mib = 1480.0;
    double shared_expert_and_embed_mib = 920.0;
    double hip_scratch_and_state_mib = 512.0;
    double min_expert_cache_mib = 1536.0;
    double static_kv_reservation_mib = 1448.0;
    double int8_kv_mib_per_1k_tokens = 8.50;
    int num_layers = 40;
    int experts_per_layer = 128;
    double full_precision_expert_mib = 3.50;

    static ElasticVramConfig from_env() noexcept {
        ElasticVramConfig cfg;
        cfg.enabled = elastic_vram_rebalance_enabled();
        return cfg;
    }

    double effective_safe_hip_cap_mib() const noexcept {
        return clamp_safe_hip_cap_mib(safe_hip_cap_mib);
    }

    constexpr double fixed_vram_mib() const noexcept {
        return attention_and_gdn_mib + shared_expert_and_embed_mib + hip_scratch_and_state_mib;
    }

    double elastic_pool_total_mib() const noexcept {
        const double fixed = fixed_vram_mib();
        if (!std::isfinite(fixed) || fixed < 0.0) return 0.0;
        return std::max(0.0, effective_safe_hip_cap_mib() - fixed);
    }

    constexpr int total_routed_experts() const noexcept {
        if (num_layers <= 0 || experts_per_layer <= 0) return 0;
        if (experts_per_layer > std::numeric_limits<int>::max() / num_layers) return 0;
        return num_layers * experts_per_layer;
    }

    bool fields_valid() const noexcept {
        return std::isfinite(safe_hip_cap_mib) && safe_hip_cap_mib > 0.0 &&
               std::isfinite(attention_and_gdn_mib) && attention_and_gdn_mib >= 0.0 &&
               std::isfinite(shared_expert_and_embed_mib) && shared_expert_and_embed_mib >= 0.0 &&
               std::isfinite(hip_scratch_and_state_mib) && hip_scratch_and_state_mib >= 0.0 &&
               std::isfinite(min_expert_cache_mib) && min_expert_cache_mib >= 0.0 &&
               std::isfinite(static_kv_reservation_mib) && static_kv_reservation_mib >= 0.0 &&
               std::isfinite(int8_kv_mib_per_1k_tokens) && int8_kv_mib_per_1k_tokens >= 0.0 &&
               std::isfinite(full_precision_expert_mib) && full_precision_expert_mib > 0.0 &&
               num_layers >= 0 && experts_per_layer >= 0 &&
               (num_layers == 0 || experts_per_layer <= std::numeric_limits<int>::max() / num_layers);
    }
};

struct ElasticVramPlan {
    bool enabled = false;
    bool valid = true;
    bool host_weight_reload_required = false;
    std::uint32_t context_tokens = 0;

    double fixed_vram_mib = 0.0;
    double kv_cache_pool_mib = 0.0;
    double host_kv_spill_mib = 0.0;
    double expert_cache_pool_mib = 0.0;
    double peak_vram_mib = 0.0;
    double headroom_mib = 0.0;

    int resident_experts = 0;
    int total_experts = 0;
    double vram_expert_coverage = 0.0;

    double delta_kld = 0.0;
    FixedBaselineKldTier kld_tier = FixedBaselineKldTier::GoldAutoAccept;
};

struct ElasticRebalanceTransition {
    std::uint32_t from_context_tokens = 0;
    std::uint32_t to_context_tokens = 0;
    double kv_delta_mib = 0.0;
    double expert_pool_delta_mib = 0.0;
    int experts_evicted = 0;
    int experts_reclaimed = 0;
    bool host_weight_reload_required = false;
    double peak_vram_mib = 0.0;
    double delta_kld = 0.0;
};

class ElasticVramRebalancer {
public:
    explicit ElasticVramRebalancer(ElasticVramConfig cfg = ElasticVramConfig::from_env()) noexcept
        : cfg_(cfg) {}

    const ElasticVramConfig& config() const noexcept { return cfg_; }

    double required_int8_kv_mib(std::uint32_t context_tokens) const noexcept {
        if (!std::isfinite(cfg_.int8_kv_mib_per_1k_tokens) || cfg_.int8_kv_mib_per_1k_tokens <= 0.0) {
            return 0.0;
        }
        return (static_cast<double>(context_tokens) / 1024.0) * cfg_.int8_kv_mib_per_1k_tokens;
    }

    ElasticVramPlan plan_for_context(std::uint32_t context_tokens) const noexcept {
        ElasticVramPlan plan;
        plan.enabled = cfg_.enabled;
        plan.context_tokens = context_tokens;
        plan.fixed_vram_mib = cfg_.fixed_vram_mib();
        plan.total_experts = cfg_.total_routed_experts();

        const double cap_mib = cfg_.effective_safe_hip_cap_mib();
        const double elastic_total = cfg_.elastic_pool_total_mib();
        if (!cfg_.fields_valid() || cap_mib <= 0.0 || elastic_total <= 0.0) {
            plan.valid = false;
            plan.peak_vram_mib = std::isfinite(plan.fixed_vram_mib) ? plan.fixed_vram_mib : 0.0;
            plan.headroom_mib = std::max(0.0, cap_mib - plan.peak_vram_mib);
            return plan;
        }

        const double req_kv = required_int8_kv_mib(context_tokens);
        if (!cfg_.enabled) {
            plan.kv_cache_pool_mib = std::clamp(cfg_.static_kv_reservation_mib, 0.0, elastic_total);
        } else {
            const double max_kv_vram = std::max(0.0, elastic_total - std::clamp(cfg_.min_expert_cache_mib, 0.0, elastic_total));
            plan.kv_cache_pool_mib = std::clamp(req_kv, 0.0, max_kv_vram);
        }
        plan.host_kv_spill_mib = std::max(0.0, req_kv - plan.kv_cache_pool_mib);

        const double avail_for_experts = std::max(0.0, elastic_total - plan.kv_cache_pool_mib);
        int max_by_vram = 0;
        if (cfg_.full_precision_expert_mib > 0.0 && std::isfinite(cfg_.full_precision_expert_mib)) {
            const double raw_cnt = std::floor(avail_for_experts / cfg_.full_precision_expert_mib);
            if (std::isinf(raw_cnt) && raw_cnt > 0.0) {
                max_by_vram = plan.total_experts;
            } else if (std::isfinite(raw_cnt) && raw_cnt > 0.0) {
                const double capped = std::min(raw_cnt, static_cast<double>(plan.total_experts));
                max_by_vram = static_cast<int>(capped);
            }
        }
        plan.resident_experts = std::clamp(max_by_vram, 0, plan.total_experts);

        // Strict post-rounding ceiling enforcement: peak VRAM <= effective cap <= 14848 MiB.
        while (plan.resident_experts > 0 &&
               (plan.fixed_vram_mib + plan.kv_cache_pool_mib +
                static_cast<double>(plan.resident_experts) * cfg_.full_precision_expert_mib) > cap_mib) {
            --plan.resident_experts;
        }
        plan.expert_cache_pool_mib = static_cast<double>(plan.resident_experts) * cfg_.full_precision_expert_mib;

        if (plan.fixed_vram_mib + plan.kv_cache_pool_mib + plan.expert_cache_pool_mib > cap_mib) {
            const double allowed_kv = std::max(0.0, cap_mib - plan.fixed_vram_mib - plan.expert_cache_pool_mib);
            if (plan.kv_cache_pool_mib > allowed_kv) {
                plan.host_kv_spill_mib += (plan.kv_cache_pool_mib - allowed_kv);
                plan.kv_cache_pool_mib = allowed_kv;
            }
        }

        plan.peak_vram_mib = plan.fixed_vram_mib + plan.kv_cache_pool_mib + plan.expert_cache_pool_mib;
        plan.headroom_mib = std::max(0.0, cap_mib - plan.peak_vram_mib);
        plan.vram_expert_coverage = (plan.total_experts > 0)
                                        ? static_cast<double>(plan.resident_experts) / static_cast<double>(plan.total_experts)
                                        : 0.0;
        plan.valid = (plan.peak_vram_mib <= cap_mib) && (plan.peak_vram_mib <= kRx7800XtHardVramCeilingMiB);
        return plan;
    }

    ElasticRebalanceTransition compute_transition(std::uint32_t from_ctx, std::uint32_t to_ctx) const noexcept {
        const ElasticVramPlan before = plan_for_context(from_ctx);
        const ElasticVramPlan after = plan_for_context(to_ctx);

        ElasticRebalanceTransition tr;
        tr.from_context_tokens = from_ctx;
        tr.to_context_tokens = to_ctx;
        tr.kv_delta_mib = after.kv_cache_pool_mib - before.kv_cache_pool_mib;
        tr.expert_pool_delta_mib = after.expert_cache_pool_mib - before.expert_cache_pool_mib;
        if (after.resident_experts < before.resident_experts) {
            tr.experts_evicted = before.resident_experts - after.resident_experts;
        } else {
            tr.experts_reclaimed = after.resident_experts - before.resident_experts;
        }
        tr.peak_vram_mib = std::max(before.peak_vram_mib, after.peak_vram_mib);
        return tr;
    }

private:
    ElasticVramConfig cfg_;
};

struct JointOptimizerRequest {
    std::uint32_t context_tokens = 32768u;
    double kld_budget = kFixedBaselineKldGoldCap;

    bool enable_pr16_zero_kld_pack = true;
    bool enable_k1_cold_dynamic_topk = true;
    bool enable_k2_mixed_cold_quant = true;

    JointColdQuantFormat requested_cold_quant = JointColdQuantFormat::IQ3_M;
    double hot_expert_preserve_fraction = 0.30;

    double gddr6_effective_gbps = kWaveLRx7800XtGddr6EffGBps;
    double cpu_ddr5_effective_gbps = kWaveLRyzen9700XDdr5EffGBps;
    double active_bytes_per_tok_gb = 1.81875;
    double dense_and_shared_fraction = 0.30;
    double zipf_exponent = 0.72;
};

struct JointOptimizerResult {
    bool valid = false;
    bool iq2_rejected = false;
    bool kld_budget_satisfied = false;
    bool vram_cap_satisfied = false;

    std::uint32_t context_tokens = 0;
    double kld_budget = 0.0;

    double kv_cache_pool_mib = 0.0;
    double expert_cache_pool_mib = 0.0;
    double peak_vram_mib = 0.0;

    int total_experts = 0;
    int hot_full_precision_experts = 0;
    int cold_quant_vram_experts = 0;
    int total_vram_resident_experts = 0;
    int host_ram_experts = 0;
    JointColdQuantFormat selected_cold_quant = JointColdQuantFormat::Q4_K_Full;

    double pr16_delta_kld = 0.0;
    double k1_delta_kld = 0.0;
    double k2_delta_kld = 0.0;
    double total_delta_kld = 0.0;
    FixedBaselineKldTier kld_tier = FixedBaselineKldTier::Reject;

    double vram_hit_rate_baseline = 0.0;
    double vram_hit_rate_joint = 0.0;
    double baseline_tok_s = 0.0;
    double pr16_tok_s = 0.0;
    double joint_tok_s = 0.0;
    double speedup_vs_baseline = 1.0;
};

class JointKldSpeedOptimizer {
public:
    explicit JointKldSpeedOptimizer(ElasticVramConfig vram_cfg = ElasticVramConfig::from_env()) noexcept
        : rebalancer_(vram_cfg) {}

    static double zipf_hit_rate(int resident_experts, int total_experts, double s) noexcept {
        if (total_experts <= 0 || resident_experts <= 0) return 0.0;
        if (resident_experts >= total_experts) return 1.0;
        if (!std::isfinite(s) || s < 0.0 || s >= 1.0) return 0.0;
        const double num = std::pow(static_cast<double>(resident_experts), 1.0 - s);
        const double den = std::pow(static_cast<double>(total_experts), 1.0 - s);
        if (!std::isfinite(num) || !std::isfinite(den) || den <= 0.0) return 0.0;
        const double ratio = num / den;
        return std::isfinite(ratio) ? std::clamp(ratio, 0.0, 1.0) : 0.0;
    }

    static double estimate_k2_delta_kld(JointColdQuantFormat fmt, double cold_quant_traffic_share) noexcept {
        if (fmt == JointColdQuantFormat::Q4_K_Full) return 0.0;
        if (fmt == JointColdQuantFormat::IQ2_Forbidden) return std::numeric_limits<double>::infinity();
        if (!std::isfinite(cold_quant_traffic_share) || cold_quant_traffic_share <= 0.0) return 0.0;
        const double base_sensitivity = (fmt == JointColdQuantFormat::IQ3_M) ? 0.0019 : 0.0058;
        return base_sensitivity * std::clamp(cold_quant_traffic_share, 0.0, 1.0);
    }

    static double project_tok_s(double vram_hit_rate,
                                double pr16_gain,
                                double k1_cold_miss_reduction,
                                double active_gb,
                                double dense_frac,
                                double gddr6_gbps,
                                double ddr5_gbps) noexcept {
        if (!std::isfinite(gddr6_gbps) || !std::isfinite(ddr5_gbps) || !std::isfinite(active_gb) ||
            !std::isfinite(vram_hit_rate) || !std::isfinite(pr16_gain) ||
            !std::isfinite(k1_cold_miss_reduction) || !std::isfinite(dense_frac)) return 0.0;
        if (!(gddr6_gbps > 0.0) || !(ddr5_gbps > 0.0) || !(active_gb > 0.0)) return 0.0;
        const double safe_hit = std::clamp(vram_hit_rate, 0.0, 1.0);
        const double safe_dense = std::clamp(dense_frac, 0.0, 1.0);
        const double safe_k1 = std::clamp(k1_cold_miss_reduction, 0.0, 1.0);
        const double safe_pr16 = std::max(0.0, pr16_gain);
        const double routed_frac = 1.0 - safe_dense;
        const double gpu_gb = active_gb * (safe_dense + routed_frac * safe_hit);
        const double eff_cpu_miss_frac = routed_frac * (1.0 - safe_hit) * (1.0 - safe_k1);
        const double cpu_gb = active_gb * eff_cpu_miss_frac;

        const double t_gpu = gpu_gb / (gddr6_gbps * (1.0 + 0.06 * safe_pr16));
        const double t_cpu = cpu_gb / (ddr5_gbps * (1.0 + 0.22 * safe_pr16));
        const double overlap = (safe_pr16 > 0.0) ? 0.70 : 0.35;
        const double t_total = std::max(t_gpu, t_cpu) + (1.0 - overlap) * std::min(t_gpu, t_cpu);
        return (std::isfinite(t_total) && t_total > 1e-9) ? (1.0 / t_total) : 0.0;
    }

    JointOptimizerResult optimize(const JointOptimizerRequest& req) const noexcept {
        JointOptimizerResult res;
        res.context_tokens = req.context_tokens;
        res.kld_budget = req.kld_budget;

        if (req.enable_k2_mixed_cold_quant && !is_joint_cold_quant_allowed(req.requested_cold_quant)) {
            res.iq2_rejected = true;
            res.selected_cold_quant = JointColdQuantFormat::IQ2_Forbidden;
            res.total_delta_kld = 0.025;
            return res;
        }

        if (!std::isfinite(req.kld_budget) || req.kld_budget < 0.0) return res;

        const double effective_budget = std::clamp(req.kld_budget, 0.0, kFixedBaselineKldSilverCap);
        const ElasticVramPlan vram_plan = rebalancer_.plan_for_context(req.context_tokens);
        const ElasticVramConfig& cfg = rebalancer_.config();
        const double cap_mib = cfg.effective_safe_hip_cap_mib();
        if (!vram_plan.valid || cap_mib <= 0.0) return res;

        res.kv_cache_pool_mib = vram_plan.kv_cache_pool_mib;
        res.total_experts = vram_plan.total_experts;

        const int base_vram_experts = vram_plan.resident_experts;
        res.vram_hit_rate_baseline = zipf_hit_rate(base_vram_experts, res.total_experts, req.zipf_exponent);
        res.baseline_tok_s = project_tok_s(
            res.vram_hit_rate_baseline, 0.0, 0.0,
            req.active_bytes_per_tok_gb, req.dense_and_shared_fraction,
            req.gddr6_effective_gbps, req.cpu_ddr5_effective_gbps);

        const double pr16_gain = req.enable_pr16_zero_kld_pack ? 1.0 : 0.0;
        res.pr16_tok_s = project_tok_s(
            res.vram_hit_rate_baseline, pr16_gain, 0.0,
            req.active_bytes_per_tok_gb, req.dense_and_shared_fraction,
            req.gddr6_effective_gbps, req.cpu_ddr5_effective_gbps);

        const bool k1_active = req.enable_k1_cold_dynamic_topk && (kWaveLK1MeasuredDeltaKld <= effective_budget);
        res.k1_delta_kld = k1_active ? kWaveLK1MeasuredDeltaKld : 0.0;
        const double k1_miss_reduction = k1_active ? 0.18 : 0.0;

        const double remaining_kld_budget = std::max(0.0, effective_budget - res.k1_delta_kld);
        const double avail_expert_vram_mib = std::max(0.0, cfg.elastic_pool_total_mib() - vram_plan.kv_cache_pool_mib);
        const double full_mib = cfg.full_precision_expert_mib;

        int best_hot = base_vram_experts;
        int best_cold = 0;
        double best_k2_kld = 0.0;
        JointColdQuantFormat best_fmt = JointColdQuantFormat::Q4_K_Full;

        if (req.enable_k2_mixed_cold_quant &&
            req.requested_cold_quant != JointColdQuantFormat::Q4_K_Full &&
            req.requested_cold_quant != JointColdQuantFormat::IQ2_Forbidden &&
            remaining_kld_budget > 0.0) {
            const double cold_mib = full_mib * (joint_cold_quant_bpw(req.requested_cold_quant) / 4.85);
            if (!std::isfinite(cold_mib) || cold_mib <= 0.0) {
                // Skip invalid cold expert sizing to avoid div-by-zero / cast UB.
            } else {
            const double hot_frac = std::isfinite(req.hot_expert_preserve_fraction)
                ? std::clamp(req.hot_expert_preserve_fraction, 0.10, 1.0)
                : 1.0;
            const double min_hot_d = std::min(
                static_cast<double>(base_vram_experts),
                std::ceil(static_cast<double>(base_vram_experts) * hot_frac));
            const int min_hot = std::max(1, static_cast<int>(min_hot_d));

            int best_total_resident = base_vram_experts;
            for (int hot = min_hot; hot <= base_vram_experts; ++hot) {
                const double hot_vram = static_cast<double>(hot) * full_mib;
                if (hot_vram > avail_expert_vram_mib) continue;
                const double remain_mib = std::max(0.0, avail_expert_vram_mib - hot_vram);
                const double raw_cold = std::floor(remain_mib / cold_mib);
                const int cap_cold = std::max(0, res.total_experts - hot);
                int max_cold = 0;
                if (std::isinf(raw_cold) && raw_cold > 0.0) {
                    max_cold = cap_cold;
                } else if (std::isfinite(raw_cold) && raw_cold > 0.0) {
                    max_cold = static_cast<int>(std::min(static_cast<double>(cap_cold), raw_cold));
                }
                while (max_cold > 0 &&
                       (vram_plan.fixed_vram_mib + res.kv_cache_pool_mib +
                        hot_vram + static_cast<double>(max_cold) * cold_mib) > cap_mib) {
                    --max_cold;
                }
                if (max_cold <= 0) continue;
                const int cand_total = hot + max_cold;
                const double cold_mass = std::max(0.0,
                    zipf_hit_rate(cand_total, res.total_experts, req.zipf_exponent) -
                    zipf_hit_rate(hot, res.total_experts, req.zipf_exponent));
                const double cand_k2_kld = estimate_k2_delta_kld(req.requested_cold_quant, cold_mass);

                if (cand_k2_kld <= remaining_kld_budget + 1e-12 && cand_total > best_total_resident) {
                    best_total_resident = cand_total;
                    best_hot = hot;
                    best_cold = max_cold;
                    best_k2_kld = cand_k2_kld;
                    best_fmt = req.requested_cold_quant;
                }
            }
            }
        }

        const double cold_mib_final = full_mib * (joint_cold_quant_bpw(best_fmt) / 4.85);
        const auto fits_cap = [&](int hot, int cold) noexcept {
            return (vram_plan.fixed_vram_mib + res.kv_cache_pool_mib +
                    static_cast<double>(hot) * full_mib +
                    static_cast<double>(cold) * cold_mib_final) <= cap_mib;
        };
        while (best_cold > 0 && !fits_cap(best_hot, best_cold)) --best_cold;
        while (best_hot > 0 && !fits_cap(best_hot, best_cold)) --best_hot;

        res.hot_full_precision_experts = best_hot;
        res.cold_quant_vram_experts = best_cold;
        res.total_vram_resident_experts = best_hot + best_cold;
        res.host_ram_experts = std::max(0, res.total_experts - res.total_vram_resident_experts);
        res.selected_cold_quant = best_fmt;
        res.k2_delta_kld = best_k2_kld;

        res.expert_cache_pool_mib = static_cast<double>(best_hot) * full_mib +
                                    static_cast<double>(best_cold) * cold_mib_final;
        res.peak_vram_mib = vram_plan.fixed_vram_mib + res.kv_cache_pool_mib + res.expert_cache_pool_mib;

        res.total_delta_kld = res.pr16_delta_kld + res.k1_delta_kld + res.k2_delta_kld;
        res.kld_tier = classify_fixed_baseline_kld(res.total_delta_kld);

        res.vram_hit_rate_joint = zipf_hit_rate(res.total_vram_resident_experts, res.total_experts, req.zipf_exponent);
        res.joint_tok_s = project_tok_s(
            res.vram_hit_rate_joint, pr16_gain, k1_miss_reduction,
            req.active_bytes_per_tok_gb, req.dense_and_shared_fraction,
            req.gddr6_effective_gbps, req.cpu_ddr5_effective_gbps);
        res.speedup_vs_baseline = (res.baseline_tok_s > 1e-9) ? (res.joint_tok_s / res.baseline_tok_s) : 1.0;

        res.vram_cap_satisfied = (res.peak_vram_mib <= cap_mib) && (res.peak_vram_mib <= kRx7800XtHardVramCeilingMiB);
        res.kld_budget_satisfied = (res.total_delta_kld <= req.kld_budget + 1e-12) &&
                                   (res.kld_tier != FixedBaselineKldTier::Reject);
        res.valid = res.vram_cap_satisfied && res.kld_budget_satisfied && !res.iq2_rejected;
        return res;
    }

private:
    ElasticVramRebalancer rebalancer_;
};

}  // namespace strata::core

#endif  // STRATA_CORE_ELASTIC_VRAM_REBALANCER_HPP
