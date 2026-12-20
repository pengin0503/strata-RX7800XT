#pragma once

// engine/include/strata/core/rdna3_infinity_cache_expert_pin.hpp
// Wave M Package M1: AMD Radeon RX 7800 XT (gfx1101) 64 MiB Infinity Cache (MALL)
// Lossless (Delta-KLD = 0.0) Cache-Policy Pinning & Non-Temporal Streaming Bypass.
// Strictly opt-in, default OFF via STRATA_RDNA3_MALL_PIN=1.
// Optional latency-weighted placement & per-layer residency floor via STRATA_LEARNED_EXPERT_PLACEMENT=1.

#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvRdna3MallPin = "STRATA_RDNA3_MALL_PIN";
inline constexpr const char* kEnvRdna3MallLearnedPlacement = "STRATA_LEARNED_EXPERT_PLACEMENT";

#ifndef STRATA_CORE_KMIB_DEFINED
#define STRATA_CORE_KMIB_DEFINED
inline constexpr uint64_t kMiB = 1024ULL * 1024ULL;
#endif
#ifndef STRATA_CORE_KRX7800XT_MALL_TOTAL_BYTES_DEFINED
#define STRATA_CORE_KRX7800XT_MALL_TOTAL_BYTES_DEFINED
inline constexpr uint64_t kRx7800XtMallTotalBytes = kRdna3MallBytes;
#endif
inline constexpr uint64_t kRx7800XtSafeMallPinCapBytes = 52ULL * kMiB;
inline constexpr uint64_t kRx7800XtDefaultMallPinBudgetBytes = 48ULL * kMiB;
inline constexpr uint64_t kRx7800XtSafeHipVramCapMiB = static_cast<uint64_t>(opt::kRx7800XtSafeHipCapMiB);
inline constexpr double kRx7800XtGddr6BandwidthGBs = 624.0;
inline constexpr double kRx7800XtMallEffectiveBandwidthGBs = 2100.0;

enum class MallCachePolicy : uint8_t {
    DefaultUnhinted = 0,
    TemporalMallPin = 1,
    NonTemporalBypass = 2
};

struct Rdna3CacheFlags {
    uint8_t glc = 0;
    uint8_t slc = 0;
    bool bypass_mall = false;
};

inline constexpr Rdna3CacheFlags cache_flags_for(MallCachePolicy policy) noexcept {
    return (policy == MallCachePolicy::NonTemporalBypass)
               ? Rdna3CacheFlags{0, 1, true}
               : Rdna3CacheFlags{0, 0, false};
}

enum class TensorRole : uint8_t {
    SharedExpert = 0,
    RouterWeights = 1,
    AttentionQkvO = 2,
    RoutedExpert = 3,
    ColdInfrequentWeight = 4
};

inline constexpr uint8_t role_priority(TensorRole role) noexcept {
    const auto v = static_cast<uint8_t>(role);
    return (v <= 4U) ? v : 4U;
}

struct MallTensorDescriptor {
    uint32_t tensor_id = 0;
    uint32_t layer_id = 0;
    TensorRole role = TensorRole::RoutedExpert;
    uint64_t size_bytes = 0;
    double access_probability = 0.0;
    double miss_latency_us = 1.0;
};

struct MallPolicyAssignment {
    uint32_t tensor_id = 0;
    uint32_t layer_id = 0;
    TensorRole role = TensorRole::RoutedExpert;
    uint64_t size_bytes = 0;
    MallCachePolicy policy = MallCachePolicy::DefaultUnhinted;
    Rdna3CacheFlags flags{};
    bool pinned_in_mall = false;
};

struct Rdna3MallConfig {
    uint64_t total_mall_bytes = kRx7800XtMallTotalBytes;
    uint64_t safe_pin_budget_bytes = kRx7800XtDefaultMallPinBudgetBytes;
    uint64_t safe_hip_vram_cap_mib = kRx7800XtSafeHipVramCapMiB;
    double gddr6_bandwidth_gbs = kRx7800XtGddr6BandwidthGBs;
    double mall_bandwidth_gbs = kRx7800XtMallEffectiveBandwidthGBs;
    double decode_memory_bound_fraction = 0.85;
    uint32_t per_layer_residency_floor = 0;
    bool use_learned_placement = false;
};

struct MallPlanSummary {
    bool enabled = false;
    double delta_kld = 0.0;
    uint64_t total_mall_bytes = kRx7800XtMallTotalBytes;
    uint64_t mall_pin_budget_bytes = kRx7800XtDefaultMallPinBudgetBytes;
    uint64_t reserved_activation_kv_bytes = 0;
    uint64_t pinned_working_set_bytes = 0;
    uint64_t bypassed_bytes = 0;
    std::size_t pinned_tensor_count = 0;
    std::size_t bypassed_tensor_count = 0;
    double expected_bytes_read_per_token = 0.0;
    double mall_hit_bytes_per_token = 0.0;
    double mall_traffic_fraction = 0.0;
    double baseline_gddr6_bw_gbs = kRx7800XtGddr6BandwidthGBs;
    double effective_aggregate_bw_gbs = kRx7800XtGddr6BandwidthGBs;
    double bandwidth_uplift_ratio = 1.0;
    double mtp_off_decode_speedup = 1.0;
    std::vector<MallPolicyAssignment> assignments;
};

inline bool is_rdna3_mall_pin_enabled() noexcept {
    return env_flag_enabled(kEnvRdna3MallPin);
}

inline bool is_rdna3_mall_learned_placement_enabled() noexcept {
    return env_flag_enabled(kEnvRdna3MallLearnedPlacement);
}

inline double mall_latency_weighted_utility(double access_probability, double miss_latency_us,
                                            uint64_t size_bytes) noexcept {
    if (!std::isfinite(access_probability) || !std::isfinite(miss_latency_us) ||
        access_probability <= 0.0 || miss_latency_us <= 0.0 || size_bytes == 0u) {
        return 0.0;
    }
    const double prob = std::clamp(access_probability, 0.0, 1.0);
    const double util = (prob * miss_latency_us) / static_cast<double>(size_bytes);
    return std::isfinite(util) ? util : 0.0;
}

class Rdna3InfinityCacheExpertPinPlanner {
public:
    explicit Rdna3InfinityCacheExpertPinPlanner(Rdna3MallConfig config = Rdna3MallConfig{}) noexcept
        : config_(config) {
        const uint64_t hard_cap = (std::min)(config_.total_mall_bytes, kRx7800XtSafeMallPinCapBytes);
        if (config_.safe_pin_budget_bytes > hard_cap) {
            config_.safe_pin_budget_bytes = hard_cap;
        }
        constexpr uint64_t kDisplayVramCapMiB = 15360ULL;
        if (config_.safe_hip_vram_cap_mib == 0u || config_.safe_hip_vram_cap_mib > kDisplayVramCapMiB) {
            config_.safe_hip_vram_cap_mib = (std::min)(kRx7800XtSafeHipVramCapMiB, kDisplayVramCapMiB);
        }
    }

    const Rdna3MallConfig& config() const noexcept { return config_; }

    MallPlanSummary plan(const std::vector<MallTensorDescriptor>& tensors) const {
        return plan_with_gate(tensors, is_rdna3_mall_pin_enabled());
    }

    MallPlanSummary plan_with_gate(const std::vector<MallTensorDescriptor>& tensors,
                                   bool enabled) const {
        MallPlanSummary summary{};
        summary.enabled = enabled;
        summary.total_mall_bytes = config_.total_mall_bytes;
        summary.mall_pin_budget_bytes = config_.safe_pin_budget_bytes;
        summary.reserved_activation_kv_bytes = config_.total_mall_bytes - config_.safe_pin_budget_bytes;
        const double safe_gddr6_bw =
            (std::isfinite(config_.gddr6_bandwidth_gbs) && config_.gddr6_bandwidth_gbs > 0.0)
                ? config_.gddr6_bandwidth_gbs
                : kRx7800XtGddr6BandwidthGBs;
        summary.baseline_gddr6_bw_gbs = safe_gddr6_bw;
        summary.effective_aggregate_bw_gbs = safe_gddr6_bw;
        summary.assignments.resize(tensors.size());

        auto make_assignment = [](const MallTensorDescriptor& t, MallCachePolicy policy, bool pinned) {
            return MallPolicyAssignment{
                t.tensor_id, t.layer_id, t.role, t.size_bytes,
                policy, cache_flags_for(policy), pinned};
        };

        auto sanitize_prob = [](double p) noexcept {
            return std::isfinite(p) ? std::clamp(p, 0.0, 1.0) : 0.0;
        };

        if (!enabled) {
            for (std::size_t i = 0; i < tensors.size(); ++i) {
                const auto& t = tensors[i];
                summary.expected_bytes_read_per_token +=
                    static_cast<double>(t.size_bytes) * sanitize_prob(t.access_probability);
                summary.assignments[i] = make_assignment(t, MallCachePolicy::DefaultUnhinted, false);
            }
            return summary;
        }

        const bool learned_placement =
            config_.use_learned_placement || is_rdna3_mall_learned_placement_enabled();

        // Precompute sort keys in O(N) to avoid redundant utility/isfinite/clamp work in O(N log N) comparisons.
        struct ScoredTensor {
            std::size_t idx;
            uint32_t tensor_id;
            uint32_t layer_id;
            uint64_t size_bytes;
            double utility;
            double prob;
            uint8_t prio;
        };
        std::vector<ScoredTensor> scored;
        scored.reserve(tensors.size());
        uint32_t max_layer_id = 0u;
        for (std::size_t i = 0; i < tensors.size(); ++i) {
            const auto& t = tensors[i];
            const double p = sanitize_prob(t.access_probability);
            const double u = learned_placement
                                 ? mall_latency_weighted_utility(p, t.miss_latency_us, t.size_bytes)
                                 : 0.0;
            if (t.layer_id > max_layer_id) max_layer_id = t.layer_id;
            scored.push_back(ScoredTensor{i, t.tensor_id, t.layer_id, t.size_bytes, u, p, role_priority(t.role)});
        }
        std::sort(scored.begin(), scored.end(), [&](const ScoredTensor& a, const ScoredTensor& b) noexcept {
            if (a.prio != b.prio) return a.prio < b.prio;
            if (learned_placement && a.utility != b.utility) return a.utility > b.utility;
            if (a.prob != b.prob) return a.prob > b.prob;
            if (a.size_bytes != b.size_bytes) return a.size_bytes < b.size_bytes;
            return a.tensor_id < b.tensor_id;
        });

        uint64_t used_mall_bytes = 0;
        double total_read_bytes = 0.0;
        double mall_hit_bytes = 0.0;
        std::vector<uint8_t> decided(tensors.size(), 0u);

        auto try_pin = [&](const ScoredTensor& st) -> bool {
            const auto& t = tensors[st.idx];
            const bool eligible_for_pin =
                (t.role != TensorRole::ColdInfrequentWeight) &&
                (st.size_bytes > 0) &&
                (st.size_bytes <= config_.safe_pin_budget_bytes - used_mall_bytes);
            if (!eligible_for_pin) return false;
            const double expected_read = static_cast<double>(st.size_bytes) * st.prob;
            used_mall_bytes += st.size_bytes;
            mall_hit_bytes += expected_read;
            total_read_bytes += expected_read;
            summary.pinned_tensor_count += 1;
            summary.assignments[st.idx] = make_assignment(t, MallCachePolicy::TemporalMallPin, true);
            decided[st.idx] = 1u;
            return true;
        };

        // Pass 1 (learned placement with round-robin per-layer floor): every layer gets its 1st
        // pinned tensor before any layer claims a 2nd floor slot, strictly honoring <= 52 MiB MALL.
        if (learned_placement && config_.per_layer_residency_floor > 0u) {
            const bool use_flat = (max_layer_id < 4096u);
            std::vector<uint32_t> flat_layer_pinned(use_flat ? static_cast<std::size_t>(max_layer_id) + 1u : 0u, 0u);
            std::unordered_map<uint32_t, uint32_t> map_layer_pinned;
            for (uint32_t level = 0u; level < config_.per_layer_residency_floor; ++level) {
                bool placed_in_level = false;
                for (const auto& st : scored) {
                    if (decided[st.idx] != 0u) continue;
                    const auto& t = tensors[st.idx];
                    if (t.role == TensorRole::ColdInfrequentWeight || st.size_bytes == 0u) continue;
                    uint32_t& count = use_flat ? flat_layer_pinned[st.layer_id] : map_layer_pinned[st.layer_id];
                    if (count > level) continue;
                    if (try_pin(st)) {
                        ++count;
                        placed_in_level = true;
                    }
                }
                if (!placed_in_level) break;
            }
        }

        // Pass 2: fill remaining <= 52 MiB MALL budget in utility/priority order; bypass the rest.
        for (const auto& st : scored) {
            const std::size_t idx = st.idx;
            if (decided[idx] != 0u) continue;
            if (try_pin(st)) continue;

            const auto& t = tensors[idx];
            const double expected_read = static_cast<double>(st.size_bytes) * st.prob;
            total_read_bytes += expected_read;
            const uint64_t max_u64 = (std::numeric_limits<uint64_t>::max)();
            summary.bypassed_bytes = (t.size_bytes > max_u64 - summary.bypassed_bytes)
                                         ? max_u64
                                         : (summary.bypassed_bytes + t.size_bytes);
            summary.bypassed_tensor_count += 1;
            summary.assignments[idx] = make_assignment(t, MallCachePolicy::NonTemporalBypass, false);
            decided[idx] = 1u;
        }

        summary.pinned_working_set_bytes = used_mall_bytes;
        summary.expected_bytes_read_per_token = total_read_bytes;
        summary.mall_hit_bytes_per_token = mall_hit_bytes;

        if (total_read_bytes > 0.0 && std::isfinite(total_read_bytes) &&
            std::isfinite(config_.mall_bandwidth_gbs) && config_.mall_bandwidth_gbs > 0.0 &&
            std::isfinite(config_.gddr6_bandwidth_gbs) && config_.gddr6_bandwidth_gbs > 0.0) {
            summary.mall_traffic_fraction = std::clamp(mall_hit_bytes / total_read_bytes, 0.0, 1.0);
            const double inv_eff_bw =
                (summary.mall_traffic_fraction / config_.mall_bandwidth_gbs) +
                ((1.0 - summary.mall_traffic_fraction) / config_.gddr6_bandwidth_gbs);
            if (std::isfinite(inv_eff_bw) && inv_eff_bw > 0.0) {
                summary.effective_aggregate_bw_gbs = 1.0 / inv_eff_bw;
                summary.bandwidth_uplift_ratio =
                    summary.effective_aggregate_bw_gbs / config_.gddr6_bandwidth_gbs;
                if (std::isfinite(summary.bandwidth_uplift_ratio) && summary.bandwidth_uplift_ratio > 0.0) {
                    const double mem_frac = std::isfinite(config_.decode_memory_bound_fraction)
                                                ? std::clamp(config_.decode_memory_bound_fraction, 0.0, 1.0)
                                                : 0.0;
                    const double denom = (1.0 - mem_frac) + (mem_frac / summary.bandwidth_uplift_ratio);
                    if (std::isfinite(denom) && denom > 0.0) {
                        summary.mtp_off_decode_speedup = 1.0 / denom;
                    }
                }
            }
        }
        return summary;
    }

private:
    Rdna3MallConfig config_;
};

}  // namespace strata::core
