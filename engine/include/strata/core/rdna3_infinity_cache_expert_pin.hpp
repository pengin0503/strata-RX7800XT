#pragma once

// engine/include/strata/core/rdna3_infinity_cache_expert_pin.hpp
// Wave M Package M1: AMD Radeon RX 7800 XT (gfx1101) 64 MiB Infinity Cache (MALL)
// Lossless (Delta-KLD = 0.0) Cache-Policy Pinning & Non-Temporal Streaming Bypass.
// Strictly opt-in, default OFF via STRATA_RDNA3_MALL_PIN=1.

#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvRdna3MallPin = "STRATA_RDNA3_MALL_PIN";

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

class Rdna3InfinityCacheExpertPinPlanner {
public:
    explicit Rdna3InfinityCacheExpertPinPlanner(Rdna3MallConfig config = Rdna3MallConfig{}) noexcept
        : config_(config) {
        const uint64_t hard_cap = (config_.total_mall_bytes == kRx7800XtMallTotalBytes)
                                      ? std::min(config_.total_mall_bytes, kRx7800XtSafeMallPinCapBytes)
                                      : config_.total_mall_bytes;
        if (config_.safe_pin_budget_bytes > hard_cap) {
            config_.safe_pin_budget_bytes = hard_cap;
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
        summary.baseline_gddr6_bw_gbs = config_.gddr6_bandwidth_gbs;
        summary.effective_aggregate_bw_gbs = config_.gddr6_bandwidth_gbs;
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

        std::vector<std::size_t> order(tensors.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            const auto& ta = tensors[a];
            const auto& tb = tensors[b];
            const uint8_t pa = role_priority(ta.role);
            const uint8_t pb = role_priority(tb.role);
            if (pa != pb) return pa < pb;
            const double proba = sanitize_prob(ta.access_probability);
            const double probb = sanitize_prob(tb.access_probability);
            if (proba != probb) return proba > probb;
            if (ta.size_bytes != tb.size_bytes) return ta.size_bytes < tb.size_bytes;
            return ta.tensor_id < tb.tensor_id;
        });

        uint64_t used_mall_bytes = 0;
        double total_read_bytes = 0.0;
        double mall_hit_bytes = 0.0;

        for (std::size_t idx : order) {
            const auto& t = tensors[idx];
            const double expected_read =
                static_cast<double>(t.size_bytes) * sanitize_prob(t.access_probability);
            total_read_bytes += expected_read;

            const bool eligible_for_pin =
                (t.role != TensorRole::ColdInfrequentWeight) &&
                (t.size_bytes > 0) &&
                (t.size_bytes <= config_.safe_pin_budget_bytes - used_mall_bytes);

            if (eligible_for_pin) {
                used_mall_bytes += t.size_bytes;
                mall_hit_bytes += expected_read;
                summary.pinned_tensor_count += 1;
                summary.assignments[idx] = make_assignment(t, MallCachePolicy::TemporalMallPin, true);
            } else {
                const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
                summary.bypassed_bytes = (t.size_bytes > max_u64 - summary.bypassed_bytes)
                                             ? max_u64
                                             : (summary.bypassed_bytes + t.size_bytes);
                summary.bypassed_tensor_count += 1;
                summary.assignments[idx] = make_assignment(t, MallCachePolicy::NonTemporalBypass, false);
            }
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
