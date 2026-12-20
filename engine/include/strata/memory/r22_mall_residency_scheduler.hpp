#pragma once

#include "strata/common/rx7800xt_os_mem_guard.hpp"

#include <cmath>
#include <cerrno>
#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace strata::memory::r22 {

// ============================================================================
// R22 Lane 05 — Track A Exact (Delta-KLD = 0.0, Default-OFF Opt-In)
// AMD Radeon RX 7800 XT (gfx1101) 64 MiB MALL Cache-Residency Pinning &
// Non-Temporal Streaming-Bypass Scheduler
//
// Hardware constants (gfx1101 / RDNA 3):
//   - MALL Infinity Cache: 64 MiB (67,108,864 bytes)
//   - Default Pinning Cap: 56 MiB (58,720,256 bytes) -> 8 MiB headroom
//   - GDDR6 Bandwidth:     624.0 GB/s raw / 540.0 GB/s empirical sustained
//   - VRAM Capacity:       16 GiB (STRATA_HIP_SAFE_CAP_MIB=15872)
//
// Hard Invariants:
//   - Track A: pure cache-policy placement (Delta-KLD == 0.0, bit-exact).
//   - Default-OFF opt-in: STRATA_R22_MALL_RESIDENCY_PLAN=0.
//   - Zero static-cached getenv, zero raw atoi(getenv), zero unchecked DPP.
//   - alignas(16) on all structs.
// ============================================================================

inline constexpr uint64_t kKiB = 1024ULL;
using strata::common::kMiB;
inline constexpr uint64_t kMallTotalBytes = 64ULL * kMiB;
inline constexpr uint64_t kDefaultMallCapBytes = 56ULL * kMiB;
inline constexpr uint64_t kDefaultMinHeadroomBytes = 8ULL * kMiB;
inline constexpr uint64_t kMallCacheLineBytes = 64ULL;
inline constexpr uint64_t kKnapsackGranuleBytes = 64ULL * kKiB;  // 64 KiB DP quantum
inline constexpr double kGddr6RawBandwidthGBs = 624.0;
inline constexpr double kGddr6EmpBandwidthGBs = 540.0;
inline constexpr double kDecimalMB = 1'000'000.0;

enum class TensorCategory : uint8_t {
    // Hot-resident candidates (high temporal reuse across layers/tokens)
    GdnRecurrentState = 0,
    RouterWeights = 1,
    PleHotCache = 2,
    QsaRecentKvWindow = 3,
    SharedActivations = 4,
    HotMoEExperts = 5,

    // Non-temporal streaming tensors (MUST bypass MALL to prevent eviction)
    ColdRoutedMoEWeights = 6,
    HcWeights = 7,
    ColdKvCache = 8,
    OutputHeadStreaming = 9,
};

enum class CachePolicy : uint8_t {
    // Fallback when scheduler is disabled (STRATA_R22_MALL_RESIDENCY_PLAN=0)
    DefaultCoherent = 0,
    // Keep resident in 64 MiB MALL (temporal reuse, allocated within 56 MiB cap)
    PinMallResident = 1,
    // Non-temporal streaming bypass (NT=1, GLC=0, SLC=0): NEVER evicts hot MALL lines
    StreamBypassMall = 2,
};

enum class DecodeRegime : uint8_t {
    T1 = 0,
    T3 = 1,
    Decode32K = 2,
};

constexpr bool is_streaming_category(TensorCategory cat) noexcept {
    switch (cat) {
        case TensorCategory::ColdRoutedMoEWeights:
        case TensorCategory::HcWeights:
        case TensorCategory::ColdKvCache:
        case TensorCategory::OutputHeadStreaming:
            return true;
        default:
            return false;
    }
}

constexpr const char* category_name(TensorCategory cat) noexcept {
    switch (cat) {
        case TensorCategory::GdnRecurrentState: return "GDN_RECURRENT_STATE";
        case TensorCategory::RouterWeights: return "ROUTER_WEIGHTS";
        case TensorCategory::PleHotCache: return "PLE_HOT_CACHE";
        case TensorCategory::QsaRecentKvWindow: return "QSA_RECENT_KV_WINDOW";
        case TensorCategory::SharedActivations: return "SHARED_ACTIVATIONS";
        case TensorCategory::HotMoEExperts: return "HOT_MOE_EXPERTS";
        case TensorCategory::ColdRoutedMoEWeights: return "COLD_ROUTED_MOE_WEIGHTS";
        case TensorCategory::HcWeights: return "HC_WEIGHTS";
        case TensorCategory::ColdKvCache: return "COLD_KV_CACHE";
        case TensorCategory::OutputHeadStreaming: return "OUTPUT_HEAD_STREAMING";
    }
    return "UNKNOWN";
}

constexpr const char* policy_name(CachePolicy p) noexcept {
    switch (p) {
        case CachePolicy::DefaultCoherent: return "DEFAULT_COHERENT";
        case CachePolicy::PinMallResident: return "PIN_MALL_RESIDENT";
        case CachePolicy::StreamBypassMall: return "STREAM_BYPASS_MALL";
    }
    return "UNKNOWN";
}

constexpr const char* regime_name(DecodeRegime r) noexcept {
    switch (r) {
        case DecodeRegime::T1: return "T1";
        case DecodeRegime::T3: return "T3";
        case DecodeRegime::Decode32K: return "32K_DECODE";
    }
    return "UNKNOWN";
}

// RDNA3 (gfx1101) cache-hint modifier descriptor emitted to HIP/GCN memory ops.
struct alignas(16) Gfx11CacheHint {
    uint8_t glc = 0;          // Globally Coherent (0 for MALL/L2 normal or NT)
    uint8_t slc = 0;          // System Level Coherent (0 for normal or NT bypass)
    uint8_t dlc = 0;          // Device Level Coherent (0)
    uint8_t nt = 0;           // Non-Temporal streaming hint (1 = bypass MALL allocation)
    uint8_t mall_bypass = 0;  // 1 = explicit MALL bypass, 0 = MALL allocate/pin
    uint8_t reserved[11] = {};

    bool operator==(const Gfx11CacheHint& other) const noexcept = default;
};

constexpr Gfx11CacheHint cache_hint_for_policy(CachePolicy policy) noexcept {
    Gfx11CacheHint h{};
    switch (policy) {
        case CachePolicy::PinMallResident:
            h.glc = 0;
            h.slc = 0;
            h.dlc = 0;
            h.nt = 0;
            h.mall_bypass = 0;
            break;
        case CachePolicy::StreamBypassMall:
            // Non-temporal streaming bypass (NT=1, GLC=0, SLC=0) so streaming
            // cold MoE / HC / cold KV reads never evict pinned hot MALL lines.
            h.glc = 0;
            h.slc = 0;
            h.dlc = 0;
            h.nt = 1;
            h.mall_bypass = 1;
            break;
        case CachePolicy::DefaultCoherent:
        default:
            h.glc = 0;
            h.slc = 0;
            h.dlc = 0;
            h.nt = 0;
            h.mall_bypass = 0;
            break;
    }
    return h;
}

struct alignas(16) MallResidencyConfig {
    // Default-OFF opt-in (STRATA_R22_MALL_RESIDENCY_PLAN=0).
    bool enabled = false;
    // Enforce strict priority-tier ordering before maximizing residual byte savings.
    bool strict_priority_tiers = true;
    // Enforce non-temporal bypass on overflowed hot candidates as well as cold streams.
    bool bypass_unpinned_hot_candidates = true;
    uint8_t pad0 = 0;

    uint32_t granule_bytes = static_cast<uint32_t>(kKnapsackGranuleBytes);
    uint64_t mall_total_bytes = kMallTotalBytes;
    uint64_t mall_cap_bytes = kDefaultMallCapBytes;          // Default 56 MiB
    uint64_t min_headroom_bytes = kDefaultMinHeadroomBytes;  // Default 8 MiB
    double gddr6_raw_bw_gbs = kGddr6RawBandwidthGBs;
    double gddr6_emp_bw_gbs = kGddr6EmpBandwidthGBs;
};

struct alignas(16) TensorResidencySpec {
    uint32_t tensor_id = 0;
    TensorCategory category = TensorCategory::SharedActivations;
    // Lower tier number = higher residency priority (0 = highest).
    uint8_t priority_tier = 2;
    bool force_streaming_bypass = false;
    uint8_t pad0 = 0;

    // Footprint in bytes (aligned up to 64-byte cacheline for accounting).
    uint64_t size_bytes = 0;
    // Total logical bytes accessed per decoded token (reads + writes).
    uint64_t per_token_access_bytes = 0;
    // Expected MALL miss rate under unpinned baseline LRU/PLRU thrashing [0, 1].
    double baseline_miss_rate = 0.95;
    // Expected MALL miss rate when pinned with streaming bypass active [0, 1].
    double pinned_miss_rate = 0.02;

    uint64_t aligned_size_bytes() const noexcept {
        if (size_bytes == 0) {
            return 0;
        }
        const uint64_t rem = size_bytes % kMallCacheLineBytes;
        if (rem == 0) {
            return size_bytes;
        }
        const uint64_t pad = kMallCacheLineBytes - rem;
        if (size_bytes > (std::numeric_limits<uint64_t>::max)() - pad) {
            return (std::numeric_limits<uint64_t>::max)();
        }
        return size_bytes + pad;
    }

    bool must_bypass() const noexcept {
        return force_streaming_bypass || is_streaming_category(category);
    }

    double baseline_gddr6_bytes_per_token() const noexcept {
        const double mr = std::isfinite(baseline_miss_rate)
            ? std::clamp(baseline_miss_rate, 0.0, 1.0)
            : 0.0;
        return static_cast<double>(per_token_access_bytes) * mr;
    }

    double pinned_gddr6_bytes_per_token() const noexcept {
        const double mr = std::isfinite(pinned_miss_rate)
            ? std::clamp(pinned_miss_rate, 0.0, 1.0)
            : 0.0;
        return static_cast<double>(per_token_access_bytes) * mr;
    }

    double saved_gddr6_bytes_per_token_if_pinned() const noexcept {
        if (must_bypass() || size_bytes == 0 || per_token_access_bytes == 0) {
            return 0.0;
        }
        const double delta =
            baseline_gddr6_bytes_per_token() - pinned_gddr6_bytes_per_token();
        return delta > 0.0 ? delta : 0.0;
    }
};

struct alignas(16) TensorResidencyAssignment {
    uint32_t tensor_id = 0;
    TensorCategory category = TensorCategory::SharedActivations;
    CachePolicy policy = CachePolicy::DefaultCoherent;
    uint8_t priority_tier = 0;
    uint8_t is_pinned = 0;
    uint64_t aligned_size_bytes = 0;
    double saved_gddr6_bytes_per_token = 0.0;
    Gfx11CacheHint hint{};
};

struct alignas(16) ThrashInvariantReport {
    bool all_passed = false;
    bool cap_within_total = false;
    bool pinned_within_cap = false;
    bool headroom_satisfied = false;
    bool zero_streaming_pollution = false;
    bool zero_unpinned_thrash = false;
    bool delta_kld_zero = true;
    uint8_t pad0 = 0;

    uint64_t total_pinned_bytes = 0;
    uint64_t effective_cap_bytes = 0;
    uint64_t headroom_bytes = 0;
    uint32_t streaming_bypass_count = 0;
    uint32_t pinned_count = 0;
    uint32_t demoted_hot_count = 0;
    uint32_t pad1 = 0;
};

struct alignas(16) Gddr6TrafficModel {
    DecodeRegime regime = DecodeRegime::T1;
    uint8_t scheduler_enabled = 0;
    uint8_t pad0[6] = {};

    double baseline_dram_mb_per_tok = 0.0;
    double saved_dram_mb_per_tok = 0.0;
    double scheduled_dram_mb_per_tok = 0.0;
    double traffic_reduction_pct = 0.0;

    double baseline_raw_tok_s = 0.0;
    double scheduled_raw_tok_s = 0.0;
    double baseline_emp_tok_s = 0.0;
    double scheduled_emp_tok_s = 0.0;
    double emp_speedup_ratio = 1.0;

    uint64_t pinned_mall_bytes = 0;
    uint64_t streaming_bypass_bytes = 0;
};

struct alignas(16) MallSchedulePlan {
    bool enabled = false;
    bool valid_config = true;
    uint8_t pad0[6] = {};

    uint64_t mall_total_bytes = kMallTotalBytes;
    uint64_t mall_cap_bytes = kDefaultMallCapBytes;
    uint64_t total_pinned_bytes = 0;
    uint64_t headroom_bytes = kMallTotalBytes;
    uint64_t total_streaming_bytes = 0;
    double total_saved_gddr6_bytes_per_token = 0.0;

    ThrashInvariantReport invariants{};
    std::vector<TensorResidencyAssignment> assignments;
};

// Safe dynamic environment parsing (zero static-cached getenv, zero atoi(getenv)).
namespace detail {

inline bool parse_env_bool(const char* raw, bool default_val) noexcept {
    if (raw == nullptr || raw[0] == '\0') {
        return default_val;
    }
    std::string s;
    for (const char* p = raw; *p != '\0'; ++p) {
        if (!std::isspace(static_cast<unsigned char>(*p))) {
            s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
        }
    }
    if (s == "1" || s == "true" || s == "on" || s == "yes") {
        return true;
    }
    if (s == "0" || s == "false" || s == "off" || s == "no") {
        return false;
    }
    return default_val;
}

inline uint64_t parse_env_u64(const char* raw, uint64_t default_val) noexcept {
    if (raw == nullptr || raw[0] == '\0') {
        return default_val;
    }
    while (*raw != '\0' && std::isspace(static_cast<unsigned char>(*raw))) {
        ++raw;
    }
    if (*raw == '\0' || *raw == '-') {
        return default_val;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long val = std::strtoull(raw, &end, 10);
    if (errno == ERANGE || end == raw) {
        return default_val;
    }
    while (*end != '\0') {
        if (!std::isspace(static_cast<unsigned char>(*end))) {
            return default_val;
        }
        ++end;
    }
    return static_cast<uint64_t>(val);
}

inline uint64_t ceil_div_u64(uint64_t a, uint64_t b) noexcept {
    if (b == 0ULL) {
        return 0ULL;
    }
    if (a == 0ULL) {
        return 0ULL;
    }
    return 1ULL + (a - 1ULL) / b;
}

}  // namespace detail

// Reads runtime configuration dynamically from environment variables.
// Default-OFF: STRATA_R22_MALL_RESIDENCY_PLAN=0.
// Optional override: STRATA_R22_MALL_CAP_MIB (clamped to [0, 56] MiB when headroom=8 MiB).
inline MallResidencyConfig load_config_from_env() noexcept {
    MallResidencyConfig cfg{};
    cfg.enabled = detail::parse_env_bool(
        std::getenv("STRATA_R22_MALL_RESIDENCY_PLAN"), false);

    const uint64_t cap_mib = detail::parse_env_u64(
        std::getenv("STRATA_R22_MALL_CAP_MIB"),
        kDefaultMallCapBytes / kMiB);
    const uint64_t max_safe_mib =
        (cfg.mall_total_bytes - cfg.min_headroom_bytes) / kMiB;
    const uint64_t clamped_mib = (std::min)(cap_mib, max_safe_mib);
    cfg.mall_cap_bytes = clamped_mib * kMiB;
    return cfg;
}

class MallResidencyScheduler {
public:
    explicit MallResidencyScheduler(MallResidencyConfig config = {}) noexcept
        : config_(config) {}

    const MallResidencyConfig& config() const noexcept { return config_; }

    // Verifies all thrash-avoidance invariants on a computed schedule plan.
    static ThrashInvariantReport verify_thrash_avoidance_invariants(
        const MallResidencyConfig& cfg,
        const std::vector<TensorResidencyAssignment>& assignments) noexcept {
        ThrashInvariantReport rep{};
        rep.delta_kld_zero = true;

        const bool cap_fits_total =
            (cfg.mall_cap_bytes <= cfg.mall_total_bytes) &&
            (cfg.min_headroom_bytes <= cfg.mall_total_bytes) &&
            (cfg.mall_cap_bytes <= cfg.mall_total_bytes - cfg.min_headroom_bytes);
        rep.cap_within_total = cap_fits_total;
        rep.effective_cap_bytes =
            cap_fits_total ? cfg.mall_cap_bytes
                           : (cfg.mall_total_bytes > cfg.min_headroom_bytes
                                  ? cfg.mall_total_bytes - cfg.min_headroom_bytes
                                  : 0ULL);

        uint64_t pinned_bytes = 0;
        bool zero_stream_pollute = true;
        bool zero_unpinned_thrash = true;
        bool pinned_overflow = false;

        for (const auto& a : assignments) {
            const bool stream_cat = is_streaming_category(a.category);
            if (a.is_pinned != 0) {
                ++rep.pinned_count;
                if (a.aligned_size_bytes > (std::numeric_limits<uint64_t>::max)() - pinned_bytes) {
                    pinned_bytes = (std::numeric_limits<uint64_t>::max)();
                    pinned_overflow = true;
                } else {
                    pinned_bytes += a.aligned_size_bytes;
                }
                if (stream_cat || a.policy != CachePolicy::PinMallResident ||
                    a.hint.nt != 0 || a.hint.mall_bypass != 0) {
                    zero_stream_pollute = false;
                }
            } else if (stream_cat) {
                ++rep.streaming_bypass_count;
                if (cfg.enabled) {
                    if (a.policy != CachePolicy::StreamBypassMall ||
                        a.hint.nt != 1 || a.hint.glc != 0 || a.hint.slc != 0 ||
                        a.hint.mall_bypass != 1) {
                        zero_stream_pollute = false;
                    }
                }
            } else {
                // Hot candidate that was not pinned.
                if (cfg.enabled) {
                    ++rep.demoted_hot_count;
                    if (cfg.bypass_unpinned_hot_candidates) {
                        if (a.policy != CachePolicy::StreamBypassMall ||
                            a.hint.nt != 1 || a.hint.mall_bypass != 1) {
                            zero_unpinned_thrash = false;
                        }
                    }
                }
            }
        }

        rep.total_pinned_bytes = pinned_bytes;
        rep.pinned_within_cap = !pinned_overflow && (pinned_bytes <= rep.effective_cap_bytes);
        rep.headroom_bytes = (!pinned_overflow && pinned_bytes <= cfg.mall_total_bytes)
                                 ? (cfg.mall_total_bytes - pinned_bytes)
                                 : 0ULL;
        rep.headroom_satisfied = (rep.headroom_bytes >= cfg.min_headroom_bytes);
        rep.zero_streaming_pollution = zero_stream_pollute;
        rep.zero_unpinned_thrash = zero_unpinned_thrash;

        if (!cfg.enabled) {
            // Disabled plan must pin zero bytes and keep full 64 MiB untouched.
            rep.all_passed = rep.cap_within_total && (pinned_bytes == 0) &&
                             rep.headroom_satisfied && rep.delta_kld_zero;
        } else {
            rep.all_passed = rep.cap_within_total && rep.pinned_within_cap &&
                             rep.headroom_satisfied && rep.zero_streaming_pollution &&
                             rep.zero_unpinned_thrash && rep.delta_kld_zero;
        }
        return rep;
    }

    // Builds a deterministic MALL residency & streaming-bypass schedule.
    MallSchedulePlan schedule(const std::vector<TensorResidencySpec>& specs) const {
        MallSchedulePlan plan{};
        plan.enabled = config_.enabled;
        plan.mall_total_bytes = config_.mall_total_bytes;
        plan.mall_cap_bytes = config_.mall_cap_bytes;

        const bool valid_cfg =
            (config_.mall_total_bytes > 0) &&
            (config_.granule_bytes >= kMallCacheLineBytes) &&
            (config_.min_headroom_bytes <= config_.mall_total_bytes) &&
            (config_.mall_cap_bytes <=
             config_.mall_total_bytes - config_.min_headroom_bytes);
        plan.valid_config = valid_cfg;

        // Deterministic canonical order by tensor_id ascending.
        std::vector<TensorResidencySpec> sorted = specs;
        std::stable_sort(sorted.begin(), sorted.end(),
                  [](const TensorResidencySpec& a, const TensorResidencySpec& b) {
                      return a.tensor_id < b.tensor_id;
                  });

        plan.assignments.reserve(sorted.size());

        // Fast path: disabled or invalid config -> default coherent, zero pinning.
        if (!config_.enabled || !valid_cfg) {
            for (const auto& t : sorted) {
                TensorResidencyAssignment a{};
                a.tensor_id = t.tensor_id;
                a.category = t.category;
                a.policy = CachePolicy::DefaultCoherent;
                a.priority_tier = t.priority_tier;
                a.is_pinned = 0;
                a.aligned_size_bytes = t.aligned_size_bytes();
                a.saved_gddr6_bytes_per_token = 0.0;
                a.hint = cache_hint_for_policy(CachePolicy::DefaultCoherent);
                if (t.must_bypass()) {
                    plan.total_streaming_bytes += a.aligned_size_bytes;
                }
                plan.assignments.push_back(a);
            }
            plan.total_pinned_bytes = 0;
            plan.headroom_bytes = config_.mall_total_bytes;
            plan.invariants =
                verify_thrash_avoidance_invariants(config_, plan.assignments);
            return plan;
        }

        // Partition indices into streaming-bypass vs hot-resident candidates.
        std::vector<size_t> hot_indices;
        hot_indices.reserve(sorted.size());
        std::vector<uint8_t> selected(sorted.size(), 0);

        for (size_t i = 0; i < sorted.size(); ++i) {
            if (!sorted[i].must_bypass() &&
                sorted[i].aligned_size_bytes() > 0 &&
                sorted[i].aligned_size_bytes() <= config_.mall_cap_bytes &&
                sorted[i].saved_gddr6_bytes_per_token_if_pinned() > 0.0) {
                hot_indices.push_back(i);
            }
        }

        uint64_t remaining_bytes = config_.mall_cap_bytes;

        if (config_.strict_priority_tiers) {
            // Group hot candidates by priority_tier ascending, run exact 0/1 knapsack
            // per tier against remaining MALL budget.
            std::vector<uint8_t> tiers;
            for (size_t idx : hot_indices) {
                tiers.push_back(sorted[idx].priority_tier);
            }
            std::sort(tiers.begin(), tiers.end());
            tiers.erase(std::unique(tiers.begin(), tiers.end()), tiers.end());

            for (uint8_t tier : tiers) {
                std::vector<size_t> tier_items;
                for (size_t idx : hot_indices) {
                    if (sorted[idx].priority_tier == tier) {
                        tier_items.push_back(idx);
                    }
                }
                const uint64_t used = solve_knapsack_exact(
                    sorted, tier_items, remaining_bytes, config_.granule_bytes, selected);
                remaining_bytes = (used <= remaining_bytes) ? (remaining_bytes - used) : 0ULL;
            }
        } else {
            // Global exact 0/1 knapsack maximizing total GDDR6 bytes saved per token.
            solve_knapsack_exact(
                sorted, hot_indices, remaining_bytes, config_.granule_bytes, selected);
        }

        // Materialize deterministic assignments in canonical tensor_id order.
        for (size_t i = 0; i < sorted.size(); ++i) {
            const auto& t = sorted[i];
            TensorResidencyAssignment a{};
            a.tensor_id = t.tensor_id;
            a.category = t.category;
            a.priority_tier = t.priority_tier;
            a.aligned_size_bytes = t.aligned_size_bytes();

            if (t.must_bypass()) {
                a.policy = CachePolicy::StreamBypassMall;
                a.is_pinned = 0;
                a.saved_gddr6_bytes_per_token = 0.0;
                plan.total_streaming_bytes += a.aligned_size_bytes;
            } else if (selected[i] != 0) {
                a.policy = CachePolicy::PinMallResident;
                a.is_pinned = 1;
                a.saved_gddr6_bytes_per_token = t.saved_gddr6_bytes_per_token_if_pinned();
                plan.total_pinned_bytes += a.aligned_size_bytes;
                plan.total_saved_gddr6_bytes_per_token += a.saved_gddr6_bytes_per_token;
            } else {
                a.policy = config_.bypass_unpinned_hot_candidates
                               ? CachePolicy::StreamBypassMall
                               : CachePolicy::DefaultCoherent;
                a.is_pinned = 0;
                a.saved_gddr6_bytes_per_token = 0.0;
                if (a.policy == CachePolicy::StreamBypassMall) {
                    plan.total_streaming_bytes += a.aligned_size_bytes;
                }
            }
            a.hint = cache_hint_for_policy(a.policy);
            plan.assignments.push_back(a);
        }

        plan.headroom_bytes = (plan.total_pinned_bytes <= config_.mall_total_bytes)
                                  ? (config_.mall_total_bytes - plan.total_pinned_bytes)
                                  : 0ULL;
        plan.invariants =
            verify_thrash_avoidance_invariants(config_, plan.assignments);
        return plan;
    }

    // Exact GDDR6 bandwidth & roofline reduction model for a given regime.
    Gddr6TrafficModel evaluate_traffic_model(
        DecodeRegime regime,
        double baseline_dram_mb_per_tok,
        const MallSchedulePlan& plan) const noexcept {
        Gddr6TrafficModel m{};
        m.regime = regime;
        m.scheduler_enabled = plan.enabled ? 1 : 0;
        m.baseline_dram_mb_per_tok = baseline_dram_mb_per_tok;
        m.pinned_mall_bytes = plan.total_pinned_bytes;
        m.streaming_bypass_bytes = plan.total_streaming_bytes;

        const double safe_base =
            (std::isfinite(baseline_dram_mb_per_tok) && baseline_dram_mb_per_tok > 0.0)
                ? baseline_dram_mb_per_tok
                : 0.0;
        m.baseline_dram_mb_per_tok = safe_base;
        const double raw_saved_mb =
            plan.enabled ? (plan.total_saved_gddr6_bytes_per_token / kDecimalMB) : 0.0;
        const double saved_mb =
            (std::isfinite(raw_saved_mb) && raw_saved_mb > 0.0) ? raw_saved_mb : 0.0;
        m.saved_dram_mb_per_tok = (std::min)(saved_mb, safe_base);
        m.scheduled_dram_mb_per_tok =
            (std::max)(0.0, safe_base - m.saved_dram_mb_per_tok);
        m.traffic_reduction_pct =
            (safe_base > 0.0)
                ? (100.0 * m.saved_dram_mb_per_tok / safe_base)
                : 0.0;

        const double raw_mb_s = config_.gddr6_raw_bw_gbs * 1000.0;
        const double emp_mb_s = config_.gddr6_emp_bw_gbs * 1000.0;

        if (safe_base > 0.0) {
            m.baseline_raw_tok_s = raw_mb_s / safe_base;
            m.baseline_emp_tok_s = emp_mb_s / safe_base;
        }
        if (m.scheduled_dram_mb_per_tok > 0.0) {
            m.scheduled_raw_tok_s = raw_mb_s / m.scheduled_dram_mb_per_tok;
            m.scheduled_emp_tok_s = emp_mb_s / m.scheduled_dram_mb_per_tok;
        }
        if (m.baseline_emp_tok_s > 0.0) {
            m.emp_speedup_ratio = m.scheduled_emp_tok_s / m.baseline_emp_tok_s;
        }
        return m;
    }

private:
    // Exact 0/1 knapsack over 64 KiB granules with deterministic tie-breaking:
    // maximizes saved GDDR6 bytes/token; ties broken by smaller pinned bytes,
    // then lexicographically earlier tensor_id.
    static uint64_t solve_knapsack_exact(
        const std::vector<TensorResidencySpec>& sorted,
        const std::vector<size_t>& candidate_indices,
        uint64_t budget_bytes,
        uint32_t granule_bytes,
        std::vector<uint8_t>& selected) {
        if (candidate_indices.empty() || budget_bytes == 0 || granule_bytes == 0) {
            return 0ULL;
        }

        const uint64_t g = static_cast<uint64_t>(granule_bytes);
        const uint64_t cap_units_u64 = budget_bytes / g;
        if (cap_units_u64 == 0ULL ||
            cap_units_u64 >= (std::numeric_limits<size_t>::max)()) {
            return 0ULL;
        }
        const size_t cap_units = static_cast<size_t>(cap_units_u64);

        const size_t n = candidate_indices.size();
        const size_t stride = cap_units + 1;
        if (n >= (std::numeric_limits<size_t>::max)() ||
            (n + 1) > (std::numeric_limits<size_t>::max)() / stride) {
            return 0ULL;
        }
        std::vector<size_t> weights(n, 0);
        std::vector<uint64_t> values(n, 0);
        constexpr double kMaxU64Double = 18446744073709549568.0;
        for (size_t i = 0; i < n; ++i) {
            const auto& t = sorted[candidate_indices[i]];
            const uint64_t aligned = t.aligned_size_bytes();
            const uint64_t units = detail::ceil_div_u64(aligned, g);
            weights[i] = (units > cap_units) ? (cap_units + 1) : static_cast<size_t>(units);
            // Integer byte value for exact deterministic comparison (no FP drift).
            const double saved = t.saved_gddr6_bytes_per_token_if_pinned();
            if (!std::isfinite(saved) || saved <= 0.0) {
                values[i] = 0ULL;
            } else if (saved >= kMaxU64Double) {
                values[i] = (std::numeric_limits<uint64_t>::max)();
            } else {
                values[i] = static_cast<uint64_t>(saved + 0.5);
            }
        }

        // dp[i][w] = max saved bytes using first i items within w granules.
        std::vector<uint64_t> dp((n + 1) * stride, 0ULL);
        std::vector<uint8_t> take((n + 1) * stride, 0);

        for (size_t i = 1; i <= n; ++i) {
            const size_t wt = weights[i - 1];
            const uint64_t val = values[i - 1];
            const size_t prev_row = (i - 1) * stride;
            const size_t cur_row = i * stride;
            for (size_t w = 0; w <= cap_units; ++w) {
                uint64_t best = dp[prev_row + w];
                uint8_t took = 0;
                if (wt <= w && val > 0) {
                    const uint64_t prev_val = dp[prev_row + (w - wt)];
                    const uint64_t cand =
                        (prev_val > (std::numeric_limits<uint64_t>::max)() - val)
                            ? (std::numeric_limits<uint64_t>::max)()
                            : (prev_val + val);
                    if (cand > best) {
                        best = cand;
                        took = 1;
                    }
                }
                dp[cur_row + w] = best;
                take[cur_row + w] = took;
            }
        }

        // Choose smallest weight achieving optimal value (leaves maximum MALL headroom).
        uint64_t best_val = 0;
        size_t best_w = 0;
        const size_t last_row = n * stride;
        for (size_t w = 0; w <= cap_units; ++w) {
            if (dp[last_row + w] > best_val) {
                best_val = dp[last_row + w];
                best_w = w;
            }
        }

        // Backtrack to mark selected items and verify exact aligned byte sum <= budget.
        uint64_t used_bytes = 0;
        size_t w = best_w;
        for (size_t i = n; i >= 1; --i) {
            if (take[i * stride + w] != 0) {
                const size_t orig_idx = candidate_indices[i - 1];
                const uint64_t item_bytes = sorted[orig_idx].aligned_size_bytes();
                if (item_bytes <= budget_bytes - used_bytes) {
                    selected[orig_idx] = 1;
                    used_bytes += item_bytes;
                }
                w -= weights[i - 1];
            }
        }
        return used_bytes;
    }

    MallResidencyConfig config_{};
};

// ============================================================================
// Verified Strata RX 7800 XT Reference Workloads (Post-R20+R21 Track A Baselines)
// Baselines anchored to R21_L10_CUMULATIVE_LEDGER.md:
//   - T1:         1,479.81 MB/tok
//   - T3:           704.83 MB/tok
//   - 32K Decode: 2,150.90 MB/tok
// ============================================================================

inline constexpr double kBaselineT1DramMBPerTok = 1479.81;
inline constexpr double kBaselineT3DramMBPerTok = 704.83;
inline constexpr double kBaseline32KDramMBPerTok = 2150.90;

inline std::vector<TensorResidencySpec> make_rx7800xt_regime_workload(
    DecodeRegime regime) {
    std::vector<TensorResidencySpec> specs;
    specs.reserve(9);

    if (regime == DecodeRegime::T1) {
        // Hot-resident candidates (total 46.0 MiB <= 56.0 MiB cap, 18.0 MiB headroom)
        specs.push_back(TensorResidencySpec{
            101, TensorCategory::GdnRecurrentState, 0, false, 0,
            12ULL * kMiB, 24ULL * kMiB, 0.96, 0.02});
        specs.push_back(TensorResidencySpec{
            102, TensorCategory::SharedActivations, 0, false, 0,
            6ULL * kMiB, 24ULL * kMiB, 0.94, 0.02});
        specs.push_back(TensorResidencySpec{
            103, TensorCategory::RouterWeights, 1, false, 0,
            4ULL * kMiB, 4ULL * kMiB, 0.95, 0.01});
        specs.push_back(TensorResidencySpec{
            104, TensorCategory::PleHotCache, 1, false, 0,
            8ULL * kMiB, 16ULL * kMiB, 0.92, 0.03});
        specs.push_back(TensorResidencySpec{
            105, TensorCategory::QsaRecentKvWindow, 2, false, 0,
            16ULL * kMiB, 16ULL * kMiB, 0.95, 0.02});
        // Optional overflow hot candidate (12 MiB -> 46 + 12 = 58 MiB > 56 MiB cap)
        specs.push_back(TensorResidencySpec{
            106, TensorCategory::HotMoEExperts, 3, false, 0,
            12ULL * kMiB, 12ULL * kMiB, 0.90, 0.05});

        // Non-temporal streaming tensors (always StreamBypassMall, NT=1)
        specs.push_back(TensorResidencySpec{
            201, TensorCategory::ColdRoutedMoEWeights, 4, true, 0,
            920ULL * kMiB, 920ULL * kMiB, 1.00, 1.00});
        specs.push_back(TensorResidencySpec{
            202, TensorCategory::HcWeights, 4, true, 0,
            180ULL * kMiB, 180ULL * kMiB, 1.00, 1.00});
        specs.push_back(TensorResidencySpec{
            203, TensorCategory::ColdKvCache, 4, true, 0,
            64ULL * kMiB, 64ULL * kMiB, 1.00, 1.00});
    } else if (regime == DecodeRegime::T3) {
        // T3 speculative/batch=3 amortized per accepted token
        // Hot-resident candidates (total 48.0 MiB <= 56.0 MiB cap, 16.0 MiB headroom)
        specs.push_back(TensorResidencySpec{
            101, TensorCategory::GdnRecurrentState, 0, false, 0,
            12ULL * kMiB, 18ULL * kMiB, 0.94, 0.02});
        specs.push_back(TensorResidencySpec{
            102, TensorCategory::SharedActivations, 0, false, 0,
            8ULL * kMiB, 20ULL * kMiB, 0.92, 0.02});
        specs.push_back(TensorResidencySpec{
            103, TensorCategory::RouterWeights, 1, false, 0,
            4ULL * kMiB, 4ULL * kMiB, 0.92, 0.01});
        specs.push_back(TensorResidencySpec{
            104, TensorCategory::PleHotCache, 1, false, 0,
            8ULL * kMiB, 12ULL * kMiB, 0.90, 0.03});
        specs.push_back(TensorResidencySpec{
            105, TensorCategory::QsaRecentKvWindow, 2, false, 0,
            16ULL * kMiB, 14ULL * kMiB, 0.93, 0.02});
        // Optional overflow hot candidate (10 MiB -> 48 + 10 = 58 MiB > 56 MiB cap)
        specs.push_back(TensorResidencySpec{
            106, TensorCategory::HotMoEExperts, 3, false, 0,
            10ULL * kMiB, 8ULL * kMiB, 0.88, 0.05});

        // Non-temporal streaming tensors
        specs.push_back(TensorResidencySpec{
            201, TensorCategory::ColdRoutedMoEWeights, 4, true, 0,
            420ULL * kMiB, 420ULL * kMiB, 1.00, 1.00});
        specs.push_back(TensorResidencySpec{
            202, TensorCategory::HcWeights, 4, true, 0,
            90ULL * kMiB, 90ULL * kMiB, 1.00, 1.00});
        specs.push_back(TensorResidencySpec{
            203, TensorCategory::ColdKvCache, 4, true, 0,
            48ULL * kMiB, 48ULL * kMiB, 1.00, 1.00});
    } else {
        // 32K Decode: larger 24 MiB QSA recent KV hot window, huge 640 MiB cold KV stream
        // Hot-resident candidates (total 54.0 MiB <= 56.0 MiB cap, 10.0 MiB headroom)
        specs.push_back(TensorResidencySpec{
            101, TensorCategory::GdnRecurrentState, 0, false, 0,
            12ULL * kMiB, 24ULL * kMiB, 0.98, 0.02});
        specs.push_back(TensorResidencySpec{
            102, TensorCategory::SharedActivations, 0, false, 0,
            6ULL * kMiB, 24ULL * kMiB, 0.96, 0.02});
        specs.push_back(TensorResidencySpec{
            103, TensorCategory::RouterWeights, 1, false, 0,
            4ULL * kMiB, 4ULL * kMiB, 0.97, 0.01});
        specs.push_back(TensorResidencySpec{
            104, TensorCategory::PleHotCache, 1, false, 0,
            8ULL * kMiB, 16ULL * kMiB, 0.95, 0.03});
        specs.push_back(TensorResidencySpec{
            105, TensorCategory::QsaRecentKvWindow, 2, false, 0,
            24ULL * kMiB, 24ULL * kMiB, 0.98, 0.02});
        // Optional overflow hot candidate (12 MiB -> 54 + 12 = 66 MiB > 56 MiB cap)
        specs.push_back(TensorResidencySpec{
            106, TensorCategory::HotMoEExperts, 3, false, 0,
            12ULL * kMiB, 12ULL * kMiB, 0.94, 0.05});

        // Non-temporal streaming tensors (massive 640 MiB cold KV + 920 MiB cold MoE)
        specs.push_back(TensorResidencySpec{
            201, TensorCategory::ColdRoutedMoEWeights, 4, true, 0,
            920ULL * kMiB, 920ULL * kMiB, 1.00, 1.00});
        specs.push_back(TensorResidencySpec{
            202, TensorCategory::HcWeights, 4, true, 0,
            180ULL * kMiB, 180ULL * kMiB, 1.00, 1.00});
        specs.push_back(TensorResidencySpec{
            203, TensorCategory::ColdKvCache, 4, true, 0,
            640ULL * kMiB, 640ULL * kMiB, 1.00, 1.00});
    }

    return specs;
}

inline double baseline_dram_mb_for_regime(DecodeRegime regime) noexcept {
    switch (regime) {
        case DecodeRegime::T1: return kBaselineT1DramMBPerTok;
        case DecodeRegime::T3: return kBaselineT3DramMBPerTok;
        case DecodeRegime::Decode32K: return kBaseline32KDramMBPerTok;
    }
    return kBaselineT1DramMBPerTok;
}

}  // namespace strata::memory::r22
