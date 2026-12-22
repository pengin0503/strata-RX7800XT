// engine/include/strata/common/rx7800xt_kv_tiered_pager.hpp
//
// Pure C++17 header-only standalone 3-Tier Paged KV Cache Manager &
// Phase-D Distributed Quota Water-Filler for AMD RX 7800 XT (gfx1101)
// across MiniCPM5 33L, Qwen4 10L QSA, and Gemma4 SWA+Global.
//
// Activation: Opt-in, default OFF.
//   Primary env guard : STRATA_RX7800XT_KV_PAGER=1
//   Alias env guards  : STRATA_MINICPM5_OCTAVE_KV=1
//                       STRATA_GEMMA4_KV_RING=1
//                       STRATA_QSA_HOST_KV_OFFLOAD=1
#ifndef STRATA_COMMON_RX7800XT_KV_TIERED_PAGER_HPP
#define STRATA_COMMON_RX7800XT_KV_TIERED_PAGER_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include "strata/core/sota_common_primitives.hpp"
#include "strata/core/external_runtime_sched_adapt.hpp"
#include "strata/gfx1101/rdna3_external_wave3_adapt.hpp"
#include <unordered_set>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <utility>
#include <vector>

#include "strata/common/rx7800xt_env_guard.hpp"
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

namespace strata {
namespace common {

// ---------------------------------------------------------------------------
// 1. Opt-in Default-OFF Environment Guards
// ---------------------------------------------------------------------------

inline constexpr const char* kEnvPrimaryKvPager = "STRATA_RX7800XT_KV_PAGER";
inline constexpr const char* kEnvAliasMiniCpm5Octave = "STRATA_MINICPM5_OCTAVE_KV";
inline constexpr const char* kEnvAliasGemma4Ring = "STRATA_GEMMA4_KV_RING";
inline constexpr const char* kEnvAliasQsaHostOffload = "STRATA_QSA_HOST_KV_OFFLOAD";

namespace kv_pager_detail {

inline bool iequals_sv(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        char ca = a[i];
        char cb = b[i];
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
        if (ca != cb) return false;
    }
    return true;
}

// Returns +1 for truthy ("1","on","true","yes"), -1 for falsy ("0","off","false","no"), 0 otherwise.
inline int parse_env_tribool(const char* raw) noexcept {
    if (raw == nullptr || raw[0] == '\0') return 0;
    const std::string_view sv(raw);
    if (sv == "1" || iequals_sv(sv, "on") || iequals_sv(sv, "true") || iequals_sv(sv, "yes")) {
        return 1;
    }
    if (sv == "0" || iequals_sv(sv, "off") || iequals_sv(sv, "false") || iequals_sv(sv, "no")) {
        return -1;
    }
    return 0;
}

inline std::uint64_t sat_add_u64(std::uint64_t a, std::uint64_t b) noexcept {
  return ::strata::core::sota_common::saturating_add_u64(a, b);
}

inline float sanitize_salience(float s) noexcept {
    return std::isfinite(s) ? s : 0.0f;
}

}  // namespace kv_pager_detail

struct KvPagerEnvState {
    bool enabled = false;
    bool primary_set = false;
    bool minicpm5_octave_kv = false;
    bool gemma4_kv_ring = false;
    bool qsa_host_kv_offload = false;
};

inline KvPagerEnvState query_rx7800xt_kv_pager_env() noexcept {
    KvPagerEnvState state{};
    const int primary_tb = kv_pager_detail::parse_env_tribool(default_env_lookup(kEnvPrimaryKvPager));
    if (primary_tb < 0) {
        // Explicit primary override to OFF keeps the pager disabled.
        return state;
    }
    state.primary_set = (primary_tb > 0);
    state.minicpm5_octave_kv =
        kv_pager_detail::parse_env_tribool(default_env_lookup(kEnvAliasMiniCpm5Octave)) > 0;
    state.gemma4_kv_ring =
        kv_pager_detail::parse_env_tribool(default_env_lookup(kEnvAliasGemma4Ring)) > 0;
    state.qsa_host_kv_offload =
        kv_pager_detail::parse_env_tribool(default_env_lookup(kEnvAliasQsaHostOffload)) > 0;
    state.enabled = state.primary_set || state.minicpm5_octave_kv ||
                    state.gemma4_kv_ring || state.qsa_host_kv_offload;
    return state;
}

inline bool is_rx7800xt_kv_pager_enabled() noexcept {
    return query_rx7800xt_kv_pager_env().enabled;
}

// ---------------------------------------------------------------------------
// 2. ModelKvConstraintPolicy
// ---------------------------------------------------------------------------

enum class KvPrecision : uint8_t {
    F16 = 0,
    Q8_0 = 1,
    K8V4 = 2,
    Q4_0 = 3,
    OctavePolar3_0 = 4,
    OctavePolar3_5 = 5,
    HierarchicalSemigroup = 6
};

enum class ModelFamilyKind : uint8_t {
    Custom = 0,
    MiniCPM5_33L = 1,
    Qwen4_10L_QSA = 2,
    Gemma4_Swa = 3,
    Gemma4_Global_D512 = 4
};

struct ModelKvConstraintPolicy {
    ModelFamilyKind family = ModelFamilyKind::Custom;
    uint32_t n_kv_layers = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t compact_kv_stride = 0;   // 640 for Gemma4 K=V global; 0 => 2 * head_dim
    uint32_t swa_window_tokens = 0;   // 1024 for Gemma4 SWA; 0 => full/QSA

    bool allow_f16_kv = true;
    bool allow_q8_kv = true;
    bool allow_q4_kv = false;  // Explicitly false for Gemma4 global D=512
    bool allow_k8v4_kv = false;
    bool allow_octave_polar_3_0 = false;
    bool allow_octave_polar_3_5 = false;
    bool allow_hierarchical_semigroup = false;

    KvPrecision default_tier0_precision = KvPrecision::F16;
    KvPrecision default_tier1_precision = KvPrecision::Q8_0;

    constexpr uint32_t effective_kv_values_per_head_token() const noexcept {
        if (compact_kv_stride > 0u) return compact_kv_stride;
        const uint64_t doubled = 2ULL * static_cast<uint64_t>(head_dim);
        return static_cast<uint32_t>(doubled > UINT32_MAX ? UINT32_MAX : doubled);
    }

    constexpr bool is_precision_allowed(KvPrecision p) const noexcept {
        switch (p) {
            case KvPrecision::F16:                   return allow_f16_kv;
            case KvPrecision::Q8_0:                  return allow_q8_kv;
            case KvPrecision::K8V4:
                return (family != ModelFamilyKind::Gemma4_Global_D512) && allow_k8v4_kv;
            case KvPrecision::Q4_0:                  return allow_q4_kv;
            case KvPrecision::OctavePolar3_0:        return allow_octave_polar_3_0;
            case KvPrecision::OctavePolar3_5:        return allow_octave_polar_3_5;
            case KvPrecision::HierarchicalSemigroup: return allow_hierarchical_semigroup;
        }
        return false;
    }

    constexpr KvPrecision sanitize_precision(KvPrecision requested) const noexcept {
        if (is_precision_allowed(requested)) return requested;
        if (is_precision_allowed(default_tier1_precision)) return default_tier1_precision;
        return allow_q8_kv ? KvPrecision::Q8_0 : KvPrecision::F16;
    }

    static constexpr double bits_per_value(KvPrecision p) noexcept {
        switch (p) {
            case KvPrecision::F16:                   return 16.0;
            case KvPrecision::Q8_0:                  return 8.5;
            case KvPrecision::K8V4:                  return 6.5;
            case KvPrecision::Q4_0:                  return 4.5;
            case KvPrecision::OctavePolar3_0:        return 3.25;
            case KvPrecision::OctavePolar3_5:        return 3.75;
            case KvPrecision::HierarchicalSemigroup: return 4.0;
        }
        return 16.0;
    }

    constexpr uint64_t page_bytes_per_layer(uint32_t page_tokens,
                                            KvPrecision p) const noexcept {
        const KvPrecision eff = sanitize_precision(p);
        const uint64_t vals_per_head = (compact_kv_stride > 0u)
                                           ? static_cast<uint64_t>(compact_kv_stride)
                                           : (2ULL * static_cast<uint64_t>(head_dim));
        const double total_bits =
            static_cast<double>(page_tokens) *
            static_cast<double>(n_kv_heads) *
            static_cast<double>(vals_per_head) *
            bits_per_value(eff);
        const double bytes_d = (total_bits + 7.0) / 8.0;
        if (bytes_d <= 0.0) return 0ULL;
        if (!std::isfinite(bytes_d) || bytes_d >= 18446744073709551616.0) return UINT64_MAX;
        return static_cast<uint64_t>(bytes_d);
    }

    static constexpr ModelKvConstraintPolicy for_minicpm5_33l(
        uint32_t n_kv_heads_in = 2u,
        uint32_t head_dim_in = 128u) noexcept {
        return ModelKvConstraintPolicy{
            ModelFamilyKind::MiniCPM5_33L, 33u, n_kv_heads_in, head_dim_in, 0u, 0u,
            true, true, false, true, true, true, true,
            KvPrecision::F16, KvPrecision::OctavePolar3_5
        };
    }

    static constexpr ModelKvConstraintPolicy for_qwen4_10l_qsa(
        uint32_t n_kv_heads_in = 4u,
        uint32_t head_dim_in = 256u) noexcept {
        return ModelKvConstraintPolicy{
            ModelFamilyKind::Qwen4_10L_QSA, 10u, n_kv_heads_in, head_dim_in, 0u, 0u,
            true, true, false, true, false, false, true,
            KvPrecision::Q8_0, KvPrecision::K8V4
        };
    }

    static constexpr ModelKvConstraintPolicy for_gemma4_global_d512(
        uint32_t n_global_layers = 5u,
        uint32_t n_kv_heads_in = 2u,
        uint32_t compact_stride = 640u) noexcept {
        return ModelKvConstraintPolicy{
            ModelFamilyKind::Gemma4_Global_D512, n_global_layers, n_kv_heads_in, 512u, compact_stride, 0u,
            true, true, false, false, false, false, false,
            KvPrecision::F16, KvPrecision::Q8_0
        };
    }

    static constexpr ModelKvConstraintPolicy for_gemma4_swa(
        uint32_t n_swa_layers = 25u,
        uint32_t n_kv_heads_in = 8u,
        uint32_t head_dim_in = 256u,
        uint32_t swa_window = 1024u) noexcept {
        return ModelKvConstraintPolicy{
            ModelFamilyKind::Gemma4_Swa, n_swa_layers, n_kv_heads_in, head_dim_in, 0u, swa_window,
            true, true, false, false, false, false, false,
            KvPrecision::F16, KvPrecision::Q8_0
        };
    }
};

// ---------------------------------------------------------------------------
// 3. 3-Tier Paged KV Architecture (kPageTokens = 16)
// ---------------------------------------------------------------------------

inline constexpr uint32_t kPageTokens = 16u;
inline constexpr uint32_t kTier0SinkTokens = 128u;
inline constexpr uint32_t kTier0RecentTokens = 2048u;

inline constexpr uint64_t kKvPagerMiB = 1024ULL * 1024ULL;
inline constexpr uint64_t kTier2CapLinuxBytes = kLinuxRocmRamCapMiB * kKvPagerMiB;  // 27.50 GiB
inline constexpr uint64_t kTier2CapWin11Bytes = kWin11WddmRamCapMiB * kKvPagerMiB; // 25.50 GiB

enum class KvTier : uint8_t {
    Tier0_VramProtected = 0,
    Tier1_VramCompressed = 1,
    Tier2_HostPinned = 2
};

enum class HostPlatform : uint8_t {
    Linux = 0,
    Windows11 = 1
};

constexpr HostPlatform default_host_platform() noexcept {
#if defined(_WIN32)
    return HostPlatform::Windows11;
#else
    return HostPlatform::Linux;
#endif
}

struct TieredKvBudget {
    uint32_t page_tokens = kPageTokens;
    uint32_t tier0_sink_tokens = kTier0SinkTokens;
    uint32_t tier0_recent_tokens = kTier0RecentTokens;
    uint64_t tier1_vram_budget_bytes = 0ULL;
    uint64_t tier2_host_pinned_cap_bytes = kTier2CapLinuxBytes;
    bool require_zero_swap = true;

    static constexpr uint64_t tier2_cap_for_platform(HostPlatform plat) noexcept {
        return (plat == HostPlatform::Windows11) ? kTier2CapWin11Bytes
                                                 : kTier2CapLinuxBytes;
    }

    static constexpr TieredKvBudget for_platform(
        uint64_t tier1_vram_bytes,
        HostPlatform plat = default_host_platform()) noexcept {
        TieredKvBudget b{};
        b.tier1_vram_budget_bytes = tier1_vram_bytes;
        b.tier2_host_pinned_cap_bytes = tier2_cap_for_platform(plat);
        b.require_zero_swap = true;
        return b;
    }
};

struct KvPageDescriptor {
    uint32_t page_id = 0;
    uint32_t layer_id = 0;
    uint32_t token_start = 0;
    uint32_t token_count = kPageTokens;
    KvTier tier = KvTier::Tier2_HostPinned;
    KvPrecision precision = KvPrecision::Q8_0;
    uint64_t host_offset_bytes = 0;
    uint64_t vram_offset_bytes = 0;
    uint32_t byte_size = 0;
    float attention_salience = 0.0f;
    uint64_t last_access_step = 0;
    bool pinned_tier0 = false;
    uint64_t content_hash = 0ULL;
    bool has_committed_hash = false;
    uint32_t ref_count = 1U;
};

constexpr bool is_tier0_protected(
    uint32_t token_start,
    uint32_t token_count,
    uint32_t seq_len,
    uint32_t sink_tokens = kTier0SinkTokens,
    uint32_t recent_tokens = kTier0RecentTokens) noexcept {
    if (token_start < sink_tokens || seq_len <= recent_tokens) {
        return true;
    }
    const uint64_t recent_floor = static_cast<uint64_t>(seq_len - recent_tokens);
    const uint64_t token_end = static_cast<uint64_t>(token_start) + static_cast<uint64_t>(token_count);
    return token_end > recent_floor;
}

class TieredKvPageTable {
public:
    TieredKvPageTable(ModelKvConstraintPolicy policy, TieredKvBudget budget) noexcept
        : policy_(policy), budget_(budget) {}

    const ModelKvConstraintPolicy& policy() const noexcept { return policy_; }
    const TieredKvBudget& budget() const noexcept { return budget_; }

    KvPrecision assign_precision(KvTier tier, KvPrecision requested) const noexcept {
        if (tier == KvTier::Tier0_VramProtected) {
            if (requested == KvPrecision::F16 || requested == KvPrecision::Q8_0) {
                return policy_.sanitize_precision(requested);
            }
            return policy_.sanitize_precision(policy_.default_tier0_precision);
        }
        return policy_.sanitize_precision(requested);
    }

    bool can_admit_tier2(uint64_t additional_bytes,
                         uint64_t swap_used_bytes = 0ULL) const noexcept {
        if (budget_.require_zero_swap && swap_used_bytes != 0ULL) {
            return false;
        }
        if (tier2_host_bytes_ > budget_.tier2_host_pinned_cap_bytes) {
            return false;
        }
        return additional_bytes <= (budget_.tier2_host_pinned_cap_bytes - tier2_host_bytes_);
    }

    bool register_page(KvPageDescriptor page, uint64_t swap_used_bytes = 0ULL) {
        page.precision = assign_precision(page.tier, page.precision);
        if (page.byte_size == 0u) {
            const uint64_t calc = policy_.page_bytes_per_layer(page.token_count, page.precision);
            page.byte_size = static_cast<uint32_t>(
                std::min<uint64_t>(calc, std::numeric_limits<uint32_t>::max()));
        }
        if (page.tier == KvTier::Tier2_HostPinned &&
            !can_admit_tier2(page.byte_size, swap_used_bytes)) {
            return false;
        }
        accumulate_bytes(page.tier, page.byte_size, /*add=*/true);
        pages_.push_back(page);
        return true;
    }

    void reclassify_tier0(uint32_t seq_len) noexcept {
        for (auto& p : pages_) {
            const bool protect = is_tier0_protected(
                p.token_start,
                p.token_count,
                seq_len,
                budget_.tier0_sink_tokens,
                budget_.tier0_recent_tokens);
            p.pinned_tier0 = protect;
            if (protect && p.tier != KvTier::Tier0_VramProtected) {
                accumulate_bytes(p.tier, p.byte_size, /*add=*/false);
                p.tier = KvTier::Tier0_VramProtected;
                p.precision = assign_precision(p.tier, policy_.default_tier0_precision);
                const uint64_t calc = policy_.page_bytes_per_layer(p.token_count, p.precision);
                p.byte_size = static_cast<uint32_t>(
                    std::min<uint64_t>(calc, std::numeric_limits<uint32_t>::max()));
                accumulate_bytes(p.tier, p.byte_size, /*add=*/true);
            } else if (!protect && p.tier == KvTier::Tier0_VramProtected) {
                accumulate_bytes(p.tier, p.byte_size, /*add=*/false);
                p.tier = KvTier::Tier1_VramCompressed;
                p.precision = assign_precision(p.tier, policy_.default_tier1_precision);
                const uint64_t calc = policy_.page_bytes_per_layer(p.token_count, p.precision);
                p.byte_size = static_cast<uint32_t>(
                    std::min<uint64_t>(calc, std::numeric_limits<uint32_t>::max()));
                accumulate_bytes(p.tier, p.byte_size, /*add=*/true);
            }
        }
    }

    uint64_t tier0_vram_bytes() const noexcept { return tier0_vram_bytes_; }
    uint64_t tier1_vram_bytes() const noexcept { return tier1_vram_bytes_; }
    uint64_t tier2_host_bytes() const noexcept { return tier2_host_bytes_; }
    const std::vector<KvPageDescriptor>& pages() const noexcept { return pages_; }
    std::vector<KvPageDescriptor>& mutable_pages() noexcept { return pages_; }

private:
    void accumulate_bytes(KvTier tier, uint32_t bytes, bool add) noexcept {
        const uint64_t b = static_cast<uint64_t>(bytes);
        uint64_t& bucket = (tier == KvTier::Tier0_VramProtected)
                               ? tier0_vram_bytes_
                               : (tier == KvTier::Tier1_VramCompressed ? tier1_vram_bytes_
                                                                       : tier2_host_bytes_);
        bucket = add ? kv_pager_detail::sat_add_u64(bucket, b)
                     : (bucket >= b ? bucket - b : 0ULL);
    }

    ModelKvConstraintPolicy policy_{};
    TieredKvBudget budget_{};
    uint64_t tier0_vram_bytes_ = 0ULL;
    uint64_t tier1_vram_bytes_ = 0ULL;
    uint64_t tier2_host_bytes_ = 0ULL;
    std::vector<KvPageDescriptor> pages_{};
};

// ---------------------------------------------------------------------------
// 4. DistributedQuotaWaterFiller (Greedy NMS + Distributed Water-Filling)
// ---------------------------------------------------------------------------

struct DmaPromotionRun {
    uint32_t layer_id = 0;
    uint32_t start_page_id = 0;
    uint32_t page_count = 0;
    uint64_t host_src_offset_bytes = 0;
    uint64_t vram_dst_offset_bytes = 0;
    uint64_t total_bytes = 0;
    std::vector<uint32_t> page_ids{};
};

struct WaterFillerConfig {
    float nms_distance_sigma_pages = 4.0f;  // Gaussian distance decay in page units
    float nms_penalty_weight = 0.50f;       // Max suppression per neighbor hit
    float nms_max_penalty = 0.90f;          // Cap on cumulative NMS suppression
    uint64_t min_layer_quota_bytes = 0ULL;  // Per-layer floor before water-fill surplus
    bool coalesce_h2d_dma_runs = true;
    // Wave s11p74: 0-SSD RAM-only pinned segment & prefetch guards (default ON)
    ::strata::gfx1101::ext_wave3::PinnedSegmentSpanGuard host_segment_guard{kTier2CapLinuxBytes};
    ::strata::gfx1101::ext_wave3::PrefetchGateConfig prefetch_gate{};
    // Wave s11p76: Prefix retention & state-cost eviction policies (default ON)
    ::strata::gfx1101::ext_wave5::PrefixRetentionPolicy retention_policy{};
    ::strata::gfx1101::ext_wave5::StateCostPolicy state_cost_policy{};
};

struct WaterFillPlanResult {
    std::vector<uint32_t> promoted_page_ids{};
    std::vector<DmaPromotionRun> coalesced_h2d_runs{};
    std::vector<uint32_t> evicted_tier1_page_ids{};
    uint64_t promoted_bytes = 0ULL;
    uint64_t evicted_bytes = 0ULL;
};

class DistributedQuotaWaterFiller {
public:
    explicit DistributedQuotaWaterFiller(WaterFillerConfig cfg = {}) noexcept
        : cfg_(cfg) {}

    const WaterFillerConfig& config() const noexcept { return cfg_; }

    WaterFillPlanResult plan(
        const std::vector<KvPageDescriptor>& all_pages,
        uint64_t vram_promotion_budget_bytes,
        uint64_t tier1_capacity_bytes,
        uint64_t current_tier1_used_bytes,
        const std::unordered_set<uint64_t>* protected_hashes = nullptr) const {
        WaterFillPlanResult result{};
        // Wave s11p74: hard-reject disk tier (0-SSD invariant) and cap H2D budget to RAM prefetch limit
        if (cfg_.prefetch_gate.allow_disk_tier || vram_promotion_budget_bytes == 0ULL || all_pages.empty()) {
            return result;
        }
        if (cfg_.prefetch_gate.max_ram_prefetch_bytes > 0ULL &&
            vram_promotion_budget_bytes > cfg_.prefetch_gate.max_ram_prefetch_bytes) {
            vram_promotion_budget_bytes = cfg_.prefetch_gate.max_ram_prefetch_bytes;
        }

        // Partition Tier 2 promotion candidates by layer and collect Tier 1 evictables.
        std::vector<const KvPageDescriptor*> tier2_all;
        std::vector<const KvPageDescriptor*> tier1_evictable;
        tier2_all.reserve(all_pages.size());

        for (const auto& p : all_pages) {
            if (p.byte_size == 0u) continue;
            if (p.tier == KvTier::Tier2_HostPinned) {
                tier2_all.push_back(&p);
            } else if (p.tier == KvTier::Tier1_VramCompressed && !p.pinned_tier0) {
                tier1_evictable.push_back(&p);
            }
        }
        if (tier2_all.empty()) {
            return result;
        }

        // Group Tier 2 candidates into contiguous per-layer buckets sorted by layer_id.
        std::stable_sort(tier2_all.begin(), tier2_all.end(),
                         [](const KvPageDescriptor* a, const KvPageDescriptor* b) {
                             return a->layer_id < b->layer_id;
                         });

        struct LayerBucket {
            uint32_t layer_id = 0;
            size_t begin_idx = 0;
            size_t end_idx = 0;
            uint64_t demand_bytes = 0ULL;
            double salience_sum = 0.0;
            uint64_t quota_bytes = 0ULL;
        };

        std::vector<LayerBucket> buckets;
        double total_salience = 0.0;
        for (size_t i = 0; i < tier2_all.size(); ) {
            const uint32_t lid = tier2_all[i]->layer_id;
            LayerBucket b{};
            b.layer_id = lid;
            b.begin_idx = i;
            while (i < tier2_all.size() && tier2_all[i]->layer_id == lid) {
                const KvPageDescriptor* p = tier2_all[i];
                b.demand_bytes = kv_pager_detail::sat_add_u64(b.demand_bytes, p->byte_size);
                const float s = kv_pager_detail::sanitize_salience(p->attention_salience);
                if (s > 0.0f) b.salience_sum += static_cast<double>(s);
                ++i;
            }
            b.end_idx = i;
            total_salience += b.salience_sum;
            buckets.push_back(b);
        }

        // Step 1a: Guaranteed minimum floor per layer (clamped to demand and budget).
        uint64_t allocated_bytes = 0ULL;
        for (auto& b : buckets) {
            const uint64_t floor_req = std::min(cfg_.min_layer_quota_bytes, b.demand_bytes);
            const uint64_t grant = std::min(floor_req, vram_promotion_budget_bytes - allocated_bytes);
            b.quota_bytes = grant;
            allocated_bytes += grant;
        }

        // Step 1b: Water-fill remaining budget proportional to layer salience.
        for (int iter = 0; iter < 4 && allocated_bytes < vram_promotion_budget_bytes; ++iter) {
            const uint64_t remaining = vram_promotion_budget_bytes - allocated_bytes;
            double active_weight = 0.0;
            for (const auto& b : buckets) {
                if (b.quota_bytes < b.demand_bytes) {
                    const double w = (total_salience > 0.0) ? b.salience_sum : 1.0;
                    active_weight += (w > 0.0) ? w : 1e-6;
                }
            }
            if (active_weight <= 0.0) break;

            uint64_t newly_added = 0ULL;
            for (auto& b : buckets) {
                const uint64_t headroom = b.demand_bytes - b.quota_bytes;
                if (headroom == 0ULL) continue;
                const double w = (total_salience > 0.0) ? std::max(b.salience_sum, 1e-6) : 1.0;
                const double share_d = static_cast<double>(remaining) * (w / active_weight);
                const uint64_t share =
                    (!std::isfinite(share_d) || share_d <= 0.0)
                        ? 0ULL
                        : ((share_d >= static_cast<double>(remaining))
                               ? remaining
                               : static_cast<uint64_t>(share_d));
                const uint64_t grant = std::min(headroom, std::min(share, remaining - newly_added));
                b.quota_bytes += grant;
                newly_added += grant;
            }
            allocated_bytes += newly_added;
            if (newly_added == 0ULL) {
                for (auto& b : buckets) {
                    const uint64_t headroom = b.demand_bytes - b.quota_bytes;
                    if (headroom > 0ULL && allocated_bytes < vram_promotion_budget_bytes) {
                        const uint64_t extra = std::min(
                            headroom, vram_promotion_budget_bytes - allocated_bytes);
                        b.quota_bytes += extra;
                        allocated_bytes += extra;
                    }
                }
                break;
            }
        }

        // Step 2: Greedy NMS selection per layer within its water-filled quota.
        const float sigma = std::isfinite(cfg_.nms_distance_sigma_pages)
                                ? std::max(0.5f, cfg_.nms_distance_sigma_pages)
                                : 4.0f;
        const float inv_2sigma2 = 1.0f / (2.0f * sigma * sigma);
        const float nms_max_pen = std::isfinite(cfg_.nms_max_penalty)
                                      ? std::clamp(cfg_.nms_max_penalty, 0.0f, 1.0f)
                                      : 0.90f;
        const float nms_weight = std::isfinite(cfg_.nms_penalty_weight)
                                     ? std::max(0.0f, cfg_.nms_penalty_weight)
                                     : 0.50f;

        std::vector<const KvPageDescriptor*> promoted_ptrs;
        uint64_t total_promoted_bytes = 0ULL;
        std::vector<uint8_t> selected;
        std::vector<float> penalty;
        std::vector<int64_t> page_pos;

        for (const auto& b : buckets) {
            if (b.quota_bytes == 0ULL) continue;
            const size_t n = b.end_idx - b.begin_idx;
            selected.assign(n, 0u);
            penalty.assign(n, 0.0f);
            page_pos.resize(n);
            for (size_t i = 0; i < n; ++i) {
                page_pos[i] = static_cast<int64_t>(tier2_all[b.begin_idx + i]->token_start / kPageTokens);
            }

            uint64_t layer_used = 0ULL;
            while (layer_used < b.quota_bytes) {
                const uint64_t rem_quota = b.quota_bytes - layer_used;
                size_t best_idx = n;
                float best_score = -std::numeric_limits<float>::infinity();
                for (size_t i = 0; i < n; ++i) {
                    if (selected[i]) continue;
                    const KvPageDescriptor* cand = tier2_all[b.begin_idx + i];
                    if (static_cast<uint64_t>(cand->byte_size) > rem_quota) continue;
                    const float eff = kv_pager_detail::sanitize_salience(cand->attention_salience) *
                                      (1.0f - std::min(nms_max_pen, penalty[i]));
                    if (eff > best_score) {
                        best_score = eff;
                        best_idx = i;
                    }
                }
                if (best_idx == n) break;

                selected[best_idx] = 1u;
                const KvPageDescriptor* chosen = tier2_all[b.begin_idx + best_idx];
                promoted_ptrs.push_back(chosen);
                layer_used += static_cast<uint64_t>(chosen->byte_size);
                total_promoted_bytes = kv_pager_detail::sat_add_u64(total_promoted_bytes, chosen->byte_size);

                const int64_t chosen_pos = page_pos[best_idx];
                for (size_t j = 0; j < n; ++j) {
                    if (selected[j]) continue;
                    const float dist = static_cast<float>(std::abs(page_pos[j] - chosen_pos));
                    const float decay = std::exp(-dist * dist * inv_2sigma2);
                    penalty[j] = std::min(nms_max_pen, penalty[j] + nms_weight * decay);
                }
            }
        }

        // Step 3: Coalesce promoted pages into contiguous H2D DMA runs.
        std::sort(promoted_ptrs.begin(), promoted_ptrs.end(),
                  [](const KvPageDescriptor* a, const KvPageDescriptor* b) {
                      if (a->layer_id != b->layer_id) return a->layer_id < b->layer_id;
                      if (a->page_id != b->page_id) return a->page_id < b->page_id;
                      return a->host_offset_bytes < b->host_offset_bytes;
                  });

        result.promoted_page_ids.reserve(promoted_ptrs.size());
        result.promoted_bytes = total_promoted_bytes;

        for (const KvPageDescriptor* p : promoted_ptrs) {
            result.promoted_page_ids.push_back(p->page_id);
            if (cfg_.coalesce_h2d_dma_runs && !result.coalesced_h2d_runs.empty()) {
                DmaPromotionRun& back = result.coalesced_h2d_runs.back();
                const bool pid_contiguous =
                    back.page_count <= (UINT32_MAX - back.start_page_id) &&
                    back.start_page_id + back.page_count == p->page_id;
                const bool host_contiguous =
                    back.total_bytes <= (UINT64_MAX - back.host_src_offset_bytes) &&
                    back.host_src_offset_bytes + back.total_bytes == p->host_offset_bytes;
                const bool vram_contiguous =
                    back.total_bytes <= (UINT64_MAX - back.vram_dst_offset_bytes) &&
                    back.vram_dst_offset_bytes + back.total_bytes == p->vram_offset_bytes;
                const uint64_t merged_bytes = kv_pager_detail::sat_add_u64(back.total_bytes, p->byte_size);
                const bool span_ok = (cfg_.host_segment_guard.seg_size_bytes == 0ULL) ||
                    cfg_.host_segment_guard.span_valid(back.host_src_offset_bytes, merged_bytes);
                if (back.layer_id == p->layer_id &&
                    pid_contiguous && host_contiguous && vram_contiguous && span_ok) {
                    back.page_count += 1u;
                    back.total_bytes = merged_bytes;
                    back.page_ids.push_back(p->page_id);
                    continue;
                }
            }
            DmaPromotionRun run{};
            run.layer_id = p->layer_id;
            run.start_page_id = p->page_id;
            run.page_count = 1u;
            run.host_src_offset_bytes = p->host_offset_bytes;
            run.vram_dst_offset_bytes = p->vram_offset_bytes;
            run.total_bytes = static_cast<uint64_t>(p->byte_size);
            run.page_ids.push_back(p->page_id);
            result.coalesced_h2d_runs.push_back(std::move(run));
        }

        // Step 4: Select lowest-salience Tier 1 pages for eviction if VRAM exceeds capacity.
        const uint64_t projected_tier1 =
            kv_pager_detail::sat_add_u64(current_tier1_used_bytes, total_promoted_bytes);
        if (projected_tier1 > tier1_capacity_bytes) {
            const uint64_t deficit = projected_tier1 - tier1_capacity_bytes;
            std::sort(tier1_evictable.begin(), tier1_evictable.end(),
                      [](const KvPageDescriptor* a, const KvPageDescriptor* b) {
                          const float sa = kv_pager_detail::sanitize_salience(a->attention_salience);
                          const float sb = kv_pager_detail::sanitize_salience(b->attention_salience);
                          if (sa != sb) return sa < sb;
                          if (a->last_access_step != b->last_access_step) {
                              return a->last_access_step < b->last_access_step;
                          }
                          return a->page_id < b->page_id;
                      });
            uint64_t freed = 0ULL;
            if (protected_hashes != nullptr && !protected_hashes->empty()) {
                std::vector<bool> picked(tier1_evictable.size(), false);
                while (freed < deficit) {
                    std::vector<strata::core::ext_sched::KvEvictCandidate> cands;
                    std::vector<size_t> orig_idx;
                    cands.reserve(tier1_evictable.size());
                    orig_idx.reserve(tier1_evictable.size());
                    for (size_t i = 0; i < tier1_evictable.size(); ++i) {
                        if (picked[i]) continue;
                        const KvPageDescriptor* p = tier1_evictable[i];
                        const auto tier_kind = (p->ref_count == 0u)
                            ? strata::core::ext_sched::KvPageTier::kOrphaned
                            : strata::core::ext_sched::KvPageTier::kRooted;
                        cands.push_back(strata::core::ext_sched::KvEvictCandidate{
                            p->page_id,
                            (p->has_committed_hash && ::strata::gfx1101::ext_wave5::is_kv_content_hash(p->content_hash)) ? p->content_hash : 0ULL,
                            tier_kind,
                            p->last_access_step});
                        orig_idx.push_back(i);
                    }
                    const int chosen = strata::core::ext_sched::select_evict_candidate_idx(
                        cands, *protected_hashes);
                    if (chosen < 0) break;
                    const size_t idx = orig_idx[static_cast<size_t>(chosen)];
                    picked[idx] = true;
                    result.evicted_tier1_page_ids.push_back(tier1_evictable[idx]->page_id);
                    freed = kv_pager_detail::sat_add_u64(freed, tier1_evictable[idx]->byte_size);
                }
            } else {
                for (const KvPageDescriptor* p : tier1_evictable) {
                    if (freed >= deficit) break;
                    result.evicted_tier1_page_ids.push_back(p->page_id);
                    freed = kv_pager_detail::sat_add_u64(freed, p->byte_size);
                }
            }
            result.evicted_bytes = freed;
        }

        return result;
    }

private:
    WaterFillerConfig cfg_{};
};


// Wave s11p76: Reclaim-before-alloc admission check for hybrid window + full KV slots.
[[nodiscard]] constexpr ::strata::gfx1101::ext_wave5::ReclaimBeforeSlotAllocResult
try_admit_kv_slot_pages(
    uint32_t need_window_pages,
    uint32_t avail_window_pages,
    uint32_t need_full_pages,
    uint32_t avail_full_pages) noexcept {
    return ::strata::gfx1101::ext_wave5::ReclaimBeforeSlotAllocResult::try_admit(
        need_window_pages, avail_window_pages, need_full_pages, avail_full_pages);
}

}  // namespace common
}  // namespace strata

#endif  // STRATA_COMMON_RX7800XT_KV_TIERED_PAGER_HPP
