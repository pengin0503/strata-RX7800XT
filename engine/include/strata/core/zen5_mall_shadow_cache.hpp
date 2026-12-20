#pragma once
// Zen5-MALL-ShadowCache: Dual-Tier GPU-MALL (<=52 MiB) + Zen 5 L3-Aligned DDR5 Mirror.
// Safety invariants: dynamic STRATA_ZEN5_MALL_SHADOW_CACHE (default OFF),
// 0-SSD PASS, STRATA_KV_FP8=0, STRATA_HC_Q8=0.

#include "strata/core/sota_common_primitives.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvZen5MallShadowCache = "STRATA_ZEN5_MALL_SHADOW_CACHE";
inline constexpr const char* kEnvZen5MallKvFp8 = "STRATA_KV_FP8";
inline constexpr const char* kEnvZen5MallHcQ8 = "STRATA_HC_Q8";
inline constexpr const char* kEnvZen5MallAllowSsdSpill = "STRATA_ALLOW_SSD_KV_SPILL";

inline constexpr std::uint64_t kShadowCacheRx7800XtMallTotalBytes = sota_common::kRx7800XtMallBytes;
inline constexpr std::uint64_t kRx7800XtMallUsablePinCapBytes = sota_common::kRx7800XtMallSafePinBytes;
inline constexpr std::uint64_t kRx7800XtVramTotalBytes = sota_common::kRx7800XtVramBytes;
inline constexpr std::uint64_t kRx7800XtVramUsableBytes = 14848ULL << 20;
inline constexpr std::uint64_t kRtx3060VramTotalBytes = sota_common::kRtx3060VramBytes;
inline constexpr std::uint64_t kRtx3060VramUsableBytes = 11264ULL << 20;
inline constexpr std::uint64_t kShadowCacheRtx3060L2Bytes = sota_common::kRtx3060L2Bytes;
inline constexpr std::uint64_t kDualGpuTotalVramBytes = kRx7800XtVramTotalBytes + kRtx3060VramTotalBytes;
inline constexpr std::uint64_t kZen5L3Bytes = 32ULL << 20;
inline constexpr std::uint64_t kZen5L2Bytes = 8ULL << 20;
inline constexpr std::uint64_t kZen5Ddr5TotalBytes = sota_common::kHostDdr5Bytes;
inline constexpr std::uint64_t kZen5Ddr5UsableShadowBytes = 24ULL << 30;
inline constexpr std::uint64_t kZen5CacheLineBytes = sota_common::kZen5CacheLineBytes;
inline constexpr std::uint64_t kZen5Avx512VectorBytes = 64ULL;
inline constexpr std::uint64_t kZen5L3PageAlignBytes = 4096ULL;
inline constexpr bool kZen5MallZeroSsdPassRequired = true;

namespace zen5_mall_detail {

inline std::uint64_t align_up_u64(std::uint64_t value, std::uint64_t alignment) noexcept {
    if (value == 0ULL || alignment <= 1ULL) return value;
    const std::uint64_t rem = value % alignment;
    return (rem == 0ULL) ? value : sota_common::saturating_add_u64(value, alignment - rem);
}

inline double clamp_unit(double v) noexcept {
    const double s = sota_common::sanitize_finite_f64(v, 0.0);
    return s <= 0.0 ? 0.0 : (s > 1.0 ? 1.0 : s);
}

inline constexpr bool is_finite_positive_double(double v) noexcept {
    return (v == v) && v > 0.0 && v < std::numeric_limits<double>::infinity();
}

inline bool env_zero_or_unset(const char* name) noexcept {
    const char* v = opt::detail::read_env_cstr(name);
    return v == nullptr || v[0] == '\0' || (v[0] == '0' && v[1] == '\0');
}

}  // namespace zen5_mall_detail

inline bool zen5_mall_shadow_cache_enabled() noexcept {
    return env_flag_enabled(kEnvZen5MallShadowCache);
}
inline bool zen5_mall_kv_fp8_policy_ok() noexcept {
    return zen5_mall_detail::env_zero_or_unset(kEnvZen5MallKvFp8);
}
inline bool zen5_mall_hc_q8_policy_ok() noexcept {
    return zen5_mall_detail::env_zero_or_unset(kEnvZen5MallHcQ8);
}
inline bool zen5_mall_zero_ssd_env_ok() noexcept {
    return !sota_common::env_flag_explicitly_disabled("STRATA_ZERO_SSD_PASS") &&
           zen5_mall_detail::env_zero_or_unset(kEnvZen5MallAllowSsdSpill);
}

enum class ShadowTier : std::uint8_t {
    Tier0MallHotPin = 0,
    Tier1VramResident = 1,
    Tier2Zen5Ddr5Shadow = 2,
    NvmeDiskForbidden = 3,
};

inline constexpr const char* shadow_tier_name(ShadowTier tier) noexcept {
    switch (tier) {
        case ShadowTier::Tier0MallHotPin:     return "Tier0_GPU_MALL_HotPin";
        case ShadowTier::Tier1VramResident:   return "Tier1_GPU_VRAM_Resident";
        case ShadowTier::Tier2Zen5Ddr5Shadow: return "Tier2_Zen5_DDR5_Shadow";
        case ShadowTier::NvmeDiskForbidden:   return "FORBIDDEN_NVMe_Spill";
    }
    return "UNKNOWN";
}

enum class GpuTargetDevice : std::uint8_t {
    NoneHostOnly = 0,
    Rx7800XtGfx1101 = 1,
    Rtx3060Sm86 = 2,
};

inline constexpr const char* gpu_target_device_name(GpuTargetDevice dev) noexcept {
    switch (dev) {
        case GpuTargetDevice::NoneHostOnly:    return "Host_Zen5_DDR5";
        case GpuTargetDevice::Rx7800XtGfx1101: return "RX7800XT_gfx1101";
        case GpuTargetDevice::Rtx3060Sm86:     return "RTX3060_sm_86";
    }
    return "UNKNOWN";
}

enum class ShadowBlockKind : std::uint8_t {
    HotWeight = 0,
    KvCachePage = 1,
    MoEExpert = 2,
    HyperConnectionProj = 3,
};

enum class KvCachePrecision : std::uint8_t {
    None = 0, Fp16 = 1, Bf16 = 2, Q8_0 = 3, Q4_0 = 4, Fp8Forbidden = 5,
};

enum class HcWeightPrecision : std::uint8_t {
    None = 0, Bf16 = 1, Fp16 = 2, Fp32 = 3, Q8Forbidden = 4,
};

enum class ShadowCacheStatus : std::uint8_t {
    Ok = 0,
    FeatureDisabled = 1,
    RejectedNvmeSpill = 2,
    RejectedKvFp8Policy = 3,
    RejectedHcQ8Policy = 4,
    RejectedInvalidArgs = 5,
    RejectedCapacityNoNvme = 6,
    RejectedDuplicateId = 7,
    NotFound = 8,
    BlockedByCooldown = 9,
    BlockedByPcieBandwidth = 10,
    HysteresisHeld = 11,
};

inline constexpr const char* shadow_cache_status_name(ShadowCacheStatus st) noexcept {
    switch (st) {
        case ShadowCacheStatus::Ok:                     return "Ok";
        case ShadowCacheStatus::FeatureDisabled:        return "FeatureDisabled";
        case ShadowCacheStatus::RejectedNvmeSpill:      return "RejectedNvmeSpill";
        case ShadowCacheStatus::RejectedKvFp8Policy:    return "RejectedKvFp8Policy";
        case ShadowCacheStatus::RejectedHcQ8Policy:     return "RejectedHcQ8Policy";
        case ShadowCacheStatus::RejectedInvalidArgs:    return "RejectedInvalidArgs";
        case ShadowCacheStatus::RejectedCapacityNoNvme: return "RejectedCapacityNoNvme";
        case ShadowCacheStatus::RejectedDuplicateId:    return "RejectedDuplicateId";
        case ShadowCacheStatus::NotFound:               return "NotFound";
        case ShadowCacheStatus::BlockedByCooldown:      return "BlockedByCooldown";
        case ShadowCacheStatus::BlockedByPcieBandwidth: return "BlockedByPcieBandwidth";
        case ShadowCacheStatus::HysteresisHeld:         return "HysteresisHeld";
    }
    return "UNKNOWN";
}

struct Rx7800XtHardwareSpec {
    std::uint64_t mall_total_bytes = kShadowCacheRx7800XtMallTotalBytes;
    std::uint64_t mall_usable_pin_cap_bytes = kRx7800XtMallUsablePinCapBytes;
    std::uint64_t vram_total_bytes = kRx7800XtVramTotalBytes;
    std::uint64_t vram_usable_bytes = kRx7800XtVramUsableBytes;
    std::uint32_t cacheline_bytes = 64u;
    std::uint32_t mall_sector_bytes = 256u;
    double pcie_effective_gbps = 25.0;

    constexpr bool is_valid() const noexcept {
        return mall_total_bytes == kShadowCacheRx7800XtMallTotalBytes &&
               mall_usable_pin_cap_bytes > 0ULL &&
               mall_usable_pin_cap_bytes <= kRx7800XtMallUsablePinCapBytes &&
               mall_usable_pin_cap_bytes <= mall_total_bytes &&
               vram_total_bytes > 0ULL && vram_usable_bytes > 0ULL &&
               vram_usable_bytes <= vram_total_bytes &&
               cacheline_bytes == 64u && mall_sector_bytes >= 64u &&
               zen5_mall_detail::is_finite_positive_double(pcie_effective_gbps);
    }
};

struct Rtx3060HardwareSpec {
    bool enabled = false;
    std::uint64_t vram_total_bytes = kRtx3060VramTotalBytes;
    std::uint64_t vram_usable_bytes = kRtx3060VramUsableBytes;
    std::uint64_t l2_bytes = kShadowCacheRtx3060L2Bytes;
    double pcie_effective_gbps = 12.5;

    constexpr bool is_valid() const noexcept {
        if (!enabled) return true;
        return vram_total_bytes > 0ULL && vram_usable_bytes > 0ULL &&
               vram_usable_bytes <= vram_total_bytes && l2_bytes > 0ULL &&
               zen5_mall_detail::is_finite_positive_double(pcie_effective_gbps);
    }
};

struct Zen5HostHardwareSpec {
    std::uint32_t physical_cores = 8u;
    std::uint32_t logical_threads = 16u;
    std::uint64_t l3_bytes = kZen5L3Bytes;
    std::uint64_t l2_bytes = kZen5L2Bytes;
    std::uint64_t ddr5_total_bytes = kZen5Ddr5TotalBytes;
    std::uint64_t ddr5_usable_shadow_bytes = kZen5Ddr5UsableShadowBytes;
    std::uint64_t cacheline_bytes = kZen5CacheLineBytes;
    std::uint64_t avx512_vector_bytes = kZen5Avx512VectorBytes;
    std::uint64_t l3_page_align_bytes = kZen5L3PageAlignBytes;
    double ddr5_bandwidth_gbps = 75.0;
    double ddr5_latency_ns = 72.0;

    constexpr bool is_valid() const noexcept {
        return physical_cores > 0u && logical_threads >= physical_cores &&
               l3_bytes > 0ULL && l2_bytes > 0ULL &&
               ddr5_total_bytes > 0ULL && ddr5_usable_shadow_bytes > 0ULL &&
               ddr5_usable_shadow_bytes <= ddr5_total_bytes &&
               cacheline_bytes == 64ULL && avx512_vector_bytes == 64ULL &&
               l3_page_align_bytes >= cacheline_bytes &&
               (l3_page_align_bytes % cacheline_bytes) == 0ULL &&
               zen5_mall_detail::is_finite_positive_double(ddr5_bandwidth_gbps) &&
               zen5_mall_detail::is_finite_positive_double(ddr5_latency_ns);
    }
};

struct DualGpuZen5Topology {
    Rx7800XtHardwareSpec rx7800xt{};
    Zen5HostHardwareSpec zen5{};
    Rtx3060HardwareSpec rtx3060{};

    static constexpr DualGpuZen5Topology rx7800xt_zen5_single() noexcept { return {}; }
    static constexpr DualGpuZen5Topology rx7800xt_rtx3060_zen5_dual() noexcept {
        DualGpuZen5Topology t{};
        t.rtx3060.enabled = true;
        return t;
    }

    constexpr bool is_dual_gpu() const noexcept { return rtx3060.enabled; }
    constexpr std::uint64_t total_vram_bytes() const noexcept {
        return rtx3060.enabled
                   ? sota_common::saturating_add_u64(rx7800xt.vram_total_bytes, rtx3060.vram_total_bytes)
                   : rx7800xt.vram_total_bytes;
    }
    constexpr std::uint64_t usable_vram_bytes() const noexcept {
        return rtx3060.enabled
                   ? sota_common::saturating_add_u64(rx7800xt.vram_usable_bytes, rtx3060.vram_usable_bytes)
                   : rx7800xt.vram_usable_bytes;
    }
    constexpr bool is_valid() const noexcept {
        return rx7800xt.is_valid() && zen5.is_valid() && rtx3060.is_valid();
    }
};

struct Zen5ShadowPrefetchPlan {
    bool valid = false;
    std::uint64_t raw_bytes = 0ULL;
    std::uint64_t aligned_bytes = 0ULL;
    std::uint64_t l3_aligned_slot_bytes = 0ULL;
    std::uint64_t l3_color_offset_bytes = 0ULL;
    std::uint64_t avx512_stream_vectors = 0ULL;
    std::uint32_t nt_prefetch_distance_lines = 0u;
    std::uint64_t nt_prefetch_distance_bytes = 0ULL;
    bool use_non_temporal_streaming = false;
    double estimated_ddr5_stream_us = 0.0;
};

inline Zen5ShadowPrefetchPlan compute_zen5_nt_prefetch_plan(
    std::uint64_t raw_bytes,
    std::uint64_t block_index,
    const Zen5HostHardwareSpec& host = Zen5HostHardwareSpec{}) noexcept {
    Zen5ShadowPrefetchPlan plan{};
    if (raw_bytes == 0ULL || !host.is_valid()) return plan;
    if (raw_bytes > (std::numeric_limits<std::uint64_t>::max)() - host.l3_page_align_bytes) return plan;

    const std::uint64_t aligned = zen5_mall_detail::align_up_u64(raw_bytes, host.cacheline_bytes);
    const std::uint64_t l3_slot = zen5_mall_detail::align_up_u64(aligned, host.l3_page_align_bytes);
    const std::uint64_t vectors = aligned / host.avx512_vector_bytes;
    const std::uint64_t color_banks = host.l3_page_align_bytes / host.cacheline_bytes;
    const std::uint64_t color_offset =
        (color_banks > 0ULL) ? ((block_index % color_banks) * host.cacheline_bytes) : 0ULL;

    const double bdp_bytes = (host.ddr5_bandwidth_gbps / static_cast<double>(host.physical_cores)) * host.ddr5_latency_ns;
    const double raw_lines_d = std::ceil(bdp_bytes / static_cast<double>(host.cacheline_bytes));
    std::uint64_t target_lines = (!std::isfinite(raw_lines_d) || raw_lines_d >= 64.0)
                                     ? 64ULL
                                     : (raw_lines_d > 4.0 ? static_cast<std::uint64_t>(raw_lines_d) : 4ULL);
    if (vectors > 0ULL && target_lines > vectors) target_lines = vectors;

    const std::uint64_t nt_threshold = (host.l2_bytes / host.physical_cores) / 2ULL;
    const double stream_us = (static_cast<double>(aligned) / host.ddr5_bandwidth_gbps) / 1000.0;

    plan.valid = std::isfinite(stream_us) && (aligned == 0ULL || stream_us > 0.0);
    plan.raw_bytes = raw_bytes;
    plan.aligned_bytes = aligned;
    plan.l3_aligned_slot_bytes = l3_slot;
    plan.l3_color_offset_bytes = color_offset;
    plan.avx512_stream_vectors = vectors;
    plan.nt_prefetch_distance_lines = static_cast<std::uint32_t>(target_lines);
    plan.nt_prefetch_distance_bytes = target_lines * host.cacheline_bytes;
    plan.use_non_temporal_streaming = (aligned >= nt_threshold);
    plan.estimated_ddr5_stream_us = stream_us;
    return plan;
}

struct ShadowCachePolicy {
    bool allow_nvme_spill = false;
    bool enforce_zero_ssd_pass = true;
    double ewma_alpha = 0.35;
    double idle_decay_per_step = 0.92;
    double promote_t2_to_t1_threshold = 0.70;
    double demote_t1_to_t2_threshold = 0.30;
    double promote_t1_to_t0_threshold = 0.85;
    double demote_t0_to_t1_threshold = 0.50;
    double mall_eviction_hysteresis_margin = 0.15;
    std::uint64_t pcie_cooldown_steps = 8ULL;
    std::uint64_t mall_cooldown_steps = 4ULL;
    std::uint64_t max_pcie_bytes_per_step = 64ULL << 20;
    bool keep_ddr5_shadow_mirror = true;

    bool is_valid() const noexcept {
        auto in01 = [](double v) noexcept { return std::isfinite(v) && v >= 0.0 && v <= 1.0; };
        return !allow_nvme_spill && enforce_zero_ssd_pass &&
               in01(ewma_alpha) && ewma_alpha > 0.0 &&
               in01(idle_decay_per_step) && idle_decay_per_step > 0.0 &&
               in01(demote_t1_to_t2_threshold) && in01(promote_t2_to_t1_threshold) &&
               demote_t1_to_t2_threshold < promote_t2_to_t1_threshold &&
               in01(demote_t0_to_t1_threshold) && in01(promote_t1_to_t0_threshold) &&
               demote_t0_to_t1_threshold < promote_t1_to_t0_threshold &&
               in01(mall_eviction_hysteresis_margin) &&
               max_pcie_bytes_per_step > 0ULL;
    }
};

struct ShadowBlockDesc {
    std::uint64_t block_id = 0ULL;
    std::uint64_t size_bytes = 0ULL;
    ShadowBlockKind kind = ShadowBlockKind::HotWeight;
    KvCachePrecision kv_precision = KvCachePrecision::None;
    HcWeightPrecision hc_precision = HcWeightPrecision::None;
    ShadowTier initial_tier = ShadowTier::Tier2Zen5Ddr5Shadow;
    double initial_heat = 0.50;
    bool prefer_rtx3060_secondary = false;
};

struct ShadowCacheEntry {
    std::uint64_t block_id = 0ULL;
    std::uint64_t raw_bytes = 0ULL;
    std::uint64_t aligned_bytes = 0ULL;
    std::uint64_t ddr5_slot_bytes = 0ULL;
    ShadowBlockKind kind = ShadowBlockKind::HotWeight;
    KvCachePrecision kv_precision = KvCachePrecision::None;
    HcWeightPrecision hc_precision = HcWeightPrecision::None;
    ShadowTier tier = ShadowTier::Tier2Zen5Ddr5Shadow;
    GpuTargetDevice gpu_device = GpuTargetDevice::NoneHostOnly;
    double heat_score = 0.0;
    std::uint64_t hit_count = 0ULL;
    std::uint64_t last_access_step = 0ULL;
    std::uint64_t last_pcie_transition_step = 0ULL;
    std::uint64_t last_mall_transition_step = 0ULL;
    bool has_pcie_transitioned = false;
    bool has_mall_transitioned = false;
    bool has_ddr5_shadow_mirror = false;
    bool shadow_mirror_dirty = false;
    bool prefer_rtx3060_secondary = false;
    Zen5ShadowPrefetchPlan prefetch_plan{};
};

struct StepTransitionSummary {
    ShadowCacheStatus status = ShadowCacheStatus::Ok;
    std::uint64_t step = 0ULL;
    std::uint32_t promotions_t2_to_t1 = 0u;
    std::uint32_t demotions_t1_to_t2 = 0u;
    std::uint32_t promotions_t1_to_t0 = 0u;
    std::uint32_t demotions_t0_to_t1 = 0u;
    std::uint32_t cooldown_blocked = 0u;
    std::uint32_t pcie_bw_blocked = 0u;
    std::uint32_t clean_shadow_evictions = 0u;
    std::uint64_t pcie_bytes_transferred = 0ULL;
    bool zero_ssd_pass = true;
};

struct ShadowCacheStats {
    std::uint64_t current_step = 0ULL;
    std::uint64_t total_blocks = 0ULL;
    std::uint64_t tier0_mall_blocks = 0ULL;
    std::uint64_t tier1_vram_blocks = 0ULL;
    std::uint64_t tier2_ddr5_blocks = 0ULL;
    std::uint64_t mall_used_bytes = 0ULL;
    std::uint64_t mall_cap_bytes = 0ULL;
    std::uint64_t rx7800xt_vram_used_bytes = 0ULL;
    std::uint64_t rx7800xt_vram_cap_bytes = 0ULL;
    std::uint64_t rtx3060_vram_used_bytes = 0ULL;
    std::uint64_t rtx3060_vram_cap_bytes = 0ULL;
    std::uint64_t ddr5_shadow_used_bytes = 0ULL;
    std::uint64_t ddr5_shadow_cap_bytes = 0ULL;
    std::uint64_t nvme_bytes_used = 0ULL;
    bool zero_ssd_pass_intact = true;
    std::uint64_t promotions_t2_to_t1 = 0ULL;
    std::uint64_t demotions_t1_to_t2 = 0ULL;
    std::uint64_t promotions_t1_to_t0 = 0ULL;
    std::uint64_t demotions_t0_to_t1 = 0ULL;
    std::uint64_t cooldown_blocked_transitions = 0ULL;
    std::uint64_t pcie_bw_blocked_transitions = 0ULL;
    std::uint64_t clean_shadow_evictions = 0ULL;
    std::uint64_t nvme_spill_rejections = 0ULL;
    std::uint64_t policy_rejections = 0ULL;
    std::uint64_t total_pcie_bytes_transferred = 0ULL;
};

class Zen5MallShadowCache {
public:
    explicit Zen5MallShadowCache(
        DualGpuZen5Topology topology = DualGpuZen5Topology::rx7800xt_zen5_single(),
        ShadowCachePolicy policy = ShadowCachePolicy{}) noexcept
        : topology_(topology), policy_(policy) {}

    const DualGpuZen5Topology& topology() const noexcept { return topology_; }
    const ShadowCachePolicy& policy() const noexcept { return policy_; }
    std::uint64_t current_step() const noexcept { return step_; }

    ShadowCacheStatus validate_policy_and_env() const noexcept {
        if (!policy_.enforce_zero_ssd_pass || policy_.allow_nvme_spill || !zen5_mall_zero_ssd_env_ok()) {
            return ShadowCacheStatus::RejectedNvmeSpill;
        }
        if (!zen5_mall_kv_fp8_policy_ok()) return ShadowCacheStatus::RejectedKvFp8Policy;
        if (!zen5_mall_hc_q8_policy_ok()) return ShadowCacheStatus::RejectedHcQ8Policy;
        if (!topology_.is_valid() || !policy_.is_valid()) return ShadowCacheStatus::RejectedInvalidArgs;
        return ShadowCacheStatus::Ok;
    }

    ShadowCacheStatus register_block(const ShadowBlockDesc& desc) {
        const ShadowCacheStatus env_status = check_and_count_env_policy();
        if (env_status != ShadowCacheStatus::Ok) return env_status;
        if (desc.initial_tier == ShadowTier::NvmeDiskForbidden) {
            ++nvme_spill_rejections_;
            return ShadowCacheStatus::RejectedNvmeSpill;
        }
        if (!is_active_tier(desc.initial_tier)) return ShadowCacheStatus::RejectedInvalidArgs;
        if (desc.kv_precision == KvCachePrecision::Fp8Forbidden) {
            ++policy_rejections_;
            return ShadowCacheStatus::RejectedKvFp8Policy;
        }
        if (desc.hc_precision == HcWeightPrecision::Q8Forbidden) {
            ++policy_rejections_;
            return ShadowCacheStatus::RejectedHcQ8Policy;
        }
        if (desc.size_bytes == 0ULL || !std::isfinite(desc.initial_heat)) {
            return ShadowCacheStatus::RejectedInvalidArgs;
        }
        if (entries_.find(desc.block_id) != entries_.end()) return ShadowCacheStatus::RejectedDuplicateId;

        const Zen5ShadowPrefetchPlan plan =
            compute_zen5_nt_prefetch_plan(desc.size_bytes, next_slot_index_, topology_.zen5);
        if (!plan.valid || plan.aligned_bytes == 0ULL) return ShadowCacheStatus::RejectedInvalidArgs;

        ShadowCacheEntry entry{};
        entry.block_id = desc.block_id;
        entry.raw_bytes = desc.size_bytes;
        entry.aligned_bytes = plan.aligned_bytes;
        entry.ddr5_slot_bytes = plan.l3_aligned_slot_bytes;
        entry.kind = desc.kind;
        entry.kv_precision = desc.kv_precision;
        entry.hc_precision = desc.hc_precision;
        entry.heat_score = zen5_mall_detail::clamp_unit(desc.initial_heat);
        entry.last_access_step = step_;
        entry.prefer_rtx3060_secondary = desc.prefer_rtx3060_secondary;
        entry.prefetch_plan = plan;

        const bool needs_ddr5 =
            policy_.keep_ddr5_shadow_mirror || (desc.initial_tier == ShadowTier::Tier2Zen5Ddr5Shadow);
        if (needs_ddr5 && !can_fit_ddr5(entry.ddr5_slot_bytes)) {
            ++nvme_spill_rejections_;
            return ShadowCacheStatus::RejectedCapacityNoNvme;
        }

        auto place_in_tier2 = [&]() noexcept -> bool {
            if (!needs_ddr5 && !can_fit_ddr5(entry.ddr5_slot_bytes)) {
                ++nvme_spill_rejections_;
                return false;
            }
            entry.tier = ShadowTier::Tier2Zen5Ddr5Shadow;
            entry.gpu_device = GpuTargetDevice::NoneHostOnly;
            return true;
        };

        if (desc.initial_tier == ShadowTier::Tier0MallHotPin) {
            if (can_fit_mall(entry.aligned_bytes) && can_fit_rx7800xt_vram(entry.aligned_bytes)) {
                entry.tier = ShadowTier::Tier0MallHotPin;
                entry.gpu_device = GpuTargetDevice::Rx7800XtGfx1101;
                mall_used_bytes_ += entry.aligned_bytes;
                rx7800xt_vram_used_bytes_ += entry.aligned_bytes;
            } else if (!try_allocate_tier1_vram(entry) && !place_in_tier2()) {
                return ShadowCacheStatus::RejectedCapacityNoNvme;
            }
        } else if (desc.initial_tier == ShadowTier::Tier1VramResident) {
            if (!try_allocate_tier1_vram(entry) && !place_in_tier2()) {
                return ShadowCacheStatus::RejectedCapacityNoNvme;
            }
        } else {
            entry.tier = ShadowTier::Tier2Zen5Ddr5Shadow;
            entry.gpu_device = GpuTargetDevice::NoneHostOnly;
        }

        if (needs_ddr5 || entry.tier == ShadowTier::Tier2Zen5Ddr5Shadow) {
            entry.has_ddr5_shadow_mirror = true;
            ddr5_shadow_used_bytes_ += entry.ddr5_slot_bytes;
        }

        ++next_slot_index_;
        entries_.emplace(entry.block_id, entry);
        return ShadowCacheStatus::Ok;
    }

    ShadowCacheStatus register_block_if_enabled(const ShadowBlockDesc& desc) {
        if (!zen5_mall_shadow_cache_enabled()) return ShadowCacheStatus::FeatureDisabled;
        return register_block(desc);
    }

    ShadowCacheStatus record_access(std::uint64_t block_id,
                                    double intensity = 1.0,
                                    bool dirty_write = false) noexcept {
        if (!std::isfinite(intensity) || !policy_.is_valid()) return ShadowCacheStatus::RejectedInvalidArgs;
        const auto it = entries_.find(block_id);
        if (it == entries_.end()) return ShadowCacheStatus::NotFound;
        ShadowCacheEntry& e = it->second;
        const double clamped = zen5_mall_detail::clamp_unit(intensity);
        e.heat_score = zen5_mall_detail::clamp_unit(
            (1.0 - policy_.ewma_alpha) * e.heat_score + policy_.ewma_alpha * clamped);
        ++e.hit_count;
        e.last_access_step = step_;
        if (dirty_write && e.tier != ShadowTier::Tier2Zen5Ddr5Shadow) e.shadow_mirror_dirty = true;
        return ShadowCacheStatus::Ok;
    }

    ShadowCacheStatus request_tier_move(std::uint64_t block_id, ShadowTier target_tier) {
        const ShadowCacheStatus env_status = check_and_count_env_policy();
        if (env_status != ShadowCacheStatus::Ok) return env_status;
        if (target_tier == ShadowTier::NvmeDiskForbidden) {
            ++nvme_spill_rejections_;
            return ShadowCacheStatus::RejectedNvmeSpill;
        }
        if (!is_active_tier(target_tier)) return ShadowCacheStatus::RejectedInvalidArgs;
        const auto it = entries_.find(block_id);
        if (it == entries_.end()) return ShadowCacheStatus::NotFound;
        ShadowCacheEntry& e = it->second;
        if (e.tier == target_tier) return ShadowCacheStatus::Ok;

        if (target_tier == ShadowTier::Tier0MallHotPin) {
            if (e.aligned_bytes > topology_.rx7800xt.mall_usable_pin_cap_bytes) {
                return ShadowCacheStatus::RejectedCapacityNoNvme;
            }
            if (e.tier == ShadowTier::Tier2Zen5Ddr5Shadow) {
                // Pre-validate second hop (T1 -> T0) before committing T2 -> T1 to avoid partial state mutation.
                if (e.prefer_rtx3060_secondary || !can_fit_rx7800xt_vram(e.aligned_bytes)) {
                    return ShadowCacheStatus::HysteresisHeld;
                }
                if (!mall_cooldown_ready(e)) {
                    ++cooldown_blocked_transitions_;
                    return ShadowCacheStatus::BlockedByCooldown;
                }
                if (!can_fit_mall(e.aligned_bytes)) {
                    const std::uint64_t mall_cap = topology_.rx7800xt.mall_usable_pin_cap_bytes;
                    const std::uint64_t free_mall = (mall_used_bytes_ <= mall_cap) ? (mall_cap - mall_used_bytes_) : 0ULL;
                    std::uint64_t reclaimable = 0ULL;
                    for (const auto& kv : entries_) {
                        const ShadowCacheEntry& cand = kv.second;
                        if (cand.block_id == e.block_id || cand.tier != ShadowTier::Tier0MallHotPin ||
                            !mall_cooldown_ready(cand) ||
                            e.heat_score < cand.heat_score + policy_.mall_eviction_hysteresis_margin) {
                            continue;
                        }
                        reclaimable = sota_common::saturating_add_u64(reclaimable, cand.aligned_bytes);
                    }
                    if (sota_common::saturating_add_u64(free_mall, reclaimable) < e.aligned_bytes) {
                        return ShadowCacheStatus::HysteresisHeld;
                    }
                }
                const ShadowCacheStatus t1_st = promote_t2_to_t1_internal(e, nullptr);
                if (t1_st != ShadowCacheStatus::Ok) return t1_st;
            }
            return promote_t1_to_t0_internal(e, true, nullptr);
        }
        if (target_tier == ShadowTier::Tier1VramResident) {
            return (e.tier == ShadowTier::Tier0MallHotPin)
                       ? demote_t0_to_t1_internal(e, nullptr)
                       : promote_t2_to_t1_internal(e, nullptr);
        }
        if (e.tier == ShadowTier::Tier0MallHotPin) {
            // Pre-validate second hop (T1 -> T2) before committing T0 -> T1 to avoid partial demotion.
            if (!pcie_cooldown_ready(e)) {
                ++cooldown_blocked_transitions_;
                return ShadowCacheStatus::BlockedByCooldown;
            }
            if (!e.has_ddr5_shadow_mirror && !can_fit_ddr5(e.ddr5_slot_bytes)) {
                ++nvme_spill_rejections_;
                return ShadowCacheStatus::RejectedCapacityNoNvme;
            }
            const bool needs_d2h = (!e.has_ddr5_shadow_mirror) || e.shadow_mirror_dirty;
            if (needs_d2h && !can_transfer_pcie(e.aligned_bytes)) {
                ++pcie_bw_blocked_transitions_;
                return ShadowCacheStatus::BlockedByPcieBandwidth;
            }
            const ShadowCacheStatus d0 = demote_t0_to_t1_internal(e, nullptr);
            if (d0 != ShadowCacheStatus::Ok) return d0;
        }
        return demote_t1_to_t2_internal(e, nullptr);
    }

    StepTransitionSummary step_maintenance() {
        StepTransitionSummary summary{};
        const ShadowCacheStatus env_status = check_and_count_env_policy();
        if (env_status != ShadowCacheStatus::Ok) {
            summary.status = env_status;
            summary.step = step_;
            summary.zero_ssd_pass = true;
            return summary;
        }

        ++step_;
        step_pcie_bytes_used_ = 0ULL;
        summary.step = step_;

        std::vector<ShadowCacheEntry*> ptrs;
        ptrs.reserve(entries_.size());
        for (auto& kv : entries_) {
            ShadowCacheEntry& e = kv.second;
            if (step_ > e.last_access_step && (step_ - e.last_access_step) > 1ULL) {
                e.heat_score = zen5_mall_detail::clamp_unit(e.heat_score * policy_.idle_decay_per_step);
            }
            ptrs.push_back(&e);
        }

        // Phase 1: Demotions (coldest first)
        std::sort(ptrs.begin(), ptrs.end(), [](const ShadowCacheEntry* a, const ShadowCacheEntry* b) noexcept {
            return (a->heat_score != b->heat_score) ? (a->heat_score < b->heat_score) : (a->block_id < b->block_id);
        });
        for (ShadowCacheEntry* ep : ptrs) {
            if (ep->tier == ShadowTier::Tier0MallHotPin && ep->heat_score <= policy_.demote_t0_to_t1_threshold) {
                record_blocked(demote_t0_to_t1_internal(*ep, &summary), summary);
            }
            if (ep->tier == ShadowTier::Tier1VramResident && ep->heat_score <= policy_.demote_t1_to_t2_threshold) {
                record_blocked(demote_t1_to_t2_internal(*ep, &summary), summary);
            }
        }

        // Phase 2: Promotions (hottest first)
        std::sort(ptrs.begin(), ptrs.end(), [](const ShadowCacheEntry* a, const ShadowCacheEntry* b) noexcept {
            return (a->heat_score != b->heat_score) ? (a->heat_score > b->heat_score) : (a->block_id < b->block_id);
        });
        for (ShadowCacheEntry* ep : ptrs) {
            if (ep->tier == ShadowTier::Tier2Zen5Ddr5Shadow && ep->heat_score >= policy_.promote_t2_to_t1_threshold) {
                record_blocked(promote_t2_to_t1_internal(*ep, &summary), summary);
            }
            if (ep->tier == ShadowTier::Tier1VramResident && ep->heat_score >= policy_.promote_t1_to_t0_threshold) {
                record_blocked(promote_t1_to_t0_internal(*ep, true, &summary), summary);
            }
        }

        summary.status = ShadowCacheStatus::Ok;
        summary.zero_ssd_pass = true;
        return summary;
    }

    StepTransitionSummary step_maintenance_if_enabled() {
        if (!zen5_mall_shadow_cache_enabled()) {
            StepTransitionSummary summary{};
            summary.status = ShadowCacheStatus::FeatureDisabled;
            summary.step = step_;
            summary.zero_ssd_pass = true;
            return summary;
        }
        return step_maintenance();
    }

    ShadowCacheStatus remove_block(std::uint64_t block_id) noexcept {
        const auto it = entries_.find(block_id);
        if (it == entries_.end()) return ShadowCacheStatus::NotFound;
        const ShadowCacheEntry& e = it->second;
        if (e.tier == ShadowTier::Tier0MallHotPin) sub_clamped(mall_used_bytes_, e.aligned_bytes);
        if (e.tier == ShadowTier::Tier0MallHotPin || e.tier == ShadowTier::Tier1VramResident) {
            free_vram(e.gpu_device, e.aligned_bytes);
        }
        if (e.has_ddr5_shadow_mirror) sub_clamped(ddr5_shadow_used_bytes_, e.ddr5_slot_bytes);
        entries_.erase(it);
        return ShadowCacheStatus::Ok;
    }

    const ShadowCacheEntry* find_block(std::uint64_t block_id) const noexcept {
        const auto it = entries_.find(block_id);
        return (it != entries_.end()) ? &it->second : nullptr;
    }

    ShadowCacheStats stats() const noexcept {
        ShadowCacheStats s{};
        s.current_step = step_;
        s.total_blocks = entries_.size();
        for (const auto& kv : entries_) {
            if (kv.second.tier == ShadowTier::Tier0MallHotPin) ++s.tier0_mall_blocks;
            else if (kv.second.tier == ShadowTier::Tier1VramResident) ++s.tier1_vram_blocks;
            else if (kv.second.tier == ShadowTier::Tier2Zen5Ddr5Shadow) ++s.tier2_ddr5_blocks;
        }
        s.mall_used_bytes = mall_used_bytes_;
        s.mall_cap_bytes = topology_.rx7800xt.mall_usable_pin_cap_bytes;
        s.rx7800xt_vram_used_bytes = rx7800xt_vram_used_bytes_;
        s.rx7800xt_vram_cap_bytes = topology_.rx7800xt.vram_usable_bytes;
        s.rtx3060_vram_used_bytes = rtx3060_vram_used_bytes_;
        s.rtx3060_vram_cap_bytes = topology_.rtx3060.enabled ? topology_.rtx3060.vram_usable_bytes : 0ULL;
        s.ddr5_shadow_used_bytes = ddr5_shadow_used_bytes_;
        s.ddr5_shadow_cap_bytes = topology_.zen5.ddr5_usable_shadow_bytes;
        s.nvme_bytes_used = 0ULL;
        s.zero_ssd_pass_intact = true;
        s.promotions_t2_to_t1 = promotions_t2_to_t1_;
        s.demotions_t1_to_t2 = demotions_t1_to_t2_;
        s.promotions_t1_to_t0 = promotions_t1_to_t0_;
        s.demotions_t0_to_t1 = demotions_t0_to_t1_;
        s.cooldown_blocked_transitions = cooldown_blocked_transitions_;
        s.pcie_bw_blocked_transitions = pcie_bw_blocked_transitions_;
        s.clean_shadow_evictions = clean_shadow_evictions_;
        s.nvme_spill_rejections = nvme_spill_rejections_;
        s.policy_rejections = policy_rejections_;
        s.total_pcie_bytes_transferred = total_pcie_bytes_transferred_;
        return s;
    }

private:
    static void sub_clamped(std::uint64_t& val, std::uint64_t sub) noexcept {
        val = (val >= sub) ? (val - sub) : 0ULL;
    }
    static constexpr bool is_active_tier(ShadowTier t) noexcept {
        return t == ShadowTier::Tier0MallHotPin ||
               t == ShadowTier::Tier1VramResident ||
               t == ShadowTier::Tier2Zen5Ddr5Shadow;
    }
    static void record_blocked(ShadowCacheStatus st, StepTransitionSummary& summary) noexcept {
        if (st == ShadowCacheStatus::BlockedByCooldown) ++summary.cooldown_blocked;
        else if (st == ShadowCacheStatus::BlockedByPcieBandwidth) ++summary.pcie_bw_blocked;
    }

    ShadowCacheStatus check_and_count_env_policy() noexcept {
        const ShadowCacheStatus env_status = validate_policy_and_env();
        if (env_status != ShadowCacheStatus::Ok) {
            if (env_status == ShadowCacheStatus::RejectedNvmeSpill) ++nvme_spill_rejections_;
            else ++policy_rejections_;
        }
        return env_status;
    }

    bool can_fit_mall(std::uint64_t bytes) const noexcept {
        return mall_used_bytes_ <= topology_.rx7800xt.mall_usable_pin_cap_bytes &&
               bytes <= (topology_.rx7800xt.mall_usable_pin_cap_bytes - mall_used_bytes_);
    }
    bool can_fit_rx7800xt_vram(std::uint64_t bytes) const noexcept {
        return rx7800xt_vram_used_bytes_ <= topology_.rx7800xt.vram_usable_bytes &&
               bytes <= (topology_.rx7800xt.vram_usable_bytes - rx7800xt_vram_used_bytes_);
    }
    bool can_fit_rtx3060_vram(std::uint64_t bytes) const noexcept {
        return topology_.rtx3060.enabled &&
               rtx3060_vram_used_bytes_ <= topology_.rtx3060.vram_usable_bytes &&
               bytes <= (topology_.rtx3060.vram_usable_bytes - rtx3060_vram_used_bytes_);
    }
    bool can_fit_ddr5(std::uint64_t bytes) const noexcept {
        return ddr5_shadow_used_bytes_ <= topology_.zen5.ddr5_usable_shadow_bytes &&
               bytes <= (topology_.zen5.ddr5_usable_shadow_bytes - ddr5_shadow_used_bytes_);
    }

    bool try_allocate_tier1_vram(ShadowCacheEntry& entry) noexcept {
        auto assign = [&](std::uint64_t& used, GpuTargetDevice dev) noexcept {
            used += entry.aligned_bytes;
            entry.tier = ShadowTier::Tier1VramResident;
            entry.gpu_device = dev;
            return true;
        };
        if (entry.prefer_rtx3060_secondary && can_fit_rtx3060_vram(entry.aligned_bytes)) {
            return assign(rtx3060_vram_used_bytes_, GpuTargetDevice::Rtx3060Sm86);
        }
        if (can_fit_rx7800xt_vram(entry.aligned_bytes)) {
            return assign(rx7800xt_vram_used_bytes_, GpuTargetDevice::Rx7800XtGfx1101);
        }
        if (can_fit_rtx3060_vram(entry.aligned_bytes)) {
            return assign(rtx3060_vram_used_bytes_, GpuTargetDevice::Rtx3060Sm86);
        }
        return false;
    }

    void free_vram(GpuTargetDevice dev, std::uint64_t bytes) noexcept {
        if (dev == GpuTargetDevice::Rx7800XtGfx1101) sub_clamped(rx7800xt_vram_used_bytes_, bytes);
        else if (dev == GpuTargetDevice::Rtx3060Sm86) sub_clamped(rtx3060_vram_used_bytes_, bytes);
    }

    bool pcie_cooldown_ready(const ShadowCacheEntry& e) const noexcept {
        return !e.has_pcie_transitioned ||
               (step_ >= e.last_pcie_transition_step &&
                (step_ - e.last_pcie_transition_step) >= policy_.pcie_cooldown_steps);
    }
    bool mall_cooldown_ready(const ShadowCacheEntry& e) const noexcept {
        return !e.has_mall_transitioned ||
               (step_ >= e.last_mall_transition_step &&
                (step_ - e.last_mall_transition_step) >= policy_.mall_cooldown_steps);
    }
    bool can_transfer_pcie(std::uint64_t bytes) const noexcept {
        return step_pcie_bytes_used_ <= policy_.max_pcie_bytes_per_step &&
               bytes <= (policy_.max_pcie_bytes_per_step - step_pcie_bytes_used_);
    }
    void charge_pcie(std::uint64_t bytes, StepTransitionSummary* summary) noexcept {
        step_pcie_bytes_used_ += bytes;
        total_pcie_bytes_transferred_ = sota_common::saturating_add_u64(total_pcie_bytes_transferred_, bytes);
        if (summary != nullptr) {
            summary->pcie_bytes_transferred =
                sota_common::saturating_add_u64(summary->pcie_bytes_transferred, bytes);
        }
    }

    ShadowCacheStatus promote_t2_to_t1_internal(ShadowCacheEntry& e,
                                                StepTransitionSummary* summary) noexcept {
        if (!pcie_cooldown_ready(e)) { ++cooldown_blocked_transitions_; return ShadowCacheStatus::BlockedByCooldown; }
        if (!can_transfer_pcie(e.aligned_bytes)) { ++pcie_bw_blocked_transitions_; return ShadowCacheStatus::BlockedByPcieBandwidth; }
        if (!try_allocate_tier1_vram(e)) return ShadowCacheStatus::RejectedCapacityNoNvme;
        charge_pcie(e.aligned_bytes, summary);
        e.last_pcie_transition_step = step_;
        e.has_pcie_transitioned = true;
        e.shadow_mirror_dirty = false;
        ++promotions_t2_to_t1_;
        if (summary != nullptr) ++summary->promotions_t2_to_t1;
        return ShadowCacheStatus::Ok;
    }

    ShadowCacheStatus demote_t1_to_t2_internal(ShadowCacheEntry& e,
                                               StepTransitionSummary* summary) noexcept {
        if (!pcie_cooldown_ready(e)) { ++cooldown_blocked_transitions_; return ShadowCacheStatus::BlockedByCooldown; }
        if (!e.has_ddr5_shadow_mirror && !can_fit_ddr5(e.ddr5_slot_bytes)) {
            ++nvme_spill_rejections_;
            return ShadowCacheStatus::RejectedCapacityNoNvme;
        }
        const bool needs_d2h = (!e.has_ddr5_shadow_mirror) || e.shadow_mirror_dirty;
        if (needs_d2h) {
            if (!can_transfer_pcie(e.aligned_bytes)) {
                ++pcie_bw_blocked_transitions_;
                return ShadowCacheStatus::BlockedByPcieBandwidth;
            }
            charge_pcie(e.aligned_bytes, summary);
        } else {
            ++clean_shadow_evictions_;
            if (summary != nullptr) ++summary->clean_shadow_evictions;
        }
        if (!e.has_ddr5_shadow_mirror) {
            e.has_ddr5_shadow_mirror = true;
            ddr5_shadow_used_bytes_ += e.ddr5_slot_bytes;
        }
        free_vram(e.gpu_device, e.aligned_bytes);
        e.tier = ShadowTier::Tier2Zen5Ddr5Shadow;
        e.gpu_device = GpuTargetDevice::NoneHostOnly;
        e.shadow_mirror_dirty = false;
        e.last_pcie_transition_step = step_;
        e.has_pcie_transitioned = true;
        ++demotions_t1_to_t2_;
        if (summary != nullptr) ++summary->demotions_t1_to_t2;
        return ShadowCacheStatus::Ok;
    }

    ShadowCacheStatus promote_t1_to_t0_internal(ShadowCacheEntry& e,
                                                bool allow_eviction,
                                                StepTransitionSummary* summary) {
        if (e.gpu_device != GpuTargetDevice::Rx7800XtGfx1101) return ShadowCacheStatus::HysteresisHeld;
        if (!mall_cooldown_ready(e)) { ++cooldown_blocked_transitions_; return ShadowCacheStatus::BlockedByCooldown; }
        if (e.aligned_bytes > topology_.rx7800xt.mall_usable_pin_cap_bytes) {
            return ShadowCacheStatus::RejectedCapacityNoNvme;
        }

        if (!can_fit_mall(e.aligned_bytes) && allow_eviction) {
            const std::uint64_t mall_cap = topology_.rx7800xt.mall_usable_pin_cap_bytes;
            const std::uint64_t free_mall = (mall_used_bytes_ <= mall_cap) ? (mall_cap - mall_used_bytes_) : 0ULL;
            std::uint64_t reclaimable = 0ULL;
            std::vector<ShadowCacheEntry*> victims;
            for (auto& kv : entries_) {
                ShadowCacheEntry& cand = kv.second;
                if (cand.block_id == e.block_id || cand.tier != ShadowTier::Tier0MallHotPin ||
                    !mall_cooldown_ready(cand) ||
                    e.heat_score < cand.heat_score + policy_.mall_eviction_hysteresis_margin) {
                    continue;
                }
                reclaimable = sota_common::saturating_add_u64(reclaimable, cand.aligned_bytes);
                victims.push_back(&cand);
            }
            if (sota_common::saturating_add_u64(free_mall, reclaimable) < e.aligned_bytes) {
                return ShadowCacheStatus::HysteresisHeld;
            }
            std::sort(victims.begin(), victims.end(),
                      [](const ShadowCacheEntry* a, const ShadowCacheEntry* b) noexcept {
                          return (a->heat_score != b->heat_score) ? (a->heat_score < b->heat_score)
                                                                  : (a->block_id < b->block_id);
                      });
            for (ShadowCacheEntry* v : victims) {
                if (can_fit_mall(e.aligned_bytes)) break;
                (void)demote_t0_to_t1_internal(*v, summary);
            }
        }

        if (!can_fit_mall(e.aligned_bytes)) return ShadowCacheStatus::HysteresisHeld;
        mall_used_bytes_ += e.aligned_bytes;
        e.tier = ShadowTier::Tier0MallHotPin;
        e.last_mall_transition_step = step_;
        e.has_mall_transitioned = true;
        ++promotions_t1_to_t0_;
        if (summary != nullptr) ++summary->promotions_t1_to_t0;
        return ShadowCacheStatus::Ok;
    }

    ShadowCacheStatus demote_t0_to_t1_internal(ShadowCacheEntry& e,
                                               StepTransitionSummary* summary) noexcept {
        if (!mall_cooldown_ready(e)) { ++cooldown_blocked_transitions_; return ShadowCacheStatus::BlockedByCooldown; }
        sub_clamped(mall_used_bytes_, e.aligned_bytes);
        e.tier = ShadowTier::Tier1VramResident;
        e.last_mall_transition_step = step_;
        e.has_mall_transitioned = true;
        ++demotions_t0_to_t1_;
        if (summary != nullptr) ++summary->demotions_t0_to_t1;
        return ShadowCacheStatus::Ok;
    }

    DualGpuZen5Topology topology_{};
    ShadowCachePolicy policy_{};
    std::uint64_t step_ = 0ULL;
    std::uint64_t next_slot_index_ = 0ULL;
    std::uint64_t mall_used_bytes_ = 0ULL;
    std::uint64_t rx7800xt_vram_used_bytes_ = 0ULL;
    std::uint64_t rtx3060_vram_used_bytes_ = 0ULL;
    std::uint64_t ddr5_shadow_used_bytes_ = 0ULL;
    std::uint64_t step_pcie_bytes_used_ = 0ULL;
    std::uint64_t promotions_t2_to_t1_ = 0ULL;
    std::uint64_t demotions_t1_to_t2_ = 0ULL;
    std::uint64_t promotions_t1_to_t0_ = 0ULL;
    std::uint64_t demotions_t0_to_t1_ = 0ULL;
    std::uint64_t cooldown_blocked_transitions_ = 0ULL;
    std::uint64_t pcie_bw_blocked_transitions_ = 0ULL;
    std::uint64_t clean_shadow_evictions_ = 0ULL;
    std::uint64_t nvme_spill_rejections_ = 0ULL;
    std::uint64_t policy_rejections_ = 0ULL;
    std::uint64_t total_pcie_bytes_transferred_ = 0ULL;
    std::unordered_map<std::uint64_t, ShadowCacheEntry> entries_{};
};

}  // namespace strata::core
