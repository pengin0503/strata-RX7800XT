#pragma once
// engine/include/strata/core/zen5_mall_shadow_cache.hpp
//
// Pack 24 Lane 6 (Original Novel Hybrid #13 — Zen5-MALL-ShadowCache):
// Dual-Tier GPU-MALL + Zen 5 L3-Aligned DDR5 Hot-Weight & KV Mirror.
//
// Target Hardware Architecture:
//   - Primary GPU: AMD Radeon RX 7800 XT (gfx1101)
//       64 MiB Infinity Cache (MALL), 52 MiB usable hot-pin cap, 16 GiB VRAM
//       (14848 MiB safe HIP cap), 64B cacheline / 256B MALL sector.
//   - Host CPU / Memory: AMD Ryzen 7 9700X (Zen 5, single CCD)
//       8C/16T, 32 MiB L3, 8 MiB L2 (1 MiB/core), 32 GiB DDR5-5600 (~75 GB/s),
//       64B cacheline & native 512-bit AVX-512 non-temporal streaming.
//   - Optional Secondary GPU: NVIDIA GeForce RTX 3060 (sm_86)
//       12 GiB VRAM (11264 MiB usable cap), 3 MiB L2 -> 28 GiB Dual-GPU total.
//
// Architecture & Safety Invariants:
//   1. Dynamic runtime env toggle `zen5_mall_shadow_cache_enabled()` reading
//      `STRATA_ZEN5_MALL_SHADOW_CACHE` on every call (default OFF, NEVER static-cached).
//   2. 3-Tier Placement & Hysteresis Promotion/Demotion Engine:
//        - Tier 0: RX 7800 XT GPU MALL hot pin (strictly capped at 52 MiB).
//        - Tier 1: GPU VRAM resident (RX 7800 XT 16 GiB + optional RTX 3060 12 GiB).
//        - Tier 2: Zen 5 L3-aligned pinned DDR5 shadow buffer with non-temporal
//                  AVX-512 512-bit streaming & prefetch distance calculation.
//   3. Clean-mirror demotion: unmodified weights/KV pages mirrored in Zen 5 DDR5
//      evict from VRAM with zero D2H PCIe traffic; dirty KV pages write back
//      under PCIe bandwidth caps.
//   4. PCIe thrash-prevention cooldown (per-block step cooldown + per-step PCIe
//      byte budget + dual-threshold hysteresis bands).
//   5. Strict invariants:
//        - 0-SSD PASS: zero disk paging; any NVMe/disk spill is strictly rejected.
//        - STRATA_KV_FP8=0: compile-time & runtime guard forbidding FP8 KV cache.
//        - STRATA_HC_Q8=0: compile-time & runtime guard forbidding Q8 hyper-connections.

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

// Hardware architectural constants.
inline constexpr std::uint64_t kShadowCacheRx7800XtMallTotalBytes = 64ULL << 20;      // 64 MiB MALL
inline constexpr std::uint64_t kRx7800XtMallUsablePinCapBytes = 52ULL << 20;  // 52 MiB pin cap
inline constexpr std::uint64_t kRx7800XtVramTotalBytes = 16ULL << 30;      // 16 GiB VRAM
inline constexpr std::uint64_t kRx7800XtVramUsableBytes = 14848ULL << 20;  // 14.5 GiB safe cap
inline constexpr std::uint64_t kRtx3060VramTotalBytes = 12ULL << 30;       // 12 GiB VRAM
inline constexpr std::uint64_t kRtx3060VramUsableBytes = 11264ULL << 20;   // 11.0 GiB safe cap
inline constexpr std::uint64_t kShadowCacheRtx3060L2Bytes = 3ULL << 20;               // 3 MiB L2
inline constexpr std::uint64_t kDualGpuTotalVramBytes =
    kRx7800XtVramTotalBytes + kRtx3060VramTotalBytes;                      // 28 GiB Dual-GPU
inline constexpr std::uint64_t kZen5L3Bytes = 32ULL << 20;                 // 32 MiB L3
inline constexpr std::uint64_t kZen5L2Bytes = 8ULL << 20;                  // 8 MiB L2 (8x1 MiB)
inline constexpr std::uint64_t kZen5Ddr5TotalBytes = 32ULL << 30;          // 32 GiB DDR5-5600
inline constexpr std::uint64_t kZen5Ddr5UsableShadowBytes = 24ULL << 30;   // 24 GiB pinned shadow
inline constexpr std::uint64_t kZen5CacheLineBytes = 64ULL;                // 64B cacheline
inline constexpr std::uint64_t kZen5Avx512VectorBytes = 64ULL;             // 512-bit streaming
inline constexpr std::uint64_t kZen5L3PageAlignBytes = 4096ULL;            // 4 KiB L3-aligned slot
inline constexpr bool kZen5MallZeroSsdPassRequired = true;

namespace zen5_mall_detail {

inline std::uint64_t align_up_u64(std::uint64_t value, std::uint64_t alignment) noexcept {
    if (value == 0ULL || alignment <= 1ULL) {
        return value;
    }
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

// Strict zero-or-unset env guard: returns true ONLY if unset, empty, or exact "0".
inline bool env_zero_or_unset(const char* name) noexcept {
    const char* v = opt::detail::read_env_cstr(name);
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    return v[0] == '0' && v[1] == '\0';
}

}  // namespace zen5_mall_detail

// Dynamic runtime env toggle: reads STRATA_ZEN5_MALL_SHADOW_CACHE on EVERY call.
// Default OFF; ONLY exact "1" enables. NEVER static-cached.
inline bool zen5_mall_shadow_cache_enabled() noexcept {
    return env_flag_enabled(kEnvZen5MallShadowCache);
}

// Dynamic runtime policy guards: STRATA_KV_FP8=0 and STRATA_HC_Q8=0.
inline bool zen5_mall_kv_fp8_policy_ok() noexcept {
    return zen5_mall_detail::env_zero_or_unset(kEnvZen5MallKvFp8);
}

inline bool zen5_mall_hc_q8_policy_ok() noexcept {
    return zen5_mall_detail::env_zero_or_unset(kEnvZen5MallHcQ8);
}

inline bool zen5_mall_zero_ssd_env_ok() noexcept {
    return zen5_mall_detail::env_zero_or_unset(kEnvZen5MallAllowSsdSpill);
}

enum class ShadowTier : std::uint8_t {
    Tier0MallHotPin = 0,      // RX 7800 XT 52 MiB MALL pin
    Tier1VramResident = 1,    // GPU VRAM (RX 7800 XT + optional RTX 3060)
    Tier2Zen5Ddr5Shadow = 2,  // Zen 5 L3-aligned pinned DDR5 shadow buffer
    NvmeDiskForbidden = 3,    // Strictly forbidden by 0-SSD PASS
};

inline constexpr const char* shadow_tier_name(ShadowTier tier) noexcept {
    switch (tier) {
        case ShadowTier::Tier0MallHotPin:
            return "Tier0_GPU_MALL_HotPin";
        case ShadowTier::Tier1VramResident:
            return "Tier1_GPU_VRAM_Resident";
        case ShadowTier::Tier2Zen5Ddr5Shadow:
            return "Tier2_Zen5_DDR5_Shadow";
        case ShadowTier::NvmeDiskForbidden:
            return "FORBIDDEN_NVMe_Spill";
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
        case GpuTargetDevice::NoneHostOnly:
            return "Host_Zen5_DDR5";
        case GpuTargetDevice::Rx7800XtGfx1101:
            return "RX7800XT_gfx1101";
        case GpuTargetDevice::Rtx3060Sm86:
            return "RTX3060_sm_86";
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
    None = 0,
    Fp16 = 1,
    Bf16 = 2,
    Q8_0 = 3,
    Q4_0 = 4,
    Fp8Forbidden = 5,  // Strictly rejected under STRATA_KV_FP8=0
};

enum class HcWeightPrecision : std::uint8_t {
    None = 0,
    Bf16 = 1,
    Fp16 = 2,
    Fp32 = 3,
    Q8Forbidden = 4,  // Strictly rejected under STRATA_HC_Q8=0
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
        case ShadowCacheStatus::Ok:
            return "Ok";
        case ShadowCacheStatus::FeatureDisabled:
            return "FeatureDisabled";
        case ShadowCacheStatus::RejectedNvmeSpill:
            return "RejectedNvmeSpill";
        case ShadowCacheStatus::RejectedKvFp8Policy:
            return "RejectedKvFp8Policy";
        case ShadowCacheStatus::RejectedHcQ8Policy:
            return "RejectedHcQ8Policy";
        case ShadowCacheStatus::RejectedInvalidArgs:
            return "RejectedInvalidArgs";
        case ShadowCacheStatus::RejectedCapacityNoNvme:
            return "RejectedCapacityNoNvme";
        case ShadowCacheStatus::RejectedDuplicateId:
            return "RejectedDuplicateId";
        case ShadowCacheStatus::NotFound:
            return "NotFound";
        case ShadowCacheStatus::BlockedByCooldown:
            return "BlockedByCooldown";
        case ShadowCacheStatus::BlockedByPcieBandwidth:
            return "BlockedByPcieBandwidth";
        case ShadowCacheStatus::HysteresisHeld:
            return "HysteresisHeld";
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
    double pcie_effective_gbps = 25.0;  // PCIe Gen4 x16 unidirectional sustained

    constexpr bool is_valid() const noexcept {
        return mall_total_bytes == kShadowCacheRx7800XtMallTotalBytes &&
               mall_usable_pin_cap_bytes > 0ULL &&
               mall_usable_pin_cap_bytes <= kRx7800XtMallUsablePinCapBytes &&
               mall_usable_pin_cap_bytes <= mall_total_bytes &&
               vram_total_bytes > 0ULL &&
               vram_usable_bytes > 0ULL &&
               vram_usable_bytes <= vram_total_bytes &&
               cacheline_bytes == 64u &&
               mall_sector_bytes >= 64u &&
               zen5_mall_detail::is_finite_positive_double(pcie_effective_gbps);
    }
};

struct Rtx3060HardwareSpec {
    bool enabled = false;
    std::uint64_t vram_total_bytes = kRtx3060VramTotalBytes;
    std::uint64_t vram_usable_bytes = kRtx3060VramUsableBytes;
    std::uint64_t l2_bytes = kShadowCacheRtx3060L2Bytes;
    double pcie_effective_gbps = 12.5;  // Secondary slot sustained H2D/D2H

    constexpr bool is_valid() const noexcept {
        if (!enabled) {
            return true;
        }
        return vram_total_bytes > 0ULL &&
               vram_usable_bytes > 0ULL &&
               vram_usable_bytes <= vram_total_bytes &&
               l2_bytes > 0ULL &&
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
    double ddr5_bandwidth_gbps = 75.0;  // DDR5-5600 dual-channel
    double ddr5_latency_ns = 72.0;      // Typical Zen 5 DDR5-5600 loaded latency

    constexpr bool is_valid() const noexcept {
        return physical_cores > 0u &&
               logical_threads >= physical_cores &&
               l3_bytes > 0ULL &&
               l2_bytes > 0ULL &&
               ddr5_total_bytes > 0ULL &&
               ddr5_usable_shadow_bytes > 0ULL &&
               ddr5_usable_shadow_bytes <= ddr5_total_bytes &&
               cacheline_bytes == 64ULL &&
               avx512_vector_bytes == 64ULL &&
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

    static constexpr DualGpuZen5Topology rx7800xt_zen5_single() noexcept {
        DualGpuZen5Topology t{};
        t.rtx3060.enabled = false;
        return t;
    }

    static constexpr DualGpuZen5Topology rx7800xt_rtx3060_zen5_dual() noexcept {
        DualGpuZen5Topology t{};
        t.rtx3060.enabled = true;
        return t;
    }

    constexpr bool is_dual_gpu() const noexcept {
        return rtx3060.enabled;
    }

    constexpr std::uint64_t total_vram_bytes() const noexcept {
        return rtx3060.enabled
                   ? sota_common::saturating_add_u64(rx7800xt.vram_total_bytes,
                                                          rtx3060.vram_total_bytes)
                   : rx7800xt.vram_total_bytes;
    }

    constexpr std::uint64_t usable_vram_bytes() const noexcept {
        return rtx3060.enabled
                   ? sota_common::saturating_add_u64(rx7800xt.vram_usable_bytes,
                                                          rtx3060.vram_usable_bytes)
                   : rx7800xt.vram_usable_bytes;
    }

    constexpr bool is_valid() const noexcept {
        return rx7800xt.is_valid() && zen5.is_valid() && rtx3060.is_valid();
    }
};

// Zen 5 L3-aligned DDR5 shadow layout & non-temporal AVX-512 prefetch plan.
struct Zen5ShadowPrefetchPlan {
    bool valid = false;
    std::uint64_t raw_bytes = 0ULL;
    std::uint64_t aligned_bytes = 0ULL;            // 64B cacheline / AVX-512 512-bit aligned
    std::uint64_t l3_aligned_slot_bytes = 0ULL;    // 4 KiB L3-aligned shadow stride
    std::uint64_t l3_color_offset_bytes = 0ULL;    // Cacheline-aligned L3 set-coloring offset
    std::uint64_t avx512_stream_vectors = 0ULL;    // Number of 512-bit (64B) streaming vectors
    std::uint32_t nt_prefetch_distance_lines = 0u; // Non-temporal PREFETCHNTA lookahead lines
    std::uint64_t nt_prefetch_distance_bytes = 0ULL;
    bool use_non_temporal_streaming = false;       // Bypass L3 write-allocate on large streams
    double estimated_ddr5_stream_us = 0.0;
};

inline Zen5ShadowPrefetchPlan compute_zen5_nt_prefetch_plan(
    std::uint64_t raw_bytes,
    std::uint64_t block_index,
    const Zen5HostHardwareSpec& host = Zen5HostHardwareSpec{}) noexcept {
    Zen5ShadowPrefetchPlan plan{};
    if (raw_bytes == 0ULL || !host.is_valid() ||
        !std::isfinite(host.ddr5_bandwidth_gbps) || !std::isfinite(host.ddr5_latency_ns)) {
        return plan;
    }
    const std::uint64_t max_alignable =
        std::numeric_limits<std::uint64_t>::max() - host.l3_page_align_bytes;
    if (raw_bytes > max_alignable) {
        return plan;
    }

    const std::uint64_t aligned = zen5_mall_detail::align_up_u64(raw_bytes, host.cacheline_bytes);
    const std::uint64_t l3_slot =
        zen5_mall_detail::align_up_u64(aligned, host.l3_page_align_bytes);
    const std::uint64_t vectors = aligned / host.avx512_vector_bytes;

    // L3 set-coloring offset: rotate across 64 cacheline banks inside one 4 KiB page
    // to reduce L3 set-associativity conflict misses across concurrently streamed layers.
    const std::uint64_t color_banks = host.l3_page_align_bytes / host.cacheline_bytes;
    const std::uint64_t color_offset =
        (color_banks > 0ULL) ? ((block_index % color_banks) * host.cacheline_bytes) : 0ULL;

    // Little's Law prefetch distance: BDP = bandwidth (bytes/ns) * latency (ns).
    // At 75 GB/s * 72 ns = 5400 bytes -> ~85 cachelines across 8 cores, or ~11..16 lines/core.
    // Clamp per-stream lookahead to [4, 64] cachelines (256B..4096B) and never exceed block lines.
    const double per_core_bw_bytes_per_ns =
        host.ddr5_bandwidth_gbps / static_cast<double>(host.physical_cores);
    const double bdp_bytes = per_core_bw_bytes_per_ns * host.ddr5_latency_ns;
    const double raw_lines_d = std::ceil(bdp_bytes / static_cast<double>(host.cacheline_bytes));
    std::uint64_t target_lines = 4ULL;
    if (!std::isfinite(raw_lines_d) || raw_lines_d >= 64.0) {
        target_lines = 64ULL;
    } else if (raw_lines_d > 4.0) {
        target_lines = static_cast<std::uint64_t>(raw_lines_d);
    }
    if (vectors > 0ULL && target_lines > vectors) {
        target_lines = vectors;
    }

    // Use non-temporal AVX-512 streaming (vmovntdqa/vmovntdq + PREFETCHNTA) whenever
    // the block exceeds half of one Zen 5 core's L2 (512 KiB) so streaming cold weights
    // does not evict hot L2/L3 metadata.
    const std::uint64_t per_core_l2 = host.l2_bytes / host.physical_cores;
    const std::uint64_t nt_threshold = per_core_l2 / 2ULL;  // 512 KiB on Ryzen 7 9700X
    const bool use_nt = (aligned >= nt_threshold);

    // Bandwidth in bytes/us = GB/s * 1000.0 (1 GB/s = 1000 bytes/us).
    const double stream_us =
        static_cast<double>(aligned) / (host.ddr5_bandwidth_gbps * 1000.0);

    plan.valid = std::isfinite(stream_us);
    plan.raw_bytes = raw_bytes;
    plan.aligned_bytes = aligned;
    plan.l3_aligned_slot_bytes = l3_slot;
    plan.l3_color_offset_bytes = color_offset;
    plan.avx512_stream_vectors = vectors;
    plan.nt_prefetch_distance_lines = static_cast<std::uint32_t>(target_lines);
    plan.nt_prefetch_distance_bytes = target_lines * host.cacheline_bytes;
    plan.use_non_temporal_streaming = use_nt;
    plan.estimated_ddr5_stream_us = stream_us;
    return plan;
}

struct ShadowCachePolicy {
    // 0-SSD PASS invariants: MUST remain false / true respectively.
    bool allow_nvme_spill = false;
    bool enforce_zero_ssd_pass = true;

    // Heat score EWMA & idle decay.
    double ewma_alpha = 0.35;
    double idle_decay_per_step = 0.92;

    // Dual-threshold hysteresis bands (strictly demote < promote).
    double promote_t2_to_t1_threshold = 0.70;
    double demote_t1_to_t2_threshold = 0.30;
    double promote_t1_to_t0_threshold = 0.85;
    double demote_t0_to_t1_threshold = 0.50;
    double mall_eviction_hysteresis_margin = 0.15;

    // PCIe & MALL thrash-prevention cooldowns.
    std::uint64_t pcie_cooldown_steps = 8ULL;
    std::uint64_t mall_cooldown_steps = 4ULL;
    std::uint64_t max_pcie_bytes_per_step = 64ULL << 20;  // 64 MiB/step PCIe cap

    // Mirror hot weights & KV in Zen 5 L3-aligned DDR5 so clean VRAM evictions are zero-D2H.
    bool keep_ddr5_shadow_mirror = true;

    bool is_valid() const noexcept {
        if (allow_nvme_spill || !enforce_zero_ssd_pass) {
            return false;
        }
        if (!std::isfinite(ewma_alpha) || ewma_alpha <= 0.0 || ewma_alpha > 1.0) {
            return false;
        }
        if (!std::isfinite(idle_decay_per_step) || idle_decay_per_step <= 0.0 ||
            idle_decay_per_step > 1.0) {
            return false;
        }
        if (!std::isfinite(promote_t2_to_t1_threshold) ||
            !std::isfinite(demote_t1_to_t2_threshold) ||
            !std::isfinite(promote_t1_to_t0_threshold) ||
            !std::isfinite(demote_t0_to_t1_threshold) ||
            !std::isfinite(mall_eviction_hysteresis_margin)) {
            return false;
        }
        if (!(demote_t1_to_t2_threshold >= 0.0 &&
              demote_t1_to_t2_threshold < promote_t2_to_t1_threshold &&
              promote_t2_to_t1_threshold <= 1.0)) {
            return false;
        }
        if (!(demote_t0_to_t1_threshold >= 0.0 &&
              demote_t0_to_t1_threshold < promote_t1_to_t0_threshold &&
              promote_t1_to_t0_threshold <= 1.0)) {
            return false;
        }
        if (mall_eviction_hysteresis_margin < 0.0 || mall_eviction_hysteresis_margin > 1.0) {
            return false;
        }
        if (max_pcie_bytes_per_step == 0ULL) {
            return false;
        }
        return true;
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
    std::uint64_t nvme_bytes_used = 0ULL;  // Strictly 0 under 0-SSD PASS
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
        if (!policy_.enforce_zero_ssd_pass || policy_.allow_nvme_spill ||
            !zen5_mall_zero_ssd_env_ok()) {
            return ShadowCacheStatus::RejectedNvmeSpill;
        }
        if (!zen5_mall_kv_fp8_policy_ok()) {
            return ShadowCacheStatus::RejectedKvFp8Policy;
        }
        if (!zen5_mall_hc_q8_policy_ok()) {
            return ShadowCacheStatus::RejectedHcQ8Policy;
        }
        if (!topology_.is_valid() || !policy_.is_valid()) {
            return ShadowCacheStatus::RejectedInvalidArgs;
        }
        return ShadowCacheStatus::Ok;
    }

    ShadowCacheStatus register_block(const ShadowBlockDesc& desc) {
        const ShadowCacheStatus env_status = validate_policy_and_env();
        if (env_status != ShadowCacheStatus::Ok) {
            if (env_status == ShadowCacheStatus::RejectedNvmeSpill) {
                ++nvme_spill_rejections_;
            } else {
                ++policy_rejections_;
            }
            return env_status;
        }
        if (desc.initial_tier == ShadowTier::NvmeDiskForbidden) {
            ++nvme_spill_rejections_;
            return ShadowCacheStatus::RejectedNvmeSpill;
        }
        if (desc.initial_tier != ShadowTier::Tier0MallHotPin &&
            desc.initial_tier != ShadowTier::Tier1VramResident &&
            desc.initial_tier != ShadowTier::Tier2Zen5Ddr5Shadow) {
            return ShadowCacheStatus::RejectedInvalidArgs;
        }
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
        if (entries_.find(desc.block_id) != entries_.end()) {
            return ShadowCacheStatus::RejectedDuplicateId;
        }

        const Zen5ShadowPrefetchPlan plan =
            compute_zen5_nt_prefetch_plan(desc.size_bytes, next_slot_index_, topology_.zen5);
        if (!plan.valid || plan.aligned_bytes == 0ULL) {
            return ShadowCacheStatus::RejectedInvalidArgs;
        }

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

        // Reserve DDR5 shadow mirror if enabled or if placing directly in Tier 2.
        const bool needs_ddr5 =
            policy_.keep_ddr5_shadow_mirror || (desc.initial_tier == ShadowTier::Tier2Zen5Ddr5Shadow);
        if (needs_ddr5) {
            if (ddr5_shadow_used_bytes_ > topology_.zen5.ddr5_usable_shadow_bytes ||
                entry.ddr5_slot_bytes >
                    (topology_.zen5.ddr5_usable_shadow_bytes - ddr5_shadow_used_bytes_)) {
                ++nvme_spill_rejections_;
                return ShadowCacheStatus::RejectedCapacityNoNvme;
            }
        }

        // Determine actual placement tier without EVER spilling to NVMe.
        if (desc.initial_tier == ShadowTier::Tier0MallHotPin) {
            if (can_fit_mall(entry.aligned_bytes) &&
                can_fit_rx7800xt_vram(entry.aligned_bytes)) {
                entry.tier = ShadowTier::Tier0MallHotPin;
                entry.gpu_device = GpuTargetDevice::Rx7800XtGfx1101;
                mall_used_bytes_ += entry.aligned_bytes;
                rx7800xt_vram_used_bytes_ += entry.aligned_bytes;
            } else {
                // Fall back to Tier 1 VRAM if MALL 52 MiB pin cap is full.
                if (!try_allocate_tier1_vram(entry)) {
                    if (!needs_ddr5 &&
                        (ddr5_shadow_used_bytes_ > topology_.zen5.ddr5_usable_shadow_bytes ||
                         entry.ddr5_slot_bytes >
                             (topology_.zen5.ddr5_usable_shadow_bytes - ddr5_shadow_used_bytes_))) {
                        ++nvme_spill_rejections_;
                        return ShadowCacheStatus::RejectedCapacityNoNvme;
                    }
                    entry.tier = ShadowTier::Tier2Zen5Ddr5Shadow;
                    entry.gpu_device = GpuTargetDevice::NoneHostOnly;
                }
            }
        } else if (desc.initial_tier == ShadowTier::Tier1VramResident) {
            if (!try_allocate_tier1_vram(entry)) {
                if (!needs_ddr5 &&
                    (ddr5_shadow_used_bytes_ > topology_.zen5.ddr5_usable_shadow_bytes ||
                     entry.ddr5_slot_bytes >
                         (topology_.zen5.ddr5_usable_shadow_bytes - ddr5_shadow_used_bytes_))) {
                    ++nvme_spill_rejections_;
                    return ShadowCacheStatus::RejectedCapacityNoNvme;
                }
                entry.tier = ShadowTier::Tier2Zen5Ddr5Shadow;
                entry.gpu_device = GpuTargetDevice::NoneHostOnly;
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
        if (!zen5_mall_shadow_cache_enabled()) {
            return ShadowCacheStatus::FeatureDisabled;
        }
        return register_block(desc);
    }

    ShadowCacheStatus record_access(std::uint64_t block_id,
                                    double intensity = 1.0,
                                    bool dirty_write = false) noexcept {
        if (!std::isfinite(intensity) || !policy_.is_valid()) {
            return ShadowCacheStatus::RejectedInvalidArgs;
        }
        const auto it = entries_.find(block_id);
        if (it == entries_.end()) {
            return ShadowCacheStatus::NotFound;
        }
        const double clamped = zen5_mall_detail::clamp_unit(intensity);
        ShadowCacheEntry& e = it->second;
        e.heat_score = zen5_mall_detail::clamp_unit(
            (1.0 - policy_.ewma_alpha) * e.heat_score + policy_.ewma_alpha * clamped);
        ++e.hit_count;
        e.last_access_step = step_;
        if (dirty_write && e.tier != ShadowTier::Tier2Zen5Ddr5Shadow) {
            e.shadow_mirror_dirty = true;
        }
        return ShadowCacheStatus::Ok;
    }

    // Explicit tier move with full invariant enforcement (0-SSD PASS, 52 MiB MALL cap, cooldown).
    ShadowCacheStatus request_tier_move(std::uint64_t block_id, ShadowTier target_tier) {
        const ShadowCacheStatus env_status = validate_policy_and_env();
        if (env_status != ShadowCacheStatus::Ok) {
            if (env_status == ShadowCacheStatus::RejectedNvmeSpill) {
                ++nvme_spill_rejections_;
            } else {
                ++policy_rejections_;
            }
            return env_status;
        }
        if (target_tier == ShadowTier::NvmeDiskForbidden) {
            ++nvme_spill_rejections_;
            return ShadowCacheStatus::RejectedNvmeSpill;
        }
        if (target_tier != ShadowTier::Tier0MallHotPin &&
            target_tier != ShadowTier::Tier1VramResident &&
            target_tier != ShadowTier::Tier2Zen5Ddr5Shadow) {
            return ShadowCacheStatus::RejectedInvalidArgs;
        }
        const auto it = entries_.find(block_id);
        if (it == entries_.end()) {
            return ShadowCacheStatus::NotFound;
        }
        ShadowCacheEntry& e = it->second;
        if (e.tier == target_tier) {
            return ShadowCacheStatus::Ok;
        }

        if (target_tier == ShadowTier::Tier0MallHotPin) {
            if (e.aligned_bytes > topology_.rx7800xt.mall_usable_pin_cap_bytes) {
                return ShadowCacheStatus::RejectedCapacityNoNvme;
            }
            if (e.tier == ShadowTier::Tier2Zen5Ddr5Shadow) {
                const ShadowCacheStatus t1_st = promote_t2_to_t1_internal(e, nullptr);
                if (t1_st != ShadowCacheStatus::Ok) {
                    return t1_st;
                }
            }
            return promote_t1_to_t0_internal(e, /*allow_eviction=*/true, nullptr);
        }
        if (target_tier == ShadowTier::Tier1VramResident) {
            if (e.tier == ShadowTier::Tier0MallHotPin) {
                return demote_t0_to_t1_internal(e, nullptr);
            }
            return promote_t2_to_t1_internal(e, nullptr);
        }
        // target_tier == ShadowTier::Tier2Zen5Ddr5Shadow
        if (e.tier == ShadowTier::Tier0MallHotPin) {
            const ShadowCacheStatus d0 = demote_t0_to_t1_internal(e, nullptr);
            if (d0 != ShadowCacheStatus::Ok) {
                return d0;
            }
        }
        return demote_t1_to_t2_internal(e, nullptr);
    }

    StepTransitionSummary step_maintenance() {
        StepTransitionSummary summary{};
        const ShadowCacheStatus env_status = validate_policy_and_env();
        if (env_status != ShadowCacheStatus::Ok) {
            summary.status = env_status;
            summary.step = step_;
            summary.zero_ssd_pass = true;
            if (env_status == ShadowCacheStatus::RejectedNvmeSpill) {
                ++nvme_spill_rejections_;
            } else {
                ++policy_rejections_;
            }
            return summary;
        }

        ++step_;
        step_pcie_bytes_used_ = 0ULL;
        summary.step = step_;

        // Decay idle blocks (those not accessed in the previous step).
        std::vector<std::uint64_t> ids;
        ids.reserve(entries_.size());
        for (auto& kv : entries_) {
            ShadowCacheEntry& e = kv.second;
            if (step_ > e.last_access_step && (step_ - e.last_access_step) > 1ULL) {
                e.heat_score = zen5_mall_detail::clamp_unit(
                    e.heat_score * policy_.idle_decay_per_step);
            }
            ids.push_back(kv.first);
        }

        // Phase 1: Demotions (coldest first) to free MALL / VRAM headroom before promotions.
        std::sort(ids.begin(), ids.end(), [this](std::uint64_t a, std::uint64_t b) {
            const double ha = entries_.at(a).heat_score;
            const double hb = entries_.at(b).heat_score;
            if (ha != hb) {
                return ha < hb;
            }
            return a < b;
        });

        for (std::uint64_t id : ids) {
            ShadowCacheEntry& e = entries_.at(id);
            if (e.tier == ShadowTier::Tier0MallHotPin &&
                e.heat_score <= policy_.demote_t0_to_t1_threshold) {
                const ShadowCacheStatus st = demote_t0_to_t1_internal(e, &summary);
                if (st == ShadowCacheStatus::BlockedByCooldown) {
                    ++summary.cooldown_blocked;
                }
            }
            if (e.tier == ShadowTier::Tier1VramResident &&
                e.heat_score <= policy_.demote_t1_to_t2_threshold) {
                const ShadowCacheStatus st = demote_t1_to_t2_internal(e, &summary);
                if (st == ShadowCacheStatus::BlockedByCooldown) {
                    ++summary.cooldown_blocked;
                } else if (st == ShadowCacheStatus::BlockedByPcieBandwidth) {
                    ++summary.pcie_bw_blocked;
                }
            }
        }

        // Phase 2: Promotions (hottest first) into VRAM and 52 MiB MALL pin.
        std::sort(ids.begin(), ids.end(), [this](std::uint64_t a, std::uint64_t b) {
            const double ha = entries_.at(a).heat_score;
            const double hb = entries_.at(b).heat_score;
            if (ha != hb) {
                return ha > hb;
            }
            return a < b;
        });

        for (std::uint64_t id : ids) {
            ShadowCacheEntry& e = entries_.at(id);
            if (e.tier == ShadowTier::Tier2Zen5Ddr5Shadow &&
                e.heat_score >= policy_.promote_t2_to_t1_threshold) {
                const ShadowCacheStatus st = promote_t2_to_t1_internal(e, &summary);
                if (st == ShadowCacheStatus::BlockedByCooldown) {
                    ++summary.cooldown_blocked;
                } else if (st == ShadowCacheStatus::BlockedByPcieBandwidth) {
                    ++summary.pcie_bw_blocked;
                }
            }
            if (e.tier == ShadowTier::Tier1VramResident &&
                e.heat_score >= policy_.promote_t1_to_t0_threshold) {
                const ShadowCacheStatus st =
                    promote_t1_to_t0_internal(e, /*allow_eviction=*/true, &summary);
                if (st == ShadowCacheStatus::BlockedByCooldown) {
                    ++summary.cooldown_blocked;
                }
            }
        }

        summary.status = ShadowCacheStatus::Ok;
        summary.zero_ssd_pass = true;
        return summary;
    }

    StepTransitionSummary step_maintenance_if_enabled() {
        StepTransitionSummary summary{};
        summary.step = step_;
        summary.zero_ssd_pass = true;
        if (!zen5_mall_shadow_cache_enabled()) {
            summary.status = ShadowCacheStatus::FeatureDisabled;
            return summary;
        }
        return step_maintenance();
    }

    ShadowCacheStatus remove_block(std::uint64_t block_id) noexcept {
        const auto it = entries_.find(block_id);
        if (it == entries_.end()) {
            return ShadowCacheStatus::NotFound;
        }
        const ShadowCacheEntry& e = it->second;
        if (e.tier == ShadowTier::Tier0MallHotPin) {
            mall_used_bytes_ = (mall_used_bytes_ >= e.aligned_bytes)
                                   ? (mall_used_bytes_ - e.aligned_bytes)
                                   : 0ULL;
        }
        if (e.tier == ShadowTier::Tier0MallHotPin || e.tier == ShadowTier::Tier1VramResident) {
            free_vram(e.gpu_device, e.aligned_bytes);
        }
        if (e.has_ddr5_shadow_mirror) {
            ddr5_shadow_used_bytes_ = (ddr5_shadow_used_bytes_ >= e.ddr5_slot_bytes)
                                          ? (ddr5_shadow_used_bytes_ - e.ddr5_slot_bytes)
                                          : 0ULL;
        }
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
            switch (kv.second.tier) {
                case ShadowTier::Tier0MallHotPin:
                    ++s.tier0_mall_blocks;
                    break;
                case ShadowTier::Tier1VramResident:
                    ++s.tier1_vram_blocks;
                    break;
                case ShadowTier::Tier2Zen5Ddr5Shadow:
                    ++s.tier2_ddr5_blocks;
                    break;
                case ShadowTier::NvmeDiskForbidden:
                    break;
            }
        }
        s.mall_used_bytes = mall_used_bytes_;
        s.mall_cap_bytes = topology_.rx7800xt.mall_usable_pin_cap_bytes;
        s.rx7800xt_vram_used_bytes = rx7800xt_vram_used_bytes_;
        s.rx7800xt_vram_cap_bytes = topology_.rx7800xt.vram_usable_bytes;
        s.rtx3060_vram_used_bytes = rtx3060_vram_used_bytes_;
        s.rtx3060_vram_cap_bytes =
            topology_.rtx3060.enabled ? topology_.rtx3060.vram_usable_bytes : 0ULL;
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
    bool can_fit_mall(std::uint64_t bytes) const noexcept {
        return mall_used_bytes_ <= topology_.rx7800xt.mall_usable_pin_cap_bytes &&
               bytes <= (topology_.rx7800xt.mall_usable_pin_cap_bytes - mall_used_bytes_);
    }

    bool can_fit_rx7800xt_vram(std::uint64_t bytes) const noexcept {
        return rx7800xt_vram_used_bytes_ <= topology_.rx7800xt.vram_usable_bytes &&
               bytes <= (topology_.rx7800xt.vram_usable_bytes - rx7800xt_vram_used_bytes_);
    }

    bool can_fit_rtx3060_vram(std::uint64_t bytes) const noexcept {
        if (!topology_.rtx3060.enabled) {
            return false;
        }
        return rtx3060_vram_used_bytes_ <= topology_.rtx3060.vram_usable_bytes &&
               bytes <= (topology_.rtx3060.vram_usable_bytes - rtx3060_vram_used_bytes_);
    }

    bool try_allocate_tier1_vram(ShadowCacheEntry& entry) noexcept {
        if (entry.prefer_rtx3060_secondary && can_fit_rtx3060_vram(entry.aligned_bytes)) {
            rtx3060_vram_used_bytes_ += entry.aligned_bytes;
            entry.tier = ShadowTier::Tier1VramResident;
            entry.gpu_device = GpuTargetDevice::Rtx3060Sm86;
            return true;
        }
        if (can_fit_rx7800xt_vram(entry.aligned_bytes)) {
            rx7800xt_vram_used_bytes_ += entry.aligned_bytes;
            entry.tier = ShadowTier::Tier1VramResident;
            entry.gpu_device = GpuTargetDevice::Rx7800XtGfx1101;
            return true;
        }
        if (can_fit_rtx3060_vram(entry.aligned_bytes)) {
            rtx3060_vram_used_bytes_ += entry.aligned_bytes;
            entry.tier = ShadowTier::Tier1VramResident;
            entry.gpu_device = GpuTargetDevice::Rtx3060Sm86;
            return true;
        }
        return false;
    }

    void free_vram(GpuTargetDevice dev, std::uint64_t bytes) noexcept {
        if (dev == GpuTargetDevice::Rx7800XtGfx1101) {
            rx7800xt_vram_used_bytes_ = (rx7800xt_vram_used_bytes_ >= bytes)
                                            ? (rx7800xt_vram_used_bytes_ - bytes)
                                            : 0ULL;
        } else if (dev == GpuTargetDevice::Rtx3060Sm86) {
            rtx3060_vram_used_bytes_ = (rtx3060_vram_used_bytes_ >= bytes)
                                           ? (rtx3060_vram_used_bytes_ - bytes)
                                           : 0ULL;
        }
    }

    bool pcie_cooldown_ready(const ShadowCacheEntry& e) const noexcept {
        if (!e.has_pcie_transitioned) {
            return true;
        }
        return (step_ >= e.last_pcie_transition_step) &&
               ((step_ - e.last_pcie_transition_step) >= policy_.pcie_cooldown_steps);
    }

    bool mall_cooldown_ready(const ShadowCacheEntry& e) const noexcept {
        if (!e.has_mall_transitioned) {
            return true;
        }
        return (step_ >= e.last_mall_transition_step) &&
               ((step_ - e.last_mall_transition_step) >= policy_.mall_cooldown_steps);
    }

    bool can_transfer_pcie(std::uint64_t bytes) const noexcept {
        return step_pcie_bytes_used_ <= policy_.max_pcie_bytes_per_step &&
               bytes <= (policy_.max_pcie_bytes_per_step - step_pcie_bytes_used_);
    }

    ShadowCacheStatus promote_t2_to_t1_internal(ShadowCacheEntry& e,
                                                StepTransitionSummary* summary) noexcept {
        if (!pcie_cooldown_ready(e)) {
            ++cooldown_blocked_transitions_;
            return ShadowCacheStatus::BlockedByCooldown;
        }
        if (!can_transfer_pcie(e.aligned_bytes)) {
            ++pcie_bw_blocked_transitions_;
            return ShadowCacheStatus::BlockedByPcieBandwidth;
        }
        if (!try_allocate_tier1_vram(e)) {
            return ShadowCacheStatus::RejectedCapacityNoNvme;
        }
        step_pcie_bytes_used_ += e.aligned_bytes;
        total_pcie_bytes_transferred_ =
            sota_common::saturating_add_u64(total_pcie_bytes_transferred_, e.aligned_bytes);
        e.last_pcie_transition_step = step_;
        e.has_pcie_transitioned = true;
        e.shadow_mirror_dirty = false;
        ++promotions_t2_to_t1_;
        if (summary != nullptr) {
            ++summary->promotions_t2_to_t1;
            summary->pcie_bytes_transferred = sota_common::saturating_add_u64(
                summary->pcie_bytes_transferred, e.aligned_bytes);
        }
        return ShadowCacheStatus::Ok;
    }

    ShadowCacheStatus demote_t1_to_t2_internal(ShadowCacheEntry& e,
                                               StepTransitionSummary* summary) noexcept {
        if (!pcie_cooldown_ready(e)) {
            ++cooldown_blocked_transitions_;
            return ShadowCacheStatus::BlockedByCooldown;
        }
        // Ensure DDR5 shadow backing exists; never spill to NVMe.
        if (!e.has_ddr5_shadow_mirror) {
            if (ddr5_shadow_used_bytes_ > topology_.zen5.ddr5_usable_shadow_bytes ||
                e.ddr5_slot_bytes >
                    (topology_.zen5.ddr5_usable_shadow_bytes - ddr5_shadow_used_bytes_)) {
                ++nvme_spill_rejections_;
                return ShadowCacheStatus::RejectedCapacityNoNvme;
            }
        }
        // Clean shadow mirror eviction requires ZERO D2H PCIe transfer!
        const bool needs_d2h_writeback = (!e.has_ddr5_shadow_mirror) || e.shadow_mirror_dirty;
        if (needs_d2h_writeback) {
            if (!can_transfer_pcie(e.aligned_bytes)) {
                ++pcie_bw_blocked_transitions_;
                return ShadowCacheStatus::BlockedByPcieBandwidth;
            }
            step_pcie_bytes_used_ += e.aligned_bytes;
            total_pcie_bytes_transferred_ = sota_common::saturating_add_u64(
                total_pcie_bytes_transferred_, e.aligned_bytes);
            if (summary != nullptr) {
                summary->pcie_bytes_transferred = sota_common::saturating_add_u64(
                    summary->pcie_bytes_transferred, e.aligned_bytes);
            }
        } else {
            ++clean_shadow_evictions_;
            if (summary != nullptr) {
                ++summary->clean_shadow_evictions;
            }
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
        if (summary != nullptr) {
            ++summary->demotions_t1_to_t2;
        }
        return ShadowCacheStatus::Ok;
    }

    ShadowCacheStatus promote_t1_to_t0_internal(ShadowCacheEntry& e,
                                                bool allow_eviction,
                                                StepTransitionSummary* summary) noexcept {
        // MALL (52 MiB pin) exists exclusively on RX 7800 XT (gfx1101).
        if (e.gpu_device != GpuTargetDevice::Rx7800XtGfx1101) {
            return ShadowCacheStatus::HysteresisHeld;
        }
        if (!mall_cooldown_ready(e)) {
            ++cooldown_blocked_transitions_;
            return ShadowCacheStatus::BlockedByCooldown;
        }
        if (e.aligned_bytes > topology_.rx7800xt.mall_usable_pin_cap_bytes) {
            return ShadowCacheStatus::RejectedCapacityNoNvme;
        }

        // Evict coldest MALL pin(s) only if candidate beats them by hysteresis margin
        // AND the total reclaimable MALL headroom is sufficient (atomic: never partially evict).
        if (!can_fit_mall(e.aligned_bytes) && allow_eviction) {
            const std::uint64_t mall_cap = topology_.rx7800xt.mall_usable_pin_cap_bytes;
            const std::uint64_t free_mall =
                (mall_used_bytes_ <= mall_cap) ? (mall_cap - mall_used_bytes_) : 0ULL;
            std::uint64_t reclaimable = 0ULL;
            for (const auto& kv : entries_) {
                const ShadowCacheEntry& cand = kv.second;
                if (cand.block_id == e.block_id ||
                    cand.tier != ShadowTier::Tier0MallHotPin ||
                    !mall_cooldown_ready(cand)) {
                    continue;
                }
                if (e.heat_score < cand.heat_score + policy_.mall_eviction_hysteresis_margin) {
                    continue;
                }
                reclaimable = sota_common::saturating_add_u64(reclaimable, cand.aligned_bytes);
            }
            if (sota_common::saturating_add_u64(free_mall, reclaimable) < e.aligned_bytes) {
                return ShadowCacheStatus::HysteresisHeld;
            }
            while (!can_fit_mall(e.aligned_bytes)) {
                ShadowCacheEntry* victim = nullptr;
                for (auto& kv : entries_) {
                    ShadowCacheEntry& cand = kv.second;
                    if (cand.block_id == e.block_id ||
                        cand.tier != ShadowTier::Tier0MallHotPin ||
                        !mall_cooldown_ready(cand)) {
                        continue;
                    }
                    if (e.heat_score < cand.heat_score + policy_.mall_eviction_hysteresis_margin) {
                        continue;
                    }
                    if (victim == nullptr || cand.heat_score < victim->heat_score ||
                        (cand.heat_score == victim->heat_score &&
                         cand.block_id < victim->block_id)) {
                        victim = &cand;
                    }
                }
                if (victim == nullptr) {
                    break;
                }
                (void)demote_t0_to_t1_internal(*victim, summary);
            }
        }

        if (!can_fit_mall(e.aligned_bytes)) {
            return ShadowCacheStatus::HysteresisHeld;
        }

        mall_used_bytes_ += e.aligned_bytes;
        e.tier = ShadowTier::Tier0MallHotPin;
        e.last_mall_transition_step = step_;
        e.has_mall_transitioned = true;
        ++promotions_t1_to_t0_;
        if (summary != nullptr) {
            ++summary->promotions_t1_to_t0;
        }
        return ShadowCacheStatus::Ok;
    }

    ShadowCacheStatus demote_t0_to_t1_internal(ShadowCacheEntry& e,
                                               StepTransitionSummary* summary) noexcept {
        if (!mall_cooldown_ready(e)) {
            ++cooldown_blocked_transitions_;
            return ShadowCacheStatus::BlockedByCooldown;
        }
        mall_used_bytes_ = (mall_used_bytes_ >= e.aligned_bytes)
                               ? (mall_used_bytes_ - e.aligned_bytes)
                               : 0ULL;
        e.tier = ShadowTier::Tier1VramResident;
        e.last_mall_transition_step = step_;
        e.has_mall_transitioned = true;
        ++demotions_t0_to_t1_;
        if (summary != nullptr) {
            ++summary->demotions_t0_to_t1;
        }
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
