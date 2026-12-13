#pragma once
// engine/include/strata/core/zero_copy_pinned_streamer.hpp
//
// Pack 26 Lane 4 — 100% Model-Agnostic SOTA Import (Wave 8-2):
// Zero-Copy Pinned DDR5 DMA Streamer & Double-Buffer Planner.
//
// Architecture & Design:
//   - 100% Model-Agnostic: streams any opaque tensor, weight block, KV page,
//     adapter, activation, or generic buffer across PCIe 4.0 x16 + Zen 5
//     DDR5-5600 without assuming any model architecture or layer topology.
//   - Target Hardware Profiles:
//       * Primary GPU: AMD Radeon RX 7800 XT (gfx1101) — 16 GiB VRAM
//         (14,848 MiB safe HIP cap), PCIe 4.0 x16.
//       * Secondary GPU: NVIDIA GeForce RTX 3060 (sm_86) — 12 GiB VRAM
//         (11,264 MiB safe CUDA cap), PCIe 4.0 x16.
//       * Dual-GPU 28 GiB Mode: RX 7800 XT (16 GiB) + RTX 3060 (12 GiB) =
//         28 GiB total VRAM (26,112 MiB combined usable cap).
//       * Host: AMD Ryzen 7 9700X (Zen 5) — 32 GiB DDR5-5600 (~75 GB/s),
//         64B cacheline alignment, 4 KiB page alignment, 20 GiB default safe
//         pinned DDR5 budget cap (hard ceiling 24 GiB).
//   - Components:
//       1. Double-buffered (ping-pong) H2D/D2H pinned-memory DMA ring allocator
//          with 64B cacheline / 4 KiB page alignment and strict DDR5 budget cap.
//       2. PCIe 4.0 x16 overlap scheduler computing exact compute-vs-DMA overlap
//          ratio and chunking large transfers to prevent head-of-line blocking.
//       3. Integrated ZeroCopyPinnedStreamer facade with runtime telemetry.
//   - Safety Invariants:
//       * Dynamic runtime toggle `STRATA_ZERO_COPY_PINNED_STREAM` via
//         `zero_copy_pinned_stream_enabled()` (default OFF, NEVER static-cached).
//       * Strict 0-SSD PASS: rejects NVMe/disk/swap/mmap backing unconditionally.
//       * Strict STRATA_KV_FP8=0 and STRATA_HC_Q8=0 (compile-time & runtime).

#include "strata/core/sota_common_primitives.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::core {

// Environment variable names.
inline constexpr const char* kZeroCopyPinnedEnvToggle = "STRATA_ZERO_COPY_PINNED_STREAM";
inline constexpr const char* kZeroCopyPinnedEnvKvFp8 = "STRATA_KV_FP8";
inline constexpr const char* kZeroCopyPinnedEnvHcQ8 = "STRATA_HC_Q8";
inline constexpr const char* kZeroCopyPinnedEnvAllowSsdSpill = "STRATA_ALLOW_SSD_KV_SPILL";
inline constexpr const char* kZeroCopyPinnedEnvZeroSsdPass = "STRATA_ZERO_SSD_PASS";
inline constexpr const char* kZeroCopyPinnedEnvGdnLinearOnly = "STRATA_GDN_LINEAR_ONLY";

// Zen 5 & DDR5-5600 architectural constants.
inline constexpr std::uint64_t kZeroCopyPinnedCacheLineBytes = 64ULL;
inline constexpr std::uint64_t kZeroCopyPinnedPageBytes = 4096ULL;
inline constexpr std::uint64_t kZeroCopyPinnedDdr5TotalBytes = 32ULL << 30;        // 32 GiB
inline constexpr std::uint64_t kZeroCopyPinnedDdr5SafeCapBytes = 20ULL << 30;      // 20 GiB safe cap
inline constexpr std::uint64_t kZeroCopyPinnedDdr5HardCeilingBytes = 24ULL << 30;  // 24 GiB hard ceiling
inline constexpr double kZeroCopyPinnedDdr5BandwidthGBps = 75.0;                   // DDR5-5600 effective

// PCIe 4.0 x16 effective payload bandwidth & DMA launch constants.
inline constexpr double kZeroCopyPinnedPcie4x16UniGBps = 25.0;    // Effective unidirectional payload
inline constexpr double kZeroCopyPinnedPcie4x16BiDirGBps = 44.0;  // Effective bidirectional aggregate
inline constexpr double kZeroCopyPinnedRx7800XtDmaLaunchUs = 4.5;
inline constexpr double kZeroCopyPinnedRtx3060DmaLaunchUs = 3.8;

// GPU VRAM constants (RX 7800 XT gfx1101 + RTX 3060 sm_86 + Dual-GPU 28 GiB).
inline constexpr std::uint64_t kZeroCopyPinnedRx7800XtVramBytes = 16ULL << 30;
inline constexpr std::uint64_t kZeroCopyPinnedRx7800XtUsableVramBytes = 14848ULL << 20;
inline constexpr std::uint64_t kZeroCopyPinnedRtx3060VramBytes = 12ULL << 30;
inline constexpr std::uint64_t kZeroCopyPinnedRtx3060UsableVramBytes = 11264ULL << 20;
inline constexpr std::uint64_t kZeroCopyPinnedDualGpuTotalVramBytes =
    kZeroCopyPinnedRx7800XtVramBytes + kZeroCopyPinnedRtx3060VramBytes;  // 28 GiB
inline constexpr std::uint64_t kZeroCopyPinnedDualGpuUsableVramBytes =
    kZeroCopyPinnedRx7800XtUsableVramBytes + kZeroCopyPinnedRtx3060UsableVramBytes;

// Chunking defaults (4 KiB page-aligned).
inline constexpr std::uint64_t kZeroCopyPinnedMinChunkBytes = 64ULL << 10;      // 64 KiB
inline constexpr std::uint64_t kZeroCopyPinnedDefaultChunkBytes = 4ULL << 20;   // 4 MiB
inline constexpr std::uint64_t kZeroCopyPinnedMaxChunkBytes = 64ULL << 20;      // 64 MiB
inline constexpr std::uint32_t kZeroCopyPinnedDoubleBufferBanks = 2U;
inline constexpr std::uint32_t kZeroCopyPinnedMaxPlanChunks = 65536U;
inline constexpr bool kZeroCopyPinnedZeroSsdPassRequired = true;

namespace zero_copy_pinned_detail {

inline const char* read_env_raw(const char* name) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    (void)name;
    return nullptr;
#else
    if (name == nullptr || name[0] == '\0') {
        return nullptr;
    }
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* raw = std::getenv(name);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    return raw;
#endif
}

inline bool env_exact_one(const char* name) noexcept {
    const char* v = read_env_raw(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// Strict zero-or-unset env guard: true ONLY if unset, empty, or exact "0".
inline bool env_zero_or_unset(const char* name) noexcept {
    const char* v = read_env_raw(name);
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    return v[0] == '0' && v[1] == '\0';
}

inline constexpr bool is_power_of_two_u64(std::uint64_t v) noexcept {
    return v != 0ULL && (v & (v - 1ULL)) == 0ULL;
}

inline bool checked_align_up_u64(
    std::uint64_t value, std::uint64_t alignment, std::uint64_t& out) noexcept {
    if (value == 0ULL || alignment <= 1ULL) {
        out = value;
        return true;
    }
    const std::uint64_t rem = value % alignment;
    if (rem == 0ULL) {
        out = value;
        return true;
    }
    return sota_common::checked_add_u64(value, alignment - rem, out);
}

inline constexpr bool is_aligned_u64(std::uint64_t value, std::uint64_t alignment) noexcept {
    if (alignment <= 1ULL) {
        return true;
    }
    return (value % alignment) == 0ULL;
}

inline double clamp_unit_double(double v) noexcept {
    const double s = sota_common::sanitize_finite_f64(v, 0.0);
    if (s <= 0.0) {
        return 0.0;
    }
    if (s >= 1.0) {
        return 1.0;
    }
    return s;
}

inline bool is_finite_positive_double(double v) noexcept {
    return std::isfinite(v) && v >= (std::numeric_limits<double>::min)();
}

inline bool is_finite_nonnegative_double(double v) noexcept {
    return std::isfinite(v) && v >= 0.0;
}

// Bytes per microsecond from GB/s (decimal 1e9 bytes/s -> 1000.0 bytes/us).
inline constexpr double gbps_to_bytes_per_us(double gbps) noexcept {
    return gbps * 1000.0;
}

}  // namespace zero_copy_pinned_detail

// Dynamic runtime env toggle: reads STRATA_ZERO_COPY_PINNED_STREAM on EVERY call.
// Default OFF; ONLY exact "1" enables. NEVER static const-cached.
inline bool zero_copy_pinned_stream_enabled() noexcept {
    return zero_copy_pinned_detail::env_exact_one(kZeroCopyPinnedEnvToggle);
}

// Dynamic runtime policy guards: STRATA_KV_FP8=0, STRATA_HC_Q8=0, 0-SSD PASS, GDN linear-only.
inline bool zero_copy_pinned_kv_fp8_policy_ok() noexcept {
    return zero_copy_pinned_detail::env_zero_or_unset(kZeroCopyPinnedEnvKvFp8);
}

inline bool zero_copy_pinned_hc_q8_policy_ok() noexcept {
    return zero_copy_pinned_detail::env_zero_or_unset(kZeroCopyPinnedEnvHcQ8);
}

inline bool zero_copy_pinned_zero_ssd_env_ok() noexcept {
    return !sota_common::env_flag_explicitly_disabled(kZeroCopyPinnedEnvZeroSsdPass) &&
           zero_copy_pinned_detail::env_zero_or_unset(kZeroCopyPinnedEnvAllowSsdSpill);
}

inline bool zero_copy_pinned_gdn_linear_only_policy_ok() noexcept {
    return !sota_common::env_flag_explicitly_disabled(kZeroCopyPinnedEnvGdnLinearOnly);
}

inline bool zero_copy_pinned_policy_ok() noexcept {
    return zero_copy_pinned_kv_fp8_policy_ok() &&
           zero_copy_pinned_hc_q8_policy_ok() &&
           zero_copy_pinned_zero_ssd_env_ok() &&
           zero_copy_pinned_gdn_linear_only_policy_ok();
}

enum class ZeroCopyPinnedStatus : std::uint8_t {
    Ok = 0,
    FeatureDisabled = 1,
    PolicyViolationKvFp8 = 2,
    PolicyViolationHcQ8 = 3,
    PolicyViolationSsdForbidden = 4,
    InvalidConfig = 5,
    InvalidRequest = 6,
    AlignmentViolation = 7,
    Ddr5BudgetExceeded = 8,
    BankBusyInFlight = 9,
    ChannelNotFound = 10,
    ChannelAlreadyExists = 11,
    InvalidFence = 12,
    TargetDeviceUnavailable = 13,
    PolicyViolationGdnLinearOnly = 14,
};

inline constexpr const char* zero_copy_pinned_status_name(ZeroCopyPinnedStatus s) noexcept {
    switch (s) {
        case ZeroCopyPinnedStatus::Ok:
            return "Ok";
        case ZeroCopyPinnedStatus::FeatureDisabled:
            return "FeatureDisabled";
        case ZeroCopyPinnedStatus::PolicyViolationKvFp8:
            return "PolicyViolationKvFp8";
        case ZeroCopyPinnedStatus::PolicyViolationHcQ8:
            return "PolicyViolationHcQ8";
        case ZeroCopyPinnedStatus::PolicyViolationSsdForbidden:
            return "PolicyViolationSsdForbidden";
        case ZeroCopyPinnedStatus::InvalidConfig:
            return "InvalidConfig";
        case ZeroCopyPinnedStatus::InvalidRequest:
            return "InvalidRequest";
        case ZeroCopyPinnedStatus::AlignmentViolation:
            return "AlignmentViolation";
        case ZeroCopyPinnedStatus::Ddr5BudgetExceeded:
            return "Ddr5BudgetExceeded";
        case ZeroCopyPinnedStatus::BankBusyInFlight:
            return "BankBusyInFlight";
        case ZeroCopyPinnedStatus::ChannelNotFound:
            return "ChannelNotFound";
        case ZeroCopyPinnedStatus::ChannelAlreadyExists:
            return "ChannelAlreadyExists";
        case ZeroCopyPinnedStatus::InvalidFence:
            return "InvalidFence";
        case ZeroCopyPinnedStatus::TargetDeviceUnavailable:
            return "TargetDeviceUnavailable";
        case ZeroCopyPinnedStatus::PolicyViolationGdnLinearOnly:
            return "PolicyViolationGdnLinearOnly";
    }
    return "Unknown";
}

enum class ZeroCopyPinnedDirection : std::uint8_t {
    HostToDevice = 0,  // H2D
    DeviceToHost = 1,  // D2H
};

inline constexpr const char* zero_copy_pinned_direction_name(ZeroCopyPinnedDirection d) noexcept {
    switch (d) {
        case ZeroCopyPinnedDirection::HostToDevice:
            return "H2D";
        case ZeroCopyPinnedDirection::DeviceToHost:
            return "D2H";
    }
    return "Unknown";
}

// 100% model-agnostic payload classification.
enum class ZeroCopyPinnedPayloadKind : std::uint8_t {
    Tensor = 0,
    WeightBlock = 1,
    KvPage = 2,
    Adapter = 3,
    Activation = 4,
    GenericBuffer = 5,
};

inline constexpr const char* zero_copy_pinned_payload_kind_name(ZeroCopyPinnedPayloadKind k) noexcept {
    switch (k) {
        case ZeroCopyPinnedPayloadKind::Tensor:
            return "Tensor";
        case ZeroCopyPinnedPayloadKind::WeightBlock:
            return "WeightBlock";
        case ZeroCopyPinnedPayloadKind::KvPage:
            return "KvPage";
        case ZeroCopyPinnedPayloadKind::Adapter:
            return "Adapter";
        case ZeroCopyPinnedPayloadKind::Activation:
            return "Activation";
        case ZeroCopyPinnedPayloadKind::GenericBuffer:
            return "GenericBuffer";
    }
    return "Unknown";
}

enum class ZeroCopyPinnedPriority : std::uint8_t {
    Critical = 0,    // Urgent KV page or active compute dependency
    High = 1,        // Next-step weights / active adapter
    Normal = 2,      // Prefetch weight block / tensor
    Background = 3,  // Asynchronous D2H checkpoint / eviction mirror
};

enum class ZeroCopyPinnedGpuTarget : std::uint8_t {
    Rx7800XtGfx1101 = 0,
    Rtx3060Sm86 = 1,
    DualGpu28GiB = 2,
};

inline constexpr const char* zero_copy_pinned_gpu_target_name(ZeroCopyPinnedGpuTarget t) noexcept {
    switch (t) {
        case ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101:
            return "RX_7800_XT_gfx1101";
        case ZeroCopyPinnedGpuTarget::Rtx3060Sm86:
            return "RTX_3060_sm_86";
        case ZeroCopyPinnedGpuTarget::DualGpu28GiB:
            return "DualGPU_28GiB_RX7800XT_RTX3060";
    }
    return "Unknown";
}

enum class ZeroCopyPinnedBackingKind : std::uint8_t {
    PinnedDdr5 = 0,      // Allowed: page-locked DDR5-5600 zero-copy host memory
    NvmeDisk = 1,        // Forbidden by 0-SSD PASS
    SwapFile = 2,        // Forbidden by 0-SSD PASS
    MmapFileBacked = 3,  // Forbidden by 0-SSD PASS
};

inline constexpr const char* zero_copy_pinned_backing_kind_name(ZeroCopyPinnedBackingKind b) noexcept {
    switch (b) {
        case ZeroCopyPinnedBackingKind::PinnedDdr5:
            return "PinnedDDR5";
        case ZeroCopyPinnedBackingKind::NvmeDisk:
            return "FORBIDDEN_NVMeDisk";
        case ZeroCopyPinnedBackingKind::SwapFile:
            return "FORBIDDEN_SwapFile";
        case ZeroCopyPinnedBackingKind::MmapFileBacked:
            return "FORBIDDEN_MmapFileBacked";
    }
    return "Unknown";
}

inline constexpr bool zero_copy_pinned_backing_allowed(ZeroCopyPinnedBackingKind b) noexcept {
    return b == ZeroCopyPinnedBackingKind::PinnedDdr5;
}

inline constexpr bool zero_copy_pinned_direction_valid(ZeroCopyPinnedDirection d) noexcept {
    return d == ZeroCopyPinnedDirection::HostToDevice ||
           d == ZeroCopyPinnedDirection::DeviceToHost;
}

inline constexpr bool zero_copy_pinned_payload_kind_valid(ZeroCopyPinnedPayloadKind k) noexcept {
    switch (k) {
        case ZeroCopyPinnedPayloadKind::Tensor:
        case ZeroCopyPinnedPayloadKind::WeightBlock:
        case ZeroCopyPinnedPayloadKind::KvPage:
        case ZeroCopyPinnedPayloadKind::Adapter:
        case ZeroCopyPinnedPayloadKind::Activation:
        case ZeroCopyPinnedPayloadKind::GenericBuffer:
            return true;
        default:
            return false;
    }
}

inline constexpr bool zero_copy_pinned_priority_valid(ZeroCopyPinnedPriority p) noexcept {
    switch (p) {
        case ZeroCopyPinnedPriority::Critical:
        case ZeroCopyPinnedPriority::High:
        case ZeroCopyPinnedPriority::Normal:
        case ZeroCopyPinnedPriority::Background:
            return true;
        default:
            return false;
    }
}

inline constexpr bool zero_copy_pinned_gpu_target_valid(ZeroCopyPinnedGpuTarget t) noexcept {
    return t == ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101 ||
           t == ZeroCopyPinnedGpuTarget::Rtx3060Sm86 ||
           t == ZeroCopyPinnedGpuTarget::DualGpu28GiB;
}

enum class ZeroCopyPinnedBankState : std::uint8_t {
    Free = 0,
    Staging = 1,
    InFlightDma = 2,
    Ready = 3,
};

inline constexpr const char* zero_copy_pinned_bank_state_name(ZeroCopyPinnedBankState s) noexcept {
    switch (s) {
        case ZeroCopyPinnedBankState::Free:
            return "Free";
        case ZeroCopyPinnedBankState::Staging:
            return "Staging";
        case ZeroCopyPinnedBankState::InFlightDma:
            return "InFlightDma";
        case ZeroCopyPinnedBankState::Ready:
            return "Ready";
    }
    return "Unknown";
}

struct ZeroCopyPinnedGpuSpec {
    bool present = false;
    ZeroCopyPinnedGpuTarget device = ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101;
    std::uint64_t vram_total_bytes = 0ULL;
    std::uint64_t vram_usable_bytes = 0ULL;
    double pcie_uni_gbps = kZeroCopyPinnedPcie4x16UniGBps;
    double pcie_bidir_gbps = kZeroCopyPinnedPcie4x16BiDirGBps;
    double dma_launch_overhead_us = kZeroCopyPinnedRx7800XtDmaLaunchUs;

    [[nodiscard]] bool is_valid() const noexcept {
        if (!present) {
            return true;
        }
        return vram_total_bytes > 0ULL &&
               vram_usable_bytes > 0ULL &&
               vram_usable_bytes <= vram_total_bytes &&
               zero_copy_pinned_detail::is_finite_positive_double(pcie_uni_gbps) &&
               zero_copy_pinned_detail::is_finite_positive_double(pcie_bidir_gbps) &&
               pcie_bidir_gbps >= pcie_uni_gbps &&
               zero_copy_pinned_detail::is_finite_nonnegative_double(dma_launch_overhead_us);
    }
};

struct ZeroCopyPinnedHardwareProfile {
    ZeroCopyPinnedGpuSpec rx7800xt{};
    ZeroCopyPinnedGpuSpec rtx3060{};
    std::uint64_t ddr5_total_bytes = kZeroCopyPinnedDdr5TotalBytes;
    std::uint64_t ddr5_pinned_budget_cap_bytes = kZeroCopyPinnedDdr5SafeCapBytes;
    double ddr5_bandwidth_gbps = kZeroCopyPinnedDdr5BandwidthGBps;
    std::uint64_t cacheline_bytes = kZeroCopyPinnedCacheLineBytes;
    std::uint64_t page_bytes = kZeroCopyPinnedPageBytes;
    bool zero_ssd_pass = kZeroCopyPinnedZeroSsdPassRequired;

    [[nodiscard]] static constexpr ZeroCopyPinnedHardwareProfile rx7800xt_single() noexcept {
        ZeroCopyPinnedHardwareProfile p{};
        p.rx7800xt.present = true;
        p.rx7800xt.device = ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101;
        p.rx7800xt.vram_total_bytes = kZeroCopyPinnedRx7800XtVramBytes;
        p.rx7800xt.vram_usable_bytes = kZeroCopyPinnedRx7800XtUsableVramBytes;
        p.rx7800xt.pcie_uni_gbps = kZeroCopyPinnedPcie4x16UniGBps;
        p.rx7800xt.pcie_bidir_gbps = kZeroCopyPinnedPcie4x16BiDirGBps;
        p.rx7800xt.dma_launch_overhead_us = kZeroCopyPinnedRx7800XtDmaLaunchUs;
        p.rtx3060.present = false;
        return p;
    }

    [[nodiscard]] static constexpr ZeroCopyPinnedHardwareProfile rtx3060_single() noexcept {
        ZeroCopyPinnedHardwareProfile p{};
        p.rx7800xt.present = false;
        p.rtx3060.present = true;
        p.rtx3060.device = ZeroCopyPinnedGpuTarget::Rtx3060Sm86;
        p.rtx3060.vram_total_bytes = kZeroCopyPinnedRtx3060VramBytes;
        p.rtx3060.vram_usable_bytes = kZeroCopyPinnedRtx3060UsableVramBytes;
        p.rtx3060.pcie_uni_gbps = 24.5;
        p.rtx3060.pcie_bidir_gbps = 42.0;
        p.rtx3060.dma_launch_overhead_us = kZeroCopyPinnedRtx3060DmaLaunchUs;
        return p;
    }

    [[nodiscard]] static constexpr ZeroCopyPinnedHardwareProfile dual_gpu_28gib() noexcept {
        ZeroCopyPinnedHardwareProfile p = rx7800xt_single();
        p.rtx3060.present = true;
        p.rtx3060.device = ZeroCopyPinnedGpuTarget::Rtx3060Sm86;
        p.rtx3060.vram_total_bytes = kZeroCopyPinnedRtx3060VramBytes;
        p.rtx3060.vram_usable_bytes = kZeroCopyPinnedRtx3060UsableVramBytes;
        p.rtx3060.pcie_uni_gbps = 24.5;
        p.rtx3060.pcie_bidir_gbps = 42.0;
        p.rtx3060.dma_launch_overhead_us = kZeroCopyPinnedRtx3060DmaLaunchUs;
        return p;
    }

    [[nodiscard]] bool is_dual_gpu() const noexcept {
        return rx7800xt.present && rtx3060.present;
    }

    [[nodiscard]] std::uint64_t total_vram_bytes() const noexcept {
        std::uint64_t sum = 0ULL;
        if (rx7800xt.present) {
            sum = sota_common::saturating_add_u64(sum, rx7800xt.vram_total_bytes);
        }
        if (rtx3060.present) {
            sum = sota_common::saturating_add_u64(sum, rtx3060.vram_total_bytes);
        }
        return sum;
    }

    [[nodiscard]] std::uint64_t usable_vram_bytes() const noexcept {
        std::uint64_t sum = 0ULL;
        if (rx7800xt.present) {
            sum = sota_common::saturating_add_u64(sum, rx7800xt.vram_usable_bytes);
        }
        if (rtx3060.present) {
            sum = sota_common::saturating_add_u64(sum, rtx3060.vram_usable_bytes);
        }
        return sum;
    }

    [[nodiscard]] bool supports_target(ZeroCopyPinnedGpuTarget target) const noexcept {
        switch (target) {
            case ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101:
                return rx7800xt.present;
            case ZeroCopyPinnedGpuTarget::Rtx3060Sm86:
                return rtx3060.present;
            case ZeroCopyPinnedGpuTarget::DualGpu28GiB:
                return rx7800xt.present && rtx3060.present;
        }
        return false;
    }

    [[nodiscard]] bool is_valid() const noexcept {
        if (!zero_ssd_pass) {
            return false;
        }
        if (!rx7800xt.present && !rtx3060.present) {
            return false;
        }
        if (!rx7800xt.is_valid() || !rtx3060.is_valid()) {
            return false;
        }
        if (ddr5_total_bytes == 0ULL || ddr5_pinned_budget_cap_bytes == 0ULL) {
            return false;
        }
        if (ddr5_pinned_budget_cap_bytes > ddr5_total_bytes ||
            ddr5_pinned_budget_cap_bytes > kZeroCopyPinnedDdr5HardCeilingBytes) {
            return false;
        }
        if (!zero_copy_pinned_detail::is_finite_positive_double(ddr5_bandwidth_gbps)) {
            return false;
        }
        if (cacheline_bytes != kZeroCopyPinnedCacheLineBytes ||
            page_bytes != kZeroCopyPinnedPageBytes) {
            return false;
        }
        return true;
    }
};

// ============================================================================
// Component 1: Double-Buffered (Ping-Pong) H2D/D2H Pinned-Memory DMA Ring Allocator
// ============================================================================

struct ZeroCopyPinnedRingConfig {
    std::uint64_t ddr5_budget_cap_bytes = kZeroCopyPinnedDdr5SafeCapBytes;  // 20 GiB default
    std::uint64_t cacheline_align_bytes = kZeroCopyPinnedCacheLineBytes;    // 64 B Zen 5 cacheline
    std::uint64_t page_align_bytes = kZeroCopyPinnedPageBytes;              // 4 KiB page alignment
    std::uint64_t base_pinned_address = 0x0000100000000000ULL;              // 4 KiB-aligned virtual base
    bool enforce_zero_ssd_pass = true;

    [[nodiscard]] bool is_valid() const noexcept {
        if (!enforce_zero_ssd_pass) {
            return false;
        }
        if (ddr5_budget_cap_bytes == 0ULL ||
            ddr5_budget_cap_bytes > kZeroCopyPinnedDdr5HardCeilingBytes) {
            return false;
        }
        if (!zero_copy_pinned_detail::is_power_of_two_u64(cacheline_align_bytes) ||
            cacheline_align_bytes < kZeroCopyPinnedCacheLineBytes) {
            return false;
        }
        if (!zero_copy_pinned_detail::is_power_of_two_u64(page_align_bytes) ||
            page_align_bytes < kZeroCopyPinnedPageBytes ||
            (page_align_bytes % cacheline_align_bytes) != 0ULL) {
            return false;
        }
        if (!zero_copy_pinned_detail::is_aligned_u64(base_pinned_address, page_align_bytes)) {
            return false;
        }
        if (base_pinned_address > (std::numeric_limits<std::uint64_t>::max)() - ddr5_budget_cap_bytes) {
            return false;
        }
        return true;
    }
};

struct ZeroCopyPinnedBankSlot {
    std::uint32_t bank_index = 0U;          // 0 = Ping (Bank A), 1 = Pong (Bank B)
    std::uint64_t ring_offset_bytes = 0ULL; // 4 KiB page-aligned & 64B cacheline-aligned
    std::uint64_t pinned_address = 0ULL;    // Zero-copy host pinned address
    std::uint64_t capacity_bytes = 0ULL;    // Page-aligned bank capacity
    std::uint64_t active_bytes = 0ULL;      // Currently staged/in-flight payload bytes (64B-aligned)
    std::uint64_t fence_id = 0ULL;
    ZeroCopyPinnedBankState state = ZeroCopyPinnedBankState::Free;
    ZeroCopyPinnedPayloadKind payload_kind = ZeroCopyPinnedPayloadKind::GenericBuffer;
};

struct ZeroCopyPinnedPingPongChannel {
    std::uint64_t channel_id = 0ULL;
    ZeroCopyPinnedDirection direction = ZeroCopyPinnedDirection::HostToDevice;
    ZeroCopyPinnedGpuTarget target_gpu = ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101;
    std::uint64_t bank_capacity_bytes = 0ULL;  // Per-bank aligned capacity
    std::uint64_t total_reserved_bytes = 0ULL; // 2 * bank_capacity_bytes
    std::uint32_t next_bank_cursor = 0U;       // Ping-pong cursor (0 or 1)
    std::array<ZeroCopyPinnedBankSlot, kZeroCopyPinnedDoubleBufferBanks> banks{};
};

struct ZeroCopyPinnedBufferLease {
    ZeroCopyPinnedStatus status = ZeroCopyPinnedStatus::Ok;
    std::uint64_t channel_id = 0ULL;
    std::uint32_t bank_index = 0U;
    std::uint64_t ring_offset_bytes = 0ULL;
    std::uint64_t pinned_address = 0ULL;
    std::uint64_t requested_bytes = 0ULL;
    std::uint64_t aligned_payload_bytes = 0ULL;  // 64B cacheline-aligned transfer length
    std::uint64_t bank_capacity_bytes = 0ULL;    // 4 KiB page-aligned bank capacity
    std::uint64_t fence_id = 0ULL;
    ZeroCopyPinnedDirection direction = ZeroCopyPinnedDirection::HostToDevice;
    ZeroCopyPinnedGpuTarget target_gpu = ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101;
    ZeroCopyPinnedPayloadKind payload_kind = ZeroCopyPinnedPayloadKind::GenericBuffer;
    bool zero_ssd_pass = true;
};

struct ZeroCopyPinnedRingStats {
    std::uint64_t ddr5_budget_cap_bytes = 0ULL;
    std::uint64_t reserved_pinned_bytes = 0ULL;
    std::uint64_t peak_reserved_pinned_bytes = 0ULL;
    std::uint64_t h2d_reserved_bytes = 0ULL;
    std::uint64_t d2h_reserved_bytes = 0ULL;
    std::uint64_t active_inflight_bytes = 0ULL;
    std::uint64_t total_leases_granted = 0ULL;
    std::uint64_t total_fences_retired = 0ULL;
    std::uint64_t rejected_budget_count = 0ULL;
    std::uint64_t rejected_ssd_count = 0ULL;
    std::uint64_t rejected_busy_count = 0ULL;
    std::size_t channel_count = 0U;
    bool zero_ssd_pass = true;
};

class ZeroCopyPinnedRingAllocator {
public:
    explicit ZeroCopyPinnedRingAllocator(
        ZeroCopyPinnedRingConfig config = ZeroCopyPinnedRingConfig{})
        : config_(config), valid_(config.is_valid()) {}

    [[nodiscard]] bool is_valid() const noexcept { return valid_; }
    [[nodiscard]] const ZeroCopyPinnedRingConfig& config() const noexcept { return config_; }

    [[nodiscard]] static ZeroCopyPinnedStatus check_runtime_policy(
        ZeroCopyPinnedBackingKind backing = ZeroCopyPinnedBackingKind::PinnedDdr5) noexcept {
        if (!zero_copy_pinned_backing_allowed(backing) || !zero_copy_pinned_zero_ssd_env_ok()) {
            return ZeroCopyPinnedStatus::PolicyViolationSsdForbidden;
        }
        if (!zero_copy_pinned_kv_fp8_policy_ok()) {
            return ZeroCopyPinnedStatus::PolicyViolationKvFp8;
        }
        if (!zero_copy_pinned_hc_q8_policy_ok()) {
            return ZeroCopyPinnedStatus::PolicyViolationHcQ8;
        }
        if (!zero_copy_pinned_gdn_linear_only_policy_ok()) {
            return ZeroCopyPinnedStatus::PolicyViolationGdnLinearOnly;
        }
        return ZeroCopyPinnedStatus::Ok;
    }

    // Create a double-buffered (ping-pong) H2D or D2H channel inside the pinned DDR5 ring.
    [[nodiscard]] ZeroCopyPinnedStatus create_channel(
        std::uint64_t channel_id,
        ZeroCopyPinnedDirection direction,
        ZeroCopyPinnedGpuTarget target_gpu,
        std::uint64_t requested_bank_bytes,
        ZeroCopyPinnedBackingKind backing = ZeroCopyPinnedBackingKind::PinnedDdr5) {
        if (!valid_) {
            return ZeroCopyPinnedStatus::InvalidConfig;
        }
        const ZeroCopyPinnedStatus pol = check_runtime_policy(backing);
        if (pol != ZeroCopyPinnedStatus::Ok) {
            if (pol == ZeroCopyPinnedStatus::PolicyViolationSsdForbidden) {
                ++rejected_ssd_count_;
            }
            return pol;
        }
        if (channel_id == 0ULL || requested_bank_bytes == 0ULL ||
            !zero_copy_pinned_direction_valid(direction) ||
            !zero_copy_pinned_gpu_target_valid(target_gpu)) {
            return ZeroCopyPinnedStatus::InvalidRequest;
        }
        if (channels_.find(channel_id) != channels_.end()) {
            return ZeroCopyPinnedStatus::ChannelAlreadyExists;
        }

        std::uint64_t aligned_bank = 0ULL;
        if (!zero_copy_pinned_detail::checked_align_up_u64(
                requested_bank_bytes, config_.page_align_bytes, aligned_bank) ||
            aligned_bank == 0ULL ||
            aligned_bank > ((std::numeric_limits<std::uint64_t>::max)() / kZeroCopyPinnedDoubleBufferBanks)) {
            ++rejected_budget_count_;
            return ZeroCopyPinnedStatus::Ddr5BudgetExceeded;
        }
        const std::uint64_t total_needed = aligned_bank * kZeroCopyPinnedDoubleBufferBanks;
        std::uint64_t next_reserved = 0ULL;
        if (!sota_common::checked_add_u64(reserved_bytes_, total_needed, next_reserved) ||
            next_reserved > config_.ddr5_budget_cap_bytes) {
            ++rejected_budget_count_;
            return ZeroCopyPinnedStatus::Ddr5BudgetExceeded;
        }

        // Allocate two contiguous 4 KiB page-aligned (and therefore 64B cacheline-aligned) banks.
        std::uint64_t base_offset = 0ULL;
        std::uint64_t bank1_offset = 0ULL;
        std::uint64_t next_bump = 0ULL;
        std::uint64_t addr0 = 0ULL;
        std::uint64_t addr1 = 0ULL;
        if (!zero_copy_pinned_detail::checked_align_up_u64(
                bump_offset_bytes_, config_.page_align_bytes, base_offset) ||
            !sota_common::checked_add_u64(base_offset, aligned_bank, bank1_offset) ||
            !sota_common::checked_add_u64(bank1_offset, aligned_bank, next_bump) ||
            !sota_common::checked_add_u64(config_.base_pinned_address, base_offset, addr0) ||
            !sota_common::checked_add_u64(config_.base_pinned_address, bank1_offset, addr1) ||
            !sota_common::checked_add_u64(config_.base_pinned_address, next_bump, addr1)) {
            return ZeroCopyPinnedStatus::AlignmentViolation;
        }
        const std::uint64_t bank0_offset = base_offset;
        addr1 = config_.base_pinned_address + bank1_offset;

        if (!zero_copy_pinned_detail::is_aligned_u64(bank0_offset, config_.page_align_bytes) ||
            !zero_copy_pinned_detail::is_aligned_u64(bank1_offset, config_.page_align_bytes) ||
            !zero_copy_pinned_detail::is_aligned_u64(bank0_offset, config_.cacheline_align_bytes) ||
            !zero_copy_pinned_detail::is_aligned_u64(bank1_offset, config_.cacheline_align_bytes)) {
            return ZeroCopyPinnedStatus::AlignmentViolation;
        }

        ZeroCopyPinnedPingPongChannel ch{};
        ch.channel_id = channel_id;
        ch.direction = direction;
        ch.target_gpu = target_gpu;
        ch.bank_capacity_bytes = aligned_bank;
        ch.total_reserved_bytes = total_needed;
        ch.next_bank_cursor = 0U;

        for (std::uint32_t i = 0U; i < kZeroCopyPinnedDoubleBufferBanks; ++i) {
            const std::uint64_t off = (i == 0U) ? bank0_offset : bank1_offset;
            ch.banks[i].bank_index = i;
            ch.banks[i].ring_offset_bytes = off;
            ch.banks[i].pinned_address = (i == 0U) ? addr0 : addr1;
            ch.banks[i].capacity_bytes = aligned_bank;
            ch.banks[i].active_bytes = 0ULL;
            ch.banks[i].fence_id = 0ULL;
            ch.banks[i].state = ZeroCopyPinnedBankState::Free;
            ch.banks[i].payload_kind = ZeroCopyPinnedPayloadKind::GenericBuffer;
        }

        channels_.emplace(channel_id, ch);
        reserved_bytes_ = next_reserved;
        if (reserved_bytes_ > peak_reserved_bytes_) {
            peak_reserved_bytes_ = reserved_bytes_;
        }
        if (direction == ZeroCopyPinnedDirection::HostToDevice) {
            h2d_reserved_bytes_ =
                sota_common::saturating_add_u64(h2d_reserved_bytes_, total_needed);
        } else {
            d2h_reserved_bytes_ =
                sota_common::saturating_add_u64(d2h_reserved_bytes_, total_needed);
        }
        bump_offset_bytes_ = next_bump;
        return ZeroCopyPinnedStatus::Ok;
    }

    [[nodiscard]] ZeroCopyPinnedStatus create_channel_if_enabled(
        std::uint64_t channel_id,
        ZeroCopyPinnedDirection direction,
        ZeroCopyPinnedGpuTarget target_gpu,
        std::uint64_t requested_bank_bytes,
        ZeroCopyPinnedBackingKind backing = ZeroCopyPinnedBackingKind::PinnedDdr5) {
        if (!zero_copy_pinned_stream_enabled()) {
            return ZeroCopyPinnedStatus::FeatureDisabled;
        }
        return create_channel(channel_id, direction, target_gpu, requested_bank_bytes, backing);
    }

    // Acquire the next free ping-pong bank (alternating Bank 0 / Bank 1) and mark it Staging.
    [[nodiscard]] ZeroCopyPinnedBufferLease acquire_next_bank(
        std::uint64_t channel_id,
        std::uint64_t payload_bytes,
        ZeroCopyPinnedPayloadKind payload_kind = ZeroCopyPinnedPayloadKind::GenericBuffer,
        ZeroCopyPinnedBackingKind backing = ZeroCopyPinnedBackingKind::PinnedDdr5) {
        ZeroCopyPinnedBufferLease lease{};
        lease.channel_id = channel_id;
        lease.requested_bytes = payload_bytes;
        lease.payload_kind = payload_kind;
        lease.zero_ssd_pass = true;

        if (!valid_) {
            lease.status = ZeroCopyPinnedStatus::InvalidConfig;
            return lease;
        }
        const ZeroCopyPinnedStatus pol = check_runtime_policy(backing);
        if (pol != ZeroCopyPinnedStatus::Ok) {
            if (pol == ZeroCopyPinnedStatus::PolicyViolationSsdForbidden) {
                ++rejected_ssd_count_;
                lease.zero_ssd_pass = false;
            }
            lease.status = pol;
            return lease;
        }
        if (payload_bytes == 0ULL || !zero_copy_pinned_payload_kind_valid(payload_kind)) {
            lease.status = ZeroCopyPinnedStatus::InvalidRequest;
            return lease;
        }

        auto it = channels_.find(channel_id);
        if (it == channels_.end()) {
            lease.status = ZeroCopyPinnedStatus::ChannelNotFound;
            return lease;
        }

        ZeroCopyPinnedPingPongChannel& ch = it->second;
        std::uint64_t aligned_payload = 0ULL;
        if (!zero_copy_pinned_detail::checked_align_up_u64(
                payload_bytes, config_.cacheline_align_bytes, aligned_payload) ||
            aligned_payload == 0ULL || aligned_payload > ch.bank_capacity_bytes) {
            lease.status = ZeroCopyPinnedStatus::Ddr5BudgetExceeded;
            ++rejected_budget_count_;
            return lease;
        }

        // Strict ping-pong selection: try preferred cursor first, then alternate bank.
        std::uint32_t chosen = kZeroCopyPinnedDoubleBufferBanks;
        for (std::uint32_t attempt = 0U; attempt < kZeroCopyPinnedDoubleBufferBanks; ++attempt) {
            const std::uint32_t idx = (ch.next_bank_cursor + attempt) % kZeroCopyPinnedDoubleBufferBanks;
            if (ch.banks[idx].state == ZeroCopyPinnedBankState::Free) {
                chosen = idx;
                break;
            }
        }
        if (chosen >= kZeroCopyPinnedDoubleBufferBanks) {
            lease.status = ZeroCopyPinnedStatus::BankBusyInFlight;
            ++rejected_busy_count_;
            return lease;
        }

        ZeroCopyPinnedBankSlot& slot = ch.banks[chosen];
        slot.state = ZeroCopyPinnedBankState::Staging;
        slot.active_bytes = aligned_payload;
        slot.payload_kind = payload_kind;
        if (++next_fence_id_ == 0ULL) {
            next_fence_id_ = 1ULL;
        }
        slot.fence_id = next_fence_id_;
        ch.next_bank_cursor = (chosen + 1U) % kZeroCopyPinnedDoubleBufferBanks;
        ++total_leases_granted_;

        lease.status = ZeroCopyPinnedStatus::Ok;
        lease.bank_index = slot.bank_index;
        lease.ring_offset_bytes = slot.ring_offset_bytes;
        lease.pinned_address = slot.pinned_address;
        lease.aligned_payload_bytes = aligned_payload;
        lease.bank_capacity_bytes = slot.capacity_bytes;
        lease.fence_id = slot.fence_id;
        lease.direction = ch.direction;
        lease.target_gpu = ch.target_gpu;
        return lease;
    }

    [[nodiscard]] ZeroCopyPinnedBufferLease acquire_next_bank_if_enabled(
        std::uint64_t channel_id,
        std::uint64_t payload_bytes,
        ZeroCopyPinnedPayloadKind payload_kind = ZeroCopyPinnedPayloadKind::GenericBuffer,
        ZeroCopyPinnedBackingKind backing = ZeroCopyPinnedBackingKind::PinnedDdr5) {
        if (!zero_copy_pinned_stream_enabled()) {
            ZeroCopyPinnedBufferLease lease{};
            lease.status = ZeroCopyPinnedStatus::FeatureDisabled;
            lease.channel_id = channel_id;
            lease.requested_bytes = payload_bytes;
            lease.payload_kind = payload_kind;
            lease.zero_ssd_pass = zero_copy_pinned_backing_allowed(backing);
            return lease;
        }
        return acquire_next_bank(channel_id, payload_bytes, payload_kind, backing);
    }

    // Transition a Staging bank to InFlightDma.
    [[nodiscard]] ZeroCopyPinnedStatus submit_dma(std::uint64_t channel_id, std::uint64_t fence_id) noexcept {
        if (fence_id == 0ULL) {
            return ZeroCopyPinnedStatus::InvalidFence;
        }
        auto it = channels_.find(channel_id);
        if (it == channels_.end()) {
            return ZeroCopyPinnedStatus::ChannelNotFound;
        }
        for (auto& slot : it->second.banks) {
            if (slot.fence_id == fence_id && slot.state == ZeroCopyPinnedBankState::Staging) {
                slot.state = ZeroCopyPinnedBankState::InFlightDma;
                active_inflight_bytes_ =
                    sota_common::saturating_add_u64(active_inflight_bytes_, slot.active_bytes);
                return ZeroCopyPinnedStatus::Ok;
            }
        }
        return ZeroCopyPinnedStatus::InvalidFence;
    }

    // Transition an InFlightDma bank to Ready (DMA finished; consumer may read/compute).
    [[nodiscard]] ZeroCopyPinnedStatus mark_dma_ready(std::uint64_t channel_id, std::uint64_t fence_id) noexcept {
        if (fence_id == 0ULL) {
            return ZeroCopyPinnedStatus::InvalidFence;
        }
        auto it = channels_.find(channel_id);
        if (it == channels_.end()) {
            return ZeroCopyPinnedStatus::ChannelNotFound;
        }
        for (auto& slot : it->second.banks) {
            if (slot.fence_id == fence_id && slot.state == ZeroCopyPinnedBankState::InFlightDma) {
                slot.state = ZeroCopyPinnedBankState::Ready;
                if (active_inflight_bytes_ >= slot.active_bytes) {
                    active_inflight_bytes_ -= slot.active_bytes;
                } else {
                    active_inflight_bytes_ = 0ULL;
                }
                return ZeroCopyPinnedStatus::Ok;
            }
        }
        return ZeroCopyPinnedStatus::InvalidFence;
    }

    // Retire fence and return bank to Free pool for ping-pong reuse.
    [[nodiscard]] ZeroCopyPinnedStatus release_bank(std::uint64_t channel_id, std::uint64_t fence_id) noexcept {
        if (fence_id == 0ULL) {
            return ZeroCopyPinnedStatus::InvalidFence;
        }
        auto it = channels_.find(channel_id);
        if (it == channels_.end()) {
            return ZeroCopyPinnedStatus::ChannelNotFound;
        }
        for (auto& slot : it->second.banks) {
            if (slot.fence_id == fence_id && slot.state != ZeroCopyPinnedBankState::Free) {
                if (slot.state == ZeroCopyPinnedBankState::InFlightDma) {
                    if (active_inflight_bytes_ >= slot.active_bytes) {
                        active_inflight_bytes_ -= slot.active_bytes;
                    } else {
                        active_inflight_bytes_ = 0ULL;
                    }
                }
                slot.state = ZeroCopyPinnedBankState::Free;
                slot.active_bytes = 0ULL;
                slot.fence_id = 0ULL;
                slot.payload_kind = ZeroCopyPinnedPayloadKind::GenericBuffer;
                ++total_fences_retired_;
                return ZeroCopyPinnedStatus::Ok;
            }
        }
        return ZeroCopyPinnedStatus::InvalidFence;
    }

    // Destroy a channel only if both banks are Free (never free in-flight DMA memory).
    [[nodiscard]] ZeroCopyPinnedStatus destroy_channel(std::uint64_t channel_id) noexcept {
        auto it = channels_.find(channel_id);
        if (it == channels_.end()) {
            return ZeroCopyPinnedStatus::ChannelNotFound;
        }
        const ZeroCopyPinnedPingPongChannel& ch = it->second;
        for (const auto& slot : ch.banks) {
            if (slot.state != ZeroCopyPinnedBankState::Free) {
                return ZeroCopyPinnedStatus::BankBusyInFlight;
            }
        }
        if (reserved_bytes_ >= ch.total_reserved_bytes) {
            reserved_bytes_ -= ch.total_reserved_bytes;
        } else {
            reserved_bytes_ = 0ULL;
        }
        if (ch.direction == ZeroCopyPinnedDirection::HostToDevice) {
            h2d_reserved_bytes_ = (h2d_reserved_bytes_ >= ch.total_reserved_bytes)
                                      ? (h2d_reserved_bytes_ - ch.total_reserved_bytes)
                                      : 0ULL;
        } else {
            d2h_reserved_bytes_ = (d2h_reserved_bytes_ >= ch.total_reserved_bytes)
                                      ? (d2h_reserved_bytes_ - ch.total_reserved_bytes)
                                      : 0ULL;
        }
        channels_.erase(it);
        if (channels_.empty()) {
            bump_offset_bytes_ = 0ULL;
        }
        return ZeroCopyPinnedStatus::Ok;
    }

    [[nodiscard]] const ZeroCopyPinnedPingPongChannel* find_channel(std::uint64_t channel_id) const noexcept {
        auto it = channels_.find(channel_id);
        return (it != channels_.end()) ? &it->second : nullptr;
    }

    [[nodiscard]] ZeroCopyPinnedRingStats stats() const noexcept {
        ZeroCopyPinnedRingStats s{};
        s.ddr5_budget_cap_bytes = config_.ddr5_budget_cap_bytes;
        s.reserved_pinned_bytes = reserved_bytes_;
        s.peak_reserved_pinned_bytes = peak_reserved_bytes_;
        s.h2d_reserved_bytes = h2d_reserved_bytes_;
        s.d2h_reserved_bytes = d2h_reserved_bytes_;
        s.active_inflight_bytes = active_inflight_bytes_;
        s.total_leases_granted = total_leases_granted_;
        s.total_fences_retired = total_fences_retired_;
        s.rejected_budget_count = rejected_budget_count_;
        s.rejected_ssd_count = rejected_ssd_count_;
        s.rejected_busy_count = rejected_busy_count_;
        s.channel_count = channels_.size();
        s.zero_ssd_pass = config_.enforce_zero_ssd_pass && zero_copy_pinned_zero_ssd_env_ok();
        return s;
    }

private:
    ZeroCopyPinnedRingConfig config_{};
    bool valid_ = false;
    std::uint64_t reserved_bytes_ = 0ULL;
    std::uint64_t peak_reserved_bytes_ = 0ULL;
    std::uint64_t h2d_reserved_bytes_ = 0ULL;
    std::uint64_t d2h_reserved_bytes_ = 0ULL;
    std::uint64_t active_inflight_bytes_ = 0ULL;
    std::uint64_t bump_offset_bytes_ = 0ULL;
    std::uint64_t next_fence_id_ = 0ULL;
    std::uint64_t total_leases_granted_ = 0ULL;
    std::uint64_t total_fences_retired_ = 0ULL;
    std::uint64_t rejected_budget_count_ = 0ULL;
    std::uint64_t rejected_ssd_count_ = 0ULL;
    std::uint64_t rejected_busy_count_ = 0ULL;
    std::unordered_map<std::uint64_t, ZeroCopyPinnedPingPongChannel> channels_{};
};

// ============================================================================
// Component 2: PCIe 4.0 x16 Overlap Scheduler & Anti-HoL Chunking Planner
// ============================================================================

struct ZeroCopyPinnedTransferRequest {
    std::uint64_t transfer_id = 0ULL;
    std::uint64_t total_bytes = 0ULL;
    double compute_window_us = 0.0;  // GPU compute duration paired with this transfer
    ZeroCopyPinnedDirection direction = ZeroCopyPinnedDirection::HostToDevice;
    ZeroCopyPinnedPayloadKind payload_kind = ZeroCopyPinnedPayloadKind::GenericBuffer;
    ZeroCopyPinnedPriority priority = ZeroCopyPinnedPriority::Normal;
    ZeroCopyPinnedGpuTarget target_gpu = ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101;
    ZeroCopyPinnedBackingKind backing = ZeroCopyPinnedBackingKind::PinnedDdr5;
    bool allow_chunking = true;
};

struct ZeroCopyPinnedTransferChunk {
    std::uint64_t transfer_id = 0ULL;
    std::uint32_t chunk_index = 0U;
    std::uint32_t total_chunks = 1U;
    std::uint32_t bank_index = 0U;  // Ping-pong bank (0 or 1)
    std::uint64_t offset_bytes = 0ULL;
    std::uint64_t size_bytes = 0ULL;
    std::uint64_t aligned_bytes = 0ULL;
    ZeroCopyPinnedDirection direction = ZeroCopyPinnedDirection::HostToDevice;
    ZeroCopyPinnedPayloadKind payload_kind = ZeroCopyPinnedPayloadKind::GenericBuffer;
    ZeroCopyPinnedPriority priority = ZeroCopyPinnedPriority::Normal;
    ZeroCopyPinnedGpuTarget assigned_gpu = ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101;
    double dma_start_us = 0.0;
    double dma_duration_us = 0.0;
    double dma_end_us = 0.0;
    double compute_start_us = 0.0;
    double compute_duration_us = 0.0;
    double compute_end_us = 0.0;
    double overlapped_us = 0.0;
};

struct ZeroCopyPinnedSchedulerConfig {
    ZeroCopyPinnedHardwareProfile hardware = ZeroCopyPinnedHardwareProfile::rx7800xt_single();
    std::uint64_t max_chunk_bytes = kZeroCopyPinnedDefaultChunkBytes;  // 4 MiB anti-HoL chunk
    bool enable_double_buffering = true;
    bool enable_full_duplex_overlap = true;
    double dual_gpu_rx7800xt_split_ratio = 16.0 / 28.0;  // Proportional to 16 GiB / 28 GiB VRAM

    [[nodiscard]] bool is_valid() const noexcept {
        if (!hardware.is_valid()) {
            return false;
        }
        if (max_chunk_bytes < kZeroCopyPinnedMinChunkBytes ||
            max_chunk_bytes > kZeroCopyPinnedMaxChunkBytes ||
            !zero_copy_pinned_detail::is_aligned_u64(max_chunk_bytes, kZeroCopyPinnedPageBytes)) {
            return false;
        }
        if (!std::isfinite(dual_gpu_rx7800xt_split_ratio) ||
            dual_gpu_rx7800xt_split_ratio <= 0.0 ||
            dual_gpu_rx7800xt_split_ratio >= 1.0) {
            return false;
        }
        return true;
    }
};

struct ZeroCopyPinnedOverlapPlan {
    ZeroCopyPinnedStatus status = ZeroCopyPinnedStatus::Ok;
    std::vector<ZeroCopyPinnedTransferChunk> chunks{};
    std::uint64_t total_transfer_bytes = 0ULL;
    std::uint64_t total_h2d_bytes = 0ULL;
    std::uint64_t total_d2h_bytes = 0ULL;
    std::uint64_t rx7800xt_bytes = 0ULL;
    std::uint64_t rtx3060_bytes = 0ULL;
    std::uint32_t total_chunk_count = 0U;
    double total_dma_us = 0.0;
    double total_compute_us = 0.0;
    double overlapped_us = 0.0;
    double exposed_dma_us = 0.0;
    double makespan_us = 0.0;
    double overlap_ratio = 0.0;          // overlapped_us / total_dma_us in [0, 1]
    double dma_hiding_efficiency = 0.0;  // overlapped_us / min(total_compute_us, total_dma_us)
    double effective_pcie_gbps = 0.0;
    double unchunked_hol_worst_wait_us = 0.0;
    double chunked_hol_worst_wait_us = 0.0;
    bool double_buffered = true;
    bool full_duplex_active = false;
    bool zero_ssd_pass = true;
};

class ZeroCopyPinnedOverlapScheduler {
public:
    explicit ZeroCopyPinnedOverlapScheduler(
        ZeroCopyPinnedSchedulerConfig config = ZeroCopyPinnedSchedulerConfig{}) noexcept
        : config_(config), valid_(config.is_valid()) {}

    [[nodiscard]] bool is_valid() const noexcept { return valid_; }
    [[nodiscard]] const ZeroCopyPinnedSchedulerConfig& config() const noexcept { return config_; }

    // Effective unidirectional or full-duplex per-direction PCIe GB/s bounded by DDR5-5600.
    [[nodiscard]] double effective_bandwidth_gbps(
        ZeroCopyPinnedGpuTarget gpu,
        bool concurrent_full_duplex,
        bool dual_gpu_active) const noexcept {
        if (!valid_) {
            return 0.0;
        }
        const ZeroCopyPinnedGpuSpec& spec =
            (gpu == ZeroCopyPinnedGpuTarget::Rtx3060Sm86) ? config_.hardware.rtx3060
                                                          : config_.hardware.rx7800xt;
        if (!spec.present) {
            return 0.0;
        }
        double link_gbps = spec.pcie_uni_gbps;
        if (concurrent_full_duplex && config_.enable_full_duplex_overlap) {
            // Each direction gets half of bidirectional aggregate, capped by unidirectional speed.
            link_gbps = std::min(spec.pcie_uni_gbps, spec.pcie_bidir_gbps * 0.5);
        }
        // Host DDR5-5600 bandwidth cap shared across concurrent DMA directions/GPUs.
        const double host_share_divisor =
            (concurrent_full_duplex ? 2.0 : 1.0) * (dual_gpu_active ? 2.0 : 1.0);
        const double ddr5_cap_gbps = config_.hardware.ddr5_bandwidth_gbps / host_share_divisor;
        return std::min(link_gbps, ddr5_cap_gbps);
    }

    // Compute exact DMA duration (microseconds) for a single chunk on a target GPU.
    [[nodiscard]] double estimate_chunk_dma_us(
        std::uint64_t bytes,
        ZeroCopyPinnedGpuTarget gpu,
        bool concurrent_full_duplex,
        bool dual_gpu_active) const noexcept {
        if (bytes == 0ULL) {
            return 0.0;
        }
        const ZeroCopyPinnedGpuSpec& spec =
            (gpu == ZeroCopyPinnedGpuTarget::Rtx3060Sm86) ? config_.hardware.rtx3060
                                                          : config_.hardware.rx7800xt;
        const double bw_gbps = effective_bandwidth_gbps(gpu, concurrent_full_duplex, dual_gpu_active);
        const double bytes_per_us = zero_copy_pinned_detail::gbps_to_bytes_per_us(bw_gbps);
        if (!zero_copy_pinned_detail::is_finite_positive_double(bytes_per_us)) {
            return 0.0;
        }
        return spec.dma_launch_overhead_us + (static_cast<double>(bytes) / bytes_per_us);
    }

    // Build an overlap schedule for a batch of model-agnostic transfer requests.
    [[nodiscard]] ZeroCopyPinnedOverlapPlan schedule(
        const std::vector<ZeroCopyPinnedTransferRequest>& requests) const {
        ZeroCopyPinnedOverlapPlan plan{};
        plan.double_buffered = config_.enable_double_buffering;
        plan.zero_ssd_pass = true;

        if (!valid_) {
            plan.status = ZeroCopyPinnedStatus::InvalidConfig;
            return plan;
        }
        const ZeroCopyPinnedStatus pol = ZeroCopyPinnedRingAllocator::check_runtime_policy();
        if (pol != ZeroCopyPinnedStatus::Ok) {
            if (pol == ZeroCopyPinnedStatus::PolicyViolationSsdForbidden) {
                plan.zero_ssd_pass = false;
            }
            plan.status = pol;
            return plan;
        }
        if (requests.empty()) {
            plan.overlap_ratio = 1.0;
            plan.dma_hiding_efficiency = 1.0;
            return plan;
        }

        // Validate every request up front (including strict 0-SSD PASS and target GPU availability).
        bool has_h2d = false;
        bool has_d2h = false;
        bool uses_rx7800xt = false;
        bool uses_rtx3060 = false;
        std::uint64_t max_single_req_bytes = 0ULL;
        ZeroCopyPinnedGpuTarget max_req_gpu = ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101;

        std::uint64_t estimated_total_chunks = 0ULL;
        for (const auto& req : requests) {
            if (!zero_copy_pinned_backing_allowed(req.backing)) {
                plan.status = ZeroCopyPinnedStatus::PolicyViolationSsdForbidden;
                plan.zero_ssd_pass = false;
                return plan;
            }
            std::uint64_t aligned_total_check = 0ULL;
            if (req.transfer_id == 0ULL || req.total_bytes == 0ULL ||
                !zero_copy_pinned_direction_valid(req.direction) ||
                !zero_copy_pinned_payload_kind_valid(req.payload_kind) ||
                !zero_copy_pinned_priority_valid(req.priority) ||
                !zero_copy_pinned_detail::is_finite_nonnegative_double(req.compute_window_us) ||
                req.compute_window_us > 1e15 ||
                !zero_copy_pinned_detail::checked_align_up_u64(
                    req.total_bytes, kZeroCopyPinnedPageBytes, aligned_total_check)) {
                plan.status = ZeroCopyPinnedStatus::InvalidRequest;
                return plan;
            }
            if (!config_.hardware.supports_target(req.target_gpu)) {
                plan.status = ZeroCopyPinnedStatus::TargetDeviceUnavailable;
                return plan;
            }
            const std::uint64_t req_chunks = req.allow_chunking
                ? ((req.total_bytes / config_.max_chunk_bytes) +
                   ((req.total_bytes % config_.max_chunk_bytes) != 0ULL ? 1ULL : 0ULL) +
                   ((req.target_gpu == ZeroCopyPinnedGpuTarget::DualGpu28GiB) ? 1ULL : 0ULL))
                : ((req.target_gpu == ZeroCopyPinnedGpuTarget::DualGpu28GiB) ? 2ULL : 1ULL);
            if (!sota_common::checked_add_u64(estimated_total_chunks, req_chunks, estimated_total_chunks) ||
                estimated_total_chunks > static_cast<std::uint64_t>(kZeroCopyPinnedMaxPlanChunks)) {
                plan.status = ZeroCopyPinnedStatus::Ddr5BudgetExceeded;
                return plan;
            }
            if (req.direction == ZeroCopyPinnedDirection::HostToDevice) {
                has_h2d = true;
            } else {
                has_d2h = true;
            }
            if (req.target_gpu == ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101) {
                uses_rx7800xt = true;
            } else if (req.target_gpu == ZeroCopyPinnedGpuTarget::Rtx3060Sm86) {
                uses_rtx3060 = true;
            } else {
                uses_rx7800xt = true;
                uses_rtx3060 = true;
            }
            if (req.total_bytes > max_single_req_bytes) {
                max_single_req_bytes = req.total_bytes;
                max_req_gpu = (req.target_gpu == ZeroCopyPinnedGpuTarget::Rtx3060Sm86)
                                  ? ZeroCopyPinnedGpuTarget::Rtx3060Sm86
                                  : ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101;
            }
        }

        const bool full_duplex = config_.enable_full_duplex_overlap && has_h2d && has_d2h;
        const bool dual_gpu_active = uses_rx7800xt && uses_rtx3060;
        plan.full_duplex_active = full_duplex;

        // Sort indices by priority (Critical -> High -> Normal -> Background), preserving FIFO order.
        std::vector<std::size_t> order(requests.size());
        for (std::size_t i = 0; i < requests.size(); ++i) {
            order[i] = i;
        }
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return static_cast<std::uint8_t>(requests[a].priority) <
                   static_cast<std::uint8_t>(requests[b].priority);
        });

        // Decompose requests into 4 KiB page-aligned anti-HoL chunks.
        std::vector<ZeroCopyPinnedTransferChunk> raw_chunks;
        for (std::size_t idx : order) {
            const auto& req = requests[idx];
            const std::uint64_t chunk_cap = req.allow_chunking ? config_.max_chunk_bytes : req.total_bytes;

            auto emit_for_gpu = [&](ZeroCopyPinnedGpuTarget assigned_gpu,
                                    std::uint64_t part_bytes,
                                    std::uint64_t base_offset,
                                    double part_compute_us) {
                if (part_bytes == 0ULL) {
                    return;
                }
                const std::uint64_t count_u64 =
                    (part_bytes / chunk_cap) + ((part_bytes % chunk_cap) != 0ULL ? 1ULL : 0ULL);
                const std::uint32_t num_chunks =
                    (count_u64 > static_cast<std::uint64_t>(kZeroCopyPinnedMaxPlanChunks))
                        ? kZeroCopyPinnedMaxPlanChunks
                        : static_cast<std::uint32_t>(count_u64);

                std::uint64_t remaining = part_bytes;
                std::uint64_t cur_offset = base_offset;
                for (std::uint32_t c = 0U; c < num_chunks && remaining > 0ULL; ++c) {
                    const std::uint64_t sz = std::min(remaining, chunk_cap);
                    std::uint64_t aligned_sz = sz;
                    (void)zero_copy_pinned_detail::checked_align_up_u64(
                        sz, kZeroCopyPinnedCacheLineBytes, aligned_sz);
                    const double weight =
                        static_cast<double>(sz) / static_cast<double>(part_bytes);

                    ZeroCopyPinnedTransferChunk ch{};
                    ch.transfer_id = req.transfer_id;
                    ch.chunk_index = c;
                    ch.total_chunks = num_chunks;
                    ch.offset_bytes = cur_offset;
                    ch.size_bytes = sz;
                    ch.aligned_bytes = aligned_sz;
                    ch.direction = req.direction;
                    ch.payload_kind = req.payload_kind;
                    ch.priority = req.priority;
                    ch.assigned_gpu = assigned_gpu;
                    ch.dma_duration_us =
                        estimate_chunk_dma_us(aligned_sz, assigned_gpu, full_duplex, dual_gpu_active);
                    ch.compute_duration_us = part_compute_us * weight;
                    raw_chunks.push_back(ch);

                    remaining -= sz;
                    cur_offset = sota_common::saturating_add_u64(cur_offset, sz);
                }
            };

            const double sanitized_compute_us = sota_common::sanitize_finite_f64(req.compute_window_us, 0.0);
            if (req.target_gpu == ZeroCopyPinnedGpuTarget::DualGpu28GiB) {
                // Split proportionally across RX 7800 XT (16 GiB) and RTX 3060 (12 GiB), page-aligned.
                const double raw_rx =
                    std::floor(static_cast<double>(req.total_bytes) * config_.dual_gpu_rx7800xt_split_ratio);
                std::uint64_t rx_bytes = req.total_bytes;
                if (std::isfinite(raw_rx) && raw_rx >= 0.0 &&
                    raw_rx < static_cast<double>(req.total_bytes)) {
                    rx_bytes = static_cast<std::uint64_t>(raw_rx);
                }
                std::uint64_t aligned_rx = req.total_bytes;
                if (zero_copy_pinned_detail::checked_align_up_u64(
                        rx_bytes, kZeroCopyPinnedPageBytes, aligned_rx) &&
                    aligned_rx < req.total_bytes) {
                    rx_bytes = aligned_rx;
                } else {
                    rx_bytes = req.total_bytes;
                }
                const std::uint64_t rtx_bytes = req.total_bytes - rx_bytes;
                const double rx_share =
                    static_cast<double>(rx_bytes) / static_cast<double>(req.total_bytes);
                const double rtx_share = 1.0 - rx_share;

                emit_for_gpu(ZeroCopyPinnedGpuTarget::Rx7800XtGfx1101,
                             rx_bytes,
                             0ULL,
                             sanitized_compute_us * rx_share);
                emit_for_gpu(ZeroCopyPinnedGpuTarget::Rtx3060Sm86,
                             rtx_bytes,
                             rx_bytes,
                             sanitized_compute_us * rtx_share);
            } else {
                emit_for_gpu(req.target_gpu, req.total_bytes, 0ULL, sanitized_compute_us);
            }
        }

        // Simulate per-GPU, per-direction DMA engines and GPU compute streams with ping-pong double buffering.
        struct DeviceTimeline {
            double h2d_free_us = 0.0;
            double d2h_free_us = 0.0;
            double compute_free_us = 0.0;
            std::array<double, kZeroCopyPinnedDoubleBufferBanks> bank_free_us{0.0, 0.0};
            std::uint32_t next_bank = 0U;
            std::vector<std::pair<double, double>> dma_intervals{};
            std::vector<std::pair<double, double>> compute_intervals{};
        };

        std::array<DeviceTimeline, 2> timelines{};  // 0 = RX 7800 XT, 1 = RTX 3060

        double worst_chunk_dma_us = 0.0;

        for (auto& ch : raw_chunks) {
            const std::size_t dev_idx =
                (ch.assigned_gpu == ZeroCopyPinnedGpuTarget::Rtx3060Sm86) ? 1U : 0U;
            DeviceTimeline& tl = timelines[dev_idx];

            const std::uint32_t bank = config_.enable_double_buffering ? tl.next_bank : 0U;
            ch.bank_index = bank;
            if (config_.enable_double_buffering) {
                tl.next_bank = (tl.next_bank + 1U) % kZeroCopyPinnedDoubleBufferBanks;
            }

            double& dma_engine_free = (ch.direction == ZeroCopyPinnedDirection::HostToDevice)
                                          ? tl.h2d_free_us
                                          : (full_duplex ? tl.d2h_free_us : tl.h2d_free_us);

            if (ch.direction == ZeroCopyPinnedDirection::HostToDevice) {
                // H2D: DMA into ping-pong bank once engine and bank are free; compute runs after H2D completes.
                ch.dma_start_us = std::max(dma_engine_free, tl.bank_free_us[bank]);
                ch.dma_end_us = ch.dma_start_us + ch.dma_duration_us;
                dma_engine_free = ch.dma_end_us;

                ch.compute_start_us = std::max(tl.compute_free_us, ch.dma_end_us);
                ch.compute_end_us = ch.compute_start_us + ch.compute_duration_us;
                tl.compute_free_us = ch.compute_end_us;

                // Bank is free for the next H2D chunk once compute finishes consuming it.
                tl.bank_free_us[bank] = ch.compute_end_us;
            } else {
                // D2H: compute produces output, then D2H streams it back to pinned DDR5 bank.
                ch.compute_start_us = std::max(tl.compute_free_us, tl.bank_free_us[bank]);
                ch.compute_end_us = ch.compute_start_us + ch.compute_duration_us;
                tl.compute_free_us = ch.compute_end_us;

                ch.dma_start_us = std::max({dma_engine_free, ch.compute_end_us, tl.bank_free_us[bank]});
                ch.dma_end_us = ch.dma_start_us + ch.dma_duration_us;
                dma_engine_free = ch.dma_end_us;

                tl.bank_free_us[bank] = ch.dma_end_us;
            }

            if (ch.dma_duration_us > 0.0 &&
                std::isfinite(ch.dma_start_us) && std::isfinite(ch.dma_end_us)) {
                tl.dma_intervals.emplace_back(ch.dma_start_us, ch.dma_end_us);
            }
            if (ch.compute_duration_us > 0.0 &&
                std::isfinite(ch.compute_start_us) && std::isfinite(ch.compute_end_us)) {
                tl.compute_intervals.emplace_back(ch.compute_start_us, ch.compute_end_us);
            }

            if (ch.dma_duration_us > worst_chunk_dma_us) {
                worst_chunk_dma_us = ch.dma_duration_us;
            }

            plan.total_transfer_bytes =
                sota_common::saturating_add_u64(plan.total_transfer_bytes, ch.size_bytes);
            if (ch.direction == ZeroCopyPinnedDirection::HostToDevice) {
                plan.total_h2d_bytes =
                    sota_common::saturating_add_u64(plan.total_h2d_bytes, ch.size_bytes);
            } else {
                plan.total_d2h_bytes =
                    sota_common::saturating_add_u64(plan.total_d2h_bytes, ch.size_bytes);
            }
            if (dev_idx == 0U) {
                plan.rx7800xt_bytes =
                    sota_common::saturating_add_u64(plan.rx7800xt_bytes, ch.size_bytes);
            } else {
                plan.rtx3060_bytes =
                    sota_common::saturating_add_u64(plan.rtx3060_bytes, ch.size_bytes);
            }
        }

        // Exact interval-union intersection between DMA intervals and Compute intervals per device.
        auto merge_intervals = [](std::vector<std::pair<double, double>>& ivs) {
            if (ivs.empty()) {
                return;
            }
            std::sort(ivs.begin(), ivs.end());
            std::vector<std::pair<double, double>> merged;
            merged.reserve(ivs.size());
            merged.push_back(ivs[0]);
            for (std::size_t i = 1; i < ivs.size(); ++i) {
                if (ivs[i].first <= merged.back().second) {
                    merged.back().second = std::max(merged.back().second, ivs[i].second);
                } else {
                    merged.push_back(ivs[i]);
                }
            }
            ivs.swap(merged);
        };

        auto interval_sum = [](const std::vector<std::pair<double, double>>& ivs) -> double {
            double total = 0.0;
            for (const auto& iv : ivs) {
                if (iv.second > iv.first) {
                    total += (iv.second - iv.first);
                }
            }
            return total;
        };

        auto interval_intersection = [](const std::vector<std::pair<double, double>>& a,
                                        const std::vector<std::pair<double, double>>& b) -> double {
            std::size_t i = 0;
            std::size_t j = 0;
            double overlap = 0.0;
            while (i < a.size() && j < b.size()) {
                const double lo = std::max(a[i].first, b[j].first);
                const double hi = std::min(a[i].second, b[j].second);
                if (hi > lo) {
                    overlap += (hi - lo);
                }
                if (a[i].second < b[j].second) {
                    ++i;
                } else {
                    ++j;
                }
            }
            return overlap;
        };

        double sum_dma_us = 0.0;
        double sum_compute_us = 0.0;
        double sum_overlap_us = 0.0;
        double max_end_us = 0.0;

        for (std::size_t d = 0; d < 2; ++d) {
            merge_intervals(timelines[d].dma_intervals);
            merge_intervals(timelines[d].compute_intervals);
            const double d_dma = interval_sum(timelines[d].dma_intervals);
            const double d_cmp = interval_sum(timelines[d].compute_intervals);
            const double d_ovl =
                interval_intersection(timelines[d].dma_intervals, timelines[d].compute_intervals);
            sum_dma_us += d_dma;
            sum_compute_us += d_cmp;
            sum_overlap_us += d_ovl;

            const double dev_end = std::max({timelines[d].h2d_free_us,
                                             timelines[d].d2h_free_us,
                                             timelines[d].compute_free_us});
            if (dev_end > max_end_us) {
                max_end_us = dev_end;
            }
        }

        // Annotate per-chunk overlap against its device's merged compute intervals (zero alloc).
        for (auto& ch : raw_chunks) {
            const std::size_t dev_idx =
                (ch.assigned_gpu == ZeroCopyPinnedGpuTarget::Rtx3060Sm86) ? 1U : 0U;
            double ovl = 0.0;
            for (const auto& civ : timelines[dev_idx].compute_intervals) {
                if (civ.first >= ch.dma_end_us) {
                    break;
                }
                const double lo = std::max(ch.dma_start_us, civ.first);
                const double hi = std::min(ch.dma_end_us, civ.second);
                if (hi > lo) {
                    ovl += (hi - lo);
                }
            }
            ch.overlapped_us = ovl;
        }

        plan.chunks = std::move(raw_chunks);
        plan.total_chunk_count = static_cast<std::uint32_t>(plan.chunks.size());
        plan.total_dma_us = sum_dma_us;
        plan.total_compute_us = sum_compute_us;
        plan.overlapped_us = std::min(sum_overlap_us, sum_dma_us);
        plan.exposed_dma_us = std::max(0.0, plan.total_dma_us - plan.overlapped_us);
        plan.makespan_us = max_end_us;

        if (plan.total_dma_us > 0.0) {
            plan.overlap_ratio =
                zero_copy_pinned_detail::clamp_unit_double(plan.overlapped_us / plan.total_dma_us);
        } else {
            plan.overlap_ratio = 1.0;
        }

        const double min_bound = std::min(plan.total_compute_us, plan.total_dma_us);
        if (min_bound > 0.0) {
            plan.dma_hiding_efficiency =
                zero_copy_pinned_detail::clamp_unit_double(plan.overlapped_us / min_bound);
        } else {
            plan.dma_hiding_efficiency = (plan.total_dma_us == 0.0) ? 1.0 : 0.0;
        }

        if (plan.total_dma_us > 0.0) {
            // Effective aggregate PCIe payload GB/s = total_bytes / (total_dma_us * 1000).
            plan.effective_pcie_gbps =
                static_cast<double>(plan.total_transfer_bytes) / (plan.total_dma_us * 1000.0);
        }

        plan.unchunked_hol_worst_wait_us =
            estimate_chunk_dma_us(max_single_req_bytes, max_req_gpu, full_duplex, dual_gpu_active);
        plan.chunked_hol_worst_wait_us = worst_chunk_dma_us;
        plan.status = ZeroCopyPinnedStatus::Ok;
        return plan;
    }

    [[nodiscard]] ZeroCopyPinnedOverlapPlan schedule_if_enabled(
        const std::vector<ZeroCopyPinnedTransferRequest>& requests) const {
        if (!zero_copy_pinned_stream_enabled()) {
            ZeroCopyPinnedOverlapPlan plan{};
            plan.status = ZeroCopyPinnedStatus::FeatureDisabled;
            plan.double_buffered = config_.enable_double_buffering;
            plan.zero_ssd_pass = zero_copy_pinned_zero_ssd_env_ok();
            return plan;
        }
        return schedule(requests);
    }

private:
    ZeroCopyPinnedSchedulerConfig config_{};
    bool valid_ = false;
};

// ============================================================================
// Component 3: Integrated ZeroCopyPinnedStreamer Facade
// ============================================================================

struct ZeroCopyPinnedStageResult {
    ZeroCopyPinnedStatus status = ZeroCopyPinnedStatus::Ok;
    ZeroCopyPinnedOverlapPlan plan{};
    std::vector<ZeroCopyPinnedBufferLease> leases{};
    bool zero_ssd_pass = true;
};

struct ZeroCopyPinnedTelemetry {
    ZeroCopyPinnedRingStats ring_stats{};
    std::uint64_t total_plans_built = 0ULL;
    std::uint64_t total_chunks_scheduled = 0ULL;
    std::uint64_t total_bytes_streamed = 0ULL;
    double cumulative_dma_us = 0.0;
    double cumulative_overlapped_us = 0.0;
    double aggregate_overlap_ratio = 0.0;
    bool zero_ssd_pass = true;
};

class ZeroCopyPinnedStreamer {
public:
    explicit ZeroCopyPinnedStreamer(
        ZeroCopyPinnedSchedulerConfig sched_cfg = ZeroCopyPinnedSchedulerConfig{},
        ZeroCopyPinnedRingConfig ring_cfg = ZeroCopyPinnedRingConfig{})
        : scheduler_(sched_cfg), allocator_(ring_cfg) {}

    [[nodiscard]] bool is_valid() const noexcept {
        return scheduler_.is_valid() && allocator_.is_valid();
    }

    [[nodiscard]] ZeroCopyPinnedRingAllocator& allocator() noexcept { return allocator_; }
    [[nodiscard]] const ZeroCopyPinnedRingAllocator& allocator() const noexcept { return allocator_; }
    [[nodiscard]] const ZeroCopyPinnedOverlapScheduler& scheduler() const noexcept { return scheduler_; }

    // Plan overlap schedule and stage up to 2 double-buffered chunks on the given channel.
    [[nodiscard]] ZeroCopyPinnedStageResult plan_and_stage(
        std::uint64_t channel_id,
        const std::vector<ZeroCopyPinnedTransferRequest>& requests) {
        ZeroCopyPinnedStageResult result{};
        result.zero_ssd_pass = true;

        if (!is_valid()) {
            result.status = ZeroCopyPinnedStatus::InvalidConfig;
            return result;
        }

        result.plan = scheduler_.schedule(requests);
        if (result.plan.status != ZeroCopyPinnedStatus::Ok) {
            result.status = result.plan.status;
            result.zero_ssd_pass = result.plan.zero_ssd_pass;
            return result;
        }

        // Stage initial ping-pong window (up to 2 banks) onto the specified channel.
        const std::size_t stage_limit =
            std::min<std::size_t>(result.plan.chunks.size(), kZeroCopyPinnedDoubleBufferBanks);
        result.leases.reserve(stage_limit);
        for (std::size_t i = 0; i < stage_limit; ++i) {
            const auto& ch = result.plan.chunks[i];
            auto lease = allocator_.acquire_next_bank(
                channel_id, ch.size_bytes, ch.payload_kind, ZeroCopyPinnedBackingKind::PinnedDdr5);
            if (lease.status != ZeroCopyPinnedStatus::Ok) {
                // Roll back any leases acquired in this call so state stays clean.
                for (const auto& prev : result.leases) {
                    (void)allocator_.release_bank(prev.channel_id, prev.fence_id);
                }
                result.leases.clear();
                result.status = lease.status;
                result.zero_ssd_pass = lease.zero_ssd_pass;
                return result;
            }
            const auto sub_status = allocator_.submit_dma(lease.channel_id, lease.fence_id);
            if (sub_status != ZeroCopyPinnedStatus::Ok) {
                (void)allocator_.release_bank(lease.channel_id, lease.fence_id);
                for (const auto& prev : result.leases) {
                    (void)allocator_.release_bank(prev.channel_id, prev.fence_id);
                }
                result.leases.clear();
                result.status = sub_status;
                return result;
            }
            result.leases.push_back(lease);
        }

        ++total_plans_built_;
        total_chunks_scheduled_ = sota_common::saturating_add_u64(
            total_chunks_scheduled_, result.plan.total_chunk_count);
        total_bytes_streamed_ = sota_common::saturating_add_u64(
            total_bytes_streamed_, result.plan.total_transfer_bytes);
        if (std::isfinite(result.plan.total_dma_us)) {
            cumulative_dma_us_ += result.plan.total_dma_us;
        }
        if (std::isfinite(result.plan.overlapped_us)) {
            cumulative_overlapped_us_ += result.plan.overlapped_us;
        }

        result.status = ZeroCopyPinnedStatus::Ok;
        return result;
    }

    [[nodiscard]] ZeroCopyPinnedStageResult plan_and_stage_if_enabled(
        std::uint64_t channel_id,
        const std::vector<ZeroCopyPinnedTransferRequest>& requests) {
        if (!zero_copy_pinned_stream_enabled()) {
            ZeroCopyPinnedStageResult res{};
            res.status = ZeroCopyPinnedStatus::FeatureDisabled;
            res.plan.status = ZeroCopyPinnedStatus::FeatureDisabled;
            res.zero_ssd_pass = zero_copy_pinned_zero_ssd_env_ok();
            return res;
        }
        return plan_and_stage(channel_id, requests);
    }

    [[nodiscard]] ZeroCopyPinnedStatus complete_and_release(
        std::uint64_t channel_id, std::uint64_t fence_id) noexcept {
        const auto ready_st = allocator_.mark_dma_ready(channel_id, fence_id);
        if (ready_st != ZeroCopyPinnedStatus::Ok) {
            return ready_st;
        }
        return allocator_.release_bank(channel_id, fence_id);
    }

    [[nodiscard]] ZeroCopyPinnedTelemetry telemetry() const noexcept {
        ZeroCopyPinnedTelemetry t{};
        t.ring_stats = allocator_.stats();
        t.total_plans_built = total_plans_built_;
        t.total_chunks_scheduled = total_chunks_scheduled_;
        t.total_bytes_streamed = total_bytes_streamed_;
        t.cumulative_dma_us = cumulative_dma_us_;
        t.cumulative_overlapped_us = cumulative_overlapped_us_;
        t.aggregate_overlap_ratio =
            (cumulative_dma_us_ > 0.0)
                ? zero_copy_pinned_detail::clamp_unit_double(cumulative_overlapped_us_ / cumulative_dma_us_)
                : 1.0;
        t.zero_ssd_pass = t.ring_stats.zero_ssd_pass;
        return t;
    }

private:
    ZeroCopyPinnedOverlapScheduler scheduler_{};
    ZeroCopyPinnedRingAllocator allocator_{};
    std::uint64_t total_plans_built_ = 0ULL;
    std::uint64_t total_chunks_scheduled_ = 0ULL;
    std::uint64_t total_bytes_streamed_ = 0ULL;
    double cumulative_dma_us_ = 0.0;
    double cumulative_overlapped_us_ = 0.0;
};

}  // namespace strata::core
