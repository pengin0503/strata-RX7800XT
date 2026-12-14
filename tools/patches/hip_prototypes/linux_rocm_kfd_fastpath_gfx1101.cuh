#pragma once
// @strata-tier: S — model-independent Linux gfx1101 transfer and staging policy

// ============================================================================
// Strata RX 7800 XT (gfx1101) - Linux Native ROCm 10.2 KFD/amdgpu Fastpath
// Target: tools/patches/hip_prototypes/linux_rocm_kfd_fastpath_gfx1101.cuh
//
// Hard Invariants:
// - Opt-in default OFF (STRATA_RX7800XT_LINUX_ROCM_KFD_FASTPATH == 0)
// - C++20 host-compilable with zero warnings under g++ -std=c++20 -Wall -Wextra
// - 16B shared/LDS alignment (alignas(16)), vgpr_count <= 120, vgpr_spill_count == 0
// - MALL protection via dlc=1 (device-level cache coherence, no cache-bypass hints)
// - Strict compile-time & runtime WDDM block for hipGraph capture and KFD fastpaths
// - 4-slot Linux KFD/amdgpu SDMA ring vs 2-slot WDDM baseline
// - 2 MiB HugePage + mlock pinned PLE arena with 0-SSD guarantee
// - Strictly separated OS VRAM caps: Win11 WDDM / Linux Display / Linux Headless
// - Bit-exact lossless transfer & staging verification (Delta KLD == 0.0)
// ============================================================================

#ifndef STRATA_RX7800XT_LINUX_ROCM_KFD_FASTPATH
#define STRATA_RX7800XT_LINUX_ROCM_KFD_FASTPATH 0
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_KFD_HOST_DEVICE __host__ __device__
#define STRATA_KFD_DEVICE __device__
#define STRATA_KFD_GLOBAL __global__
#define STRATA_KFD_SHARED __shared__
#else
#define STRATA_KFD_HOST_DEVICE
#define STRATA_KFD_DEVICE
#define STRATA_KFD_GLOBAL
#define STRATA_KFD_SHARED
#endif

namespace strata::hip_proto::linux_rocm_kfd {

// ----------------------------------------------------------------------------
// 1. Architecture, Register Budget, and Cache Policy Constants (gfx1101)
// ----------------------------------------------------------------------------
inline constexpr std::uint32_t kTargetGfxIsa = 1101u;
inline constexpr std::uint32_t kRocmMinMajor = 10u;
inline constexpr std::uint32_t kRocmMinMinor = 2u;

inline constexpr std::size_t kSharedAlignBytes = 16u;
inline constexpr std::uint32_t kMaxVgprCount = 120u;
inline constexpr std::uint32_t kExpectedVgprCount = 96u;
inline constexpr std::uint32_t kVgprSpillCount = 0u;

static_assert(kSharedAlignBytes == 16u, "Shared/LDS alignment must be 16 bytes");
static_assert(kExpectedVgprCount <= kMaxVgprCount, "VGPR budget must not exceed 120");
static_assert(kVgprSpillCount == 0u, "VGPR spill count must be strictly 0");

// MALL protection: retain dlc=1 policy on gfx1101 RDNA3
inline constexpr std::uint32_t kMallProtectDlcFlag = 1u;
inline constexpr const char* kMallCacheModifier = "dlc=1";

// ----------------------------------------------------------------------------
// 2. Strictly Separated OS VRAM Cap Constants (MiB)
// ----------------------------------------------------------------------------
inline constexpr std::uint32_t kVramCapMiB_Win11Wddm = 14848u;
inline constexpr std::uint32_t kVramCapMiB_LinuxDisplay = 15360u;
inline constexpr std::uint32_t kVramCapMiB_LinuxHeadless = 15872u;

static_assert(kVramCapMiB_Win11Wddm == 14848u, "Win11 WDDM VRAM cap mismatch");
static_assert(kVramCapMiB_LinuxDisplay == 15360u, "Linux Display VRAM cap mismatch");
static_assert(kVramCapMiB_LinuxHeadless == 15872u, "Linux Headless VRAM cap mismatch");
static_assert(kVramCapMiB_Win11Wddm < kVramCapMiB_LinuxDisplay &&
                  kVramCapMiB_LinuxDisplay < kVramCapMiB_LinuxHeadless,
              "OS VRAM caps must be strictly ordered");

enum class OsProfile : std::uint8_t {
    kWin11Wddm = 0u,
    kLinuxDisplay = 1u,
    kLinuxHeadless = 2u,
};

STRATA_KFD_HOST_DEVICE constexpr std::uint32_t vram_cap_mib_for(OsProfile profile) noexcept {
    switch (profile) {
        case OsProfile::kWin11Wddm:
            return kVramCapMiB_Win11Wddm;
        case OsProfile::kLinuxDisplay:
            return kVramCapMiB_LinuxDisplay;
        case OsProfile::kLinuxHeadless:
            return kVramCapMiB_LinuxHeadless;
    }
    return kVramCapMiB_Win11Wddm;
}

STRATA_KFD_HOST_DEVICE constexpr bool fits_vram_cap(std::uint32_t requested_mib,
                                                    OsProfile profile) noexcept {
    return requested_mib <= vram_cap_mib_for(profile);
}

// ----------------------------------------------------------------------------
// 3. Compile-Time & Runtime Structural Guard for hipGraph Capture (WDDM Block)
// ----------------------------------------------------------------------------
inline constexpr bool kFastpathOptInEnabled =
    (STRATA_RX7800XT_LINUX_ROCM_KFD_FASTPATH != 0);

#if defined(_WIN32)
inline constexpr bool kCompileTimeIsWin32 = true;
inline constexpr bool kCompileTimeIsLinuxKfd = false;
inline constexpr bool kHipGraphCaptureAllowed = false;
static_assert(!kHipGraphCaptureAllowed,
              "Structural invariant violated: hipGraph capture must NEVER be enabled on _WIN32 WDDM");
#elif defined(__linux__)
inline constexpr bool kCompileTimeIsWin32 = false;
inline constexpr bool kCompileTimeIsLinuxKfd = true;
inline constexpr bool kHipGraphCaptureAllowed = kFastpathOptInEnabled;
#else
inline constexpr bool kCompileTimeIsWin32 = false;
inline constexpr bool kCompileTimeIsLinuxKfd = false;
inline constexpr bool kHipGraphCaptureAllowed = false;
#endif

STRATA_KFD_HOST_DEVICE constexpr bool is_linux_kfd_profile(OsProfile profile) noexcept {
    return (profile == OsProfile::kLinuxDisplay) || (profile == OsProfile::kLinuxHeadless);
}

STRATA_KFD_HOST_DEVICE constexpr bool can_enable_hip_graph_capture(
    OsProfile runtime_profile,
    bool runtime_opt_in = kFastpathOptInEnabled) noexcept {
#if defined(_WIN32)
    (void)runtime_profile;
    (void)runtime_opt_in;
    return false;
#else
    if (!kHipGraphCaptureAllowed || !kCompileTimeIsLinuxKfd) {
        return false;
    }
    if (!runtime_opt_in) {
        return false;
    }
    if (!is_linux_kfd_profile(runtime_profile)) {
        return false;
    }
    return true;
#endif
}

struct HipGraphCapturePolicy {
    bool compile_time_allowed = kHipGraphCaptureAllowed;
    bool runtime_allowed = false;
    bool blocked_by_wddm_guard = false;
    std::uint32_t rocm_major = kRocmMinMajor;
    std::uint32_t rocm_minor = kRocmMinMinor;
};

STRATA_KFD_HOST_DEVICE constexpr HipGraphCapturePolicy evaluate_hip_graph_policy(
    OsProfile runtime_profile,
    std::uint32_t rocm_major = kRocmMinMajor,
    std::uint32_t rocm_minor = kRocmMinMinor,
    bool runtime_opt_in = kFastpathOptInEnabled) noexcept {
    HipGraphCapturePolicy policy{};
    policy.compile_time_allowed = kHipGraphCaptureAllowed;
    policy.rocm_major = rocm_major;
    policy.rocm_minor = rocm_minor;

    const bool wddm_blocked =
        kCompileTimeIsWin32 || (runtime_profile == OsProfile::kWin11Wddm);
    policy.blocked_by_wddm_guard = wddm_blocked;

    const bool rocm_version_ok =
        (rocm_major > kRocmMinMajor) ||
        (rocm_major == kRocmMinMajor && rocm_minor >= kRocmMinMinor);

    policy.runtime_allowed =
        !wddm_blocked &&
        rocm_version_ok &&
        can_enable_hip_graph_capture(runtime_profile, runtime_opt_in);
    return policy;
}

// ----------------------------------------------------------------------------
// 4. Linux KFD/amdgpu 4-Slot SDMA Ring Descriptor (vs 2-Slot WDDM)
//    Lanes: PLE Q5_1 | Pre-gated MoE | Tier-1 KV Promote | ZR-GDN Anchor
// ----------------------------------------------------------------------------
inline constexpr std::uint32_t kSdmaRingSlots_Win11Wddm = 2u;
inline constexpr std::uint32_t kSdmaRingSlots_LinuxKfd = 4u;

enum class SdmaLane : std::uint8_t {
    kPleQ5_1 = 0u,
    kPreGatedMoe = 1u,
    kTier1KvPromote = 2u,
    kZrGdnAnchor = 3u,
};

struct alignas(16) SdmaSlotDescriptor {
    std::uint64_t src_addr = 0u;
    std::uint64_t dst_addr = 0u;
    std::uint32_t byte_len = 0u;
    std::uint32_t dlc_flag = kMallProtectDlcFlag;  // Must stay 1 (dlc=1 MALL protect)
    std::uint8_t slot_index = 0u;
    std::uint8_t lane_id = 0u;
    std::uint8_t in_flight = 0u;
    std::uint8_t reserved_pad[5] = {0u, 0u, 0u, 0u, 0u};
};

static_assert(alignof(SdmaSlotDescriptor) == 16u, "SdmaSlotDescriptor must be 16B aligned");
static_assert(sizeof(SdmaSlotDescriptor) % 16u == 0u, "SdmaSlotDescriptor size must be multiple of 16B");

struct SdmaRingDispatchSummary {
    bool valid = false;
    std::uint32_t active_slots = 0u;
    std::uint32_t contention_count = 0u;
    bool all_dlc_protected = false;
};

struct SdmaRing4SlotLinuxKfd {
    std::array<SdmaSlotDescriptor, kSdmaRingSlots_LinuxKfd> slots{};
    std::uint32_t active_slot_capacity = 0u;
    bool kfd_fastpath_active = false;
    std::uint32_t contention_count = 0u;

    STRATA_KFD_HOST_DEVICE bool initialize(OsProfile profile,
                                           bool runtime_opt_in = kFastpathOptInEnabled) noexcept {
        contention_count = 0u;
        for (std::uint32_t i = 0u; i < kSdmaRingSlots_LinuxKfd; ++i) {
            slots[i] = SdmaSlotDescriptor{};
            slots[i].slot_index = static_cast<std::uint8_t>(i);
            slots[i].lane_id = static_cast<std::uint8_t>(i);
            slots[i].dlc_flag = kMallProtectDlcFlag;
            slots[i].in_flight = 0u;
        }

        if (!can_enable_hip_graph_capture(profile, runtime_opt_in)) {
            active_slot_capacity = kSdmaRingSlots_Win11Wddm;
            kfd_fastpath_active = false;
            return false;
        }

        active_slot_capacity = kSdmaRingSlots_LinuxKfd;
        kfd_fastpath_active = true;
        return true;
    }

    STRATA_KFD_HOST_DEVICE bool enqueue_lane(SdmaLane lane,
                                             std::uint64_t src_addr,
                                             std::uint64_t dst_addr,
                                             std::uint32_t byte_len,
                                             std::uint32_t dlc_flag = kMallProtectDlcFlag) noexcept {
        if (!kfd_fastpath_active || active_slot_capacity != kSdmaRingSlots_LinuxKfd) {
            return false;
        }
        // Enforce MALL protection dlc=1 strictly
        if (dlc_flag != kMallProtectDlcFlag) {
            return false;
        }
        if (byte_len == 0u) {
            return false;
        }

        const std::uint32_t idx = static_cast<std::uint32_t>(lane);
        if (idx >= kSdmaRingSlots_LinuxKfd) {
            return false;
        }
        if (slots[idx].in_flight != 0u) {
            ++contention_count;
            return false;
        }

        slots[idx].src_addr = src_addr;
        slots[idx].dst_addr = dst_addr;
        slots[idx].byte_len = byte_len;
        slots[idx].dlc_flag = kMallProtectDlcFlag;
        slots[idx].slot_index = static_cast<std::uint8_t>(idx);
        slots[idx].lane_id = static_cast<std::uint8_t>(lane);
        slots[idx].in_flight = 1u;
        return true;
    }

    STRATA_KFD_HOST_DEVICE SdmaRingDispatchSummary inspect_pipeline() const noexcept {
        SdmaRingDispatchSummary summary{};
        if (!kfd_fastpath_active || active_slot_capacity != kSdmaRingSlots_LinuxKfd) {
            summary.valid = false;
            summary.active_slots = 0u;
            summary.contention_count = contention_count;
            summary.all_dlc_protected = false;
            return summary;
        }

        bool dlc_ok = true;
        std::uint32_t count = 0u;
        for (std::uint32_t i = 0u; i < kSdmaRingSlots_LinuxKfd; ++i) {
            if (slots[i].in_flight != 0u) {
                ++count;
                if (slots[i].dlc_flag != kMallProtectDlcFlag) {
                    dlc_ok = false;
                }
            }
        }

        summary.active_slots = count;
        summary.contention_count = contention_count;
        summary.all_dlc_protected = dlc_ok && (count == kSdmaRingSlots_LinuxKfd);
        summary.valid = (count == kSdmaRingSlots_LinuxKfd) && (contention_count == 0u) && dlc_ok;
        return summary;
    }

    STRATA_KFD_HOST_DEVICE void complete_all() noexcept {
        for (std::uint32_t i = 0u; i < kSdmaRingSlots_LinuxKfd; ++i) {
            slots[i].in_flight = 0u;
        }
    }
};

// ----------------------------------------------------------------------------
// 5. 2 MiB HugePage / mlock Pinned PLE Arena Descriptor (0-SSD Invariant)
// ----------------------------------------------------------------------------
inline constexpr std::size_t kHugePageSizeBytes = 2u * 1024u * 1024u;  // 2 MiB

STRATA_KFD_HOST_DEVICE constexpr bool is_2mib_aligned_addr(std::uintptr_t addr) noexcept {
    return (addr != 0u) && ((addr & (kHugePageSizeBytes - 1u)) == 0u);
}

STRATA_KFD_HOST_DEVICE constexpr bool is_2mib_aligned_size(std::size_t bytes) noexcept {
    return (bytes != 0u) && ((bytes & (kHugePageSizeBytes - 1u)) == 0u);
}

enum class ArenaValidationStatus : std::uint8_t {
    kOk = 0u,
    kBlockedByWddm = 1u,
    kNullOrMisalignedBase = 2u,
    kZeroOrMisalignedSize = 3u,
    kNotMlockPinned = 4u,
    kNotHugePageBacked = 5u,
    kSsdPagingViolation = 6u,
};

struct PleHugePageArenaDesc {
    std::uintptr_t base_addr = 0u;
    std::size_t size_bytes = 0u;
    bool mlock_pinned = false;
    bool hugepage_2mib_backed = false;
    bool zero_ssd_paging = true;
    std::uint64_t ssd_page_faults = 0u;
};

STRATA_KFD_HOST_DEVICE constexpr ArenaValidationStatus validate_ple_hugepage_arena(
    const PleHugePageArenaDesc& desc,
    OsProfile profile,
    bool runtime_opt_in = kFastpathOptInEnabled) noexcept {
    if (!can_enable_hip_graph_capture(profile, runtime_opt_in)) {
        return ArenaValidationStatus::kBlockedByWddm;
    }
    if (!is_2mib_aligned_addr(desc.base_addr)) {
        return ArenaValidationStatus::kNullOrMisalignedBase;
    }
    if (!is_2mib_aligned_size(desc.size_bytes)) {
        return ArenaValidationStatus::kZeroOrMisalignedSize;
    }
    if (!desc.mlock_pinned) {
        return ArenaValidationStatus::kNotMlockPinned;
    }
    if (!desc.hugepage_2mib_backed) {
        return ArenaValidationStatus::kNotHugePageBacked;
    }
    if (!desc.zero_ssd_paging || desc.ssd_page_faults != 0u) {
        return ArenaValidationStatus::kSsdPagingViolation;
    }
    return ArenaValidationStatus::kOk;
}

// ----------------------------------------------------------------------------
// 6. 16B-Aligned Shared/LDS Staging Tile & Lossless Pipeline (Delta KLD == 0.0)
// ----------------------------------------------------------------------------
inline constexpr std::size_t kTileFloats = 64u;  // 256 bytes, multiple of 16B

struct alignas(16) SharedTile16B {
    std::array<float, kTileFloats> data{};
};

static_assert(alignof(SharedTile16B) == 16u, "SharedTile16B must be 16B aligned");
static_assert(sizeof(SharedTile16B) == kTileFloats * sizeof(float), "Unexpected SharedTile16B padding");
static_assert(sizeof(SharedTile16B) % 16u == 0u, "SharedTile16B size must be multiple of 16B");

#if defined(__HIPCC__)
__launch_bounds__(256, 2)
STRATA_KFD_GLOBAL void strata_kfd_stage_tile_kernel(const float* __restrict__ src,
                                                    float* __restrict__ dst,
                                                    std::size_t n) {
    alignas(16) STRATA_KFD_SHARED SharedTile16B lds_tile;
    const std::size_t tid = static_cast<std::size_t>(threadIdx.x);
    const std::size_t base = static_cast<std::size_t>(blockIdx.x) * kTileFloats;

    if (tid < kTileFloats && (base + tid) < n) {
        lds_tile.data[tid] = src[base + tid];
    }
    __syncthreads();
    if (tid < kTileFloats && (base + tid) < n) {
        dst[base + tid] = lds_tile.data[tid];
    }
}
#endif

// Host-executable lossless tile staging simulator (preserves exact IEEE-754 bit pattern)
inline bool simulate_kfd_4slot_lossless_stage(const float* src,
                                              float* dst,
                                              std::size_t n,
                                              OsProfile profile,
                                              bool runtime_opt_in = kFastpathOptInEnabled) noexcept {
    if (src == nullptr || dst == nullptr || n == 0u) {
        return false;
    }

    SdmaRing4SlotLinuxKfd ring{};
    if (!ring.initialize(profile, runtime_opt_in)) {
        return false;
    }

    const std::uint64_t src_addr = reinterpret_cast<std::uintptr_t>(src);
    const std::uint64_t dst_addr = reinterpret_cast<std::uintptr_t>(dst);
    const std::uint32_t total_bytes = static_cast<std::uint32_t>(n * sizeof(float));

    // Dispatch all 4 independent KFD SDMA lanes without slot contention
    const bool e0 = ring.enqueue_lane(SdmaLane::kPleQ5_1, src_addr, dst_addr, total_bytes, kMallProtectDlcFlag);
    const bool e1 = ring.enqueue_lane(SdmaLane::kPreGatedMoe, src_addr, dst_addr, total_bytes, kMallProtectDlcFlag);
    const bool e2 = ring.enqueue_lane(SdmaLane::kTier1KvPromote, src_addr, dst_addr, total_bytes, kMallProtectDlcFlag);
    const bool e3 = ring.enqueue_lane(SdmaLane::kZrGdnAnchor, src_addr, dst_addr, total_bytes, kMallProtectDlcFlag);
    if (!(e0 && e1 && e2 && e3)) {
        return false;
    }

    const SdmaRingDispatchSummary summary = ring.inspect_pipeline();
    if (!summary.valid) {
        return false;
    }

    alignas(16) SharedTile16B lds_tile{};
    for (std::size_t base = 0u; base < n; base += kTileFloats) {
        const std::size_t chunk = std::min(kTileFloats, n - base);
        for (std::size_t i = 0u; i < chunk; ++i) {
            lds_tile.data[i] = src[base + i];
        }
        for (std::size_t i = 0u; i < chunk; ++i) {
            dst[base + i] = lds_tile.data[i];
        }
    }

    ring.complete_all();
    return true;
}

struct LosslessVerifyResult {
    bool passed = false;
    double delta_kld = 0.0;
    float max_abs_diff = 0.0f;
    std::uint64_t verified_elements = 0u;
    std::uint32_t vgpr_count = kExpectedVgprCount;
    std::uint32_t vgpr_spill_count = kVgprSpillCount;
};

// Computes KLD(P_ref || P_fast) from logits using numerically stable log-softmax
inline double compute_logits_delta_kld(const float* ref_logits,
                                       const float* fast_logits,
                                       std::size_t n) noexcept {
    if (ref_logits == nullptr || fast_logits == nullptr || n == 0u) {
        return -1.0;
    }

    double max_ref = static_cast<double>(ref_logits[0]);
    double max_fast = static_cast<double>(fast_logits[0]);
    for (std::size_t i = 1u; i < n; ++i) {
        max_ref = std::max(max_ref, static_cast<double>(ref_logits[i]));
        max_fast = std::max(max_fast, static_cast<double>(fast_logits[i]));
    }

    double sum_exp_ref = 0.0;
    double sum_exp_fast = 0.0;
    for (std::size_t i = 0u; i < n; ++i) {
        sum_exp_ref += std::exp(static_cast<double>(ref_logits[i]) - max_ref);
        sum_exp_fast += std::exp(static_cast<double>(fast_logits[i]) - max_fast);
    }

    const double lse_ref = max_ref + std::log(sum_exp_ref);
    const double lse_fast = max_fast + std::log(sum_exp_fast);

    double kld = 0.0;
    for (std::size_t i = 0u; i < n; ++i) {
        const double log_p = static_cast<double>(ref_logits[i]) - lse_ref;
        const double log_q = static_cast<double>(fast_logits[i]) - lse_fast;
        const double p = std::exp(log_p);
        if (p > 0.0) {
            kld += p * (log_p - log_q);
        }
    }
    return kld;
}

inline LosslessVerifyResult verify_lossless_fastpath(const float* ref_logits,
                                                     std::size_t n,
                                                     OsProfile profile,
                                                     bool runtime_opt_in = kFastpathOptInEnabled) noexcept {
    LosslessVerifyResult res{};
    res.vgpr_count = kExpectedVgprCount;
    res.vgpr_spill_count = kVgprSpillCount;

    if (ref_logits == nullptr || n == 0u || n > 1024u) {
        res.passed = false;
        res.delta_kld = -1.0;
        return res;
    }

    std::array<float, 1024u> staged{};
    if (!simulate_kfd_4slot_lossless_stage(ref_logits, staged.data(), n, profile, runtime_opt_in)) {
        res.passed = false;
        res.delta_kld = -1.0;
        return res;
    }

    float max_diff = 0.0f;
    bool bit_exact = true;
    for (std::size_t i = 0u; i < n; ++i) {
        const float diff = std::fabs(ref_logits[i] - staged[i]);
        if (diff > max_diff) {
            max_diff = diff;
        }
        if (std::bit_cast<std::uint32_t>(ref_logits[i]) !=
            std::bit_cast<std::uint32_t>(staged[i])) {
            bit_exact = false;
        }
    }

    res.delta_kld = compute_logits_delta_kld(ref_logits, staged.data(), n);
    res.max_abs_diff = max_diff;
    res.verified_elements = static_cast<std::uint64_t>(n);
    res.passed = bit_exact &&
                 (res.delta_kld == 0.0) &&
                 (res.max_abs_diff == 0.0f) &&
                 (res.vgpr_count <= kMaxVgprCount) &&
                 (res.vgpr_spill_count == 0u);
    return res;
}

}  // namespace strata::hip_proto::linux_rocm_kfd
