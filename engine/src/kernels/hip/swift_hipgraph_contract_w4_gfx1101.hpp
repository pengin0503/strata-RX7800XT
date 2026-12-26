// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/swift_hipgraph_contract_w4_gfx1101.hpp
//
// Track 5 (Session 11 Part 18 — 10-Parallel Wave 4):
// Unified HIP-Graph capture-safe workspace slab planner & RDNA3 gfx1101
// occupancy/SCR=0 contract validator for Swift Wave 2-4 opt-in kernels.
//
// Guarded by STRATA_SWIFT_GRAPH_GUARD_W4=0|1 (default 0 / OFF).
//
// Hard invariants (RX 7800 XT / gfx1101 / ROCm 10.2 / Wave32 / 60 CUs):
//   - Zero raw v_dot4_i32_i8 inline ASM.
//   - Zero static float* s_scratch.
//   - Zero hipMalloc during HIP-Graph capture.
//   - SCR = 0 B required for all validated kernels.
//   - 256-byte cacheline/MALL aligned slab regions with pairwise disjointness.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "rdna3_gfx1101_common.hpp"

namespace strata::kernels::swift_hipgraph_w4 {

// ---------------------------------------------------------------------------
// Hardware & contract constants (RX 7800 XT / gfx1101 / Wave32)
// ---------------------------------------------------------------------------
inline constexpr uint32_t    kWaveSize              = static_cast<uint32_t>(strata::rdna3::kGfx1101WaveSize);
inline constexpr uint32_t    kNumCUs                = static_cast<uint32_t>(strata::rdna3::kGfx1101CuCount);
inline constexpr std::size_t kMallAlignBytes        = 256u;
inline constexpr uint32_t    kMaxVgprPerThread      = 256u;
inline constexpr uint32_t    kVgprTier4Waves        = 128u;
inline constexpr uint32_t    kVgprTier3Waves        = 176u;
inline constexpr uint32_t    kMaxLdsBytesTwoWgPerCU = 32768u;
inline constexpr uint32_t    kMaxLdsBytesPerCU      = 65536u;
inline constexpr uint32_t    kRequiredScratchBytes  = static_cast<uint32_t>(strata::rdna3::kGfx1101ScratchBytes);

static_assert(kWaveSize == 32u, "gfx1101 Wave32 required");
static_assert(kNumCUs == 60u, "RX 7800 XT has 60 CUs");
static_assert(kMallAlignBytes == 256u, "MALL/cacheline alignment must be 256 B");
static_assert(kRequiredScratchBytes == 0u, "SCR must be 0 B");

// ---------------------------------------------------------------------------
// Opt-in runtime env flag: STRATA_SWIFT_GRAPH_GUARD_W4=0|1 (default 0 / OFF)
// ---------------------------------------------------------------------------
[[nodiscard]] inline bool env_enabled_value(const char* v) noexcept {
    return (v != nullptr && v[0] == '1' && v[1] == '\0');
}

[[nodiscard]] inline bool swift_graph_guard_w4_enabled() noexcept {
    static const bool cached = env_enabled_value(std::getenv("STRATA_SWIFT_GRAPH_GUARD_W4"));
    return cached;
}

// ---------------------------------------------------------------------------
// Overflow-safe alignment helpers
// ---------------------------------------------------------------------------
[[nodiscard]] constexpr bool is_power_of_two(std::size_t x) noexcept {
    return x != 0u && (x & (x - 1u)) == 0u;
}

[[nodiscard]] constexpr bool align_up_checked(std::size_t value,
                                              std::size_t align,
                                              std::size_t& out) noexcept {
    if (!is_power_of_two(align)) {
        return false;
    }
    const std::size_t mask = align - 1u;
    if (value > (static_cast<std::size_t>(-1) - mask)) {
        return false;
    }
    out = (value + mask) & ~mask;
    return true;
}

// ---------------------------------------------------------------------------
// Part A: SwiftGraphSlabPlanner
//
// Deterministic pre-capture single-slab workspace planner:
//   - All offsets aligned to >= kMallAlignBytes (256 B) and power-of-two.
//   - Pairwise disjointness check across all reserved regions.
//   - Exact total aligned slab size.
//   - Zero dynamic allocation, zero global/static scratch pointers.
//   - Explicit capture-mode assertion guard rejecting reserve/finalize
//     while HIP-Graph capture is active.
// ---------------------------------------------------------------------------
enum class SlabStatus : uint8_t {
    kOk = 0,
    kInvalidAlignment,
    kZeroSize,
    kCapacityExceeded,
    kOverflow,
    kCaptureActive,
    kNotFinalized,
    kAlreadyFinalized,
    kInvalidRegion,
    kOverlapDetected,
    kNullBasePointer,
    kSlabTooSmall,
    kMisalignedBasePointer,
};

[[nodiscard]] constexpr const char* slab_status_name(SlabStatus s) noexcept {
    switch (s) {
        case SlabStatus::kOk:                    return "kOk";
        case SlabStatus::kInvalidAlignment:      return "kInvalidAlignment";
        case SlabStatus::kZeroSize:              return "kZeroSize";
        case SlabStatus::kCapacityExceeded:      return "kCapacityExceeded";
        case SlabStatus::kOverflow:              return "kOverflow";
        case SlabStatus::kCaptureActive:         return "kCaptureActive";
        case SlabStatus::kNotFinalized:          return "kNotFinalized";
        case SlabStatus::kAlreadyFinalized:      return "kAlreadyFinalized";
        case SlabStatus::kInvalidRegion:         return "kInvalidRegion";
        case SlabStatus::kOverlapDetected:       return "kOverlapDetected";
        case SlabStatus::kNullBasePointer:       return "kNullBasePointer";
        case SlabStatus::kSlabTooSmall:          return "kSlabTooSmall";
        case SlabStatus::kMisalignedBasePointer: return "kMisalignedBasePointer";
    }
    return "kUnknown";
}

struct SlabRegion {
    const char* name            = nullptr;
    std::size_t requested_bytes = 0u;
    std::size_t size_bytes      = 0u;
    std::size_t offset          = 0u;
    std::size_t alignment       = kMallAlignBytes;
};

template <std::size_t MaxRegions = 64u>
class SwiftGraphSlabPlanner {
    static_assert(MaxRegions > 0u, "MaxRegions must be positive");

public:
    constexpr SwiftGraphSlabPlanner() noexcept = default;

    // RAII guard for HIP-Graph capture scopes. While active, reserve() and
    // finalize() fail with SlabStatus::kCaptureActive.
    class ScopedCaptureGuard {
    public:
        explicit ScopedCaptureGuard(SwiftGraphSlabPlanner& planner) noexcept
            : planner_(planner), prev_(planner.is_capture_active()) {
            planner_.set_capture_active(true);
        }
        ~ScopedCaptureGuard() noexcept {
            planner_.set_capture_active(prev_);
        }
        ScopedCaptureGuard(const ScopedCaptureGuard&) = delete;
        ScopedCaptureGuard& operator=(const ScopedCaptureGuard&) = delete;
    private:
        SwiftGraphSlabPlanner& planner_;
        bool prev_;
    };

    constexpr void reset() noexcept {
        regions_        = {};
        count_          = 0u;
        cursor_         = 0u;
        total_bytes_    = 0u;
        finalized_      = false;
        capture_active_ = false;
    }

    constexpr void set_capture_active(bool active) noexcept {
        capture_active_ = active;
    }

    [[nodiscard]] constexpr bool is_capture_active() const noexcept {
        return capture_active_;
    }

    [[nodiscard]] constexpr bool is_finalized() const noexcept {
        return finalized_;
    }

    [[nodiscard]] constexpr std::size_t region_count() const noexcept {
        return count_;
    }

    [[nodiscard]] constexpr std::size_t total_bytes() const noexcept {
        return finalized_ ? total_bytes_ : cursor_;
    }

    [[nodiscard]] constexpr SlabStatus reserve(const char* name,
                                               std::size_t bytes,
                                               std::size_t alignment = kMallAlignBytes,
                                               std::size_t* out_offset = nullptr,
                                               std::size_t* out_index = nullptr) noexcept {
        if (capture_active_) {
            return SlabStatus::kCaptureActive;
        }
        if (finalized_) {
            return SlabStatus::kAlreadyFinalized;
        }
        if (count_ >= MaxRegions) {
            return SlabStatus::kCapacityExceeded;
        }
        if (bytes == 0u) {
            return SlabStatus::kZeroSize;
        }
        if (!is_power_of_two(alignment) || alignment < kMallAlignBytes) {
            return SlabStatus::kInvalidAlignment;
        }

        std::size_t aligned_offset = 0u;
        if (!align_up_checked(cursor_, alignment, aligned_offset)) {
            return SlabStatus::kOverflow;
        }

        std::size_t end_offset = 0u;
        if (bytes > (static_cast<std::size_t>(-1) - aligned_offset)) {
            return SlabStatus::kOverflow;
        }
        end_offset = aligned_offset + bytes;

        const std::size_t idx = count_;
        regions_[idx].name            = name;
        regions_[idx].requested_bytes = bytes;
        regions_[idx].size_bytes      = bytes;
        regions_[idx].offset          = aligned_offset;
        regions_[idx].alignment       = alignment;

        ++count_;
        cursor_ = end_offset;

        if (out_offset != nullptr) {
            *out_offset = aligned_offset;
        }
        if (out_index != nullptr) {
            *out_index = idx;
        }
        return SlabStatus::kOk;
    }

    [[nodiscard]] constexpr SlabStatus finalize(std::size_t* out_total_bytes = nullptr) noexcept {
        if (capture_active_) {
            return SlabStatus::kCaptureActive;
        }
        if (finalized_) {
            return SlabStatus::kAlreadyFinalized;
        }

        std::size_t aligned_total = 0u;
        if (!align_up_checked(cursor_, kMallAlignBytes, aligned_total)) {
            return SlabStatus::kOverflow;
        }

        total_bytes_ = aligned_total;
        if (!verify_disjoint_and_aligned()) {
            total_bytes_ = 0u;
            return SlabStatus::kOverlapDetected;
        }

        finalized_ = true;
        if (out_total_bytes != nullptr) {
            *out_total_bytes = total_bytes_;
        }
        return SlabStatus::kOk;
    }

    [[nodiscard]] constexpr bool verify_disjoint_and_aligned() const noexcept {
        const std::size_t limit = (total_bytes_ > 0u) ? total_bytes_ : cursor_;
        for (std::size_t i = 0u; i < count_; ++i) {
            const SlabRegion& a = regions_[i];
            if (a.size_bytes == 0u) {
                return false;
            }
            if (!is_power_of_two(a.alignment) || a.alignment < kMallAlignBytes) {
                return false;
            }
            if ((a.offset % kMallAlignBytes) != 0u || (a.offset % a.alignment) != 0u) {
                return false;
            }
            if (a.size_bytes > (static_cast<std::size_t>(-1) - a.offset)) {
                return false;
            }
            const std::size_t a_end = a.offset + a.size_bytes;
            if (a_end > limit) {
                return false;
            }

            for (std::size_t j = i + 1u; j < count_; ++j) {
                const SlabRegion& b = regions_[j];
                if (b.size_bytes > (static_cast<std::size_t>(-1) - b.offset)) {
                    return false;
                }
                const std::size_t b_end = b.offset + b.size_bytes;
                const bool disjoint = (a_end <= b.offset) || (b_end <= a.offset);
                if (!disjoint) {
                    return false;
                }
            }
        }
        return true;
    }

    [[nodiscard]] constexpr const SlabRegion* region_at(std::size_t idx) const noexcept {
        return (idx < count_) ? &regions_[idx] : nullptr;
    }

    [[nodiscard]] inline const SlabRegion* find_region(const char* name) const noexcept {
        if (name == nullptr) {
            return nullptr;
        }
        for (std::size_t i = 0u; i < count_; ++i) {
            if (regions_[i].name != nullptr && std::strcmp(regions_[i].name, name) == 0) {
                return &regions_[i];
            }
        }
        return nullptr;
    }

    [[nodiscard]] inline SlabStatus validate_slab(const void* base_ptr,
                                                  std::size_t slab_bytes) const noexcept {
        if (!finalized_) {
            return SlabStatus::kNotFinalized;
        }
        if (base_ptr == nullptr) {
            return SlabStatus::kNullBasePointer;
        }
        const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(base_ptr);
        if ((addr % kMallAlignBytes) != 0u) {
            return SlabStatus::kMisalignedBasePointer;
        }
        if (slab_bytes < total_bytes_) {
            return SlabStatus::kSlabTooSmall;
        }
        return SlabStatus::kOk;
    }

    // Pure pointer arithmetic lookup (capture-safe, zero allocations).
    [[nodiscard]] inline void* resolve_ptr(void* base_ptr, std::size_t region_idx) const noexcept {
        if (!finalized_ || base_ptr == nullptr || region_idx >= count_) {
            return nullptr;
        }
        return static_cast<std::byte*>(base_ptr) + regions_[region_idx].offset;
    }

    [[nodiscard]] inline const void* resolve_ptr(const void* base_ptr,
                                                 std::size_t region_idx) const noexcept {
        if (!finalized_ || base_ptr == nullptr || region_idx >= count_) {
            return nullptr;
        }
        return static_cast<const std::byte*>(base_ptr) + regions_[region_idx].offset;
    }

    template <typename T>
    [[nodiscard]] inline T* resolve_as(void* base_ptr, std::size_t region_idx) const noexcept {
        if (!finalized_ || base_ptr == nullptr || region_idx >= count_) {
            return nullptr;
        }
        const SlabRegion& r = regions_[region_idx];
        if (sizeof(T) > r.size_bytes || alignof(T) > r.alignment) {
            return nullptr;
        }
        return reinterpret_cast<T*>(static_cast<std::byte*>(base_ptr) + r.offset);
    }

private:
    std::array<SlabRegion, MaxRegions> regions_{};
    std::size_t count_          = 0u;
    std::size_t cursor_         = 0u;
    std::size_t total_bytes_    = 0u;
    bool        finalized_      = false;
    bool        capture_active_ = false;
};

// ---------------------------------------------------------------------------
// Part B: Gfx1101KernelContract
//
// Constexpr / runtime validator enforcing RX 7800 XT (gfx1101, Wave32) rules:
//   - Wave32 block geometry: block_x > 0 && (block_x % 32 == 0)
//   - Zero scratch spill:    scratch_bytes == 0
//   - VGPR -> waves/SIMD:    <=128 -> 4 (4+ tier), <=176 -> 3, <=256 -> 2, >256 -> invalid
//   - LDS  -> WG/CU:         <=32768 B -> 2 WG/CU, <=65536 B -> 1 WG/CU, >65536 -> invalid
//   - Optional minimum floors (min_waves_per_simd, min_wgs_per_cu, min_waves_per_row)
//     to reject regressions like 1-wave/row BF16 MMVF or VGPR=256/SCR>0.
// ---------------------------------------------------------------------------
enum class ContractStatus : uint8_t {
    kOk = 0,
    kInvalidBlockX,
    kScratchSpill,
    kVgprExceeded,
    kLdsExceeded,
    kMinWavesPerSimdViolation,
    kMinWgsPerCuViolation,
    kInsufficientWavesPerRow,
};

[[nodiscard]] constexpr const char* contract_status_name(ContractStatus s) noexcept {
    switch (s) {
        case ContractStatus::kOk:                       return "kOk";
        case ContractStatus::kInvalidBlockX:            return "kInvalidBlockX";
        case ContractStatus::kScratchSpill:             return "kScratchSpill";
        case ContractStatus::kVgprExceeded:             return "kVgprExceeded";
        case ContractStatus::kLdsExceeded:              return "kLdsExceeded";
        case ContractStatus::kMinWavesPerSimdViolation: return "kMinWavesPerSimdViolation";
        case ContractStatus::kMinWgsPerCuViolation:     return "kMinWgsPerCuViolation";
        case ContractStatus::kInsufficientWavesPerRow:  return "kInsufficientWavesPerRow";
    }
    return "kUnknown";
}

struct Gfx1101KernelSpec {
    const char* name               = "";
    uint32_t    block_x            = 0u;
    uint32_t    vgpr_count         = 0u;
    uint32_t    lds_bytes          = 0u;
    uint32_t    scratch_bytes      = 0u;
    uint32_t    waves_per_row      = 0u; // optional (0 = unspecified)
    uint32_t    min_waves_per_simd = 0u; // optional floor (0 = unconstrained)
    uint32_t    min_wgs_per_cu     = 0u; // optional floor (0 = unconstrained)
    uint32_t    min_waves_per_row  = 0u; // optional floor (0 = unconstrained)
};

struct Gfx1101ContractReport {
    ContractStatus status              = ContractStatus::kOk;
    uint32_t       waves_per_wg        = 0u;
    uint32_t       vgpr_waves_per_simd = 0u;
    uint32_t       lds_wgs_per_cu      = 0u;

    [[nodiscard]] constexpr bool ok() const noexcept {
        return status == ContractStatus::kOk;
    }
};

struct Gfx1101KernelContract {
    // Returns waves/SIMD occupancy tier for gfx1101 (4 represents 4+ waves/SIMD).
    [[nodiscard]] static constexpr uint32_t vgpr_to_waves_per_simd(uint32_t vgpr_count) noexcept {
        if (vgpr_count == 0u || vgpr_count > kMaxVgprPerThread) {
            return 0u;
        }
        if (vgpr_count <= kVgprTier4Waves) {
            return 4u;
        }
        if (vgpr_count <= kVgprTier3Waves) {
            return 3u;
        }
        return 2u;
    }

    // Returns WG/CU residency tier limited by LDS per CU on gfx1101.
    [[nodiscard]] static constexpr uint32_t lds_to_wgs_per_cu(uint32_t lds_bytes) noexcept {
        if (lds_bytes > kMaxLdsBytesPerCU) {
            return 0u;
        }
        if (lds_bytes <= kMaxLdsBytesTwoWgPerCU) {
            return 2u;
        }
        return 1u;
    }

    [[nodiscard]] static constexpr Gfx1101ContractReport validate(
        const Gfx1101KernelSpec& spec) noexcept {
        Gfx1101ContractReport report{};

        if (spec.block_x == 0u || (spec.block_x % kWaveSize) != 0u) {
            report.status = ContractStatus::kInvalidBlockX;
            return report;
        }
        report.waves_per_wg = spec.block_x / kWaveSize;

        if (spec.scratch_bytes != kRequiredScratchBytes) {
            report.status = ContractStatus::kScratchSpill;
            return report;
        }

        report.vgpr_waves_per_simd = vgpr_to_waves_per_simd(spec.vgpr_count);
        if (report.vgpr_waves_per_simd == 0u) {
            report.status = ContractStatus::kVgprExceeded;
            return report;
        }

        report.lds_wgs_per_cu = lds_to_wgs_per_cu(spec.lds_bytes);
        if (report.lds_wgs_per_cu == 0u) {
            report.status = ContractStatus::kLdsExceeded;
            return report;
        }

        if (spec.min_waves_per_simd > 0u &&
            report.vgpr_waves_per_simd < spec.min_waves_per_simd) {
            report.status = ContractStatus::kMinWavesPerSimdViolation;
            return report;
        }

        if (spec.min_wgs_per_cu > 0u &&
            report.lds_wgs_per_cu < spec.min_wgs_per_cu) {
            report.status = ContractStatus::kMinWgsPerCuViolation;
            return report;
        }

        if (spec.min_waves_per_row > 0u &&
            spec.waves_per_row < spec.min_waves_per_row) {
            report.status = ContractStatus::kInsufficientWavesPerRow;
            return report;
        }

        report.status = ContractStatus::kOk;
        return report;
    }

    [[nodiscard]] static constexpr bool is_valid(const Gfx1101KernelSpec& spec) noexcept {
        return validate(spec).ok();
    }
};

} // namespace strata::kernels::swift_hipgraph_w4
