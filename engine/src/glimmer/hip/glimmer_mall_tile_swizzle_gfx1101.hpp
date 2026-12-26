#pragma once
// ============================================================================
// Strata / Glimmer — RDNA3 (gfx1101, RX 7800 XT) 32 MiB Infinity Cache (MALL)
// 2D Tile Swizzle & Persistent WGP Scheduler
//
// Target:    AMD Radeon RX 7800 XT (gfx1101: 60 CUs, 30 WGPs, 32 MiB MALL)
// Namespace: strata::glimmer::mall_swizzle
//
// Design notes:
//   - Pure __host__ __device__ constexpr arithmetic.
//   - Zero LDS, zero VGPR spill (SCR = 0 B), zero external dependencies.
//   - Maps a linear workgroup/tile index `linear_id` in [0, tiles_m * tiles_n)
//     into `group_m`-tall vertical strips so concurrent WGPs across 60 CUs share
//     B-matrix weight tiles in the 32 MiB Infinity Cache (MALL) rather than
//     thrashing L3 across wide row sweeps.
//   - Handles non-divisible tail groups (`tiles_m % group_m != 0`) while
//     preserving an exact bijection with inverse `unswizzle_mall_tile_2d`.
//   - Formally verified in Lean 4: proofs/lean/Rx7800xtMallSwizzle.lean.
// ============================================================================

#include <cstddef>
#include <cstdint>
#include "strata/gfx1101/rdna3_external_kernels_adapt.hpp"

namespace strata::glimmer::mall_swizzle {

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__) || defined(__CUDACC__)
#define GLIMMER_MALL_SWIZZLE_HD __host__ __device__
#else
#define GLIMMER_MALL_SWIZZLE_HD
#endif

// ============================================================================
// 1. Hardware Constants — AMD Radeon RX 7800 XT (gfx1101)
// ============================================================================
inline constexpr uint32_t kGfx1101Cus = 60U;
inline constexpr uint32_t kGfx1101Wgps = 30U;
inline constexpr uint32_t kGfx1101WaveSize = 32U;
inline constexpr uint64_t kGfx1101MallBytes = 32ULL * 1024ULL * 1024ULL;
// Reserve 25% of MALL for activations, descriptors, instruction lines, and
// writeback traffic when sizing concurrent B-matrix weight-tile footprint.
inline constexpr uint64_t kGfx1101MallUsableBytes =
    (kGfx1101MallBytes * 3ULL) / 4ULL;  // 24 MiB

// ============================================================================
// 2. Tile Coordinate Result
// ============================================================================
struct MallTileCoord {
    uint32_t tile_m;
    uint32_t tile_n;

    GLIMMER_MALL_SWIZZLE_HD constexpr bool operator==(
        const MallTileCoord& other) const noexcept {
        return tile_m == other.tile_m && tile_n == other.tile_n;
    }

    GLIMMER_MALL_SWIZZLE_HD constexpr bool operator!=(
        const MallTileCoord& other) const noexcept {
        return !(*this == other);
    }
};

// ============================================================================
// 3. Exact Bijective 2D MALL Strip Swizzle & Inverse
// ============================================================================

/// Maps `linear_id` in [0, tiles_m * tiles_n) to (tile_m, tile_n) grouped in
/// `group_m`-tall vertical strips (column-major within each strip).
///
/// Precondition: tiles_m > 0, tiles_n > 0, group_m > 0,
///               linear_id < tiles_m * tiles_n.
[[nodiscard]] GLIMMER_MALL_SWIZZLE_HD constexpr MallTileCoord
swizzle_mall_tile_2d(uint32_t linear_id,
                     uint32_t tiles_m,
                     uint32_t tiles_n,
                     uint32_t group_m) noexcept {
    if (tiles_m == 0U || tiles_n == 0U || group_m == 0U) {
        return MallTileCoord{0U, 0U};
    }

    const uint64_t num_in_group =
        static_cast<uint64_t>(group_m) * static_cast<uint64_t>(tiles_n);
    uint32_t group_id = 0U;
    uint32_t local_id = 0U;
    if (num_in_group <= 0xFFFFFFFFULL) {
        const uint32_t nig = static_cast<uint32_t>(num_in_group);
        group_id = linear_id / nig;
        local_id = linear_id - group_id * nig;
    } else {
        const uint64_t lid = static_cast<uint64_t>(linear_id);
        group_id = static_cast<uint32_t>(lid / num_in_group);
        local_id = static_cast<uint32_t>(lid - static_cast<uint64_t>(group_id) * num_in_group);
    }
    const uint32_t first_pid_m = group_id * group_m;
    if (first_pid_m >= tiles_m) {
        return MallTileCoord{0U, 0U};
    }
    const uint32_t remaining_m = tiles_m - first_pid_m;
    const uint32_t group_size_m =
        (remaining_m < group_m) ? remaining_m : group_m;
    const uint32_t tile_n = local_id / group_size_m;
    const uint32_t m_in_group = local_id - tile_n * group_size_m;

    return MallTileCoord{
        first_pid_m + m_in_group,
        tile_n,
    };
}

/// Exact inverse of `swizzle_mall_tile_2d`.
///
/// Precondition: tiles_m > 0, tiles_n > 0, group_m > 0,
///               tile_m < tiles_m, tile_n < tiles_n.
[[nodiscard]] GLIMMER_MALL_SWIZZLE_HD constexpr uint32_t
unswizzle_mall_tile_2d(uint32_t tile_m,
                       uint32_t tile_n,
                       uint32_t tiles_m,
                       uint32_t tiles_n,
                       uint32_t group_m) noexcept {
    if (tiles_m == 0U || tiles_n == 0U || group_m == 0U) {
        return 0U;
    }

    const uint32_t group_id = tile_m / group_m;
    const uint32_t first_pid_m = group_id * group_m;
    const uint32_t remaining_m = tiles_m - first_pid_m;
    const uint32_t group_size_m =
        (remaining_m < group_m) ? remaining_m : group_m;
    const uint32_t m_in_group = tile_m % group_m;
    const uint64_t num_in_group =
        static_cast<uint64_t>(group_m) * static_cast<uint64_t>(tiles_n);

    return static_cast<uint32_t>(
        static_cast<uint64_t>(group_id) * num_in_group +
        static_cast<uint64_t>(tile_n) * static_cast<uint64_t>(group_size_m) +
        static_cast<uint64_t>(m_in_group));
}

// ============================================================================
// 4. MALL Group-M Selector & Persistent WGP Helper (gfx1101)
// ============================================================================

/// Recommends `group_m` in {1, 2, 4, 8} tuned for RX 7800 XT (gfx1101)
/// 32 MiB Infinity Cache (MALL) across 60 CUs / 30 WGPs.
///
/// Strategy:
///   - When tiles_m <= 1 or tiles_n <= 1, strip grouping is a no-op -> 1.
///   - Otherwise evaluate candidate strip heights g in {1, 2, 4, 8}:
///     across 60 concurrent workgroups (1 wave/CU baseline, capped by grid),
///     a strip of height g spans approximately ceil(concurrent_wgs / g)
///     distinct B-matrix columns simultaneously.
///   - Pick the smallest g in {1, 2, 4, 8} whose concurrent B-tile footprint
///     fits within `kGfx1101MallUsableBytes` (24 MiB), ensuring g <= tiles_m
///     (falling back to the largest valid candidate <= tiles_m when even g=8
///     exceeds 24 MiB).
[[nodiscard]] GLIMMER_MALL_SWIZZLE_HD constexpr uint32_t
recommend_mall_group_m(uint32_t tiles_m,
                       uint32_t tiles_n,
                       uint64_t tile_bytes_b) noexcept {
    if (tiles_m <= 1U || tiles_n <= 1U) {
        return 1U;
    }

    // Clamp baseline active workgroups to RX 7800 XT CU count (60 CUs / 30 WGPs).
    const uint64_t total_tiles =
        static_cast<uint64_t>(tiles_m) * static_cast<uint64_t>(tiles_n);
    const uint64_t concurrent_wgs =
        (total_tiles < kGfx1101Cus) ? total_tiles : kGfx1101Cus;

    constexpr uint32_t kCandidates[4] = {1U, 2U, 4U, 8U};

    // Fast path when B-tile size is unknown/zero: default to balanced strip.
    if (tile_bytes_b == 0ULL) {
        if (tiles_m >= 4U) {
            return 4U;
        }
        if (tiles_m >= 2U) {
            return 2U;
        }
        return 1U;
    }

    uint32_t best = 1U;
    for (uint32_t i = 0U; i < 4U; ++i) {
        const uint32_t g = kCandidates[i];
        if (g > tiles_m) {
            break;
        }
        best = g;
        const uint64_t est_cols =
            (concurrent_wgs + static_cast<uint64_t>(g) - 1ULL) /
            static_cast<uint64_t>(g);
        const uint64_t capped_cols =
            (est_cols < tiles_n) ? est_cols : static_cast<uint64_t>(tiles_n);
        if (capped_cols <= (kGfx1101MallUsableBytes / tile_bytes_b)) {
            return g;
        }
    }
    return best;
}

/// Persistent WGP grid size helper for gfx1101 (capped at 60 CUs / 30 WGPs
/// depending on whether 1 or 2 workgroups per WGP are desired).
[[nodiscard]] GLIMMER_MALL_SWIZZLE_HD constexpr uint32_t
persistent_grid_size_gfx1101(uint64_t total_tiles,
                             uint32_t wgs_per_wgp = 1U) noexcept {
    const uint64_t max_persistent =
        static_cast<uint64_t>(kGfx1101Wgps) *
        static_cast<uint64_t>((wgs_per_wgp == 0U) ? 1U : wgs_per_wgp);
    return static_cast<uint32_t>(
        (total_tiles < max_persistent) ? total_tiles : max_persistent);
}

/// Stream-K 60-CU partition wrapper with DP-balanced bypass (ROCm/composable_kernel).
[[nodiscard]] GLIMMER_MALL_SWIZZLE_HD constexpr
strata::gfx1101::ext_kernels::StreamK60CuPlan
plan_streamk_dispatch_gfx1101(uint32_t total_tiles, uint32_t wgs_per_cu = 1U) noexcept {
    return strata::gfx1101::ext_kernels::plan_streamk_60cu(total_tiles, wgs_per_cu);
}

/// Bank-staggered 2D LDS row stride guaranteeing (row_bytes + pad) % 128 == 32.
[[nodiscard]] GLIMMER_MALL_SWIZZLE_HD constexpr uint32_t
lds_epilogue_row_stride_bytes(uint32_t row_bytes) noexcept {
    return row_bytes + strata::gfx1101::ext_kernels::lds_shuffle_2d_pad_bytes(row_bytes);
}

#undef GLIMMER_MALL_SWIZZLE_HD

}  // namespace strata::glimmer::mall_swizzle

// Next-Gen RX 7800 XT Track #7 (Q_rows=64 FA2 Prefill + SLC Non-Temporal FFN + FP8 Cuboid)
#if defined(__HIPCC__)
#include "glimmer_pf64_fa2_cuboid_gfx1101.hpp"
#endif
