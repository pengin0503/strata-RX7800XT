// engine/tests/infinity_cache_tiling_planner_test.cpp
//
// Standalone C++20 unit tests for Pack 21 Lane 4:
// AMD 64 MiB Infinity Cache (MALL) Residency & Swizzled Workgroup Tiler.

#include "strata/core/infinity_cache_tiling_planner.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_tests_passed = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        std::exit(1);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

bool approx_eq(double a, double b, double eps = 1e-6) {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= eps;
}

void test_profiles_and_alignment() {
    using namespace strata::core;

    constexpr auto rx = MallCacheProfile::rx7800xt_mall_64mb();
    CHECK(rx.is_valid());
    CHECK(rx.arch == MallGpuArch::Rx7800XtGfx1101);
    CHECK(rx.l2_capacity_bytes == (64ULL << 20));
    CHECK(rx.safe_pin_budget_bytes == (52ULL << 20));
    CHECK(rx.cache_line_bytes == 128u);
    CHECK(approx_eq(rx.vram_to_mall_latency_ratio, 1.6));
    CHECK(approx_eq(rx.pcie_to_mall_latency_ratio, 7.3));
    CHECK(approx_eq(rx.pcie_to_vram_latency_ratio, 4.6));

    constexpr auto rtx = MallCacheProfile::rtx3060_l2_3mb();
    CHECK(rtx.is_valid());
    CHECK(rtx.arch == MallGpuArch::Rtx3060Sm86);
    CHECK(rtx.l2_capacity_bytes == (3ULL << 20));
    // Unified with sota_common::kRtx3060L2SafePinBytes (2457 KiB)
    CHECK(rtx.safe_pin_budget_bytes == strata::core::sota_common::kRtx3060L2SafePinBytes);
    CHECK(rtx.cache_line_bytes == 128u);

    CHECK(rx.align_to_cache_line(0ULL) == 0ULL);
    CHECK(rx.align_to_cache_line(1ULL) == 128ULL);
    CHECK(rx.align_to_cache_line(128ULL) == 128ULL);
    CHECK(rx.align_to_cache_line(129ULL) == 256ULL);

    // Overflow-safe alignment near UINT64_MAX
    const std::uint64_t near_max = std::numeric_limits<std::uint64_t>::max() - 10ULL;
    const std::uint64_t aligned_max = rx.align_to_cache_line(near_max);
    CHECK(aligned_max >= near_max);
    CHECK(aligned_max == std::numeric_limits<std::uint64_t>::max());

    ++g_tests_passed;
}

void verify_bijection(std::uint32_t grid_m,
                      std::uint32_t grid_n,
                      std::uint32_t group_m,
                      strata::core::TileSwizzleMode mode) {
    using namespace strata::core;
    const std::uint64_t total =
        static_cast<std::uint64_t>(grid_m) * static_cast<std::uint64_t>(grid_n);
    std::vector<std::uint8_t> visited(static_cast<std::size_t>(total), 0u);

    for (std::uint64_t id = 0ULL; id < total; ++id) {
        const auto c = swizzle_workgroup_tile(id, grid_m, grid_n, group_m, mode);
        CHECK(c.valid);
        CHECK(c.tile_m < grid_m);
        CHECK(c.tile_n < grid_n);
        const std::size_t flat =
            static_cast<std::size_t>(c.tile_m) * static_cast<std::size_t>(grid_n) +
            static_cast<std::size_t>(c.tile_n);
        CHECK(visited[flat] == 0u);
        visited[flat] = 1u;
    }

    for (std::uint8_t v : visited) {
        CHECK(v == 1u);
    }

    // Out-of-bounds linear ID must return valid == false
    const auto oob = swizzle_workgroup_tile(total, grid_m, grid_n, group_m, mode);
    CHECK(!oob.valid);
}

void test_bijective_swizzle_non_square_grids() {
    using namespace strata::core;

    const std::pair<std::uint32_t, std::uint32_t> grids[] = {
        {1u, 1u},   {1u, 19u},  {19u, 1u},  {13u, 7u},  {7u, 13u},
        {17u, 11u}, {16u, 16u}, {25u, 9u},  {8u, 2u},   {3u, 14u},
    };
    const std::uint32_t groups[] = {0u, 1u, 3u, 4u, 8u, 32u};
    const TileSwizzleMode modes[] = {
        TileSwizzleMode::GroupedMRaster,
        TileSwizzleMode::GroupedMSerpentine,
        TileSwizzleMode::MortonZOrder,
        TileSwizzleMode::RowMajor,
    };

    for (const auto& [gm, gn] : grids) {
        for (const auto g : groups) {
            for (const auto mode : modes) {
                verify_bijection(gm, gn, g, mode);
            }
        }
    }

    // Verify exact classical 4x4 Morton Z-order prefix
    const WorkgroupTileCoord expected_morton_4x4[8] = {
        {0u, 0u, true}, {0u, 1u, true}, {1u, 0u, true}, {1u, 1u, true},
        {0u, 2u, true}, {0u, 3u, true}, {1u, 2u, true}, {1u, 3u, true},
    };
    for (std::uint64_t i = 0ULL; i < 8ULL; ++i) {
        const auto c = swizzle_workgroup_tile(i, 4u, 4u, 4u, TileSwizzleMode::MortonZOrder);
        CHECK(c == expected_morton_4x4[i]);
    }

    ++g_tests_passed;
}

void test_improved_l2_locality_vs_row_major() {
    using namespace strata::core;

    // Square 32x32 grid with 16-workgroup concurrency window
    const auto row_32 = measure_tile_locality(32u, 32u, 8u, TileSwizzleMode::RowMajor, 16u);
    const auto grp_32 = measure_tile_locality(32u, 32u, 4u, TileSwizzleMode::GroupedMRaster, 16u);
    const auto srp_32 =
        measure_tile_locality(32u, 32u, 4u, TileSwizzleMode::GroupedMSerpentine, 16u);
    const auto z_32 = measure_tile_locality(32u, 32u, 4u, TileSwizzleMode::MortonZOrder, 16u);

    CHECK(row_32.valid && grp_32.valid && srp_32.valid && z_32.valid);
    // All swizzle modes must touch strictly fewer distinct A+B tiles per window than RowMajor
    CHECK(grp_32.mean_unique_ab_tiles_in_window < row_32.mean_unique_ab_tiles_in_window);
    CHECK(srp_32.mean_unique_ab_tiles_in_window < row_32.mean_unique_ab_tiles_in_window);
    CHECK(z_32.mean_unique_ab_tiles_in_window < row_32.mean_unique_ab_tiles_in_window);

    // And strictly higher A/B reuse factor vs unswizzled RowMajor
    CHECK(grp_32.estimated_ab_reuse_factor > row_32.estimated_ab_reuse_factor * 1.8);
    CHECK(srp_32.estimated_ab_reuse_factor > row_32.estimated_ab_reuse_factor * 1.8);
    CHECK(z_32.estimated_ab_reuse_factor > row_32.estimated_ab_reuse_factor * 1.5);

    // Serpentine avoids wrap-around jumps across N between M-groups, lowering Manhattan step vs Raster
    CHECK(srp_32.mean_manhattan_step < grp_32.mean_manhattan_step);

    // Non-square 37x29 grid with 24-workgroup concurrency window
    const auto row_ns = measure_tile_locality(37u, 29u, 8u, TileSwizzleMode::RowMajor, 24u);
    const auto grp_ns = measure_tile_locality(37u, 29u, 6u, TileSwizzleMode::GroupedMRaster, 24u);
    const auto z_ns = measure_tile_locality(37u, 29u, 6u, TileSwizzleMode::MortonZOrder, 24u);
    CHECK(grp_ns.mean_unique_ab_tiles_in_window < row_ns.mean_unique_ab_tiles_in_window);
    CHECK(z_ns.mean_unique_ab_tiles_in_window < row_ns.mean_unique_ab_tiles_in_window);
    CHECK(grp_ns.estimated_ab_reuse_factor > row_ns.estimated_ab_reuse_factor);
    CHECK(z_ns.estimated_ab_reuse_factor > row_ns.estimated_ab_reuse_factor);

    ++g_tests_passed;
}

void test_rx7800xt_mall_vs_rtx3060_l2_residency() {
    using namespace strata::core;

    // 40 MiB working set: 32 MiB weights + 6 MiB KV slice + 2 MiB activations
    const std::uint64_t w_40 = 32ULL << 20;
    const std::uint64_t kv_40 = 6ULL << 20;
    const std::uint64_t act_40 = 2ULL << 20;

    // RX 7800 XT (52 MiB safe pin budget): fits completely without slicing
    const auto rx_plan = plan_mall_residency(w_40, kv_40, act_40, MallGpuArch::Rx7800XtGfx1101);
    CHECK(rx_plan.tier == MallResidencyTier::FullyMallResident);
    CHECK(rx_plan.fits_safe_pin_budget);
    CHECK(rx_plan.fits_raw_l2_capacity);
    CHECK(!rx_plan.requires_slicing);
    CHECK(rx_plan.k_split == 1u);
    CHECK(rx_plan.n_chunk == 1u);
    CHECK(rx_plan.slice_working_set_bytes == (40ULL << 20));
    CHECK(rx_plan.estimated_mall_hit_rate > 0.85);
    CHECK(rx_plan.estimated_bw_amplification > 2.5);
    CHECK(rx_plan.effective_latency_multiplier < 1.15);

    // RTX 3060 (3 MiB L2, 2.4 MiB safe pin budget): auto-slices into MALL/L2-fitting micro-tiles
    const auto rtx_plan = plan_mall_residency(w_40, kv_40, act_40, MallGpuArch::Rtx3060Sm86);
    CHECK(rtx_plan.tier == MallResidencyTier::SlicedVramStreaming);
    CHECK(!rtx_plan.fits_safe_pin_budget);
    CHECK(!rtx_plan.fits_raw_l2_capacity);
    CHECK(rtx_plan.requires_slicing);
    CHECK(static_cast<std::uint64_t>(rtx_plan.k_split) * rtx_plan.n_chunk >= 17ULL);
    CHECK(rtx_plan.slice_working_set_bytes <= rtx_plan.safe_pin_budget_bytes);
    CHECK(rtx_plan.estimated_mall_hit_rate < rx_plan.estimated_mall_hit_rate);
    CHECK(rtx_plan.estimated_bw_amplification < rx_plan.estimated_bw_amplification);

    // 58 MiB on RX 7800 XT: fits raw 64 MiB MALL but exceeds 52 MiB safe pin budget -> SoftMallPressure
    const auto rx_soft =
        plan_mall_residency(50ULL << 20, 6ULL << 20, 2ULL << 20, MallGpuArch::Rx7800XtGfx1101);
    CHECK(rx_soft.tier == MallResidencyTier::SoftMallPressure);
    CHECK(!rx_soft.fits_safe_pin_budget);
    CHECK(rx_soft.fits_raw_l2_capacity);
    CHECK(rx_soft.requires_slicing);
    CHECK(rx_soft.k_split == 1u);
    CHECK(rx_soft.n_chunk == 2u);
    CHECK(rx_soft.slice_working_set_bytes <= rx_soft.safe_pin_budget_bytes);

    // 200 MiB on RX 7800 XT: oversized -> 2D slicing (k_split * n_chunk >= 4)
    const auto rx_big =
        plan_mall_residency(180ULL << 20, 16ULL << 20, 4ULL << 20, MallGpuArch::Rx7800XtGfx1101);
    CHECK(rx_big.tier == MallResidencyTier::SlicedVramStreaming);
    CHECK(rx_big.requires_slicing);
    CHECK(static_cast<std::uint64_t>(rx_big.k_split) * rx_big.n_chunk >= 4ULL);
    CHECK(rx_big.slice_working_set_bytes <= rx_big.safe_pin_budget_bytes);

    ++g_tests_passed;
}

void test_pcie_latency_penalty_modeling() {
    using namespace strata::core;

    const auto rx = MallCacheProfile::rx7800xt_mall_64mb();

    // Pure tier latency multipliers
    CHECK(approx_eq(estimate_memory_latency_multiplier(1.0, 0.0, 0.0, rx), 1.0));
    CHECK(approx_eq(estimate_memory_latency_multiplier(0.0, 1.0, 0.0, rx), 1.6));
    CHECK(approx_eq(estimate_memory_latency_multiplier(0.0, 0.0, 1.0, rx), 7.3));

    // Mixed 50% MALL, 25% VRAM, 25% PCIe -> 0.5*1.0 + 0.25*1.6 + 0.25*7.3 = 2.725
    CHECK(approx_eq(estimate_memory_latency_multiplier(0.5, 0.25, 0.25, rx), 2.725));

    // Residency plan with 0% vs 50% vs 100% PCIe spill
    const std::uint64_t total_w = 32ULL << 20;
    const auto no_spill = plan_mall_residency(total_w, 0ULL, 0ULL, rx, 0ULL);
    const auto half_spill = plan_mall_residency(total_w, 0ULL, 0ULL, rx, 16ULL << 20);
    const auto full_spill = plan_mall_residency(total_w, 0ULL, 0ULL, rx, total_w);

    CHECK(no_spill.tier == MallResidencyTier::FullyMallResident);
    CHECK(approx_eq(no_spill.pcie_penalty_factor, 1.0));

    CHECK(half_spill.tier == MallResidencyTier::PcieSpillPenalty);
    CHECK(half_spill.effective_latency_multiplier > no_spill.effective_latency_multiplier * 3.0);
    CHECK(half_spill.pcie_penalty_factor > 3.0);
    CHECK(half_spill.estimated_bw_amplification < no_spill.estimated_bw_amplification);

    CHECK(full_spill.tier == MallResidencyTier::PcieSpillPenalty);
    CHECK(approx_eq(full_spill.effective_latency_multiplier, 7.3));
    CHECK(full_spill.estimated_mall_hit_rate == 0.0);
    CHECK(full_spill.estimated_bw_amplification < 0.25);

    ++g_tests_passed;
}

void test_overflow_zero_dim_and_nan_safety() {
    using namespace strata::core;

    // Zero-dim and extreme linear IDs
    CHECK(!swizzle_workgroup_tile(0ULL, 0u, 8u, 4u).valid);
    CHECK(!swizzle_workgroup_tile(0ULL, 8u, 0u, 4u).valid);
    CHECK(!swizzle_workgroup_tile(0ULL, 0u, 0u, 0u).valid);
    CHECK(!swizzle_workgroup_tile(std::numeric_limits<std::uint64_t>::max(), 16u, 16u, 4u).valid);

    const auto empty_loc = measure_tile_locality(0u, 16u, 4u, TileSwizzleMode::GroupedMRaster);
    CHECK(!empty_loc.valid);

    // Zero working set
    const auto zero_plan = plan_mall_residency(0ULL, 0ULL, 0ULL, MallGpuArch::Rx7800XtGfx1101);
    CHECK(zero_plan.tier == MallResidencyTier::InvalidInput);

    // Overflowing uint64_t inputs must saturate without UB or zero-wrap
    const std::uint64_t huge = std::numeric_limits<std::uint64_t>::max() - 256ULL;
    const auto huge_plan = plan_mall_residency(huge, huge, huge, MallGpuArch::Rx7800XtGfx1101);
    CHECK(huge_plan.tier == MallResidencyTier::SlicedVramStreaming);
    CHECK(huge_plan.total_working_set_bytes == std::numeric_limits<std::uint64_t>::max());
    CHECK(huge_plan.k_split >= 1u && huge_plan.n_chunk >= 1u);
    CHECK(std::isfinite(huge_plan.estimated_mall_hit_rate));
    CHECK(std::isfinite(huge_plan.estimated_bw_amplification));
    CHECK(std::isfinite(huge_plan.effective_latency_multiplier));

    // NaN / Inf / negative latency rate inputs
    const auto rx = MallCacheProfile::rx7800xt_mall_64mb();
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    const double inf_v = std::numeric_limits<double>::infinity();
    const double lat_nan = estimate_memory_latency_multiplier(nan_v, inf_v, -5.0, rx);
    CHECK(std::isfinite(lat_nan));
    CHECK(approx_eq(lat_nan, rx.vram_to_mall_latency_ratio));

    const double lat_mixed = estimate_memory_latency_multiplier(nan_v, 0.0, 1.0, rx);
    CHECK(approx_eq(lat_mixed, rx.pcie_to_mall_latency_ratio));

    // Invalid custom profile
    MallCacheProfile bad = MallCacheProfile::rx7800xt_mall_64mb();
    bad.safe_pin_budget_bytes = bad.l2_capacity_bytes + 1ULL;
    CHECK(!bad.is_valid());
    const auto bad_plan = plan_mall_residency(1024ULL, 0ULL, 0ULL, bad);
    CHECK(bad_plan.tier == MallResidencyTier::InvalidInput);

    ++g_tests_passed;
}

void test_dynamic_env_toggle() {
    using namespace strata::core;

    // Default OFF when unset
    set_env_var(kEnvInfinityCacheTiler, nullptr);
    CHECK(!infinity_cache_tiler_enabled());

    // Non-"1" values remain OFF
    set_env_var(kEnvInfinityCacheTiler, "0");
    CHECK(!infinity_cache_tiler_enabled());
    set_env_var(kEnvInfinityCacheTiler, "true");
    CHECK(!infinity_cache_tiler_enabled());

    // Exact "1" turns ON dynamically (proves no static caching)
    set_env_var(kEnvInfinityCacheTiler, "1");
    CHECK(infinity_cache_tiler_enabled());

    // Planner wrapper respects dynamic toggle: RowMajor when OFF, GroupedMRaster when ON
    const auto planner = InfinityCacheTilingPlanner::for_arch(MallGpuArch::Rx7800XtGfx1101);
    const auto swizzled_id1 = planner.map_workgroup(1ULL, 16u, 16u, 8u);
    CHECK(swizzled_id1.tile_m == 1u && swizzled_id1.tile_n == 0u);  // Grouped-M moves along M first

    set_env_var(kEnvInfinityCacheTiler, "0");
    CHECK(!infinity_cache_tiler_enabled());
    const auto rowmajor_id1 = planner.map_workgroup(1ULL, 16u, 16u, 8u);
    CHECK(rowmajor_id1.tile_m == 0u && rowmajor_id1.tile_n == 1u);  // RowMajor moves along N first

    set_env_var(kEnvInfinityCacheTiler, "1");
    CHECK(infinity_cache_tiler_enabled());

    // Clean up env var
    set_env_var(kEnvInfinityCacheTiler, nullptr);
    CHECK(!infinity_cache_tiler_enabled());

    ++g_tests_passed;
}

void test_adversarial_regressions() {
    using namespace strata::core;

    // 1. isqrt_u32(UINT32_MAX) must not overflow x+1u to 0 and divide by zero.
    constexpr std::uint32_t max_u32 = std::numeric_limits<std::uint32_t>::max();
    static_assert(mall_detail::isqrt_u32(max_u32) == 65535u);
    CHECK(mall_detail::isqrt_u32(max_u32) == 65535u);
    CHECK(mall_detail::isqrt_u32(max_u32 - 1u) == 65535u);

    // 2. MallCacheProfile::is_valid() must reject +Inf bandwidths and latency ratios.
    const double inf_v = std::numeric_limits<double>::infinity();
    {
        auto p = MallCacheProfile::rx7800xt_mall_64mb();
        p.vram_bandwidth_gbps = inf_v;
        CHECK(!p.is_valid());
        CHECK(plan_mall_residency(1024ULL, 0ULL, 0ULL, p).tier == MallResidencyTier::InvalidInput);
    }
    {
        auto p = MallCacheProfile::rx7800xt_mall_64mb();
        p.mall_bandwidth_gbps = inf_v;
        CHECK(!p.is_valid());
    }
    {
        auto p = MallCacheProfile::rx7800xt_mall_64mb();
        p.vram_to_mall_latency_ratio = inf_v;
        CHECK(!p.is_valid());
        // Must not return NaN via 0.0 * +Inf
        const double lat = estimate_memory_latency_multiplier(1.0, 0.0, 0.0, p);
        CHECK(std::isfinite(lat));
    }
    {
        auto p = MallCacheProfile::rx7800xt_mall_64mb();
        p.pcie_to_mall_latency_ratio = inf_v;
        CHECK(!p.is_valid());
    }
    {
        auto p = MallCacheProfile::rx7800xt_mall_64mb();
        p.pcie_to_vram_latency_ratio = inf_v;
        CHECK(!p.is_valid());
    }

    ++g_tests_passed;
}

}  // namespace

int main() {
    test_profiles_and_alignment();
    test_bijective_swizzle_non_square_grids();
    test_improved_l2_locality_vs_row_major();
    test_rx7800xt_mall_vs_rtx3060_l2_residency();
    test_pcie_latency_penalty_modeling();
    test_overflow_zero_dim_and_nan_safety();
    test_dynamic_env_toggle();
    test_adversarial_regressions();

    std::cout << "ALL TESTS PASSED (" << g_tests_passed << ")\n";
    return 0;
}
