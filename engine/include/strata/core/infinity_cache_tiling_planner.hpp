#pragma once
// AMD 64 MiB Infinity Cache (MALL) residency & bijective 2D workgroup tile-swizzle planner
// (RX 7800 XT gfx1101 + RTX 3060 sm_86 fallback).
// Dynamic env toggle STRATA_INFINITY_CACHE_TILER (default OFF; exact "1" enables).

#include "sota_common_primitives.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

namespace strata::core {

inline constexpr const char* kEnvInfinityCacheTiler = "STRATA_INFINITY_CACHE_TILER";

inline bool infinity_cache_tiler_enabled() noexcept {
    return env_flag_enabled(kEnvInfinityCacheTiler);
}

enum class MallGpuArch : std::uint8_t {
    Rx7800XtGfx1101 = 0,
    Rtx3060Sm86 = 1,
    Custom = 2,
};

inline constexpr const char* mall_gpu_arch_name(MallGpuArch arch) noexcept {
    switch (arch) {
        case MallGpuArch::Rx7800XtGfx1101: return "gfx1101";
        case MallGpuArch::Rtx3060Sm86: return "sm_86";
        case MallGpuArch::Custom: return "custom";
    }
    return "custom";
}

namespace mall_detail {

inline constexpr std::uint64_t ceil_div_u64(std::uint64_t num, std::uint64_t den) noexcept {
    return (den == 0ULL || num == 0ULL) ? 0ULL : (1ULL + ((num - 1ULL) / den));
}

inline constexpr std::uint32_t ceil_div_u32(std::uint32_t num, std::uint32_t den) noexcept {
    return (den == 0u || num == 0u) ? 0u : (1u + ((num - 1u) / den));
}

inline constexpr std::uint64_t align_up_u64(std::uint64_t bytes, std::uint32_t alignment) noexcept {
    if (bytes == 0ULL || alignment <= 1u) return bytes;
    const std::uint64_t align = static_cast<std::uint64_t>(alignment);
    const std::uint64_t rem = bytes % align;
    if (rem == 0ULL) return bytes;
    const std::uint64_t add = align - rem;
    const std::uint64_t max_v = std::numeric_limits<std::uint64_t>::max();
    return (bytes > max_v - add) ? max_v : (bytes + add);
}

inline constexpr std::uint32_t largest_pow2_lt_u32(std::uint32_t v) noexcept {
    return (v <= 1u) ? 0u : (1u << (static_cast<unsigned>(std::bit_width(v - 1u)) - 1u));
}

inline constexpr std::uint32_t isqrt_u32(std::uint32_t n) noexcept {
    if (n <= 1u) return n;
    const std::uint64_t n64 = static_cast<std::uint64_t>(n);
    std::uint64_t x = n64, y = (x + 1ULL) >> 1u;
    while (y < x) { x = y; y = (x + n64 / x) >> 1u; }
    return static_cast<std::uint32_t>(x);
}

inline constexpr bool is_finite_double(double v) noexcept {
    const double inf = std::numeric_limits<double>::infinity();
    return v < inf && v > -inf;
}

inline double clamp_unit(double v) noexcept {
    return std::clamp(sota_common::sanitize_finite_f64(v, 0.0), 0.0, 1.0);
}

}  // namespace mall_detail

struct MallCacheProfile {
    MallGpuArch arch = MallGpuArch::Rx7800XtGfx1101;
    const char* arch_name = "gfx1101";
    std::uint64_t l2_capacity_bytes = sota_common::kRx7800XtMallBytes;
    std::uint64_t safe_pin_budget_bytes = sota_common::kRx7800XtMallSafePinBytes;
    std::uint32_t cache_line_bytes = 128u;
    std::uint32_t compute_units = sota_common::kRx7800XtComputeUnits;
    std::uint32_t default_swizzle_group_m = 8u;
    double vram_bandwidth_gbps = 624.0;
    double mall_bandwidth_gbps = 2700.0;
    double vram_to_mall_latency_ratio = 1.6;
    double pcie_to_mall_latency_ratio = 7.3;
    double pcie_to_vram_latency_ratio = 4.6;

    static constexpr MallCacheProfile rx7800xt_mall_64mb() noexcept { return {}; }

    static constexpr MallCacheProfile rtx3060_l2_3mb() noexcept {
        return {MallGpuArch::Rtx3060Sm86, "sm_86", sota_common::kRtx3060L2Bytes,
                sota_common::kRtx3060L2SafePinBytes, 128u, sota_common::kRtx3060SmCount,
                4u, 360.0, 1400.0, 1.8, 8.0, 4.4};
    }

    static constexpr MallCacheProfile for_arch(MallGpuArch arch) noexcept {
        return (arch == MallGpuArch::Rtx3060Sm86) ? rtx3060_l2_3mb() : rx7800xt_mall_64mb();
    }

    constexpr bool is_valid() const noexcept {
        return arch_name != nullptr && compute_units > 0u && default_swizzle_group_m > 0u &&
               l2_capacity_bytes > 0ULL && safe_pin_budget_bytes > 0ULL &&
               safe_pin_budget_bytes <= l2_capacity_bytes && cache_line_bytes > 0u &&
               (cache_line_bytes & (cache_line_bytes - 1u)) == 0u &&
               mall_detail::is_finite_double(vram_bandwidth_gbps) && vram_bandwidth_gbps > 0.0 &&
               mall_detail::is_finite_double(mall_bandwidth_gbps) && mall_bandwidth_gbps > 0.0 &&
               mall_detail::is_finite_double(vram_to_mall_latency_ratio) && vram_to_mall_latency_ratio >= 1.0 &&
               mall_detail::is_finite_double(pcie_to_mall_latency_ratio) && pcie_to_mall_latency_ratio >= 1.0 &&
               mall_detail::is_finite_double(pcie_to_vram_latency_ratio) && pcie_to_vram_latency_ratio >= 1.0;
    }

    constexpr std::uint64_t align_to_cache_line(std::uint64_t bytes) const noexcept {
        return mall_detail::align_up_u64(bytes, cache_line_bytes);
    }
};

enum class TileSwizzleMode : std::uint8_t {
    GroupedMRaster = 0,
    GroupedMSerpentine = 1,
    MortonZOrder = 2,
    RowMajor = 3,
};

struct WorkgroupTileCoord {
    std::uint32_t tile_m = 0u;
    std::uint32_t tile_n = 0u;
    bool valid = false;

    constexpr bool operator==(const WorkgroupTileCoord&) const noexcept = default;
};

namespace mall_detail {

inline constexpr WorkgroupTileCoord decode_rectangular_morton(std::uint64_t linear_id,
                                                              std::uint32_t grid_m,
                                                              std::uint32_t grid_n) noexcept {
    std::uint32_t m0 = 0u, n0 = 0u, h = grid_m, w = grid_n;
    std::uint64_t idx = linear_id;

    while (h > 1u || w > 1u) {
        const bool split_h = (h > 1u) && (w == 1u || (static_cast<std::uint64_t>(h) * 2ULL > w));
        const bool split_w = (w > 1u) && (h == 1u || (static_cast<std::uint64_t>(w) * 2ULL > h));
        const std::uint32_t h_top = split_h ? largest_pow2_lt_u32(h) : h;
        const std::uint32_t h_bot = h - h_top;
        const std::uint32_t w_left = split_w ? largest_pow2_lt_u32(w) : w;
        const std::uint32_t w_right = w - w_left;
        const std::uint64_t q0 = static_cast<std::uint64_t>(h_top) * static_cast<std::uint64_t>(w_left);
        const std::uint64_t q1 = static_cast<std::uint64_t>(h_top) * static_cast<std::uint64_t>(w_right);
        const std::uint64_t q2 = static_cast<std::uint64_t>(h_bot) * static_cast<std::uint64_t>(w_left);

        if (idx < q0) {
            h = h_top; w = w_left;
        } else if (idx < q0 + q1) {
            idx -= q0; n0 += w_left; h = h_top; w = w_right;
        } else if (idx < q0 + q1 + q2) {
            idx -= (q0 + q1); m0 += h_top; h = h_bot; w = w_left;
        } else {
            idx -= (q0 + q1 + q2); m0 += h_top; n0 += w_left; h = h_bot; w = w_right;
        }
    }
    return {m0, n0, true};
}

}  // namespace mall_detail

inline constexpr WorkgroupTileCoord swizzle_workgroup_tile(
    std::uint64_t linear_wg_id,
    std::uint32_t grid_m,
    std::uint32_t grid_n,
    std::uint32_t group_m,
    TileSwizzleMode mode = TileSwizzleMode::GroupedMRaster) noexcept {
    if (grid_m == 0u || grid_n == 0u) return {0u, 0u, false};
    const std::uint64_t total_tiles = static_cast<std::uint64_t>(grid_m) * static_cast<std::uint64_t>(grid_n);
    if (linear_wg_id >= total_tiles) return {0u, 0u, false};

    if (mode == TileSwizzleMode::RowMajor) {
        return {static_cast<std::uint32_t>(linear_wg_id / grid_n),
                static_cast<std::uint32_t>(linear_wg_id % grid_n), true};
    }
    if (mode == TileSwizzleMode::MortonZOrder) {
        return mall_detail::decode_rectangular_morton(linear_wg_id, grid_m, grid_n);
    }

    const std::uint32_t eff_group = (group_m == 0u) ? 1u : std::min(group_m, grid_m);
    const std::uint64_t num_wg_in_group = static_cast<std::uint64_t>(eff_group) * static_cast<std::uint64_t>(grid_n);
    const std::uint64_t group_id = linear_wg_id / num_wg_in_group;
    const std::uint32_t first_m = static_cast<std::uint32_t>(group_id * eff_group);
    const std::uint32_t group_size_m = std::min<std::uint32_t>(grid_m - first_m, eff_group);
    const std::uint64_t in_group_id = linear_wg_id % num_wg_in_group;

    const std::uint32_t tile_m = first_m + static_cast<std::uint32_t>(in_group_id % group_size_m);
    std::uint32_t tile_n = static_cast<std::uint32_t>(in_group_id / group_size_m);
    if (mode == TileSwizzleMode::GroupedMSerpentine && (group_id & 1ULL) != 0ULL) {
        tile_n = (grid_n - 1u) - tile_n;
    }
    return {tile_m, tile_n, true};
}

struct TileLocalityMetrics {
    bool valid = false;
    std::uint64_t total_tiles = 0ULL;
    double mean_manhattan_step = 0.0;
    double mean_unique_m_in_window = 0.0;
    double mean_unique_n_in_window = 0.0;
    double mean_unique_ab_tiles_in_window = 0.0;
    double estimated_ab_reuse_factor = 1.0;
};

inline TileLocalityMetrics measure_tile_locality(std::uint32_t grid_m,
                                                 std::uint32_t grid_n,
                                                 std::uint32_t group_m,
                                                 TileSwizzleMode mode,
                                                 std::uint32_t window_size = 16u) {
    TileLocalityMetrics m{};
    if (grid_m == 0u || grid_n == 0u) return m;
    const std::uint64_t total = static_cast<std::uint64_t>(grid_m) * static_cast<std::uint64_t>(grid_n);
    constexpr std::uint64_t kMaxLocalityTiles = 1ULL << 20;
    constexpr std::uint32_t kMaxLocalityWindow = 4096u;
    if (total == 0ULL || total > kMaxLocalityTiles || window_size > kMaxLocalityWindow) return m;
    m.valid = true;
    m.total_tiles = total;

    const std::uint32_t eff_window =
        static_cast<std::uint32_t>(std::min<std::uint64_t>(std::max(1u, window_size), total));
    std::vector<WorkgroupTileCoord> coords;
    coords.reserve(static_cast<std::size_t>(total));
    for (std::uint64_t i = 0ULL; i < total; ++i) {
        coords.push_back(swizzle_workgroup_tile(i, grid_m, grid_n, group_m, mode));
    }

    if (total > 1ULL) {
        double step_sum = 0.0;
        for (std::uint64_t i = 1ULL; i < total; ++i) {
            const auto& prev = coords[static_cast<std::size_t>(i - 1ULL)];
            const auto& curr = coords[static_cast<std::size_t>(i)];
            const std::uint64_t dm = (curr.tile_m >= prev.tile_m) ? (curr.tile_m - prev.tile_m) : (prev.tile_m - curr.tile_m);
            const std::uint64_t dn = (curr.tile_n >= prev.tile_n) ? (curr.tile_n - prev.tile_n) : (prev.tile_n - curr.tile_n);
            step_sum += static_cast<double>(dm + dn);
        }
        m.mean_manhattan_step = step_sum / static_cast<double>(total - 1ULL);
    }

    std::vector<std::uint32_t> m_seen(grid_m, 0u), n_seen(grid_n, 0u);
    std::uint32_t stamp = 0u;
    const std::uint64_t num_windows = total - eff_window + 1ULL;
    double sum_unique_m = 0.0, sum_unique_n = 0.0;

    for (std::uint64_t start = 0ULL; start < num_windows; ++start) {
        if (++stamp == 0u) {
            std::fill(m_seen.begin(), m_seen.end(), 0u);
            std::fill(n_seen.begin(), n_seen.end(), 0u);
            stamp = 1u;
        }
        std::uint32_t um = 0u, un = 0u;
        for (std::uint32_t k = 0u; k < eff_window; ++k) {
            const auto& c = coords[static_cast<std::size_t>(start + k)];
            if (!c.valid || c.tile_m >= grid_m || c.tile_n >= grid_n) continue;
            if (m_seen[c.tile_m] != stamp) { m_seen[c.tile_m] = stamp; ++um; }
            if (n_seen[c.tile_n] != stamp) { n_seen[c.tile_n] = stamp; ++un; }
        }
        sum_unique_m += static_cast<double>(um);
        sum_unique_n += static_cast<double>(un);
    }

    m.mean_unique_m_in_window = sum_unique_m / static_cast<double>(num_windows);
    m.mean_unique_n_in_window = sum_unique_n / static_cast<double>(num_windows);
    m.mean_unique_ab_tiles_in_window = m.mean_unique_m_in_window + m.mean_unique_n_in_window;
    if (m.mean_unique_ab_tiles_in_window > 0.0) {
        m.estimated_ab_reuse_factor = (2.0 * static_cast<double>(eff_window)) / m.mean_unique_ab_tiles_in_window;
    }
    return m;
}

enum class MallResidencyTier : std::uint8_t {
    FullyMallResident = 0,
    SoftMallPressure = 1,
    SlicedVramStreaming = 2,
    PcieSpillPenalty = 3,
    InvalidInput = 4,
};

struct MallResidencyPlan {
    MallGpuArch arch = MallGpuArch::Rx7800XtGfx1101;
    MallResidencyTier tier = MallResidencyTier::InvalidInput;
    bool fits_safe_pin_budget = false;
    bool fits_raw_l2_capacity = false;
    bool requires_slicing = false;

    std::uint64_t aligned_weight_bytes = 0ULL;
    std::uint64_t aligned_kv_slice_bytes = 0ULL;
    std::uint64_t aligned_activation_bytes = 0ULL;
    std::uint64_t total_working_set_bytes = 0ULL;
    std::uint64_t safe_pin_budget_bytes = 0ULL;
    std::uint64_t slice_working_set_bytes = 0ULL;
    std::uint64_t pcie_spill_bytes = 0ULL;

    std::uint32_t k_split = 1u;
    std::uint32_t n_chunk = 1u;
    std::uint32_t recommended_group_m = 1u;

    double mall_utilization_ratio = 0.0;
    double estimated_mall_hit_rate = 0.0;
    double estimated_bw_amplification = 1.0;
    double effective_latency_multiplier = 1.0;
    double pcie_penalty_factor = 1.0;
};

inline double estimate_memory_latency_multiplier(double mall_hit_rate,
                                                 double vram_hit_rate,
                                                 double pcie_spill_rate,
                                                 const MallCacheProfile& profile) noexcept {
    if (!profile.is_valid()) return 1.0;
    const double pm = std::max(0.0, sota_common::sanitize_finite_f64(mall_hit_rate, 0.0));
    const double pv = std::max(0.0, sota_common::sanitize_finite_f64(vram_hit_rate, 0.0));
    const double pp = std::max(0.0, sota_common::sanitize_finite_f64(pcie_spill_rate, 0.0));
    const double sum = pm + pv + pp;
    if (!(sum > 0.0) || !std::isfinite(sum)) return profile.vram_to_mall_latency_ratio;
    return ((pm / sum) * 1.0) + ((pv / sum) * profile.vram_to_mall_latency_ratio) +
           ((pp / sum) * profile.pcie_to_mall_latency_ratio);
}

inline MallResidencyPlan plan_mall_residency(std::uint64_t weight_bytes,
                                             std::uint64_t kv_slice_bytes,
                                             std::uint64_t activation_bytes,
                                             const MallCacheProfile& profile,
                                             std::uint64_t pcie_spill_bytes = 0ULL) noexcept {
    MallResidencyPlan plan{};
    plan.arch = profile.arch;
    plan.safe_pin_budget_bytes = profile.safe_pin_budget_bytes;
    if (!profile.is_valid()) return plan;

    plan.aligned_weight_bytes = profile.align_to_cache_line(weight_bytes);
    plan.aligned_kv_slice_bytes = profile.align_to_cache_line(kv_slice_bytes);
    plan.aligned_activation_bytes = profile.align_to_cache_line(activation_bytes);
    plan.total_working_set_bytes = sota_common::saturating_add_u64(
        sota_common::saturating_add_u64(plan.aligned_weight_bytes, plan.aligned_kv_slice_bytes),
        plan.aligned_activation_bytes);
    plan.pcie_spill_bytes = std::min(profile.align_to_cache_line(pcie_spill_bytes), plan.total_working_set_bytes);
    if (plan.total_working_set_bytes == 0ULL) return plan;

    plan.fits_safe_pin_budget = (plan.total_working_set_bytes <= profile.safe_pin_budget_bytes);
    plan.fits_raw_l2_capacity = (plan.total_working_set_bytes <= profile.l2_capacity_bytes);
    plan.requires_slicing = !plan.fits_safe_pin_budget;

    if (plan.fits_safe_pin_budget) {
        plan.slice_working_set_bytes = plan.total_working_set_bytes;
        plan.recommended_group_m = profile.default_swizzle_group_m;
    } else {
        const std::uint32_t clamped_slices = static_cast<std::uint32_t>(
            std::clamp<std::uint64_t>(
                mall_detail::ceil_div_u64(plan.total_working_set_bytes, profile.safe_pin_budget_bytes),
                2ULL, 4096ULL));
        if (clamped_slices <= 4u) {
            plan.n_chunk = clamped_slices;
            plan.k_split = 1u;
        } else if (plan.aligned_kv_slice_bytes >= plan.aligned_weight_bytes) {
            plan.k_split = std::max(1u, mall_detail::isqrt_u32(clamped_slices) / 2u);
            plan.n_chunk = mall_detail::ceil_div_u32(clamped_slices, plan.k_split);
        } else {
            plan.k_split = std::max(2u, mall_detail::isqrt_u32(clamped_slices));
            plan.n_chunk = mall_detail::ceil_div_u32(clamped_slices, plan.k_split);
        }
        const std::uint64_t total_slices =
            static_cast<std::uint64_t>(plan.k_split) * static_cast<std::uint64_t>(plan.n_chunk);
        plan.slice_working_set_bytes = mall_detail::ceil_div_u64(plan.total_working_set_bytes, total_slices);
        plan.recommended_group_m = std::max(2u, profile.default_swizzle_group_m / ((plan.k_split > 1u) ? 2u : 1u));
    }

    plan.mall_utilization_ratio =
        static_cast<double>(plan.slice_working_set_bytes) / static_cast<double>(profile.safe_pin_budget_bytes);
    const double pcie_fraction = mall_detail::clamp_unit(
        static_cast<double>(plan.pcie_spill_bytes) / static_cast<double>(plan.total_working_set_bytes));
    const double gpu_fraction = 1.0 - pcie_fraction;

    double base_hit_rate = 0.0;
    if (plan.fits_safe_pin_budget) {
        base_hit_rate = 0.96 - (0.11 * mall_detail::clamp_unit(plan.mall_utilization_ratio));
    } else {
        const double total_slices = static_cast<double>(
            static_cast<std::uint64_t>(plan.k_split) * static_cast<std::uint64_t>(plan.n_chunk));
        const double small_pen = (profile.l2_capacity_bytes < (16ULL << 20)) ? 0.08 : 0.0;
        base_hit_rate = std::clamp(0.80 - 0.045 * std::log2(std::max(1.0, total_slices)) - small_pen, 0.30, 0.80);
    }

    plan.estimated_mall_hit_rate = mall_detail::clamp_unit(base_hit_rate * gpu_fraction);
    const double vram_miss = mall_detail::clamp_unit(gpu_fraction - plan.estimated_mall_hit_rate);
    plan.effective_latency_multiplier =
        estimate_memory_latency_multiplier(plan.estimated_mall_hit_rate, vram_miss, pcie_fraction, profile);

    const double no_pcie_lat = estimate_memory_latency_multiplier(base_hit_rate, 1.0 - base_hit_rate, 0.0, profile);
    const double raw_pcie_pen = (no_pcie_lat > 0.0 && std::isfinite(no_pcie_lat))
                                    ? (plan.effective_latency_multiplier / no_pcie_lat)
                                    : 1.0;
    plan.pcie_penalty_factor = std::isfinite(raw_pcie_pen) ? raw_pcie_pen : 1.0;

    const double bw_ratio = profile.mall_bandwidth_gbps / profile.vram_bandwidth_gbps;
    const double rel_time = (bw_ratio > 0.0 && std::isfinite(bw_ratio))
                                ? ((plan.estimated_mall_hit_rate / bw_ratio) + vram_miss +
                                   (pcie_fraction * profile.pcie_to_vram_latency_ratio))
                                : 0.0;
    plan.estimated_bw_amplification = (rel_time > 0.0 && std::isfinite(rel_time)) ? (1.0 / rel_time) : 1.0;

    if (plan.pcie_spill_bytes > 0ULL) plan.tier = MallResidencyTier::PcieSpillPenalty;
    else if (plan.fits_safe_pin_budget) plan.tier = MallResidencyTier::FullyMallResident;
    else if (plan.fits_raw_l2_capacity) plan.tier = MallResidencyTier::SoftMallPressure;
    else plan.tier = MallResidencyTier::SlicedVramStreaming;
    return plan;
}

inline MallResidencyPlan plan_mall_residency(std::uint64_t weight_bytes,
                                             std::uint64_t kv_slice_bytes,
                                             std::uint64_t activation_bytes,
                                             MallGpuArch arch = MallGpuArch::Rx7800XtGfx1101,
                                             std::uint64_t pcie_spill_bytes = 0ULL) noexcept {
    return plan_mall_residency(weight_bytes, kv_slice_bytes, activation_bytes,
                               MallCacheProfile::for_arch(arch), pcie_spill_bytes);
}

class InfinityCacheTilingPlanner {
public:
    explicit constexpr InfinityCacheTilingPlanner(
        MallCacheProfile profile = MallCacheProfile::rx7800xt_mall_64mb()) noexcept
        : profile_(profile) {}

    static constexpr InfinityCacheTilingPlanner for_arch(MallGpuArch arch) noexcept {
        return InfinityCacheTilingPlanner(MallCacheProfile::for_arch(arch));
    }

    constexpr const MallCacheProfile& profile() const noexcept { return profile_; }

    WorkgroupTileCoord map_workgroup(std::uint64_t linear_wg_id,
                                     std::uint32_t grid_m,
                                     std::uint32_t grid_n,
                                     std::uint32_t group_m = 0u,
                                     TileSwizzleMode active_mode = TileSwizzleMode::GroupedMRaster) const noexcept {
        const std::uint32_t eff_group = (group_m == 0u) ? profile_.default_swizzle_group_m : group_m;
        const TileSwizzleMode mode = infinity_cache_tiler_enabled() ? active_mode : TileSwizzleMode::RowMajor;
        return swizzle_workgroup_tile(linear_wg_id, grid_m, grid_n, eff_group, mode);
    }

    MallResidencyPlan plan_residency(std::uint64_t weight_bytes,
                                     std::uint64_t kv_slice_bytes,
                                     std::uint64_t activation_bytes,
                                     std::uint64_t pcie_spill_bytes = 0ULL) const noexcept {
        return plan_mall_residency(weight_bytes, kv_slice_bytes, activation_bytes, profile_, pcie_spill_bytes);
    }

private:
    MallCacheProfile profile_;
};


// Wave s11p76: Bounds-checked Navi 32 MALL grouped-tile coordinate mapper.
[[nodiscard]] inline constexpr WorkgroupTileCoord swizzle_workgroup_tile_wave5_grouped(
    std::uint64_t linear_wg_id,
    std::uint32_t grid_m,
    std::uint32_t grid_n,
    std::uint32_t group_m = ::strata::gfx1101::ext_wave5::kDefaultWGMNavi32) noexcept {
    if (grid_m == 0u || grid_n == 0u) return {0u, 0u, false};
    const std::uint64_t total_tiles =
        static_cast<std::uint64_t>(grid_m) * static_cast<std::uint64_t>(grid_n);
    if (linear_wg_id >= total_tiles || linear_wg_id > 0xFFFFFFFFULL) {
        return {0u, 0u, false};
    }
    const std::uint32_t eff_group = (group_m == 0u) ? 1u : group_m;
    const auto c = ::strata::gfx1101::ext_wave5::map_block_to_tile_grouped(
        static_cast<std::uint32_t>(linear_wg_id), grid_m, grid_n, 1u, 1u, eff_group);
    return {c.row, c.col, true};
}

}  // namespace strata::core
