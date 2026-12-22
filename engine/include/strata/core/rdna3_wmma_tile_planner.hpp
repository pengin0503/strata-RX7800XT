#pragma once
// Wave32 WMMA Tile & Bank-Conflict-Free LDS XOR Swizzle Planner
// Dual-vendor: AMD RX 7800 XT (gfx1101, Wave32, 64 KiB LDS) + NVIDIA RTX 3060 (sm_86, Warp32).
// Hard invariant: FP8 strictly rejected; dynamic env toggle STRATA_RDNA3_WMMA_PLANNER (default OFF).

#include "sota_common_primitives.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

namespace strata::core {

inline bool rdna3_wmma_planner_enabled() noexcept {
    return env_flag_enabled("STRATA_RDNA3_WMMA_PLANNER");
}

enum class WmmaGpuVendor : std::uint8_t {
    AmdRdna3 = 0,
    NvidiaAmpere = 1,
};

enum class WmmaDType : std::uint8_t {
    FP16 = 0,
    BF16 = 1,
    INT8 = 2,
    FP8_E4M3 = 3,
    FP8_E5M2 = 4,
};

inline constexpr bool wmma_dtype_is_fp8(WmmaDType dtype) noexcept {
    return dtype == WmmaDType::FP8_E4M3 || dtype == WmmaDType::FP8_E5M2;
}

inline constexpr std::uint32_t wmma_dtype_elem_bytes(WmmaDType dtype) noexcept {
    switch (dtype) {
        case WmmaDType::FP16:
        case WmmaDType::BF16: return 2U;
        case WmmaDType::INT8:
        case WmmaDType::FP8_E4M3:
        case WmmaDType::FP8_E5M2: return 1U;
    }
    return 0U;
}

inline constexpr float kGfx11WmmaZeroCancelUlpEps = 5.9604645e-8f;

struct WmmaArchProfile {
    WmmaGpuVendor vendor = WmmaGpuVendor::AmdRdna3;
    std::uint32_t wave_size = sota_common::kRx7800XtWaveSize;
    std::uint32_t wmma_m = 16U;
    std::uint32_t wmma_n = 16U;
    std::uint32_t wmma_k = 16U;
    std::uint32_t cus = sota_common::kRx7800XtComputeUnits;
    std::uint32_t lds_bytes_per_wgp = sota_common::kRx7800XtLdsBytes;
    std::uint32_t lds_banks = 32U;
    std::uint32_t max_vgprs_for_4waves = 128U;
    std::uint32_t max_waves_per_simd = 16U;
    bool fp8_supported = false;
    float wmma_zero_cancel_ulp_eps = kGfx11WmmaZeroCancelUlpEps;

    static constexpr WmmaArchProfile rx7800xt_gfx1101() noexcept { return {}; }

    static constexpr WmmaArchProfile rtx3060_sm86() noexcept {
        return {WmmaGpuVendor::NvidiaAmpere, sota_common::kRtx3060WarpSize, 16U, 8U, 16U,
                sota_common::kRtx3060SmCount, 102400U, 32U, 128U, 12U, false, 0.0f};
    }
};

inline bool wmma_zero_cancel_equal(float actual,
                                   float expected,
                                   const WmmaArchProfile& arch,
                                   float extra_abs_tol = 0.0f) noexcept {
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        !std::isfinite(arch.wmma_zero_cancel_ulp_eps) || !std::isfinite(extra_abs_tol)) {
        return false;
    }
    const double tol = static_cast<double>(std::max(0.0f, arch.wmma_zero_cancel_ulp_eps)) +
                       static_cast<double>(std::max(0.0f, extra_abs_tol));
    return std::fabs(static_cast<double>(actual) - static_cast<double>(expected)) <= tol;
}

enum class WmmaKernelPath : std::uint8_t {
    Invalid = 0,
    FusedGemvWave32 = 1,
    FusedWmmaWave32 = 2,
    TiledBlasGemm = 3,
};

enum class WmmaPlanStatus : std::uint8_t {
    Ok = 0,
    RejectedZeroDimension = 1,
    RejectedOverflow = 2,
    RejectedFp8Unsupported = 3,
    RejectedInvalidArch = 4,
    RejectedLdsExceeded = 5,
    RejectedVgprExceeded = 6,
};

struct WmmaDispatchPlan {
    WmmaPlanStatus status = WmmaPlanStatus::Ok;
    WmmaKernelPath path = WmmaKernelPath::Invalid;
    WmmaDType dtype = WmmaDType::FP16;
    std::uint32_t tile_m = 0U;
    std::uint32_t tile_n = 0U;
    std::uint32_t tile_k = 0U;
    std::uint32_t waves_per_wg = 0U;
    std::uint32_t threads_per_wg = 0U;
    std::uint32_t lds_bytes = 0U;
    std::uint32_t estimated_vgprs = 0U;
    std::uint32_t waves_per_simd_occupancy = 0U;
    std::uint32_t grid_x = 0U;
    std::uint32_t grid_y = 0U;
    bool use_lds_xor_swizzle = false;
    float zero_cancel_ulp_eps = 0.0f;

    [[nodiscard]] constexpr bool valid() const noexcept {
        return status == WmmaPlanStatus::Ok && path != WmmaKernelPath::Invalid;
    }
};

namespace wmma_detail {

inline constexpr std::uint64_t kDecodeRowThreshold = 16ULL;
inline constexpr std::uint64_t kVerifyRowThreshold = 128ULL;

inline bool mul_u32_checked(std::uint32_t a, std::uint32_t b, std::uint32_t* out) noexcept {
    const std::uint64_t prod = static_cast<std::uint64_t>(a) * static_cast<std::uint64_t>(b);
    if (prod > static_cast<std::uint64_t>((std::numeric_limits<std::uint32_t>::max)())) return false;
    *out = static_cast<std::uint32_t>(prod);
    return true;
}

inline std::uint64_t ceil_div_u64(std::uint64_t num, std::uint64_t den) noexcept {
    return (den == 0ULL || num == 0ULL) ? 0ULL : (num / den + ((num % den) != 0ULL ? 1ULL : 0ULL));
}

inline bool ceil_div_u32(std::uint64_t num, std::uint32_t den, std::uint32_t* out) noexcept {
    if (den == 0U) return false;
    const std::uint64_t q = ceil_div_u64(num, static_cast<std::uint64_t>(den));
    if (q == 0ULL || q > static_cast<std::uint64_t>((std::numeric_limits<std::uint32_t>::max)())) return false;
    *out = static_cast<std::uint32_t>(q);
    return true;
}

inline std::uint32_t estimate_wmma_vgprs(WmmaKernelPath path,
                                         std::uint32_t tile_m,
                                         std::uint32_t tile_n,
                                         std::uint32_t waves_per_wg,
                                         const WmmaArchProfile& arch) noexcept {
    if (path == WmmaKernelPath::FusedGemvWave32) {
        return 32U + 2U * std::min<std::uint32_t>(tile_m, 16U);
    }
    const std::uint64_t wmma_elems = static_cast<std::uint64_t>(arch.wmma_m) * static_cast<std::uint64_t>(arch.wmma_n);
    const std::uint64_t tile_elems = static_cast<std::uint64_t>(tile_m) * static_cast<std::uint64_t>(tile_n);
    const std::uint64_t elems_per_wave = ceil_div_u64(tile_elems, static_cast<std::uint64_t>(waves_per_wg));
    const std::uint64_t acc_vgprs = ceil_div_u64(elems_per_wave, static_cast<std::uint64_t>(arch.wave_size));
    const std::uint64_t wmma_tiles = std::max<std::uint64_t>(1ULL, ceil_div_u64(elems_per_wave, wmma_elems));
    const std::uint64_t frag_vgprs = (path == WmmaKernelPath::TiledBlasGemm)
                                         ? (16U + std::min<std::uint64_t>(wmma_tiles, 8ULL)) : 16U;
    const std::uint64_t total = sota_common::saturating_add_u64(sota_common::saturating_add_u64(acc_vgprs, frag_vgprs), 24U);
    return static_cast<std::uint32_t>(
        std::min<std::uint64_t>(total, static_cast<std::uint64_t>((std::numeric_limits<std::uint32_t>::max)())));
}

inline std::uint64_t compute_lds_bytes(WmmaKernelPath path,
                                       std::uint32_t tile_m,
                                       std::uint32_t tile_n,
                                       std::uint32_t tile_k,
                                       std::uint32_t waves_per_wg,
                                       std::uint32_t elem_bytes) noexcept {
    using sota_common::saturating_add_u64;
    using sota_common::saturating_mul_u64;
    const std::uint64_t a_bytes = saturating_mul_u64(
        saturating_mul_u64(static_cast<std::uint64_t>(tile_m), static_cast<std::uint64_t>(tile_k)),
        static_cast<std::uint64_t>(elem_bytes));
    if (path == WmmaKernelPath::FusedGemvWave32) {
        const std::uint64_t red_bytes = saturating_mul_u64(
            saturating_mul_u64(static_cast<std::uint64_t>(waves_per_wg), static_cast<std::uint64_t>(tile_m)), 4ULL);
        return saturating_add_u64(a_bytes, red_bytes);
    }
    const std::uint64_t b_bytes = saturating_mul_u64(
        saturating_mul_u64(static_cast<std::uint64_t>(tile_k), static_cast<std::uint64_t>(tile_n)),
        static_cast<std::uint64_t>(elem_bytes));
    return saturating_mul_u64(2ULL, saturating_add_u64(a_bytes, b_bytes));
}

inline std::uint32_t compute_waves_per_simd_occupancy(std::uint32_t estimated_vgprs,
                                                      std::uint32_t lds_bytes,
                                                      std::uint32_t waves_per_wg,
                                                      const WmmaArchProfile& arch) noexcept {
    if (estimated_vgprs == 0U || waves_per_wg == 0U) return 0U;
    if (arch.vendor == WmmaGpuVendor::AmdRdna3) {
        return (std::min)(
            arch.max_waves_per_simd,
            ::strata::gfx1101::ext_wave5::estimated_waves_per_simd_cu_mode(
                waves_per_wg * ::strata::gfx1101::ext_wave5::kWaveSize,
                estimated_vgprs,
                lds_bytes));
    }
    const std::uint32_t waves_by_vgpr = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        arch.max_waves_per_simd,
        (static_cast<std::uint64_t>(arch.max_vgprs_for_4waves) * 4ULL) / static_cast<std::uint64_t>(estimated_vgprs)));
    std::uint32_t waves_by_lds = arch.max_waves_per_simd;
    if (lds_bytes > 0U) {
        const std::uint64_t total_waves =
            static_cast<std::uint64_t>(arch.lds_bytes_per_wgp / lds_bytes) * static_cast<std::uint64_t>(waves_per_wg);
        waves_by_lds = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(arch.max_waves_per_simd, (total_waves + 3ULL) / 4ULL));
    }
    return (std::min)(waves_by_vgpr, waves_by_lds);
}

}  // namespace wmma_detail

inline WmmaDispatchPlan plan_wmma_dispatch(std::uint64_t M,
                                           std::uint64_t N,
                                           std::uint64_t K,
                                           const WmmaArchProfile& arch,
                                           WmmaDType dtype) noexcept {
    WmmaDispatchPlan plan{};
    plan.dtype = dtype;
    plan.zero_cancel_ulp_eps = arch.wmma_zero_cancel_ulp_eps;

    if (wmma_dtype_is_fp8(dtype)) {
        plan.status = WmmaPlanStatus::RejectedFp8Unsupported;
        return plan;
    }
    if (arch.wave_size == 0U || arch.wmma_m == 0U || arch.wmma_n == 0U || arch.wmma_k == 0U ||
        arch.cus == 0U || arch.lds_bytes_per_wgp == 0U || arch.lds_banks == 0U ||
        arch.max_vgprs_for_4waves == 0U || arch.max_waves_per_simd == 0U ||
        !std::isfinite(arch.wmma_zero_cancel_ulp_eps) || arch.wmma_zero_cancel_ulp_eps < 0.0f) {
        plan.status = WmmaPlanStatus::RejectedInvalidArch;
        return plan;
    }
    if (M == 0ULL || N == 0ULL || K == 0ULL) {
        plan.status = WmmaPlanStatus::RejectedZeroDimension;
        return plan;
    }

    std::uint64_t tmp = 0ULL;
    if (!sota_common::checked_mul_u64(M, N, tmp) ||
        !sota_common::checked_mul_u64(N, K, tmp) ||
        !sota_common::checked_mul_u64(M, K, tmp)) {
        plan.status = WmmaPlanStatus::RejectedOverflow;
        return plan;
    }

    const std::uint32_t elem_bytes = wmma_dtype_elem_bytes(dtype);
    if (elem_bytes == 0U) {
        plan.status = WmmaPlanStatus::RejectedInvalidArch;
        return plan;
    }

    WmmaKernelPath path = WmmaKernelPath::Invalid;
    std::uint32_t tile_m = 0U, tile_n = 0U, tile_k = 0U, waves_per_wg = 4U;
    bool use_swizzle = false, tile_ok = true;

    if (M < wmma_detail::kDecodeRowThreshold) {
        path = WmmaKernelPath::FusedGemvWave32;
        tile_m = static_cast<std::uint32_t>(M);
        tile_ok = wmma_detail::mul_u32_checked(arch.wmma_n, 4U, &tile_n) &&
                  wmma_detail::mul_u32_checked(arch.wmma_k, 2U, &tile_k);
    } else if (M < wmma_detail::kVerifyRowThreshold) {
        path = WmmaKernelPath::FusedWmmaWave32;
        if (M <= static_cast<std::uint64_t>(arch.wmma_m)) tile_m = arch.wmma_m;
        else if (M <= static_cast<std::uint64_t>(arch.wmma_m) * 2ULL) tile_ok = wmma_detail::mul_u32_checked(arch.wmma_m, 2U, &tile_m);
        else tile_ok = wmma_detail::mul_u32_checked(arch.wmma_m, 4U, &tile_m);
        tile_ok = tile_ok && wmma_detail::mul_u32_checked(arch.wmma_n, 4U, &tile_n) &&
                  wmma_detail::mul_u32_checked(arch.wmma_k, 2U, &tile_k);
        use_swizzle = true;
    } else {
        path = WmmaKernelPath::TiledBlasGemm;
        tile_ok = wmma_detail::mul_u32_checked(arch.wmma_m, 8U, &tile_m) &&
                  wmma_detail::mul_u32_checked(arch.wmma_n, 8U, &tile_n) &&
                  wmma_detail::mul_u32_checked(arch.wmma_k, 2U, &tile_k);
        waves_per_wg = 8U;
        use_swizzle = true;
    }

    std::uint32_t threads_per_wg = 0U;
    if (!tile_ok || tile_m == 0U || tile_n == 0U || tile_k == 0U ||
        !wmma_detail::mul_u32_checked(waves_per_wg, arch.wave_size, &threads_per_wg)) {
        plan.status = WmmaPlanStatus::RejectedOverflow;
        return plan;
    }

    auto fits_vgpr = [&](std::uint32_t tm, std::uint32_t tn, std::uint32_t w) noexcept {
        return wmma_detail::estimate_wmma_vgprs(path, tm, tn, w, arch) <= arch.max_vgprs_for_4waves;
    };
    auto fits_lds = [&](std::uint32_t tm, std::uint32_t tn, std::uint32_t tk, std::uint32_t w) noexcept {
        return wmma_detail::compute_lds_bytes(path, tm, tn, tk, w, elem_bytes) <=
               static_cast<std::uint64_t>(arch.lds_bytes_per_wgp);
    };

    if (path != WmmaKernelPath::FusedGemvWave32) {
        const std::uint64_t wn2 = static_cast<std::uint64_t>(arch.wmma_n) * 2ULL;
        const std::uint64_t wm2 = static_cast<std::uint64_t>(arch.wmma_m) * 2ULL;
        const std::uint64_t wk2 = static_cast<std::uint64_t>(arch.wmma_k) * 2ULL;
        while ((!fits_vgpr(tile_m, tile_n, waves_per_wg) || !fits_lds(tile_m, tile_n, tile_k, waves_per_wg)) &&
               (tile_n > arch.wmma_n || tile_m > arch.wmma_m || tile_k > arch.wmma_k)) {
            if (tile_n > arch.wmma_n && (static_cast<std::uint64_t>(tile_n) % wn2 == 0ULL)) tile_n /= 2U;
            else if (tile_m > arch.wmma_m && (static_cast<std::uint64_t>(tile_m) % wm2 == 0ULL)) tile_m /= 2U;
            else if (tile_k > arch.wmma_k && (static_cast<std::uint64_t>(tile_k) % wk2 == 0ULL)) tile_k /= 2U;
            else break;
        }
    }

    const std::uint32_t est_vgprs = wmma_detail::estimate_wmma_vgprs(path, tile_m, tile_n, waves_per_wg, arch);
    if (est_vgprs > arch.max_vgprs_for_4waves) {
        plan.status = WmmaPlanStatus::RejectedVgprExceeded;
        plan.estimated_vgprs = est_vgprs;
        return plan;
    }

    const std::uint64_t lds_bytes_64 = wmma_detail::compute_lds_bytes(path, tile_m, tile_n, tile_k, waves_per_wg, elem_bytes);
    if (lds_bytes_64 > static_cast<std::uint64_t>(arch.lds_bytes_per_wgp)) {
        plan.status = WmmaPlanStatus::RejectedLdsExceeded;
        return plan;
    }
    const std::uint32_t lds_bytes = static_cast<std::uint32_t>(lds_bytes_64);

    std::uint32_t gx = 0U, gy = 0U;
    if (!wmma_detail::ceil_div_u32(N, tile_n, &gx) || !wmma_detail::ceil_div_u32(M, tile_m, &gy)) {
        plan.status = WmmaPlanStatus::RejectedOverflow;
        return plan;
    }

    plan.status = WmmaPlanStatus::Ok;
    plan.path = path;
    plan.tile_m = tile_m;
    plan.tile_n = tile_n;
    plan.tile_k = tile_k;
    plan.waves_per_wg = waves_per_wg;
    plan.threads_per_wg = threads_per_wg;
    plan.lds_bytes = lds_bytes;
    plan.estimated_vgprs = est_vgprs;
    plan.waves_per_simd_occupancy = wmma_detail::compute_waves_per_simd_occupancy(est_vgprs, lds_bytes, waves_per_wg, arch);
    plan.grid_x = gx;
    plan.grid_y = gy;
    plan.use_lds_xor_swizzle = use_swizzle;
    return plan;
}

inline constexpr bool lds_is_power_of_two(std::uint32_t x) noexcept {
    return x != 0U && (x & (x - 1U)) == 0U;
}

inline std::uint32_t lds_swizzle_offset(std::uint32_t row,
                                        std::uint32_t col,
                                        std::uint32_t stride_elems,
                                        std::uint32_t elem_bytes,
                                        std::uint32_t lds_banks = 32U) noexcept {
    if (stride_elems == 0U || elem_bytes == 0U || lds_banks == 0U) return 0U;
    auto linear_sat = [](std::uint32_t r, std::uint32_t stride, std::uint32_t c) noexcept -> std::uint32_t {
        const std::uint64_t off = static_cast<std::uint64_t>(r) * static_cast<std::uint64_t>(stride) +
                                  static_cast<std::uint64_t>(c);
        constexpr std::uint64_t kMaxU32 = (std::numeric_limits<std::uint32_t>::max)();
        return off > kMaxU32 ? static_cast<std::uint32_t>(kMaxU32) : static_cast<std::uint32_t>(off);
    };
    constexpr std::uint32_t kBankBytes = 4U;
    if (elem_bytes > kBankBytes || (kBankBytes % elem_bytes) != 0U || col >= stride_elems) {
        return linear_sat(row, stride_elems, col);
    }
    const std::uint64_t row_bytes = static_cast<std::uint64_t>(stride_elems) * static_cast<std::uint64_t>(elem_bytes);
    if (row_bytes < kBankBytes || (row_bytes % kBankBytes) != 0ULL) return linear_sat(row, stride_elems, col);
    const std::uint64_t bpr64 = row_bytes / kBankBytes;
    if (bpr64 > static_cast<std::uint64_t>((std::numeric_limits<std::uint32_t>::max)())) return linear_sat(row, stride_elems, col);

    const std::uint32_t banks_per_row = static_cast<std::uint32_t>(bpr64);
    if (!lds_is_power_of_two(banks_per_row) || !lds_is_power_of_two(lds_banks)) return linear_sat(row, stride_elems, col);

    const std::uint32_t elems_per_bank = kBankBytes / elem_bytes;
    const std::uint32_t bank_col = col / elems_per_bank;
    const std::uint32_t sub_elem = col % elems_per_bank;
    const std::uint32_t rows_per_cycle = (banks_per_row < lds_banks) ? (lds_banks / banks_per_row) : 1U;
    const std::uint32_t cycle_group = row / rows_per_cycle;
    const std::uint32_t swizzle_mask =
        (banks_per_row >= 8U) ? ((cycle_group << 1U) & (banks_per_row - 1U))
                              : (cycle_group & (banks_per_row - 1U));
    const std::uint32_t swizzled_col = (bank_col ^ swizzle_mask) * elems_per_bank + sub_elem;
    return linear_sat(row, stride_elems, swizzled_col);
}

inline std::uint32_t count_lds_bank_conflicts(const std::uint32_t* elem_offsets,
                                              std::size_t lane_count,
                                              std::uint32_t elem_bytes,
                                              std::uint32_t lds_banks = 32U) noexcept {
    if (elem_offsets == nullptr || lane_count <= 1U || elem_bytes == 0U || lds_banks == 0U) return 0U;
    auto word_of = [&](std::size_t idx) noexcept -> std::uint64_t {
        return (static_cast<std::uint64_t>(elem_offsets[idx]) * static_cast<std::uint64_t>(elem_bytes)) / 4U;
    };

    std::uint32_t max_conflicts = 0U;
    for (std::size_t i = 0; i < lane_count; ++i) {
        const std::uint32_t bank_i = static_cast<std::uint32_t>(word_of(i) % lds_banks);
        bool bank_seen = false;
        for (std::size_t prev = 0; prev < i; ++prev) {
            if (static_cast<std::uint32_t>(word_of(prev) % lds_banks) == bank_i) { bank_seen = true; break; }
        }
        if (bank_seen) continue;

        std::uint32_t distinct_words = 0U;
        for (std::size_t j = i; j < lane_count; ++j) {
            const std::uint64_t wj = word_of(j);
            if (static_cast<std::uint32_t>(wj % lds_banks) != bank_i) continue;
            bool dup = false;
            for (std::size_t k = i; k < j; ++k) {
                if (word_of(k) == wj) { dup = true; break; }
            }
            if (!dup) ++distinct_words;
        }
        if (distinct_words > 1U) max_conflicts = (std::max)(max_conflicts, distinct_words - 1U);
    }
    return max_conflicts;
}

inline std::uint32_t count_lds_bank_conflicts(const std::vector<std::uint32_t>& elem_offsets,
                                              std::uint32_t elem_bytes,
                                              std::uint32_t lds_banks = 32U) noexcept {
    return count_lds_bank_conflicts(elem_offsets.data(), elem_offsets.size(), elem_bytes, lds_banks);
}


// Wave s11p76: gfx1101 FP16 LDS XOR swizzle & VGPR/LDS occupancy primitives.
[[nodiscard]] constexpr std::uint32_t wave5_swizzled_fp16_lds_offset(
    std::uint32_t row,
    std::uint32_t col_b128,
    std::uint32_t row_stride_b128) noexcept {
    return ::strata::gfx1101::ext_wave5::swizzled_fp16_lds_offset(row, col_b128, row_stride_b128);
}

[[nodiscard]] constexpr std::uint32_t wave5_vgpr_waves_per_simd_gfx1101(
    std::uint32_t vgprs_per_thread) noexcept {
    return ::strata::gfx1101::ext_wave5::waves_per_simd_from_vgpr_gfx1101(vgprs_per_thread);
}

[[nodiscard]] constexpr std::uint32_t wave5_lds_workgroups_per_cu_gfx1101(
    std::uint32_t lds_bytes_per_wg) noexcept {
    return ::strata::gfx1101::ext_wave5::workgroups_per_cu_from_lds_gfx1101(lds_bytes_per_wg);
}

}  // namespace strata::core
