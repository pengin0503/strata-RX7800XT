// engine/tests/rdna3_wmma_tile_planner_test.cpp
//
// Standalone C++20 unit test suite for Pack 21 Lane 3 (Track B1):
//   RDNA 3 Wave32 WMMA Tile & Bank-Conflict-Free LDS XOR Swizzle Planner
//   with NVIDIA RTX 3060 (sm_86) dual-vendor parity.

#include "strata/core/rdna3_wmma_tile_planner.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

using namespace strata::core;

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) {
        ::unsetenv(name);
    } else {
        ::setenv(name, value, 1);
    }
#endif
}

// ---------------------------------------------------------------------------
// Test 1: Architecture Presets (RX 7800 XT gfx1101 vs RTX 3060 sm_86)
// ---------------------------------------------------------------------------
void test_arch_presets() {
    const auto rdna3 = WmmaArchProfile::rx7800xt_gfx1101();
    CHECK(rdna3.vendor == WmmaGpuVendor::AmdRdna3);
    CHECK(rdna3.wave_size == 32U);
    CHECK(rdna3.wmma_m == 16U);
    CHECK(rdna3.wmma_n == 16U);
    CHECK(rdna3.wmma_k == 16U);
    CHECK(rdna3.cus == 60U);
    CHECK(rdna3.lds_bytes_per_wgp == 65536U);
    CHECK(rdna3.lds_banks == 32U);
    CHECK(rdna3.max_vgprs_for_4waves == 128U);
    CHECK(!rdna3.fp8_supported);
    CHECK(rdna3.wmma_zero_cancel_ulp_eps == 5.9604645e-8f);

    const auto sm86 = WmmaArchProfile::rtx3060_sm86();
    CHECK(sm86.vendor == WmmaGpuVendor::NvidiaAmpere);
    CHECK(sm86.wave_size == 32U);
    CHECK(sm86.wmma_m == 16U);
    CHECK(sm86.wmma_n == 8U);
    CHECK(sm86.wmma_k == 16U);
    CHECK(sm86.cus == 28U);
    CHECK(sm86.lds_bytes_per_wgp == 102400U);
    CHECK(sm86.lds_banks == 32U);
    CHECK(sm86.max_vgprs_for_4waves == 128U);
    CHECK(!sm86.fp8_supported);
    CHECK(sm86.wmma_zero_cancel_ulp_eps == 0.0f);
}

// ---------------------------------------------------------------------------
// Test 2: Row-Count Adaptive Dispatch Thresholds (M = 1, 8, 16, 64, 128, 512)
// ---------------------------------------------------------------------------
void test_row_count_thresholds() {
    const auto rdna3 = WmmaArchProfile::rx7800xt_gfx1101();
    const auto sm86 = WmmaArchProfile::rtx3060_sm86();
    constexpr std::uint64_t N = 4096ULL;
    constexpr std::uint64_t K = 4096ULL;

    // Decode / tiny MoE expert: M < 16 -> FusedGemvWave32
    for (std::uint64_t M : {1ULL, 8ULL, 15ULL}) {
        const auto p_amd = plan_wmma_dispatch(M, N, K, rdna3, WmmaDType::FP16);
        const auto p_nv = plan_wmma_dispatch(M, N, K, sm86, WmmaDType::FP16);
        CHECK(p_amd.valid());
        CHECK(p_nv.valid());
        CHECK(p_amd.path == WmmaKernelPath::FusedGemvWave32);
        CHECK(p_nv.path == WmmaKernelPath::FusedGemvWave32);
        CHECK(p_amd.tile_m == M);
        CHECK(p_nv.tile_m == M);
        CHECK(p_amd.tile_n == 64U);   // 4 * 16
        CHECK(p_nv.tile_n == 32U);    // 4 * 8
        CHECK(p_amd.grid_x == 64U);   // 4096 / 64
        CHECK(p_nv.grid_x == 128U);   // 4096 / 32
        CHECK(p_amd.grid_y == 1U);
        CHECK(p_nv.grid_y == 1U);
        CHECK(!p_amd.use_lds_xor_swizzle);
        CHECK(p_amd.estimated_vgprs <= rdna3.max_vgprs_for_4waves);
        CHECK(p_amd.waves_per_simd_occupancy >= 4U);
    }

    // Speculative verify / medium MoE expert: 16 <= M < 128 -> FusedWmmaWave32
    {
        const auto p16 = plan_wmma_dispatch(16ULL, N, K, rdna3, WmmaDType::FP16);
        CHECK(p16.valid());
        CHECK(p16.path == WmmaKernelPath::FusedWmmaWave32);
        CHECK(p16.tile_m == 16U);
        CHECK(p16.tile_n == 64U);
        CHECK(p16.tile_k == 32U);
        CHECK(p16.grid_x == 64U);
        CHECK(p16.grid_y == 1U);
        CHECK(p16.use_lds_xor_swizzle);
        CHECK(p16.lds_bytes <= rdna3.lds_bytes_per_wgp);
        CHECK(p16.estimated_vgprs <= rdna3.max_vgprs_for_4waves);
        CHECK(p16.waves_per_simd_occupancy >= 4U);

        const auto p64_amd = plan_wmma_dispatch(64ULL, N, K, rdna3, WmmaDType::FP16);
        const auto p64_nv = plan_wmma_dispatch(64ULL, N, K, sm86, WmmaDType::FP16);
        CHECK(p64_amd.valid());
        CHECK(p64_nv.valid());
        CHECK(p64_amd.path == WmmaKernelPath::FusedWmmaWave32);
        CHECK(p64_nv.path == WmmaKernelPath::FusedWmmaWave32);
        CHECK(p64_amd.tile_m == 64U);
        CHECK(p64_amd.tile_n == 64U);
        CHECK(p64_nv.tile_m == 64U);
        CHECK(p64_nv.tile_n == 32U);
        CHECK(p64_amd.lds_bytes == 16384U);  // 2 * (64*32 + 32*64) * 2
        CHECK(p64_nv.lds_bytes == 12288U);   // 2 * (64*32 + 32*32) * 2
        CHECK(p64_amd.grid_y == 1U);
        CHECK(p64_nv.grid_y == 1U);
        CHECK(p64_amd.use_lds_xor_swizzle);
        CHECK(p64_nv.use_lds_xor_swizzle);

        const auto p127 = plan_wmma_dispatch(127ULL, N, K, rdna3, WmmaDType::BF16);
        CHECK(p127.valid());
        CHECK(p127.path == WmmaKernelPath::FusedWmmaWave32);
        CHECK(p127.grid_y == 2U);  // ceil(127 / 64) == 2
    }

    // Prefill / large batch: M >= 128 -> TiledBlasGemm
    for (std::uint64_t M : {128ULL, 512ULL}) {
        const auto p_amd = plan_wmma_dispatch(M, N, K, rdna3, WmmaDType::FP16);
        const auto p_nv = plan_wmma_dispatch(M, N, K, sm86, WmmaDType::FP16);
        CHECK(p_amd.valid());
        CHECK(p_nv.valid());
        CHECK(p_amd.path == WmmaKernelPath::TiledBlasGemm);
        CHECK(p_nv.path == WmmaKernelPath::TiledBlasGemm);
        CHECK(p_amd.tile_m == 128U);
        CHECK(p_amd.tile_n == 128U);  // 8 * 16
        CHECK(p_nv.tile_m == 128U);
        CHECK(p_nv.tile_n == 64U);    // 8 * 8
        CHECK(p_amd.tile_k == 32U);
        CHECK(p_nv.tile_k == 32U);
        CHECK(p_amd.waves_per_wg == 8U);
        CHECK(p_amd.threads_per_wg == 256U);
        CHECK(p_amd.lds_bytes == 32768U);
        CHECK(p_nv.lds_bytes == 24576U);
        CHECK(p_amd.grid_x == 32U);   // 4096 / 128
        CHECK(p_nv.grid_x == 64U);    // 4096 / 64
        CHECK(p_amd.grid_y == M / 128ULL);
        CHECK(p_nv.grid_y == M / 128ULL);
        CHECK(p_amd.estimated_vgprs <= rdna3.max_vgprs_for_4waves);
        CHECK(p_nv.estimated_vgprs <= sm86.max_vgprs_for_4waves);
        CHECK(p_amd.waves_per_simd_occupancy >= 4U);
        CHECK(p_nv.waves_per_simd_occupancy >= 4U);
        CHECK(p_amd.use_lds_xor_swizzle);
    }

    // INT8 support check (1 byte per element -> half the LDS footprint of FP16)
    const auto p_int8 = plan_wmma_dispatch(256ULL, N, K, rdna3, WmmaDType::INT8);
    CHECK(p_int8.valid());
    CHECK(p_int8.path == WmmaKernelPath::TiledBlasGemm);
    CHECK(p_int8.lds_bytes == 16384U);
}

// ---------------------------------------------------------------------------
// Test 3: Bank-Conflict-Free LDS XOR Swizzle on 16x16 FP16 Tiles
// ---------------------------------------------------------------------------
void test_lds_xor_swizzle() {
    constexpr std::uint32_t kTile = 16U;
    constexpr std::uint32_t kElemBytes = 2U;  // FP16
    constexpr std::uint32_t kBanks = 32U;

    // 3a. Prove un-swizzled 16x16 FP16 column read suffers 4-way bank conflicts (3 conflicts).
    std::vector<std::uint32_t> linear_col(kTile);
    for (std::uint32_t r = 0U; r < kTile; ++r) {
        linear_col[r] = r * kTile + 0U;
    }
    CHECK(count_lds_bank_conflicts(linear_col, kElemBytes, kBanks) == 3U);

    // 3b. Prove XOR-swizzled 16x16 FP16 column read has 0 bank conflicts for EVERY column.
    for (std::uint32_t c = 0U; c < kTile; ++c) {
        std::vector<std::uint32_t> swizzled_col(kTile);
        for (std::uint32_t r = 0U; r < kTile; ++r) {
            swizzled_col[r] = lds_swizzle_offset(r, c, kTile, kElemBytes, kBanks);
        }
        CHECK(count_lds_bank_conflicts(swizzled_col, kElemBytes, kBanks) == 0U);
    }

    // 3c. Prove XOR-swizzled 16x16 FP16 row read has 0 bank conflicts for EVERY row.
    for (std::uint32_t r = 0U; r < kTile; ++r) {
        std::vector<std::uint32_t> swizzled_row(kTile);
        for (std::uint32_t c = 0U; c < kTile; ++c) {
            swizzled_row[c] = lds_swizzle_offset(r, c, kTile, kElemBytes, kBanks);
        }
        CHECK(count_lds_bank_conflicts(swizzled_row, kElemBytes, kBanks) == 0U);
    }

    // 3d. Prove 32-lane double-column read (16 rows x 2 adjacent half2 cols) has 0 conflicts.
    for (std::uint32_t pair_base = 0U; pair_base < kTile; pair_base += 4U) {
        std::vector<std::uint32_t> lanes(32U);
        for (std::uint32_t r = 0U; r < kTile; ++r) {
            lanes[r] = lds_swizzle_offset(r, pair_base, kTile, kElemBytes, kBanks);
            lanes[r + kTile] = lds_swizzle_offset(r, pair_base + 2U, kTile, kElemBytes, kBanks);
        }
        CHECK(count_lds_bank_conflicts(lanes, kElemBytes, kBanks) == 0U);
    }

    // 3e. Prove 32-lane 4-row horizontal read (4 rows x 8 half2 words) has 0 conflicts.
    for (std::uint32_t r0 = 0U; r0 < kTile; r0 += 4U) {
        std::vector<std::uint32_t> lanes;
        lanes.reserve(32U);
        for (std::uint32_t dr = 0U; dr < 4U; ++dr) {
            for (std::uint32_t c = 0U; c < kTile; c += 2U) {
                lanes.push_back(lds_swizzle_offset(r0 + dr, c, kTile, kElemBytes, kBanks));
            }
        }
        CHECK(lanes.size() == 32U);
        CHECK(count_lds_bank_conflicts(lanes, kElemBytes, kBanks) == 0U);
    }

    // 3f. Prove bijectivity & involution over the entire 16x16 tile.
    std::array<bool, kTile * kTile> seen{};
    for (std::uint32_t r = 0U; r < kTile; ++r) {
        for (std::uint32_t c = 0U; c < kTile; ++c) {
            const std::uint32_t off = lds_swizzle_offset(r, c, kTile, kElemBytes, kBanks);
            CHECK(off < kTile * kTile);
            CHECK(!seen[off]);
            seen[off] = true;

            // Applying XOR swizzle twice recovers original linear offset.
            const std::uint32_t swizzled_col = off % kTile;
            const std::uint32_t roundtrip =
                lds_swizzle_offset(r, swizzled_col, kTile, kElemBytes, kBanks);
            CHECK(roundtrip == r * kTile + c);
        }
    }

    // 3g. Wider 32-element and 64-element FP16 strides also achieve 0 column conflicts.
    for (std::uint32_t stride : {32U, 64U}) {
        std::vector<std::uint32_t> col_lanes(16U);
        for (std::uint32_t r = 0U; r < 16U; ++r) {
            col_lanes[r] = lds_swizzle_offset(r, 0U, stride, kElemBytes, kBanks);
        }
        CHECK(count_lds_bank_conflicts(col_lanes, kElemBytes, kBanks) == 0U);
    }

    // 3h. Broadcast deduplication: 32 lanes reading the exact same word -> 0 conflicts.
    std::vector<std::uint32_t> broadcast(32U, 6U);
    CHECK(count_lds_bank_conflicts(broadcast, kElemBytes, kBanks) == 0U);

    // 3i. Edge cases: zero stride/elem_bytes/banks safely return 0.
    CHECK(lds_swizzle_offset(0U, 0U, 0U, 2U, 32U) == 0U);
    CHECK(lds_swizzle_offset(0U, 0U, 16U, 0U, 32U) == 0U);
    CHECK(count_lds_bank_conflicts(nullptr, 32U, 2U, 32U) == 0U);
}

// ---------------------------------------------------------------------------
// Test 4: VGPR Occupancy Guard & LDS Budget Enforcement
// ---------------------------------------------------------------------------
void test_vgpr_and_lds_guards() {
    // 4a. Tight VGPR cap forces safe tile step-down while staying valid.
    auto tight_vgpr = WmmaArchProfile::rx7800xt_gfx1101();
    tight_vgpr.max_vgprs_for_4waves = 72U;
    const auto p_step = plan_wmma_dispatch(256ULL, 4096ULL, 4096ULL, tight_vgpr, WmmaDType::FP16);
    CHECK(p_step.valid());
    CHECK(p_step.estimated_vgprs <= 72U);
    CHECK(p_step.tile_n < 128U || p_step.tile_m < 128U);
    CHECK(p_step.waves_per_simd_occupancy >= 4U);

    // 4b. Impossibly tight VGPR cap rejects cleanly.
    auto impossible_vgpr = WmmaArchProfile::rx7800xt_gfx1101();
    impossible_vgpr.max_vgprs_for_4waves = 16U;
    const auto p_vgpr_rej =
        plan_wmma_dispatch(64ULL, 4096ULL, 4096ULL, impossible_vgpr, WmmaDType::FP16);
    CHECK(!p_vgpr_rej.valid());
    CHECK(p_vgpr_rej.status == WmmaPlanStatus::RejectedVgprExceeded);

    // 4c. Tight LDS cap forces tile step-down or rejects when impossible.
    auto impossible_lds = WmmaArchProfile::rx7800xt_gfx1101();
    impossible_lds.lds_bytes_per_wgp = 256U;
    const auto p_lds_rej =
        plan_wmma_dispatch(64ULL, 4096ULL, 4096ULL, impossible_lds, WmmaDType::FP16);
    CHECK(!p_lds_rej.valid());
    CHECK(p_lds_rej.status == WmmaPlanStatus::RejectedLdsExceeded);
}

// ---------------------------------------------------------------------------
// Test 5: Hard Invariant — FP8 Rejection, Zero-Dim, Overflow, Invalid Arch
// ---------------------------------------------------------------------------
void test_safety_and_fp8_rejection() {
    const auto rdna3 = WmmaArchProfile::rx7800xt_gfx1101();
    const auto sm86 = WmmaArchProfile::rtx3060_sm86();

    // FP8 strictly rejected on both vendors.
    for (WmmaDType fp8 : {WmmaDType::FP8_E4M3, WmmaDType::FP8_E5M2}) {
        const auto p_amd = plan_wmma_dispatch(64ULL, 4096ULL, 4096ULL, rdna3, fp8);
        const auto p_nv = plan_wmma_dispatch(64ULL, 4096ULL, 4096ULL, sm86, fp8);
        CHECK(!p_amd.valid());
        CHECK(!p_nv.valid());
        CHECK(p_amd.status == WmmaPlanStatus::RejectedFp8Unsupported);
        CHECK(p_nv.status == WmmaPlanStatus::RejectedFp8Unsupported);

        // Even if someone tampers with arch.fp8_supported = true, FP8 is STILL rejected.
        auto tampered = rdna3;
        tampered.fp8_supported = true;
        const auto p_tampered = plan_wmma_dispatch(128ULL, 4096ULL, 4096ULL, tampered, fp8);
        CHECK(!p_tampered.valid());
        CHECK(p_tampered.status == WmmaPlanStatus::RejectedFp8Unsupported);
    }

    // Zero dimensions rejected.
    CHECK(plan_wmma_dispatch(0ULL, 1024ULL, 1024ULL, rdna3, WmmaDType::FP16).status ==
          WmmaPlanStatus::RejectedZeroDimension);
    CHECK(plan_wmma_dispatch(16ULL, 0ULL, 1024ULL, rdna3, WmmaDType::FP16).status ==
          WmmaPlanStatus::RejectedZeroDimension);
    CHECK(plan_wmma_dispatch(16ULL, 1024ULL, 0ULL, rdna3, WmmaDType::FP16).status ==
          WmmaPlanStatus::RejectedZeroDimension);

    // Overflow rejected.
    const std::uint64_t huge = (std::numeric_limits<std::uint64_t>::max)();
    CHECK(plan_wmma_dispatch(huge, 1024ULL, 1024ULL, rdna3, WmmaDType::FP16).status ==
          WmmaPlanStatus::RejectedOverflow);
    CHECK(plan_wmma_dispatch(64ULL, huge, 1024ULL, rdna3, WmmaDType::FP16).status ==
          WmmaPlanStatus::RejectedOverflow);
    // Grid dimension > UINT32_MAX rejected.
    const std::uint64_t grid_overflow_n =
        (static_cast<std::uint64_t>((std::numeric_limits<std::uint32_t>::max)()) + 2ULL) * 64ULL;
    CHECK(plan_wmma_dispatch(16ULL, grid_overflow_n, 16ULL, rdna3, WmmaDType::FP16).status ==
          WmmaPlanStatus::RejectedOverflow);

    // Invalid architecture rejected.
    WmmaArchProfile bad_arch{};
    bad_arch.wave_size = 0U;
    CHECK(plan_wmma_dispatch(64ULL, 1024ULL, 1024ULL, bad_arch, WmmaDType::FP16).status ==
          WmmaPlanStatus::RejectedInvalidArch);
}

// ---------------------------------------------------------------------------
// Test 6: gfx11 -2^-24 Zero-Cancellation Quirk Tolerance
// ---------------------------------------------------------------------------
void test_gfx11_zero_cancel_tolerance() {
    const auto rdna3 = WmmaArchProfile::rx7800xt_gfx1101();
    const auto sm86 = WmmaArchProfile::rtx3060_sm86();

    const float exact_2_neg24 = std::ldexp(1.0f, -24);
    CHECK(rdna3.wmma_zero_cancel_ulp_eps == exact_2_neg24);
    CHECK(kGfx11WmmaZeroCancelUlpEps == exact_2_neg24);

    // gfx11 accepts -2^-24 vs 0.0f; sm_86 requires exact 0.0f when extra_abs_tol == 0.
    CHECK(wmma_zero_cancel_equal(-exact_2_neg24, 0.0f, rdna3));
    CHECK(!wmma_zero_cancel_equal(-exact_2_neg24, 0.0f, sm86));
    CHECK(wmma_zero_cancel_equal(0.0f, 0.0f, sm86));
    CHECK(!wmma_zero_cancel_equal(-2.0f * exact_2_neg24, 0.0f, rdna3));

    // Non-finite values always return false.
    CHECK(!wmma_zero_cancel_equal(std::numeric_limits<float>::quiet_NaN(), 0.0f, rdna3));
    CHECK(!wmma_zero_cancel_equal(std::numeric_limits<float>::infinity(), 0.0f, rdna3));

    // Plan propagates architecture's zero_cancel_ulp_eps.
    const auto p_amd = plan_wmma_dispatch(32ULL, 1024ULL, 1024ULL, rdna3, WmmaDType::FP16);
    const auto p_nv = plan_wmma_dispatch(32ULL, 1024ULL, 1024ULL, sm86, WmmaDType::FP16);
    CHECK(p_amd.zero_cancel_ulp_eps == exact_2_neg24);
    CHECK(p_nv.zero_cancel_ulp_eps == 0.0f);
}

// ---------------------------------------------------------------------------
// Test 7: Dynamic Environment Toggle (never static-cached; default OFF)
// ---------------------------------------------------------------------------
void test_dynamic_env_toggle() {
    set_env_var("STRATA_RDNA3_WMMA_PLANNER", nullptr);
    CHECK(!rdna3_wmma_planner_enabled());

    set_env_var("STRATA_RDNA3_WMMA_PLANNER", "1");
    CHECK(rdna3_wmma_planner_enabled());

    // Flip back to 0 dynamically (would fail if static const-cached).
    set_env_var("STRATA_RDNA3_WMMA_PLANNER", "0");
    CHECK(!rdna3_wmma_planner_enabled());

    set_env_var("STRATA_RDNA3_WMMA_PLANNER", "");
    CHECK(!rdna3_wmma_planner_enabled());

    set_env_var("STRATA_RDNA3_WMMA_PLANNER", "true");
    CHECK(!rdna3_wmma_planner_enabled());

    set_env_var("STRATA_RDNA3_WMMA_PLANNER", "1");
    CHECK(rdna3_wmma_planner_enabled());

    set_env_var("STRATA_RDNA3_WMMA_PLANNER", nullptr);
    CHECK(!rdna3_wmma_planner_enabled());
}

// ---------------------------------------------------------------------------
// Test 8: Adversarial Regression Checks (Pack 22 Lane 1)
// ---------------------------------------------------------------------------
void test_adversarial_regressions() {
    const auto rdna3 = WmmaArchProfile::rx7800xt_gfx1101();

    // 8a. wmma_zero_cancel_equal must reject +Inf / NaN tolerances and handle FLT_MAX diff.
    CHECK(!wmma_zero_cancel_equal(1.0f, 1e30f, rdna3, std::numeric_limits<float>::infinity()));
    CHECK(!wmma_zero_cancel_equal(0.0f, 0.0f, rdna3, std::numeric_limits<float>::quiet_NaN()));
    auto bad_eps_arch = rdna3;
    bad_eps_arch.wmma_zero_cancel_ulp_eps = std::numeric_limits<float>::infinity();
    CHECK(!wmma_zero_cancel_equal(1.0f, 1e30f, bad_eps_arch));
    CHECK(plan_wmma_dispatch(64ULL, 1024ULL, 1024ULL, bad_eps_arch, WmmaDType::FP16).status ==
          WmmaPlanStatus::RejectedInvalidArch);
    bad_eps_arch.wmma_zero_cancel_ulp_eps = -1e-6f;
    CHECK(plan_wmma_dispatch(64ULL, 1024ULL, 1024ULL, bad_eps_arch, WmmaDType::FP16).status ==
          WmmaPlanStatus::RejectedInvalidArch);
    const float fmax = (std::numeric_limits<float>::max)();
    CHECK(!wmma_zero_cancel_equal(fmax, -fmax, rdna3));

    // 8b. Non-zero 32-bit tile multiplication wrap-around (0x20000001 * 8 == 8) rejected.
    auto wrap_m_arch = rdna3;
    wrap_m_arch.wmma_m = 0x20000001U;
    CHECK(plan_wmma_dispatch(128ULL, 4096ULL, 4096ULL, wrap_m_arch, WmmaDType::FP16).status ==
          WmmaPlanStatus::RejectedOverflow);

    // 8c. 2U * wmma_n == 0 div-by-zero hazard & huge wave_size threads_per_wg wrap rejected.
    auto huge_n_arch = rdna3;
    huge_n_arch.wmma_n = 0x80000000U;
    CHECK(plan_wmma_dispatch(64ULL, 4096ULL, 4096ULL, huge_n_arch, WmmaDType::FP16).status ==
          WmmaPlanStatus::RejectedOverflow);

    auto huge_wave_arch = rdna3;
    huge_wave_arch.wave_size = 0x40000001U;
    CHECK(plan_wmma_dispatch(64ULL, 4096ULL, 4096ULL, huge_wave_arch, WmmaDType::FP16).status ==
          WmmaPlanStatus::RejectedOverflow);

    // 8d. lds_swizzle_offset with elem_bytes > 4 (e.g. 8-byte FP64/float2) must stay in-row.
    constexpr std::uint32_t kStride = 16U;
    for (std::uint32_t r = 0U; r < 16U; ++r) {
        for (std::uint32_t c = 0U; c < kStride; ++c) {
            const std::uint32_t off = lds_swizzle_offset(r, c, kStride, 8U, 32U);
            CHECK(off == r * kStride + c);
            CHECK(off >= r * kStride && off < (r + 1U) * kStride);
        }
    }
}

}  // namespace

int main() {
    test_arch_presets();
    test_row_count_thresholds();
    test_lds_xor_swizzle();
    test_vgpr_and_lds_guards();
    test_safety_and_fp8_rejection();
    test_gfx11_zero_cancel_tolerance();
    test_dynamic_env_toggle();
    test_adversarial_regressions();

    if (g_failures > 0) {
        std::fprintf(stderr, "rdna3_wmma_tile_planner_test FAILED (%d/%d checks failed)\n",
                     g_failures, g_checks);
        return 1;
    }
    std::printf("rdna3_wmma_tile_planner_test PASSED (%d checks)\n", g_checks);
    return 0;
}
