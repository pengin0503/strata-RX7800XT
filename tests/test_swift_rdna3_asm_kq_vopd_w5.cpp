// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// Unit tests for Track 1 (Session 11 Part 19 — Wave 5 RDNA3 gfx1101 Inline-ASM
// KQ Dual-Row VOPD + v_dot4_i32_iu8 Optimization).

#include "swift_rdna3_asm_kq_vopd_w5_gfx1101.hpp"

#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace w5 = strata::kernels::swift_rdna3_asm_kq_vopd_w5;

namespace {

int32_t pack_i8x4(int8_t b0, int8_t b1, int8_t b2, int8_t b3) noexcept {
    const uint32_t u =
        (static_cast<uint32_t>(static_cast<uint8_t>(b0)) << 0u) |
        (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8u) |
        (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16u) |
        (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24u);
    return static_cast<int32_t>(u);
}

void assert_eq_f32_0ulp(float got, float expected, const char* label) {
    const uint32_t g = std::bit_cast<uint32_t>(got);
    const uint32_t e = std::bit_cast<uint32_t>(expected);
    if (g != e) {
        std::fprintf(stderr, "FAIL [%s]: got=%.9g (0x%08x) expected=%.9g (0x%08x)\n",
                     label, got, g, expected, e);
        std::abort();
    }
}

void test_env_default_on_and_kill_switch() {
    // Unset -> default ON (1)
    unsetenv("STRATA_SWIFT_ASM_KQ_VOPD_W5");
    w5::reset_swift_rdna3_asm_kq_vopd_w5_env_cache_for_test();
    assert(w5::swift_rdna3_asm_kq_vopd_w5_enabled());

    // Kill-switch "0" -> disabled
    setenv("STRATA_SWIFT_ASM_KQ_VOPD_W5", "0", 1);
    w5::reset_swift_rdna3_asm_kq_vopd_w5_env_cache_for_test();
    assert(!w5::swift_rdna3_asm_kq_vopd_w5_enabled());

    // Explicit "1" -> enabled
    setenv("STRATA_SWIFT_ASM_KQ_VOPD_W5", "1", 1);
    w5::reset_swift_rdna3_asm_kq_vopd_w5_env_cache_for_test();
    assert(w5::swift_rdna3_asm_kq_vopd_w5_enabled());

    // Empty string -> default ON (1)
    setenv("STRATA_SWIFT_ASM_KQ_VOPD_W5", "", 1);
    w5::reset_swift_rdna3_asm_kq_vopd_w5_env_cache_for_test();
    assert(w5::swift_rdna3_asm_kq_vopd_w5_enabled());

    unsetenv("STRATA_SWIFT_ASM_KQ_VOPD_W5");
    w5::reset_swift_rdna3_asm_kq_vopd_w5_env_cache_for_test();
    std::printf("[PASS] env_default_on_and_kill_switch\n");
}

void test_rdna3_sdot4_iu8() {
    // Basic positive dot4
    assert(w5::rdna3_sdot4_iu8(pack_i8x4(1, 2, 3, 4), pack_i8x4(5, 6, 7, 8), 0) == 70);
    // Non-zero accumulator
    assert(w5::rdna3_sdot4_iu8(pack_i8x4(1, 2, 3, 4), pack_i8x4(5, 6, 7, 8), -10) == 60);
    // INT8_MIN * INT8_MIN edge case: (-128) * (-128) * 4 = 65536
    const int32_t all_min = pack_i8x4(-128, -128, -128, -128);
    const int32_t all_max = pack_i8x4(127, 127, 127, 127);
    assert(w5::rdna3_sdot4_iu8(all_min, all_min, 0) == 65536);
    assert(w5::rdna3_sdot4_iu8(all_min, all_min, 100) == 65636);
    // INT8_MIN * INT8_MAX edge case: (-128) * 127 * 4 = -65024
    assert(w5::rdna3_sdot4_iu8(all_min, all_max, 0) == -65024);
    // Mixed signs
    assert(w5::rdna3_sdot4_iu8(pack_i8x4(-128, 15, -3, 127), pack_i8x4(1, -2, -4, -1), 7) ==
           (-128 - 30 + 12 - 127 + 7));
    // 32-bit wrap-around check (no UB)
    assert(w5::rdna3_sdot4_iu8(pack_i8x4(1, 0, 0, 0), pack_i8x4(1, 0, 0, 0),
                               std::numeric_limits<int32_t>::max()) ==
           std::numeric_limits<int32_t>::min());
    std::printf("[PASS] rdna3_sdot4_iu8\n");
}

void test_rdna3_vopd_dual_fmac_f32() {
    float acc0 = 1.5f;
    float acc1 = -2.25f;
    const float a0 = 3.25f, b0 = -4.5f;
    const float a1 = -0.75f, b1 = 8.125f;

    w5::rdna3_vopd_dual_fmac_f32(acc0, a0, b0, acc1, a1, b1);
    assert_eq_f32_0ulp(acc0, std::fmaf(a0, b0, 1.5f), "dual_fmac_row0");
    assert_eq_f32_0ulp(acc1, std::fmaf(a1, b1, -2.25f), "dual_fmac_row1");

    // Second issue chaining
    w5::rdna3_vopd_dual_fmac_f32(acc0, 0.5f, 2.0f, acc1, -1.0f, 3.0f);
    assert_eq_f32_0ulp(acc0, std::fmaf(0.5f, 2.0f, std::fmaf(a0, b0, 1.5f)), "dual_fmac_chain0");
    assert_eq_f32_0ulp(acc1, std::fmaf(-1.0f, 3.0f, std::fmaf(a1, b1, -2.25f)), "dual_fmac_chain1");
    std::printf("[PASS] rdna3_vopd_dual_fmac_f32\n");
}

void test_rdna3_perm_b32() {
    const uint32_t lo = 0x44332211u;
    const uint32_t hi = 0x88776655u;

    assert(w5::rdna3_perm_b32(hi, lo, 0x03020100u) == lo);
    assert(w5::rdna3_perm_b32(hi, lo, 0x07060504u) == hi);
    assert(w5::rdna3_perm_b32(hi, lo, 0x00010203u) == 0x11223344u);
    assert(w5::rdna3_perm_b32(hi, lo, 0x07040300u) == 0x88554411u);
    // Constant 0x00 (sel=0x0C) and 0xFF (sel=0x0D)
    assert(w5::rdna3_perm_b32(hi, lo, 0x0D0C0401u) == 0xFF005522u);
    // Sign-extension selectors 0x08..0x0B on bytes 1,3,5,7 (0x22+, 0x44+, 0x66+, 0x88-)
    assert(w5::rdna3_perm_b32(hi, lo, 0x0B0A0908u) == 0xFF000000u);
    // All selector bytes, at all four output positions, on mixed-sign input.
    constexpr uint32_t mx_lo = 0x017F8002u, mx_hi = 0x80020381u;
    constexpr uint8_t bytes[] = {0x02, 0x80, 0x7F, 0x01, 0x81, 0x03, 0x02, 0x80};
    for (uint32_t s = 0; s < 256; ++s) {
        const uint32_t expected = s < 8 ? bytes[s] : s < 12 ?
            ((bytes[2 * (s - 8) + 1] & 0x80u) ? 255u : 0u) : (s == 12 ? 0u : 255u);
        for (unsigned lane = 0; lane < 4; ++lane) {
            const uint32_t shift = 8u * lane;
            const uint32_t selectors = (0x0C0C0C0Cu & ~(0xFFu << shift)) | (s << shift);
            assert(w5::rdna3_perm_b32(mx_hi, mx_lo, selectors) == (expected << shift));
        }
    }
    std::printf("[PASS] rdna3_perm_b32\n");
}

void test_rdna3_wave32_dpp_sum_f32() {
    // Scalar host fallback passes value through cleanly
    assert_eq_f32_0ulp(w5::rdna3_wave32_dpp_sum_f32(3.75f), 3.75f, "dpp_scalar_passthrough");

    // Uniform lanes: 32 * 1.25 = 40.0
    std::array<float, w5::kWaveSize> lanes{};
    lanes.fill(1.25f);
    assert_eq_f32_0ulp(w5::rdna3_wave32_dpp_sum_f32_emulated(lanes), 40.0f, "dpp_uniform");

    // Ramp 0..31: sum = 496.0
    for (int i = 0; i < w5::kWaveSize; ++i) {
        lanes[static_cast<std::size_t>(i)] = static_cast<float>(i);
    }
    assert_eq_f32_0ulp(w5::rdna3_wave32_dpp_sum_f32_emulated(lanes), 496.0f, "dpp_ramp");

    // Single hot lane tests at row boundaries (0, 15, 16, 31)
    for (int hot : {0, 15, 16, 31}) {
        lanes.fill(0.0f);
        lanes[static_cast<std::size_t>(hot)] = 7.5f;
        assert_eq_f32_0ulp(w5::rdna3_wave32_dpp_sum_f32_emulated(lanes), 7.5f, "dpp_single_hot");
    }
    std::printf("[PASS] rdna3_wave32_dpp_sum_f32\n");
}

uint16_t f32_to_f16_simple(float f) noexcept {
    // Exact helper for small representable binary test constants
    const uint32_t bits = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits >> 23u) & 0xFFu) - 127 + 15;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (f == 0.0f) {
        return static_cast<uint16_t>(sign);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | (mant >> 13u));
}

void run_gemv_parity_case(int n_rows, int n_sb_per_row, const char* label) {
    std::vector<w5::BlockQ4K> w(static_cast<std::size_t>(n_rows * n_sb_per_row));
    std::vector<w5::BlockQ8_1> x(static_cast<std::size_t>(n_sb_per_row * w5::kSubblocksPerSuperblock));
    std::vector<float> y_w5(static_cast<std::size_t>(n_rows), 0.0f);
    std::vector<float> y_ref(static_cast<std::size_t>(n_rows), 0.0f);

    uint32_t rng = 0x12345678u + static_cast<uint32_t>(n_rows * 31 + n_sb_per_row * 17);
    auto next_u32 = [&]() noexcept {
        rng = rng * 1664525u + 1013904223u;
        return rng;
    };

    for (auto& blk : w) {
        blk.d = f32_to_f16_simple(0.0625f * static_cast<float>(1 + (next_u32() % 4)));
        blk.dmin = f32_to_f16_simple(0.03125f * static_cast<float>(1 + (next_u32() % 4)));
        for (uint8_t& sc : blk.scales) {
            sc = static_cast<uint8_t>(next_u32() & 0xFFu);
        }
        for (uint8_t& q : blk.qs) {
            q = static_cast<uint8_t>(next_u32() & 0xFFu);
        }
    }

    for (std::size_t idx = 0; idx < x.size(); ++idx) {
        auto& xb = x[idx];
        const float xd = 0.03125f * static_cast<float>(1 + (next_u32() % 3));
        xb.d = f32_to_f16_simple(xd);
        int32_t sum_q = 0;
        for (std::size_t k = 0; k < 32; ++k) {
            int8_t v = static_cast<int8_t>(static_cast<int>(next_u32() % 256u) - 128);
            if (idx == 0 && k == 0) {
                v = -128; // explicit INT8_MIN coverage
            }
            xb.qs[k] = v;
            sum_q += static_cast<int32_t>(v);
        }
        // Keep s finite in simple fp16 range
        const float xs = static_cast<float>(sum_q) * xd * 0.0f +
                         0.25f * static_cast<float>((static_cast<int>(next_u32() % 17) - 8));
        xb.s = f32_to_f16_simple(xs);
    }

    w5::swift_kq_vopd_asm_w5_host(w.data(), x.data(), y_w5.data(), n_rows, n_sb_per_row);
    w5::swift_kq_scalar_ref_host(w.data(), x.data(), y_ref.data(), n_rows, n_sb_per_row);

    for (int r = 0; r < n_rows; ++r) {
        assert_eq_f32_0ulp(y_w5[static_cast<std::size_t>(r)],
                           y_ref[static_cast<std::size_t>(r)], label);
    }
    std::printf("[PASS] gemv_0ulp_parity_%s (rows=%d, sb=%d)\n", label, n_rows, n_sb_per_row);
}

}  // namespace

int main() {
    static_assert(w5::kRowsPerWarp == 2);
    static_assert(w5::kMacsPerWavePerDot4Inst == 128);
    static_assert(w5::kLdsBytes == 0);
    static_assert(w5::kScratchBytes == 0);
    static_assert(w5::kDefaultEnabled);

    test_env_default_on_and_kill_switch();
    test_rdna3_sdot4_iu8();
    test_rdna3_vopd_dual_fmac_f32();
    test_rdna3_perm_b32();
    test_rdna3_wave32_dpp_sum_f32();
    run_gemv_parity_case(8, 3, "even");
    run_gemv_parity_case(5, 2, "odd");
    run_gemv_parity_case(1, 1, "single_row");

    std::printf("ALL WAVE 5 TRACK 1 TESTS PASSED\n");
    return 0;
}
