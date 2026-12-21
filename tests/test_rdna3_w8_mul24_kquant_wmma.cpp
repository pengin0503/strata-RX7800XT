// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_rdna3_w8_mul24_kquant_wmma.cpp
// Unit tests for Track 1 (Wave 8 / Session 11 Part 22):
//   rdna3_w8_mul24_kquant_wmma_gfx1101.hpp

#include "../engine/src/kernels/hip/rdna3_w8_mul24_kquant_wmma_gfx1101.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

namespace w8 = strata::kernels::w8_mul24_kquant_wmma;

static int g_passed = 0;
static int g_failed = 0;

static void check(bool cond, const char* name) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "[FAIL] %s\n", name);
    }
}

static bool float_bit_equal(float a, float b) {
    uint32_t ua = 0u;
    uint32_t ub = 0u;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

static void test_budgets_and_env_switch() {
    check(w8::kWaveSize == 32, "budget: Wave32");
    check(w8::kGfx1101Cus == 60, "budget: 60 CUs");
    check(w8::kExtraLdsBytes == 0u, "budget: 0 B extra LDS");
    check(w8::kScratchBytes == 0u, "budget: 0 B scratch");

    unsetenv("STRATA_W8_MUL24_KQUANT_WMMA");
    check(w8::env_enabled() == true, "env: unset defaults ON");

    setenv("STRATA_W8_MUL24_KQUANT_WMMA", "", 1);
    check(w8::env_enabled() == true, "env: empty defaults ON");

    setenv("STRATA_W8_MUL24_KQUANT_WMMA", "1", 1);
    check(w8::env_enabled() == true, "env: '1' enables");

    setenv("STRATA_W8_MUL24_KQUANT_WMMA", "0", 1);
    check(w8::env_enabled() == false, "env: '0' disables (kill-switch)");

    unsetenv("STRATA_W8_MUL24_KQUANT_WMMA");
}

static void test_exhaustive_kquant_worst_case_bounds() {
    // 1. Q4_K exhaustive corners: dot in {-61440, -1, 0, 1, 61440}, scale in [0..63]
    bool q4k_ok = true;
    const int32_t q4k_dots[] = {-61440, -32768, -1, 0, 1, 32768, 61440};
    for (int32_t dot : q4k_dots) {
        for (int32_t sc = 0; sc <= 63; ++sc) {
            const int32_t ref = dot * sc;
            const int32_t got_mul = w8::rdna3_mul_i32_i24(dot, sc);
            const uint32_t got_umul = (dot >= 0)
                                          ? w8::rdna3_mul_u32_u24(static_cast<uint32_t>(dot),
                                                                  static_cast<uint32_t>(sc))
                                          : static_cast<uint32_t>(ref);
            const int32_t got_mad = w8::rdna3_mad_i32_i24(dot, sc, -12345);
            if (got_mul != ref) q4k_ok = false;
            if (dot >= 0 && got_umul != static_cast<uint32_t>(ref)) q4k_ok = false;
            if (got_mad != ref - 12345) q4k_ok = false;
        }
    }
    check(q4k_ok, "exhaustive Q4_K bounds: mul_i24 / mul_u24 / mad_i24 bit-exact vs 32-bit");

    // 2. Q5_K exhaustive corners: dot in {-126976, -1, 0, 1, 126976}, scale in [0..63]
    bool q5k_ok = true;
    const int32_t q5k_dots[] = {-126976, -65536, -1, 0, 1, 65536, 126976};
    for (int32_t dot : q5k_dots) {
        for (int32_t sc = 0; sc <= 63; ++sc) {
            const int32_t ref = dot * sc;
            const int32_t got = w8::rdna3_mul_i32_i24(dot, sc);
            if (got != ref) q5k_ok = false;
        }
    }
    check(q5k_ok, "exhaustive Q5_K bounds: mul_i24 bit-exact vs 32-bit");

    // 3. Q6_K exhaustive corners: dot in {-65536, -32768, -1, 0, 1, 32768, 65536},
    //    scale in [-128..127] (includes exact signed-24-bit min -8388608 and +8388608)
    bool q6k_ok = true;
    const int32_t q6k_dots[] = {-65536, -32768, -1, 0, 1, 32768, 65536};
    for (int32_t dot : q6k_dots) {
        for (int32_t sc = -128; sc <= 127; ++sc) {
            const int32_t ref = dot * sc;
            const int32_t got_mul = w8::rdna3_mul_i32_i24(dot, sc);
            const int32_t got_mad = w8::rdna3_mad_i32_i24(dot, sc, 7777);
            if (got_mul != ref) q6k_ok = false;
            if (got_mad != ref + 7777) q6k_ok = false;
        }
    }
    check(q6k_ok, "exhaustive Q6_K bounds: mul_i24 / mad_i24 bit-exact across [-128..127] scales");

    // 4. Direct unsigned 24-bit upper edge check
    const uint32_t u_a = 16777215u;  // 2^24 - 1
    const uint32_t u_b = 255u;
    check(w8::rdna3_mul_u32_u24(u_a, u_b) == static_cast<uint32_t>(static_cast<uint64_t>(u_a) * u_b),
          "u24 upper edge: exact low-32 product");

    // 5. Direct signed 24-bit wrap/sign-extension edge check
    check(w8::rdna3_mul_i32_i24(-8388608, 1) == -8388608, "i24 min * 1 exact");
    check(w8::rdna3_mul_i32_i24(8388607, -1) == -8388607, "i24 max * -1 exact");
}

static void test_random_q4k_q6k_16col_verify_matrices() {
    std::mt19937 rng(0x20261222u);
    std::uniform_int_distribution<int32_t> q4k_dot_dist(-61440, 61440);
    std::uniform_int_distribution<int32_t> q4k_sumx_dist(-4096, 4064);
    std::uniform_int_distribution<int> q4k_sc_dist(0, 63);
    std::uniform_int_distribution<int32_t> q6k_dot_dist(-65536, 65536);
    std::uniform_int_distribution<int> q6k_sc_dist(-128, 127);
    std::uniform_real_distribution<float> scale_dist(0.0005f, 0.05f);

    bool q4k_exact = true;
    bool q6k_exact = true;
    constexpr int kTrials = 256;

    for (int t = 0; t < kTrials; ++t) {
        // Q4_K 16-column verify matrix
        {
            std::array<std::array<int32_t, w8::kQ4KNumSubBlocks>, w8::kWmmaVerifyCols> dots{};
            std::array<std::array<int32_t, w8::kQ4KNumSubBlocks>, w8::kWmmaVerifyCols> sumxs{};
            std::array<uint8_t, w8::kQ4KNumSubBlocks> scales{};
            std::array<uint8_t, w8::kQ4KNumSubBlocks> mins{};
            std::array<float, w8::kWmmaVerifyCols> d_x{};
            std::array<float, w8::kWmmaVerifyCols> dmin_x{};
            std::array<float, w8::kWmmaVerifyCols> acc_mul24{};
            std::array<float, w8::kWmmaVerifyCols> acc_ref32{};

            for (std::size_t sb = 0; sb < static_cast<std::size_t>(w8::kQ4KNumSubBlocks); ++sb) {
                scales[sb] = static_cast<uint8_t>(q4k_sc_dist(rng));
                mins[sb] = static_cast<uint8_t>(q4k_sc_dist(rng));
            }
            for (std::size_t c = 0; c < static_cast<std::size_t>(w8::kWmmaVerifyCols); ++c) {
                for (std::size_t sb = 0; sb < static_cast<std::size_t>(w8::kQ4KNumSubBlocks); ++sb) {
                    dots[c][sb] = q4k_dot_dist(rng);
                    sumxs[c][sb] = q4k_sumx_dist(rng);
                }
                d_x[c] = scale_dist(rng);
                dmin_x[c] = scale_dist(rng);
                acc_mul24[c] = 0.0f;
                acc_ref32[c] = 0.0f;
            }

            w8::q4k_wmma_verify_16col(dots, sumxs, scales, mins, d_x, dmin_x, acc_mul24, true);
            w8::q4k_wmma_verify_16col(dots, sumxs, scales, mins, d_x, dmin_x, acc_ref32, false);

            for (std::size_t c = 0; c < static_cast<std::size_t>(w8::kWmmaVerifyCols); ++c) {
                if (!float_bit_equal(acc_mul24[c], acc_ref32[c])) q4k_exact = false;
            }
        }

        // Q6_K 16-column verify matrix
        {
            std::array<std::array<int32_t, w8::kQ6KNumSubBlocks>, w8::kWmmaVerifyCols> dots{};
            std::array<int8_t, w8::kQ6KNumSubBlocks> scales{};
            std::array<float, w8::kWmmaVerifyCols> d_x{};
            std::array<float, w8::kWmmaVerifyCols> acc_mul24{};
            std::array<float, w8::kWmmaVerifyCols> acc_ref32{};

            for (std::size_t sb = 0; sb < static_cast<std::size_t>(w8::kQ6KNumSubBlocks); ++sb) {
                scales[sb] = static_cast<int8_t>(q6k_sc_dist(rng));
            }
            for (std::size_t c = 0; c < static_cast<std::size_t>(w8::kWmmaVerifyCols); ++c) {
                for (std::size_t sb = 0; sb < static_cast<std::size_t>(w8::kQ6KNumSubBlocks); ++sb) {
                    dots[c][sb] = q6k_dot_dist(rng);
                }
                d_x[c] = scale_dist(rng);
                acc_mul24[c] = 0.0f;
                acc_ref32[c] = 0.0f;
            }

            w8::q6k_wmma_verify_16col(dots, scales, d_x, acc_mul24, true);
            w8::q6k_wmma_verify_16col(dots, scales, d_x, acc_ref32, false);

            for (std::size_t c = 0; c < static_cast<std::size_t>(w8::kWmmaVerifyCols); ++c) {
                if (!float_bit_equal(acc_mul24[c], acc_ref32[c])) q6k_exact = false;
            }
        }
    }

    check(q4k_exact, "Q4_K 16-col verify matrix (256 trials): bit-exact vs 32-bit multiply");
    check(q6k_exact, "Q6_K 16-col verify matrix (256 trials): bit-exact vs 32-bit multiply");
}

int main() {
    test_budgets_and_env_switch();
    test_exhaustive_kquant_worst_case_bounds();
    test_random_q4k_q6k_16col_verify_matrices();

    std::printf("[SUMMARY] passed=%d failed=%d\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
