// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Unit tests for Track 6 Wave 6 DFlash-2 Drafter RDNA3 gfx1101 Inline-ASM header.

#include "glimmer_rdna3_asm_df2_draft_w6_gfx1101.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

namespace w6 = strata::glimmer::rdna3_df2_draft_w6;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++g_failures;
    }
}

void test_env_and_invariants() {
    static_assert(w6::kWaveSize == 32U);
    static_assert(w6::kNumCus == 60U);
    static_assert(w6::kScratchBytes == 0U);
    static_assert(w6::kLdsBytes == 0U);

    // Default-ON parser checks
    check(w6::parse_asm_df2_draft_w6_env(nullptr), "nullptr defaults to enabled");
    check(w6::parse_asm_df2_draft_w6_env(""), "empty string defaults to enabled");
    check(w6::parse_asm_df2_draft_w6_env("1"), "'1' enables");
    check(!w6::parse_asm_df2_draft_w6_env("0"), "'0' disables");

    // Process env checks
    unsetenv("STRATA_GLIMMER_ASM_DF2_DRAFT_W6");
    check(w6::is_asm_df2_draft_w6_enabled(), "unset env defaults to 1 (ON)");

    setenv("STRATA_GLIMMER_ASM_DF2_DRAFT_W6", "0", 1);
    check(!w6::is_asm_df2_draft_w6_enabled(), "env='0' disables W6");

    setenv("STRATA_GLIMMER_ASM_DF2_DRAFT_W6", "1", 1);
    check(w6::is_asm_df2_draft_w6_enabled(), "env='1' enables W6");

    unsetenv("STRATA_GLIMMER_ASM_DF2_DRAFT_W6");
}

void test_rope_pair_accuracy_and_norm() {
    std::mt19937 rng(20261221U);
    std::uniform_real_distribution<float> dist_x(-8.0F, 8.0F);
    std::uniform_real_distribution<double> dist_theta(-6.283185307179586, 6.283185307179586);

    double max_err = 0.0;
    double max_norm_err = 0.0;

    for (int i = 0; i < 4096; ++i) {
        const float x0 = dist_x(rng);
        const float x1 = dist_x(rng);
        const double theta = dist_theta(rng);
        const float c = static_cast<float>(std::cos(theta));
        const float s = static_cast<float>(std::sin(theta));

        float o0 = 0.0F;
        float o1 = 0.0F;
        w6::rdna3_vopd_rope_pair_f32(x0, x1, c, s, o0, o1);

        const double ref0 = static_cast<double>(x0) * static_cast<double>(c) -
                            static_cast<double>(x1) * static_cast<double>(s);
        const double ref1 = static_cast<double>(x0) * static_cast<double>(s) +
                            static_cast<double>(x1) * static_cast<double>(c);

        max_err = std::max(max_err, std::abs(static_cast<double>(o0) - ref0));
        max_err = std::max(max_err, std::abs(static_cast<double>(o1) - ref1));

        const double in_norm = std::hypot(static_cast<double>(x0), static_cast<double>(x1));
        const double out_norm = std::hypot(static_cast<double>(o0), static_cast<double>(o1));
        const double ref_norm = std::hypot(ref0, ref1);
        const double norm_err = std::abs(out_norm - in_norm) / std::max(1.0, in_norm);
        const double norm_vs_ref = std::abs(out_norm - ref_norm) / std::max(1.0, ref_norm);
        max_norm_err = std::max(max_norm_err, std::max(norm_err, norm_vs_ref));

        // Round-trip rotation by -theta
        float r0 = 0.0F;
        float r1 = 0.0F;
        w6::rdna3_vopd_rope_pair_f32(o0, o1, c, -s, r0, r1);
        check(std::abs(static_cast<double>(r0) - static_cast<double>(x0)) < 1e-4,
              "RoPE round-trip x0");
        check(std::abs(static_cast<double>(r1) - static_cast<double>(x1)) < 1e-4,
              "RoPE round-trip x1");
    }

    // Exact 0-radian identity and 90-degree rotation
    float o0 = 0.0F;
    float o1 = 0.0F;
    w6::rdna3_vopd_rope_pair_f32(3.5F, -2.25F, 1.0F, 0.0F, o0, o1);
    check(o0 == 3.5F && o1 == -2.25F, "RoPE 0-radian identity");

    w6::rdna3_vopd_rope_pair_f32(3.5F, -2.25F, 0.0F, 1.0F, o0, o1);
    check(o0 == 2.25F && o1 == 3.5F, "RoPE 90-degree rotation");

    check(max_err < 1e-6, "RoPE rotation max error < 1e-6");
    check(max_norm_err < 1e-6, "RoPE L2-norm preservation < 1e-6");
    std::cout << "RoPE max_err=" << max_err << " max_norm_err=" << max_norm_err << "\n";
}

void test_swiglu_accuracy_vs_fp64() {
    double max_rel_err = 0.0;
    double max_abs_err = 0.0;

    // Dense sweep over typical activation range
    for (int gi = -2000; gi <= 2000; gi += 5) {
        const float gate = static_cast<float>(gi) * 0.01F;
        const float up = (gi % 2 == 0) ? 1.75F : -0.875F;
        const float got = w6::rdna3_df2_swiglu_fast_f32(gate, up);

        const double gd = static_cast<double>(gate);
        const double ud = static_cast<double>(up);
        const double ref = (gd / (1.0 + std::exp(-gd))) * ud;
        const double abs_err = std::abs(static_cast<double>(got) - ref);
        const double rel_err = abs_err / std::max(1.0, std::abs(ref));
        max_abs_err = std::max(max_abs_err, abs_err);
        max_rel_err = std::max(max_rel_err, rel_err);
    }

    // Extreme clamp values
    check(w6::rdna3_df2_swiglu_fast_f32(-100.0F, 3.0F) == 0.0F, "SwiGLU large negative == 0");
    check(w6::rdna3_df2_swiglu_fast_f32(100.0F, 3.0F) == 300.0F, "SwiGLU large positive == gate*up");
    check(w6::rdna3_df2_swiglu_fast_f32(0.0F, 5.0F) == 0.0F, "SwiGLU zero gate == 0");

    check(max_rel_err < 2e-6, "SwiGLU accuracy vs FP64 < 2e-6");
    std::cout << "SwiGLU max_abs_err=" << max_abs_err << " max_rel_err=" << max_rel_err << "\n";
}

int32_t scalar_q4k_dot8_ref(int32_t acc, uint32_t q_nibbles, const int8_t a[8]) {
    int32_t sum = acc;
    for (int i = 0; i < 8; ++i) {
        const int32_t w = static_cast<int32_t>((q_nibbles >> (i * 4)) & 0xFU);
        sum += static_cast<int32_t>(a[i]) * w;
    }
    return sum;
}

void test_q4k_nibble_dot4_exact_parity() {
    std::mt19937 rng(0xC0FFEE6U);
    std::uniform_int_distribution<int> dist_i8(-128, 127);
    std::uniform_int_distribution<uint32_t> dist_u4(0U, 15U);

    // Deterministic edge cases
    {
        const uint32_t q_zero = w6::pack_8xu4(0, 0, 0, 0, 0, 0, 0, 0);
        const int8_t a_neg[8] = {-128, -128, -128, -128, -128, -128, -128, -128};
        const uint32_t lo = w6::pack_4xi8(a_neg[0], a_neg[1], a_neg[2], a_neg[3]);
        const uint32_t hi = w6::pack_4xi8(a_neg[4], a_neg[5], a_neg[6], a_neg[7]);
        check(w6::rdna3_q4k_nibble_dot4_iu8(77, q_zero, lo, hi) == 77, "Q4K zero weights preserve acc");

        const uint32_t q_max = w6::pack_8xu4(15, 15, 15, 15, 15, 15, 15, 15);
        check(w6::rdna3_q4k_nibble_dot4_iu8(0, q_max, lo, hi) == -128 * 15 * 8,
              "Q4K max nibble * -128 exact");

        const int8_t a_pos[8] = {127, 127, 127, 127, 127, 127, 127, 127};
        const uint32_t lo_p = w6::pack_4xi8(a_pos[0], a_pos[1], a_pos[2], a_pos[3]);
        const uint32_t hi_p = w6::pack_4xi8(a_pos[4], a_pos[5], a_pos[6], a_pos[7]);
        check(w6::rdna3_q4k_nibble_dot4_iu8(0, q_max, lo_p, hi_p) == 127 * 15 * 8,
              "Q4K max nibble * +127 exact");
    }

    // Randomized exact parity sweep including running accumulation
    int32_t acc_asm = -123;
    int32_t acc_ref = -123;
    for (int t = 0; t < 2048; ++t) {
        uint8_t w[8]{};
        int8_t a[8]{};
        for (int i = 0; i < 8; ++i) {
            w[i] = static_cast<uint8_t>(dist_u4(rng));
            a[i] = static_cast<int8_t>(dist_i8(rng));
        }
        const uint32_t q = w6::pack_8xu4(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
        const uint32_t lo = w6::pack_4xi8(a[0], a[1], a[2], a[3]);
        const uint32_t hi = w6::pack_4xi8(a[4], a[5], a[6], a[7]);

        const int32_t single_got = w6::rdna3_q4k_nibble_dot4_iu8(0, q, lo, hi);
        const int32_t single_ref = scalar_q4k_dot8_ref(0, q, a);
        check(single_got == single_ref, "Q4K single-word dot4 exact parity");

        acc_asm = w6::rdna3_q4k_nibble_dot4_iu8(acc_asm, q, lo, hi);
        acc_ref = scalar_q4k_dot8_ref(acc_ref, q, a);
        check(acc_asm == acc_ref, "Q4K accumulated dot4 exact parity");
    }
    std::cout << "Q4K dot4 final_acc=" << acc_asm << " (exact parity)\n";
}

void test_host_ref_bundle() {
    constexpr int kN = 16;
    std::vector<float> x0(kN, 1.0F), x1(kN, 2.0F), cs(kN, 0.6F), sn(kN, 0.8F);
    std::vector<float> o0(kN, 0.0F), o1(kN, 0.0F);
    std::vector<float> g(kN, 1.5F), u(kN, -2.0F), sw(kN, 0.0F);
    std::vector<uint32_t> q(kN, w6::pack_8xu4(1, 2, 3, 4, 5, 6, 7, 8));
    std::vector<uint32_t> lo(kN, w6::pack_4xi8(1, 1, 1, 1));
    std::vector<uint32_t> hi(kN, w6::pack_4xi8(1, 1, 1, 1));
    std::vector<int32_t> d(kN, 0);

    w6::glimmer_df2_draft_asm_w6_host_ref(
        x0.data(), x1.data(), cs.data(), sn.data(), o0.data(), o1.data(), kN,
        g.data(), u.data(), sw.data(), kN,
        q.data(), lo.data(), hi.data(), d.data(), kN);

    for (int i = 0; i < kN; ++i) {
        check(std::abs(o0[i] - (1.0F * 0.6F - 2.0F * 0.8F)) < 1e-6F, "bundle RoPE o0");
        check(std::abs(o1[i] - (1.0F * 0.8F + 2.0F * 0.6F)) < 1e-6F, "bundle RoPE o1");
        check(d[i] == 36, "bundle Q4K dot8 sum(1..8)==36");
        check(sw[i] < 0.0F, "bundle SwiGLU sign");
    }
}

}  // namespace

int main() {
    test_env_and_invariants();
    test_rope_pair_accuracy_and_norm();
    test_swiglu_accuracy_vs_fp64();
    test_q4k_nibble_dot4_exact_parity();
    test_host_ref_bundle();

    if (g_failures != 0) {
        std::cerr << "FAILED with " << g_failures << " error(s)\n";
        return 1;
    }
    std::cout << "PASS: test_glimmer_rdna3_asm_df2_draft_w6\n";
    return 0;
}
