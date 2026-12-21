// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_rdna3_w9_gelu_erfc_tail_fastmod.cpp
// Unit tests for Track 8 (Wave 9 / Session 11 Part 23):
//   rdna3_w9_gelu_erfc_tail_fastmod_gfx1101.hpp

#include "../engine/src/kernels/hip/rdna3_w9_gelu_erfc_tail_fastmod_gfx1101.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace w9 = strata::kernels::w9_gelu_erfc_fastmod;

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

static double gelu_exact_fp64(double x) {
    static constexpr double kInvSqrt2D = 0.70710678118654752440084436210485;
    return 0.5 * x * std::erfc(-x * kInvSqrt2D);
}

static void test_budgets_policy_and_env_switch() {
    check(w9::kWaveSize == 32, "budget: Wave32");
    check(w9::kGfx1101Cus == 60, "budget: 60 CUs");
    check(w9::kExtraLdsBytes == 0u, "budget: 0 B extra LDS");
    check(w9::kScratchBytes == 0u, "budget: 0 B scratch");
    check(w9::kGroupQHeadsOnRdna3 == false, "policy: kGroupQHeadsOnRdna3 == false");

    unsetenv("STRATA_W9_GELU_ERFC_FASTMOD");
    check(w9::env_enabled() == true, "env: unset defaults ON");

    setenv("STRATA_W9_GELU_ERFC_FASTMOD", "", 1);
    check(w9::env_enabled() == true, "env: empty defaults ON");

    setenv("STRATA_W9_GELU_ERFC_FASTMOD", "1", 1);
    check(w9::env_enabled() == true, "env: '1' enables");

    setenv("STRATA_W9_GELU_ERFC_FASTMOD", "0", 1);
    check(w9::env_enabled() == false, "env: '0' disables (kill-switch)");

    // Verify kill-switch actually switches GELU to naive path at x = -10.0f
    const float got_disabled = w9::rdna3_gelu_exact_w9(-10.0f);
    const float got_naive = w9::rdna3_gelu_exact_naive_w9(-10.0f);
    check(got_disabled == got_naive && got_naive == 0.0f,
          "kill-switch: STRATA_W9_GELU_ERFC_FASTMOD=0 selects naive cancelling GELU");

    unsetenv("STRATA_W9_GELU_ERFC_FASTMOD");
    const float got_enabled = w9::rdna3_gelu_exact_w9(-10.0f);
    check(got_enabled < 0.0f,
          "kill-switch: default ON selects cancellation-free erfcf tail at x = -10.0f");
}

static void test_gelu_exact_no_cancel() {
    double max_rel_err_tail = 0.0;
    double max_rel_err_main = 0.0;
    bool all_tail_ok = true;
    bool all_main_ok = true;

    // 1. Deep negative tail: x in [-10.0, -5.54) in 0.01 steps
    for (int i = -1000; i < -554; ++i) {
        const float x = static_cast<float>(i) * 0.01f;
        const float got = w9::rdna3_gelu_exact_no_cancel_w9(x);
        const double ref = gelu_exact_fp64(static_cast<double>(x));
        const double rel = std::fabs(static_cast<double>(got) - ref) / std::fabs(ref);
        if (rel > max_rel_err_tail) max_rel_err_tail = rel;
        if (!(rel <= 1e-5)) all_tail_ok = false;
    }

    // 2. Specific x = -10.0f check vs naive 1 + erff
    const float x10 = -10.0f;
    const float got10 = w9::rdna3_gelu_exact_no_cancel_w9(x10);
    const float naive10 = w9::rdna3_gelu_exact_naive_w9(x10);
    const double ref10 = gelu_exact_fp64(static_cast<double>(x10));
    const double rel10 = std::fabs(static_cast<double>(got10) - ref10) / std::fabs(ref10);

    // 3. Threshold crossing and main domain:
    //    - [-5.54, -3.0): fast 1+erff branch keeps tiny absolute error (<= 2e-7)
    //      while avoiding erfcf except where naive erff collapses (< 1e-7 / x < -5.54).
    //    - [-3.0, +10.0]: full-precision main domain (rel_err <= 1e-5).
    double max_abs_err_band = 0.0;
    double max_rel_err_band = 0.0;
    bool all_band_ok = true;
    for (int i = -277; i <= 500; ++i) {
        const float x = static_cast<float>(i) * 0.02f;
        const float got = w9::rdna3_gelu_exact_no_cancel_w9(x);
        const double ref = gelu_exact_fp64(static_cast<double>(x));
        const double abs_e = std::fabs(static_cast<double>(got) - ref);
        if (x < -3.0f) {
            const double rel = abs_e / std::fabs(ref);
            if (abs_e > max_abs_err_band) max_abs_err_band = abs_e;
            if (rel > max_rel_err_band) max_rel_err_band = rel;
            if (!(abs_e <= 2e-7)) all_band_ok = false;
        } else if (std::fabs(ref) > 1e-12) {
            const double rel = abs_e / std::fabs(ref);
            if (rel > max_rel_err_main) max_rel_err_main = rel;
            if (!(rel <= 1e-5)) all_main_ok = false;
        } else {
            if (!(abs_e <= 1e-12)) all_main_ok = false;
        }
    }

    // Exact zero check
    check(w9::rdna3_gelu_exact_no_cancel_w9(0.0f) == 0.0f, "gelu: exact 0.0 at x = 0");
    check(all_tail_ok, "gelu: tail [-10.0, -5.54) rel_err <= 1e-5 vs FP64");
    check(rel10 <= 1e-5, "gelu: x = -10.0f rel_err <= 1e-5 vs FP64");
    check(naive10 == 0.0f && got10 != 0.0f,
          "gelu: naive 1+erff zeroes out at x = -10.0f while erfcf tail stays nonzero");
    check(all_band_ok, "gelu: transition [-5.54, -3.0) abs_err <= 2e-7 vs FP64");
    check(all_main_ok, "gelu: main [-3.0, +10.0] rel_err <= 1e-5 vs FP64");

    std::printf("[METRIC] gelu_max_rel_err_tail=%.3e gelu_max_abs_err_band=%.3e "
                "gelu_max_rel_err_band=%.3e gelu_max_rel_err_main=%.3e "
                "gelu_x-10_got=%.6e gelu_x-10_ref=%.6e gelu_x-10_rel=%.3e naive_x-10=%.1f\n",
                max_rel_err_tail, max_abs_err_band, max_rel_err_band, max_rel_err_main,
                static_cast<double>(got10), ref10, rel10, static_cast<double>(naive10));
}

static void test_fastmodulo_exhaustive() {
    bool all_ok = true;
    uint64_t checked = 0u;
    for (uint32_t d = 1u; d <= 256u; ++d) {
        const w9::FastModuloU32 fm = w9::FastModuloU32::make(d);
        for (uint32_t n = 0u; n <= 100000u; ++n) {
            const uint32_t q = fm.div(n);
            const uint32_t r = fm.mod(n);
            if (q != n / d || r != n % d) {
                all_ok = false;
                std::fprintf(stderr,
                             "[FAIL] FastModuloU32 mismatch d=%u n=%u got=(%u,%u) ref=(%u,%u)\n",
                             d, n, q, r, n / d, n % d);
                goto done_loop;
            }
            ++checked;
        }
    }
done_loop:
    check(all_ok, "FastModuloU32: exact div/mod for d=1..256, n=0..100000");

    // High-range uint32_t boundary checks
    bool high_ok = true;
    const uint32_t high_vals[] = {
        0x7FFFFFFEu, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFEu, 0xFFFFFFFFu
    };
    const uint32_t high_divs[] = {1u, 2u, 3u, 7u, 16u, 32u, 64u, 127u, 255u, 256u};
    for (uint32_t d : high_divs) {
        const w9::FastModuloU32 fm = w9::FastModuloU32::make(d);
        for (uint32_t n : high_vals) {
            if (fm.div(n) != n / d || fm.mod(n) != n % d) {
                high_ok = false;
            }
        }
    }
    check(high_ok, "FastModuloU32: exact div/mod at uint32_t high boundaries");
    std::printf("[METRIC] fastmodulo_pairs_checked=%llu\n",
                static_cast<unsigned long long>(checked));
}

static void test_padded_qhead_wrapper() {
    // Representative GQA geometry: n_head_q=32, n_head_kv=8 (q_per_kv=4), padded to 40
    const w9::PaddedQHeadMap map = w9::PaddedQHeadMap::make(32u, 8u);
    check(w9::PaddedQHeadMap::kGroupQHeads == false, "PaddedQHeadMap: kGroupQHeads == false");

    bool wrap_ok = true;
    for (uint32_t i = 0u; i < 64u; ++i) {
        const w9::WrappedQHead fast = w9::rdna3_wrap_padded_qhead_w9(i, map, true);
        const w9::WrappedQHead ref = w9::rdna3_wrap_padded_qhead_w9(i, map, false);
        if (fast.q_head != (i % 32u) || fast.kv_head != ((i % 32u) / 4u) ||
            fast.in_bounds != (i < 32u) || fast.grouped != false ||
            fast.q_head != ref.q_head || fast.kv_head != ref.kv_head ||
            fast.in_bounds != ref.in_bounds) {
            wrap_ok = false;
        }
    }
    check(wrap_ok, "rdna3_wrap_padded_qhead_w9: exact wrap + kv_head + in_bounds + ungrouped");

    // Odd non-power-of-2 Q-head count: n_head_q=28, n_head_kv=4 (q_per_kv=7)
    const w9::PaddedQHeadMap map_odd = w9::PaddedQHeadMap::make(28u, 4u);
    bool odd_ok = true;
    for (uint32_t i = 0u; i < 96u; ++i) {
        const w9::WrappedQHead fast = w9::rdna3_wrap_padded_qhead_w9(i, map_odd, true);
        if (fast.q_head != (i % 28u) || fast.kv_head != ((i % 28u) / 7u) ||
            fast.in_bounds != (i < 28u) || fast.grouped != false) {
            odd_ok = false;
        }
    }
    check(odd_ok, "rdna3_wrap_padded_qhead_w9: exact wrap for non-pow2 (28 Q / 4 KV)");
}

int main() {
    test_budgets_policy_and_env_switch();
    test_gelu_exact_no_cancel();
    test_fastmodulo_exhaustive();
    test_padded_qhead_wrapper();

    std::printf("PASS=%d FAIL=%d\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
