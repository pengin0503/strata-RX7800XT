// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// Host unit test for Track 2 (Session 11 Part 19 — Wave 5):
//   engine/src/kernels/hip/swift_rdna3_asm_gr_hc_vopd_w5_gfx1101.hpp
//
// Verifies:
//   1. STRATA_SWIFT_ASM_GR_HC_VOPD_W5 default = 1 (ON) and "0" kill-switch.
//   2. rdna3_rsq_f32_nr1 accuracy (<1e-6 rel err across [1e-8, 1e8]).
//   3. VOPD dual-fmac and dual-mul exactness (bit-exact vs std::fmaf and *).
//   4. Zero-LDS Wave32 DPP butterfly sum reduction parity vs FP64 sum.
//   5. Fused 4-stream HC residual mix + RMSNorm parity vs FP64 reference.
//   6. gfx1101 resource budget invariants (0 B LDS, SCR = 0 B, VGPR <= 64).

#include "swift_rdna3_asm_gr_hc_vopd_w5_gfx1101.hpp"

#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace w5 = strata::kernels::swift_asm_gr_hc_vopd_w5;

static uint32_t xorshift32(uint32_t& state) noexcept {
    uint32_t x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

static float rand_uniform(uint32_t& state, float lo, float hi) noexcept {
    const float u = static_cast<float>(xorshift32(state) & 0x00ffffffu) / 16777216.0f;
    return lo + (hi - lo) * u;
}

static void test_env_default_on_and_kill_switch() {
    ::unsetenv("STRATA_SWIFT_ASM_GR_HC_VOPD_W5");
    assert(w5::env_enabled());

    ::setenv("STRATA_SWIFT_ASM_GR_HC_VOPD_W5", "", 1);
    assert(w5::env_enabled());

    ::setenv("STRATA_SWIFT_ASM_GR_HC_VOPD_W5", "1", 1);
    assert(w5::env_enabled());

    ::setenv("STRATA_SWIFT_ASM_GR_HC_VOPD_W5", "0", 1);
    assert(!w5::env_enabled());

    ::setenv("STRATA_SWIFT_ASM_GR_HC_VOPD_W5", "00", 1);
    assert(w5::env_enabled());

    ::unsetenv("STRATA_SWIFT_ASM_GR_HC_VOPD_W5");
    std::printf("[PASS] STRATA_SWIFT_ASM_GR_HC_VOPD_W5 default=1 and \"0\" kill-switch\n");
}

static void test_rsq_f32_nr1_accuracy() {
    double worst_rel_err = 0.0;
    uint32_t rng = 0x1101cafeu;

    // Exact decade powers from 1e-8 to 1e8 + intermediate log-spaced values.
    for (int step = -800; step <= 800; ++step) {
        const double exp10 = static_cast<double>(step) / 100.0;
        const float x = static_cast<float>(std::pow(10.0, exp10));
        const float got = w5::rdna3_rsq_f32_nr1(x);
        const double ref = 1.0 / std::sqrt(static_cast<double>(x));
        const double rel_err = std::fabs(static_cast<double>(got) - ref) / ref;
        assert(std::isfinite(got));
        assert(rel_err < 1e-6);
        if (rel_err > worst_rel_err) worst_rel_err = rel_err;
    }

    // Randomized sweep across full [1e-8, 1e8] log range.
    for (int i = 0; i < 4096; ++i) {
        const float exp10 = rand_uniform(rng, -8.0f, 8.0f);
        const float x = static_cast<float>(std::pow(10.0, static_cast<double>(exp10)));
        const float got = w5::rdna3_rsq_f32_nr1(x);
        const double ref = 1.0 / std::sqrt(static_cast<double>(x));
        const double rel_err = std::fabs(static_cast<double>(got) - ref) / ref;
        assert(std::isfinite(got));
        assert(rel_err < 1e-6);
        if (rel_err > worst_rel_err) worst_rel_err = rel_err;
    }

    std::printf("[PASS] rdna3_rsq_f32_nr1 across [1e-8, 1e8]: max_rel_err=%.3e (<1e-6)\n",
                worst_rel_err);
}

static void test_vopd_dual_primitives_exact() {
    uint32_t rng = 0x780055aau;
    for (int i = 0; i < 2048; ++i) {
        const float a0 = rand_uniform(rng, -16.0f, 16.0f);
        const float b0 = rand_uniform(rng, -16.0f, 16.0f);
        const float c0_init = rand_uniform(rng, -16.0f, 16.0f);
        const float a1 = rand_uniform(rng, -16.0f, 16.0f);
        const float b1 = rand_uniform(rng, -16.0f, 16.0f);
        const float c1_init = rand_uniform(rng, -16.0f, 16.0f);

        float acc0 = c0_init;
        float acc1 = c1_init;
        w5::rdna3_vopd_dual_fmac_f32(acc0, a0, b0, acc1, a1, b1);
        const float ref_fmac0 = std::fmaf(a0, b0, c0_init);
        const float ref_fmac1 = std::fmaf(a1, b1, c1_init);
        assert(std::bit_cast<uint32_t>(acc0) == std::bit_cast<uint32_t>(ref_fmac0));
        assert(std::bit_cast<uint32_t>(acc1) == std::bit_cast<uint32_t>(ref_fmac1));

        float m0 = 0.0f;
        float m1 = 0.0f;
        w5::rdna3_vopd_dual_mul_f32(m0, a0, b0, m1, a1, b1);
        const float ref_mul0 = a0 * b0;
        const float ref_mul1 = a1 * b1;
        assert(std::bit_cast<uint32_t>(m0) == std::bit_cast<uint32_t>(ref_mul0));
        assert(std::bit_cast<uint32_t>(m1) == std::bit_cast<uint32_t>(ref_mul1));
    }
    std::printf("[PASS] rdna3_vopd_dual_fmac_f32 / rdna3_vopd_dual_mul_f32 bit-exact (2048 trials)\n");
}

static void test_wave32_dpp_reduction_parity() {
    uint32_t rng = 0xdeadbeefu;
    double worst_rel_err = 0.0;
    for (int trial = 0; trial < 256; ++trial) {
        std::array<float, w5::kWaveSize> lanes{};
        double ref_sum = 0.0;
        for (int l = 0; l < w5::kWaveSize; ++l) {
            const float v = rand_uniform(rng, 0.0f, 10.0f);
            lanes[static_cast<std::size_t>(l)] = v;
            ref_sum += static_cast<double>(v);
        }
        const auto all_lanes = w5::rdna3_wave32_dpp_butterfly_host(lanes);
        const float lane0 = w5::rdna3_wave32_dpp_sum_f32_host(lanes);
        // All 32 lanes must agree with lane 0 after the 5-stage butterfly.
        for (int l = 0; l < w5::kWaveSize; ++l) {
            assert(std::bit_cast<uint32_t>(all_lanes[static_cast<std::size_t>(l)]) ==
                   std::bit_cast<uint32_t>(lane0));
        }
        const double rel_err = std::fabs(static_cast<double>(lane0) - ref_sum) / ref_sum;
        assert(rel_err < 1e-6);
        if (rel_err > worst_rel_err) worst_rel_err = rel_err;
    }
    std::printf("[PASS] Wave32 zero-LDS DPP butterfly reduction: max_rel_err=%.3e\n",
                worst_rel_err);
}

static void test_4stream_hc_rmsnorm_fp64_parity() {
    constexpr std::array<std::size_t, 3> kDims = {32u, 128u, 2048u};
    uint32_t rng = 0x20261221u;

    for (std::size_t dim : kDims) {
        const std::size_t total = static_cast<std::size_t>(w5::kHcStreams) * dim;
        std::vector<float> residual(total);
        std::vector<float> branch(total);
        std::vector<float> norm_weight(dim);
        std::vector<float> out(total, 0.0f);
        std::array<float, w5::kHcStreams> gates{};

        for (float& v : residual) v = rand_uniform(rng, -2.5f, 2.5f);
        for (float& v : branch) v = rand_uniform(rng, -2.5f, 2.5f);
        for (float& v : norm_weight) v = rand_uniform(rng, 0.25f, 2.0f);
        for (float& g : gates) g = rand_uniform(rng, -1.5f, 1.5f);

        const float eps = w5::kDefaultRmsEps;
        w5::swift_gr_hc_4stream_vopd_w5_host(
            residual.data(), branch.data(), gates.data(),
            norm_weight.data(), out.data(), dim, eps);

        // FP64 reference computation.
        std::vector<double> h_ref(total);
        double ss_ref = 0.0;
        for (int s = 0; s < w5::kHcStreams; ++s) {
            const double gs = static_cast<double>(gates[static_cast<std::size_t>(s)]);
            const std::size_t base = static_cast<std::size_t>(s) * dim;
            for (std::size_t i = 0; i < dim; ++i) {
                const double h = static_cast<double>(residual[base + i]) +
                                 gs * static_cast<double>(branch[base + i]);
                h_ref[base + i] = h;
                ss_ref += h * h;
            }
        }
        const double inv_rms_ref =
            1.0 / std::sqrt(ss_ref / static_cast<double>(total) + static_cast<double>(eps));

        double max_abs_err = 0.0;
        double max_rel_err = 0.0;
        for (int s = 0; s < w5::kHcStreams; ++s) {
            const std::size_t base = static_cast<std::size_t>(s) * dim;
            for (std::size_t i = 0; i < dim; ++i) {
                const double ref_y =
                    h_ref[base + i] * (inv_rms_ref * static_cast<double>(norm_weight[i]));
                const double abs_err = std::fabs(static_cast<double>(out[base + i]) - ref_y);
                const double denom = std::max(std::fabs(ref_y), 1e-6);
                const double rel_err = abs_err / denom;
                if (abs_err > max_abs_err) max_abs_err = abs_err;
                if (rel_err > max_rel_err) max_rel_err = rel_err;
                assert(abs_err < 1e-5);
            }
        }
        std::printf("[PASS] 4-stream HC residual+RMSNorm dim=%zu vs FP64: max_abs=%.3e max_rel=%.3e\n",
                    dim, max_abs_err, max_rel_err);
    }
}

static void test_resource_budgets() {
    static_assert(w5::kWaveSize == 32);
    static_assert(w5::kHcStreams == 4);
    static_assert(w5::kLdsBytes == 0u);
    static_assert(w5::kScratchBytes == 0u);
    static_assert(w5::kTargetMaxVgpr <= 64);
    std::printf("[PASS] gfx1101 budgets: LDS=%zu B SCR=%zu B VGPR<=%d Wave=%d\n",
                w5::kLdsBytes, w5::kScratchBytes, w5::kTargetMaxVgpr, w5::kWaveSize);
}

int main() {
    test_env_default_on_and_kill_switch();
    test_rsq_f32_nr1_accuracy();
    test_vopd_dual_primitives_exact();
    test_wave32_dpp_reduction_parity();
    test_4stream_hc_rmsnorm_fp64_parity();
    test_resource_budgets();
    std::printf("ALL_TESTS_PASSED: swift_rdna3_asm_gr_hc_vopd_w5\n");
    return 0;
}
