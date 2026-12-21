// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_swift_rdna3_asm_bf16_router_w5.cpp
//
// Host verification suite for engine/src/kernels/hip/swift_rdna3_asm_bf16_router_w5_gfx1101.hpp:
//   1. STRATA_SWIFT_ASM_BF16_ROUTER_W5 default = 1 (ON) and exact "0" kill-switch
//   2. BF16x2 v_dot2_f32_bf16 parity vs FP32 dot across aligned/unaligned dims & T = 1..6
//   3. 8-Wave32/row 60-CU occupancy contract (rejects Session 9 1-wave/row trap, SCR=0, LDS=0)
//   4. Register-only Wave32 Top-8 MoE router exact indices/weights & tie-breaking
//      across E = 128, 256 experts and T = 1..6 (both fast FP32 and exact FP64 softmax)

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

#include "swift_rdna3_asm_bf16_router_w5_gfx1101.hpp"

namespace w5 = strata::kernels::swift_w5;

static bool float_bitwise_eq(float a, float b) noexcept {
    return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b);
}

static bool test_env_default_on_killswitch() {
    if (unsetenv("STRATA_SWIFT_ASM_BF16_ROUTER_W5") != 0) return false;
    if (!w5::swift_asm_bf16_router_w5_enabled()) {
        std::fprintf(stderr, "FAIL: default STRATA_SWIFT_ASM_BF16_ROUTER_W5 must be 1/ON\n");
        return false;
    }
    if (setenv("STRATA_SWIFT_ASM_BF16_ROUTER_W5", "0", 1) != 0) return false;
    if (w5::swift_asm_bf16_router_w5_enabled()) {
        std::fprintf(stderr, "FAIL: STRATA_SWIFT_ASM_BF16_ROUTER_W5=\"0\" must disable\n");
        return false;
    }
    if (setenv("STRATA_SWIFT_ASM_BF16_ROUTER_W5", "1", 1) != 0) return false;
    if (!w5::swift_asm_bf16_router_w5_enabled()) {
        std::fprintf(stderr, "FAIL: STRATA_SWIFT_ASM_BF16_ROUTER_W5=\"1\" must enable\n");
        return false;
    }
    if (w5::env_disabled_value(nullptr) || w5::env_disabled_value("") ||
        w5::env_disabled_value("1") || w5::env_disabled_value("00") ||
        w5::env_disabled_value("false")) {
        std::fprintf(stderr, "FAIL: env_disabled_value matched non-'0' string\n");
        return false;
    }
    if (!w5::env_disabled_value("0")) {
        std::fprintf(stderr, "FAIL: env_disabled_value rejected exact '0'\n");
        return false;
    }
    unsetenv("STRATA_SWIFT_ASM_BF16_ROUTER_W5");
    std::printf("PASS: test_env_default_on_killswitch (default=1, exact '0' disables)\n");
    return true;
}

static bool test_occupancy_and_resource_contract() {
    // Session 9 regression trap: 1 wave/row on 256 rows = 256 waves (< 1024) -> MUST FAIL
    if (w5::meets_60cu_wave_occupancy(256, 1)) {
        std::fprintf(stderr, "FAIL: 1-wave/row (256 waves) must be rejected\n");
        return false;
    }
    const int waves_256 = w5::total_waves_for_rows(256, w5::kWavesPerRow);
    if (waves_256 != 2048 || !w5::meets_60cu_wave_occupancy(256, w5::kWavesPerRow)) {
        std::fprintf(stderr, "FAIL: 8-wave/row 256-row expected 2048 waves, got %d\n", waves_256);
        return false;
    }
    if (w5::kScratchBytes != 0 || w5::kLdsBytes != 0) {
        std::fprintf(stderr, "FAIL: SCR=%d B, LDS=%d B (expected 0 B / 0 B)\n",
                     w5::kScratchBytes, w5::kLdsBytes);
        return false;
    }
    if (w5::kDot2MacsPerWaveInst != 64) {
        std::fprintf(stderr, "FAIL: expected 64 BF16 MACs/Wave32/inst, got %d\n",
                     w5::kDot2MacsPerWaveInst);
        return false;
    }
    std::printf("PASS: test_occupancy_and_resource_contract (256x%d=%d waves, %.2f waves/CU, 1-wave/row=%d rejected, %d MACs/inst, SCR=%d B, LDS=%d B)\n",
                w5::kWavesPerRow, waves_256, w5::waves_per_cu(256, w5::kWavesPerRow),
                w5::total_waves_for_rows(256, 1), w5::kDot2MacsPerWaveInst,
                w5::kScratchBytes, w5::kLdsBytes);
    return true;
}

static bool test_bf16_dot2_parity() {
    // 1. Direct scalar primitive checks for rdna3_dot2_f32_bf16
    {
        const uint32_t a = w5::pack_f32x2_to_bf16x2(1.5f, -2.25f);
        const uint32_t b = w5::pack_f32x2_to_bf16x2(4.0f, 3.0f);
        const float got = w5::rdna3_dot2_f32_bf16(a, b, 0.5f);
        const float ref = 0.5f + (1.5f * 4.0f) + (-2.25f * 3.0f);  // -0.25f
        if (!float_bitwise_eq(got, ref)) {
            std::fprintf(stderr, "FAIL: rdna3_dot2_f32_bf16 direct got %.9g ref %.9g\n", got, ref);
            return false;
        }
    }

    // 2. Full 8-Wave32/row split-K parity vs FP64->FP32 dot across T = 1..6
    std::mt19937 rng(20261221u);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    const int n_out = 256;
    const int dims_in[] = {2048, 2560, 2054};  // even dims -> 1024, 1280, 1027 BF16x2 pairs
    float global_max_err = 0.0f;

    for (int n_in : dims_in) {
        const int n_pairs = n_in / 2;
        std::vector<uint32_t> w_pairs(static_cast<size_t>(n_out) * static_cast<size_t>(n_pairs));
        for (auto& v : w_pairs) {
            v = w5::pack_f32x2_to_bf16x2(dist(rng), dist(rng));
        }

        for (int n_tok = 1; n_tok <= 6; ++n_tok) {
            std::vector<uint32_t> x_pairs(static_cast<size_t>(n_tok) * static_cast<size_t>(n_pairs));
            for (auto& v : x_pairs) {
                v = w5::pack_f32x2_to_bf16x2(dist(rng), dist(rng));
            }
            std::vector<float> y_ref(static_cast<size_t>(n_tok) * static_cast<size_t>(n_out), 0.0f);
            std::vector<float> y_got(static_cast<size_t>(n_tok) * static_cast<size_t>(n_out), 0.0f);

            w5::bf16_dot2_w5_fp32_ref_host(
                x_pairs.data(), n_pairs, w_pairs.data(), n_pairs,
                y_ref.data(), n_out, n_pairs, n_out, n_tok);
            w5::bf16_dot2_w5_emulate_host(
                x_pairs.data(), n_pairs, w_pairs.data(), n_pairs,
                y_got.data(), n_out, n_pairs, n_out, n_tok);

            float max_err = 0.0f;
            for (size_t i = 0; i < y_ref.size(); ++i) {
                const float err = std::fabs(y_ref[i] - y_got[i]);
                if (err > max_err) max_err = err;
            }
            if (max_err > global_max_err) global_max_err = max_err;
            if (!(max_err < 1e-5f)) {
                std::fprintf(stderr, "FAIL: bf16_dot2 n_in=%d T=%d max_err=%.9g >= 1e-5\n",
                             n_in, n_tok, max_err);
                return false;
            }
        }
    }

    std::printf("PASS: test_bf16_dot2_parity (dims=2048/2560/2054, T=1..6, global_max_err=%.9g < 1e-5)\n",
                global_max_err);
    return true;
}

static bool test_router_top8_dpp_e128_e256_t16() {
    std::mt19937 rng(987654321u);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    const int expert_counts[] = {128, 256};
    float fast_max_w_err = 0.0f;

    for (int n_expert : expert_counts) {
        for (int n_tok = 1; n_tok <= 6; ++n_tok) {
            std::vector<float> logits(static_cast<size_t>(n_tok) * static_cast<size_t>(n_expert));
            for (auto& v : logits) v = dist(rng);

            const size_t out_n = static_cast<size_t>(n_tok) * w5::kRouterTopK;
            std::vector<int> ids_ref(out_n, -1), ids_fp64(out_n, -1), ids_fast(out_n, -1);
            std::vector<float> w_ref(out_n, 0.0f), w_fp64(out_n, 0.0f), w_fast(out_n, 0.0f);

            w5::router_top8_fp64_ref_host(logits.data(), n_tok, n_expert, ids_ref.data(), w_ref.data());
            w5::router_top8_dpp_w5_emulate_host(logits.data(), n_tok, n_expert, true,
                                                ids_fp64.data(), w_fp64.data());
            w5::router_top8_dpp_w5_emulate_host(logits.data(), n_tok, n_expert, false,
                                                ids_fast.data(), w_fast.data());

            for (size_t i = 0; i < out_n; ++i) {
                if (ids_fp64[i] != ids_ref[i] || !float_bitwise_eq(w_fp64[i], w_ref[i])) {
                    std::fprintf(stderr, "FAIL: router FP64 E=%d T=%d i=%zu id=%d/%d w=%.9g/%.9g\n",
                                 n_expert, n_tok, i, ids_fp64[i], ids_ref[i], w_fp64[i], w_ref[i]);
                    return false;
                }
                if (ids_fast[i] != ids_ref[i]) {
                    std::fprintf(stderr, "FAIL: router fast E=%d T=%d i=%zu id=%d ref=%d\n",
                                 n_expert, n_tok, i, ids_fast[i], ids_ref[i]);
                    return false;
                }
                const float err = std::fabs(w_fast[i] - w_ref[i]);
                if (err > fast_max_w_err) fast_max_w_err = err;
                if (!(err < 1e-6f)) {
                    std::fprintf(stderr, "FAIL: router fast E=%d T=%d i=%zu err=%.9g >= 1e-6\n",
                                 n_expert, n_tok, i, err);
                    return false;
                }
            }
        }

        // Exact tie-break test: uniform logits -> must pick 0,1,2,3,4,5,6,7
        {
            std::vector<float> tie_logits(static_cast<size_t>(n_expert), 1.25f);
            std::vector<int> ids(w5::kRouterTopK, -1);
            std::vector<float> wt(w5::kRouterTopK, 0.0f);
            w5::router_top8_dpp_w5_emulate_host(tie_logits.data(), 1, n_expert, true,
                                                ids.data(), wt.data());
            for (int i = 0; i < w5::kRouterTopK; ++i) {
                if (ids[i] != i || std::fabs(wt[i] - 0.125f) > 1e-6f) {
                    std::fprintf(stderr, "FAIL: uniform tie-break E=%d i=%d id=%d wt=%.9g\n",
                                 n_expert, i, ids[i], wt[i]);
                    return false;
                }
            }
        }

        // Cross-lane & cross-register tie-break test:
        //   Group A (value 5.0): experts {101, 37, 5} -> must select 5, 37, 101 in order
        //   Group B (value 3.0): experts {96, 64, 32, 0, 120} -> must select 0, 32, 64, 96, 120
        {
            std::vector<float> tie_logits(static_cast<size_t>(n_expert), -10.0f);
            for (int e : {101, 37, 5}) tie_logits[e] = 5.0f;
            for (int e : {96, 64, 32, 0, 120}) tie_logits[e] = 3.0f;
            const int expected[w5::kRouterTopK] = {5, 37, 101, 0, 32, 64, 96, 120};
            std::vector<int> ids(w5::kRouterTopK, -1);
            std::vector<float> wt(w5::kRouterTopK, 0.0f);
            w5::router_top8_dpp_w5_emulate_host(tie_logits.data(), 1, n_expert, true,
                                                ids.data(), wt.data());
            for (int i = 0; i < w5::kRouterTopK; ++i) {
                if (ids[i] != expected[i]) {
                    std::fprintf(stderr, "FAIL: strided tie-break E=%d i=%d got=%d exp=%d\n",
                                 n_expert, i, ids[i], expected[i]);
                    return false;
                }
            }
        }

        // Degenerate all-NaN row check
        {
            std::vector<float> nan_logits(static_cast<size_t>(n_expert),
                                          std::numeric_limits<float>::quiet_NaN());
            std::vector<int> ids(w5::kRouterTopK, -1);
            std::vector<float> wt(w5::kRouterTopK, -1.0f);
            w5::router_top8_dpp_w5_emulate_host(nan_logits.data(), 1, n_expert, true,
                                                ids.data(), wt.data());
            for (int i = 0; i < w5::kRouterTopK; ++i) {
                if (ids[i] != i || !float_bitwise_eq(wt[i], 0.0f)) {
                    std::fprintf(stderr, "FAIL: NaN row E=%d i=%d id=%d wt=%.9g\n",
                                 n_expert, i, ids[i], wt[i]);
                    return false;
                }
            }
        }
    }

    std::printf("PASS: test_router_top8_dpp_e128_e256_t16 (E=128/256, T=1..6, FP64 bit-exact, fast max_w_err=%.9g < 1e-6, tie-breaks, NaN)\n",
                fast_max_w_err);
    return true;
}

int main() {
    bool ok = true;
    ok = test_env_default_on_killswitch() && ok;
    ok = test_occupancy_and_resource_contract() && ok;
    ok = test_bf16_dot2_parity() && ok;
    ok = test_router_top8_dpp_e128_e256_t16() && ok;
    if (!ok) return 1;
    std::printf("ALL WAVE 5 TRACK 4 TESTS PASSED\n");
    return 0;
}
