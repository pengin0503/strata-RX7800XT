// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// dest: tests/test_glimmer_rdna3_asm_lmhead_lora_w5.cpp
//
// Unit tests for Track 8 (Session 11 Part 19 — Wave 5):
//   glimmer_rdna3_asm_lmhead_lora_w5_gfx1101.hpp

#include "glimmer_rdna3_asm_lmhead_lora_w5_gfx1101.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace w5 = strata::glimmer::rdna3_asm_lmhead_lora_w5;

namespace {

void test_env_switch_and_invariants() {
    static_assert(w5::kArgmaxLdsBytes == 0u, "Wave32 argmax must use 0 B LDS");
    static_assert(w5::kScratchBytes == 0u, "SCR must be 0 B");
    static_assert(w5::kGlimmerVocab == 202048, "Muse Glimmer vocab size mismatch");
    static_assert(w5::kWave32Lanes == 32, "Wave32 must have 32 lanes");

    // Default = 1 (unset)
    unsetenv("STRATA_GLIMMER_ASM_LMHEAD_LORA_W5");
    assert(w5::asm_lmhead_lora_w5_enabled());

    // Empty string -> default 1
    setenv("STRATA_GLIMMER_ASM_LMHEAD_LORA_W5", "", 1);
    assert(w5::asm_lmhead_lora_w5_enabled());

    // Explicit "1" -> enabled
    setenv("STRATA_GLIMMER_ASM_LMHEAD_LORA_W5", "1", 1);
    assert(w5::asm_lmhead_lora_w5_enabled());

    // Explicit "0" kill-switch -> disabled
    setenv("STRATA_GLIMMER_ASM_LMHEAD_LORA_W5", "0", 1);
    assert(!w5::asm_lmhead_lora_w5_enabled());

    // Other falsy tokens
    assert(!w5::parse_asm_lmhead_lora_w5_env("false"));
    assert(!w5::parse_asm_lmhead_lora_w5_env("off"));
    assert(!w5::parse_asm_lmhead_lora_w5_env("no"));

    // Restore default
    unsetenv("STRATA_GLIMMER_ASM_LMHEAD_LORA_W5");
    assert(w5::asm_lmhead_lora_w5_enabled());
    std::printf("[PASS] test_env_switch_and_invariants\n");
}

void test_softcap20_accuracy_and_safety() {
    double max_abs_err = 0.0;
    double worst_x = 0.0;

    // Dense sweep across [-500, +500]
    for (int i = -5000; i <= 5000; ++i) {
        const float x = static_cast<float>(i) * 0.1f;
        const float got = w5::rdna3_softcap20_f32(x);
        const double ref = 20.0 * std::tanh(static_cast<double>(x) / 20.0);
        const double err = std::fabs(static_cast<double>(got) - ref);
        assert(std::isfinite(got));
        if (err > max_abs_err) {
            max_abs_err = err;
            worst_x = static_cast<double>(x);
        }
        assert(err < 5e-6);

        // Exact sign symmetry
        const float neg_got = w5::rdna3_softcap20_f32(-x);
        assert(neg_got == -got);
    }

    // Fine sweep near 0
    for (int i = -1000; i <= 1000; ++i) {
        const float x = static_cast<float>(i) * 1e-4f;
        const float got = w5::rdna3_softcap20_f32(x);
        const double ref = 20.0 * std::tanh(static_cast<double>(x) / 20.0);
        const double err = std::fabs(static_cast<double>(got) - ref);
        assert(std::isfinite(got));
        assert(err < 5e-6);
    }

    // Clamp boundary + extremes
    const float p_inf = w5::rdna3_softcap20_f32(std::numeric_limits<float>::infinity());
    const float n_inf = w5::rdna3_softcap20_f32(-std::numeric_limits<float>::infinity());
    assert(std::isfinite(p_inf) && std::fabs(p_inf - 20.0f) < 5e-6f);
    assert(std::isfinite(n_inf) && std::fabs(n_inf + 20.0f) < 5e-6f);

    const float p_big = w5::rdna3_softcap20_f32(1.0e30f);
    const float n_big = w5::rdna3_softcap20_f32(-1.0e30f);
    assert(std::isfinite(p_big) && std::fabs(p_big - 20.0f) < 5e-6f);
    assert(std::isfinite(n_big) && std::fabs(n_big + 20.0f) < 5e-6f);

    // NaN safety: returns NaN without trapping/overflowing
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    assert(std::isnan(w5::rdna3_softcap20_f32(qnan)));

    std::printf("[PASS] test_softcap20_accuracy_and_safety (max_abs_err=%.3e at x=%.2f)\n",
                max_abs_err, worst_x);
}

void test_wave32_argmax_tiebreak_and_v202048() {
    // 1. Single Wave32: cross-row exact tie (lane 3 vs lane 19)
    {
        std::array<float, 32> v{};
        std::array<int32_t, 32> idx{};
        for (int32_t l = 0; l < 32; ++l) {
            v[l] = -10.0f + static_cast<float>(l) * 0.01f;
            idx[l] = 100 + l;
        }
        v[19] = 7.5f;
        idx[19] = 500;
        v[3] = 7.5f;
        idx[3] = 450;  // smaller token ID must win
        v[28] = std::numeric_limits<float>::quiet_NaN();
        idx[28] = 1;   // NaN must be ignored even with tiny token ID

        const w5::ArgmaxPair got = w5::simulate_wave32_dpp_argmax_f32(v, idx);
        assert(got.val == 7.5f);
        assert(got.idx == 450);
    }

    // 2. Single Wave32: all-negative logits with tie
    {
        std::array<float, 32> v{};
        std::array<int32_t, 32> idx{};
        for (int32_t l = 0; l < 32; ++l) {
            v[l] = -100.0f;
            idx[l] = 1000 + l;
        }
        v[22] = -3.25f;
        idx[22] = 900;
        v[10] = -3.25f;
        idx[10] = 850;
        const w5::ArgmaxPair got = w5::simulate_wave32_dpp_argmax_f32(v, idx);
        assert(got.val == -3.25f);
        assert(got.idx == 850);
    }

    // 3. Single Wave32: reversed indices (higher lane has smaller token ID)
    {
        std::array<float, 32> v{};
        std::array<int32_t, 32> idx{};
        for (int32_t l = 0; l < 32; ++l) {
            v[l] = 1.0f;
            idx[l] = 2000 - l;
        }
        v[5] = 12.0f;
        v[27] = 12.0f;
        const w5::ArgmaxPair got = w5::simulate_wave32_dpp_argmax_f32(v, idx);
        assert(got.val == 12.0f);
        assert(got.idx == 2000 - 27);
    }

    // 4. Full V=202,048 tiled logits with planted ties across tiles + NaN
    {
        std::vector<float> logits(w5::kGlimmerVocab, -5.0f);
        for (int32_t i = 0; i < w5::kGlimmerVocab; ++i) {
            logits[i] = -2.0f + std::sin(static_cast<float>(i) * 0.001f);
        }
        // Plant NaN at low index (must be ignored)
        logits[17] = std::numeric_limits<float>::quiet_NaN();
        // Plant exact softcap-20 saturation tie across far-apart tiles
        logits[202047] = 450.0f;  // tail tile
        logits[100003] = 450.0f;
        logits[41923] = 450.0f;   // smallest token ID among ties

        const w5::ArgmaxPair got_sc =
            w5::argmax_w5_tiled_host(logits.data(), w5::kGlimmerVocab, true);
        assert(std::fabs(got_sc.val - 20.0f) < 5e-6f);
        assert(got_sc.idx == 41923);

        // Raw argmax (no softcap) with tie at different indices
        logits[150000] = 999.0f;
        logits[150000 - 32] = 999.0f;
        const w5::ArgmaxPair got_raw =
            w5::argmax_w5_tiled_host(logits.data(), w5::kGlimmerVocab, false);
        assert(got_raw.val == 999.0f);
        assert(got_raw.idx == 150000 - 32);
    }

    std::printf("[PASS] test_wave32_argmax_tiebreak_and_v202048\n");
}

void test_pk_fma_f16_multilora_parity() {
    // 1. Direct rdna3_pk_fma_f16 check
    {
        const float a0 = 1.5f, a1 = -2.25f;
        const float b0 = 0.5f, b1 = 3.0f;
        const float c0 = 0.25f, c1 = -1.0f;
        const uint32_t ap = w5::pack_f16x2(w5::f32_to_f16(a0), w5::f32_to_f16(a1));
        const uint32_t bp = w5::pack_f16x2(w5::f32_to_f16(b0), w5::f32_to_f16(b1));
        const uint32_t cp = w5::pack_f16x2(w5::f32_to_f16(c0), w5::f32_to_f16(c1));
        const uint32_t dp = w5::rdna3_pk_fma_f16(ap, bp, cp);
        const float r0 = w5::f16_to_f32(w5::unpack_f16x2_lo(dp));
        const float r1 = w5::f16_to_f32(w5::unpack_f16x2_hi(dp));
        assert(std::fabs(r0 - std::fmaf(a0, b0, c0)) < 1e-4f);
        assert(std::fabs(r1 - std::fmaf(a1, b1, c1)) < 1e-4f);
    }

    // 2. Multi-LoRA A+B parity with 4 stacked adapters (heterogeneous ranks)
    constexpr int32_t M = 4;
    constexpr int32_t kInDim = 32;
    constexpr int32_t kInPairs = kInDim / 2;
    constexpr int32_t kOutDim = 24;
    const std::array<int32_t, 4> ranks = {8, 16, 32, 64};
    const std::array<float, 4> alphas = {8.0f, 32.0f, 16.0f, 64.0f};
    const std::array<float, 4> user_scales = {1.0f, 0.5f, 0.0f, 1.0f};  // adapter 2 hot-bypassed

    // Deterministic pseudo-random generator
    uint32_t rng = 0x12345678u;
    auto next_f = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        const int32_t s = static_cast<int32_t>((rng >> 16) & 0x3FFu) - 512;
        return static_cast<float>(s) / 2048.0f;  // ~[-0.25, +0.25]
    };

    std::vector<float> x_f32(M * kInDim);
    std::vector<uint32_t> x_pk(M * kInPairs);
    for (int32_t m = 0; m < M; ++m) {
        for (int32_t i = 0; i < kInDim; ++i) {
            x_f32[m * kInDim + i] = next_f();
        }
        for (int32_t p = 0; p < kInPairs; ++p) {
            x_pk[m * kInPairs + p] = w5::pack_f16x2(
                w5::f32_to_f16(x_f32[m * kInDim + 2 * p]),
                w5::f32_to_f16(x_f32[m * kInDim + 2 * p + 1]));
        }
    }

    std::array<std::vector<float>, 4> a_f32, b_f32;
    std::array<std::vector<uint32_t>, 4> a_pk, b_pk;
    std::array<w5::LoraAdapterPkF16W5, 4> adapters{};

    for (size_t a = 0; a < 4; ++a) {
        const int32_t r = ranks[a];
        const int32_t rp = r / 2;
        a_f32[a].resize(r * kInDim);
        b_f32[a].resize(kOutDim * r);
        a_pk[a].resize(r * kInPairs);
        b_pk[a].resize(kOutDim * rp);
        for (int32_t row = 0; row < r; ++row) {
            for (int32_t i = 0; i < kInDim; ++i) {
                a_f32[a][row * kInDim + i] = next_f();
            }
            for (int32_t p = 0; p < kInPairs; ++p) {
                a_pk[a][row * kInPairs + p] = w5::pack_f16x2(
                    w5::f32_to_f16(a_f32[a][row * kInDim + 2 * p]),
                    w5::f32_to_f16(a_f32[a][row * kInDim + 2 * p + 1]));
            }
        }
        for (int32_t o = 0; o < kOutDim; ++o) {
            for (int32_t j = 0; j < r; ++j) {
                b_f32[a][o * r + j] = next_f();
            }
            for (int32_t p = 0; p < rp; ++p) {
                b_pk[a][o * rp + p] = w5::pack_f16x2(
                    w5::f32_to_f16(b_f32[a][o * r + 2 * p]),
                    w5::f32_to_f16(b_f32[a][o * r + 2 * p + 1]));
            }
        }
        adapters[a].a_pk = a_pk[a].data();
        adapters[a].b_pk = b_pk[a].data();
        adapters[a].rank = r;
        adapters[a].alpha = alphas[a];
        adapters[a].user_scale = user_scales[a];
    }

    // Run packed FP16x2 micro-kernel
    std::vector<float> y_got(M * kOutDim, 0.5f);
    std::vector<uint32_t> interm_pk(w5::kMaxLoraRank / 2, 0u);
    w5::multilora_ab_w5_pk_f16_host(
        x_pk.data(), y_got.data(), interm_pk.data(),
        adapters.data(), 4, M, kInPairs, kOutDim);

    // FP32 reference
    std::vector<float> y_ref(M * kOutDim, 0.5f);
    for (int32_t m = 0; m < M; ++m) {
        for (size_t a = 0; a < 4; ++a) {
            const float s = user_scales[a] * (alphas[a] / static_cast<float>(ranks[a]));
            if (s == 0.0f) continue;
            const int32_t r = ranks[a];
            std::vector<float> h(r, 0.0f);
            for (int32_t row = 0; row < r; ++row) {
                float acc = 0.0f;
                for (int32_t i = 0; i < kInDim; ++i) {
                    acc += x_f32[m * kInDim + i] * a_f32[a][row * kInDim + i];
                }
                h[row] = acc * s;
            }
            for (int32_t o = 0; o < kOutDim; ++o) {
                float acc = 0.0f;
                for (int32_t j = 0; j < r; ++j) {
                    acc += h[j] * b_f32[a][o * r + j];
                }
                y_ref[m * kOutDim + o] += acc;
            }
        }
    }

    float max_diff = 0.0f;
    for (int32_t i = 0; i < M * kOutDim; ++i) {
        const float d = std::fabs(y_got[i] - y_ref[i]);
        if (d > max_diff) max_diff = d;
        assert(std::isfinite(y_got[i]));
        assert(d < 2e-3f);
    }
    std::printf("[PASS] test_pk_fma_f16_multilora_parity (max_abs_err=%.3e)\n", max_diff);
}

}  // namespace

int main() {
    test_env_switch_and_invariants();
    test_softcap20_accuracy_and_safety();
    test_wave32_argmax_tiebreak_and_v202048();
    test_pk_fma_f16_multilora_parity();
    std::printf("ALL TRACK 8 WAVE 5 TESTS PASSED\n");
    return 0;
}
