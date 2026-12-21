// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// Host unit test for Track 1 (Session 11 Part 20 — Wave 6):
//   engine/src/q4lite/swift_rdna3_asm_gdn_state_w6_gfx1101.hpp
//
// Verifies:
//   1. STRATA_SWIFT_ASM_GDN_STATE_W6 default = 1 (ON) and "0" kill-switch.
//   2. rdna3_gdn_decay_gate_f32 accuracy vs FP64 (< 2e-6) + overflow/underflow clamps.
//   3. rdna3_gdn_sigmoid_rcp_f32 accuracy vs FP64 (< 2e-6) + saturation clamps.
//   4. rdna3_gdn_rank1_vopd_step exactness & Wave32 DPP butterfly sum parity vs FP64.
//   5. Multi-step rank-1 state update & readout parity vs FP64 reference across
//      D = 32, 64, 128 and 16 decode steps.
//   6. gfx1101 resource budget static assertions (0 B LDS, SCR = 0 B, Wave32).

#include "swift_rdna3_asm_gdn_state_w6_gfx1101.hpp"

#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace w6 = strata::q4lite::swift_asm_gdn_state_w6;

// Static resource budget checks (RX 7800 XT / gfx1101 / Wave32)
static_assert(w6::kLdsBytes == 0u, "GDN W6 ASM kernel must use 0 B LDS");
static_assert(w6::kScratchBytes == 0u, "GDN W6 ASM kernel must use SCR = 0 B");
static_assert(w6::kWaveSize == 32, "gfx1101 Wave32 required");
static_assert(w6::kDefaultHeadDim == 128, "Default GDN head dim must be 128");
static_assert(w6::kTargetMaxVgpr <= 64, "Target VGPR budget must be <= 64");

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

static double decay_gate_fp64(float a_val, float dt_bias, float neg_exp_a_log) {
    const double z = static_cast<double>(a_val) + static_cast<double>(dt_bias);
    double sp = 0.0;
    if (z > 30.0) {
        sp = z;
    } else if (z < -100.0) {
        sp = 0.0;
    } else {
        sp = std::log1p(std::exp(z));
    }
    const double arg = static_cast<double>(neg_exp_a_log) * sp;
    if (arg < -700.0) return 0.0;
    return std::exp(arg);
}

static double sigmoid_fp64(float x) {
    const double xd = static_cast<double>(x);
    if (xd >= 40.0) return 1.0;
    if (xd <= -40.0) return 0.0;
    return 1.0 / (1.0 + std::exp(-xd));
}

static void test_env_default_on_and_kill_switch() {
    ::unsetenv("STRATA_SWIFT_ASM_GDN_STATE_W6");
    assert(w6::env_enabled());

    ::setenv("STRATA_SWIFT_ASM_GDN_STATE_W6", "", 1);
    assert(w6::env_enabled());

    ::setenv("STRATA_SWIFT_ASM_GDN_STATE_W6", "1", 1);
    assert(w6::env_enabled());

    ::setenv("STRATA_SWIFT_ASM_GDN_STATE_W6", "0", 1);
    assert(!w6::env_enabled());

    ::setenv("STRATA_SWIFT_ASM_GDN_STATE_W6", "00", 1);
    assert(w6::env_enabled());

    ::unsetenv("STRATA_SWIFT_ASM_GDN_STATE_W6");
    std::printf("[PASS] STRATA_SWIFT_ASM_GDN_STATE_W6 default=1 and \"0\" kill-switch\n");
}

static void test_decay_gate_accuracy_and_clamps() {
    uint32_t rng = 0x1101cafeu;
    double max_abs_err = 0.0;

    // Typical GDN parameter sweep
    for (int i = 0; i < 4096; ++i) {
        const float a_val = rand_uniform(rng, -12.0f, 12.0f);
        const float dt_bias = rand_uniform(rng, -4.0f, 4.0f);
        const float neg_exp_a_log = -std::exp(rand_uniform(rng, -4.0f, 1.5f));
        const float got = w6::rdna3_gdn_decay_gate_f32(a_val, dt_bias, neg_exp_a_log);
        const double ref = decay_gate_fp64(a_val, dt_bias, neg_exp_a_log);
        const double abs_err = std::fabs(static_cast<double>(got) - ref);
        assert(std::isfinite(got));
        assert(got >= 0.0f && got <= 1.0f);
        assert(abs_err < 2e-6);
        if (abs_err > max_abs_err) max_abs_err = abs_err;
    }

    // Extreme overflow/underflow clamp checks
    const float got_under = w6::rdna3_gdn_decay_gate_f32(200.0f, 50.0f, -1.0f);
    assert(std::isfinite(got_under) && got_under == 0.0f);

    const float got_tiny_sp = w6::rdna3_gdn_decay_gate_f32(-200.0f, 0.0f, -1.0f);
    assert(std::isfinite(got_tiny_sp) && got_tiny_sp == 1.0f);

    const float got_huge_neg_a = w6::rdna3_gdn_decay_gate_f32(10.0f, 2.0f, -1000.0f);
    assert(std::isfinite(got_huge_neg_a) && got_huge_neg_a == 0.0f);

    std::printf("[PASS] rdna3_gdn_decay_gate_f32 vs FP64: max_abs_err=%.3e (<2e-6), clamps OK\n",
                max_abs_err);
}

static void test_sigmoid_rcp_accuracy_and_clamps() {
    uint32_t rng = 0x7800d5a1u;
    double max_abs_err = 0.0;

    // Dense grid in [-20, 20]
    for (int step = -2000; step <= 2000; ++step) {
        const float x = static_cast<float>(step) * 0.01f;
        const float got = w6::rdna3_gdn_sigmoid_rcp_f32(x);
        const double ref = sigmoid_fp64(x);
        const double abs_err = std::fabs(static_cast<double>(got) - ref);
        assert(std::isfinite(got));
        assert(got >= 0.0f && got <= 1.0f);
        assert(abs_err < 2e-6);
        if (abs_err > max_abs_err) max_abs_err = abs_err;
    }

    // Randomized sweep
    for (int i = 0; i < 4096; ++i) {
        const float x = rand_uniform(rng, -40.0f, 40.0f);
        const float got = w6::rdna3_gdn_sigmoid_rcp_f32(x);
        const double ref = sigmoid_fp64(x);
        const double abs_err = std::fabs(static_cast<double>(got) - ref);
        assert(std::isfinite(got));
        assert(abs_err < 2e-6);
        if (abs_err > max_abs_err) max_abs_err = abs_err;
    }

    // Saturation checks
    assert(w6::rdna3_gdn_sigmoid_rcp_f32(200.0f) == 1.0f);
    assert(w6::rdna3_gdn_sigmoid_rcp_f32(-200.0f) == 0.0f);
    assert(w6::rdna3_gdn_sigmoid_rcp_f32(0.0f) == 0.5f);

    std::printf("[PASS] rdna3_gdn_sigmoid_rcp_f32 vs FP64: max_abs_err=%.3e (<2e-6), clamps OK\n",
                max_abs_err);
}

static void test_rank1_vopd_and_dpp_sum() {
    uint32_t rng = 0x51a7e9f3u;
    for (int i = 0; i < 2048; ++i) {
        const float s0_init = rand_uniform(rng, -4.0f, 4.0f);
        const float s1_init = rand_uniform(rng, -4.0f, 4.0f);
        const float decay = rand_uniform(rng, 0.0f, 1.0f);
        const float k_val = rand_uniform(rng, -1.0f, 1.0f);
        const float d0 = rand_uniform(rng, -2.0f, 2.0f);
        const float d1 = rand_uniform(rng, -2.0f, 2.0f);

        float s0 = s0_init;
        float s1 = s1_init;
        w6::rdna3_gdn_rank1_vopd_step(s0, s1, decay, k_val, d0, d1);
        const float ref0 = std::fmaf(k_val, d0, s0_init * decay);
        const float ref1 = std::fmaf(k_val, d1, s1_init * decay);
        assert(std::bit_cast<uint32_t>(s0) == std::bit_cast<uint32_t>(ref0));
        assert(std::bit_cast<uint32_t>(s1) == std::bit_cast<uint32_t>(ref1));
    }

    // Wave32 DPP butterfly sum parity vs FP64
    double worst_dpp_err = 0.0;
    for (int t = 0; t < 256; ++t) {
        std::array<float, w6::kWaveSize> lanes{};
        double ref = 0.0;
        for (int l = 0; l < w6::kWaveSize; ++l) {
            const float val = rand_uniform(rng, -10.0f, 10.0f);
            lanes[static_cast<std::size_t>(l)] = val;
            ref += static_cast<double>(val);
        }
        const float got = w6::rdna3_wave32_dpp_sum_host(lanes);
        const double err = std::fabs(static_cast<double>(got) - ref);
        assert(err < 1e-4);
        if (err > worst_dpp_err) worst_dpp_err = err;
    }

    std::printf("[PASS] rdna3_gdn_rank1_vopd_step bit-exact & DPP sum max_abs_err=%.3e\n",
                worst_dpp_err);
}

static void gdn_state_fp64_ref(
    std::vector<double>& state,
    const std::vector<float>& q,
    const std::vector<float>& k,
    const std::vector<float>& v,
    const std::vector<float>& a_vals,
    const std::vector<float>& b_vals,
    const std::vector<float>& dt_bias,
    const std::vector<float>& neg_exp_a_log,
    std::vector<double>& y_out,
    int num_heads,
    int head_dim,
    int num_steps) {
    const std::size_t d = static_cast<std::size_t>(head_dim);
    for (int t = 0; t < num_steps; ++t) {
        for (int h = 0; h < num_heads; ++h) {
            const std::size_t h_idx =
                static_cast<std::size_t>(t) * static_cast<std::size_t>(num_heads) +
                static_cast<std::size_t>(h);
            const std::size_t vec_off = h_idx * d;
            const std::size_t sh_off = static_cast<std::size_t>(h) * d * d;

            const double decay = decay_gate_fp64(a_vals[h_idx], dt_bias[h], neg_exp_a_log[h]);
            const double beta = sigmoid_fp64(b_vals[h_idx]);

            for (std::size_t c = 0; c < d; ++c) {
                double kv_mem = 0.0;
                for (std::size_t r = 0; r < d; ++r) {
                    kv_mem += state[sh_off + r * d + c] * static_cast<double>(k[vec_off + r]);
                }
                const double delta = beta * (static_cast<double>(v[vec_off + c]) - decay * kv_mem);
                double y = 0.0;
                for (std::size_t r = 0; r < d; ++r) {
                    const std::size_t idx = sh_off + r * d + c;
                    state[idx] = decay * state[idx] + static_cast<double>(k[vec_off + r]) * delta;
                    y += state[idx] * static_cast<double>(q[vec_off + r]);
                }
                y_out[vec_off + c] = y;
            }
        }
    }
}

static void test_multistep_gdn_parity() {
    constexpr int kSteps = 16;
    constexpr int kHeads = 2;
    const int dims[3] = {32, 64, 128};
    uint32_t rng = 0xdeadbeefu;

    for (int d : dims) {
        const std::size_t sd = static_cast<std::size_t>(d);
        const std::size_t state_sz = static_cast<std::size_t>(kHeads) * sd * sd;
        const std::size_t vec_sz = static_cast<std::size_t>(kSteps) * kHeads * sd;
        const std::size_t gate_sz = static_cast<std::size_t>(kSteps) * kHeads;

        std::vector<float> state_f32(state_sz);
        std::vector<double> state_f64(state_sz);
        for (std::size_t i = 0; i < state_sz; ++i) {
            const float val = rand_uniform(rng, -0.25f, 0.25f);
            state_f32[i] = val;
            state_f64[i] = static_cast<double>(val);
        }

        std::vector<float> q(vec_sz), k(vec_sz), v(vec_sz);
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));
        for (std::size_t i = 0; i < vec_sz; ++i) {
            q[i] = rand_uniform(rng, -1.0f, 1.0f) * inv_sqrt_d;
            k[i] = rand_uniform(rng, -1.0f, 1.0f) * inv_sqrt_d;
            v[i] = rand_uniform(rng, -1.0f, 1.0f);
        }

        std::vector<float> a_vals(gate_sz), b_vals(gate_sz);
        for (std::size_t i = 0; i < gate_sz; ++i) {
            a_vals[i] = rand_uniform(rng, -3.0f, 1.5f);
            b_vals[i] = rand_uniform(rng, -2.5f, 2.5f);
        }

        std::vector<float> dt_bias(kHeads), neg_exp_a_log(kHeads);
        for (int h = 0; h < kHeads; ++h) {
            dt_bias[static_cast<std::size_t>(h)] = rand_uniform(rng, -1.0f, 0.5f);
            neg_exp_a_log[static_cast<std::size_t>(h)] = -std::exp(rand_uniform(rng, -3.5f, -0.5f));
        }

        std::vector<float> y_f32(vec_sz, 0.0f);
        std::vector<double> y_f64(vec_sz, 0.0);

        w6::swift_gdn_state_asm_w6_host_ref(
            state_f32.data(), q.data(), k.data(), v.data(),
            a_vals.data(), b_vals.data(), dt_bias.data(), neg_exp_a_log.data(),
            y_f32.data(), kHeads, d, kSteps);

        gdn_state_fp64_ref(
            state_f64, q, k, v,
            a_vals, b_vals, dt_bias, neg_exp_a_log,
            y_f64, kHeads, d, kSteps);

        double max_state_err = 0.0;
        for (std::size_t i = 0; i < state_sz; ++i) {
            const double err = std::fabs(static_cast<double>(state_f32[i]) - state_f64[i]);
            if (err > max_state_err) max_state_err = err;
        }
        double max_y_err = 0.0;
        for (std::size_t i = 0; i < vec_sz; ++i) {
            const double err = std::fabs(static_cast<double>(y_f32[i]) - y_f64[i]);
            if (err > max_y_err) max_y_err = err;
        }

        assert(max_state_err < 1e-5);
        assert(max_y_err < 1e-5);
        std::printf("[PASS] GDN W6 parity D=%3d steps=%d: max_state_err=%.3e max_y_err=%.3e\n",
                    d, kSteps, max_state_err, max_y_err);
    }
}

int main() {
    test_env_default_on_and_kill_switch();
    test_decay_gate_accuracy_and_clamps();
    test_sigmoid_rcp_accuracy_and_clamps();
    test_rank1_vopd_and_dpp_sum();
    test_multistep_gdn_parity();
    std::printf("[PASS] All static resource checks: LDS=%zu B, SCR=%zu B, Wave=%d\n",
                w6::kLdsBytes, w6::kScratchBytes, w6::kWaveSize);
    std::printf("ALL_TESTS_PASSED\n");
    return 0;
}
