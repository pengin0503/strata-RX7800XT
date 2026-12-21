// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_swift_w9_split_gate_up_mmvq.cpp
// Unit tests for Track 5 (Wave 9 / Session 11 Part 23):
//   swift_w9_split_gate_up_mmvq_gfx1101.hpp

#include "../engine/src/kernels/hip/swift_w9_split_gate_up_mmvq_gfx1101.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace w9 = strata::kernels::swift_w9_split_gate_up_mmvq;

static int g_passed = 0;
static int g_failed = 0;
static float g_max_err_q8 = 0.0f;
static float g_max_err_f32 = 0.0f;

static void check(bool cond, const char* name) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "[FAIL] %s\n", name);
    }
}

static void ref_interleaved_q8(
    const float* w_gate,
    const float* w_up,
    const w9::Q8ActivationBlock* x_q8,
    float* out,
    int K,
    int N,
    int n_cols) {
    const int n_blocks = K / w9::kQ8BlockSize;
    for (int c = 0; c < n_cols; ++c) {
        const w9::Q8ActivationBlock* xc = x_q8 + static_cast<std::size_t>(c) * n_blocks;
        float* oc = out + static_cast<std::size_t>(c) * N;
        for (int n = 0; n < N; ++n) {
            const float* wg_row = w_gate + static_cast<std::size_t>(n) * K;
            const float* wu_row = w_up + static_cast<std::size_t>(n) * K;
            float gate_acc = 0.0f;
            float up_acc = 0.0f;
            for (int b = 0; b < n_blocks; ++b) {
                const float d = xc[b].d;
                const int k_base = b * w9::kQ8BlockSize;
                for (int i = 0; i < w9::kQ8BlockSize; ++i) {
                    const float xv = d * static_cast<float>(xc[b].qs[i]);
                    gate_acc = std::fmaf(wg_row[k_base + i], xv, gate_acc);
                    up_acc = std::fmaf(wu_row[k_base + i], xv, up_acc);
                }
            }
            const float silu_gate = gate_acc / (1.0f + std::exp(-gate_acc));
            oc[n] = silu_gate * up_acc;
        }
    }
}

static void ref_interleaved_f32(
    const float* w_gate,
    const float* w_up,
    const float* x,
    float* out,
    int K,
    int N,
    int n_cols) {
    for (int c = 0; c < n_cols; ++c) {
        const float* xc = x + static_cast<std::size_t>(c) * K;
        float* oc = out + static_cast<std::size_t>(c) * N;
        for (int n = 0; n < N; ++n) {
            const float* wg_row = w_gate + static_cast<std::size_t>(n) * K;
            const float* wu_row = w_up + static_cast<std::size_t>(n) * K;
            float gate_acc = 0.0f;
            float up_acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float xv = xc[k];
                gate_acc = std::fmaf(wg_row[k], xv, gate_acc);
                up_acc = std::fmaf(wu_row[k], xv, up_acc);
            }
            const float silu_gate = gate_acc / (1.0f + std::exp(-gate_acc));
            oc[n] = silu_gate * up_acc;
        }
    }
}

static void test_dispatch_gate_and_budgets() {
    static_assert(w9::should_split_gate_up_mmvq_w9(512, 1), "K=512 n=1 must split");
    static_assert(w9::should_split_gate_up_mmvq_w9(1024, 2), "K=1024 n=2 must split");
    static_assert(w9::should_split_gate_up_mmvq_w9(2048, 4), "K=2048 n=4 must split");
    static_assert(w9::should_split_gate_up_mmvq_w9(4096, 4), "K=4096 n=4 must split");
    static_assert(!w9::should_split_gate_up_mmvq_w9(4097, 1), "K=4097 must not split");
    static_assert(!w9::should_split_gate_up_mmvq_w9(2048, 5), "n=5 must not split");
    static_assert(!w9::should_split_gate_up_mmvq_w9(0, 1), "K=0 must not split");
    static_assert(!w9::should_split_gate_up_mmvq_w9(512, 0), "n=0 must not split");

    check(w9::kWaveSize == 32, "budget: Wave32");
    check(w9::kGfx1101Cus == 60, "budget: 60 CUs");
    check(w9::kInterleavedPeakWeightVgprs == 32, "budget: interleaved peak weight VGPR = 32");
    check(w9::kSplitPeakWeightVgprs == 16, "budget: split peak weight VGPR = 16");
    check(w9::kLdsBytes == 0u, "budget: 0 B LDS");
    check(w9::kScratchBytes == 0u, "budget: 0 B scratch");

    w9::SplitGateUpVgprBudget budget{};
    check(budget.valid(), "budget: default struct valid");
}

static void test_env_kill_switch() {
    unsetenv("STRATA_SWIFT_W9_SPLIT_GATE_UP_MMVQ");
    check(w9::env_enabled() == true, "env: unset defaults ON");

    setenv("STRATA_SWIFT_W9_SPLIT_GATE_UP_MMVQ", "", 1);
    check(w9::env_enabled() == true, "env: empty defaults ON");

    setenv("STRATA_SWIFT_W9_SPLIT_GATE_UP_MMVQ", "1", 1);
    check(w9::env_enabled() == true, "env: '1' enables");

    setenv("STRATA_SWIFT_W9_SPLIT_GATE_UP_MMVQ", "0", 1);
    check(w9::env_enabled() == false, "env: '0' disables (kill-switch)");

    unsetenv("STRATA_SWIFT_W9_SPLIT_GATE_UP_MMVQ");
}

static void test_swift_moe_shapes_q8_and_f32() {
    std::mt19937 rng(0x78009023u);
    std::uniform_real_distribution<float> w_dist(-0.08f, 0.08f);
    std::uniform_real_distribution<float> d_dist(0.01f, 0.05f);
    std::uniform_int_distribution<int> q_dist(-127, 127);

    constexpr int kN = 512;
    const int k_shapes[] = {512, 1024, 2048};
    const int col_shapes[] = {1, 4};

    for (int K : k_shapes) {
        const int n_blocks = K / w9::kQ8BlockSize;
        std::vector<float> w_gate(static_cast<std::size_t>(kN) * K);
        std::vector<float> w_up(static_cast<std::size_t>(kN) * K);
        for (float& v : w_gate) v = w_dist(rng);
        for (float& v : w_up) v = w_dist(rng);

        for (int n_cols : col_shapes) {
            std::vector<w9::Q8ActivationBlock> x_q8(static_cast<std::size_t>(n_cols) * n_blocks);
            std::vector<float> x_f32(static_cast<std::size_t>(n_cols) * K);
            for (int c = 0; c < n_cols; ++c) {
                for (int b = 0; b < n_blocks; ++b) {
                    w9::Q8ActivationBlock& blk =
                        x_q8[static_cast<std::size_t>(c) * n_blocks + b];
                    blk.d = d_dist(rng);
                    for (int i = 0; i < w9::kQ8BlockSize; ++i) {
                        const int q = q_dist(rng);
                        blk.qs[i] = static_cast<std::int8_t>(q);
                        x_f32[static_cast<std::size_t>(c) * K + b * w9::kQ8BlockSize + i] =
                            blk.d * static_cast<float>(q);
                    }
                }
            }

            std::vector<float> ref_q8(static_cast<std::size_t>(n_cols) * kN, 0.0f);
            std::vector<float> got_q8_on(static_cast<std::size_t>(n_cols) * kN, 0.0f);
            std::vector<float> got_q8_off(static_cast<std::size_t>(n_cols) * kN, 0.0f);
            ref_interleaved_q8(w_gate.data(), w_up.data(), x_q8.data(), ref_q8.data(), K, kN, n_cols);

            unsetenv("STRATA_SWIFT_W9_SPLIT_GATE_UP_MMVQ");
            const w9::SplitGateUpStats st_on = w9::swift_split_gate_up_swiglu_mmvq_w9(
                w_gate.data(), w_up.data(), x_q8.data(), got_q8_on.data(), K, kN, n_cols);

            float max_err_on = 0.0f;
            for (std::size_t i = 0; i < ref_q8.size(); ++i) {
                max_err_on = std::max(max_err_on, std::fabs(got_q8_on[i] - ref_q8[i]));
            }
            g_max_err_q8 = std::max(g_max_err_q8, max_err_on);

            check(st_on.used_split_fast_path, "q8 split ON: fast path active");
            check(st_on.weight_slot_passes == 2, "q8 split ON: 2 sequential weight passes");
            check(st_on.activation_q8_reuses == n_cols * kN, "q8 split ON: x_q8 reused");
            check(st_on.vgpr.peak_weight_vgprs_used == 16, "q8 split ON: peak_weight_vgprs == 16");
            check(std::fabs(st_on.vgpr.weight_vgpr_reduction_factor - 2.0f) < 1e-6f,
                  "q8 split ON: 2x weight-VGPR reduction");
            check(st_on.vgpr.scratch_bytes == 0u, "q8 split ON: SCR == 0 B");
            check(st_on.vgpr.valid(), "q8 split ON: vgpr budget valid");
            check(max_err_on <= 1e-5f, "q8 split ON: max_abs_err <= 1e-5");

            setenv("STRATA_SWIFT_W9_SPLIT_GATE_UP_MMVQ", "0", 1);
            const w9::SplitGateUpStats st_off = w9::swift_split_gate_up_swiglu_mmvq_w9(
                w_gate.data(), w_up.data(), x_q8.data(), got_q8_off.data(), K, kN, n_cols);

            float max_err_off = 0.0f;
            for (std::size_t i = 0; i < ref_q8.size(); ++i) {
                max_err_off = std::max(max_err_off, std::fabs(got_q8_off[i] - ref_q8[i]));
            }
            check(!st_off.used_split_fast_path, "q8 kill-switch: fast path disabled");
            check(st_off.weight_slot_passes == 1, "q8 kill-switch: interleaved 1 pass");
            check(st_off.vgpr.peak_weight_vgprs_used == 32, "q8 kill-switch: peak_weight_vgprs == 32");
            check(std::fabs(st_off.vgpr.weight_vgpr_reduction_factor - 1.0f) < 1e-6f,
                  "q8 kill-switch: 1x reduction factor");
            check(max_err_off <= 1e-5f, "q8 kill-switch: max_abs_err <= 1e-5");

            // Also verify FP32 overload parity
            std::vector<float> ref_f32(static_cast<std::size_t>(n_cols) * kN, 0.0f);
            std::vector<float> got_f32(static_cast<std::size_t>(n_cols) * kN, 0.0f);
            ref_interleaved_f32(w_gate.data(), w_up.data(), x_f32.data(), ref_f32.data(), K, kN, n_cols);

            unsetenv("STRATA_SWIFT_W9_SPLIT_GATE_UP_MMVQ");
            const w9::SplitGateUpStats st_f32 = w9::swift_split_gate_up_swiglu_mmvq_w9(
                w_gate.data(), w_up.data(), x_f32.data(), got_f32.data(), K, kN, n_cols);

            float max_err_f32 = 0.0f;
            for (std::size_t i = 0; i < ref_f32.size(); ++i) {
                max_err_f32 = std::max(max_err_f32, std::fabs(got_f32[i] - ref_f32[i]));
            }
            g_max_err_f32 = std::max(g_max_err_f32, max_err_f32);

            check(st_f32.used_split_fast_path, "f32 split ON: fast path active");
            check(st_f32.vgpr.peak_weight_vgprs_used == 16, "f32 split ON: peak_weight_vgprs == 16");
            check(max_err_f32 <= 1e-5f, "f32 split ON: max_abs_err <= 1e-5");
        }
    }
    unsetenv("STRATA_SWIFT_W9_SPLIT_GATE_UP_MMVQ");
}

int main() {
    test_dispatch_gate_and_budgets();
    test_env_kill_switch();
    test_swift_moe_shapes_q8_and_f32();

    std::printf(
        "test_swift_w9_split_gate_up_mmvq: passed=%d failed=%d "
        "max_err_q8=%.3e max_err_f32=%.3e\n",
        g_passed, g_failed, static_cast<double>(g_max_err_q8),
        static_cast<double>(g_max_err_f32));
    return (g_failed == 0) ? 0 : 1;
}
