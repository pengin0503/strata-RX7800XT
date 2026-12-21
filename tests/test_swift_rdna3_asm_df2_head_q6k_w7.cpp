// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_swift_rdna3_asm_df2_head_q6k_w7.cpp
// Unit tests for Track 3 (Wave 7 / Session 11 Part 21):
//   swift_rdna3_asm_df2_head_q6k_w7_gfx1101.hpp

#include "../engine/src/kernels/hip/swift_rdna3_asm_df2_head_q6k_w7_gfx1101.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace w7 = strata::kernels::swift_asm_df2_head_w7;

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

static void test_budgets_and_env_switch() {
    check(w7::kWaveSize == 32, "budget: Wave32");
    check(w7::kGfx1101Cus == 60, "budget: 60 CUs");
    check(w7::kLdsBytes == 0u, "budget: 0 B LDS");
    check(w7::kScratchBytes == 0u, "budget: 0 B scratch");

    unsetenv("STRATA_SWIFT_ASM_DF2_HEAD_W7");
    check(w7::env_enabled() == true, "env: unset defaults ON");

    setenv("STRATA_SWIFT_ASM_DF2_HEAD_W7", "", 1);
    check(w7::env_enabled() == true, "env: empty defaults ON");

    setenv("STRATA_SWIFT_ASM_DF2_HEAD_W7", "1", 1);
    check(w7::env_enabled() == true, "env: '1' enables");

    setenv("STRATA_SWIFT_ASM_DF2_HEAD_W7", "0", 1);
    check(w7::env_enabled() == false, "env: '0' disables (kill-switch)");

    unsetenv("STRATA_SWIFT_ASM_DF2_HEAD_W7");
}

static void test_q6k_unpack_range_and_exactness() {
    bool all_ok = true;
    bool saw_min = false;
    bool saw_max = false;

    for (uint32_t code = 0u; code < 64u; ++code) {
        const uint32_t lo4 = code & 0x0Fu;
        const uint32_t hi2 = (code >> 4u) & 0x03u;
        const int8_t expected = static_cast<int8_t>(static_cast<int32_t>(code) - 32);

        for (int hi_nib = 0; hi_nib < 2; ++hi_nib) {
            for (uint32_t qh_shift : {0u, 2u, 4u, 6u}) {
                uint32_t ql_word = 0u;
                uint32_t qh_word = 0u;
                for (int b = 0; b < 4; ++b) {
                    const uint32_t ql_byte = hi_nib ? (lo4 << 4u) : lo4;
                    const uint32_t qh_byte = hi2 << qh_shift;
                    ql_word |= ql_byte << (b * 8);
                    qh_word |= qh_byte << (b * 8);
                }
                const auto unpacked = w7::rdna3_q6k_unpack_s8x4(
                    ql_word, qh_word, hi_nib != 0, qh_shift);
                for (int b = 0; b < 4; ++b) {
                    const int8_t v = unpacked[static_cast<std::size_t>(b)];
                    if (v < -32 || v > 31 || v != expected) all_ok = false;
                    if (v == -32) saw_min = true;
                    if (v == 31) saw_max = true;
                }
            }
        }
    }

    check(all_ok, "q6k_unpack: exact signed [-32, 31] for all 64 codes x 8 layouts");
    check(saw_min && saw_max, "q6k_unpack: covers both endpoints -32 and +31");
}

static void test_q6k_dot4_iu8_parity() {
    std::mt19937 rng(0x20261221u);
    std::uniform_int_distribution<int> u6_dist(0, 63);
    std::uniform_int_distribution<int> x_dist(-128, 127);

    bool exact = true;
    for (int trial = 0; trial < 2000; ++trial) {
        uint32_t u6_p = 0u;
        uint32_t x_p = 0u;
        int32_t acc = (trial % 7) - 3;
        int32_t ref = acc;

        for (int k = 0; k < 4; ++k) {
            const uint32_t u = static_cast<uint32_t>(trial == 0 ? 0 : (trial == 1 ? 63 : u6_dist(rng)));
            const int8_t x = static_cast<int8_t>(trial == 0 ? -128 : (trial == 1 ? 127 : x_dist(rng)));
            u6_p |= u << (k * 8);
            x_p |= static_cast<uint32_t>(static_cast<uint8_t>(x)) << (k * 8);
            ref += (static_cast<int32_t>(u) - 32) * static_cast<int32_t>(x);
        }

        const int32_t got = w7::rdna3_q6k_dot4_iu8(u6_p, x_p, acc);
        if (got != ref) exact = false;
    }

    check(exact, "q6k_dot4_iu8: bit-exact parity across 2000 random + extreme trials");
}

static float ref_q6k_block_dot(const w7::Q6KBlock& blk, const int8_t* x, float x_scale) {
    double sum = 0.0;
    for (int half = 0; half < 2; ++half) {
        const uint8_t* ql = blk.ql + half * 64;
        const uint8_t* qh = blk.qh + half * 32;
        const int8_t* sc = blk.scales + half * 8;
        const int8_t* xp = x + half * 128;
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int8_t q1 = static_cast<int8_t>((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
            const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
            const int8_t q3 = static_cast<int8_t>((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
            const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
            sum += static_cast<double>(q1 * xp[l + 0] * sc[is + 0] +
                                       q2 * xp[l + 32] * sc[is + 2] +
                                       q3 * xp[l + 64] * sc[is + 4] +
                                       q4 * xp[l + 96] * sc[is + 6]);
        }
    }
    return static_cast<float>(sum * static_cast<double>(blk.d) * static_cast<double>(x_scale));
}

static void test_q6k_block_and_dpp_argmax() {
    std::mt19937 rng(0x6110114u);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> sc_dist(-16, 15);
    std::uniform_int_distribution<int> x_dist(-64, 63);

    float max_err = 0.0f;
    std::vector<float> logits(16);
    for (int r = 0; r < 16; ++r) {
        w7::Q6KBlock blk{};
        for (auto& b : blk.ql) b = static_cast<uint8_t>(byte_dist(rng));
        for (auto& b : blk.qh) b = static_cast<uint8_t>(byte_dist(rng));
        for (auto& s : blk.scales) s = static_cast<int8_t>(sc_dist(rng));
        blk.d = 0.015625f;

        std::array<int8_t, w7::kQ6KBlockElems> x{};
        for (auto& v : x) v = static_cast<int8_t>(x_dist(rng));
        const float x_scale = 0.03125f;

        const float ref = ref_q6k_block_dot(blk, x.data(), x_scale);
        const float got = w7::swift_df2_head_q6k_block_dot_w7_host(blk, x.data(), x_scale);
        logits[static_cast<std::size_t>(r)] = got;
        const float err = std::fabs(got - ref);
        if (err > max_err) max_err = err;
    }

    std::printf("[INFO] Q6_K block dot max abs err: %.3e\n", max_err);
    check(max_err <= 1e-5f, "q6k_block_dot: max abs err <= 1e-5");

    // Wave32 DPP row_shr + row_bcast reduction
    std::array<float, w7::kWaveSize> lanes{};
    double lane_ref = 0.0;
    for (int i = 0; i < w7::kWaveSize; ++i) {
        lanes[static_cast<std::size_t>(i)] = static_cast<float>(i + 1) * 0.25f;
        lane_ref += static_cast<double>(lanes[static_cast<std::size_t>(i)]);
    }
    const float got_sum = w7::rdna3_wave32_dpp_row_shr_bcast_sum_host(lanes);
    check(std::fabs(got_sum - static_cast<float>(lane_ref)) <= 1e-6f,
          "dpp_row_shr_bcast: exact Wave32 sum");

    // Argmax screen tie-breaking (lower index wins on equal score)
    const float tied[4] = {1.5f, 3.25f, 3.25f, -2.0f};
    const auto pick = w7::df2_head_argmax_screen_host(tied, 4);
    check(pick.index == 1 && pick.score == 3.25f, "argmax_screen: tie breaks to lower index");
}

static void test_rsq_nr1_accuracy() {
    float max_rel = 0.0f;
    for (float x : {1e-8f, 1e-5f, 0.01f, 0.5f, 1.0f, 3.7f, 128.0f, 1e4f, 1e8f}) {
        const float ref = 1.0f / std::sqrt(x);
        const float got = w7::rdna3_rsq_f32_nr1(x);
        const float rel = std::fabs(got - ref) / ref;
        if (rel > max_rel) max_rel = rel;
    }
    std::printf("[INFO] rsq_nr1 max rel err: %.3e\n", max_rel);
    check(max_rel <= 1e-6f, "rsq_nr1: max rel err <= 1e-6 across [1e-8, 1e8]");
}

static void test_conv_rms_silu_parity(int rows, int H, int group, bool apply_silu, const char* label) {
    std::mt19937 rng(0xD2F02026u + static_cast<unsigned>(rows * 31 + H + (apply_silu ? 7 : 0)));
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const int groups = H / group;
    const int dyn_stride = 2 * groups;

    std::vector<float> x(static_cast<std::size_t>(rows) * H);
    std::vector<float> dyn(static_cast<std::size_t>(rows) * dyn_stride);
    std::vector<float> base(static_cast<std::size_t>(2) * H);
    std::vector<float> h_in(static_cast<std::size_t>(rows) * H);
    std::vector<float> gamma(static_cast<std::size_t>(H));
    std::vector<float> got(static_cast<std::size_t>(rows) * H, 0.0f);
    std::vector<float> ref(static_cast<std::size_t>(rows) * H, 0.0f);

    for (auto& v : x) v = dist(rng);
    for (auto& v : dyn) v = dist(rng);
    for (auto& v : base) v = dist(rng);
    for (auto& v : h_in) v = dist(rng);
    for (auto& v : gamma) v = 0.5f + std::fabs(dist(rng));

    const float eps = 1e-6f;
    w7::swift_df2_other_conv_rms_silu_w7_host(
        x.data(), dyn.data(), dyn_stride, base.data(), h_in.data(), gamma.data(),
        got.data(), rows, H, group, eps, apply_silu);

    // Reference in FP64
    for (int b = 0; b < rows; ++b) {
        std::vector<double> tmp(static_cast<std::size_t>(H), 0.0);
        double ss = 0.0;
        for (int c = 0; c < H; ++c) {
            double acc = static_cast<double>(h_in[static_cast<std::size_t>(b) * H + c]);
            for (int o = 0; o < 2; ++o) {
                if (b - o < 0) continue;
                const double k = static_cast<double>(base[static_cast<std::size_t>(o) * H + c]) +
                                 static_cast<double>(dyn[static_cast<std::size_t>(b) * dyn_stride + o * groups + c / group]);
                acc += k * static_cast<double>(x[static_cast<std::size_t>(b - o) * H + c]);
            }
            tmp[static_cast<std::size_t>(c)] = acc;
            ss += acc * acc;
        }
        const double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(H) + static_cast<double>(eps));
        for (int c = 0; c < H; ++c) {
            const double y = tmp[static_cast<std::size_t>(c)] * inv_rms * static_cast<double>(gamma[static_cast<std::size_t>(c)]);
            ref[static_cast<std::size_t>(b) * H + c] = static_cast<float>(
                apply_silu ? (y / (1.0 + std::exp(-y))) : y);
        }
    }

    float max_err = 0.0f;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const float err = std::fabs(got[i] - ref[i]);
        if (err > max_err) max_err = err;
    }
    std::printf("[INFO] %s max abs err: %.3e\n", label, max_err);
    check(max_err <= 1e-5f, label);
}

int main() {
    test_budgets_and_env_switch();
    test_q6k_unpack_range_and_exactness();
    test_q6k_dot4_iu8_parity();
    test_q6k_block_and_dpp_argmax();
    test_rsq_nr1_accuracy();
    test_conv_rms_silu_parity(8, 2048, 16, false, "conv_rms(8x2048, g=16, no-silu) <= 1e-5");
    test_conv_rms_silu_parity(8, 2048, 16, true,  "conv_rms_silu(8x2048, g=16, silu) <= 1e-5");
    test_conv_rms_silu_parity(3, 63,   9,  true,  "conv_rms_silu(3x63, g=9, odd-H) <= 1e-5");

    std::printf("[SUMMARY] passed=%d failed=%d\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
