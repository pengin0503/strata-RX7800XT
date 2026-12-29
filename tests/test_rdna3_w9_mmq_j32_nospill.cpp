// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_rdna3_w9_mmq_j32_nospill.cpp
// Host unit tests for engine/src/kernels/hip/rdna3_w9_mmq_j32_nospill_gfx1101.hpp

#include "../engine/src/kernels/hip/rdna3_w9_mmq_j32_nospill_gfx1101.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::kernels::rdna3_w9_mmq_j32_nospill;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "[FAIL] %s\n", name);
    }
}

uint32_t pack_i8x4(int8_t v0, int8_t v1, int8_t v2, int8_t v3) noexcept {
    return static_cast<uint32_t>(static_cast<uint8_t>(v0)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(v1)) << 8u) |
           (static_cast<uint32_t>(static_cast<uint8_t>(v2)) << 16u) |
           (static_cast<uint32_t>(static_cast<uint8_t>(v3)) << 24u);
}

// Reference implementation using 64-bit std::size_t induction counters and
// full-unroll (8x) accumulation mirroring the pre-Wave-9 baseline.
void mmq_j32_tile_full_unroll_i64_ref(
    const uint32_t* a_q8x4,
    const uint32_t* b_q8x4,
    const float* a_scale,
    const float* b_scale,
    float* out_f32,
    std::size_t k_elems,
    const float* bias_or_acc = nullptr) {
    constexpr std::size_t kRows = 32u;
    constexpr std::size_t kCols = 16u;
    constexpr std::size_t kUnrollRef = 8u;
    const std::size_t k_words = k_elems / 4u;

    for (std::size_t row = 0u; row < kRows; ++row) {
        for (std::size_t col = 0u; col < kCols; ++col) {
            int32_t acc_i32 = 0;
            std::size_t kw = 0u;
            for (; (kw + kUnrollRef) <= k_words; kw += kUnrollRef) {
                for (std::size_t u = 0u; u < kUnrollRef; ++u) {
                    const uint32_t aw = a_q8x4[row * k_words + kw + u];
                    const uint32_t bw = b_q8x4[col * k_words + kw + u];
                    for (std::size_t lane = 0u; lane < 4u; ++lane) {
                        const int32_t av = static_cast<int32_t>(
                            static_cast<int8_t>((aw >> (lane * 8u)) & 0xFFu));
                        const int32_t bv = static_cast<int32_t>(
                            static_cast<int8_t>((bw >> (lane * 8u)) & 0xFFu));
                        acc_i32 += av * bv;
                    }
                }
            }
            for (; kw < k_words; ++kw) {
                const uint32_t aw = a_q8x4[row * k_words + kw];
                const uint32_t bw = b_q8x4[col * k_words + kw];
                for (std::size_t lane = 0u; lane < 4u; ++lane) {
                    const int32_t av = static_cast<int32_t>(
                        static_cast<int8_t>((aw >> (lane * 8u)) & 0xFFu));
                    const int32_t bv = static_cast<int32_t>(
                        static_cast<int8_t>((bw >> (lane * 8u)) & 0xFFu));
                    acc_i32 += av * bv;
                }
            }

            const std::size_t idx = row * kCols + col;
            const float init = (bias_or_acc != nullptr) ? bias_or_acc[idx] : 0.0f;
            const float scale = a_scale[row] * b_scale[col];
            // Match the production fused v_dual_fmac_f32 epilogue (`std::fmaf`),
            // not a separate mul + add.
            out_f32[idx] = std::fmaf(static_cast<float>(acc_i32), scale, init);
        }
    }
}

void test_static_contracts_and_budget() {
    static_assert(sizeof(DefaultMmqJ32Policy::idx_t) == 4,
                  "DefaultMmqJ32Policy::idx_t must be 32-bit");
    static_assert(sizeof(SignedMmqJ32Policy::idx_t) == 4,
                  "SignedMmqJ32Policy::idx_t must be 32-bit");
    static_assert(DefaultMmqJ32Policy::kUnrollJ32 == 2,
                  "gfx1101 bounded unroll factor must be 2");
    static_assert(DefaultMmqJ32Policy::kExpectedVgpr <= 64,
                  "VGPR must stay <= 64");
    static_assert(DefaultMmqJ32Policy::kExpectedScratchBytes == 0,
                  "SCR must stay 0 B");
    static_assert(DefaultMmqJ32Policy::kExpectedMinOccupancy >= 3,
                  "Occupancy must stay >= 3 waves/SIMD");
    static_assert(DefaultMmqJ32Policy::is_zero_spill(),
                  "Policy must certify zero-spill");
    static_assert(DefaultMmqJ32Policy::estimate_vgpr_saved_vs_full_unroll_i64() > 0,
                  "Bounded unroll + 32-bit idx must save VGPRs");

    constexpr MmqJ32ResourceBudget b = get_default_budget();
    check(b.idx_bytes == 4, "budget idx_bytes == 4");
    check(b.unroll_factor == 2, "budget unroll_factor == 2");
    check(b.estimated_vgpr <= 64, "budget estimated_vgpr <= 64");
    check(b.estimated_scratch_bytes == 0, "budget estimated_scratch_bytes == 0");
    check(b.estimated_lds_bytes == 0, "budget estimated_lds_bytes == 0");
    check(b.min_occupancy_waves_per_simd >= 3, "budget min_occupancy >= 3");
    check(b.vgpr_saved_vs_i64_idx >= 1 && b.vgpr_saved_vs_i64_idx <= 3,
          "32-bit idx saves 1-3 VGPRs per instantiation");

    std::printf(
        "Budget: unroll=%d idx=%dB VGPR=%d/64 SCR=%dB LDS=%dB occ>=%d waves/SIMD "
        "(saved %d VGPRs vs i64 idx, %d vs full-unroll-8+i64)\n",
        b.unroll_factor,
        b.idx_bytes,
        b.estimated_vgpr,
        b.estimated_scratch_bytes,
        b.estimated_lds_bytes,
        b.min_occupancy_waves_per_simd,
        b.vgpr_saved_vs_i64_idx,
        DefaultMmqJ32Policy::estimate_vgpr_saved_vs_full_unroll_i64());
}

void test_env_kill_switch_and_args() {
    unsetenv("STRATA_W9_MMQ_J32_NOSPILL");
    check(env_enabled(), "env unset defaults to ON");

    setenv("STRATA_W9_MMQ_J32_NOSPILL", "1", 1);
    check(env_enabled(), "env=1 is ON");

    setenv("STRATA_W9_MMQ_J32_NOSPILL", "0", 1);
    check(!env_enabled(), "env=0 disables kernel");

    std::array<uint32_t, 32 * 8> a{};
    std::array<uint32_t, 16 * 8> b{};
    std::array<float, 32> as{};
    std::array<float, 16> bs{};
    std::array<float, 32 * 16> out{};
    check(!rdna3_mmq_j32_tile_nospill_w9(
              a.data(), b.data(), as.data(), bs.data(), out.data(), 32u),
          "kernel returns false when killed");

    unsetenv("STRATA_W9_MMQ_J32_NOSPILL");
    check(!rdna3_mmq_j32_tile_nospill_w9(
              a.data(), b.data(), as.data(), bs.data(), out.data(), 30u),
          "kernel rejects K not divisible by 4");
    check(!rdna3_mmq_j32_tile_nospill_w9(
              nullptr, b.data(), as.data(), bs.data(), out.data(), 32u),
          "kernel rejects null pointer");
}

void test_dot4_corners() {
    const uint32_t p_min = pack_i8x4(-128, -128, -128, -128);
    const uint32_t p_max = pack_i8x4(127, 127, 127, 127);
    const uint32_t p_mix = pack_i8x4(-128, 127, -1, 0);

    check(rdna3_dot4_s8x4_via_iu8(p_min, p_min, 0) == 4 * 128 * 128,
          "dot4 (-128, -128) exact");
    check(rdna3_dot4_s8x4_via_iu8(p_min, p_max, 0) == 4 * (-128) * 127,
          "dot4 (-128, 127) exact");
    check(rdna3_dot4_s8x4_via_iu8(p_mix, p_max, 17) == 17 + (-128 + 127 - 1) * 127,
          "dot4 mixed with acc exact");
}

void test_tile_parity_for_k(uint32_t k_elems, uint32_t seed) {
    const std::size_t k_words = static_cast<std::size_t>(k_elems / 4u);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> q_dist(-128, 127);
    std::uniform_real_distribution<float> s_dist(0.001f, 0.25f);
    std::uniform_real_distribution<float> b_dist(-2.0f, 2.0f);

    std::vector<uint32_t> a_q8(static_cast<std::size_t>(kTileRows) * k_words);
    std::vector<uint32_t> b_q8(static_cast<std::size_t>(kTileCols) * k_words);
    std::array<float, kTileRows> a_scale{};
    std::array<float, kTileCols> b_scale{};
    std::array<float, kTileElems> bias{};
    std::array<float, kTileElems> ref{};
    std::array<float, kTileElems> got_u32{};
    std::array<float, kTileElems> got_i32{};

    for (auto& w : a_q8) {
        w = pack_i8x4(static_cast<int8_t>(q_dist(rng)),
                      static_cast<int8_t>(q_dist(rng)),
                      static_cast<int8_t>(q_dist(rng)),
                      static_cast<int8_t>(q_dist(rng)));
    }
    for (auto& w : b_q8) {
        w = pack_i8x4(static_cast<int8_t>(q_dist(rng)),
                      static_cast<int8_t>(q_dist(rng)),
                      static_cast<int8_t>(q_dist(rng)),
                      static_cast<int8_t>(q_dist(rng)));
    }
    for (float& s : a_scale) s = s_dist(rng);
    for (float& s : b_scale) s = s_dist(rng);
    for (float& v : bias) v = b_dist(rng);

    // Pass 1: without bias
    mmq_j32_tile_full_unroll_i64_ref(
        a_q8.data(), b_q8.data(), a_scale.data(), b_scale.data(),
        ref.data(), static_cast<std::size_t>(k_elems), nullptr);

    const bool ok_u32 = rdna3_mmq_j32_tile_nospill_w9<DefaultMmqJ32Policy>(
        a_q8.data(), b_q8.data(), a_scale.data(), b_scale.data(),
        got_u32.data(), k_elems, nullptr);
    const bool ok_i32 = rdna3_mmq_j32_tile_nospill_w9<SignedMmqJ32Policy>(
        a_q8.data(), b_q8.data(), a_scale.data(), b_scale.data(),
        got_i32.data(), k_elems, nullptr);

    bool bit_exact_u32 = (std::memcmp(ref.data(), got_u32.data(), sizeof(ref)) == 0);
    bool bit_exact_i32 = (std::memcmp(ref.data(), got_i32.data(), sizeof(ref)) == 0);

    float max_abs_err = 0.0f;
    for (std::size_t i = 0; i < kTileElems; ++i) {
        max_abs_err = std::max(max_abs_err, std::fabs(got_u32[i] - ref[i]));
    }

    char label[128];
    std::snprintf(label, sizeof(label), "K=%u uint32_t policy bit-exact (no bias)", k_elems);
    check(ok_u32 && bit_exact_u32, label);
    std::snprintf(label, sizeof(label), "K=%u int32_t policy bit-exact (no bias)", k_elems);
    check(ok_i32 && bit_exact_i32, label);

    // Pass 2: with additive bias/accumulator
    mmq_j32_tile_full_unroll_i64_ref(
        a_q8.data(), b_q8.data(), a_scale.data(), b_scale.data(),
        ref.data(), static_cast<std::size_t>(k_elems), bias.data());

    const bool ok_bias = rdna3_mmq_j32_tile_nospill_w9<DefaultMmqJ32Policy>(
        a_q8.data(), b_q8.data(), a_scale.data(), b_scale.data(),
        got_u32.data(), k_elems, bias.data());
    const bool bit_exact_bias =
        (std::memcmp(ref.data(), got_u32.data(), sizeof(ref)) == 0);
    float max_abs_err_bias = 0.0f;
    for (std::size_t i = 0; i < kTileElems; ++i) {
        max_abs_err_bias = std::max(max_abs_err_bias, std::fabs(got_u32[i] - ref[i]));
    }

    std::snprintf(label, sizeof(label), "K=%u uint32_t policy bit-exact (with bias)", k_elems);
    check(ok_bias && bit_exact_bias, label);

    std::printf("Parity K=%3u: max_abs_err=%.8e (bias=%.8e) bit_exact=%s\n",
                k_elems,
                static_cast<double>(max_abs_err),
                static_cast<double>(max_abs_err_bias),
                (bit_exact_u32 && bit_exact_i32 && bit_exact_bias) ? "YES" : "NO");
}

}  // namespace

int main() {
    test_static_contracts_and_budget();
    test_env_kill_switch_and_args();
    test_dot4_corners();
    test_tile_parity_for_k(32u, 20261221u);
    test_tile_parity_for_k(128u, 20261222u);
    test_tile_parity_for_k(512u, 20261223u);

    std::printf("Summary: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
