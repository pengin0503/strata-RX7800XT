// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// Unit tests for Track 2 (Session 11 Part 20 — Wave 6 Deep RDNA3 gfx1101
// Inline-ASM Kernel Fusion: Swift QSA Sparse Attention + Asymmetric 4.75 bpw
// Rotated KV --kv k5v4).

#include "swift_rdna3_asm_qsa_k5v4_w6_gfx1101.hpp"

#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace w6 = strata::q4lite::swift_rdna3_asm_qsa_k5v4_w6;

namespace {

uint32_t xorshift32(uint32_t& state) noexcept {
    uint32_t x = state;
    x ^= x << 13u;
    x ^= x >> 17u;
    x ^= x << 5u;
    state = x;
    return x;
}

float rand_f32(uint32_t& state, float lo, float hi) noexcept {
    const double u = static_cast<double>(xorshift32(state)) / 4294967295.0;
    return static_cast<float>(lo + u * (hi - lo));
}

void assert_eq_f32_0ulp(float got, float expected, const char* label) {
    const uint32_t g = std::bit_cast<uint32_t>(got);
    const uint32_t e = std::bit_cast<uint32_t>(expected);
    if (g != e) {
        std::fprintf(stderr, "FAIL [%s]: got=%.9g (0x%08x) expected=%.9g (0x%08x)\n",
                     label, got, g, expected, e);
        std::abort();
    }
}

void test_env_default_on_and_kill_switch() {
    // Unset -> default ON (1)
    unsetenv("STRATA_SWIFT_ASM_QSA_K5V4_W6");
    w6::reset_swift_rdna3_asm_qsa_k5v4_w6_env_cache_for_test();
    assert(w6::swift_rdna3_asm_qsa_k5v4_w6_enabled());

    // Kill-switch "0" -> disabled
    setenv("STRATA_SWIFT_ASM_QSA_K5V4_W6", "0", 1);
    w6::reset_swift_rdna3_asm_qsa_k5v4_w6_env_cache_for_test();
    assert(!w6::swift_rdna3_asm_qsa_k5v4_w6_enabled());

    // Explicit "1" -> enabled
    setenv("STRATA_SWIFT_ASM_QSA_K5V4_W6", "1", 1);
    w6::reset_swift_rdna3_asm_qsa_k5v4_w6_env_cache_for_test();
    assert(w6::swift_rdna3_asm_qsa_k5v4_w6_enabled());

    // Empty string -> default ON (1)
    setenv("STRATA_SWIFT_ASM_QSA_K5V4_W6", "", 1);
    w6::reset_swift_rdna3_asm_qsa_k5v4_w6_env_cache_for_test();
    assert(w6::swift_rdna3_asm_qsa_k5v4_w6_enabled());

    unsetenv("STRATA_SWIFT_ASM_QSA_K5V4_W6");
    w6::reset_swift_rdna3_asm_qsa_k5v4_w6_env_cache_for_test();

    // Exact invariants check
    static_assert(w6::kLdsBytes == 0);
    static_assert(w6::kScratchBytes == 0);
    static_assert(w6::kWaveSize == 32);
    static_assert(w6::kKvPairBytes == 38);
    assert(std::fabs((static_cast<double>(w6::kKvPairBytes) * 8.0) / 64.0 - 4.75) < 1e-12);
    std::printf("[PASS] env_default_on_and_kill_switch\n");
}

void test_fwht32_involution_and_l2_norm() {
    auto check_vec = [](const std::array<float, 32>& x, const char* label) {
        const auto y = w6::rdna3_fwht32_ds_swizzle(x);
        const auto z = w6::rdna3_fwht32_ds_swizzle(y);

        double norm_x2 = 0.0;
        double norm_y2 = 0.0;
        double max_inv_err = 0.0;
        for (int i = 0; i < 32; ++i) {
            const double xi = static_cast<double>(x[static_cast<std::size_t>(i)]);
            const double yi = static_cast<double>(y[static_cast<std::size_t>(i)]);
            const double zi = static_cast<double>(z[static_cast<std::size_t>(i)]);
            norm_x2 += xi * xi;
            norm_y2 += yi * yi;
            const double err = std::fabs(zi - xi);
            if (err > max_inv_err) max_inv_err = err;
        }
        const double norm_x = std::sqrt(norm_x2);
        const double norm_y = std::sqrt(norm_y2);
        const double norm_err = std::fabs(norm_y - norm_x);

        if (max_inv_err >= 1e-6 || norm_err >= 1e-6) {
            std::fprintf(stderr, "FAIL [%s]: max_inv_err=%.3e norm_err=%.3e\n",
                         label, max_inv_err, norm_err);
            std::abort();
        }
    };

    // 1. All-ones vector (DC concentrates into lane 0)
    std::array<float, 32> ones{};
    ones.fill(1.0f);
    check_vec(ones, "ones");
    const auto ones_t = w6::rdna3_fwht32_ds_swizzle(ones);
    assert(std::fabs(ones_t[0] - std::sqrt(32.0f)) < 1e-5f);
    for (int i = 1; i < 32; ++i) {
        assert(std::fabs(ones_t[static_cast<std::size_t>(i)]) < 1e-6f);
    }

    // 2. Unit impulse at several lanes
    for (int idx : {0, 1, 7, 15, 16, 31}) {
        std::array<float, 32> imp{};
        imp[static_cast<std::size_t>(idx)] = 1.0f;
        check_vec(imp, "impulse");
    }

    // 3. Alternating signs
    std::array<float, 32> alt{};
    for (int i = 0; i < 32; ++i) {
        alt[static_cast<std::size_t>(i)] = (i % 2 == 0) ? 1.5f : -1.5f;
    }
    check_vec(alt, "alternating");

    // 4. 64 deterministic pseudo-random vectors
    uint32_t rng = 0xC0FFEE42u;
    for (int trial = 0; trial < 64; ++trial) {
        std::array<float, 32> rv{};
        for (int i = 0; i < 32; ++i) {
            rv[static_cast<std::size_t>(i)] = rand_f32(rng, -2.0f, 2.0f);
        }
        check_vec(rv, "random");
    }

    // 5. Cross-check against FP64 Sylvester Hadamard matrix H_32 / sqrt(32)
    std::array<float, 32> probe{};
    for (int i = 0; i < 32; ++i) {
        probe[static_cast<std::size_t>(i)] = rand_f32(rng, -1.0f, 1.0f);
    }
    const auto got = w6::rdna3_fwht32_ds_swizzle(probe);
    const double inv_sqrt32 = 1.0 / std::sqrt(32.0);
    for (int r = 0; r < 32; ++r) {
        double ref = 0.0;
        for (int c = 0; c < 32; ++c) {
            const int pop = __builtin_popcount(static_cast<unsigned int>(r & c));
            const double sign = (pop & 1) ? -1.0 : 1.0;
            ref += sign * static_cast<double>(probe[static_cast<std::size_t>(c)]);
        }
        ref *= inv_sqrt32;
        assert(std::fabs(static_cast<double>(got[static_cast<std::size_t>(r)]) - ref) < 1e-6);
    }
    std::printf("[PASS] fwht32_involution_and_l2_norm\n");
}

void test_k5_v4_pack_unpack_bit_exact() {
    // Sweep every single K5 code [0..31] and V4 code [0..15] across all 32 lanes
    for (int offset = 0; offset < 32; ++offset) {
        std::array<uint8_t, w6::kBlockElems> k_in{};
        std::array<uint8_t, w6::kBlockElems> v_in{};
        for (int i = 0; i < w6::kBlockElems; ++i) {
            k_in[static_cast<std::size_t>(i)] = static_cast<uint8_t>((i + offset) & 0x1F);
            v_in[static_cast<std::size_t>(i)] = static_cast<uint8_t>((i + offset) & 0x0F);
        }

        uint32_t k_words[w6::kK5Words]{};
        uint32_t v_words[w6::kV4Words]{};
        w6::pack_k5_v4_block(k_in, v_in, k_words, v_words);

        for (uint32_t i = 0u; i < static_cast<uint32_t>(w6::kBlockElems); ++i) {
            uint32_t k_out = 0xDEADBEEFu;
            uint32_t v_out = 0xDEADBEEFu;
            w6::rdna3_unpack_k5_v4_bfe_perm(k_words, v_words, i, k_out, v_out);
            assert(k_out == k_in[i]);
            assert(v_out == v_in[i]);
        }
    }

    // All-max boundary pattern (K5 = 31, V4 = 15)
    std::array<uint8_t, w6::kBlockElems> k_max{};
    std::array<uint8_t, w6::kBlockElems> v_max{};
    k_max.fill(31u);
    v_max.fill(15u);
    uint32_t kw[w6::kK5Words]{};
    uint32_t vw[w6::kV4Words]{};
    w6::pack_k5_v4_block(k_max, v_max, kw, vw);
    for (uint32_t i = 0u; i < 32u; ++i) {
        uint32_t ko = 0u, vo = 0u;
        w6::rdna3_unpack_k5_v4_bfe_perm(kw, vw, i, ko, vo);
        assert(ko == 31u);
        assert(vo == 15u);
    }

    // Pseudo-random fuzz over 256 blocks
    uint32_t rng = 0x13579BDFu;
    for (int t = 0; t < 256; ++t) {
        std::array<uint8_t, w6::kBlockElems> kr{};
        std::array<uint8_t, w6::kBlockElems> vr{};
        for (int i = 0; i < 32; ++i) {
            kr[static_cast<std::size_t>(i)] = static_cast<uint8_t>(xorshift32(rng) & 0x1Fu);
            vr[static_cast<std::size_t>(i)] = static_cast<uint8_t>(xorshift32(rng) & 0x0Fu);
        }
        w6::pack_k5_v4_block(kr, vr, kw, vw);
        for (uint32_t i = 0u; i < 32u; ++i) {
            uint32_t ko = 0u, vo = 0u;
            w6::rdna3_unpack_k5_v4_bfe_perm(kw, vw, i, ko, vo);
            assert(ko == kr[i]);
            assert(vo == vr[i]);
        }
    }
    std::printf("[PASS] k5_v4_pack_unpack_bit_exact\n");
}

void test_k5_q8_dot4_iu8_and_vopd() {
    // Unsigned K5 [0..31] x signed Q8 [-128..127]
    assert(w6::rdna3_k5_q8_dot4_iu8(
               w6::pack_u8x4(0, 1, 15, 31),
               w6::pack_i8x4(-128, -1, 2, 127),
               0) == (0 * -128 + 1 * -1 + 15 * 2 + 31 * 127));

    // Non-zero accumulator
    assert(w6::rdna3_k5_q8_dot4_iu8(
               w6::pack_u8x4(31, 31, 31, 31),
               w6::pack_i8x4(-128, -128, -128, -128),
               100) == (4 * 31 * -128 + 100));

    // Max unsigned u8 x max signed i8 edge case
    assert(w6::rdna3_k5_q8_dot4_iu8(
               w6::pack_u8x4(255, 255, 255, 255),
               w6::pack_i8x4(127, 127, 127, 127),
               0) == (4 * 255 * 127));

    // 32-bit wrap-around check (no UB)
    assert(w6::rdna3_k5_q8_dot4_iu8(
               w6::pack_u8x4(1, 0, 0, 0),
               w6::pack_i8x4(1, 0, 0, 0),
               std::numeric_limits<int32_t>::max()) ==
           std::numeric_limits<int32_t>::min());

    assert(w6::rdna3_k5_q8_dot4_iu8(
               w6::pack_u8x4(1, 0, 0, 0),
               w6::pack_i8x4(-1, 0, 0, 0),
               std::numeric_limits<int32_t>::min()) ==
           std::numeric_limits<int32_t>::max());

    // VOPD dual FMAC check
    float acc0 = 1.25f, acc1 = -3.5f;
    w6::rdna3_vopd_dual_fmac_f32(acc0, 2.5f, -4.0f, acc1, 0.75f, 8.0f);
    assert_eq_f32_0ulp(acc0, std::fmaf(2.5f, -4.0f, 1.25f), "vopd_acc0");
    assert_eq_f32_0ulp(acc1, std::fmaf(0.75f, 8.0f, -3.5f), "vopd_acc1");

    std::printf("[PASS] k5_q8_dot4_iu8_and_vopd\n");
}

void test_attention_parity_vs_fp64() {
    uint32_t rng = 0xCAFEBABEu;
    const float q_scale = 0.045f;
    const float inv_sqrt_d = 1.0f / std::sqrt(32.0f);

    for (int n_tokens : {1, 7, 32}) {
        std::array<float, 32> q_f32{};
        for (int i = 0; i < 32; ++i) {
            q_f32[static_cast<std::size_t>(i)] = rand_f32(rng, -2.0f, 2.0f);
        }

        std::vector<uint32_t> k_packed(static_cast<std::size_t>(n_tokens * w6::kK5Words), 0u);
        std::vector<uint32_t> v_packed(static_cast<std::size_t>(n_tokens * w6::kV4Words), 0u);
        std::vector<float> k_scales(static_cast<std::size_t>(n_tokens), 0.0f);
        std::vector<float> v_scales(static_cast<std::size_t>(n_tokens), 0.0f);

        std::vector<std::array<uint8_t, 32>> k_raw(static_cast<std::size_t>(n_tokens));
        std::vector<std::array<uint8_t, 32>> v_raw(static_cast<std::size_t>(n_tokens));

        for (int t = 0; t < n_tokens; ++t) {
            for (int i = 0; i < 32; ++i) {
                k_raw[static_cast<std::size_t>(t)][static_cast<std::size_t>(i)] =
                    static_cast<uint8_t>(xorshift32(rng) & 0x1Fu);
                v_raw[static_cast<std::size_t>(t)][static_cast<std::size_t>(i)] =
                    static_cast<uint8_t>(xorshift32(rng) & 0x0Fu);
            }
            w6::pack_k5_v4_block(
                k_raw[static_cast<std::size_t>(t)],
                v_raw[static_cast<std::size_t>(t)],
                k_packed.data() + t * w6::kK5Words,
                v_packed.data() + t * w6::kV4Words);
            k_scales[static_cast<std::size_t>(t)] = rand_f32(rng, 0.01f, 0.15f);
            v_scales[static_cast<std::size_t>(t)] = rand_f32(rng, 0.05f, 0.50f);
        }

        const auto got = w6::swift_qsa_k5v4_asm_w6_host(
            q_f32, k_packed.data(), v_packed.data(),
            k_scales.data(), v_scales.data(),
            q_scale, inv_sqrt_d, n_tokens);

        // Independent FP64 reference (Sylvester H_32 / sqrt(32) + quantized dot + softmax)
        std::array<double, 32> q_rot64{};
        const double isq = 1.0 / std::sqrt(32.0);
        for (int r = 0; r < 32; ++r) {
            double s = 0.0;
            for (int c = 0; c < 32; ++c) {
                const int pop = __builtin_popcount(static_cast<unsigned int>(r & c));
                s += ((pop & 1) ? -1.0 : 1.0) * static_cast<double>(q_f32[static_cast<std::size_t>(c)]);
            }
            q_rot64[static_cast<std::size_t>(r)] = s * isq;
        }
        std::array<int8_t, 32> q8_ref{};
        for (int i = 0; i < 32; ++i) {
            const double sc = q_rot64[static_cast<std::size_t>(i)] / static_cast<double>(q_scale);
            const double cl = std::fmin(std::fmax(std::rint(sc), -127.0), 127.0);
            q8_ref[static_cast<std::size_t>(i)] = static_cast<int8_t>(cl);
        }

        std::vector<double> scores64(static_cast<std::size_t>(n_tokens), 0.0);
        double max_score = -1e30;
        for (int t = 0; t < n_tokens; ++t) {
            int64_t dot = 0;
            for (int i = 0; i < 32; ++i) {
                dot += static_cast<int64_t>(q8_ref[static_cast<std::size_t>(i)]) *
                       static_cast<int64_t>(k_raw[static_cast<std::size_t>(t)][static_cast<std::size_t>(i)]);
            }
            const double sc = static_cast<double>(dot) *
                              static_cast<double>(q_scale) *
                              static_cast<double>(k_scales[static_cast<std::size_t>(t)]) *
                              static_cast<double>(inv_sqrt_d);
            scores64[static_cast<std::size_t>(t)] = sc;
            if (sc > max_score) max_score = sc;
        }

        double denom = 0.0;
        std::vector<double> probs(static_cast<std::size_t>(n_tokens), 0.0);
        for (int t = 0; t < n_tokens; ++t) {
            probs[static_cast<std::size_t>(t)] = std::exp(scores64[static_cast<std::size_t>(t)] - max_score);
            denom += probs[static_cast<std::size_t>(t)];
        }

        double max_err = 0.0;
        for (int i = 0; i < 32; ++i) {
            double ref = 0.0;
            for (int t = 0; t < n_tokens; ++t) {
                const double v_deq = (static_cast<double>(v_raw[static_cast<std::size_t>(t)][static_cast<std::size_t>(i)]) - 7.5) *
                                     static_cast<double>(v_scales[static_cast<std::size_t>(t)]);
                ref += (probs[static_cast<std::size_t>(t)] / denom) * v_deq;
            }
            const double err = std::fabs(static_cast<double>(got[static_cast<std::size_t>(i)]) - ref);
            if (err > max_err) max_err = err;
        }
        if (max_err >= 1e-5) {
            std::fprintf(stderr, "FAIL [attention_parity n=%d]: max_err=%.3e\n", n_tokens, max_err);
            std::abort();
        }
        std::printf("[PASS] attention_parity_vs_fp64 (n_tokens=%d, max_err=%.3e)\n",
                    n_tokens, max_err);
    }
}

} // namespace

int main() {
    // Reference table with alternating signs, including selects outside 0..12.
    const uint32_t lo = 0x806512ffu, hi = 0x7f34e156u;
    const std::array<uint8_t, 8> bytes = {0xff,0x12,0x65,0x80,0x56,0xe1,0x34,0x7f};
    for (unsigned sel = 0; sel < 256; ++sel) {
        const uint32_t expect = sel < 8 ? bytes[sel] :
            sel < 12 ? ((bytes[1 + 2 * (sel - 8)] & 0x80u) ? 255u : 0u) :
            sel == 12 ? 0u : 255u;
        for (unsigned lane = 0; lane < 4; ++lane) {
            uint32_t selectors = 0x0c0c0c0cu;
            selectors = (selectors & ~(255u << (lane * 8))) | (sel << (lane * 8));
            assert(w6::rdna3_perm_b32(hi,lo,selectors) == (expect << (lane * 8)));
            assert(strata::rdna3::perm_b32(hi,lo,selectors) == (expect << (lane * 8)));
        }
    }

    test_env_default_on_and_kill_switch();
    test_fwht32_involution_and_l2_norm();
    test_k5_v4_pack_unpack_bit_exact();
    test_k5_q8_dot4_iu8_and_vopd();
    test_attention_parity_vs_fp64();
    std::printf("ALL TRACK 2 WAVE 6 TESTS PASSED\n");
    return 0;
}
