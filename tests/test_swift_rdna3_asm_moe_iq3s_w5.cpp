// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_swift_rdna3_asm_moe_iq3s_w5.cpp
// Unit tests for Track 3 (Session 11 Part 19 — Wave 5):
//   swift_rdna3_asm_moe_iq3s_w5_gfx1101.hpp

#include "swift_rdna3_asm_moe_iq3s_w5_gfx1101.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>

namespace w5 = strata::kernels::swift_asm_moe_iq3s_w5;

namespace {

int set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    return _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) {
        return unsetenv(name);
    }
    return setenv(name, value, 1);
#endif
}

void test_invariants_and_env_switch() {
    static_assert(w5::kWaveSize == 32);
    static_assert(w5::kCuCountGfx1101 == 60);
    static_assert(w5::kLdsBytes == 0);
    static_assert(w5::kScratchBytes == 0);
    static_assert(sizeof(w5::BlockQ8_1W5) == 36u);

    // Unset -> default ON (1)
    assert(set_env_var("STRATA_SWIFT_ASM_MOE_IQ3S_W5", nullptr) == 0);
    assert(w5::swift_asm_moe_iq3s_w5_enabled());

    // Empty string -> default ON (1)
    assert(set_env_var("STRATA_SWIFT_ASM_MOE_IQ3S_W5", "") == 0);
    assert(w5::swift_asm_moe_iq3s_w5_enabled());

    // "1" -> ON
    assert(set_env_var("STRATA_SWIFT_ASM_MOE_IQ3S_W5", "1") == 0);
    assert(w5::swift_asm_moe_iq3s_w5_enabled());

    // "0" -> OFF (kill-switch)
    assert(set_env_var("STRATA_SWIFT_ASM_MOE_IQ3S_W5", "0") == 0);
    assert(!w5::swift_asm_moe_iq3s_w5_enabled());

    // Restore unset
    assert(set_env_var("STRATA_SWIFT_ASM_MOE_IQ3S_W5", nullptr) == 0);
    assert(w5::swift_asm_moe_iq3s_w5_enabled());
}

void test_fast_silu_accuracy() {
    double max_abs_err = 0.0;
    double max_rel_err = 0.0;

    // Dense sweep across [-100, 100]
    for (int i = -2000; i <= 2000; ++i) {
        const float x = static_cast<float>(i) * 0.05f;
        const float got = w5::rdna3_fast_silu_f32(x);
        const double xd = static_cast<double>(x);
        const double ref = xd / (1.0 + std::exp(-xd));
        const double abs_err = std::fabs(static_cast<double>(got) - ref);
        const double rel_err = abs_err / std::fmax(std::fabs(ref), 1.0);
        if (abs_err > max_abs_err) max_abs_err = abs_err;
        if (rel_err > max_rel_err) max_rel_err = rel_err;
        assert(std::isfinite(got));
        assert(rel_err < 2e-6);
    }

    // Extreme clamps
    assert(w5::rdna3_fast_silu_f32(80.0f) == 80.0f);
    assert(w5::rdna3_fast_silu_f32(120.0f) == 120.0f);
    assert(std::fabs(w5::rdna3_fast_silu_f32(-80.0f)) < 1e-30f);
    assert(std::fabs(w5::rdna3_fast_silu_f32(-120.0f)) < 1e-30f);
    assert(w5::rdna3_fast_silu_f32(0.0f) == 0.0f);

    std::cout << "[INFO] fast_silu max_abs_err=" << max_abs_err
              << " max_rel_err=" << max_rel_err << "\n";
}

void test_pack_unpack_4xi8_exact() {
    const std::array<std::array<int8_t, 4>, 6> cases = {{
        {0, 0, 0, 0},
        {-128, -127, 127, -1},
        {1, -1, 127, -128},
        {-64, 63, -32, 31},
        {15, -15, 7, -7},
        {42, -42, 100, -100},
    }};
    for (const auto& c : cases) {
        const uint32_t packed = w5::rdna3_pack_4xi8_perm(c[0], c[1], c[2], c[3]);
        for (uint32_t i = 0u; i < 4u; ++i) {
            const int32_t got = w5::rdna3_unpack_i8_bfe(packed, i);
            assert(got == static_cast<int32_t>(c[i]));
        }
    }

    std::mt19937 rng(20261221u);
    std::uniform_int_distribution<int> dist(-128, 127);
    for (int t = 0; t < 2000; ++t) {
        const int8_t b0 = static_cast<int8_t>(dist(rng));
        const int8_t b1 = static_cast<int8_t>(dist(rng));
        const int8_t b2 = static_cast<int8_t>(dist(rng));
        const int8_t b3 = static_cast<int8_t>(dist(rng));
        const uint32_t packed = w5::rdna3_pack_4xi8_perm(b0, b1, b2, b3);
        assert(w5::rdna3_unpack_i8_bfe(packed, 0u) == static_cast<int32_t>(b0));
        assert(w5::rdna3_unpack_i8_bfe(packed, 1u) == static_cast<int32_t>(b1));
        assert(w5::rdna3_unpack_i8_bfe(packed, 2u) == static_cast<int32_t>(b2));
        assert(w5::rdna3_unpack_i8_bfe(packed, 3u) == static_cast<int32_t>(b3));
    }
}

void test_q81_dsy_raw_xi_bit_exact() {
    std::mt19937 rng(19003u);
    std::uniform_real_distribution<float> dist(-3.5f, 3.5f);

    std::array<float, 32> gate{};
    std::array<float, 32> up{};
    std::array<uint32_t, 8> grid_words{};
    for (int i = 0; i < 32; ++i) {
        gate[static_cast<std::size_t>(i)] = dist(rng);
        up[static_cast<std::size_t>(i)] = dist(rng);
    }
    for (int g = 0; g < 8; ++g) {
        grid_words[static_cast<std::size_t>(g)] = 0x0f070501u;
    }

    w5::BlockQ8_1W5 blk{};
    int32_t dot_out = 0;
    w5::swift_moe_iq3s_asm_w5_host_ref(
        gate.data(), up.data(), grid_words.data(), 0xA55A5AA5u, blk, dot_out);

    // Independent Wave32 DPP butterfly reference matching iq_kernels_lds_fused.cuh kRawXi
    std::array<float, 32> xi{};
    for (int i = 0; i < 32; ++i) {
        const std::size_t idx = static_cast<std::size_t>(i);
        xi[idx] = w5::rdna3_fast_silu_f32(gate[idx]) * up[idx];
    }
    const float expected_sum_xi = w5::rdna3_wave32_dpp_sum_f32_host(xi);
    const uint16_t expected_s_bits = w5::q8_1_finite_f16_bits(expected_sum_xi);
    assert(blk.s_bits == expected_s_bits);

    const float expected_amax = w5::rdna3_wave32_dpp_absmax_f32_host(xi);
    const uint16_t expected_d_bits = w5::q8_1_finite_f16_bits(expected_amax / 127.0f);
    assert(blk.d_bits == expected_d_bits);

    // Verify zero block produces exact zero ds
    std::array<float, 32> zeros{};
    w5::BlockQ8_1W5 zblk{};
    int32_t zdot = 123;
    w5::swift_moe_iq3s_asm_w5_host_ref(
        zeros.data(), zeros.data(), grid_words.data(), 0u, zblk, zdot);
    assert(zblk.d_bits == 0u);
    assert(zblk.s_bits == 0u);
    assert(zdot == 0);

    // Verify kRawXi clamping to +/-65504.0f
    std::array<float, 32> big_gate{};
    std::array<float, 32> big_up{};
    big_gate.fill(20.0f);
    big_up.fill(200.0f);  // sum(xi) ~ 32 * 4000 = 128000 > 65504
    w5::BlockQ8_1W5 bblk{};
    int32_t bdot = 0;
    w5::swift_moe_iq3s_asm_w5_host_ref(
        big_gate.data(), big_up.data(), grid_words.data(), 0u, bblk, bdot);
    assert(bblk.s_bits == w5::f32_to_f16_bits(w5::kHalfMax));
}

void test_iq3s_dot4_iu8_exact() {
    // Exhaustive sign masks with int8(-128) edge case
    const uint32_t grid_edge = 0x0f0b0501u;  // {1, 5, 11, 15}
    const uint32_t q8_edge = w5::rdna3_pack_4xi8_perm(-128, 127, -128, 1);
    const std::array<int32_t, 4> q8_vals = {-128, 127, -128, 1};
    const std::array<int32_t, 4> g_vals = {1, 5, 11, 15};

    for (uint32_t smask = 0u; smask < 16u; ++smask) {
        const int32_t acc_init = static_cast<int32_t>(smask) * 17 - 100;
        const int32_t got = w5::rdna3_iq3s_dot4_iu8(grid_edge, smask, q8_edge, acc_init);
        int32_t ref = acc_init;
        for (uint32_t k = 0u; k < 4u; ++k) {
            const int32_t sign = ((smask >> k) & 1u) ? -1 : 1;
            ref += sign * g_vals[k] * q8_vals[k];
        }
        assert(got == ref);
    }

    // Randomized fuzz covering full uint8 grid [0, 255] and int8 [-128, 127]
    std::mt19937 rng(777555u);
    std::uniform_int_distribution<int> gdist(0, 255);
    std::uniform_int_distribution<int> qdist(-128, 127);
    std::uniform_int_distribution<uint32_t> sdist(0u, 15u);
    std::uniform_int_distribution<int32_t> adist(-50000, 50000);

    for (int t = 0; t < 5000; ++t) {
        uint32_t gword = 0u;
        int8_t qb[4];
        int32_t gv[4];
        for (uint32_t k = 0u; k < 4u; ++k) {
            gv[k] = gdist(rng);
            gword |= (static_cast<uint32_t>(gv[k]) << (k * 8u));
            qb[k] = static_cast<int8_t>(qdist(rng));
        }
        const uint32_t qword = w5::rdna3_pack_4xi8_perm(qb[0], qb[1], qb[2], qb[3]);
        const uint32_t smask = sdist(rng);
        const int32_t acc = adist(rng);
        const int32_t got = w5::rdna3_iq3s_dot4_iu8(gword, smask, qword, acc);

        int32_t ref = acc;
        for (uint32_t k = 0u; k < 4u; ++k) {
            const int32_t sign = ((smask >> k) & 1u) ? -1 : 1;
            ref += sign * gv[k] * static_cast<int32_t>(qb[k]);
        }
        assert(got == ref);
    }
}

void test_end_to_end_dot_parity() {
    std::mt19937 rng(991133u);
    std::uniform_real_distribution<float> fdist(-2.0f, 2.0f);
    std::uniform_int_distribution<uint32_t> wdist(0u, 0xffffffffu);
    const std::array<uint8_t, 8> iq3s_mags = {1, 3, 5, 7, 9, 11, 13, 15};

    std::array<float, 32> gate{};
    std::array<float, 32> up{};
    std::array<uint32_t, 8> grid_words{};
    for (int i = 0; i < 32; ++i) {
        gate[static_cast<std::size_t>(i)] = fdist(rng);
        up[static_cast<std::size_t>(i)] = fdist(rng);
    }
    for (int g = 0; g < 8; ++g) {
        uint32_t w = 0u;
        for (int k = 0; k < 4; ++k) {
            const uint8_t m = iq3s_mags[static_cast<std::size_t>((g * 4 + k) & 7)];
            w |= static_cast<uint32_t>(m) << (k * 8);
        }
        grid_words[static_cast<std::size_t>(g)] = w;
    }
    const uint32_t sign_mask = wdist(rng);

    w5::BlockQ8_1W5 blk{};
    int32_t got_dot = 0;
    w5::swift_moe_iq3s_asm_w5_host_ref(
        gate.data(), up.data(), grid_words.data(), sign_mask, blk, got_dot);

    int32_t ref_dot = 0;
    for (int i = 0; i < 32; ++i) {
        const int g = i / 4;
        const int k = i % 4;
        const int32_t mag = static_cast<int32_t>((grid_words[static_cast<std::size_t>(g)] >> (k * 8)) & 0xffu);
        const int32_t sign = ((sign_mask >> i) & 1u) ? -1 : 1;
        ref_dot += sign * mag * static_cast<int32_t>(blk.qs[static_cast<std::size_t>(i)]);
    }
    assert(got_dot == ref_dot);
}

}  // namespace

int main() {
    test_invariants_and_env_switch();
    test_fast_silu_accuracy();
    test_pack_unpack_4xi8_exact();
    test_q81_dsy_raw_xi_bit_exact();
    test_iq3s_dot4_iu8_exact();
    test_end_to_end_dot_parity();
    std::cout << "PASS: test_swift_rdna3_asm_moe_iq3s_w5 (all checks passed)\n";
    return 0;
}
