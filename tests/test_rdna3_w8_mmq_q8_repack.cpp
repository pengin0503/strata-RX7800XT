// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_rdna3_w8_mmq_q8_repack.cpp
// Host unit tests for engine/src/kernels/hip/rdna3_w8_mmq_q8_repack_gfx1101.hpp

#include "../engine/src/kernels/hip/rdna3_w8_mmq_q8_repack_gfx1101.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>

using namespace strata::kernels::rdna3_w8_mmq_q8_repack;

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

Q3KBlock make_q3k_block(
    const std::array<int8_t, kQkK>& q_vals,
    const std::array<int8_t, kQ3KSubBlocks>& scales,
    float d) {
    Q3KBlock blk{};
    blk.d = d;
    blk.scales = q3k_pack_scales(scales);
    for (int i = 0; i < kQkK; ++i) {
        const int32_t q = std::clamp<int32_t>(static_cast<int32_t>(q_vals[static_cast<std::size_t>(i)]), -4, 3);
        const bool neg = (q < 0);
        const uint32_t lo2 = static_cast<uint32_t>(neg ? (q + 4) : q) & 0x03u;
        blk.qs[static_cast<std::size_t>(i >> 2)] |= static_cast<uint8_t>(lo2 << ((i & 3) * 2));
        if (!neg) {
            blk.hmask[static_cast<std::size_t>(i >> 3)] |= static_cast<uint8_t>(1u << (i & 7));
        }
    }
    return blk;
}

void test_env_kill_switch() {
    unsetenv("STRATA_W8_MMQ_Q8_REPACK");
    check(env_enabled(), "env default unset is ON");

    setenv("STRATA_W8_MMQ_Q8_REPACK", "1", 1);
    check(env_enabled(), "env=1 is ON");

    setenv("STRATA_W8_MMQ_Q8_REPACK", "0", 1);
    check(!env_enabled(), "env=0 disables feature");

    Q3KBlock blk{};
    Q3KUpcastQ8 up{};
    check(!rdna3_q3k_upcast_to_q8_w8(blk, up), "q3k upcast returns false when killed");

    IQ2SubBlockInput sub_a{};
    IQ2SubBlockInput sub_b{};
    Q8_0PackedBlock oa{};
    Q8_0PackedBlock ob{};
    IQ2RequantMeta meta{};
    check(!rdna3_iq2_requant_q8_c2_w8(sub_a, sub_b, oa, ob, meta), "iq2 requant returns false when killed");

    unsetenv("STRATA_W8_MMQ_Q8_REPACK");
    check(kLdsBytes == 0u && kScratchBytes == 0u, "zero LDS and zero scratch constants");
}

void test_q3k_scale_roundtrip() {
    const std::array<int8_t, kQ3KSubBlocks> expected = {
        -32, -31, -17, -16, -8, -1, 0, 1, 7, 8, 15, 16, 23, 29, 30, 31
    };
    const auto packed = q3k_pack_scales(expected);
    bool all_ok = true;
    for (int sb = 0; sb < kQ3KSubBlocks; ++sb) {
        if (q3k_unpack_scale(packed, sb) != expected[static_cast<std::size_t>(sb)]) {
            all_ok = false;
        }
    }
    check(all_ok, "q3k 6-bit scale pack/unpack exact round-trip");
}

void test_q3k_lossless_upcast_and_corner() {
    std::mt19937 rng(20261221u);
    std::uniform_int_distribution<int> q_dist(-4, 3);
    std::uniform_int_distribution<int> s_dist(-32, 31);
    std::uniform_real_distribution<float> d_dist(0.001f, 0.25f);

    float max_abs_err = 0.0f;
    for (int trial = 0; trial < 200; ++trial) {
        std::array<int8_t, kQkK> q_vals{};
        std::array<int8_t, kQ3KSubBlocks> scales{};
        for (int i = 0; i < kQkK; ++i) {
            q_vals[static_cast<std::size_t>(i)] = static_cast<int8_t>(q_dist(rng));
        }
        for (int sb = 0; sb < kQ3KSubBlocks; ++sb) {
            scales[static_cast<std::size_t>(sb)] = static_cast<int8_t>(s_dist(rng));
        }
        // Force extreme overflow corner (q3 = -4, sc = -32) on trial 0.
        if (trial == 0) {
            q_vals[0] = -4;
            scales[0] = -32;
            q_vals[255] = 3;
            scales[15] = 31;
        }

        const Q3KBlock blk = make_q3k_block(q_vals, scales, d_dist(rng));
        Q3KUpcastQ8 up{};
        check(rdna3_q3k_upcast_to_q8_w8(blk, up), "q3k upcast succeeds");

        const auto ref = q3k_dequant_f32_ref(blk);
        const auto got = q3k_upcast_dequant_f32(up);
        for (int i = 0; i < kQkK; ++i) {
            const float err = std::fabs(got[static_cast<std::size_t>(i)] - ref[static_cast<std::size_t>(i)]);
            max_abs_err = std::max(max_abs_err, err);
        }
    }

    std::printf("Q3_K->Q8_0 upcast max_abs_err = %.8e\n", static_cast<double>(max_abs_err));
    check(max_abs_err <= 1e-5f, "q3k lossless upcast max_abs_err <= 1e-5");
}

void test_dot4_s8_via_iu8() {
    auto pack4 = [](int8_t a, int8_t b, int8_t c, int8_t d) -> uint32_t {
        return pack_i8x4_perm(a, b, c, d);
    };

    // Extreme corners including -128
    const uint32_t p_min = pack4(-128, -128, -128, -128);
    const uint32_t p_max = pack4(127, 127, 127, 127);
    const uint32_t p_mix = pack4(-128, 127, -1, 0);

    check(rdna3_dot4_s8x4_via_iu8(p_min, p_min, 0) == 4 * 128 * 128, "dot4 (-128,-128) exact");
    check(rdna3_dot4_s8x4_via_iu8(p_min, p_max, 0) == 4 * (-128) * 127, "dot4 (-128,127) exact");
    check(rdna3_dot4_s8x4_via_iu8(p_mix, p_max, 42) == 42 + (-128 + 127 - 1 + 0) * 127, "dot4 mixed with acc exact");

    std::mt19937 rng(42u);
    std::uniform_int_distribution<int> dist(-128, 127);
    bool rand_ok = true;
    for (int t = 0; t < 10000; ++t) {
        int8_t a[4], b[4];
        int32_t acc = dist(rng);
        int32_t ref = acc;
        for (int k = 0; k < 4; ++k) {
            a[k] = static_cast<int8_t>(dist(rng));
            b[k] = static_cast<int8_t>(dist(rng));
            ref += static_cast<int32_t>(a[k]) * static_cast<int32_t>(b[k]);
        }
        const int32_t got = rdna3_dot4_s8x4_via_iu8(
            pack4(a[0], a[1], a[2], a[3]),
            pack4(b[0], b[1], b[2], b[3]),
            acc);
        if (got != ref) {
            rand_ok = false;
            break;
        }
    }
    check(rand_ok, "dot4_s8x4_via_iu8 10000 random trials exact");
}

void test_q3k_dot_parity() {
    std::mt19937 rng(98765u);
    std::uniform_int_distribution<int> q_dist(-4, 3);
    std::uniform_int_distribution<int> s_dist(-32, 31);
    std::uniform_int_distribution<int> x_dist(-64, 64);

    float max_abs_err = 0.0f;
    for (int trial = 0; trial < 100; ++trial) {
        std::array<int8_t, kQkK> q_vals{};
        std::array<int8_t, kQ3KSubBlocks> scales{};
        std::array<float, kQkK> x_f32{};
        std::array<Q8_0PackedBlock, kQ3KSubBlocks> x_q8{};
        const float x_scale = 0.015625f;  // exact power of 2 (1/64)
        const float w_d = 0.03125f;       // exact power of 2 (1/32)

        for (int i = 0; i < kQkK; ++i) {
            q_vals[static_cast<std::size_t>(i)] = static_cast<int8_t>(q_dist(rng));
        }
        for (int sb = 0; sb < kQ3KSubBlocks; ++sb) {
            scales[static_cast<std::size_t>(sb)] = static_cast<int8_t>(s_dist(rng));
            x_q8[static_cast<std::size_t>(sb)].d = x_scale;
            for (int w = 0; w < 4; ++w) {
                int8_t x4[4];
                for (int k = 0; k < 4; ++k) {
                    const int xi = x_dist(rng);
                    x4[k] = static_cast<int8_t>(xi);
                    x_f32[static_cast<std::size_t>(sb * 16 + w * 4 + k)] =
                        static_cast<float>(xi) * x_scale;
                }
                x_q8[static_cast<std::size_t>(sb)].qs_i8x4[static_cast<std::size_t>(w)] =
                    pack_i8x4_perm(x4[0], x4[1], x4[2], x4[3]);
            }
        }

        const Q3KBlock blk = make_q3k_block(q_vals, scales, w_d);
        Q3KUpcastQ8 up{};
        rdna3_q3k_upcast_to_q8_w8(blk, up);

        const float ref = q3k_dot_f32_ref(blk, x_f32);
        const float got = rdna3_q3k_upcast_dot_q8_w8(up, x_q8);
        max_abs_err = std::max(max_abs_err, std::fabs(got - ref));
    }

    std::printf("Q3_K v_dot4_i32_iu8 dot parity max_abs_err = %.8e\n", static_cast<double>(max_abs_err));
    check(max_abs_err <= 1e-5f, "q3k dot parity via v_dot4_i32_iu8 <= 1e-5");
}

void test_iq2_requant_c2() {
    std::mt19937 rng(1337u);
    std::uniform_int_distribution<int> g_dist(-3, 3);
    std::uniform_int_distribution<int> s_dist(0, 15);
    std::uniform_int_distribution<int> x_dist(-127, 127);

    float max_requant_err = 0.0f;
    float max_dot_err = 0.0f;

    for (int trial = 0; trial < 100; ++trial) {
        IQ2SubBlockInput sub_a{};
        IQ2SubBlockInput sub_b{};
        sub_a.d_super = 0.05f;
        sub_b.d_super = 0.05f;
        sub_a.scale4 = static_cast<uint8_t>(s_dist(rng));
        sub_b.scale4 = static_cast<uint8_t>(s_dist(rng));

        for (int i = 0; i < kIQ2SubBlockElems; ++i) {
            sub_a.q_vals[static_cast<std::size_t>(i)] = static_cast<int8_t>(g_dist(rng));
            sub_b.q_vals[static_cast<std::size_t>(i)] = static_cast<int8_t>(g_dist(rng));
        }

        Q8_0PackedBlock out_a{};
        Q8_0PackedBlock out_b{};
        IQ2RequantMeta meta{};
        const bool ok = rdna3_iq2_requant_q8_c2_w8(sub_a, sub_b, out_a, out_b, meta, true);
        check(ok && meta.c_factor == 2 && meta.mma_permuted, "iq2 c=2 meta valid");
        max_requant_err = std::max(max_requant_err, meta.max_abs_err);

        // Verify dot parity against both original FP32 and re-quantized FP32 values with MMA unpermute.
        Q8_0PackedBlock x_q8{};
        x_q8.d = 1.0f / 127.0f;
        float ref_dot = 0.0f;
        float ref_dot_requant = 0.0f;
        const auto fa = iq2_dequant_subblock_f32(sub_a);
        for (int w = 0; w < kQ8_0Words; ++w) {
            int8_t x4[4];
            const uint32_t w_unperm = rdna3_unperm_mma_word(out_a.qs_i8x4[static_cast<std::size_t>(w)], true);
            for (int k = 0; k < 4; ++k) {
                const int xi = x_dist(rng);
                x4[k] = static_cast<int8_t>(xi);
                const float xf = static_cast<float>(xi) * x_q8.d;
                ref_dot += fa[static_cast<std::size_t>(w * 4 + k)] * xf;
                const int8_t wq = static_cast<int8_t>((w_unperm >> (k * 8)) & 0xFFu);
                ref_dot_requant += (out_a.d * static_cast<float>(wq)) * xf;
            }
            x_q8.qs_i8x4[static_cast<std::size_t>(w)] = pack_i8x4_perm(x4[0], x4[1], x4[2], x4[3]);
        }
        const float got_dot = rdna3_dot_q8_f32_w8(out_a, x_q8, kIQ2SubBlockElems, true);
        max_dot_err = std::max(max_dot_err, std::fabs(got_dot - ref_dot));
        check(std::fabs(got_dot - ref_dot_requant) <= 1e-5f, "iq2 c=2 permuted dot vs requant exact <= 1e-5");
    }

    // Zero block edge case
    IQ2SubBlockInput z{};
    Q8_0PackedBlock oa{}, ob{};
    IQ2RequantMeta zm{};
    check(rdna3_iq2_requant_q8_c2_w8(z, z, oa, ob, zm, true) && zm.amax_c2 == 0.0f && zm.d_q8 == 0.0f,
          "iq2 c=2 zero-block safe");

    // Branchless sign helper sanity
    check(apply_sign_branchless(3, 0u) == 3 && apply_sign_branchless(3, 1u) == -3,
          "branchless sign helper exact");

    std::printf("IQ2 c=2 requant max_abs_err = %.8e, dot_max_abs_err = %.8e\n",
                static_cast<double>(max_requant_err), static_cast<double>(max_dot_err));
    // Theoretical bound: <= 0.5 * d_q8 <= 0.5 * (0.05 * 15.5 * 3) / 127 ~= 9.16e-3
    check(max_requant_err <= 1e-2f, "iq2 c=2 requant max_abs_err <= 1e-2");
    // For 32 elements with |x| <= 1 and per-element err <= 9.16e-3, max dot err <= 0.293
    check(max_dot_err <= 1e-1f, "iq2 c=2 permuted dot_max_abs_err <= 1e-1");
}

}  // namespace

int main() {
    test_env_kill_switch();
    test_q3k_scale_roundtrip();
    test_q3k_lossless_upcast_and_corner();
    test_dot4_s8_via_iu8();
    test_q3k_dot_parity();
    test_iq2_requant_c2();

    std::printf("TOTAL: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
