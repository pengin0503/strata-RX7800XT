// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_swift_w7_moe_router_bridge.cpp
// Host unit tests for engine/src/kernels/hip/swift_w7_moe_router_callsite_bridge_gfx1101.hpp.
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Iengine/src/kernels/hip tests/test_swift_w7_moe_router_bridge.cpp -o /tmp/test_swift_w7_moe_router_bridge && /tmp/test_swift_w7_moe_router_bridge

#include "swift_w7_moe_router_callsite_bridge_gfx1101.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace br = strata::kernels::swift_w7_moe_router_bridge;
namespace w5_moe = strata::kernels::swift_asm_moe_iq3s_w5;
namespace w5_br = strata::kernels::swift_w5;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s\n", name);
    }
}

void test_invariants() {
    static_assert(br::kWaveSize == 32);
    static_assert(br::kCuCountGfx1101 == 60);
    static_assert(br::kTopK == 8);
    static_assert(br::kLdsBytes == 0);
    static_assert(br::kScratchBytes == 0);
    static_assert(br::kBf16WavesPerRow == 8);
    static_assert(br::kBf16WavesPerRow >= br::kBf16MinWavesPerRow);
    static_assert(w5_moe::kLdsBytes == 0 && w5_moe::kScratchBytes == 0);
    static_assert(w5_br::kLdsBytes == 0 && w5_br::kScratchBytes == 0);

    check(br::kLdsBytes == 0, "bridge kLdsBytes == 0");
    check(br::kScratchBytes == 0, "bridge kScratchBytes == 0");
    check(br::kBf16WavesPerRow == 8, "multi-wave/row BF16 waves == 8");
    check(std::fabs(br::kBaselineCombinedUsr - 4102.8) < 1e-6, "baseline combined us/r == 4102.8");
}

void test_env_kill_switch_and_eligibility() {
    unsetenv("STRATA_SWIFT_W7_MOE_ROUTER_WIRE");
    unsetenv("STRATA_SWIFT_ASM_MOE_IQ3S_W5");
    unsetenv("STRATA_SWIFT_ASM_BF16_ROUTER_W5");

    check(br::swift_w7_moe_router_wire_enabled(), "env unset -> default ON");
    check(br::can_wire_moe_gu_w5(21, 2048, 640, 8), "moe_gu eligible when ON");
    check(!br::can_wire_moe_gu_w5(18, 2048, 640, 8), "moe_gu rejects non-IQ3_S");
    check(br::can_wire_moe_down_w7(21, 2048, 640, 8), "moe_down IQ3_S Top-8 eligible");
    check(br::can_wire_moe_down_w7(20, 2048, 640, 8), "moe_down IQ4_NL Top-8 eligible");
    check(br::can_wire_moe_down_w7(23, 2048, 640, 8), "moe_down IQ4_XS Top-8 eligible");
    check(!br::can_wire_moe_down_w7(21, 2048, 640, 10), "moe_down rejects non-Top-8");

    // Multi-wave/row BF16 MMVF invariants: strictly reject 1-wave/row (-2.94% regression trap)
    check(br::can_wire_bf16_mmvf_w5(2048, 256, 1, 8), "bf16_mmvf accepts 8-wave/row (2048 waves)");
    check(br::can_wire_bf16_mmvf_w5(2048, 256, 4, 8), "bf16_mmvf accepts T=4 8-wave/row");
    check(!br::can_wire_bf16_mmvf_w5(2048, 256, 1, 1), "bf16_mmvf rejects 1-wave/row trap");
    check(!br::can_wire_bf16_mmvf_w5(2048, 256, 1, 2), "bf16_mmvf rejects 2-wave/row");
    check(!br::can_wire_bf16_mmvf_w5(2048, 64, 1, 8), "bf16_mmvf rejects < 1024 total waves");
    check(!br::can_wire_bf16_mmvf_w5(2047, 256, 1, 8), "bf16_mmvf rejects odd n_in");

    check(br::can_wire_router_top8_w5(1, 256, 8), "router Top-8 E=256 eligible");
    check(br::can_wire_router_top8_w5(4, 128, 8), "router Top-8 E=128 T=4 eligible");
    check(!br::can_wire_router_top8_w5(1, 256, 10), "router rejects k=10");
    check(!br::can_wire_router_top8_w5(1, 512, 8), "router rejects E=512");

    setenv("STRATA_SWIFT_W7_MOE_ROUTER_WIRE", "", 1);
    check(br::swift_w7_moe_router_wire_enabled(), "env empty -> default ON");

    setenv("STRATA_SWIFT_W7_MOE_ROUTER_WIRE", "0", 1);
    check(!br::swift_w7_moe_router_wire_enabled(), "env '0' -> disabled");
    check(!br::can_wire_moe_gu_w5(21, 2048, 640, 8), "kill-switch disables moe_gu");
    check(!br::can_wire_moe_down_w7(21, 2048, 640, 8), "kill-switch disables moe_down");
    check(!br::can_wire_bf16_mmvf_w5(2048, 256, 1, 8), "kill-switch disables bf16_mmvf");
    check(!br::can_wire_router_top8_w5(1, 256, 8), "kill-switch disables router");

    setenv("STRATA_SWIFT_W7_MOE_ROUTER_WIRE", "1", 1);
    check(br::swift_w7_moe_router_wire_enabled(), "env '1' -> enabled");

    setenv("STRATA_SWIFT_ASM_MOE_IQ3S_W5", "0", 1);
    check(!br::can_wire_moe_gu_w5(21, 2048, 640, 8), "W5 MoE flag '0' disables moe_gu");
    check(!br::can_wire_moe_down_w7(21, 2048, 640, 8), "W5 MoE flag '0' disables moe_down");
    check(br::can_wire_bf16_mmvf_w5(2048, 256, 1, 8), "W5 MoE flag '0' leaves bf16_mmvf ON");
    unsetenv("STRATA_SWIFT_ASM_MOE_IQ3S_W5");

    setenv("STRATA_SWIFT_ASM_BF16_ROUTER_W5", "0", 1);
    check(!br::can_wire_bf16_mmvf_w5(2048, 256, 1, 8), "W5 BF16/Router flag '0' disables bf16_mmvf");
    check(!br::can_wire_router_top8_w5(1, 256, 8), "W5 BF16/Router flag '0' disables router");
    check(br::can_wire_moe_gu_w5(21, 2048, 640, 8), "W5 BF16/Router flag '0' leaves moe_gu ON");
    unsetenv("STRATA_SWIFT_ASM_BF16_ROUTER_W5");
}

void test_wave32_bpermute_sum_parity() {
    std::mt19937 rng(0x57A7A007u);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);

    double max_err = 0.0;
    for (int trial = 0; trial < 200; ++trial) {
        std::array<float, br::kWaveSize> lanes{};
        double ref = 0.0;
        for (int i = 0; i < br::kWaveSize; ++i) {
            const float v = dist(rng);
            lanes[static_cast<std::size_t>(i)] = v;
            ref += static_cast<double>(v);
        }
        const float got = br::rdna3_wave32_bpermute_sum_f32_host(lanes);
        const double err = std::fabs(static_cast<double>(got) - ref);
        if (err > max_err) max_err = err;
    }
    std::printf("INFO: wave32_bpermute_sum max_abs_err = %.3e\n", max_err);
    check(max_err <= 1e-5, "wave32 bpermute+permlanex16 sum max_abs_err <= 1e-5");
}

void test_moe_down_top8_weighted_reduce_parity() {
    constexpr int n_cols = 2048;
    std::mt19937 rng(0xC0DEC007u);
    std::uniform_real_distribution<float> dist_x(-2.5f, 2.5f);
    std::uniform_real_distribution<float> dist_w(0.01f, 0.5f);

    std::vector<float> expert_out(static_cast<std::size_t>(br::kTopK) * n_cols);
    std::array<float, br::kTopK> router_w{};
    std::vector<float> ref(n_cols, 0.0f);
    std::vector<float> got(n_cols, 0.0f);

    double max_err = 0.0;
    for (int trial = 0; trial < 16; ++trial) {
        float wsum = 0.0f;
        for (int e = 0; e < br::kTopK; ++e) {
            router_w[static_cast<std::size_t>(e)] = dist_w(rng);
            wsum += router_w[static_cast<std::size_t>(e)];
        }
        for (int e = 0; e < br::kTopK; ++e) {
            router_w[static_cast<std::size_t>(e)] /= wsum;
        }
        for (float& v : expert_out) {
            v = dist_x(rng);
        }

        br::moe_down_top8_weighted_reduce_fp64_ref_host(
            expert_out.data(), router_w.data(), ref.data(), n_cols);
        br::moe_down_top8_weighted_reduce_w7_emulate_host(
            expert_out.data(), router_w.data(), got.data(), n_cols);

        for (int c = 0; c < n_cols; ++c) {
            const double err = std::fabs(static_cast<double>(got[static_cast<std::size_t>(c)]) -
                                         static_cast<double>(ref[static_cast<std::size_t>(c)]));
            if (err > max_err) max_err = err;
        }
    }
    std::printf("INFO: moe_down_top8_weighted_reduce max_abs_err = %.3e\n", max_err);
    check(max_err <= 1e-5, "moe_down Top-8 weighted reduction max_abs_err <= 1e-5");
}

void test_native_combine_order_and_zero_policy() {
    constexpr int cols = 65; // two full waves plus the final lane
    std::array<float, cols * br::kTopK> parts{};
    std::array<float, br::kTopK> weights{};
    weights.fill(0.125f);
    std::array<float, cols> out{};
    for (int c = 0; c < cols; ++c) {
        parts[c] = 0x1p25f;
        parts[cols + c] = 1.f;
        parts[2 * cols + c] = -0x1p25f;
        parts[7 * cols + c] = static_cast<float>(c);
    }
    br::moe_down_top8_weighted_reduce_w7_emulate_host(parts.data(), weights.data(), out.data(), cols);
    bool ordered = true;
    for (int c = 0; c < cols; ++c)
        ordered &= out[c] == static_cast<float>(c) * 0.125f;
    check(ordered, "cancellation matches native expert order across wave edges");

    weights[0] = -0.f;
    weights[3] = 0.f;
    parts[0] = std::numeric_limits<float>::quiet_NaN();
    parts[3 * cols + 1] = std::numeric_limits<float>::infinity();
    br::moe_down_top8_weighted_reduce_w7_emulate_host(parts.data(), weights.data(), out.data(), cols);
    check(std::isnan(out[0]) && std::isnan(out[1]), "ordinary zero weights retain IEEE multiplication");
    br::moe_down_top8_weighted_reduce_w7_emulate_host(parts.data(), weights.data(), out.data(), cols, true);
    check(std::isfinite(out[0]) && std::isfinite(out[1]), "decoupled skips zero-weight NaN/Inf experts");
    weights.fill(-0.f);
    br::moe_down_top8_weighted_reduce_w7_emulate_host(parts.data(), weights.data(), out.data(), cols, true);
    bool positive_zero = true;
    for (float x : out) positive_zero &= x == 0.f && !std::signbit(x);
    check(positive_zero, "all decoupled zeros produce +0");
}

void test_iq3s_dot4_iu8_and_fused_top8_parity() {
    // Explicit int8(-128) boundary check
    const uint32_t grid = 0x05030701u;  // {1, 7, 3, 5}
    const uint32_t sign = 0x0Au;        // negate lanes 1 and 3 -> {+1, -7, +3, -5}
    const uint32_t q8 = w5_moe::rdna3_pack_4xi8_perm(-128, -128, 127, -128);
    const int32_t dot_got = br::rdna3_moe_down_iq3s_dot4_iu8(grid, sign, q8, 0);
    const int32_t dot_ref = (1 * -128) + (-7 * -128) + (3 * 127) + (-5 * -128);
    check(dot_got == dot_ref, "iq3s dot4_iu8 exact on int8(-128)");

    std::mt19937 rng(0x13579BDFu);
    std::uniform_int_distribution<uint32_t> dist_u8(0u, 255u);
    std::uniform_int_distribution<uint32_t> dist_s4(0u, 15u);
    std::uniform_int_distribution<int> dist_i8(-128, 127);
    std::uniform_real_distribution<float> dist_scale(1e-4f, 5e-3f);
    std::uniform_real_distribution<float> dist_w(0.05f, 0.3f);

    double max_err = 0.0;
    for (int trial = 0; trial < 200; ++trial) {
        std::array<uint32_t, br::kTopK> grids{};
        std::array<uint32_t, br::kTopK> signs{};
        std::array<uint32_t, br::kTopK> q8s{};
        std::array<float, br::kTopK> scales{};
        std::array<float, br::kTopK> weights{};
        float wsum = 0.0f;
        double ref = 0.0;

        for (int e = 0; e < br::kTopK; ++e) {
            const auto idx = static_cast<std::size_t>(e);
            const uint32_t g0 = dist_u8(rng), g1 = dist_u8(rng), g2 = dist_u8(rng), g3 = dist_u8(rng);
            grids[idx] = g0 | (g1 << 8u) | (g2 << 16u) | (g3 << 24u);
            signs[idx] = dist_s4(rng);
            const int8_t b0 = static_cast<int8_t>(dist_i8(rng));
            const int8_t b1 = static_cast<int8_t>(dist_i8(rng));
            const int8_t b2 = static_cast<int8_t>(dist_i8(rng));
            const int8_t b3 = static_cast<int8_t>(dist_i8(rng));
            q8s[idx] = w5_moe::rdna3_pack_4xi8_perm(b0, b1, b2, b3);
            scales[idx] = dist_scale(rng);
            weights[idx] = dist_w(rng);
            wsum += weights[idx];
        }
        for (int e = 0; e < br::kTopK; ++e) {
            const auto idx = static_cast<std::size_t>(e);
            weights[idx] /= wsum;
            int32_t d = 0;
            for (int k = 0; k < 4; ++k) {
                const int32_t g = static_cast<int32_t>((grids[idx] >> (k * 8)) & 0xFFu);
                const int32_t s = ((signs[idx] >> k) & 1u) ? -1 : 1;
                const int32_t q = static_cast<int32_t>(static_cast<int8_t>((q8s[idx] >> (k * 8)) & 0xFFu));
                d += (s * g) * q;
            }
            ref += static_cast<double>(weights[idx]) * (static_cast<double>(d) * static_cast<double>(scales[idx]));
        }

        const float got = br::moe_down_iq3s_top8_fused_w7_emulate_host(
            grids.data(), signs.data(), q8s.data(), scales.data(), weights.data());
        const double err = std::fabs(static_cast<double>(got) - ref);
        if (err > max_err) max_err = err;
    }
    std::printf("INFO: moe_down_iq3s_top8_fused max_abs_err = %.3e\n", max_err);
    check(max_err <= 1e-5, "moe_down IQ3_S Top-8 fused max_abs_err <= 1e-5");
}

}  // namespace

int main() {
    test_invariants();
    test_env_kill_switch_and_eligibility();
    test_wave32_bpermute_sum_parity();
    test_moe_down_top8_weighted_reduce_parity();
    test_native_combine_order_and_zero_policy();
    test_iq3s_dot4_iu8_and_fused_top8_parity();

    std::printf("RESULT: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
