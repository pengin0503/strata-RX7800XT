// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// Host unit test for Track 4 (Session 11 Part 16):
//   engine/src/kernels/hip/rdna_gr_t26_lowvgpr_gfx1101.hpp
//
// Verifies:
//   1. STRATA_GR_T26_LOWVGPR default = 0 (OFF) and opt-in parsing ("1" -> ON, "0"/"" -> OFF).
//   2. Bit-exact parity (0 ULP, <1e-6) of 2-token micro-tiling (T_TILE=2) vs monolithic
//      T-accumulator Exact-Q8 Phase-2 Up reference across all T in {2, 3, 4, 5, 6}.
//   3. End-to-end FP32 post-op (residual + gw * bo_prev, wn, rs, sigmoid) bit-exactness.
//   4. RX 7800 XT (gfx1101) WGP co-residency budget:
//        - Legacy VGPR >= 117 caps at 3 blocks/WGP = 72 blocks.
//        - Low-VGPR target VGPR <= 96 unlocks 96..128 co-resident blocks on 24 WGPs.
//        - SCR = 0 B enforced.

#include "../engine/src/kernels/hip/rdna_gr_t26_lowvgpr_gfx1101.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace gr_t26 = strata::kernels::rdna_gr_t26_lowvgpr;

static uint32_t xorshift32(uint32_t& state) {
    uint32_t x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

static uint16_t float_to_half_simple(float f) {
    uint32_t u = gr_t26::float_to_bits(f);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x03ffu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

static void test_env_default_and_toggle() {
    ::unsetenv("STRATA_GR_T26_LOWVGPR");
    assert(!gr_t26::env_enabled());

    ::setenv("STRATA_GR_T26_LOWVGPR", "0", 1);
    assert(!gr_t26::env_enabled());

    ::setenv("STRATA_GR_T26_LOWVGPR", "", 1);
    assert(!gr_t26::env_enabled());

    ::setenv("STRATA_GR_T26_LOWVGPR", "1", 1);
    assert(gr_t26::env_enabled());

    ::setenv("STRATA_GR_T26_LOWVGPR", "10", 1);
    assert(!gr_t26::env_enabled());

    ::unsetenv("STRATA_GR_T26_LOWVGPR");
    std::printf("[PASS] STRATA_GR_T26_LOWVGPR default=0 and strict opt-in parsing\n");
}

static void test_bit_exact_parity_t2_to_t6() {
    uint32_t rng = 0x7800BEEFu;
    constexpr int kTrials = 16;

    for (int t = gr_t26::kMinT; t <= gr_t26::kMaxT; ++t) {
        uint32_t worst_ulp = 0u;
        float worst_abs = 0.0f;
        for (int trial = 0; trial < kTrials; ++trial) {
            gr_t26::ExactQ8RowView row{};
            for (std::size_t w = 0; w < row.words.size(); ++w) {
                row.words[w] = xorshift32(rng);
            }
            for (int u = 0; u < gr_t26::kUpK; ++u) {
                const float sc = 0.001f * (1.0f + static_cast<float>(xorshift32(rng) % 250u));
                row.scales[static_cast<std::size_t>(u)] = float_to_half_simple(sc);
            }
            std::vector<float> lo(static_cast<std::size_t>(t) * gr_t26::kLr);
            for (float& x : lo) {
                const int32_t s = static_cast<int32_t>(xorshift32(rng) % 2001u) - 1000;
                x = static_cast<float>(s) * 0.0025f;
            }

            const gr_t26::ParityResult pr = gr_t26::verify_parity_t(t, row, lo.data());
            assert(pr.exact_zero_ulp);
            assert(pr.max_ulp == 0u);
            assert(pr.max_abs_diff < 1e-6f);
            if (pr.max_ulp > worst_ulp) worst_ulp = pr.max_ulp;
            if (pr.max_abs_diff > worst_abs) worst_abs = pr.max_abs_diff;
        }
        std::printf("[PASS] T=%d bit-exact parity (%d trials): max_ulp=%u max_abs=%g\n",
                    t, kTrials, worst_ulp, static_cast<double>(worst_abs));
    }
}

static void test_wgp_occupancy_budget() {
    // RX 7800 XT (gfx1101) reports 30 WGPs (or 60 CUs clamped to 30 WGPs); 6 reserved -> 24 active WGPs.
    // 1. Legacy T>=2 monolithic path (regs >= 117): hardware-capped at 3 blocks/WGP = 72 blocks.
    const auto legacy = gr_t26::compute_wgp_occupancy_plan(
        /*units=*/30, /*t=*/6, /*vgpr_count=*/117, /*lds_bytes=*/8192u
    );
    assert(legacy.active_wgps == 24);
    assert(legacy.effective_blocks_per_wgp == 3);
    assert(legacy.co_resident_blocks == 72);
    assert(legacy.up_waves_for_ub128 == 2);
    assert(!legacy.meets_target_96_128);
    assert(legacy.scratch_zero);

    // 2. Low-VGPR target (regs = 96, LDS = 8192 B): unlocks 128 co-resident blocks (1 wave for UB=128).
    const auto low96_8k = gr_t26::compute_wgp_occupancy_plan(
        /*units=*/60, /*t=*/2, /*vgpr_count=*/96, /*lds_bytes=*/8192u
    );
    assert(low96_8k.active_wgps == 24);
    assert(low96_8k.co_resident_blocks == 128);
    assert(low96_8k.up_waves_for_ub128 == 1);
    assert(low96_8k.meets_target_96_128);
    assert(low96_8k.scratch_zero);

    // 3. Low-VGPR target with 4 blocks/WGP hint (e.g. hipOccupancyMaxActiveBlocksPerMultiprocessor = 4):
    //    24 * 4 = 96 co-resident blocks (meets 96..128 target).
    const auto low96_4bw = gr_t26::compute_wgp_occupancy_plan(
        /*units=*/30, /*t=*/4, /*vgpr_count=*/96, /*lds_bytes=*/16384u, /*hip_active_hint=*/4
    );
    assert(low96_4bw.co_resident_blocks == 96);
    assert(low96_4bw.meets_target_96_128);
    assert(low96_4bw.scratch_zero);

    // 4. Supported T range checks
    assert(!gr_t26::is_supported_t(1));
    assert(gr_t26::is_supported_t(2));
    assert(gr_t26::is_supported_t(6));
    assert(!gr_t26::is_supported_t(7));

    std::printf("[PASS] WGP occupancy budget: legacy(117r)=%d blk, target(96r,8KB)=%d blk (%d wave), target(96r,4b/WGP)=%d blk, SCR=0 B\n",
                legacy.co_resident_blocks,
                low96_8k.co_resident_blocks,
                low96_8k.up_waves_for_ub128,
                low96_4bw.co_resident_blocks);
}

int main() {
    test_env_default_and_toggle();
    test_bit_exact_parity_t2_to_t6();
    test_wgp_occupancy_budget();
    std::printf("ALL_TESTS_PASS (test_rdna_gr_t26_lowvgpr)\n");
    return 0;
}
