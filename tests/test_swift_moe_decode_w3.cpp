// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// Host unit test for engine/src/kernels/hip/swift_moe_decode_w3_gfx1101.hpp.
// Compile & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Iengine/src/kernels/hip tests/test_swift_moe_decode_w3.cpp -o /tmp/test_swift_moe_decode_w3 && /tmp/test_swift_moe_decode_w3

#include <bit>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "swift_moe_decode_w3_gfx1101.hpp"

namespace w3 = strata::kernels::swift_moe_w3;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

void test_env_default_and_parsing() {
    unsetenv("STRATA_SWIFT_MOE_DEC_W3");
    check(!w3::swift_moe_dec_w3_enabled(), "STRATA_SWIFT_MOE_DEC_W3 unset must default to 0 (false)");

    check(!w3::env_enabled_value(nullptr), "nullptr must be disabled");
    check(!w3::env_enabled_value(""), "empty string must be disabled");
    check(!w3::env_enabled_value("0"), "\"0\" must be disabled");
    check(!w3::env_enabled_value("2"), "\"2\" must be disabled");
    check(!w3::env_enabled_value("10"), "\"10\" must be disabled");
    check(!w3::env_enabled_value("true"), "\"true\" must be disabled");
    check(w3::env_enabled_value("1"), "\"1\" must be enabled");

    setenv("STRATA_SWIFT_MOE_DEC_W3", "1", 1);
    check(w3::swift_moe_dec_w3_enabled(), "STRATA_SWIFT_MOE_DEC_W3=1 must enable");
    unsetenv("STRATA_SWIFT_MOE_DEC_W3");

    std::printf("[PASS] env_default_and_parsing\n");
}

void test_swiglu_q81_parity() {
    std::mt19937 rng(20261221u);
    std::normal_distribution<float> norm(0.0f, 3.0f);

    const std::size_t kRandBlocks = 512u;
    const std::size_t kEdgeBlocks = 8u;
    const std::size_t n_blocks = kRandBlocks + kEdgeBlocks;
    const std::size_t n_elems = n_blocks * w3::kQ81BlockSize;

    std::vector<float> gate(n_elems, 0.0f);
    std::vector<float> up(n_elems, 0.0f);

    // Random normal blocks
    for (std::size_t i = 0; i < kRandBlocks * w3::kQ81BlockSize; ++i) {
        gate[i] = norm(rng);
        up[i] = norm(rng);
    }

    auto set_block = [&](std::size_t blk, auto fn) {
        const std::size_t base = blk * w3::kQ81BlockSize;
        for (std::size_t lane = 0; lane < w3::kQ81BlockSize; ++lane) {
            fn(lane, gate[base + lane], up[base + lane]);
        }
    };

    // Edge block 0: all zeros
    set_block(kRandBlocks + 0u, [](std::size_t, float& g, float& u) {
        g = 0.0f;
        u = 0.0f;
    });

    // Edge block 1: negative zeros and tiny denormals
    set_block(kRandBlocks + 1u, [](std::size_t lane, float& g, float& u) {
        g = (lane & 1u) ? -1e-40f : 1e-42f;
        u = (lane & 2u) ? -0.0f : FLT_TRUE_MIN;
    });

    // Edge block 2: subnormals with mixed signs
    set_block(kRandBlocks + 2u, [](std::size_t lane, float& g, float& u) {
        g = (lane & 1u) ? -1.0f : 1.0f;
        u = std::ldexp((lane & 2u) ? -1.0f : 1.0f, -135 - static_cast<int>(lane % 8u));
    });

    // Edge block 3: single-element spike
    set_block(kRandBlocks + 3u, [](std::size_t lane, float& g, float& u) {
        g = (lane == 17u) ? 25.0f : 0.01f;
        u = (lane == 17u) ? -50.0f : 0.01f;
    });

    // Edge block 4: huge values exceeding FP16 max (65504) and d > 65504
    set_block(kRandBlocks + 4u, [](std::size_t lane, float& g, float& u) {
        g = (lane & 1u) ? 100.0f : -5.0f;
        u = (lane == 0u) ? 1.0e8f : ((lane & 1u) ? 5.0e5f : -5.0e5f);
    });

    // Edge block 5: extreme negative gate (exp(-gate) -> +inf, silu -> 0)
    set_block(kRandBlocks + 5u, [](std::size_t lane, float& g, float& u) {
        g = -120.0f - static_cast<float>(lane);
        u = 1000.0f;
    });

    // Edge block 6: near-symmetric cancellation (sum(qs) ~ 0)
    set_block(kRandBlocks + 6u, [](std::size_t lane, float& g, float& u) {
        g = 4.0f;
        u = (lane < 16u) ? 1.5f : -1.5f;
    });

    // Edge block 7: rounding-boundary values (+/- 0.5, 1.5, ..., 127)
    set_block(kRandBlocks + 7u, [](std::size_t lane, float& g, float& u) {
        g = 10.0f;
        u = (static_cast<float>(lane) - 15.5f) * 0.5f;
    });

    std::vector<w3::BlockQ8_1W3> fused(n_blocks);
    std::vector<w3::BlockQ8_1W3> separate(n_blocks);
    std::vector<float> tmp_h(n_elems, 0.0f);

    w3::swiglu_q81_epilogue_w32_host(gate.data(), up.data(), fused.data(), n_blocks);
    w3::swiglu_then_q81_separate_host(gate.data(), up.data(), tmp_h.data(), separate.data(), n_blocks);

    std::size_t qs_mismatches = 0u;
    std::size_t ds_mismatches = 0u;
    for (std::size_t blk = 0; blk < n_blocks; ++blk) {
        if (fused[blk].d_bits != separate[blk].d_bits || fused[blk].s_bits != separate[blk].s_bits) {
            ++ds_mismatches;
        }
        for (std::size_t lane = 0; lane < w3::kQ81BlockSize; ++lane) {
            if (fused[blk].qs[lane] != separate[blk].qs[lane]) {
                ++qs_mismatches;
            }
        }
    }
    check(qs_mismatches == 0u, "swiglu_q81_epilogue_w32 qs mismatch vs separate");
    check(ds_mismatches == 0u, "swiglu_q81_epilogue_w32 ds mismatch vs separate");

    // Verify zero block is strictly zero
    const auto& zblk = fused[kRandBlocks + 0u];
    check(zblk.d_bits == 0u && zblk.s_bits == 0u, "all-zero block d/s must be 0");
    for (std::size_t lane = 0; lane < w3::kQ81BlockSize; ++lane) {
        check(zblk.qs[lane] == 0, "all-zero block qs must be 0");
    }

    // Verify huge block stays finite in FP16
    const auto& hblk = fused[kRandBlocks + 4u];
    check(std::isfinite(w3::f16_bits_to_f32(hblk.d_bits)), "clamped d must be finite FP16");
    check(std::isfinite(w3::f16_bits_to_f32(hblk.s_bits)), "clamped s must be finite FP16");

    std::printf("[PASS] swiglu_q81_parity (blocks=%zu, elems=%zu, qs_mismatch=%zu, ds_mismatch=%zu)\n",
                n_blocks, n_elems, qs_mismatches, ds_mismatches);
}

void test_moe_down_vec4_scatter_parity() {
    std::mt19937 rng(20261222u);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
    std::uniform_real_distribution<float> wdist(0.01f, 0.5f);

    constexpr int kTopK = 8;
    constexpr int kNEmbd = 2048;

    for (int t = 1; t <= 6; ++t) {
        const int n_entries = t * kTopK;
        std::vector<float> expert_out(static_cast<std::size_t>(n_entries) * static_cast<std::size_t>(kNEmbd));
        std::vector<int32_t> tok_slots(static_cast<std::size_t>(n_entries));
        std::vector<float> tok_weights(static_cast<std::size_t>(n_entries));

        for (float& v : expert_out) v = dist(rng);
        for (int i = 0; i < n_entries; ++i) {
            // Shuffle slots deterministically across entries
            tok_slots[static_cast<std::size_t>(i)] = (i * 7 + 3) % n_entries;
            tok_weights[static_cast<std::size_t>(i)] = wdist(rng);
        }

        std::vector<float> ref(static_cast<std::size_t>(t) * static_cast<std::size_t>(kNEmbd), 0.0f);
        w3::moe_down_scalar_scatter_ref_host(expert_out.data(), tok_slots.data(), tok_weights.data(),
                                             ref.data(), t, kTopK, kNEmbd);

        for (int cn = w3::kMinCn; cn <= w3::kMaxCn; ++cn) {
            std::vector<float> got(static_cast<std::size_t>(t) * static_cast<std::size_t>(kNEmbd), 0.0f);
            const bool ok = w3::moe_down_vec4_scatter_w3_host_dispatch(
                expert_out.data(), tok_slots.data(), tok_weights.data(),
                got.data(), t, kTopK, kNEmbd, cn);
            check(ok, "moe_down_vec4_scatter_w3_host_dispatch failed");

            std::size_t bit_mismatches = 0u;
            for (std::size_t i = 0; i < ref.size(); ++i) {
                if (std::bit_cast<uint32_t>(got[i]) != std::bit_cast<uint32_t>(ref[i])) {
                    ++bit_mismatches;
                }
            }
            check(bit_mismatches == 0u, "moe_down_vec4_scatter_w3 FP32 bit mismatch vs scalar ref");
        }
    }

    // A separately rounded product must not be silently contracted into an FMA.
    // (1+2^-23)*(1-2^-23) rounds to 1; cancellation with -1 is exact zero.
    const float a = 1.0f + 0x1p-23f, b = 1.0f - 0x1p-23f;
    const float vals[] = {-1, -1, -1, -1, a, a, a, a, 2, 3, 4, 5};
    const int32_t slots[] = {0, 1, -1};
    const float weights[] = {1, b, 9};
    for (int cn = w3::kMinCn; cn <= w3::kMaxCn; ++cn) {
        float actual[4]{};
        check(w3::moe_down_vec4_scatter_w3_host_dispatch(vals, slots, weights, actual, 1, 2, 4, cn), "cancellation dispatch");
        for (float x : actual) check(x == 0.0f, "no unintended FMA contraction");
        // The GPU path treats a negative slot as zero without dereferencing it.
        float ref[4]{};
        w3::moe_down_scalar_scatter_ref_host(vals, slots, weights, ref, 1, 3, 4);
        check(w3::moe_down_vec4_scatter_w3_host_dispatch(vals, slots, weights, actual, 1, 3, 4, cn), "negative slot dispatch");
        for (int i = 0; i < 4; ++i) check(std::bit_cast<uint32_t>(actual[i]) == std::bit_cast<uint32_t>(ref[i]) && actual[i] == 0.0f, "negative slot parity");
    }

    // Verify invalid cn rejected
    float dummy = 0.0f;
    int32_t slot = 0;
    check(!w3::moe_down_vec4_scatter_w3_host_dispatch(&dummy, &slot, &dummy, &dummy, 1, 1, 4, 0), "cn=0 rejected");
    check(!w3::moe_down_vec4_scatter_w3_host_dispatch(&dummy, &slot, &dummy, &dummy, 1, 1, 4, 7), "cn=7 rejected");

    if (g_failures == 0) std::printf("[PASS] moe_down_vec4_scatter_parity (T=1..6, top_k=8, n_embd=2048, cn=1..6, bit_mismatch=0)\n");
}

}  // namespace

int main() {
    test_env_default_and_parsing();
    test_swiglu_q81_parity();
    test_moe_down_vec4_scatter_parity();

    if (g_failures != 0) {
        std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
        return 1;
    }
    std::printf("ALL SWIFT MOE DECODE W3 HOST TESTS PASSED.\n");
    return 0;
}
