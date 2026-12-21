// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// Host unit test for engine/src/kernels/hip/swift_moe_q81_parity_w4_gfx1101.hpp.
// Compile & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Iengine/src/kernels/hip tests/test_swift_moe_q81_parity_w4.cpp -o /tmp/test_w4_t2 && /tmp/test_w4_t2 && rm -f /tmp/test_w4_t2

#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "swift_moe_decode_w3_gfx1101.hpp"
#include "swift_moe_q81_parity_w4_gfx1101.hpp"

namespace w3 = strata::kernels::swift_moe_w3;
namespace w4 = strata::kernels::swift_moe_q81_w4;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

void test_env_default_and_parsing() {
    unsetenv("STRATA_SWIFT_MOE_Q81_PARITY_W4");
    check(!w4::swift_moe_q81_parity_w4_enabled(), "STRATA_SWIFT_MOE_Q81_PARITY_W4 unset must default to 0");

    check(!w4::env_enabled_value(nullptr), "nullptr must be disabled");
    check(!w4::env_enabled_value(""), "empty string must be disabled");
    check(!w4::env_enabled_value("0"), "\"0\" must be disabled");
    check(!w4::env_enabled_value("2"), "\"2\" must be disabled");
    check(!w4::env_enabled_value("10"), "\"10\" must be disabled");
    check(!w4::env_enabled_value("true"), "\"true\" must be disabled");
    check(w4::env_enabled_value("1"), "\"1\" must be enabled");

    setenv("STRATA_SWIFT_MOE_Q81_PARITY_W4", "1", 1);
    check(w4::swift_moe_q81_parity_w4_enabled(), "STRATA_SWIFT_MOE_Q81_PARITY_W4=1 must enable");
    unsetenv("STRATA_SWIFT_MOE_Q81_PARITY_W4");

    std::printf("[PASS] env_default_and_parsing\n");
}

void test_wave32_butterfly_reductions() {
    std::mt19937 rng(20261231u);
    std::uniform_real_distribution<float> fdist(-100.0f, 100.0f);
    std::uniform_int_distribution<int32_t> idist(-127, 127);

    for (int trial = 0; trial < 256; ++trial) {
        std::array<float, 32> vf{};
        std::array<int32_t, 32> vi{};
        float seq_max = 0.0f;
        int32_t seq_isum = 0;
        double seq_dsum = 0.0;

        for (std::size_t lane = 0; lane < 32u; ++lane) {
            vf[lane] = fdist(rng);
            vi[lane] = idist(rng);
            seq_max = std::fmax(seq_max, std::fabs(vf[lane]));
            seq_isum += vi[lane];
            seq_dsum += static_cast<double>(vf[lane]);
        }

        std::array<float, 32> vf_abs{};
        for (std::size_t lane = 0; lane < 32u; ++lane) {
            vf_abs[lane] = std::fabs(vf[lane]);
        }

        const float bmax = w4::wave32_butterfly_max_f32_host(vf_abs);
        const int32_t bisum = w4::wave32_butterfly_sum_i32_host(vi);
        const float bfsum = w4::wave32_butterfly_sum_f32_host(vf);

        check(std::bit_cast<uint32_t>(bmax) == std::bit_cast<uint32_t>(seq_max),
              "wave32 butterfly max must match sequential max bit-for-bit");
        check(bisum == seq_isum,
              "wave32 butterfly int32 sum must match sequential int32 sum exactly");
        check(std::fabs(static_cast<double>(bfsum) - seq_dsum) < 1e-3,
              "wave32 butterfly f32 sum must agree with double ref");
    }

    // Explicit pairwise butterfly tree check for float32 sum
    std::array<float, 32> exact{};
    for (std::size_t i = 0; i < 32u; ++i) {
        exact[i] = static_cast<float>(i + 1u);
    }
    check(w4::wave32_butterfly_sum_f32_host(exact) == 528.0f,
          "sum(1..32) butterfly must equal 528.0f");
    check(w4::wave32_butterfly_max_f32_host(exact) == 32.0f,
          "max(1..32) butterfly must equal 32.0f");

    std::printf("[PASS] wave32_butterfly_reductions (256 random + exact tree)\n");
}

void test_dual_mode_q81_parity_and_16d_bound() {
    std::mt19937 rng(20261232u);
    std::normal_distribution<float> norm(0.0f, 3.0f);

    const std::size_t kRandBlocks = 512u;
    const std::size_t kEdgeBlocks = 10u;
    const std::size_t n_blocks = kRandBlocks + kEdgeBlocks;
    const std::size_t n_elems = n_blocks * w4::kQ81BlockSize;

    std::vector<float> gate(n_elems, 0.0f);
    std::vector<float> up(n_elems, 0.0f);

    for (std::size_t i = 0; i < kRandBlocks * w4::kQ81BlockSize; ++i) {
        gate[i] = norm(rng);
        up[i] = norm(rng);
    }

    auto set_block = [&](std::size_t blk, auto fn) {
        const std::size_t base = blk * w4::kQ81BlockSize;
        for (std::size_t lane = 0; lane < w4::kQ81BlockSize; ++lane) {
            fn(lane, gate[base + lane], up[base + lane]);
        }
    };

    // Edge 0: all zeros
    set_block(kRandBlocks + 0u, [](std::size_t, float& g, float& u) { g = 0.0f; u = 0.0f; });
    // Edge 1: negative zeros and tiny subnormals
    set_block(kRandBlocks + 1u, [](std::size_t lane, float& g, float& u) {
        g = (lane & 1u) ? -1e-40f : 1e-42f;
        u = (lane & 2u) ? -0.0f : FLT_TRUE_MIN;
    });
    // Edge 2: single-element spike
    set_block(kRandBlocks + 2u, [](std::size_t lane, float& g, float& u) {
        g = (lane == 17u) ? 25.0f : 0.01f;
        u = (lane == 17u) ? -50.0f : 0.01f;
    });
    // Edge 3: saturation / huge values exceeding kHalfMax for d
    set_block(kRandBlocks + 3u, [](std::size_t lane, float& g, float& u) {
        g = (lane & 1u) ? 100.0f : -5.0f;
        u = (lane == 0u) ? 1.0e8f : ((lane & 1u) ? 5.0e5f : -5.0e5f);
    });
    // Edge 4: alternating signs (exact cancellation)
    set_block(kRandBlocks + 4u, [](std::size_t lane, float& g, float& u) {
        g = 10.0f;
        u = (lane & 1u) ? 2.5f : -2.5f;
    });
    // Edge 5: alternating signs with asymmetric rounding offset
    set_block(kRandBlocks + 5u, [](std::size_t lane, float& g, float& u) {
        g = 10.0f;
        u = (lane == 0u) ? 127.0f : ((lane & 1u) ? 1.49f : -0.51f);
    });
    // Edge 6: extreme negative gate (silu -> 0)
    set_block(kRandBlocks + 6u, [](std::size_t lane, float& g, float& u) {
        g = -120.0f - static_cast<float>(lane);
        u = 1000.0f;
    });
    // Edge 7: worst-case positive rounding bias (+0.495 * d across 31 lanes)
    set_block(kRandBlocks + 7u, [](std::size_t lane, float& g, float& u) {
        g = 100.0f;  // silu(100) == 100
        u = (lane == 0u) ? 1.27f : 0.01495f;
    });
    // Edge 8: worst-case negative rounding bias (-0.495 * d across 31 lanes)
    set_block(kRandBlocks + 8u, [](std::size_t lane, float& g, float& u) {
        g = 100.0f;
        u = (lane == 0u) ? 1.27f : -0.01495f;
    });
    // Edge 9: rounding half-way values (+/- 0.5, 1.5, ..., 127)
    set_block(kRandBlocks + 9u, [](std::size_t lane, float& g, float& u) {
        g = 100.0f;
        u = (static_cast<float>(lane) - 15.5f) * 0.005f;
    });

    std::vector<w4::BlockQ8_1W4> out_raw(n_blocks);
    std::vector<w4::BlockQ8_1W4> out_scaled(n_blocks);
    std::vector<w3::BlockQ8_1W3> out_w3(n_blocks);

    w4::swiglu_q81_epilogue_w4_host<w4::Q81SumMode::kRawXi>(gate.data(), up.data(), out_raw.data(), n_blocks);
    w4::swiglu_q81_epilogue_w4_host<w4::Q81SumMode::kScaledQs>(gate.data(), up.data(), out_scaled.data(), n_blocks);
    w3::swiglu_q81_epilogue_w32_host(gate.data(), up.data(), out_w3.data(), n_blocks);

    std::size_t raw_ref_mismatch = 0u;
    std::size_t w3_mismatch = 0u;
    std::size_t bound_violations = 0u;
    double max_ratio_to_d = 0.0;

    for (std::size_t blk = 0; blk < n_blocks; ++blk) {
        const std::size_t base = blk * w4::kQ81BlockSize;
        std::array<float, w4::kQ81BlockSize> xi{};
        for (std::size_t lane = 0; lane < w4::kQ81BlockSize; ++lane) {
            xi[lane] = w4::silu_mul_w4(gate[base + lane], up[base + lane]);
        }

        // 1) kRawXi must match iq_kernels_lds_fused_ref_host bit-for-bit
        w4::BlockQ8_1W4 ref_raw{};
        w4::iq_kernels_lds_fused_ref_host(xi.data(), &ref_raw);
        if (out_raw[blk].d_bits != ref_raw.d_bits || out_raw[blk].s_bits != ref_raw.s_bits) {
            ++raw_ref_mismatch;
        }
        for (std::size_t lane = 0; lane < w4::kQ81BlockSize; ++lane) {
            if (out_raw[blk].qs[lane] != ref_raw.qs[lane]) ++raw_ref_mismatch;
        }

        // 2) kScaledQs must match Part 17 Track 1 (swift_moe_decode_w3) bit-for-bit
        if (out_scaled[blk].d_bits != out_w3[blk].d_bits || out_scaled[blk].s_bits != out_w3[blk].s_bits) {
            ++w3_mismatch;
        }
        for (std::size_t lane = 0; lane < w4::kQ81BlockSize; ++lane) {
            if (out_scaled[blk].qs[lane] != out_w3[blk].qs[lane]) ++w3_mismatch;
        }

        // 3) kRawXi and kScaledQs must share identical d_bits and qs[32]
        check(out_raw[blk].d_bits == out_scaled[blk].d_bits, "d_bits must match between modes");
        for (std::size_t lane = 0; lane < w4::kQ81BlockSize; ++lane) {
            check(out_raw[blk].qs[lane] == out_scaled[blk].qs[lane], "qs must match between modes");
        }

        // 4) Exact 16.0 * d error bound for non-saturated blocks
        const w4::Q81SumBoundCheck bc = w4::verify_q81_sum_error_bound(xi.data(), out_scaled[blk]);
        if (blk == kRandBlocks + 3u) {
            check(bc.saturated, "huge saturation block must be flagged saturated");
            check(std::isfinite(w4::f16_bits_to_f32(out_raw[blk].d_bits)), "sat raw d finite");
            check(std::isfinite(w4::f16_bits_to_f32(out_raw[blk].s_bits)), "sat raw s finite");
            check(std::isfinite(w4::f16_bits_to_f32(out_scaled[blk].d_bits)), "sat scaled d finite");
            check(std::isfinite(w4::f16_bits_to_f32(out_scaled[blk].s_bits)), "sat scaled s finite");
        } else {
            if (!bc.within_bound) {
                ++bound_violations;
                std::fprintf(stderr, "Bound violation blk=%zu diff=%.6g bound=%.6g d=%.6g\n",
                             blk, bc.abs_diff, bc.bound_16d, bc.d_exact);
            }
            if (bc.d_exact > 0.0) {
                const double ratio = bc.abs_diff / bc.d_exact;
                if (ratio > max_ratio_to_d) max_ratio_to_d = ratio;
            }
        }
    }

    // All-zero block strictly zero in both modes
    const auto& zr = out_raw[kRandBlocks + 0u];
    const auto& zs = out_scaled[kRandBlocks + 0u];
    check(zr.d_bits == 0u && zr.s_bits == 0u, "zero block raw d/s == 0");
    check(zs.d_bits == 0u && zs.s_bits == 0u, "zero block scaled d/s == 0");

    // Alternating exact-cancellation block has ds.y == 0
    check(w4::f16_bits_to_f32(out_raw[kRandBlocks + 4u].s_bits) == 0.0f, "alternating raw s == 0");
    check(w4::f16_bits_to_f32(out_scaled[kRandBlocks + 4u].s_bits) == 0.0f, "alternating scaled s == 0");

    check(raw_ref_mismatch == 0u, "kRawXi must match iq_kernels_lds_fused bit-for-bit");
    check(w3_mismatch == 0u, "kScaledQs must match swift_moe_decode_w3 bit-for-bit");
    check(bound_violations == 0u, "non-saturated blocks must satisfy |sum(xi) - d*sum(qs)| <= 16.0*d");

    std::printf("[PASS] dual_mode_q81_parity_and_16d_bound (blocks=%zu, raw_mismatch=%zu, w3_mismatch=%zu, max_err=%.3f*d <= 16.0*d)\n",
                n_blocks, raw_ref_mismatch, w3_mismatch, max_ratio_to_d);
}

void test_adversarial_exact_049_bias() {
    // Direct adversarial test mirroring native_expert_parity.cpp:649 (e = +0.495 across all 32 lanes)
    // For x_i = d * (q_i + 0.495), |sum(x_i) - d * sum(q_i)| = 32 * 0.495 * d = 15.84 * d <= 16.0 * d.
    std::array<float, 32> xi{};
    const float d = 0.01f;
    for (std::size_t i = 0; i < 32u; ++i) {
        const float q = (i == 0u) ? 127.0f : static_cast<float>((static_cast<int>(i) % 15) - 7);
        xi[i] = d * (q + ((i == 0u) ? 0.0f : 0.495f));
    }
    w4::BlockQ8_1W4 raw{};
    w4::BlockQ8_1W4 scaled{};
    w4::quantize_q81_block_w4_host<w4::Q81SumMode::kRawXi>(xi.data(), &raw);
    w4::quantize_q81_block_w4_host<w4::Q81SumMode::kScaledQs>(xi.data(), &scaled);

    const w4::Q81SumBoundCheck bc = w4::verify_q81_sum_error_bound(xi.data(), scaled);
    check(!bc.saturated && bc.within_bound, "adversarial +0.495*d bias must stay within 16.0*d");
    check(w4::f16_bits_to_f32(raw.s_bits) != w4::f16_bits_to_f32(scaled.s_bits),
          "kRawXi and kScaledQs must be observably distinct under +0.495*d bias");

    std::printf("[PASS] adversarial_exact_049_bias (err=%.3f*d, bound=16.0*d)\n", bc.abs_diff / bc.d_exact);
}

void test_tile_ring_descriptor_invariants() {
    const int inter_dims[] = {512, 640, 1024, 1536, 2048};
    for (int k = 1; k <= w4::kMaxActiveExpertsFused; ++k) {
        for (int inter : inter_dims) {
            const auto desc = w4::plan_fused_tile_ring(k, inter, 2048, w4::Q81SumMode::kRawXi);
            check(desc.eligible, "valid (k_active<=8, inter_dim<=2048) must be eligible");
            check(desc.reject_reason == nullptr, "eligible descriptor must have null reject_reason");
            check(desc.extra_lds_bytes == 0, "extra_lds_bytes must be 0");
            check(desc.scratch_bytes == 0, "scratch_bytes must be 0");
            check(desc.tile_ring_slots == k, "tile_ring_slots must equal k_active");
            check(desc.q81_blocks_per_expert == inter / 32, "q81_blocks_per_expert mismatch");
            check(desc.q81_bytes_per_expert == static_cast<std::size_t>(inter / 32) * 36u,
                  "q81_bytes_per_expert mismatch");
            check((desc.ring_slot_stride_bytes % w4::kRingAlignBytes) == 0u,
                  "ring_slot_stride_bytes must be 128 B aligned");
            check(desc.ring_slot_stride_bytes >= desc.q81_bytes_per_expert,
                  "stride must cover expert bytes");
            check(desc.total_ring_bytes == static_cast<std::size_t>(k) * desc.ring_slot_stride_bytes,
                  "total_ring_bytes mismatch");
            check(desc.eliminated_hbm_rw_bytes > 0u, "eliminated_hbm_rw_bytes must be > 0");
            check(desc.block_threads == 256, "block_threads must be 256 (8 Wave32s)");
            check(desc.grid_x >= 1 && desc.grid_y == k, "grid dims invalid");

            for (int slot = 0; slot < k; ++slot) {
                const std::size_t off = w4::ring_slot_offset_bytes(desc, slot);
                check((off % w4::kRingAlignBytes) == 0u, "slot offset must be 128 B aligned");
                if (slot + 1 < k) {
                    const std::size_t next_off = w4::ring_slot_offset_bytes(desc, slot + 1);
                    check(next_off - off >= desc.q81_bytes_per_expert, "ring slots must not overlap");
                }
            }
            check(w4::ring_slot_offset_bytes(desc, -1) == 0u, "invalid negative slot returns 0");
            check(w4::ring_slot_offset_bytes(desc, k) == 0u, "out-of-range slot returns 0");
        }
    }

    // Rejection cases
    check(!w4::plan_fused_tile_ring(0, 640, 2048).eligible, "k_active=0 must be rejected");
    check(!w4::plan_fused_tile_ring(9, 640, 2048).eligible, "k_active=9 must be rejected");
    check(!w4::plan_fused_tile_ring(16, 640, 2048).eligible, "k_active=16 must be rejected");
    check(!w4::plan_fused_tile_ring(8, 0, 2048).eligible, "inter_dim=0 must be rejected");
    check(!w4::plan_fused_tile_ring(8, 31, 2048).eligible, "inter_dim=31 must be rejected");
    check(!w4::plan_fused_tile_ring(8, 2080, 2048).eligible, "inter_dim=2080 must be rejected");
    check(!w4::plan_fused_tile_ring(8, 4096, 2048).eligible, "inter_dim=4096 must be rejected");
    check(!w4::plan_fused_tile_ring(8, 640, 0).eligible, "n_embd=0 must be rejected");
    check(!w4::plan_fused_tile_ring(8, 640, 2047).eligible, "n_embd=2047 must be rejected");

    const auto swift_typical = w4::plan_fused_tile_ring(8, 2048, 2048, w4::Q81SumMode::kRawXi);
    std::printf("[PASS] tile_ring_descriptor_invariants (K=1..8, inter=512..2048, K=8/inter=2048 ring=%zuB saved_hbm=%zuB)\n",
                swift_typical.total_ring_bytes, swift_typical.eliminated_hbm_rw_bytes);
}

}  // namespace

int main() {
    test_env_default_and_parsing();
    test_wave32_butterfly_reductions();
    test_dual_mode_q81_parity_and_16d_bound();
    test_adversarial_exact_049_bias();
    test_tile_ring_descriptor_invariants();

    if (g_failures != 0) {
        std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
        return 1;
    }
    std::printf("ALL SWIFT MOE Q81 PARITY W4 HOST TESTS PASSED.\n");
    return 0;
}
