// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_gfx1101_cuh_bridge_a.cpp
// Host C++20 verification test for Track 3 Part A bridge header:
//   engine/src/kernels/hip/gfx1101_cuh_prefill_gdp_swiglu_bridge.hpp

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "engine/src/kernels/hip/gfx1101_cuh_prefill_gdp_swiglu_bridge.hpp"

namespace bridge = strata::gfx1101::cuh_bridge_a;

static void test_bridge_metadata() {
    static_assert(bridge::kBridgeArmCount == 3u);
    static_assert(bridge::kBridgeAllActiveMask == 0x7u);
    static_assert(bridge::kWaveSize == 32);
    static_assert(bridge::kScratchBytes == 0u);
    static_assert(!bridge::kKvFp8Enabled);
    static_assert(!bridge::kHcQ8Enabled);
    static_assert(bridge::kForbidsDot4I8Signed);

    const auto* tbl = bridge::arm_table();
    assert(tbl != nullptr);
    for (uint32_t i = 0u; i < bridge::kBridgeArmCount; ++i) {
        assert(tbl[i].bit == i);
        assert(tbl[i].name != nullptr);
        assert(tbl[i].header != nullptr);
        assert(tbl[i].scratch_bytes == 0u);
    }

    const std::string s = bridge::bridge_summary();
    assert(s.find("arms=3") != std::string::npos);
    assert(s.find("scr=0") != std::string::npos);
    assert(s.find("bucketed_wmma_prefill") != std::string::npos);
    assert(s.find("fused_gdp_verify_dedup") != std::string::npos);
    assert(s.find("fused_swiglu_q8_quant") != std::string::npos);
}

static void test_bucketed_wmma_prefill() {
    using bridge::PrefillTokenBucket;
    assert(bridge::select_prefill_token_bucket(0u) == PrefillTokenBucket::M_16);
    assert(bridge::select_prefill_token_bucket(16u) == PrefillTokenBucket::M_16);
    assert(bridge::select_prefill_token_bucket(17u) == PrefillTokenBucket::M_32);
    assert(bridge::select_prefill_token_bucket(50u) == PrefillTokenBucket::M_64);
    assert(bridge::select_prefill_token_bucket(96u) == PrefillTokenBucket::M_96);
    assert(bridge::select_prefill_token_bucket(97u) == PrefillTokenBucket::M_128);

    // Every bucket respects LDS <= 32 KiB and SCR == 0 B.
    const PrefillTokenBucket all_b[] = {
        PrefillTokenBucket::M_16,
        PrefillTokenBucket::M_32,
        PrefillTokenBucket::M_64,
        PrefillTokenBucket::M_96,
        PrefillTokenBucket::M_128,
    };
    for (auto b : all_b) {
        const auto spec = bridge::get_bucket_tile_spec(b);
        assert(spec.lds_bytes <= 32u * 1024u);
        assert(spec.scratch_bytes == 0u);
    }

    // Decomposition: 300 = 2 * 128 + 44 (M_64 tail).
    uint32_t counts[5]{};
    bridge::decompose_expert_tokens_to_buckets(300u, counts);
    assert(counts[0] == 0u && counts[1] == 0u && counts[2] == 1u && counts[3] == 0u && counts[4] == 2u);
    assert(bridge::bucket_padding_waste(300u) == 64u - 44u);

    // Traffic-density slot allocation conservation.
    uint32_t slots[28]{};
    const uint32_t assigned = bridge::allocate_layer_vram_slots_by_density(
        200u, bridge::kLayerSlotWeights, 28u, 16u, slots);
    assert(assigned == 200u);
    uint32_t sum = 0u;
    for (uint32_t i = 0u; i < 28u; ++i) {
        assert(slots[i] <= 16u);
        sum += slots[i];
    }
    assert(sum == 200u);
    assert(slots[0] >= slots[27]);
}

static void test_fused_gdp_verify_dedup() {
    // Dedup plan with duplicates and invalid (-1) padding.
    const int32_t expert_ids[8] = {3, 7, 3, -1, 5, 7, 7, 3};
    bridge::VerifyExpertDedupPlan plan{};
    const bool ok = bridge::build_verify_expert_dedup_plan(expert_ids, 2, 4, plan);
    assert(ok);
    assert(plan.total_slots == 8);
    assert(plan.valid_slots == 7);
    assert(plan.unique_count == 3);
    assert(plan.max_group_size == 3);
    assert(plan.bandwidth_saving_ratio() > 0.5f);
    assert(plan.reconstruct_expert(0, 0) == 3);
    assert(plan.reconstruct_expert(0, 3) == -1);
    assert(plan.reconstruct_expert(1, 2) == 7);

    // Fused GDP T=1..8 reference parity against sequential T=1 steps.
    constexpr int H = 1;
    constexpr int T = 3;
    const int stride = bridge::gdp_fused_stride(H);
    const int dq = H * strata::hip_gfx1101::kGdpNq;
    const int dk = H * strata::hip_gfx1101::kGdpNk;
    const int dv = H * strata::hip_gfx1101::kGdpNv;
    const int dg = H * strata::hip_gfx1101::kGdpDv;

    std::vector<float> fused_in(static_cast<std::size_t>(T) * stride, 0.01f);
    for (std::size_t i = 0; i < fused_in.size(); ++i) {
        fused_in[i] = 0.05f * std::sin(static_cast<float>(i) * 0.13f);
    }

    std::vector<float> q_w(static_cast<std::size_t>(dq) * 4, 0.25f);
    std::vector<float> k_w(static_cast<std::size_t>(dk) * 4, 0.25f);
    std::vector<float> v_w(static_cast<std::size_t>(dv) * 4, 0.25f);
    std::vector<float> A_log(H, -1.0f);
    std::vector<float> dt_bias(H, 0.1f);
    std::vector<float> o_norm_w(dg, 1.0f);

    std::vector<float> q_st_seq(static_cast<std::size_t>(dq) * 3, 0.0f);
    std::vector<float> k_st_seq(static_cast<std::size_t>(dk) * 3, 0.0f);
    std::vector<float> v_st_seq(static_cast<std::size_t>(dv) * 3, 0.0f);
    std::vector<float> ssm_seq(static_cast<std::size_t>(H) * 64 * 128, 0.0f);
    std::vector<float> out_seq(static_cast<std::size_t>(T) * dg, 0.0f);

    auto q_st_fused = q_st_seq;
    auto k_st_fused = k_st_seq;
    auto v_st_fused = v_st_seq;
    auto ssm_fused = ssm_seq;
    std::vector<float> out_fused(static_cast<std::size_t>(T) * dg, 0.0f);

    for (int t = 0; t < T; ++t) {
        bridge::gdp_step_scalar_ref_f32(
            fused_in.data() + static_cast<std::size_t>(t) * stride,
            q_st_seq.data(), q_w.data(),
            k_st_seq.data(), k_w.data(),
            v_st_seq.data(), v_w.data(),
            A_log.data(), dt_bias.data(),
            ssm_seq.data(), o_norm_w.data(),
            out_seq.data() + static_cast<std::size_t>(t) * dg,
            H, -5.0f, 1e-6f);
    }

    const int rc = bridge::launch_fused_gdp_t1_to_8_wave32(
        fused_in.data(), T,
        q_st_fused.data(), q_w.data(),
        k_st_fused.data(), k_w.data(),
        v_st_fused.data(), v_w.data(),
        A_log.data(), dt_bias.data(),
        ssm_fused.data(), o_norm_w.data(),
        out_fused.data(), H, -5.0f, 1e-6f);
    assert(rc == 0);

    float max_err = 0.0f;
    for (std::size_t i = 0; i < out_seq.size(); ++i) {
        const float err = std::fabs(out_seq[i] - out_fused[i]);
        if (err > max_err) max_err = err;
    }
    assert(max_err < 1e-4f);
}

static void test_fused_swiglu_q8_quant() {
    assert(bridge::q8_1_row_bytes(19968u) == 22464u);

    constexpr std::size_t rows = 2u;
    constexpr std::size_t inter_dim = 64u;
    constexpr std::size_t n = rows * inter_dim;
    std::array<uint16_t, n> gate_fp16{};
    std::array<uint16_t, n> up_fp16{};
    std::array<uint8_t, (n / 32u) * 36u> dst_q8{};

    for (std::size_t i = 0u; i < n; ++i) {
        const float g = 0.1f * static_cast<float>(static_cast<int>(i % 32u) - 16);
        const float u = 0.5f + 0.05f * static_cast<float>(i % 17u);
        gate_fp16[i] = bridge::fp32_to_fp16_rne_safe(g);
        up_fp16[i]   = bridge::fp32_to_fp16_rne_safe(u);
    }

    const bool ok_fp16 = bridge::fused_swiglu_q8_1_host_wave32<bridge::InputDType::FP16>(
        gate_fp16, up_fp16, dst_q8, rows, inter_dim);
    assert(ok_fp16);

    // Verify block 0 scale is positive and finite.
    const uint16_t d_bits = static_cast<uint16_t>(dst_q8[0]) |
                            static_cast<uint16_t>(static_cast<uint16_t>(dst_q8[1]) << 8u);
    const float d = bridge::fp16_to_fp32_safe(d_bits);
    assert(std::isfinite(d) && d > 0.0f);

    // Verify BF16 path as well.
    std::array<uint16_t, n> gate_bf16{};
    std::array<uint16_t, n> up_bf16{};
    for (std::size_t i = 0u; i < n; ++i) {
        gate_bf16[i] = bridge::fp32_to_bf16_rne_safe(1.0f);
        up_bf16[i]   = bridge::fp32_to_bf16_rne_safe(2.0f);
    }
    const bool ok_bf16 = bridge::fused_swiglu_q8_1_host_wave32<bridge::InputDType::BF16>(
        gate_bf16, up_bf16, dst_q8, rows, inter_dim);
    assert(ok_bf16);
}

int main() {
    test_bridge_metadata();
    test_bucketed_wmma_prefill();
    test_fused_gdp_verify_dedup();
    test_fused_swiglu_q8_quant();
    std::puts("PASS test_gfx1101_cuh_bridge_a");
    return 0;
}
