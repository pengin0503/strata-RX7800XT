// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_cuh_prefill_gdp_cu_wiring_s11p28.cpp
// Track 4 verification test:
//   1. Host C++20 execution of gfx1101_cuh_prefill_gdp_swiglu_bridge.hpp
//      (bucketed WMMA prefill, fused GDP T=1..8 + verify dedup, SwiGLU Q8_1).
//   2. Source-level wiring audit across all 4 real .cu files:
//      - engine/src/prefill/moe_fused_iq.cu
//      - engine/src/prefill/wmma_gemm.cu
//      - engine/src/kernels/cuda/verify_kernels.cu
//      - engine/src/kernels/cuda/quantize_act.cu
//   3. Preservation of __align__(16) on __shared__ arrays in both .cuh headers.

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "engine/src/kernels/hip/gfx1101_cuh_prefill_gdp_swiglu_bridge.hpp"

namespace bridge = strata::gfx1101::cuh_bridge_a;

static std::string read_file_text(const char* path) {
    std::ifstream ifs(path);
    assert(ifs.is_open());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

static void test_host_bridge_execution() {
    static_assert(bridge::kBridgeArmCount == 3u);
    static_assert(bridge::kWaveSize == 32);
    static_assert(bridge::kScratchBytes == 0u);
    static_assert(bridge::kForbidsDot4I8Signed);

    // 1. Bucketed Wave32 WMMA prefill
    assert(bridge::select_prefill_token_bucket(16u) == bridge::PrefillTokenBucket::M_16);
    assert(bridge::select_prefill_token_bucket(33u) == bridge::PrefillTokenBucket::M_64);
    assert(bridge::select_prefill_token_bucket(128u) == bridge::PrefillTokenBucket::M_128);
    const auto spec = bridge::get_bucket_tile_spec(bridge::PrefillTokenBucket::M_64);
    assert(spec.lds_bytes <= 32u * 1024u && spec.scratch_bytes == 0u);

    uint32_t counts[5]{};
    bridge::decompose_expert_tokens_to_buckets(192u, counts);
    assert(counts[2] == 1u && counts[4] == 1u);
    assert(bridge::bucket_padding_waste(192u) == 0u);

    // 2. Verify expert dedup plan & fused GDP T=1..8
    const int32_t expert_ids[8] = {1, 2, 1, 2, 3, -1, 1, 3};
    bridge::VerifyExpertDedupPlan plan{};
    assert(bridge::build_verify_expert_dedup_plan(expert_ids, 2, 4, plan));
    assert(plan.unique_count == 3);
    assert(plan.valid_slots == 7);
    assert(plan.reconstruct_expert(0, 2) == 1);
    assert(plan.reconstruct_expert(1, 1) == -1);

    static_assert(bridge::gdp_fused_stride(INT32_MAX) == 0);
    assert(bridge::launch_fused_gdp_t1_to_8_wave32(
        nullptr, 1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, 1, -5.0f, 1e-6f) != 0);
    constexpr int H = 1;
    constexpr int T = 2;
    const int stride = bridge::gdp_fused_stride(H);
    const int dq = H * strata::hip_gfx1101::kGdpNq;
    const int dk = H * strata::hip_gfx1101::kGdpNk;
    const int dv = H * strata::hip_gfx1101::kGdpNv;
    const int dg = H * strata::hip_gfx1101::kGdpDv;
    std::vector<float> fused_in(static_cast<std::size_t>(T) * stride, 0.02f);
    std::vector<float> q_w(static_cast<std::size_t>(dq) * 4, 0.2f);
    std::vector<float> k_w(static_cast<std::size_t>(dk) * 4, 0.2f);
    std::vector<float> v_w(static_cast<std::size_t>(dv) * 4, 0.2f);
    std::vector<float> A_log(H, -1.0f);
    std::vector<float> dt_bias(H, 0.0f);
    std::vector<float> o_norm_w(dg, 1.0f);
    std::vector<float> q_st(static_cast<std::size_t>(dq) * 3, 0.0f);
    std::vector<float> k_st(static_cast<std::size_t>(dk) * 3, 0.0f);
    std::vector<float> v_st(static_cast<std::size_t>(dv) * 3, 0.0f);
    std::vector<float> ssm(static_cast<std::size_t>(H) * 64 * 128, 0.0f);
    std::vector<float> out(static_cast<std::size_t>(T) * dg, 0.0f);
    // Compare one T-token call with T sequential single-token calls, including
    // the state that the next round will consume (not merely return status).
    auto qs = q_st, ks = k_st, vs = v_st, ss = ssm, expected = out;
    for (int i = 0; i < T; ++i) {
        fused_in[static_cast<std::size_t>(i) * stride] += 0.5f * i;
        assert(bridge::launch_fused_gdp_t1_to_8_wave32(
            fused_in.data() + i * stride, 1, qs.data(), q_w.data(), ks.data(), k_w.data(),
            vs.data(), v_w.data(), A_log.data(), dt_bias.data(), ss.data(), o_norm_w.data(),
            expected.data() + i * dg, H, -5.0f, 1e-6f) == 0);
    }
    const int rc = bridge::launch_fused_gdp_t1_to_8_wave32(
        fused_in.data(), T, q_st.data(), q_w.data(), k_st.data(), k_w.data(),
        v_st.data(), v_w.data(), A_log.data(), dt_bias.data(), ssm.data(),
        o_norm_w.data(), out.data(), H, -5.0f, 1e-6f);
    assert(rc == 0 && out == expected && ssm == ss && q_st == qs && k_st == ks && v_st == vs);

    // 3. Fused SwiGLU Q8_1 quantizer (FP16 + BF16)
    assert(bridge::q8_1_row_bytes(19968u) == 22464u);
    constexpr std::size_t n = 64u;
    std::array<uint16_t, n> gate_bits{};
    std::array<uint16_t, n> up_bits{};
    std::array<uint8_t, (n / 32u) * 36u> dst_q8{};
    for (std::size_t i = 0u; i < n; ++i) {
        gate_bits[i] = bridge::fp32_to_fp16_rne_safe(0.25f * static_cast<float>((i % 8u) + 1u));
        up_bits[i]   = bridge::fp32_to_fp16_rne_safe(1.0f);
    }
    assert(bridge::fused_swiglu_q8_1_host_wave32<bridge::InputDType::FP16>(
        gate_bits, up_bits, dst_q8, 1u, n));
    for (std::size_t i = 0u; i < n; ++i) {
        gate_bits[i] = bridge::fp32_to_bf16_rne_safe(0.5f);
        up_bits[i]   = bridge::fp32_to_bf16_rne_safe(1.5f);
    }
    assert(bridge::fused_swiglu_q8_1_host_wave32<bridge::InputDType::BF16>(
        gate_bits, up_bits, dst_q8, 1u, n));
}

static void test_cu_source_wiring() {
    // moe_fused_iq.cu
    {
        const std::string src = read_file_text("engine/src/prefill/moe_fused_iq.cu");
        assert(src.find("#if defined(__HIP_PLATFORM_AMD__)") != std::string::npos);
        assert(src.find("gfx1101_cuh_prefill_gdp_swiglu_bridge.hpp") != std::string::npos);
        assert(src.find("select_prefill_token_bucket(") != std::string::npos);
        assert(src.find("decompose_expert_tokens_to_buckets(") != std::string::npos);
        assert(src.find("q8_1_row_bytes(") != std::string::npos);
        assert(src.find("fused_swiglu_q8_1_host_wave32<") != std::string::npos);
    }
    // wmma_gemm.cu
    {
        const std::string src = read_file_text("engine/src/prefill/wmma_gemm.cu");
        assert(src.find("#if defined(__HIP_PLATFORM_AMD__)") != std::string::npos);
        assert(src.find("gfx1101_cuh_prefill_gdp_swiglu_bridge.hpp") != std::string::npos);
        assert(src.find("select_prefill_token_bucket(") != std::string::npos);
        assert(src.find("get_bucket_tile_spec(") != std::string::npos);
    }
    // verify_kernels.cu
    {
        const std::string src = read_file_text("engine/src/kernels/cuda/verify_kernels.cu");
        assert(src.find("#if defined(__HIP_PLATFORM_AMD__)") != std::string::npos);
        assert(src.find("gfx1101_cuh_prefill_gdp_swiglu_bridge.hpp") != std::string::npos);
        assert(src.find("build_verify_expert_dedup_plan(") != std::string::npos);
        // GDP is a standalone bridge primitive tested above, not a dispatch in this TU.
    }
    // quantize_act.cu
    {
        const std::string src = read_file_text("engine/src/kernels/cuda/quantize_act.cu");
        assert(src.find("#if defined(__HIP_PLATFORM_AMD__)") != std::string::npos);
        assert(src.find("gfx1101_cuh_prefill_gdp_swiglu_bridge.hpp") != std::string::npos);
        assert(src.find("q8_1_row_bytes(") != std::string::npos);
        assert(src.find("fused_swiglu_q8_1_host_wave32<") != std::string::npos);
    }
}

static void test_cuh_align16_preserved() {
    const std::string bkt = read_file_text("engine/src/kernels/hip/gfx1101_bucketed_wmma_prefill.cuh");
    assert(bkt.find("__shared__ __align__(16) int cnt[512];") != std::string::npos);
    assert(bkt.find("__shared__ __align__(16) int start[512];") != std::string::npos);
    assert(bkt.find("__shared__ __align__(16) int fill[512];") != std::string::npos);
    assert(bkt.find("STRATA_HIP_GFX1101_KWAVESIZE_DEFINED") != std::string::npos);

    const std::string gdp = read_file_text("engine/src/kernels/hip/gfx1101_fused_gdp_verify_dedup.cuh");
    assert(gdp.find("__shared__ __align__(16) __hip_bfloat16 s_q[kGdpNq];") != std::string::npos);
    assert(gdp.find("__shared__ __align__(16) __hip_bfloat16 s_k[kGdpNk];") != std::string::npos);
    assert(gdp.find("__shared__ __align__(16) __hip_bfloat16 s_v[kGdpNv];") != std::string::npos);
    assert(gdp.find("__shared__ __align__(16) __hip_bfloat16 s_o[kGdpDv];") != std::string::npos);
    assert(gdp.find("__shared__ __align__(16) float s_w[2];") != std::string::npos);
    assert(gdp.find("STRATA_HIP_GFX1101_KWAVESIZE_DEFINED") != std::string::npos);
}

int main() {
    test_host_bridge_execution();
    test_cu_source_wiring();
    test_cuh_align16_preserved();
    std::puts("PASS test_cuh_prefill_gdp_cu_wiring_s11p28");
    return 0;
}
