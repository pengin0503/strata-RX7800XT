// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
//
// Host C++20 verification test for s11p29 Track 3:
// Direct wiring of gfx1101_*.cuh + RDNA3 W8-W11 WMMA/MMQ/Verify headers into:
//   - engine/src/kernels/hip/hip_unsloth_wmma.cu
//   - engine/src/kernels/hip/hip_unsloth_verify.cu

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "gfx1101_fused_dequant_gemv.cuh"
#include "rdna3_w8_mmq_q8_repack_gfx1101.hpp"
#include "rdna3_w8_mul24_kquant_wmma_gfx1101.hpp"
#include "rdna3_w9_mmq_j32_nospill_gfx1101.hpp"
#include "rdna3_w10_zero_repack_wmma_d128_d256_gfx1101.hpp"
#include "rdna3_w11_lds_only_barrier_shuf_t_gfx1101.hpp"
#include "gfx1101_fused_gdp_verify_dedup.cuh"
#include "gfx1101_spec_verify_smallbatch.cuh"

namespace {

std::string read_file(const char* path) {
    std::ifstream in(path, std::ios::binary);
    assert(in.is_open() && "failed to open source file");
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void assert_contains(const std::string& src, const char* needle, const char* file) {
    if (src.find(needle) == std::string::npos) {
        std::fprintf(stderr, "FAIL: missing '%s' in %s\n", needle, file);
        assert(false);
    }
}

void assert_no_forbidden_invariants(const std::string& src, const char* file, bool check_hip_malloc) {
    const std::string forbidden_dot4 = std::string("v_dot4_i32_") + "i8";
    if (src.find(forbidden_dot4) != std::string::npos) {
        std::fprintf(stderr, "FAIL: forbidden opcode %s in %s\n", forbidden_dot4.c_str(), file);
        assert(false);
    }
    if (src.find("static float* s_scratch") != std::string::npos) {
        std::fprintf(stderr, "FAIL: static float* s_scratch found in %s\n", file);
        assert(false);
    }
    if (check_hip_malloc && src.find("hipMalloc(") != std::string::npos) {
        std::fprintf(stderr, "FAIL: hipMalloc found in %s\n", file);
        assert(false);
    }
}

void test_host_wmma_headers() {
    // 1. gfx1101_fused_dequant_gemv.cuh
    assert(strata::kernels::gfx1101::is_gfx11_wmma_arch("gfx1101"));
    assert(!strata::kernels::gfx1101::is_gfx11_wmma_arch("gfx1030"));
    (void) strata::kernels::gfx1101::fused_gemv_env_enabled();

    // 2. rdna3_w8_mmq_q8_repack_gfx1101.hpp
    static_assert(strata::kernels::rdna3_w8_mmq_q8_repack::kWaveSize == 32);
    static_assert(strata::kernels::rdna3_w8_mmq_q8_repack::kScratchBytes == 0u);
    assert(strata::kernels::rdna3_w8_mmq_q8_repack::env_enabled());

    // 3. rdna3_w8_mul24_kquant_wmma_gfx1101.hpp
    static_assert(strata::kernels::w8_mul24_kquant_wmma::kWaveSize == 32);
    static_assert(strata::kernels::w8_mul24_kquant_wmma::kScratchBytes == 0u);
    assert(strata::kernels::w8_mul24_kquant_wmma::env_enabled());
    assert(strata::kernels::w8_mul24_kquant_wmma::rdna3_mul_i32_i24(3, -7) == -21);
    assert(strata::kernels::w8_mul24_kquant_wmma::rdna3_mad_i32_i24(3, -7, 10) == -11);

    // 4. rdna3_w9_mmq_j32_nospill_gfx1101.hpp
    static_assert(strata::kernels::rdna3_w9_mmq_j32_nospill::kWaveSize == 32);
    static_assert(strata::kernels::rdna3_w9_mmq_j32_nospill::kTargetScratchBytes == 0);
    constexpr auto w9_budget = strata::kernels::rdna3_w9_mmq_j32_nospill::get_default_budget();
    static_assert(w9_budget.estimated_scratch_bytes == 0);
    assert(strata::kernels::rdna3_w9_mmq_j32_nospill::env_enabled());

    // 5. rdna3_w10_zero_repack_wmma_d128_d256_gfx1101.hpp
    static_assert(strata::kernels::rdna3_w10_zero_repack_wmma::kWaveSize == 32);
    static_assert(strata::kernels::rdna3_w10_zero_repack_wmma::kScratchBytes == 0);
    static_assert(strata::kernels::rdna3_w10_zero_repack_wmma::kRepackLdsBytes == 0);
    constexpr auto w10_b128 = strata::kernels::rdna3_w10_zero_repack_wmma::ZeroRepackWmmaAttn<128>::budget();
    constexpr auto w10_b256 = strata::kernels::rdna3_w10_zero_repack_wmma::ZeroRepackWmmaAttn<256>::budget();
    static_assert(w10_b128.scratch_bytes == 0 && w10_b256.scratch_bytes == 0);
    assert(strata::kernels::rdna3_w10_zero_repack_wmma::env_enabled());

    // 6. rdna3_w11_lds_only_barrier_shuf_t_gfx1101.hpp
    static_assert(strata::kernels::w11_lds_only_barrier_shuf_t::kWaveSize == 32);
    static_assert(strata::kernels::w11_lds_only_barrier_shuf_t::kScratchBytes == 0u);
    static_assert(strata::kernels::w11_lds_only_barrier_shuf_t::q8_kv_wgs_per_cu(true) >= 3u);
    assert(strata::kernels::w11_lds_only_barrier_shuf_t::env_enabled());
}

void test_host_verify_headers() {
    // 7. gfx1101_fused_gdp_verify_dedup.cuh
    static_assert(strata::hip_gfx1101::kWaveSize == 32);
    static_assert(strata::hip_gfx1101::kKernelScratchBytes == 0u);
    assert(strata::hip_gfx1101::gdp_fused_stride(1) > 0);
    const int32_t topk[2 * strata::hip_gfx1101::kMaxExpertsPerToken] = {
        0, 1, 2, 3, 4, 5, 6, 7,
        0, 1, 4, 5, 8, 9, 10, 11,
    };
    strata::hip_gfx1101::VerifyExpertDedupPlan plan{};
    assert(strata::hip_gfx1101::build_verify_expert_dedup_plan_k8(topk, 2, plan));
    assert(plan.unique_count == 12);
    assert(plan.total_slots == 16);

    // 8. gfx1101_spec_verify_smallbatch.cuh
    const auto g = strata::kernels::hip_gfx1101_verify::check_guardrails(0.0f);
    assert(!g.enabled);  // host build without HIP
    assert(!strata::kernels::hip_gfx1101_verify::smallbatch_verify_enabled(0.0f));
    (void) strata::kernels::hip_gfx1101_verify::swift_tree_spec_enabled();
    assert(strata::kernels::hip_gfx1101_verify::swift_tree_max_nodes(16) == 16);

    // 9. gfx1101_spec_verify_smallbatch_sampler.cuh (source-level contract check)
    const std::string sampler_src = read_file("engine/src/kernels/hip/gfx1101_spec_verify_smallbatch_sampler.cuh");
    assert_contains(sampler_src, "#pragma once", "gfx1101_spec_verify_smallbatch_sampler.cuh");
    assert_no_forbidden_invariants(sampler_src, "gfx1101_spec_verify_smallbatch_sampler.cuh", true);
}

void test_cu_source_wiring() {
    {
        const char* path = "engine/src/kernels/hip/hip_unsloth_wmma.cu";
        const std::string src = read_file(path);
        assert_no_forbidden_invariants(src, path, true);
        assert_contains(src, "#if defined(__HIP_PLATFORM_AMD__)", path);
        assert_contains(src, "#include \"gfx1101_fused_dequant_gemv.cuh\"", path);
        assert_contains(src, "#include \"rdna3_w8_mmq_q8_repack_gfx1101.hpp\"", path);
        assert_contains(src, "#include \"rdna3_w8_mul24_kquant_wmma_gfx1101.hpp\"", path);
        assert_contains(src, "#include \"rdna3_w9_mmq_j32_nospill_gfx1101.hpp\"", path);
        assert_contains(src, "#include \"rdna3_w10_zero_repack_wmma_d128_d256_gfx1101.hpp\"", path);
        assert_contains(src, "#include \"rdna3_w11_lds_only_barrier_shuf_t_gfx1101.hpp\"", path);
        assert_contains(src, "gfx1101_wmma_s11p29_dispatch_mask()", path);
        assert_contains(src, "strata::kernels::gfx1101::fused_gemv_enabled()", path);
        assert_contains(src, "strata::kernels::rdna3_w8_mmq_q8_repack::env_enabled()", path);
        assert_contains(src, "strata::kernels::w8_mul24_kquant_wmma::env_enabled()", path);
        assert_contains(src, "strata::kernels::rdna3_w9_mmq_j32_nospill::get_default_budget()", path);
        assert_contains(src, "strata::kernels::rdna3_w10_zero_repack_wmma::ZeroRepackWmmaAttn<128>::budget()", path);
        assert_contains(src, "strata::kernels::w11_lds_only_barrier_shuf_t::q8_kv_wgs_per_cu(true)", path);
    }

    {
        const char* path = "engine/src/kernels/hip/hip_unsloth_verify.cu";
        const std::string src = read_file(path);
        // Standalone benchmark harness already has hipMalloc in main(); forbid v_dot4_i32_i8 and s_scratch.
        assert_no_forbidden_invariants(src, path, false);
        assert_contains(src, "#if defined(__HIP_PLATFORM_AMD__)", path);
        assert_contains(src, "#include \"gfx1101_fused_gdp_verify_dedup.cuh\"", path);
        assert_contains(src, "#include \"gfx1101_spec_verify_smallbatch.cuh\"", path);
        assert_contains(src, "#include \"gfx1101_spec_verify_smallbatch_sampler.cuh\"", path);
        assert_contains(src, "verify_gfx1101_s11p29_contracts()", path);
        assert_contains(src, "strata::hip_gfx1101::build_verify_expert_dedup_plan_k8", path);
        assert_contains(src, "strata::kernels::hip_gfx1101_verify::check_guardrails", path);
        assert_contains(src, "strata::kernels::hip_gfx1101_verify::launch_verify_rejection_sampler", path);
    }
}

}  // namespace

int main() {
    test_host_wmma_headers();
    test_host_verify_headers();
    test_cu_source_wiring();
    std::printf("PASS: s11p29 Track 3 hip_unsloth_wmma/verify wiring (9 headers verified, SCR=0 B)\n");
    return 0;
}
