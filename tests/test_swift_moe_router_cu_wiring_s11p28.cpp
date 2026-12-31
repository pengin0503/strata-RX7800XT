// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_swift_moe_router_cu_wiring_s11p28.cpp
//
// Verification test for Track 2 (Session 11 Part 28):
//   (a) C++20 host compilation & runtime behavior of Swift W7 MoE/router
//       callsite bridge and W3-W11 master wiring helpers.
//   (b) Source-level wiring assertions confirming all 4 real .cu files
//       include and call the guarded bridge hooks while preserving
//       RX 7800 XT (gfx1101) invariants (SCR=0 B, LDS=0 B, no v_dot4_i32_i8,
//       no static float* s_scratch, no hipMalloc in hooks).

#include "swift_w7_moe_router_callsite_bridge_gfx1101.hpp"
#include "swift_w3_to_w11_master_wiring_gfx1101.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string read_file_all(const char* path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        std::fprintf(stderr, "FAIL: cannot open %s\n", path);
        std::abort();
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void require_contains(const std::string& haystack, const char* needle, const char* file) {
    if (haystack.find(needle) == std::string::npos) {
        std::fprintf(stderr, "FAIL: %s missing expected token: %s\n", file, needle);
        std::abort();
    }
}

void require_absent(const std::string& haystack, const char* needle, const char* file) {
    if (haystack.find(needle) != std::string::npos) {
        std::fprintf(stderr, "FAIL: %s contains forbidden token: %s\n", file, needle);
        std::abort();
    }
}

void test_w7_bridge_invariants_and_predicates() {
    namespace w7b = strata::kernels::swift_w7_moe_router_bridge;

    static_assert(w7b::kWaveSize == 32, "Wave32 required");
    static_assert(w7b::kCuCountGfx1101 == 60, "RX 7800 XT has 60 CUs");
    static_assert(w7b::kTopK == 8, "Top-8 reduction");
    static_assert(w7b::kLdsBytes == 0, "0 B LDS required");
    static_assert(w7b::kScratchBytes == 0, "SCR = 0 B required");
    static_assert(w7b::kBf16WavesPerRow == 8, "8 waves/row BF16 MMVF");
    static_assert(w7b::kBf16MinWavesPerRow == 4, "Floor >= 4 waves/row");

    assert(w7b::swift_w7_moe_router_wire_enabled());

    // MoE gate/up eligibility (IQ3_S = 21)
    assert(w7b::can_wire_moe_gu_w5(w7b::kIq3sTypeId, 2048, 768, 8));
    assert(!w7b::can_wire_moe_gu_w5(w7b::kIq4nlTypeId, 2048, 768, 8));
    assert(!w7b::can_wire_moe_gu_w5(w7b::kIq3sTypeId, 2049, 768, 8));
    assert(!w7b::can_wire_moe_gu_w5(w7b::kIq3sTypeId, 2048, 768, 0));

    // MoE down eligibility (IQ3_S / IQ4_NL / IQ4_XS, Top-8)
    assert(w7b::can_wire_moe_down_w7(w7b::kIq3sTypeId, 2048, 768, 8));
    assert(w7b::can_wire_moe_down_w7(w7b::kIq4nlTypeId, 2048, 768, 8));
    assert(w7b::can_wire_moe_down_w7(w7b::kIq4xsTypeId, 2048, 768, 8));
    assert(!w7b::can_wire_moe_down_w7(w7b::kIq3sTypeId, 2048, 768, 10));

    // BF16 MMVF multi-wave/row guard (rejects 1-wave/row -2.94% trap)
    assert(w7b::can_wire_bf16_mmvf_w5(2048, 256, 1, 8));
    assert(!w7b::can_wire_bf16_mmvf_w5(2048, 256, 1, 1));
    assert(!w7b::can_wire_bf16_mmvf_w5(2048, 256, 1, 2));
    assert(!w7b::can_wire_bf16_mmvf_w5(2047, 256, 1, 8));

    // Router Top-8 eligibility
    assert(w7b::can_wire_router_top8_w5(1, 256, 8));
    assert(w7b::can_wire_router_top8_w5(4, 256, 8));
    assert(!w7b::can_wire_router_top8_w5(1, 256, 10));
    assert(!w7b::can_wire_router_top8_w5(0, 256, 8));
}

void test_w7_host_reduction_parity() {
    namespace w7b = strata::kernels::swift_w7_moe_router_bridge;

    std::array<float, w7b::kWaveSize> lanes{};
    double ref_sum = 0.0;
    for (int i = 0; i < w7b::kWaveSize; ++i) {
        lanes[static_cast<std::size_t>(i)] = static_cast<float>(i + 1) * 0.25f;
        ref_sum += static_cast<double>(lanes[static_cast<std::size_t>(i)]);
    }
    const float got_sum = w7b::rdna3_wave32_bpermute_sum_f32_host(lanes);
    assert(std::fabs(got_sum - static_cast<float>(ref_sum)) < 1e-5f);

    constexpr int kCols = 16;
    std::array<float, w7b::kTopK * kCols> expert_out{};
    std::array<float, w7b::kTopK> router_w{0.20f, 0.18f, 0.15f, 0.13f, 0.11f, 0.09f, 0.08f, 0.06f};
    for (int e = 0; e < w7b::kTopK; ++e) {
        for (int c = 0; c < kCols; ++c) {
            expert_out[static_cast<std::size_t>(e * kCols + c)] =
                std::sin(static_cast<float>(e * 17 + c * 3) * 0.1f);
        }
    }
    std::array<float, kCols> ref_out{};
    std::array<float, kCols> w7_out{};
    w7b::moe_down_top8_weighted_reduce_fp64_ref_host(expert_out.data(), router_w.data(), ref_out.data(), kCols);
    w7b::moe_down_top8_weighted_reduce_w7_emulate_host(expert_out.data(), router_w.data(), w7_out.data(), kCols);
    for (int c = 0; c < kCols; ++c) {
        const float diff = std::fabs(w7_out[static_cast<std::size_t>(c)] - ref_out[static_cast<std::size_t>(c)]);
        assert(diff < 1e-6f);
    }
}

void test_master_w3_to_w11_helpers() {
    namespace sm = strata::swift_master;
    static_assert(sm::kW3W4ArmCount == 5u);
    static_assert(sm::kW8W11ArmCount == 18u);
    static_assert(sm::kTotalMasterArmCount == 23u);
    static_assert(sm::kW8W11AllActiveMask == 0x3FFFFu);

    assert(sm::master_default_on_w8_w11_all_active());
    assert(sm::w8_w11_active_mask() == sm::kW8W11AllActiveMask);

    // W10 fused SwiGLU+Q8 traffic accounting
    const auto sw10 = strata::kernels::swift_w10_fused_swiglu_q8::compute_hbm_traffic_stats(8u, 768u, true);
    assert(sw10.valid());
    assert(sw10.lds_bytes == 0u && sw10.scratch_bytes == 0u);
    assert(sw10.launches_saved_per_layer == 1);

    // W11 single-stream shared-expert schedule
    const auto sched = strata::kernels::swift_w11_no_sh_fork_fused_router::build_shared_expert_schedule(40, true);
    assert(sched.valid());
    assert(!sched.sh_fork);
    assert(sched.barriers_saved == 200);
    assert(sched.total_launches_saved == 120);

    // W11 vec4 MoE combine & deferred combine invariants
    static_assert(strata::kernels::swift_w11_vec4_moe_combine::kLdsBytes == 0u);
    static_assert(strata::kernels::swift_w11_vec4_moe_combine::kScratchBytes == 0u);
    static_assert(strata::kernels::swift_w11_deferred_moe_hc_qsa::kLdsBytes == 0u);
    static_assert(strata::kernels::swift_w11_deferred_moe_hc_qsa::kScratchBytes == 0u);
}

void test_cu_source_wiring() {
    struct FileCheck {
        const char* path;
        std::vector<const char*> required_tokens;
    };

    const std::vector<FileCheck> checks = {
        {
            "engine/src/q4lite/q4_moe.cu",
            {
                "#if defined(__HIP_PLATFORM_AMD__)",
                "swift_w7_moe_router_callsite_bridge_gfx1101.hpp",
                "swift_w3_to_w11_master_wiring_gfx1101.hpp",
                // The former dead eligibility/traffic-stat calls were removed.
                // Keep host predicate tests above and assert real dispatches.
                "k_gemv<false, true><<<",
                "k_gemv<false, false><<<",
                "k_gemv<true, true><<<",
                "k_gemv<true, false><<<",
                "k_act<true><<<",
                "k_act<false><<<",
                "try_launch_moe_down_top8_reduce_w7",
                "return top_k == 8 && I >= 128 && I <= 1024",
                "k_fused<<<blocks, nw * 32, 0, s>>>",
            },
        },
        {
            "engine/src/q4lite/q4_router.cu",
            {
                "#if defined(__HIP_PLATFORM_AMD__)",
                "swift_w7_moe_router_callsite_bridge_gfx1101.hpp",
                "swift_w3_to_w11_master_wiring_gfx1101.hpp",
                "router_fused_shape_ok(E, D, top_k, N)",
                "w7b::kBf16WavesPerRow >= w7b::kBf16MinWavesPerRow",
                "launch_router_n_chunks<WType, 4>",
                "k_router<WType, 2><<<",
                "k_gemv_bf16<1><<<",
                "k_gemv_bf16<4><<<",
                "k_gemv_bf16_rows<8, 4><<<",
                "w3_router::swift_bf16_router_w3_enabled",
            },
        },
        {
            "engine/src/kernels/cuda/native_moe.cu",
            {
                "#if defined(__HIP_PLATFORM_AMD__)",
                "swift_w7_moe_router_callsite_bridge_gfx1101.hpp",
                "swift_w3_to_w11_master_wiring_gfx1101.hpp",
                "try_launch_moe_down_top8_reduce_w7",
                "swift_w11_vec4_moe_combine::env_enabled",
                "swift_w11_deferred_moe_hc_qsa::kScratchBytes",
            },
        },
        {
            "engine/src/kernels/cuda/native_router.cu",
            {
                "#if defined(__HIP_PLATFORM_AMD__)",
                "swift_w7_moe_router_callsite_bridge_gfx1101.hpp",
                "swift_w3_to_w11_master_wiring_gfx1101.hpp",
                "can_wire_router_top8_w5",
                "try_launch_router_top8_w5",
                "swift_w11_no_sh_fork_fused_router::env_enabled",
            },
        },
    };

    for (const auto& fc : checks) {
        const std::string src = read_file_all(fc.path);
        for (const char* tok : fc.required_tokens) {
            require_contains(src, tok, fc.path);
        }
        // Locked RX 7800 XT (gfx1101) invariants across all 4 .cu files
        require_absent(src, "v_dot4_i32_i8", fc.path);
        require_absent(src, "static float* s_scratch", fc.path);
        require_absent(src, "hipMalloc", fc.path);
    }
}

}  // namespace

int main() {
    test_w7_bridge_invariants_and_predicates();
    test_w7_host_reduction_parity();
    test_master_w3_to_w11_helpers();
    test_cu_source_wiring();
    std::printf("PASS: test_swift_moe_router_cu_wiring_s11p28 (all host & .cu wiring checks passed)\n");
    return 0;
}
