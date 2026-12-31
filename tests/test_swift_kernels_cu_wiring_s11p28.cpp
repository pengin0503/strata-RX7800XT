// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_swift_kernels_cu_wiring_s11p28.cpp
//
// Track 3 (Session 11 Part 28):
//   1) Host-side C++20 functional & parity verification of:
//        - engine/src/kernels/hip/swift_w7_kq_gr_callsite_bridge_gfx1101.hpp
//        - engine/src/kernels/hip/swift_w8_to_w11_unified_bridge_gfx1101.hpp
//   2) Source-level wiring & invariant audit across all 5 real `.cu` files:
//        - engine/src/kernels/cuda/rdna_gr.cu
//        - engine/src/kernels/cuda/rdna_mmvq.cu
//        - engine/src/kernels/cuda/native_mmvq.cu
//        - engine/src/q4lite/q4_hc.cu
//        - engine/src/q4lite/q4_gemv.cu
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -I. -Iengine/src -Iengine/src/kernels/hip -Iengine/src/q4lite tests/test_swift_kernels_cu_wiring_s11p28.cpp -o /tmp/test_swift_cu_wiring
//   /tmp/test_swift_cu_wiring

#include "swift_w7_kq_gr_callsite_bridge_gfx1101.hpp"
#include "swift_w8_to_w11_unified_bridge_gfx1101.hpp"

#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace w7 = strata::kernels::swift_w7_kq_gr_bridge;
namespace w8_11 = strata::swift_bridge;
namespace w9_sgu = strata::kernels::swift_w9_split_gate_up_mmvq;
namespace w11_vc = strata::kernels::swift_w11_vec4_moe_combine;

std::string read_file_text(const char* path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        std::cerr << "ERROR: cannot open file: " << path << "\n";
        std::exit(1);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void require_contains(const std::string& content, const char* needle, const char* file) {
    if (content.find(needle) == std::string::npos) {
        std::cerr << "FAIL [" << file << "]: missing expected substring: " << needle << "\n";
        std::exit(1);
    }
}

void require_absent(const std::string& content, const char* needle, const char* file) {
    if (content.find(needle) != std::string::npos) {
        std::cerr << "FAIL [" << file << "]: found forbidden substring: " << needle << "\n";
        std::exit(1);
    }
}

uint16_t f32_to_bf16_trunc(float x) {
    return static_cast<uint16_t>(std::bit_cast<uint32_t>(x) >> 16u);
}

void test_w7_bridge_constants_and_bijection() {
    static_assert(w7::kScratchBytes == 0, "W7 scratch must be 0 B");
    static_assert(w7::kLdsBytes == 0, "W7 LDS must be 0 B");
    static_assert(w7::kWaveSize == 32, "gfx1101 requires Wave32");
    static_assert(w7::kInterleaveRows == 4, "4-row interleave required");
    static_assert(w7::kDefaultEnabled, "W7 wire must default ON");
    static_assert(w7::verify_4row_lane_bijection_constexpr(), "4-row lane bijection failed");

    for (int lane = 0; lane < w7::kWaveSize; ++lane) {
        const auto c = w7::decode_4row_lane(lane);
        assert(c.row_slot >= 0 && c.row_slot < 4);
        assert(c.sub_lane >= 0 && c.sub_lane < 8);
        assert(w7::encode_4row_lane(c.row_slot, c.sub_lane) == lane);
    }
    std::cout << "[PASS] W7 constants & 4-row Wave32 lane bijection\n";
}

void test_w7_eligibility_and_kill_switch() {
    unsetenv("STRATA_SWIFT_W7_KQ_GR_WIRE");
    w7::reset_swift_w7_kq_gr_wire_env_cache_for_test();

    assert(w7::swift_w7_kq_gr_wire_enabled());
    assert(w7::w7_kq_bridge_eligible(12, 2048, 256, 1));
    assert(w7::w7_kq_bridge_eligible(14, 2048, 248320, 1));
    assert(!w7::w7_kq_bridge_eligible(8, 2048, 256, 1));   // not Q4_K / Q6_K
    assert(!w7::w7_kq_bridge_eligible(12, 2000, 256, 1));  // not % 256
    assert(!w7::w7_kq_bridge_eligible(12, 2048, 256, 17)); // ncols > 16

    assert(w7::w7_gr_hc_bridge_eligible(2048, 4, 256, 1));
    assert(!w7::w7_gr_hc_bridge_eligible(2048, 2, 256, 1)); // hc_streams != 4
    assert(!w7::w7_gr_hc_bridge_eligible(2000, 4, 256, 1)); // not % 256

    setenv("STRATA_SWIFT_W7_KQ_GR_WIRE", "0", 1);
    w7::reset_swift_w7_kq_gr_wire_env_cache_for_test();
    assert(!w7::swift_w7_kq_gr_wire_enabled());
    assert(!w7::w7_kq_bridge_eligible(12, 2048, 256, 1));
    assert(!w7::w7_gr_hc_bridge_eligible(2048, 4, 256, 1));

    unsetenv("STRATA_SWIFT_W7_KQ_GR_WIRE");
    w7::reset_swift_w7_kq_gr_wire_env_cache_for_test();
    assert(w7::swift_w7_kq_gr_wire_enabled());
    std::cout << "[PASS] W7 eligibility predicates & emergency kill-switch\n";
}

void test_w7_primitives_and_parity() {
    // v_dot4_i32_iu8 primitive check
    const int32_t a = static_cast<int32_t>(0x01020304u);
    const int32_t b = static_cast<int32_t>(0x01FF0201u); // bytes: +1, +2, -1, +1
    // 4*1 + 3*2 + 2*(-1) + 1*1 = 4 + 6 - 2 + 1 = 9
    assert(w7::w7_sdot4_iu8(a, b, 5) == 14);

    // BF16x2 -> FP32x2 unpack check
    const uint16_t bf_lo = f32_to_bf16_trunc(1.5f);
    const uint16_t bf_hi = f32_to_bf16_trunc(-2.25f);
    const uint32_t packed = static_cast<uint32_t>(bf_lo) | (static_cast<uint32_t>(bf_hi) << 16u);
    assert(w7::w7_bf16_lo_to_f32(packed) == 1.5f);
    assert(w7::w7_bf16_hi_to_f32(packed) == -2.25f);

    // Q6_K 4-row host vs scalar reference parity
    constexpr int n_rows = 7;
    constexpr int n_sb = 2;
    std::vector<w7::BlockQ6K> wq6(static_cast<std::size_t>(n_rows * n_sb));
    std::vector<w7::BlockQ8_1> xq8(static_cast<std::size_t>(n_sb * w7::kSubblocksPerSuperblock));
    for (std::size_t i = 0; i < wq6.size(); ++i) {
        wq6[i].d = 0x3C00u; // 1.0 in FP16
        for (int k = 0; k < 128; ++k) wq6[i].ql[k] = static_cast<uint8_t>((i * 17 + k * 5) & 0xFFu);
        for (int k = 0; k < 64; ++k)  wq6[i].qh[k] = static_cast<uint8_t>((i * 31 + k * 3) & 0xFFu);
        for (int k = 0; k < 16; ++k)  wq6[i].scales[k] = static_cast<int8_t>((static_cast<int>(i + k) % 15) - 7);
    }
    for (std::size_t i = 0; i < xq8.size(); ++i) {
        xq8[i].d = 0x3400u; // 0.25 in FP16
        xq8[i].s = 0x0000u;
        for (int k = 0; k < 32; ++k) xq8[i].qs[k] = static_cast<int8_t>((static_cast<int>(i * 7 + k * 3) % 21) - 10);
    }
    std::vector<float> y_w7(n_rows, 0.0f);
    std::vector<float> y_ref(n_rows, 0.0f);
    w7::swift_w7_kq_q6k_4row_host(wq6.data(), xq8.data(), y_w7.data(), n_rows, n_sb);
    w7::swift_w7_kq_q6k_scalar_ref_host(wq6.data(), xq8.data(), y_ref.data(), n_rows, n_sb);
    for (int r = 0; r < n_rows; ++r) {
        assert(std::fabs(y_w7[r] - y_ref[r]) <= 1e-4f);
    }

    // gr_hc BF16 down-projection 4-row host vs scalar reference parity
    constexpr int dim = 256;
    std::vector<uint16_t> w_bf16(static_cast<std::size_t>(n_rows * dim));
    std::vector<float> x_fp32(dim);
    for (std::size_t i = 0; i < w_bf16.size(); ++i) {
        const float v = static_cast<float>((static_cast<int>(i % 29) - 14)) * 0.0625f;
        w_bf16[i] = f32_to_bf16_trunc(v);
    }
    for (int i = 0; i < dim; ++i) {
        x_fp32[i] = static_cast<float>((i % 13) - 6) * 0.125f;
    }
    std::vector<float> g_w7(n_rows, 0.0f);
    std::vector<float> g_ref(n_rows, 0.0f);
    w7::swift_w7_gr_hc_down_4row_host(w_bf16.data(), x_fp32.data(), g_w7.data(), n_rows, dim);
    w7::swift_w7_gr_hc_down_scalar_ref_host(w_bf16.data(), x_fp32.data(), g_ref.data(), n_rows, dim);
    for (int r = 0; r < n_rows; ++r) {
        assert(g_w7[r] == g_ref[r]);
    }
    std::cout << "[PASS] W7 primitives, Q6_K parity & gr_hc BF16 down parity\n";
}

void test_w8_to_w11_unified_bridge() {
    static_assert(w8_11::kW8ToW11ArmCount == 18u, "Expected 18 W8-W11 arms");
    static_assert(w8_11::kW8ToW11AllActiveMask == 0x3FFFFu, "Expected 0x3FFFF mask");
    static_assert(w9_sgu::kScratchBytes == 0u && w9_sgu::kLdsBytes == 0u, "W9 scratch/LDS must be 0 B");
    static_assert(w11_vc::kScratchBytes == 0u && w11_vc::kLdsBytes == 0u, "W11 scratch/LDS must be 0 B");

    const uint32_t mask = w8_11::w8_to_w11_active_mask();
    assert(mask == w8_11::kW8ToW11AllActiveMask);
    assert(w9_sgu::env_enabled());
    assert(w9_sgu::should_split_gate_up_mmvq_w9(2048, 1));
    assert(!w9_sgu::should_split_gate_up_mmvq_w9(8192, 1));
    assert(w11_vc::env_enabled());
    const std::string summary = w8_11::w8_to_w11_summary();
    assert(summary.find("active=18/18") != std::string::npos);
    std::cout << "[PASS] W8-W11 unified bridge (18/18 default-ON, W9 split gate/up, W11 vec4 combine)\n";
}

void test_cu_source_wiring_and_invariants() {
    struct CuSpec {
        const char* path;
        const char* w7_inc;
        const char* w8_inc;
        const char* call_a;
        const char* call_b;
    };
    const CuSpec specs[] = {
        {
            "engine/src/kernels/cuda/rdna_gr.cu",
            "swift_w7_kq_gr_callsite_bridge_gfx1101.hpp",
            "swift_w8_to_w11_unified_bridge_gfx1101.hpp",
            "w7_gr_hc_bridge_eligible",
            "kW11DeferredMoeHcQsa",
        },
        {
            "engine/src/kernels/cuda/rdna_mmvq.cu",
            "swift_w7_kq_gr_callsite_bridge_gfx1101.hpp",
            "swift_w8_to_w11_unified_bridge_gfx1101.hpp",
            "try_launch_swift_w7_kq_q4k_4row",
            "w7_kq_bridge_eligible",
        },
        {
            "engine/src/kernels/cuda/native_mmvq.cu",
            "swift_w7_kq_gr_callsite_bridge_gfx1101.hpp",
            "swift_w8_to_w11_unified_bridge_gfx1101.hpp",
            "w7_kq_bridge_eligible",
            "kW8Mul24KquantWmma",
        },
        {
            "engine/src/q4lite/q4_hc.cu",
            "swift_w7_kq_gr_callsite_bridge_gfx1101.hpp",
            "swift_w8_to_w11_unified_bridge_gfx1101.hpp",
            // The old eligibility queries were dead work and removed.
            // Verify the actual Wave32 HC launch and fused up/mix instead.
            "k_hc_nd_w32<<<",
            "k_hc_up_mix_r_w32<4><<<",
        },
        {
            "engine/src/q4lite/q4_gemv.cu",
            "swift_w7_kq_gr_callsite_bridge_gfx1101.hpp",
            "swift_w8_to_w11_unified_bridge_gfx1101.hpp",
            // Actual fused and fallback paths, not unused bridge results.
            "k_gemv2_swiglu_fwht128_s8<1, true><<<",
            "k_fwht128_tile<<<",
        },
    };

    for (const auto& s : specs) {
        const std::string src = read_file_text(s.path);
        require_contains(src, "__HIP_PLATFORM_AMD__", s.path);
        require_contains(src, "__gfx1101__", s.path);
        require_contains(src, s.w7_inc, s.path);
        require_contains(src, s.w8_inc, s.path);
        require_contains(src, s.call_a, s.path);
        require_contains(src, s.call_b, s.path);

        // Hard RX 7800 XT invariants
        require_absent(src, "v_dot4_i32_i8", s.path);
        require_absent(src, "static float* s_scratch", s.path);
        require_absent(src, "hipMalloc(", s.path);
    }
    std::cout << "[PASS] All 5 .cu files wired & invariant-clean (no v_dot4_i32_i8, no s_scratch, no hipMalloc)\n";
}

} // namespace

int main() {
    test_w7_bridge_constants_and_bijection();
    test_w7_eligibility_and_kill_switch();
    test_w7_primitives_and_parity();
    test_w8_to_w11_unified_bridge();
    test_cu_source_wiring_and_invariants();
    std::cout << "ALL TESTS PASSED (test_swift_kernels_cu_wiring_s11p28)\n";
    return 0;
}
