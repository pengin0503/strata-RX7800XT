// SPDX-FileCopyrightText: 2026 strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT AND Apache-2.0
//
// Host C++20 verification test for Track 5 real .cu wiring:
//   - engine/src/q4lite/q4_attn.cu
//   - engine/src/kernels/cuda/native_flash_attn.cu
//   - engine/src/kernels/hip/hip_unsloth_dp4a.cu
//   - engine/src/kernels/hip/gfx1101_cuh_kv_k5v4_dp4a_bridge.hpp

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "gfx1101_cuh_kv_k5v4_dp4a_bridge.hpp"

namespace bridge = strata::kernels::gfx1101_bridge_b;
namespace fd = strata::kernels::gfx1101_bridge_b::flash_k5v4;

static std::string read_file(const char* path) {
    std::ifstream in(path, std::ios::binary);
    assert(in.is_open() && "failed to open source file");
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

static std::size_t count_occurrences(const std::string& haystack, const std::string& needle) {
    std::size_t count = 0;
    std::size_t pos = 0;
    while ((pos = haystack.find(needle, pos)) != std::string::npos) {
        ++count;
        pos += needle.size();
    }
    return count;
}

static void assert_no_forbidden_invariants(const std::string& src, const char* name) {
    const std::string forbidden_dot4 = std::string("v_dot4_i32_") + "i8";
    if (src.find(forbidden_dot4) != std::string::npos) {
        std::fprintf(stderr, "FAIL: forbidden opcode in %s\n", name);
        assert(false);
    }
    if (src.find("static float* s_scratch") != std::string::npos) {
        std::fprintf(stderr, "FAIL: static float* s_scratch found in %s\n", name);
        assert(false);
    }
    if (src.find("hipMalloc(") != std::string::npos) {
        std::fprintf(stderr, "FAIL: hipMalloc found in %s\n", name);
        assert(false);
    }
}

static void test_host_bridge_execution() {
    constexpr auto c = bridge::get_contract();
    static_assert(c.wave_size == 32);
    static_assert(c.scratch_bytes == 0u);
    static_assert(c.kv_fp8 == 0);
    static_assert(c.hc_q8 == 0);
    static_assert(c.sink_tokens == 16);
    static_assert(c.use_iu8_dot4_only);
    static_assert(c.fused_t7_lds_bytes == 0u);
    static_assert(c.flash_k5v4_hd256_w4_lds_bytes <= fd::kMaxLdsBytes);
    static_assert(fd::flash_decode_persistent_scratch_bytes() == 0u);

    // Signed * unsigned RDNA3 v_dot4_i32_iu8 reference check
    const uint32_t a_i8 =
        static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(2))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(-3))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(4))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(-5))) << 24);
    const uint32_t b_u8 = 10u | (20u << 8) | (30u << 16) | (40u << 24);
    // 2*10 + (-3)*20 + 4*30 + (-5)*40 + 11 = 20 - 60 + 120 - 200 + 11 = -109
    assert(bridge::dot4_i32_iu8_ref(a_i8, b_u8, 11) == -109);

    // Flash-decode k5v4 host parity (1 split vs 4 splits, Sink-16)
    fd::FlashDecodeConfig cfg{};
    cfg.n_q_heads = 16;
    cfg.n_kv_heads = 1;
    cfg.head_dim = 256;
    cfg.seq_len = 24;
    cfg.kv_sink_tokens = 16;

    std::vector<float> q(static_cast<std::size_t>(cfg.n_q_heads * cfg.head_dim), 0.0f);
    std::vector<float> k(static_cast<std::size_t>(cfg.seq_len * cfg.n_kv_heads * cfg.head_dim), 0.0f);
    std::vector<float> v(static_cast<std::size_t>(cfg.seq_len * cfg.n_kv_heads * cfg.head_dim), 0.0f);
    for (std::size_t i = 0; i < q.size(); ++i) q[i] = 0.2f * std::sin(0.09f * static_cast<float>(i + 1));
    for (std::size_t i = 0; i < k.size(); ++i) {
        k[i] = 0.25f * std::cos(0.06f * static_cast<float>(i + 2));
        v[i] = 0.15f * std::sin(0.07f * static_cast<float>(i + 3));
    }

    const fd::HostK5v4Cache cache =
        fd::build_k5v4_cache_host(k.data(), v.data(), cfg.seq_len, cfg.n_kv_heads, cfg.head_dim, cfg.kv_sink_tokens);

    std::vector<float> out_s1(q.size(), 0.0f);
    std::vector<float> out_s4(q.size(), 0.0f);
    cfg.n_splits = 1;
    fd::k5v4_flash_decode_host(cache, q.data(), cfg, out_s1.data());
    cfg.n_splits = 4;
    fd::k5v4_flash_decode_host(cache, q.data(), cfg, out_s4.data());

    float max_diff = 0.0f;
    for (std::size_t i = 0; i < q.size(); ++i) {
        assert(std::isfinite(out_s1[i]) && std::isfinite(out_s4[i]));
        max_diff = std::max(max_diff, std::fabs(out_s1[i] - out_s4[i]));
    }
    assert(max_diff < 1e-5f);
}

static void test_cu_source_wiring() {
    // 1. engine/src/q4lite/q4_attn.cu
    {
        const std::string src = read_file("engine/src/q4lite/q4_attn.cu");
        assert_no_forbidden_invariants(src, "q4_attn.cu");
        assert(src.find("#if defined(__HIP_PLATFORM_AMD__)") != std::string::npos);
        assert(src.find("../kernels/hip/gfx1101_cuh_kv_k5v4_dp4a_bridge.hpp") != std::string::npos);
        assert(src.find("inline int kv_sink_env_tokens()") != std::string::npos);
        assert(src.find("env_default_on(\"STRATA_KV_FP8\")") != std::string::npos);
        // 1 definition; the two dead callsites were removed in a later wave.
        assert(count_occurrences(src, "k5v4_flash_decode_sink_eligible(") == 1u);
    }

    // 2. engine/src/kernels/cuda/native_flash_attn.cu
    {
        const std::string src = read_file("engine/src/kernels/cuda/native_flash_attn.cu");
        assert_no_forbidden_invariants(src, "native_flash_attn.cu");
        assert(src.find("#if defined(__HIP_PLATFORM_AMD__)") != std::string::npos);
        assert(src.find("../hip/gfx1101_cuh_kv_k5v4_dp4a_bridge.hpp") != std::string::npos);
        assert(src.find("k5v4_bridge_eligible") != std::string::npos);
        assert(src.find("flash_decode_persistent_scratch_bytes()") != std::string::npos);
    }

    // 3. engine/src/kernels/hip/hip_unsloth_dp4a.cu
    {
        const std::string src = read_file("engine/src/kernels/hip/hip_unsloth_dp4a.cu");
        assert_no_forbidden_invariants(src, "hip_unsloth_dp4a.cu");
        assert(src.find("#if defined(__HIP_PLATFORM_AMD__)") != std::string::npos);
        assert(src.find("\"gfx1101_cuh_kv_k5v4_dp4a_bridge.hpp\"") != std::string::npos);
        assert(src.find("kDp4aBridgeIu8Only") != std::string::npos);
        assert(src.find("hip_dp4a_bridge_iu8_ref") != std::string::npos);
        assert(src.find("dot4_i32_iu8_ref") != std::string::npos);
        assert(src.find("v_dot4_i32_iu8") != std::string::npos);
    }
}

int main() {
    test_host_bridge_execution();
    test_cu_source_wiring();
    std::printf("PASS: test_cuh_kv_dp4a_cu_wiring_s11p28\n");
    return 0;
}
