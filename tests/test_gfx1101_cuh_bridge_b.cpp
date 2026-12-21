// SPDX-FileCopyrightText: 2026 strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT AND Apache-2.0
//
// Host C++20 unit test for Track 4 wired bridge:
//   engine/src/kernels/hip/gfx1101_cuh_kv_k5v4_dp4a_bridge.hpp

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../engine/src/kernels/hip/gfx1101_cuh_kv_k5v4_dp4a_bridge.hpp"

namespace bridge = strata::kernels::gfx1101_bridge_b;
namespace t7 = strata::kernels::gfx1101_bridge_b::fused_t7;
namespace fd = strata::kernels::gfx1101_bridge_b::flash_k5v4;

static bool approx_eq(float a, float b, float tol) {
    return std::fabs(a - b) <= tol;
}

static void test_contract_invariants() {
    constexpr auto c = bridge::get_contract();
    static_assert(!bridge::kIsHipccBuild, "Host test expects non-HIPCC path");
    static_assert(c.wave_size == 32);
    static_assert(c.scratch_bytes == 0u);
    static_assert(c.fused_t7_lds_bytes == 0u);
    static_assert(c.flash_k5v4_hd256_w4_lds_bytes == 4u * (256u + 2u) * sizeof(float));
    static_assert(c.flash_k5v4_hd256_w4_lds_bytes <= fd::kMaxLdsBytes);
    static_assert(c.sink_tokens == 16);
    static_assert(c.kv_fp8 == 0);
    static_assert(c.hc_q8 == 0);
    static_assert(c.use_iu8_dot4_only);

    assert(t7::is_sink_pos(0));
    assert(t7::is_sink_pos(15));
    assert(!t7::is_sink_pos(16));
    assert(!t7::is_sink_pos(-1));
}

static void test_fused_t7_parity() {
    float k_in[t7::kHeadDim], v_in[t7::kHeadDim];
    float k_nw[t7::kHeadDim], v_nw[t7::kHeadDim];
    for (int d = 0; d < t7::kHeadDim; ++d) {
        k_in[d] = std::sin(0.13f * static_cast<float>(d + 1));
        v_in[d] = std::cos(0.17f * static_cast<float>(d + 2));
        k_nw[d] = 0.8f + 0.01f * static_cast<float>(d % 17);
        v_nw[d] = 0.9f + 0.01f * static_cast<float>(d % 13);
    }

    t7::KvLayout layout{};
    layout.n_layers = 1;
    layout.n_kv_heads = 2;
    layout.max_pos = 32;
    layout.head_dim = t7::kHeadDim;
    layout.n_sink = 16;

    const std::size_t sink_elems =
        static_cast<std::size_t>(layout.n_layers * layout.n_kv_heads * layout.n_sink * layout.head_dim);
    const std::size_t rows =
        static_cast<std::size_t>(layout.n_layers * layout.n_kv_heads * layout.max_pos);

    std::vector<uint16_t> k_sink_a(sink_elems, 0), v_sink_a(sink_elems, 0);
    std::vector<uint16_t> k_sink_b(sink_elems, 0), v_sink_b(sink_elems, 0);
    std::vector<uint8_t> k_k5_a(rows * t7::kK5v4KRowBytes, 0), v_k4_a(rows * t7::kK5v4VRowBytes, 0);
    std::vector<uint8_t> k_k5_b(rows * t7::kK5v4KRowBytes, 0), v_k4_b(rows * t7::kK5v4VRowBytes, 0);
    std::vector<int8_t> k_q8_a(rows * t7::kHeadDim, 0), k_q8_b(rows * t7::kHeadDim, 0);
    std::vector<uint16_t> k_s8_a(rows * t7::kK8v4KGroups, 0), k_s8_b(rows * t7::kK8v4KGroups, 0);
    std::vector<uint8_t> v_q4_a(rows * t7::kHalfDim, 0), v_q4_b(rows * t7::kHalfDim, 0);
    std::vector<uint16_t> v_s4_a(rows * t7::kK8v4VGroups, 0), v_s4_b(rows * t7::kK8v4VGroups, 0);

    t7::KvBufferSet out_a{k_sink_a.data(), v_sink_a.data(), k_k5_a.data(), v_k4_a.data(),
                          k_q8_a.data(), k_s8_a.data(), v_q4_a.data(), v_s4_a.data()};
    t7::KvBufferSet out_b{k_sink_b.data(), v_sink_b.data(), k_k5_b.data(), v_k4_b.data(),
                          k_q8_b.data(), k_s8_b.data(), v_q4_b.data(), v_s4_b.data()};

    // Sink-16 BF16 bypass
    t7::unfused_4stage_qknorm_rope_hadamard_kv_host(
        k_in, v_in, k_nw, v_nw, 1e-5f, 10000.0f,
        t7::RopeMode::NeoxHalfSplit, t7::KvQuantMode::K5V4, layout, 0, 1, 5, out_a);
    t7::fused_single_pass_qknorm_rope_hadamard_kv_host(
        k_in, v_in, k_nw, v_nw, 1e-5f, 10000.0f,
        t7::RopeMode::NeoxHalfSplit, t7::KvQuantMode::K5V4, layout, 0, 1, 5, out_b);
    assert(k_sink_a == k_sink_b);
    assert(v_sink_a == v_sink_b);

    // K5V4 quantized path (NeoxHalfSplit + Interleaved)
    t7::unfused_4stage_qknorm_rope_hadamard_kv_host(
        k_in, v_in, k_nw, v_nw, 1e-5f, 10000.0f,
        t7::RopeMode::NeoxHalfSplit, t7::KvQuantMode::K5V4, layout, 0, 0, 20, out_a);
    t7::fused_single_pass_qknorm_rope_hadamard_kv_host(
        k_in, v_in, k_nw, v_nw, 1e-5f, 10000.0f,
        t7::RopeMode::NeoxHalfSplit, t7::KvQuantMode::K5V4, layout, 0, 0, 20, out_b);
    assert(k_k5_a == k_k5_b);
    assert(v_k4_a == v_k4_b);

    t7::unfused_4stage_qknorm_rope_hadamard_kv_host(
        k_in, v_in, k_nw, v_nw, 1e-5f, 10000.0f,
        t7::RopeMode::Interleaved, t7::KvQuantMode::K5V4, layout, 0, 1, 21, out_a);
    t7::fused_single_pass_qknorm_rope_hadamard_kv_host(
        k_in, v_in, k_nw, v_nw, 1e-5f, 10000.0f,
        t7::RopeMode::Interleaved, t7::KvQuantMode::K5V4, layout, 0, 1, 21, out_b);
    assert(k_k5_a == k_k5_b);
    assert(v_k4_a == v_k4_b);

    // K8V4 quantized path
    t7::unfused_4stage_qknorm_rope_hadamard_kv_host(
        k_in, v_in, k_nw, v_nw, 1e-5f, 10000.0f,
        t7::RopeMode::NeoxHalfSplit, t7::KvQuantMode::K8V4, layout, 0, 1, 25, out_a);
    t7::fused_single_pass_qknorm_rope_hadamard_kv_host(
        k_in, v_in, k_nw, v_nw, 1e-5f, 10000.0f,
        t7::RopeMode::NeoxHalfSplit, t7::KvQuantMode::K8V4, layout, 0, 1, 25, out_b);
    assert(k_q8_a == k_q8_b);
    assert(k_s8_a == k_s8_b);
    assert(v_q4_a == v_q4_b);
    assert(v_s4_a == v_s4_b);

    // Round-trip sanity on k5v4 dequant
    float k_dec[t7::kHeadDim];
    const int64_t row20 = t7::kv_row_index(0, 0, 20, layout.n_kv_heads, layout.max_pos);
    t7::host_dequant_k5v4_row(k_k5_b.data() + row20 * t7::kK5v4KRowBytes, false, k_dec);
    float max_abs = 0.0f;
    for (int d = 0; d < t7::kHeadDim; ++d) {
        assert(std::isfinite(k_dec[d]));
        max_abs = std::max(max_abs, std::fabs(k_dec[d]));
    }
    assert(max_abs > 0.01f);
}

static void test_flash_k5v4_parity() {
    // Split-KV partition coverage check
    constexpr int64_t kSeq = 37;
    constexpr int kSplits = 4;
    int64_t cursor = 0;
    for (int s = 0; s < kSplits; ++s) {
        int64_t b = 0, e = 0;
        fd::split_kv_range(kSeq, kSplits, s, b, e);
        assert(b == cursor);
        assert(e >= b);
        cursor = e;
    }
    assert(cursor == kSeq);

    fd::FlashDecodeConfig cfg{};
    cfg.n_q_heads = 16;
    cfg.n_kv_heads = 1;
    cfg.head_dim = 256;
    cfg.seq_len = kSeq;
    cfg.n_splits = 1;
    cfg.kv_sink_tokens = 16;

    std::vector<float> q(static_cast<std::size_t>(cfg.n_q_heads * cfg.head_dim), 0.0f);
    std::vector<float> k(static_cast<std::size_t>(cfg.seq_len * cfg.n_kv_heads * cfg.head_dim), 0.0f);
    std::vector<float> v(static_cast<std::size_t>(cfg.seq_len * cfg.n_kv_heads * cfg.head_dim), 0.0f);

    for (std::size_t i = 0; i < q.size(); ++i) {
        q[i] = 0.25f * std::sin(0.07f * static_cast<float>(i + 3));
    }
    for (std::size_t i = 0; i < k.size(); ++i) {
        k[i] = 0.30f * std::cos(0.05f * static_cast<float>(i + 1));
        v[i] = 0.20f * std::sin(0.11f * static_cast<float>(i + 5));
    }

    const fd::HostK5v4Cache cache =
        fd::build_k5v4_cache_host(k.data(), v.data(), cfg.seq_len, cfg.n_kv_heads, cfg.head_dim, cfg.kv_sink_tokens);

    std::vector<float> out_s1(q.size(), 0.0f);
    std::vector<float> out_s4(q.size(), 0.0f);
    std::vector<float> out_ref(q.size(), 0.0f);

    cfg.n_splits = 1;
    fd::k5v4_flash_decode_host(cache, q.data(), cfg, out_s1.data());

    cfg.n_splits = 4;
    fd::k5v4_flash_decode_host(cache, q.data(), cfg, out_s4.data());

    fd::naive_fp32_attention_host(q.data(), k.data(), v.data(), cfg, out_ref.data());

    // 1-split vs 4-split LSE combine parity must be tight
    float max_split_diff = 0.0f;
    float max_ref_diff = 0.0f;
    for (std::size_t i = 0; i < q.size(); ++i) {
        assert(std::isfinite(out_s1[i]));
        assert(std::isfinite(out_s4[i]));
        max_split_diff = std::max(max_split_diff, std::fabs(out_s1[i] - out_s4[i]));
        max_ref_diff = std::max(max_ref_diff, std::fabs(out_s4[i] - out_ref[i]));
    }
    assert(approx_eq(max_split_diff, 0.0f, 1e-5f));
    assert(max_ref_diff < 0.05f);
}

static void test_dp4a_compat_contract() {
    auto pack_i8 = [](int8_t b0, int8_t b1, int8_t b2, int8_t b3) -> int32_t {
        return static_cast<int32_t>(
            static_cast<uint32_t>(static_cast<uint8_t>(b0)) |
            (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8) |
            (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16) |
            (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24));
    };

    const int32_t a = pack_i8(1, -2, 3, -4);
    const int32_t b = pack_i8(-5, 6, -7, 8);
    // 1*(-5) + (-2)*6 + 3*(-7) + (-4)*8 + 10 = -5 -12 -21 -32 + 10 = -60
    static_assert(bridge::dp4a_i8_compat(
                      static_cast<int32_t>(0xFC03FE01u),
                      static_cast<int32_t>(0x08F906FBu),
                      10) == -60);
    assert(bridge::dp4a_i8_compat(a, b, 10) == -60);

    // dot4_i32_iu8_ref: signed int8 * unsigned uint8
    const uint32_t bu =
        static_cast<uint32_t>(200u) | (static_cast<uint32_t>(10u) << 8) |
        (static_cast<uint32_t>(5u) << 16) | (static_cast<uint32_t>(255u) << 24);
    // 1*200 + (-2)*10 + 3*5 + (-4)*255 + 7 = 200 - 20 + 15 - 1020 + 7 = -818
    assert(bridge::dot4_i32_iu8_ref(static_cast<uint32_t>(a), bu, 7) == -818);
}

int main() {
    test_contract_invariants();
    test_fused_t7_parity();
    test_flash_k5v4_parity();
    test_dp4a_compat_contract();
    std::printf("PASS: test_gfx1101_cuh_bridge_b\n");
    return 0;
}
