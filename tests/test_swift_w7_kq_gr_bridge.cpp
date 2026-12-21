// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_swift_w7_kq_gr_bridge.cpp
// Host unit test for swift_w7_kq_gr_callsite_bridge_gfx1101.hpp.
// Compiles cleanly with: g++ -std=c++20 -O2 -Wall -Wextra -Werror

#include "../engine/src/kernels/hip/swift_w7_kq_gr_callsite_bridge_gfx1101.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace w7 = strata::kernels::swift_w7_kq_gr_bridge;
namespace w5_kq = strata::kernels::swift_rdna3_asm_kq_vopd_w5;
namespace w5_gr = strata::kernels::swift_asm_gr_hc_vopd_w5;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

uint16_t f32_to_f16_simple(float f) {
    const uint32_t x = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (x >> 16u) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        return static_cast<uint16_t>(sign);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | (mant >> 13u));
}

uint16_t f32_to_bf16_trunc(float f) {
    return static_cast<uint16_t>(std::bit_cast<uint32_t>(f) >> 16u);
}

// Deterministic LCG PRNG for reproducible tests
uint32_t lcg_next(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

void test_invariants_and_constants() {
    check(w7::kScratchBytes == 0, "SCR must be 0 B");
    check(w7::kLdsBytes == 0, "LDS must be 0 B");
    check(w7::kWaveSize == 32, "Wave32 required");
    check(w7::kInterleaveRows == 4, "4-row interleave required");
    check(w7::kLanesPerRow == 8, "8 lanes per row required");
    check(w7::kDefaultEnabled, "Default-ON required");
}

void test_4row_lane_bijection() {
    std::array<int, w7::kWaveSize> hit{};
    hit.fill(0);
    bool all_ok = true;
    for (int lane = 0; lane < w7::kWaveSize; ++lane) {
        const w7::LaneCoord4Row c = w7::decode_4row_lane(lane);
        if (c.row_slot < 0 || c.row_slot >= w7::kInterleaveRows ||
            c.sub_lane < 0 || c.sub_lane >= w7::kLanesPerRow) {
            all_ok = false;
        }
        const int rt = w7::encode_4row_lane(c.row_slot, c.sub_lane);
        if (rt != lane) {
            all_ok = false;
        }
        ++hit[static_cast<std::size_t>(rt)];
    }
    for (int h : hit) {
        if (h != 1) {
            all_ok = false;
        }
    }
    check(all_ok, "4-row Wave32 lane bijection verified");
}

void test_env_kill_switch() {
    // Unset -> default ON
    unsetenv("STRATA_SWIFT_W7_KQ_GR_WIRE");
    unsetenv("STRATA_SWIFT_ASM_KQ_VOPD_W5");
    unsetenv("STRATA_SWIFT_ASM_GR_HC_VOPD_W5");
    w7::reset_swift_w7_kq_gr_wire_env_cache_for_test();
    w5_kq::reset_swift_rdna3_asm_kq_vopd_w5_env_cache_for_test();
    check(w7::swift_w7_kq_gr_wire_enabled(), "env unset defaults ON");
    check(w7::w7_kq_bridge_eligible(w7::kTypeQ4K, 2048, 256, 1), "Q4_K bridge eligible when ON");
    check(w7::w7_kq_bridge_eligible(w7::kTypeQ6K, 2048, 256, 1), "Q6_K bridge eligible when ON");
    check(!w7::w7_kq_bridge_eligible(99, 2048, 256, 1), "unknown type rejected");
    check(w7::w7_gr_hc_bridge_eligible(2048, 4, 256, 1), "gr_hc bridge eligible when ON");

    // "0" -> kill-switch disables
    setenv("STRATA_SWIFT_W7_KQ_GR_WIRE", "0", 1);
    w7::reset_swift_w7_kq_gr_wire_env_cache_for_test();
    check(!w7::swift_w7_kq_gr_wire_enabled(), "env=0 disables wire");
    check(!w7::w7_kq_bridge_eligible(w7::kTypeQ4K, 2048, 256, 1), "Q4_K bridge disabled when env=0");
    check(!w7::w7_gr_hc_bridge_eligible(2048, 4, 256, 1), "gr_hc bridge disabled when env=0");

    // "1" -> re-enables
    setenv("STRATA_SWIFT_W7_KQ_GR_WIRE", "1", 1);
    w7::reset_swift_w7_kq_gr_wire_env_cache_for_test();
    check(w7::swift_w7_kq_gr_wire_enabled(), "env=1 enables wire");
    check(w7::w7_kq_bridge_eligible(w7::kTypeQ4K, 2048, 256, 1), "Q4_K bridge re-enabled when env=1");
    check(w7::w7_gr_hc_bridge_eligible(2048, 4, 256, 1), "gr_hc bridge re-enabled when env=1");

    // Downstream Wave 5 kill-switch propagates
    setenv("STRATA_SWIFT_ASM_KQ_VOPD_W5", "0", 1);
    w5_kq::reset_swift_rdna3_asm_kq_vopd_w5_env_cache_for_test();
    check(!w7::w7_kq_bridge_eligible(w7::kTypeQ4K, 2048, 256, 1), "Wave 5 KQ kill-switch propagates");
    setenv("STRATA_SWIFT_ASM_GR_HC_VOPD_W5", "0", 1);
    check(!w7::w7_gr_hc_bridge_eligible(2048, 4, 256, 1), "Wave 5 GR_HC kill-switch propagates");

    // Restore clean environment
    unsetenv("STRATA_SWIFT_W7_KQ_GR_WIRE");
    unsetenv("STRATA_SWIFT_ASM_KQ_VOPD_W5");
    unsetenv("STRATA_SWIFT_ASM_GR_HC_VOPD_W5");
    w7::reset_swift_w7_kq_gr_wire_env_cache_for_test();
    w5_kq::reset_swift_rdna3_asm_kq_vopd_w5_env_cache_for_test();
}

void test_bf16_v_perm_unpack() {
    const float vals[] = {0.0f, -0.0f, 1.0f, -3.5f, 42.25f, -0.015625f};
    bool ok = true;
    for (std::size_t i = 0; i < 6; i += 2) {
        const uint16_t lo = f32_to_bf16_trunc(vals[i]);
        const uint16_t hi = f32_to_bf16_trunc(vals[i + 1]);
        const uint32_t pk = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
        const float got_lo = w7::w7_bf16_lo_to_f32(pk);
        const float got_hi = w7::w7_bf16_hi_to_f32(pk);
        const float exp_lo = std::bit_cast<float>(static_cast<uint32_t>(lo) << 16u);
        const float exp_hi = std::bit_cast<float>(static_cast<uint32_t>(hi) << 16u);
        if (std::bit_cast<uint32_t>(got_lo) != std::bit_cast<uint32_t>(exp_lo) ||
            std::bit_cast<uint32_t>(got_hi) != std::bit_cast<uint32_t>(exp_hi)) {
            ok = false;
        }
    }
    check(ok, "v_perm_b32 BF16x2->FP32x2 bit-exact unpack");
}

void test_q4k_4row_parity() {
    constexpr int n_rows = 13; // intentional non-multiple of 4
    constexpr int n_sb   = 4;
    uint32_t rng = 0x12345678u;

    std::vector<w7::BlockQ4K> w(static_cast<std::size_t>(n_rows * n_sb));
    std::vector<w7::BlockQ8_1> x(static_cast<std::size_t>(n_sb * w7::kSubblocksPerSuperblock));

    for (auto& blk : w) {
        blk.d    = f32_to_f16_simple(0.01f + 0.002f * static_cast<float>(lcg_next(rng) & 15u));
        blk.dmin = f32_to_f16_simple(0.005f + 0.001f * static_cast<float>(lcg_next(rng) & 7u));
        for (int i = 0; i < 12; ++i) {
            blk.scales[i] = static_cast<uint8_t>(lcg_next(rng) & 0xFFu);
        }
        for (int i = 0; i < 128; ++i) {
            blk.qs[i] = static_cast<uint8_t>(lcg_next(rng) & 0xFFu);
        }
    }
    for (auto& xb : x) {
        xb.d = f32_to_f16_simple(0.02f + 0.003f * static_cast<float>(lcg_next(rng) & 7u));
        int32_t sum_q = 0;
        for (int i = 0; i < 32; ++i) {
            const int8_t q = static_cast<int8_t>(static_cast<int>(lcg_next(rng) % 61u) - 30);
            xb.qs[i] = q;
            sum_q += q;
        }
        xb.s = f32_to_f16_simple(w7::w7_f16_to_f32(xb.d) * static_cast<float>(sum_q));
    }

    std::vector<float> y_w7(n_rows, 0.0f);
    std::vector<float> y_w5(n_rows, 0.0f);
    std::vector<float> y_ref(n_rows, 0.0f);

    w7::swift_w7_kq_q4k_4row_host(w.data(), x.data(), y_w7.data(), n_rows, n_sb);
    w5_kq::swift_kq_vopd_asm_w5_host(w.data(), x.data(), y_w5.data(), n_rows, n_sb);
    w5_kq::swift_kq_scalar_ref_host(w.data(), x.data(), y_ref.data(), n_rows, n_sb);

    float max_err_ref = 0.0f;
    float max_err_w5  = 0.0f;
    for (int r = 0; r < n_rows; ++r) {
        max_err_ref = std::max(max_err_ref, std::fabs(y_w7[r] - y_ref[r]));
        max_err_w5  = std::max(max_err_w5, std::fabs(y_w7[r] - y_w5[r]));
    }
    std::printf("Q4_K 4-row parity: max_err_vs_ref=%.8e max_err_vs_w5=%.8e\n",
                static_cast<double>(max_err_ref), static_cast<double>(max_err_w5));
    check(max_err_ref <= 1e-5f, "Q4_K 4-row vs scalar ref <= 1e-5");
    check(max_err_w5 <= 1e-5f, "Q4_K 4-row vs Wave 5 VOPD <= 1e-5");
}

void test_q6k_4row_parity() {
    constexpr int n_rows = 11; // intentional non-multiple of 4
    constexpr int n_sb   = 3;
    uint32_t rng = 0x89ABCDEFu;

    std::vector<w7::BlockQ6K> w(static_cast<std::size_t>(n_rows * n_sb));
    std::vector<w7::BlockQ8_1> x(static_cast<std::size_t>(n_sb * w7::kSubblocksPerSuperblock));

    for (auto& blk : w) {
        blk.d = f32_to_f16_simple(0.01f + 0.002f * static_cast<float>(lcg_next(rng) & 7u));
        for (int i = 0; i < 128; ++i) {
            blk.ql[i] = static_cast<uint8_t>(lcg_next(rng) & 0xFFu);
        }
        for (int i = 0; i < 64; ++i) {
            blk.qh[i] = static_cast<uint8_t>(lcg_next(rng) & 0xFFu);
        }
        for (int i = 0; i < 16; ++i) {
            blk.scales[i] = static_cast<int8_t>(static_cast<int>(lcg_next(rng) % 25u) - 12);
        }
    }
    for (auto& xb : x) {
        xb.d = f32_to_f16_simple(0.015f + 0.002f * static_cast<float>(lcg_next(rng) & 7u));
        int32_t sum_q = 0;
        for (int i = 0; i < 32; ++i) {
            const int8_t q = static_cast<int8_t>(static_cast<int>(lcg_next(rng) % 51u) - 25);
            xb.qs[i] = q;
            sum_q += q;
        }
        xb.s = f32_to_f16_simple(w7::w7_f16_to_f32(xb.d) * static_cast<float>(sum_q));
    }

    std::vector<float> y_w7(n_rows, 0.0f);
    std::vector<float> y_ref(n_rows, 0.0f);

    w7::swift_w7_kq_q6k_4row_host(w.data(), x.data(), y_w7.data(), n_rows, n_sb);
    w7::swift_w7_kq_q6k_scalar_ref_host(w.data(), x.data(), y_ref.data(), n_rows, n_sb);

    float max_err = 0.0f;
    for (int r = 0; r < n_rows; ++r) {
        max_err = std::max(max_err, std::fabs(y_w7[r] - y_ref[r]));
    }
    std::printf("Q6_K 4-row parity: max_err_vs_ref=%.8e\n", static_cast<double>(max_err));
    check(max_err <= 1e-5f, "Q6_K 4-row vs scalar ref <= 1e-5");
}

void test_gr_hc_down_4row_parity() {
    constexpr int n_rows = 15; // intentional non-multiple of 4
    constexpr int dim    = 256;
    uint32_t rng = 0xCAFEBABEu;

    std::vector<uint16_t> w(static_cast<std::size_t>(n_rows * dim));
    std::vector<float> x(static_cast<std::size_t>(dim));
    for (auto& v : w) {
        const float f = (static_cast<float>(lcg_next(rng) % 2001u) - 1000.0f) * 0.001f;
        v = f32_to_bf16_trunc(f);
    }
    for (auto& v : x) {
        v = (static_cast<float>(lcg_next(rng) % 2001u) - 1000.0f) * 0.001f;
    }

    std::vector<float> y_w7(n_rows, 0.0f);
    std::vector<float> y_ref(n_rows, 0.0f);

    w7::swift_w7_gr_hc_down_4row_host(w.data(), x.data(), y_w7.data(), n_rows, dim);
    w7::swift_w7_gr_hc_down_scalar_ref_host(w.data(), x.data(), y_ref.data(), n_rows, dim);

    float max_err = 0.0f;
    for (int r = 0; r < n_rows; ++r) {
        max_err = std::max(max_err, std::fabs(y_w7[r] - y_ref[r]));
    }
    std::printf("gr_hc down 4-row parity: max_err_vs_ref=%.8e\n", static_cast<double>(max_err));
    check(max_err <= 1e-5f, "gr_hc down 4-row vs scalar ref <= 1e-5");

    // Also verify Wave 5 4-stream HC mix bridge executes cleanly
    constexpr std::size_t hc_dim = 64;
    std::vector<float> res(4 * hc_dim, 0.5f);
    std::vector<float> br(4 * hc_dim, 0.25f);
    std::vector<float> gates{0.1f, 0.2f, 0.3f, 0.4f};
    std::vector<float> gamma(hc_dim, 1.0f);
    std::vector<float> out(4 * hc_dim, 0.0f);
    w5_gr::swift_gr_hc_4stream_vopd_w5_host(
        res.data(), br.data(), gates.data(), gamma.data(), out.data(), hc_dim);
    bool finite_ok = true;
    for (float v : out) {
        if (!std::isfinite(v)) {
            finite_ok = false;
        }
    }
    check(finite_ok, "Wave 5 gr_hc 4-stream host bridge finite outputs");
}

}  // namespace

int main() {
    test_invariants_and_constants();
    test_4row_lane_bijection();
    test_env_kill_switch();
    test_bf16_v_perm_unpack();
    test_q4k_4row_parity();
    test_q6k_4row_parity();
    test_gr_hc_down_4row_parity();

    std::printf("test_swift_w7_kq_gr_bridge: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
