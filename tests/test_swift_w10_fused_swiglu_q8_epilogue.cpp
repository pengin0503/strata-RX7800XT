// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_swift_w10_fused_swiglu_q8_epilogue.cpp
// Unit tests for Track 4 (Wave 10 / Session 11 Part 24):
//   swift_w10_fused_swiglu_q8_epilogue_gfx1101.hpp

#include "../engine/src/kernels/hip/swift_w10_fused_swiglu_q8_epilogue_gfx1101.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace w10 = strata::kernels::swift_w10_fused_swiglu_q8;

static int g_passed = 0;
static int g_failed = 0;

static void check(bool cond, const char* name) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "[FAIL] %s\n", name);
    }
}

// Independent 2-pass reference: Pass 1 (SwiGLU -> FP16 HBM buffer),
// Pass 2 (FP16 HBM buffer -> Q8_0 blocks).
static std::vector<w10::BlockQ8_0> ref_two_pass_swiglu_fp16_q8_0(
    const float* gate,
    const float* up,
    std::size_t  M,
    std::size_t  N) {
    const std::size_t total_elems = M * N;
    const std::size_t total_blocks = M * (N / 32u);
    std::vector<std::uint16_t> fp16_buf(total_elems, 0u);
    std::vector<w10::BlockQ8_0> out(total_blocks);

    // Pass 1: SwiGLU -> FP16 intermediate
    for (std::size_t i = 0u; i < total_elems; ++i) {
        const float g = std::isfinite(gate[i]) ? gate[i] : 0.0f;
        const float u = std::isfinite(up[i]) ? up[i] : 0.0f;
        const float silu_g = g / (1.0f + std::exp(-g));
        fp16_buf[i] = w10::fp32_to_fp16_rne_safe(silu_g * u);
    }

    // Pass 2: FP16 intermediate -> Q8_0
    for (std::size_t b = 0u; b < total_blocks; ++b) {
        const std::size_t base = b * 32u;
        float vals[32];
        float amax = 0.0f;
        for (std::size_t i = 0u; i < 32u; ++i) {
            vals[i] = w10::fp16_to_fp32_safe(fp16_buf[base + i]);
            amax = std::max(amax, std::fabs(vals[i]));
        }
        if (amax == 0.0f) {
            out[b].d_bits = 0u;
            std::memset(out[b].qs, 0, sizeof(out[b].qs));
        } else {
            const float d = amax / 127.0f;
            const float inv_d = 127.0f * (1.0f / amax);
            out[b].d_bits = w10::fp32_to_fp16_rne_safe(d);
            for (std::size_t i = 0u; i < 32u; ++i) {
                const float qf = std::isfinite(vals[i] * inv_d) ? (vals[i] * inv_d) : 0.0f;
                const long qi = std::lrintf(qf);
                out[b].qs[i] = static_cast<std::int8_t>(std::clamp(qi, -127L, 127L));
            }
        }
    }
    return out;
}

static void test_constants_and_layout() {
    static_assert(sizeof(w10::BlockQ8_0) == 34u, "BlockQ8_0 must be 34 B");
    static_assert(w10::kWaveSize == 32, "Wave32 required");
    static_assert(w10::kLdsBytes == 0u, "0 B LDS required");
    static_assert(w10::kScratchBytes == 0u, "0 B scratch required");
    check(w10::kGfx1101Cus == 60, "const: gfx1101 60 CUs");
    check(w10::kQ8BlockSize == 32u, "const: Q8_0 block size 32");
    check(w10::kQ8_0BlockBytes == 34u, "const: Q8_0 block bytes 34");

    const std::uint32_t packed = w10::rdna3_pack_i8x4(-127, -1, 0, 127);
    std::int8_t unpacked[4]{};
    std::memcpy(unpacked, &packed, 4u);
    check(unpacked[0] == -127 && unpacked[1] == -1 &&
          unpacked[2] == 0 && unpacked[3] == 127,
          "pack_i8x4: exact signed byte order");
}

static void test_parity_across_ffn_widths() {
    unsetenv("STRATA_SWIFT_W10_FUSED_SWIGLU_Q8");
    std::mt19937 rng(20261221u);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);

    struct Shape {
        std::size_t M;
        std::size_t N;
        const char* label;
    };
    const Shape shapes[] = {
        {1u,   512u, "M=1 N=512"},
        {4u,   512u, "M=4 N=512"},
        {1u,  2048u, "M=1 N=2048"},
        {4u,  2048u, "M=4 N=2048"},
        {1u, 19968u, "M=1 N=19968"},
        {2u, 19968u, "M=2 N=19968"},
    };

    std::size_t total_blocks_checked = 0u;
    std::size_t total_bytes_mismatched = 0u;

    for (const auto& s : shapes) {
        const std::size_t n_elems = s.M * s.N;
        const std::size_t n_blocks = s.M * (s.N / 32u);
        std::vector<float> gate(n_elems);
        std::vector<float> up(n_elems);
        for (std::size_t i = 0u; i < n_elems; ++i) {
            gate[i] = dist(rng);
            up[i] = dist(rng);
        }

        const auto ref = ref_two_pass_swiglu_fp16_q8_0(gate.data(), up.data(), s.M, s.N);
        std::vector<w10::BlockQ8_0> got(n_blocks);
        const auto stats = w10::swift_fused_swiglu_q8_epilogue_w10(
            gate.data(), up.data(), got.data(), s.M, s.N);

        const int cmp = std::memcmp(ref.data(), got.data(), n_blocks * sizeof(w10::BlockQ8_0));
        if (cmp != 0) {
            const auto* rb = reinterpret_cast<const std::uint8_t*>(ref.data());
            const auto* gb = reinterpret_cast<const std::uint8_t*>(got.data());
            for (std::size_t i = 0u; i < n_blocks * sizeof(w10::BlockQ8_0); ++i) {
                if (rb[i] != gb[i]) ++total_bytes_mismatched;
            }
        }
        total_blocks_checked += n_blocks;

        const std::size_t expected_saved = 2u * s.M * s.N * 2u;
        const std::size_t expected_q8    = n_blocks * 34u;
        check(cmp == 0, s.label);
        check(stats.used_fused_fast_path, "stats: fused fast path active");
        check(stats.valid(), "stats: HBM accounting valid");
        check(stats.fp16_roundtrip_bytes_saved == expected_saved, "stats: exact FP16 round-trip saved");
        check(stats.fused_hbm_bytes == expected_q8, "stats: exact Q8_0 HBM bytes written");
        check(stats.baseline_hbm_bytes == expected_saved + expected_q8, "stats: baseline HBM bytes");
        check(stats.launches_saved_per_layer == 1, "stats: 1 kernel launch saved");
        check(stats.lds_bytes == 0u && stats.scratch_bytes == 0u, "stats: 0 B LDS & SCR");

        std::printf(
            "  [SHAPE] %-12s blocks=%4zu  saved_fp16_rt=%6zu B  q8_out=%6zu B  ratio=%.3fx\n",
            s.label, n_blocks, stats.fp16_roundtrip_bytes_saved,
            stats.fused_hbm_bytes, static_cast<double>(stats.traffic_reduction_ratio()));
    }

    check(total_bytes_mismatched == 0u, "parity: 0 byte mismatches across all shapes");
    std::printf("  [PARITY] total_blocks=%zu  byte_mismatches=%zu\n",
                total_blocks_checked, total_bytes_mismatched);
}

static void test_zero_vector_and_nonfinite_safety() {
    unsetenv("STRATA_SWIFT_W10_FUSED_SWIGLU_Q8");
    constexpr std::size_t M = 1u;
    constexpr std::size_t N = 512u;
    constexpr std::size_t n_blocks = N / 32u;

    std::vector<float> gate(N, 0.0f);
    std::vector<float> up(N, 0.0f);
    std::vector<w10::BlockQ8_0> out(n_blocks);

    // Case 1: all zeros
    const auto s1 = w10::swift_fused_swiglu_q8_epilogue_w10(gate.data(), up.data(), out.data(), M, N);
    bool all_zero_ok = s1.used_fused_fast_path;
    for (std::size_t b = 0u; b < n_blocks; ++b) {
        if (out[b].d_bits != 0u) all_zero_ok = false;
        for (std::size_t i = 0u; i < 32u; ++i) {
            if (out[b].qs[i] != 0) all_zero_ok = false;
        }
    }
    check(all_zero_ok, "zero-vector: all-zero gate & up -> d=0, qs=0");

    // Case 2: non-zero gate, all-zero up
    std::fill(gate.begin(), gate.end(), 2.5f);
    std::fill(up.begin(), up.end(), 0.0f);
    (void)w10::swift_fused_swiglu_q8_epilogue_w10(gate.data(), up.data(), out.data(), M, N);
    bool zero_up_ok = true;
    for (std::size_t b = 0u; b < n_blocks; ++b) {
        if (out[b].d_bits != 0u) zero_up_ok = false;
        for (std::size_t i = 0u; i < 32u; ++i) {
            if (out[b].qs[i] != 0) zero_up_ok = false;
        }
    }
    check(zero_up_ok, "zero-vector: zero up -> d=0, qs=0");

    // Case 3: NaN / +Inf / -Inf sanitized to 0.0f
    std::fill(gate.begin(), gate.end(), 0.0f);
    std::fill(up.begin(), up.end(), 1.0f);
    gate[0] = std::numeric_limits<float>::quiet_NaN();
    gate[1] = std::numeric_limits<float>::infinity();
    gate[2] = -std::numeric_limits<float>::infinity();
    up[3]   = std::numeric_limits<float>::quiet_NaN();
    (void)w10::swift_fused_swiglu_q8_epilogue_w10(gate.data(), up.data(), out.data(), M, N);
    check(out[0].d_bits == 0u && out[0].qs[0] == 0 && out[0].qs[1] == 0 &&
          out[0].qs[2] == 0 && out[0].qs[3] == 0,
          "safety: NaN/Inf sanitized to 0");
}

static void test_env_kill_switch_and_fallback() {
    unsetenv("STRATA_SWIFT_W10_FUSED_SWIGLU_Q8");
    check(w10::env_enabled() == true, "env: unset defaults ON");

    setenv("STRATA_SWIFT_W10_FUSED_SWIGLU_Q8", "", 1);
    check(w10::env_enabled() == true, "env: empty defaults ON");

    setenv("STRATA_SWIFT_W10_FUSED_SWIGLU_Q8", "1", 1);
    check(w10::env_enabled() == true, "env: '1' is ON");

    constexpr std::size_t M = 2u;
    constexpr std::size_t N = 2048u;
    constexpr std::size_t n_blocks = M * (N / 32u);
    std::vector<float> gate(M * N, 0.75f);
    std::vector<float> up(M * N, -1.25f);
    for (std::size_t i = 0u; i < M * N; ++i) {
        gate[i] += 0.01f * static_cast<float>((i % 37u) - 18);
        up[i]   += 0.02f * static_cast<float>((i % 29u) - 14);
    }

    std::vector<w10::BlockQ8_0> out_fused(n_blocks);
    const auto sf = w10::swift_fused_swiglu_q8_epilogue_w10(
        gate.data(), up.data(), out_fused.data(), M, N);
    check(sf.used_fused_fast_path == true, "kill-switch ON: fused active");

    setenv("STRATA_SWIFT_W10_FUSED_SWIGLU_Q8", "0", 1);
    check(w10::env_enabled() == false, "env: '0' disables");

    std::vector<std::uint16_t> fp16_scratch(M * N, 0u);
    std::vector<w10::BlockQ8_0> out_fallback(n_blocks);
    const auto sb = w10::swift_fused_swiglu_q8_epilogue_w10(
        gate.data(), up.data(), out_fallback.data(), M, N, fp16_scratch.data());
    check(sb.used_fused_fast_path == false, "kill-switch OFF: fallback active");
    check(sb.fp16_roundtrip_bytes_saved == 0u, "kill-switch OFF: 0 B saved");
    check(sb.launches_saved_per_layer == 0, "kill-switch OFF: 0 launches saved");
    check(sb.fused_hbm_bytes == sb.baseline_hbm_bytes, "kill-switch OFF: baseline HBM traffic");
    check(std::memcmp(out_fused.data(), out_fallback.data(),
                      n_blocks * sizeof(w10::BlockQ8_0)) == 0,
          "kill-switch: fused and 2-pass fallback bit-exact");

    unsetenv("STRATA_SWIFT_W10_FUSED_SWIGLU_Q8");
}

static void test_invalid_inputs() {
    float g[32]{}, u[32]{};
    w10::BlockQ8_0 o[1]{};
    check(!w10::swift_fused_swiglu_q8_epilogue_w10(nullptr, u, o, 1u, 32u).used_fused_fast_path,
          "invalid: null gate");
    check(!w10::swift_fused_swiglu_q8_epilogue_w10(g, nullptr, o, 1u, 32u).used_fused_fast_path,
          "invalid: null up");
    check(!w10::swift_fused_swiglu_q8_epilogue_w10(g, u, nullptr, 1u, 32u).used_fused_fast_path,
          "invalid: null out");
    check(!w10::swift_fused_swiglu_q8_epilogue_w10(g, u, o, 0u, 32u).used_fused_fast_path,
          "invalid: M=0");
    check(!w10::swift_fused_swiglu_q8_epilogue_w10(g, u, o, 1u, 33u).used_fused_fast_path,
          "invalid: N not multiple of 32");
}

int main() {
    std::printf("=== Wave 10 Fused SwiGLU + Q8_0 Epilogue Tests ===\n");
    test_constants_and_layout();
    test_parity_across_ffn_widths();
    test_zero_vector_and_nonfinite_safety();
    test_env_kill_switch_and_fallback();
    test_invalid_inputs();
    std::printf("=== Summary: %d passed, %d failed ===\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
