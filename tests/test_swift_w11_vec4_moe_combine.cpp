// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_swift_w11_vec4_moe_combine.cpp
// Self-contained C++20 unit tests for Wave 11 Track 1:
//   swift_w11_vec4_moe_combine_gfx1101.hpp

#include "swift_w11_vec4_moe_combine_gfx1101.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace w11 = strata::kernels::swift_w11_vec4_moe_combine;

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

static std::uint32_t float_bits(float f) noexcept {
    std::uint32_t b = 0u;
    std::memcpy(&b, &f, sizeof(b));
    return b;
}

static void ref_scalar_f32(
    float* out,
    const float* const* expert_outs,
    const int* expert_slots,
    const float* router_weights,
    std::size_t K,
    std::size_t N,
    bool apply_sigmoid) {
    for (std::size_t i = 0u; i < N; ++i) {
        float acc = 0.0f;
        for (std::size_t e = 0u; e < K; ++e) {
            const int slot = expert_slots[e];
            const float raw_w = router_weights[e];
            const float w = apply_sigmoid ? (1.0f / (1.0f + std::exp(-raw_w))) : raw_w;
            acc = std::fmaf(expert_outs[slot][i], w, acc);
        }
        out[i] = acc;
    }
}

template <bool IsBf16>
static void ref_scalar_u2(
    std::uint16_t* out,
    const std::uint16_t* const* expert_outs,
    const int* expert_slots,
    const float* router_weights,
    std::size_t K,
    std::size_t N,
    bool apply_sigmoid) {
    for (std::size_t i = 0u; i < N; ++i) {
        float acc = 0.0f;
        for (std::size_t e = 0u; e < K; ++e) {
            const int slot = expert_slots[e];
            const float raw_w = router_weights[e];
            const float w = apply_sigmoid ? (1.0f / (1.0f + std::exp(-raw_w))) : raw_w;
            const float v = IsBf16 ? w11::bf16_to_fp32_safe(expert_outs[slot][i])
                                   : w11::fp16_to_fp32_safe(expert_outs[slot][i]);
            acc = std::fmaf(v, w, acc);
        }
        out[i] = IsBf16 ? w11::fp32_to_bf16_rne_safe(acc)
                        : w11::fp32_to_fp16_rne_safe(acc);
    }
}

struct ParityResult {
    std::size_t bit_mismatches = 0u;
    float       max_abs_err    = 0.0f;
};

static ParityResult compare_f32_bitwise(const std::vector<float>& ref,
                                        const std::vector<float>& got) {
    ParityResult r{};
    for (std::size_t i = 0u; i < ref.size(); ++i) {
        if (float_bits(ref[i]) != float_bits(got[i])) {
            ++r.bit_mismatches;
        }
        const float err = std::fabs(ref[i] - got[i]);
        if (err > r.max_abs_err) r.max_abs_err = err;
    }
    return r;
}

static void test_constants_and_env_gate() {
    static_assert(sizeof(w11::Float4) == 16u, "Float4 must be 16 B");
    static_assert(sizeof(w11::Uint2) == 8u, "Uint2 must be 8 B");
    static_assert(w11::kVecWidth == 4u, "vec width must be 4");
    static_assert(w11::kLdsBytes == 0u, "LDS must be 0 B");
    static_assert(w11::kScratchBytes == 0u, "SCR must be 0 B");

    unsetenv("STRATA_SWIFT_W11_VEC4_MOE_COMBINE");
    check(w11::env_enabled() == true, "env: unset defaults ON");

    setenv("STRATA_SWIFT_W11_VEC4_MOE_COMBINE", "", 1);
    check(w11::env_enabled() == true, "env: empty defaults ON");

    setenv("STRATA_SWIFT_W11_VEC4_MOE_COMBINE", "1", 1);
    check(w11::env_enabled() == true, "env: '1' is ON");

    setenv("STRATA_SWIFT_W11_VEC4_MOE_COMBINE", "0", 1);
    check(w11::env_enabled() == false, "env: '0' disables");

    unsetenv("STRATA_SWIFT_W11_VEC4_MOE_COMBINE");
}

static void test_combine_k_n(std::size_t K, std::size_t N, const char* label) {
    constexpr std::size_t kPoolSize = 32u;
    std::mt19937 rng(20261221u + static_cast<unsigned>(K * 1000u + N));
    std::uniform_real_distribution<float> val_dist(-2.5f, 2.5f);
    std::uniform_real_distribution<float> w_dist(-3.0f, 3.0f);

    std::vector<std::vector<float>> pool_f32(kPoolSize, std::vector<float>(N));
    std::vector<std::vector<std::uint16_t>> pool_f16(kPoolSize, std::vector<std::uint16_t>(N));
    std::vector<std::vector<std::uint16_t>> pool_bf16(kPoolSize, std::vector<std::uint16_t>(N));
    std::vector<const float*> ptrs_f32(kPoolSize);
    std::vector<const std::uint16_t*> ptrs_f16(kPoolSize);
    std::vector<const std::uint16_t*> ptrs_bf16(kPoolSize);

    for (std::size_t s = 0u; s < kPoolSize; ++s) {
        for (std::size_t i = 0u; i < N; ++i) {
            const float x = val_dist(rng);
            pool_f32[s][i] = x;
            pool_f16[s][i] = w11::fp32_to_fp16_rne_safe(x);
            pool_bf16[s][i] = w11::fp32_to_bf16_rne_safe(x);
        }
        ptrs_f32[s] = pool_f32[s].data();
        ptrs_f16[s] = pool_f16[s].data();
        ptrs_bf16[s] = pool_bf16[s].data();
    }

    std::vector<int> slots(K);
    std::vector<float> weights(K);
    for (std::size_t e = 0u; e < K; ++e) {
        slots[e] = static_cast<int>((e * 7u + 3u) % kPoolSize);
        weights[e] = w_dist(rng);
    }

    // 1. FP32 (128-bit float4)
    std::vector<float> ref_f32(N, 0.0f);
    std::vector<float> got_f32(N, 0.0f);
    ref_scalar_f32(ref_f32.data(), ptrs_f32.data(), slots.data(), weights.data(), K, N, true);

    const w11::MoeCombineStats stats_f32 =
        (K == 16u)
            ? w11::moe_combine16_f32(got_f32.data(), ptrs_f32.data(),
                                     slots.data(), weights.data(), N, true)
            : w11::moe_combine_f32(got_f32.data(), ptrs_f32.data(),
                                   slots.data(), weights.data(), K, N, true);

    const ParityResult pf32 = compare_f32_bitwise(ref_f32, got_f32);
    check(pf32.bit_mismatches == 0u, label);
    check(pf32.max_abs_err == 0.0f, "f32: max_abs_err == 0.0");
    check(stats_f32.valid(), "f32: LDS=0 & SCR=0");

    const bool expect_vec4 = (N % 4u == 0u);
    check(stats_f32.used_vec4_path == expect_vec4, "f32: dispatch matches N%4");
    if (expect_vec4) {
        check(stats_f32.threads_launched * 4u == stats_f32.scalar_threads,
              "f32: 4x fewer threads");
        check(stats_f32.router_loads * 4u == stats_f32.scalar_router_loads,
              "f32: 4x fewer router loads");
        check(stats_f32.sigmoid_evals * 4u == stats_f32.scalar_sigmoid_evals,
              "f32: 4x fewer sigmoid evals");
    } else {
        check(stats_f32.threads_launched == stats_f32.scalar_threads,
              "f32 fallback: 1x threads");
        check(stats_f32.router_loads == stats_f32.scalar_router_loads,
              "f32 fallback: 1x router loads");
        check(stats_f32.sigmoid_evals == stats_f32.scalar_sigmoid_evals,
              "f32 fallback: 1x sigmoid evals");
    }

    // 2. FP16 (64-bit uint2)
    std::vector<std::uint16_t> ref_f16(N, 0u);
    std::vector<std::uint16_t> got_f16(N, 0u);
    ref_scalar_u2<false>(ref_f16.data(), ptrs_f16.data(), slots.data(), weights.data(), K, N, true);
    const w11::MoeCombineStats stats_f16 =
        (K == 16u)
            ? w11::moe_combine16_f16(got_f16.data(), ptrs_f16.data(),
                                     slots.data(), weights.data(), N, true)
            : w11::moe_combine_f16(got_f16.data(), ptrs_f16.data(),
                                   slots.data(), weights.data(), K, N, true);
    check(std::memcmp(ref_f16.data(), got_f16.data(), N * sizeof(std::uint16_t)) == 0,
          "f16: bitwise parity vs scalar reference");
    check(stats_f16.used_vec4_path == expect_vec4, "f16: dispatch matches N%4");

    // 3. BF16 (64-bit uint2)
    std::vector<std::uint16_t> ref_bf16(N, 0u);
    std::vector<std::uint16_t> got_bf16(N, 0u);
    ref_scalar_u2<true>(ref_bf16.data(), ptrs_bf16.data(), slots.data(), weights.data(), K, N, true);
    const w11::MoeCombineStats stats_bf16 =
        (K == 16u)
            ? w11::moe_combine16_bf16(got_bf16.data(), ptrs_bf16.data(),
                                      slots.data(), weights.data(), N, true)
            : w11::moe_combine_bf16(got_bf16.data(), ptrs_bf16.data(),
                                    slots.data(), weights.data(), K, N, true);
    check(std::memcmp(ref_bf16.data(), got_bf16.data(), N * sizeof(std::uint16_t)) == 0,
          "bf16: bitwise parity vs scalar reference");
    check(stats_bf16.used_vec4_path == expect_vec4, "bf16: dispatch matches N%4");

    std::printf(
        "  [CASE] %-22s vec4=%d  threads=%4zu/%4zu  router=%5zu/%5zu  sigmoid=%5zu/%5zu  bit_err=%zu  max_abs_err=%.9g\n",
        label,
        stats_f32.used_vec4_path ? 1 : 0,
        stats_f32.threads_launched, stats_f32.scalar_threads,
        stats_f32.router_loads, stats_f32.scalar_router_loads,
        stats_f32.sigmoid_evals, stats_f32.scalar_sigmoid_evals,
        pf32.bit_mismatches, static_cast<double>(pf32.max_abs_err));
}

static void test_kill_switch_runtime() {
    constexpr std::size_t K = 8u;
    constexpr std::size_t N = 2048u;
    std::vector<std::vector<float>> pool(K, std::vector<float>(N));
    std::vector<const float*> ptrs(K);
    std::vector<int> slots(K);
    std::vector<float> weights(K);

    for (std::size_t e = 0u; e < K; ++e) {
        slots[e] = static_cast<int>(e);
        weights[e] = 0.25f * static_cast<float>(e) - 0.875f;
        for (std::size_t i = 0u; i < N; ++i) {
            pool[e][i] = std::sin(0.01f * static_cast<float>(i + e * 13u));
        }
        ptrs[e] = pool[e].data();
    }

    std::vector<float> out_on(N, 0.0f);
    std::vector<float> out_off(N, 0.0f);

    unsetenv("STRATA_SWIFT_W11_VEC4_MOE_COMBINE");
    const auto s_on = w11::moe_combine_f32(out_on.data(), ptrs.data(),
                                           slots.data(), weights.data(), K, N, true);
    check(s_on.used_vec4_path == true, "kill-switch ON: vec4 active");
    check(s_on.threads_launched == 512u, "kill-switch ON: 512 threads");

    setenv("STRATA_SWIFT_W11_VEC4_MOE_COMBINE", "0", 1);
    const auto s_off = w11::moe_combine_f32(out_off.data(), ptrs.data(),
                                            slots.data(), weights.data(), K, N, true);
    check(s_off.used_vec4_path == false, "kill-switch OFF: scalar fallback active");
    check(s_off.threads_launched == 2048u, "kill-switch OFF: 2048 threads");
    check(s_off.router_loads == s_off.scalar_router_loads, "kill-switch OFF: 1x router loads");
    check(s_off.sigmoid_evals == s_off.scalar_sigmoid_evals, "kill-switch OFF: 1x sigmoid evals");

    const ParityResult pr = compare_f32_bitwise(out_off, out_on);
    check(pr.bit_mismatches == 0u && pr.max_abs_err == 0.0f,
          "kill-switch ON vs OFF: bitwise identical");

    unsetenv("STRATA_SWIFT_W11_VEC4_MOE_COMBINE");
}

int main() {
    std::printf("=== Wave 11 Track 1: swift_w11_vec4_moe_combine_gfx1101 ===\n");
    test_constants_and_env_gate();
    test_combine_k_n(8u,  2048u, "moe_combine K=8 N=2048");
    test_combine_k_n(16u, 2048u, "moe_combine16 K=16 N=2048");
    test_combine_k_n(8u,  2047u, "fallback K=8 N=2047");
    test_combine_k_n(16u, 2049u, "fallback K=16 N=2049");
    test_combine_k_n(8u,    13u, "fallback K=8 N=13");
    test_kill_switch_runtime();

    std::printf("TOTAL: passed=%d failed=%d\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
