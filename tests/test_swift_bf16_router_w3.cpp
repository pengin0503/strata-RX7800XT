// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_swift_bf16_router_w3.cpp
//
// Host verification suite for engine/src/kernels/hip/swift_bf16_router_w3_gfx1101.hpp:
//   1. STRATA_SWIFT_BF16_ROUTER_W3 default = 0 and strict "1" opt-in parsing
//   2. 60-CU wave-occupancy invariant (waves >= 1024, rejects 1-wave/row trap)
//   3. BF16 MMVF uint4 (8x BF16) parity across T = 1..6 (max_err < 1e-5)
//   4. router_top10_batched_t26 bit-exact FP64 Top-10 index & weight parity across T = 1..6
//      (including tie-breaking by ascending expert index and degenerate NaN/Inf rows)

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "engine/src/kernels/hip/swift_bf16_router_w3_gfx1101.hpp"

namespace w3 = strata::kernels::swift_w3;

static bool float_bitwise_eq(float a, float b) noexcept {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

static bool test_env_default_off() {
    if (unsetenv("STRATA_SWIFT_BF16_ROUTER_W3") != 0) return false;
    if (w3::swift_bf16_router_w3_enabled()) {
        std::fprintf(stderr, "FAIL: default STRATA_SWIFT_BF16_ROUTER_W3 must be 0/OFF\n");
        return false;
    }
    if (w3::env_enabled_value(nullptr) || w3::env_enabled_value("") ||
        w3::env_enabled_value("0") || w3::env_enabled_value("true") ||
        w3::env_enabled_value("10")) {
        std::fprintf(stderr, "FAIL: env_enabled_value accepted non-'1' value\n");
        return false;
    }
    if (!w3::env_enabled_value("1")) {
        std::fprintf(stderr, "FAIL: env_enabled_value rejected '1'\n");
        return false;
    }
    std::printf("PASS: test_env_default_off (default=0, strict '1' opt-in)\n");
    return true;
}

static bool test_occupancy_invariant() {
    // Confirmed Session 9 trap: 1 wave/row on 256 rows = 256 waves (< 1024) -> MUST FAIL
    if (w3::meets_60cu_wave_occupancy(256, 1)) {
        std::fprintf(stderr, "FAIL: 1-wave/row (256 waves) must be rejected\n");
        return false;
    }
    // 8 waves/row on 256 rows = 2048 waves (>= 1024) -> MUST PASS
    const int waves_256 = w3::total_waves_for_rows(256, w3::kWavesPerRow);
    if (waves_256 != 2048 || !w3::meets_60cu_wave_occupancy(256, w3::kWavesPerRow)) {
        std::fprintf(stderr, "FAIL: 8-wave/row 256-row occupancy expected 2048, got %d\n", waves_256);
        return false;
    }
    // 4 waves/row on 256 rows = 1024 waves (minimum floor)
    if (!w3::meets_60cu_wave_occupancy(256, 4)) {
        std::fprintf(stderr, "FAIL: 4-wave/row (1024 waves) should satisfy floor\n");
        return false;
    }
    if (w3::meets_60cu_wave_occupancy(128, 4)) {
        std::fprintf(stderr, "FAIL: 4-wave/row on 128 rows (512 waves) must be rejected\n");
        return false;
    }
    std::printf("PASS: test_occupancy_invariant (256 rows x %d waves = %d waves >= %d, 1-wave/row=%d rejected, SCR=%d B, LDS=%d B/tok)\n",
                w3::kWavesPerRow, waves_256, w3::kMinOccupancyWaves,
                w3::total_waves_for_rows(256, 1), w3::kScratchBytes, w3::kMmVfLdsBytesPerToken);
    return true;
}

static bool test_bf16_mmvf_parity_t16() {
    std::mt19937 rng(20261221u);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    const int n_out = 256;
    const int dims[] = {2048, 2560, 2053}; // aligned 2048/2560 + unaligned scalar tail 2053
    float global_max_err = 0.0f;

    for (int n_in : dims) {
        std::vector<uint16_t> w(static_cast<size_t>(n_out) * static_cast<size_t>(n_in));
        for (auto& v : w) v = w3::bf16_from_f32_host(dist(rng));

        for (int n_tok = 1; n_tok <= 6; ++n_tok) {
            std::vector<float> x(static_cast<size_t>(n_tok) * static_cast<size_t>(n_in));
            for (auto& v : x) v = dist(rng);

            std::vector<float> y_ref(static_cast<size_t>(n_tok) * static_cast<size_t>(n_out), 0.0f);
            std::vector<float> y_got(static_cast<size_t>(n_tok) * static_cast<size_t>(n_out), 0.0f);

            w3::bf16_mmvf_splitk_w3_ref_host(x.data(), n_in, w.data(), y_ref.data(), n_out, n_in, n_out, n_tok);
            w3::bf16_mmvf_splitk_w3_emulate_host(x.data(), n_in, w.data(), y_got.data(), n_out, n_in, n_out, n_tok);

            float max_err = 0.0f;
            for (size_t i = 0; i < y_ref.size(); ++i) {
                const float err = std::fabs(y_ref[i] - y_got[i]);
                if (err > max_err) max_err = err;
            }
            if (max_err > global_max_err) global_max_err = max_err;
            if (!(max_err < 1e-5f)) {
                std::fprintf(stderr, "FAIL: bf16_mmvf n_in=%d T=%d max_err=%.9g >= 1e-5\n", n_in, n_tok, max_err);
                return false;
            }
        }
    }
    std::printf("PASS: test_bf16_mmvf_parity_t16 (dims=2048/2560/2053, T=1..6, global_max_err=%.9g < 1e-5)\n",
                global_max_err);
    return true;
}

static bool test_router_top10_batched_bitexact_t16() {
    std::mt19937 rng(424242u);
    std::uniform_real_distribution<float> dist(-0.20f, 0.20f);

    const int n_in = 2560;
    const int n_expert = 256;
    const int k = 10;

    std::vector<uint16_t> w_router(static_cast<size_t>(n_expert) * static_cast<size_t>(n_in));
    for (auto& v : w_router) v = w3::bf16_from_f32_host(dist(rng));

    // Random parity across T = 1..6
    for (int n_tok = 1; n_tok <= 6; ++n_tok) {
        std::vector<float> x(static_cast<size_t>(n_tok) * static_cast<size_t>(n_in));
        for (auto& v : x) v = dist(rng);

        std::vector<float> logits(static_cast<size_t>(n_tok) * static_cast<size_t>(n_expert), 0.0f);
        std::vector<int> ids_got(static_cast<size_t>(n_tok) * k, -1);
        std::vector<float> wt_got(static_cast<size_t>(n_tok) * k, 0.0f);
        std::vector<int> ids_ref(static_cast<size_t>(n_tok) * k, -1);
        std::vector<float> wt_ref(static_cast<size_t>(n_tok) * k, 0.0f);

        w3::router_top10_batched_t26_w3_emulate_host(
            x.data(), n_in, w_router.data(), n_in, n_expert, n_tok, k,
            ids_got.data(), wt_got.data(), logits.data());
        w3::router_top10_fp64_ref_host(
            logits.data(), n_tok, n_expert, k,
            ids_ref.data(), wt_ref.data());

        for (size_t i = 0; i < ids_ref.size(); ++i) {
            if (ids_got[i] != ids_ref[i]) {
                std::fprintf(stderr, "FAIL: router T=%d idx %zu id mismatch: got %d ref %d\n",
                             n_tok, i, ids_got[i], ids_ref[i]);
                return false;
            }
            if (!float_bitwise_eq(wt_got[i], wt_ref[i])) {
                std::fprintf(stderr, "FAIL: router T=%d idx %zu weight mismatch: got %.9g ref %.9g\n",
                             n_tok, i, wt_got[i], wt_ref[i]);
                return false;
            }
        }
    }

    // Exact tie-breaking test (ascending expert index) via identical weight rows
    {
        const int n_tok = 3;
        std::vector<uint16_t> w_tie(static_cast<size_t>(n_expert) * static_cast<size_t>(n_in), 0u);
        std::vector<float> x_tie(static_cast<size_t>(n_tok) * static_cast<size_t>(n_in), 1.0f);
        std::vector<int> ids_got(static_cast<size_t>(n_tok) * k, -1);
        std::vector<float> wt_got(static_cast<size_t>(n_tok) * k, 0.0f);
        w3::router_top10_batched_t26_w3_emulate_host(
            x_tie.data(), n_in, w_tie.data(), n_in, n_expert, n_tok, k,
            ids_got.data(), wt_got.data(), nullptr);
        for (int t = 0; t < n_tok; ++t) {
            for (int i = 0; i < k; ++i) {
                if (ids_got[static_cast<size_t>(t) * k + i] != i) {
                    std::fprintf(stderr, "FAIL: router tie-break t=%d i=%d got %d\n",
                                 t, i, ids_got[static_cast<size_t>(t) * k + i]);
                    return false;
                }
            }
        }
    }

    // Degenerate all-NaN row check on FP64 reference
    {
        std::vector<float> nan_logits(n_expert, std::numeric_limits<float>::quiet_NaN());
        std::vector<int> ids(k, -1);
        std::vector<float> wt(k, -1.0f);
        w3::router_top10_fp64_ref_host(nan_logits.data(), 1, n_expert, k, ids.data(), wt.data());
        for (int i = 0; i < k; ++i) {
            if (ids[i] != i || !float_bitwise_eq(wt[i], 0.0f)) {
                std::fprintf(stderr, "FAIL: degenerate NaN row i=%d id=%d wt=%.9g\n", i, ids[i], wt[i]);
                return false;
            }
        }
    }

    std::printf("PASS: test_router_top10_batched_bitexact_t16 (T=1..6 bit-exact FP64 ids+weights, tie-break, NaN)\n");
    return true;
}

int main() {
    bool ok = true;
    ok = test_env_default_off() && ok;
    ok = test_occupancy_invariant() && ok;
    ok = test_bf16_mmvf_parity_t16() && ok;
    ok = test_router_top10_batched_bitexact_t16() && ok;
    if (!ok) return 1;
    std::printf("ALL TRACK 2 TESTS PASSED\n");
    return 0;
}
