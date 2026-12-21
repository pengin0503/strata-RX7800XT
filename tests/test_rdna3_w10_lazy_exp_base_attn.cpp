// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_rdna3_w10_lazy_exp_base_attn.cpp
// Unit tests for Track 2 (Wave 10 / Session 11 Part 24):
//   rdna3_w10_lazy_exp_base_attn_gfx1101.hpp

#include "../engine/src/kernels/hip/rdna3_w10_lazy_exp_base_attn_gfx1101.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace w10 = strata::kernels::w10_lazy_exp_base_attn;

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

enum class DistKind {
    Peaked,
    Uniform,
    ExtremeLogit,
};

static const char* dist_name(DistKind kind) {
    switch (kind) {
        case DistKind::Peaked:       return "peaked";
        case DistKind::Uniform:      return "uniform";
        case DistKind::ExtremeLogit: return "extreme_logit";
    }
    return "unknown";
}

template <int D>
static void run_eager_reference(const std::vector<float>& scores_log2,
                                const std::vector<float>& values,
                                int n_tiles,
                                int tile_n,
                                float* out) {
    w10::LazyExpBaseSoftmaxState<D> eager{};
    eager.reset(0.0f);
    for (int t = 0; t < n_tiles; ++t) {
        const float* s_ptr = scores_log2.data() + static_cast<std::size_t>(t) * tile_n;
        const float* v_ptr = values.data() + static_cast<std::size_t>(t) * tile_n * D;
        eager.update_tile(s_ptr, v_ptr, tile_n, /*lazy_enabled=*/false);
    }
    eager.finalize(out);
}

static bool all_finite(const float* v, int n) {
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(v[i])) return false;
    }
    return true;
}

static float max_abs_diff(const float* a, const float* b, int n) {
    float mx = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

template <int D>
static void generate_case(DistKind kind,
                          int n_tiles,
                          int tile_n,
                          uint32_t seed,
                          std::vector<float>& scores_log2,
                          std::vector<float>& values) {
    const std::size_t total_n = static_cast<std::size_t>(n_tiles) * tile_n;
    scores_log2.resize(total_n);
    values.resize(total_n * D);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> v_dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> u_small(-0.5f, 0.5f);
    std::normal_distribution<float> n_dist(0.0f, 1.0f);

    for (std::size_t i = 0; i < total_n * D; ++i) {
        values[i] = v_dist(rng);
    }

    if (kind == DistKind::Peaked) {
        const int peak_tile_a = n_tiles / 4;
        const int peak_tile_b = (3 * n_tiles) / 4;
        for (int t = 0; t < n_tiles; ++t) {
            for (int j = 0; j < tile_n; ++j) {
                float s = n_dist(rng) * 0.8f;
                if (t == peak_tile_a && j == 3) s = 8.0f * w10::kLog2e;
                if (t == peak_tile_b && j == 7) s = 8.4f * w10::kLog2e;
                scores_log2[static_cast<std::size_t>(t) * tile_n + j] = s;
            }
        }
    } else if (kind == DistKind::Uniform) {
        // Nearly uniform with gentle positive drift across the full context.
        for (int t = 0; t < n_tiles; ++t) {
            const float drift = 0.01f * static_cast<float>(t);
            for (int j = 0; j < tile_n; ++j) {
                scores_log2[static_cast<std::size_t>(t) * tile_n + j] =
                    drift + u_small(rng);
            }
        }
    } else {
        // Extreme logits spanning [-1200, +1200] in log2 space plus masked -inf tiles.
        for (int t = 0; t < n_tiles; ++t) {
            if (t % 11 == 5) {
                for (int j = 0; j < tile_n; ++j) {
                    scores_log2[static_cast<std::size_t>(t) * tile_n + j] =
                        -std::numeric_limits<float>::infinity();
                }
                continue;
            }
            for (int j = 0; j < tile_n; ++j) {
                float s = -1200.0f + u_small(rng);
                if (t == 0 && j == 0) s = -1000.0f;
                if (t == n_tiles / 5 && j == 1) s = 0.0f;
                if (t == n_tiles / 2 && j == 2) s = 1200.0f;
                if (t == n_tiles - 1 && j == 3) s = 1200.5f;  // within tau
                if (t > n_tiles / 2 && j >= 4) s = 1199.0f + u_small(rng);
                scores_log2[static_cast<std::size_t>(t) * tile_n + j] = s;
            }
        }
    }
}

static void test_budgets_and_env_switch() {
    check(w10::kWaveSize == 32, "budget: Wave32");
    check(w10::kGfx1101Cus == 60, "budget: 60 CUs");
    check(w10::kExtraLdsBytes == 0u, "budget: 0 B extra LDS");
    check(w10::kScratchBytes == 0u, "budget: 0 B scratch");
    check(w10::kDefaultLazyTau == 1.0f, "config: kDefaultLazyTau == 1.0f");

    unsetenv("STRATA_W10_LAZY_EXP_BASE_ATTN");
    check(w10::env_enabled() == true, "env: unset defaults ON");

    setenv("STRATA_W10_LAZY_EXP_BASE_ATTN", "", 1);
    check(w10::env_enabled() == true, "env: empty defaults ON");

    setenv("STRATA_W10_LAZY_EXP_BASE_ATTN", "1", 1);
    check(w10::env_enabled() == true, "env: '1' enables");

    setenv("STRATA_W10_LAZY_EXP_BASE_ATTN", "0", 1);
    check(w10::env_enabled() == false, "env: '0' disables (kill-switch)");

    // Verify kill-switch forces eager rescaling on a small sub-tau step (0.5 <= tau=1.0).
    static constexpr int D = 8;
    static constexpr int kTileN = 4;
    const float s0[kTileN] = {0.0f, -1.0f, -2.0f, -3.0f};
    const float s1[kTileN] = {0.5f, -0.5f, -1.5f, -2.5f};
    const float v[kTileN * D] = {
        1,0,0,0,0,0,0,0,
        0,1,0,0,0,0,0,0,
        0,0,1,0,0,0,0,0,
        0,0,0,1,0,0,0,0,
    };

    w10::LazyExpBaseSoftmaxState<D> disabled_state{};
    disabled_state.reset(w10::kDefaultLazyTau);
    disabled_state.update_tile(s0, v, kTileN);  // env=0 -> eager
    const bool r_disabled = disabled_state.update_tile(s1, v, kTileN);
    check(r_disabled == true && disabled_state.rescale_count == 1u,
          "kill-switch: STRATA_W10_LAZY_EXP_BASE_ATTN=0 triggers eager rescale on +0.5 step");

    unsetenv("STRATA_W10_LAZY_EXP_BASE_ATTN");
    w10::LazyExpBaseSoftmaxState<D> enabled_state{};
    enabled_state.reset(w10::kDefaultLazyTau);
    enabled_state.update_tile(s0, v, kTileN);  // env unset -> default ON
    const bool r_enabled = enabled_state.update_tile(s1, v, kTileN);
    check(r_enabled == false && enabled_state.rescale_count == 0u,
          "kill-switch: default ON skips rescale on +0.5 <= tau=1.0 step");
}

static void test_parity_and_skip_matrix() {
    static constexpr int D = 64;
    static constexpr int kTileN = 16;
    const int tile_counts[] = {16, 128, 512};
    const DistKind dists[] = {
        DistKind::Peaked,
        DistKind::Uniform,
        DistKind::ExtremeLogit,
    };

    std::vector<float> scores_log2;
    std::vector<float> values;
    float lazy_out[D]{};
    float eager_out[D]{};

    uint32_t seed = 0x1B6F016Bu;
    for (int n_tiles : tile_counts) {
        for (DistKind kind : dists) {
            generate_case<D>(kind, n_tiles, kTileN, seed++, scores_log2, values);

            w10::LazyExpBaseSoftmaxState<D> lazy{};
            lazy.reset(w10::kDefaultLazyTau);
            for (int t = 0; t < n_tiles; ++t) {
                const float* s_ptr = scores_log2.data() + static_cast<std::size_t>(t) * kTileN;
                const float* v_ptr = values.data() + static_cast<std::size_t>(t) * kTileN * D;
                lazy.update_tile(s_ptr, v_ptr, kTileN, /*lazy_enabled=*/true);
            }
            lazy.finalize(lazy_out);

            run_eager_reference<D>(scores_log2, values, n_tiles, kTileN, eager_out);

            const bool finite_ok = all_finite(lazy_out, D) && all_finite(eager_out, D);
            const float err = max_abs_diff(lazy_out, eager_out, D);
            const double skip_ratio = lazy.rescale_skip_ratio();
            const double avoided_ratio = lazy.eager_rescales_avoided_ratio();

            char label[128];
            std::snprintf(label, sizeof(label), "finite: n_tiles=%d dist=%s",
                          n_tiles, dist_name(kind));
            check(finite_ok, label);

            std::snprintf(label, sizeof(label), "parity<=1e-5: n_tiles=%d dist=%s",
                          n_tiles, dist_name(kind));
            check(err <= 1e-5f, label);

            if (n_tiles >= 128) {
                std::snprintf(label, sizeof(label), "skip>=60%%: n_tiles=%d dist=%s",
                              n_tiles, dist_name(kind));
                check(skip_ratio >= 0.60, label);
            }

            std::printf(
                "[METRIC] n_tiles=%d dist=%s max_abs_err=%.3e tiles=%llu "
                "lazy_rescales=%llu eager_rescales=%llu skip_ratio=%.4f "
                "eager_avoided=%.4f\n",
                n_tiles, dist_name(kind), static_cast<double>(err),
                static_cast<unsigned long long>(lazy.tile_count),
                static_cast<unsigned long long>(lazy.rescale_count),
                static_cast<unsigned long long>(lazy.eager_rescale_count),
                skip_ratio, avoided_ratio);
        }
    }
}

static void test_monotonic_ramp_eager_savings() {
    static constexpr int D = 64;
    static constexpr int kTileN = 16;
    static constexpr int kNTiles = 512;

    std::vector<float> scores_log2(static_cast<std::size_t>(kNTiles) * kTileN);
    std::vector<float> values(static_cast<std::size_t>(kNTiles) * kTileN * D);
    std::mt19937 rng(42u);
    std::uniform_real_distribution<float> v_dist(-1.0f, 1.0f);

    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = v_dist(rng);
    }
    // Strictly increasing tile max by +0.15 per tile:
    // eager rescales 511/512 times; lazy (tau=1.0) only rescales every 7 tiles.
    for (int t = 0; t < kNTiles; ++t) {
        const float m = 0.15f * static_cast<float>(t);
        for (int j = 0; j < kTileN; ++j) {
            scores_log2[static_cast<std::size_t>(t) * kTileN + j] = m - 0.1f * j;
        }
    }

    w10::LazyExpBaseSoftmaxState<D> lazy{};
    lazy.reset(w10::kDefaultLazyTau);
    float lazy_out[D]{};
    float eager_out[D]{};
    for (int t = 0; t < kNTiles; ++t) {
        lazy.update_tile(scores_log2.data() + static_cast<std::size_t>(t) * kTileN,
                         values.data() + static_cast<std::size_t>(t) * kTileN * D,
                         kTileN, /*lazy_enabled=*/true);
    }
    lazy.finalize(lazy_out);
    run_eager_reference<D>(scores_log2, values, kNTiles, kTileN, eager_out);

    const float err = max_abs_diff(lazy_out, eager_out, D);
    const double skip_ratio = lazy.rescale_skip_ratio();
    const double avoided = lazy.eager_rescales_avoided_ratio();

    check(all_finite(lazy_out, D), "ramp: zero NaN/Inf");
    check(err <= 1e-5f, "ramp: parity <= 1e-5 vs eager");
    check(skip_ratio >= 0.80, "ramp: rescale_skip_ratio >= 80%");
    check(avoided >= 0.80, "ramp: eager_rescales_avoided_ratio >= 80%");

    std::printf(
        "[METRIC] ramp n_tiles=%d max_abs_err=%.3e lazy_rescales=%llu "
        "eager_rescales=%llu skip_ratio=%.4f eager_avoided=%.4f\n",
        kNTiles, static_cast<double>(err),
        static_cast<unsigned long long>(lazy.rescale_count),
        static_cast<unsigned long long>(lazy.eager_rescale_count),
        skip_ratio, avoided);
}

int main() {
    test_budgets_and_env_switch();
    test_parity_and_skip_matrix();
    test_monotonic_ramp_eager_savings();

    std::printf("PASS=%d FAIL=%d\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
