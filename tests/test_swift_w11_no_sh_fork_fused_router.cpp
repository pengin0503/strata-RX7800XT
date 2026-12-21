// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_swift_w11_no_sh_fork_fused_router.cpp
// Unit tests for Wave 11 Track 2:
//   engine/src/kernels/hip/swift_w11_no_sh_fork_fused_router_gfx1101.hpp

#include "swift_w11_no_sh_fork_fused_router_gfx1101.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace w11 = strata::kernels::swift_w11_no_sh_fork_fused_router;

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

// ============================================================================
// Independent Unfused References
// ============================================================================
static std::vector<w11::BlockQ8_1> ref_unfused_quantize_q8_1(
    const float* x,
    int hidden_dim) {
    const std::size_t n_blocks = static_cast<std::size_t>(hidden_dim) / 32u;
    std::vector<w11::BlockQ8_1> out(n_blocks);
    for (std::size_t b = 0u; b < n_blocks; ++b) {
        const std::size_t base = b * 32u;
        float amax = 0.0f;
        float vals[32]{};
        for (std::size_t i = 0u; i < 32u; ++i) {
            const float v = std::isfinite(x[base + i]) ? x[base + i] : 0.0f;
            vals[i] = v;
            amax = std::max(amax, std::fabs(v));
        }
        if (amax == 0.0f) {
            out[b].d_bits = 0u;
            out[b].s_bits = 0u;
            std::memset(out[b].qs, 0, sizeof(out[b].qs));
        } else {
            const float d = amax * (1.0f / 127.0f);
            const float inv_d = 127.0f / amax;
            out[b].d_bits = w11::fp32_to_fp16_rne_safe(d);
            std::int32_t qsum = 0;
            for (std::size_t i = 0u; i < 32u; ++i) {
                const float qf = std::isfinite(vals[i] * inv_d) ? (vals[i] * inv_d) : 0.0f;
                const long qi = std::clamp(std::lrintf(qf), -127L, 127L);
                out[b].qs[i] = static_cast<std::int8_t>(qi);
                qsum += static_cast<std::int32_t>(qi);
            }
            out[b].s_bits = w11::fp32_to_fp16_rne_safe(d * static_cast<float>(qsum));
        }
    }
    return out;
}

static void ref_unfused_route_plan1(
    const float* post_hc_act,
    const float* router_weights,
    int num_experts,
    int hidden_dim,
    int top_k,
    std::vector<std::int32_t>& out_idx,
    std::vector<float>& out_w) {
    std::vector<float> logits(static_cast<std::size_t>(num_experts), 0.0f);
    for (int e = 0; e < num_experts; ++e) {
        const float* row = router_weights + static_cast<std::size_t>(e) *
                                            static_cast<std::size_t>(hidden_dim);
        float acc = 0.0f;
        for (int d = 0; d < hidden_dim; ++d) {
            const float rw = std::isfinite(row[d]) ? row[d] : 0.0f;
            const float x  = std::isfinite(post_hc_act[d]) ? post_hc_act[d] : 0.0f;
            acc += rw * x;
        }
        logits[static_cast<std::size_t>(e)] = acc;
    }

    out_idx.assign(static_cast<std::size_t>(top_k), -1);
    out_w.assign(static_cast<std::size_t>(top_k), 0.0f);
    std::vector<bool> used(static_cast<std::size_t>(num_experts), false);
    float max_l = -std::numeric_limits<float>::infinity();
    for (int k = 0; k < top_k; ++k) {
        int best_e = -1;
        float best_v = -std::numeric_limits<float>::infinity();
        for (int e = 0; e < num_experts; ++e) {
            if (used[static_cast<std::size_t>(e)]) continue;
            if (best_e < 0 || logits[static_cast<std::size_t>(e)] > best_v) {
                best_e = e;
                best_v = logits[static_cast<std::size_t>(e)];
            }
        }
        used[static_cast<std::size_t>(best_e)] = true;
        out_idx[static_cast<std::size_t>(k)] = static_cast<std::int32_t>(best_e);
        out_w[static_cast<std::size_t>(k)] = best_v;
        max_l = std::max(max_l, best_v);
    }

    float sum_e = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const float ev = std::exp(out_w[static_cast<std::size_t>(k)] - max_l);
        out_w[static_cast<std::size_t>(k)] = ev;
        sum_e += ev;
    }
    const float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    for (int k = 0; k < top_k; ++k) {
        out_w[static_cast<std::size_t>(k)] *= inv;
    }
}

static std::vector<float> ref_unfused_swiglu_down_sigmoid(
    const float* gate,
    const float* up,
    const std::int8_t* down_w_i8,
    const float* row_scales,
    const float* gate_logits,
    int out_dim,
    int inter_dim,
    bool per_row_gate) {
    // Pass 1: SwiGLU
    std::vector<float> h(static_cast<std::size_t>(inter_dim), 0.0f);
    for (int k = 0; k < inter_dim; ++k) {
        const float g = std::isfinite(gate[k]) ? gate[k] : 0.0f;
        const float u = std::isfinite(up[k]) ? up[k] : 0.0f;
        const float sig_g = 1.0f / (1.0f + std::exp(-g));
        h[static_cast<std::size_t>(k)] = (g * sig_g) * u;
    }

    // Pass 2: INT8-row down projection
    std::vector<float> proj(static_cast<std::size_t>(out_dim), 0.0f);
    for (int r = 0; r < out_dim; ++r) {
        const std::int8_t* w_row = down_w_i8 + static_cast<std::size_t>(r) *
                                               static_cast<std::size_t>(inter_dim);
        double acc = 0.0;
        for (int k = 0; k < inter_dim; ++k) {
            acc += static_cast<double>(w_row[k]) * static_cast<double>(h[static_cast<std::size_t>(k)]);
        }
        const float s = std::isfinite(row_scales[r]) ? row_scales[r] : 0.0f;
        proj[static_cast<std::size_t>(r)] = s * static_cast<float>(acc);
    }

    // Pass 3: sigmoid_scale_rows
    std::vector<float> out(static_cast<std::size_t>(out_dim), 0.0f);
    for (int r = 0; r < out_dim; ++r) {
        const float gl = std::isfinite(per_row_gate ? gate_logits[r] : gate_logits[0])
                             ? (per_row_gate ? gate_logits[r] : gate_logits[0])
                             : 0.0f;
        const float sig = 1.0f / (1.0f + std::exp(-gl));
        out[static_cast<std::size_t>(r)] = sig * proj[static_cast<std::size_t>(r)];
    }
    return out;
}

// ============================================================================
// Tests
// ============================================================================
static void test_env_gate_and_schedule() {
    static_assert(sizeof(w11::BlockQ8_1) == 36u, "BlockQ8_1 must be 36 B");
    static_assert(w11::kNumLayers == 40, "40 layers required");
    static_assert(w11::kTotalBarriersSaved == 200, "200 barriers saved");
    static_assert(w11::kTotalQ8LaunchesSaved == 80, "80 Q8_1 launches saved");
    static_assert(w11::kTotalSigmoidLaunchesSaved == 40, "40 sigmoid launches saved");
    static_assert(w11::kTotalLaunchesSaved == 120, "120 total launches saved");

    unsetenv("STRATA_SWIFT_W11_NO_SH_FORK_FUSED_ROUTER");
    check(w11::env_enabled() == true, "env: unset defaults ON");

    setenv("STRATA_SWIFT_W11_NO_SH_FORK_FUSED_ROUTER", "", 1);
    check(w11::env_enabled() == true, "env: empty defaults ON");

    setenv("STRATA_SWIFT_W11_NO_SH_FORK_FUSED_ROUTER", "1", 1);
    check(w11::env_enabled() == true, "env: '1' is ON");

    setenv("STRATA_SWIFT_W11_NO_SH_FORK_FUSED_ROUTER", "0", 1);
    check(w11::env_enabled() == false, "env: '0' disables");

    const auto on = w11::build_shared_expert_schedule(w11::kNumLayers, true);
    const auto off = w11::build_shared_expert_schedule(w11::kNumLayers, false);

    check(on.valid() && off.valid(), "schedule: accounting invariants valid");
    check(on.sh_fork == false, "schedule ON: sh_fork=false");
    check(off.sh_fork == true, "schedule OFF: sh_fork=true");
    check(off.total_event_barriers == 200 && on.total_event_barriers == 0,
          "schedule: barriers 200 -> 0");
    check(on.barriers_saved == 200 && off.barriers_saved == 0,
          "schedule: barriers_saved == 200");
    check(on.q8_1_launches_saved == 80, "schedule: q8_1_launches_saved == 80");
    check(on.sigmoid_launches_saved == 40, "schedule: sigmoid_launches_saved == 40");
    check(on.total_launches_saved == 120, "schedule: total_launches_saved == 120");
    check(on.reuses_nat_xq == true && on.fused_swiglu_down_scale == true,
          "schedule ON: nat_xq reuse and fused swiglu enabled");

    std::printf("  [SCHED] barriers: %d -> %d (saved=%d) | launches saved/tok: %d (q8_1=-%d, sigmoid=-%d)\n",
                off.total_event_barriers, on.total_event_barriers, on.barriers_saved,
                on.total_launches_saved, on.q8_1_launches_saved, on.sigmoid_launches_saved);
    unsetenv("STRATA_SWIFT_W11_NO_SH_FORK_FUSED_ROUTER");
}

static void test_dot4_i8_exact() {
    auto pack = [](std::int8_t a, std::int8_t b, std::int8_t c, std::int8_t d) -> std::int32_t {
        std::int32_t v = 0;
        const std::uint8_t bytes[4] = {
            static_cast<std::uint8_t>(a),
            static_cast<std::uint8_t>(b),
            static_cast<std::uint8_t>(c),
            static_cast<std::uint8_t>(d)
        };
        std::memcpy(&v, bytes, 4u);
        return v;
    };
    const std::int32_t a = pack(-128, 127, -1, 42);
    const std::int32_t b = pack(-128, -128, 127, -10);
    const std::int32_t expected = 100 + (-128 * -128) + (127 * -128) + (-1 * 127) + (42 * -10);
    const std::int32_t got = w11::rdna3_dot4_i8_exact(a, b, 100);
    check(got == expected, "dot4_i8_exact: matches signed 4xINT8 incl -128 extreme");
}

static void test_route_plan1_q8_bit_exact() {
    unsetenv("STRATA_SWIFT_W11_NO_SH_FORK_FUSED_ROUTER");
    std::mt19937 rng(20261221u);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);

    struct Cfg {
        int experts;
        int hidden;
        int top_k;
        const char* label;
    };
    const Cfg cfgs[] = {
        {  8,  128, 2, "E=8 H=128 K=2"},
        { 64,  512, 8, "E=64 H=512 K=8"},
        {128, 1024, 8, "E=128 H=1024 K=8"},
    };

    std::size_t q8_byte_mismatches = 0u;
    std::size_t idx_mismatches = 0u;
    std::size_t weight_bit_mismatches = 0u;

    for (const auto& c : cfgs) {
        std::vector<float> act(static_cast<std::size_t>(c.hidden));
        std::vector<float> w(static_cast<std::size_t>(c.experts) * static_cast<std::size_t>(c.hidden));
        for (float& v : act) v = dist(rng);
        for (float& v : w) v = dist(rng) * 0.25f;

        const auto ref_q8 = ref_unfused_quantize_q8_1(act.data(), c.hidden);
        std::vector<std::int32_t> ref_idx;
        std::vector<float> ref_w;
        ref_unfused_route_plan1(act.data(), w.data(), c.experts, c.hidden, c.top_k, ref_idx, ref_w);

        std::vector<w11::BlockQ8_1> got_q8(ref_q8.size());
        std::vector<std::int32_t> got_idx(static_cast<std::size_t>(c.top_k));
        std::vector<float> got_w(static_cast<std::size_t>(c.top_k));

        const auto res = w11::route_plan1_q8(
            act.data(), w.data(), c.experts, c.hidden, c.top_k,
            got_q8.data(), got_idx.data(), got_w.data());

        check(res.ok && res.used_fused_path && res.reused_nat_xq, "route_plan1_q8: fused active");
        check(res.q8_launches_saved == 2, "route_plan1_q8: saves 2 Q8_1 launches/layer");

        if (std::memcmp(ref_q8.data(), got_q8.data(), ref_q8.size() * sizeof(w11::BlockQ8_1)) != 0) {
            ++q8_byte_mismatches;
        }
        if (std::memcmp(ref_idx.data(), got_idx.data(), ref_idx.size() * sizeof(std::int32_t)) != 0) {
            ++idx_mismatches;
        }
        if (std::memcmp(ref_w.data(), got_w.data(), ref_w.size() * sizeof(float)) != 0) {
            ++weight_bit_mismatches;
        }
        check(q8_byte_mismatches == 0u && idx_mismatches == 0u && weight_bit_mismatches == 0u, c.label);
    }

    // Zero + NaN/Inf safety
    std::vector<float> bad_act(64, 0.0f);
    bad_act[0] = std::numeric_limits<float>::quiet_NaN();
    bad_act[1] = std::numeric_limits<float>::infinity();
    std::vector<float> rw(8u * 64u, 0.0f);
    w11::BlockQ8_1 q8_bad[2]{};
    std::int32_t idx_bad[2]{};
    float w_bad[2]{};
    const auto r_bad = w11::route_plan1_q8(bad_act.data(), rw.data(), 8, 64, 2, q8_bad, idx_bad, w_bad);
    check(r_bad.ok && q8_bad[0].d_bits == 0u && q8_bad[0].s_bits == 0u &&
          idx_bad[0] == 0 && idx_bad[1] == 1,
          "route_plan1_q8: zero/NaN/Inf safe & deterministic tie-break");

    std::printf("  [ROUTE_Q8] q8_byte_mismatches=%zu  idx_mismatches=%zu  weight_bit_mismatches=%zu\n",
                q8_byte_mismatches, idx_mismatches, weight_bit_mismatches);
}

static void test_swiglu_down_scale_parity() {
    unsetenv("STRATA_SWIFT_W11_NO_SH_FORK_FUSED_ROUTER");
    std::mt19937 rng(987654321u);
    std::uniform_real_distribution<float> fdist(-2.0f, 2.0f);
    std::uniform_real_distribution<float> sdist(0.001f, 0.02f);
    std::uniform_int_distribution<int> idist(-127, 127);

    struct Cfg {
        int out_dim;
        int inter_dim;
        bool per_row;
        const char* label;
    };
    const Cfg cfgs[] = {
        { 64, 128, false, "out=64 inter=128 scalar-gate"},
        {128, 256, true,  "out=128 inter=256 per-row-gate"},
        {256, 512, false, "out=256 inter=512 scalar-gate"},
    };

    double global_max_abs_err = 0.0;
    for (const auto& c : cfgs) {
        std::vector<float> gate(static_cast<std::size_t>(c.inter_dim));
        std::vector<float> up(static_cast<std::size_t>(c.inter_dim));
        std::vector<std::int8_t> w(static_cast<std::size_t>(c.out_dim) * static_cast<std::size_t>(c.inter_dim));
        std::vector<float> scales(static_cast<std::size_t>(c.out_dim));
        std::vector<float> g_logits(static_cast<std::size_t>(c.per_row ? c.out_dim : 1));
        for (float& v : gate) v = fdist(rng);
        for (float& v : up) v = fdist(rng);
        for (std::int8_t& v : w) v = static_cast<std::int8_t>(idist(rng));
        for (float& v : scales) v = sdist(rng);
        for (float& v : g_logits) v = fdist(rng);

        const auto ref = ref_unfused_swiglu_down_sigmoid(
            gate.data(), up.data(), w.data(), scales.data(), g_logits.data(),
            c.out_dim, c.inter_dim, c.per_row);

        std::vector<float> got(static_cast<std::size_t>(c.out_dim), 0.0f);
        const auto res = w11::hip_i8row_swiglu_down_scale(
            gate.data(), up.data(), w.data(), scales.data(), g_logits.data(),
            got.data(), c.out_dim, c.inter_dim, c.per_row);

        double max_err = 0.0;
        for (std::size_t i = 0u; i < got.size(); ++i) {
            max_err = std::max(max_err, static_cast<double>(std::fabs(got[i] - ref[i])));
        }
        global_max_abs_err = std::max(global_max_abs_err, max_err);

        check(res.ok && res.used_fused_path && res.sigmoid_launches_saved == 1,
              "swiglu_down_scale: fused active & saves 1 sigmoid launch/layer");
        check(max_err <= 1e-5, c.label);
        std::printf("  [SWIGLU_DOWN] %-30s max_abs_err=%.3e\n", c.label, max_err);
    }
    check(global_max_abs_err <= 1e-5, "swiglu_down_scale: global max_abs_err <= 1e-5");
    std::printf("  [SWIGLU_DOWN] global_max_abs_err=%.3e (limit=1.000e-05)\n", global_max_abs_err);
}

static void test_invalid_inputs() {
    float x[32]{}, rw[64]{}, w_out[2]{}, scales[1]{}, gl[1]{}, out[1]{};
    std::int8_t wi8[32]{};
    w11::BlockQ8_1 q8[1]{};
    std::int32_t idx[2]{};

    check(!w11::route_plan1_q8(nullptr, rw, 2, 32, 1, q8, idx, w_out).ok, "invalid: null act");
    check(!w11::route_plan1_q8(x, rw, 2, 33, 1, q8, idx, w_out).ok, "invalid: hidden % 32 != 0");
    check(!w11::route_plan1_q8(x, rw, 2, 32, 3, q8, idx, w_out).ok, "invalid: top_k > num_experts");
    check(!w11::hip_i8row_swiglu_down_scale(nullptr, x, wi8, scales, gl, out, 1, 32).ok,
          "invalid: null gate");
    check(!w11::hip_i8row_swiglu_down_scale(x, x, wi8, scales, gl, out, 0, 32).ok,
          "invalid: out_dim=0");
}

int main() {
    std::printf("=== Wave 11 Track 2: No sh_fork + Fused Router Q8_1 + SwiGLU Down Scale ===\n");
    test_env_gate_and_schedule();
    test_dot4_i8_exact();
    test_route_plan1_q8_bit_exact();
    test_swiglu_down_scale_parity();
    test_invalid_inputs();
    std::printf("=== Summary: %d passed, %d failed ===\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
