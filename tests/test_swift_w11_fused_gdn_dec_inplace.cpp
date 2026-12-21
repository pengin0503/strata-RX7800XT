// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_swift_w11_fused_gdn_dec_inplace.cpp
// Unit tests for Wave 11 Track 3:
//   swift_w11_fused_gdn_dec_inplace_gfx1101.hpp

#include "swift_w11_fused_gdn_dec_inplace_gfx1101.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace w11 = strata::kernels::swift_w11_fused_gdn_dec_inplace;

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
// Independent Unfused Reference Implementation (5 separate stages per token)
// ============================================================================
struct RefOutputs {
    std::vector<float>          state;
    std::vector<float>          conv_state;
    std::vector<float>          out_f32;
    std::vector<w11::BlockQ8_1> out_q8_1;
};

static RefOutputs run_unfused_reference(
    const w11::GdnDecParams& p,
    const std::vector<float>& qkv_in,
    const std::vector<float>& conv_weight,
    const std::vector<float>& conv_bias,
    const std::vector<float>& conv_state_in,
    const std::vector<float>& alpha_proj,
    const std::vector<float>& beta_proj,
    const std::vector<float>& dt_bias,
    const std::vector<float>& a_log,
    const std::vector<float>& z_gate,
    const std::vector<float>& rms_weight,
    const std::vector<float>& state_in) {
    const int K   = p.conv_kernel;
    const int Km1 = K - 1;
    const int nk  = p.num_k_heads;
    const int nv  = p.num_v_heads;
    const int dk  = p.head_k_dim;
    const int dv  = p.head_v_dim;
    const int T   = p.n_tokens;
    const int grp = nv / nk;

    const int q_dim = nk * dk;
    const int k_dim = nk * dk;
    const int v_dim = nv * dv;
    const int conv_ch = q_dim + k_dim + v_dim;
    const int v_blocks_per_head = dv / 32;
    const float q_scale = (p.q_scale > 0.0f) ? p.q_scale : (1.0f / std::sqrt(static_cast<float>(dk)));

    RefOutputs ref;
    ref.state      = state_in;
    ref.conv_state = conv_state_in;
    ref.out_f32.assign(static_cast<std::size_t>(T) * v_dim, 0.0f);
    ref.out_q8_1.assign(static_cast<std::size_t>(T) * nv * v_blocks_per_head, w11::BlockQ8_1{});

    auto sigmoid = [](float x) -> float {
        return 1.0f / (1.0f + std::exp(-x));
    };
    auto silu = [&](float x) -> float {
        return x * sigmoid(x);
    };
    auto softplus = [](float x) -> float {
        return (x > 20.0f) ? x : std::log1p(std::exp(x));
    };

    for (int t = 0; t < T; ++t) {
        // Stage 1: causal conv1d + SiLU across all channels
        std::vector<float> conv_out(conv_ch, 0.0f);
        for (int c = 0; c < conv_ch; ++c) {
            float acc = conv_bias[c];
            for (int j = 0; j < Km1; ++j) {
                acc += ref.conv_state[c * Km1 + j] * conv_weight[c * K + j];
            }
            const float x_cur = qkv_in[t * conv_ch + c];
            acc += x_cur * conv_weight[c * K + Km1];
            conv_out[c] = silu(acc);
            for (int j = 0; j < Km1 - 1; ++j) {
                ref.conv_state[c * Km1 + j] = ref.conv_state[c * Km1 + j + 1];
            }
            if (Km1 > 0) {
                ref.conv_state[c * Km1 + Km1 - 1] = x_cur;
            }
        }

        // Stage 2: L2 norm on Q and K heads
        std::vector<float> q_all(q_dim, 0.0f);
        std::vector<float> k_all(k_dim, 0.0f);
        for (int hk = 0; hk < nk; ++hk) {
            float q_sq = 0.0f, k_sq = 0.0f;
            for (int d = 0; d < dk; ++d) {
                const float qv = conv_out[hk * dk + d];
                const float kv = conv_out[q_dim + hk * dk + d];
                q_sq += qv * qv;
                k_sq += kv * kv;
            }
            const float qn = std::sqrt(q_sq + p.l2_eps);
            const float kn = std::sqrt(k_sq + p.l2_eps);
            for (int d = 0; d < dk; ++d) {
                q_all[hk * dk + d] = conv_out[hk * dk + d] / qn;
                k_all[hk * dk + d] = conv_out[q_dim + hk * dk + d] / kn;
            }
        }

        // Stage 3: Alpha/beta gate projections + GDN state recurrence
        std::vector<float> y_all(v_dim, 0.0f);
        for (int hv = 0; hv < nv; ++hv) {
            const int hk = hv / grp;
            const float g    = -std::exp(a_log[hv]) * softplus(alpha_proj[t * nv + hv] + dt_bias[hv]);
            const float beta = sigmoid(beta_proj[t * nv + hv]);
            const float decay = std::exp(g);

            float* S_h = ref.state.data() + static_cast<std::size_t>(hv) * dv * dk;
            for (int r = 0; r < dv; ++r) {
                float* row = S_h + static_cast<std::size_t>(r) * dk;
                for (int d = 0; d < dk; ++d) {
                    row[d] *= decay;
                }
                float stk = 0.0f;
                for (int d = 0; d < dk; ++d) {
                    stk += row[d] * k_all[hk * dk + d];
                }
                const float v_val = conv_out[q_dim + k_dim + hv * dv + r];
                const float delta = (v_val - stk) * beta;
                for (int d = 0; d < dk; ++d) {
                    row[d] += delta * k_all[hk * dk + d];
                }
                float yr = 0.0f;
                for (int d = 0; d < dk; ++d) {
                    yr += row[d] * q_all[hk * dk + d];
                }
                y_all[hv * dv + r] = yr * q_scale;
            }
        }

        // Stage 4: Gated RMSNorm
        for (int hv = 0; hv < nv; ++hv) {
            float sq = 0.0f;
            for (int r = 0; r < dv; ++r) {
                const float v = y_all[hv * dv + r];
                sq += v * v;
            }
            const float rms = std::sqrt(sq / static_cast<float>(dv) + p.rms_eps);
            for (int r = 0; r < dv; ++r) {
                const std::size_t idx = static_cast<std::size_t>(t) * v_dim + hv * dv + r;
                ref.out_f32[idx] = (y_all[hv * dv + r] / rms * rms_weight[r]) * silu(z_gate[idx]);
            }
        }

        // Stage 5: Q8_1 quantization
        for (int hv = 0; hv < nv; ++hv) {
            for (int b = 0; b < v_blocks_per_head; ++b) {
                const float* src = ref.out_f32.data() + static_cast<std::size_t>(t) * v_dim + hv * dv + b * 32;
                w11::BlockQ8_1 blk{};
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    amax = std::max(amax, std::fabs(src[i]));
                }
                if (amax > 0.0f) {
                    const float d = amax / 127.0f;
                    int qsum = 0;
                    for (int i = 0; i < 32; ++i) {
                        const long qi = std::lrintf(src[i] * (127.0f / amax));
                        const auto q8 = static_cast<std::int8_t>(std::clamp(qi, -127L, 127L));
                        blk.qs[i] = q8;
                        qsum += static_cast<int>(q8);
                    }
                    blk.d_bits = w11::fp32_to_fp16_rne_safe(d);
                    blk.s_bits = w11::fp32_to_fp16_rne_safe(d * static_cast<float>(qsum));
                }
                ref.out_q8_1[(static_cast<std::size_t>(t) * nv + hv) * v_blocks_per_head + b] = blk;
            }
        }
    }

    return ref;
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9f;
    float mx = 0.0f;
    for (std::size_t i = 0u; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

static bool q8_1_exact_match(
    const std::vector<w11::BlockQ8_1>& a,
    const std::vector<w11::BlockQ8_1>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0u; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(w11::BlockQ8_1)) != 0) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// Tests
// ============================================================================
static void test_constants_and_layout() {
    static_assert(sizeof(w11::BlockQ8_1) == 36u, "BlockQ8_1 must be 36 B");
    static_assert(w11::kThreadsPerCta == 512, "Single CTA must be 512 threads");
    static_assert(w11::kWavesPerCta == 16, "Single CTA must be 16 Wave32 waves");
    static_assert(w11::kScratchBytes == 0u, "SCR must be 0 B");
    static_assert(w11::kNoCaptureAlloc, "Capture-time allocation must be 0");
    check(w11::kWaveSize == 32, "const: Wave32");
    check(w11::kQ8_1BlockBytes == 36u, "const: Q8_1 block size 36 B");
}

static void test_env_gate() {
    unsetenv("STRATA_SWIFT_W11_FUSED_GDN_DEC_INPLACE");
    check(w11::env_enabled() == true, "env: unset defaults to ON");

    setenv("STRATA_SWIFT_W11_FUSED_GDN_DEC_INPLACE", "", 1);
    check(w11::env_enabled() == true, "env: empty defaults to ON");

    setenv("STRATA_SWIFT_W11_FUSED_GDN_DEC_INPLACE", "1", 1);
    check(w11::env_enabled() == true, "env: '1' enables");

    setenv("STRATA_SWIFT_W11_FUSED_GDN_DEC_INPLACE", "0", 1);
    check(w11::env_enabled() == false, "env: '0' disables");

    unsetenv("STRATA_SWIFT_W11_FUSED_GDN_DEC_INPLACE");
}

struct Fixtures {
    w11::GdnDecParams params{};
    std::vector<float> qkv_in;
    std::vector<float> conv_weight;
    std::vector<float> conv_bias;
    std::vector<float> conv_state_in;
    std::vector<float> alpha_proj;
    std::vector<float> beta_proj;
    std::vector<float> dt_bias;
    std::vector<float> a_log;
    std::vector<float> z_gate;
    std::vector<float> rms_weight;
    std::vector<float> state_in;
};

static Fixtures make_fixtures(int nk, int nv, int dk, int dv, int K, int T, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> wdist(0.5f, 1.5f);
    auto fill = [&](std::vector<float>& v, float scale = 1.0f) {
        for (auto& x : v) x = dist(rng) * scale;
    };

    Fixtures f;
    f.params.num_k_heads = nk;
    f.params.num_v_heads = nv;
    f.params.head_k_dim  = dk;
    f.params.head_v_dim  = dv;
    f.params.conv_kernel = K;
    f.params.n_tokens    = T;
    f.params.rms_eps     = 1e-6f;
    f.params.l2_eps      = 1e-6f;

    const int conv_ch = (2 * nk * dk) + (nv * dv);
    f.qkv_in.resize(static_cast<std::size_t>(T) * conv_ch);
    f.conv_weight.resize(static_cast<std::size_t>(conv_ch) * K);
    f.conv_bias.resize(conv_ch);
    f.conv_state_in.resize(static_cast<std::size_t>(conv_ch) * (K - 1));
    f.alpha_proj.resize(static_cast<std::size_t>(T) * nv);
    f.beta_proj.resize(static_cast<std::size_t>(T) * nv);
    f.dt_bias.resize(nv);
    f.a_log.resize(nv);
    f.z_gate.resize(static_cast<std::size_t>(T) * nv * dv);
    f.rms_weight.resize(dv);
    f.state_in.resize(static_cast<std::size_t>(nv) * dv * dk);

    fill(f.qkv_in);
    fill(f.conv_weight, 0.4f);
    fill(f.conv_bias, 0.1f);
    fill(f.conv_state_in, 0.3f);
    fill(f.alpha_proj, 1.0f);
    fill(f.beta_proj, 1.0f);
    fill(f.dt_bias, 0.2f);
    fill(f.a_log, 0.5f);
    fill(f.z_gate, 1.2f);
    for (auto& x : f.rms_weight) x = wdist(rng);
    fill(f.state_in, 0.25f);
    return f;
}

static void test_multistep_parity_and_rollback_safety() {
    unsetenv("STRATA_SWIFT_W11_FUSED_GDN_DEC_INPLACE");
    auto f = make_fixtures(/*nk=*/2, /*nv=*/4, /*dk=*/64, /*dv=*/64, /*K=*/4, /*T=*/4, 20261221u);
    f.params.gdn_in_place = true;  // T=4 > 1 must NOT commit in place!

    const auto ref = run_unfused_reference(
        f.params, f.qkv_in, f.conv_weight, f.conv_bias, f.conv_state_in,
        f.alpha_proj, f.beta_proj, f.dt_bias, f.a_log, f.z_gate, f.rms_weight, f.state_in);

    // 1. Aliased buffers with T > 1 must be rejected for rollback safety.
    std::vector<float> dummy_out(ref.out_f32.size(), 0.0f);
    std::vector<w11::BlockQ8_1> dummy_q8(ref.out_q8_1.size());
    std::vector<float> state_copy = f.state_in;
    std::vector<float> conv_copy  = f.conv_state_in;
    const bool rejected_aliased = !w11::fused_gdn_dec_inplace_step(
        f.params, f.qkv_in.data(), f.conv_weight.data(), f.conv_bias.data(),
        conv_copy.data(), f.alpha_proj.data(), f.beta_proj.data(),
        f.dt_bias.data(), f.a_log.data(), f.z_gate.data(), f.rms_weight.data(),
        state_copy.data(), state_copy.data(), conv_copy.data(),
        dummy_out.data(), dummy_q8.data(), nullptr);
    check(rejected_aliased, "T>1: rejects aliased in-place buffers");
    check(std::memcmp(state_copy.data(), f.state_in.data(), f.state_in.size() * sizeof(float)) == 0,
          "T>1: rejected call did not mutate state_in");
    check(std::memcmp(conv_copy.data(), f.conv_state_in.data(), f.conv_state_in.size() * sizeof(float)) == 0,
          "T>1: rejected call did not mutate conv_state_in");

    // 2. Non-aliased buffers with T > 1 succeed, keep input untouched, and skip in-place commit flag.
    std::vector<float> state_out(f.state_in.size(), 0.0f);
    std::vector<float> conv_out(f.conv_state_in.size(), 0.0f);
    std::vector<float> out_f32(ref.out_f32.size(), 0.0f);
    std::vector<w11::BlockQ8_1> out_q8(ref.out_q8_1.size());
    w11::GdnDecStats stats{};

    const bool ok = w11::fused_gdn_dec_inplace_step(
        f.params, f.qkv_in.data(), f.conv_weight.data(), f.conv_bias.data(),
        f.conv_state_in.data(), f.alpha_proj.data(), f.beta_proj.data(),
        f.dt_bias.data(), f.a_log.data(), f.z_gate.data(), f.rms_weight.data(),
        f.state_in.data(), state_out.data(), conv_out.data(),
        out_f32.data(), out_q8.data(), &stats);

    const float err_state = max_abs_diff(state_out, ref.state);
    const float err_conv  = max_abs_diff(conv_out, ref.conv_state);
    const float err_out   = max_abs_diff(out_f32, ref.out_f32);
    const bool  q8_ok     = q8_1_exact_match(out_q8, ref.out_q8_1);

    std::printf("[METRIC] T=4 multi-step: max_err_state=%.3e max_err_conv=%.3e max_err_out=%.3e q8_exact=%d\n",
                err_state, err_conv, err_out, q8_ok ? 1 : 0);

    check(ok, "T=4: fused_gdn_dec_inplace_step succeeded");
    check(stats.valid(), "T=4: stats valid");
    check(stats.used_fused_fast_path == true, "T=4: fused fast path active");
    check(stats.in_place_committed == false, "T=4: in_place_committed == false");
    check(stats.commit_graph_launches == 1, "T=4: separate commit graph retained (1 launch)");
    check(stats.gdn_layer_launches == 1, "T=4: 1 fused launch per GDN layer");
    check(stats.scratch_bytes == 0u, "T=4: SCR == 0 B");
    check(err_state <= 1e-5f, "T=4: state_out max_abs_err <= 1e-5");
    check(err_conv <= 1e-5f, "T=4: conv_state_out max_abs_err <= 1e-5");
    check(err_out <= 1e-5f, "T=4: out_f32 max_abs_err <= 1e-5");
    check(q8_ok, "T=4: Q8_1 exact parity");
    check(std::memcmp(state_copy.data(), f.state_in.data(), f.state_in.size() * sizeof(float)) == 0,
          "T=4: input state untouched for rollback safety");
    check(std::memcmp(conv_copy.data(), f.conv_state_in.data(), f.conv_state_in.size() * sizeof(float)) == 0,
          "T=4: input conv_state untouched for rollback safety");
}

static void test_t1_inplace_commit_and_env_disable() {
    unsetenv("STRATA_SWIFT_W11_FUSED_GDN_DEC_INPLACE");
    auto f = make_fixtures(/*nk=*/2, /*nv=*/4, /*dk=*/128, /*dv=*/128, /*K=*/4, /*T=*/1, 987654321u);
    f.params.gdn_in_place = true;

    const auto ref = run_unfused_reference(
        f.params, f.qkv_in, f.conv_weight, f.conv_bias, f.conv_state_in,
        f.alpha_proj, f.beta_proj, f.dt_bias, f.a_log, f.z_gate, f.rms_weight, f.state_in);

    // True in-place update: state_out == state_in, conv_state_out == conv_state_in
    std::vector<float> state_ip = f.state_in;
    std::vector<float> conv_ip  = f.conv_state_in;
    std::vector<float> out_f32(ref.out_f32.size(), 0.0f);
    std::vector<w11::BlockQ8_1> out_q8(ref.out_q8_1.size());
    w11::GdnDecStats stats{};

    const bool ok = w11::fused_gdn_dec_inplace_step(
        f.params, f.qkv_in.data(), f.conv_weight.data(), f.conv_bias.data(),
        conv_ip.data(), f.alpha_proj.data(), f.beta_proj.data(),
        f.dt_bias.data(), f.a_log.data(), f.z_gate.data(), f.rms_weight.data(),
        state_ip.data(), state_ip.data(), conv_ip.data(),
        out_f32.data(), out_q8.data(), &stats);

    const float err_state = max_abs_diff(state_ip, ref.state);
    const float err_conv  = max_abs_diff(conv_ip, ref.conv_state);
    const float err_out   = max_abs_diff(out_f32, ref.out_f32);
    const bool  q8_ok     = q8_1_exact_match(out_q8, ref.out_q8_1);

    std::printf("[METRIC] T=1 in-place:   max_err_state=%.3e max_err_conv=%.3e max_err_out=%.3e q8_exact=%d launches=%d commit_launches=%d\n",
                err_state, err_conv, err_out, q8_ok ? 1 : 0, stats.gdn_layer_launches, stats.commit_graph_launches);

    check(ok, "T=1 in-place: step succeeded");
    check(stats.valid(), "T=1 in-place: stats valid");
    check(stats.cta_threads == 512, "T=1 in-place: CTA 512 threads");
    check(stats.waves_per_cta == 16, "T=1 in-place: 16 Wave32 waves");
    check(stats.in_place_committed == true, "T=1 in-place: in_place_committed == true");
    check(stats.commit_graph_launches == 0, "T=1 in-place: commit graph skipped (0 launches)");
    check(stats.gdn_layer_launches == 1, "T=1 in-place: 1 fused launch per layer");
    check(stats.total_launches == 1, "T=1 in-place: total 1 launch");
    check(stats.scratch_bytes == 0u, "T=1 in-place: SCR == 0 B");
    check(err_state <= 1e-5f, "T=1 in-place: state max_abs_err <= 1e-5");
    check(err_conv <= 1e-5f, "T=1 in-place: conv_state max_abs_err <= 1e-5");
    check(err_out <= 1e-5f, "T=1 in-place: out_f32 max_abs_err <= 1e-5");
    check(q8_ok, "T=1 in-place: Q8_1 exact parity");

    // Verify kill switch ("0") disables fused fast path and in-place commit flag
    setenv("STRATA_SWIFT_W11_FUSED_GDN_DEC_INPLACE", "0", 1);
    std::vector<float> state_dis(f.state_in.size(), 0.0f);
    std::vector<float> conv_dis(f.conv_state_in.size(), 0.0f);
    w11::GdnDecStats stats_dis{};
    const bool ok_dis = w11::fused_gdn_dec_inplace_step(
        f.params, f.qkv_in.data(), f.conv_weight.data(), f.conv_bias.data(),
        f.conv_state_in.data(), f.alpha_proj.data(), f.beta_proj.data(),
        f.dt_bias.data(), f.a_log.data(), f.z_gate.data(), f.rms_weight.data(),
        f.state_in.data(), state_dis.data(), conv_dis.data(),
        out_f32.data(), out_q8.data(), &stats_dis);
    unsetenv("STRATA_SWIFT_W11_FUSED_GDN_DEC_INPLACE");

    check(ok_dis, "T=1 env=0: step succeeded");
    check(stats_dis.used_fused_fast_path == false, "T=1 env=0: fast path disabled");
    check(stats_dis.in_place_committed == false, "T=1 env=0: in_place_committed == false");
    check(stats_dis.commit_graph_launches == 1, "T=1 env=0: commit graph retained (1 launch)");
}

int main() {
    test_constants_and_layout();
    test_env_gate();
    test_multistep_parity_and_rollback_safety();
    test_t1_inplace_commit_and_env_disable();

    std::printf("test_swift_w11_fused_gdn_dec_inplace: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
