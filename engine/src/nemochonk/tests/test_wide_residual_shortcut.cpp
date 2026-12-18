// C++20 verification test for upstream ggml-org/llama.cpp#35028
// Wide Residual 3-stream read/write + shortcut_moe_pos1 + relu_clamp(16)^2
// + router_bias_space ("logit" vs "score") + ffn_routed_norm engine.
//
// Compile & run:
//   g++ -std=c++20 -O2 -UNDEBUG -Wall -Wextra -Wconversion -Werror -Iengine/src/nemochonk engine/src/nemochonk/tests/test_wide_residual_shortcut.cpp -o /tmp/test_wide_residual_shortcut && /tmp/test_wide_residual_shortcut

#include "nemochonk_wide_residual_shortcut.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using strata::nemochonk::MoeBranchOutputs;
using strata::nemochonk::RouteTop10Result;
using strata::nemochonk::RouterBiasSpace;
using strata::nemochonk::ShortcutMoeInputs;
using strata::nemochonk::UpstreamRouterConfig;
using strata::nemochonk::WideResidualBlockParams;
using strata::nemochonk::WideResidualState;
using strata::nemochonk::apply_ffn_routed_norm;
using strata::nemochonk::build_relu_clamp_sqr;
using strata::nemochonk::build_relu_clamp_sqr_vec;
using strata::nemochonk::compute_mix_diag;
using strata::nemochonk::compute_write_weight;
using strata::nemochonk::init_wide_residual_streams;
using strata::nemochonk::kDim;
using strata::nemochonk::kMoeNumRoutedExperts;
using strata::nemochonk::kMoeRoutedScale;
using strata::nemochonk::kMoeTopK;
using strata::nemochonk::kSquaredReluTanhClamp;
using strata::nemochonk::kWideResidualStreams;
using strata::nemochonk::read;
using strata::nemochonk::rms_norm;
using strata::nemochonk::route_top10_upstream;
using strata::nemochonk::run_wide_residual_shortcut_block;
using strata::nemochonk::safe_sigmoid;
using strata::nemochonk::write;
using strata::nemochonk::write_from_logits;

int g_failures = 0;

void check(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
  }
}

bool near_f32(float a, float b, float tol) {
  return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= tol;
}

double vec_l2_norm(const std::vector<float>& v) {
  double s = 0.0;
  for (float x : v) {
    s += static_cast<double>(x) * static_cast<double>(x);
  }
  return std::sqrt(s);
}

// -----------------------------------------------------------------------------
// Test 1: 3-stream init, read, and write numerical accuracy at dim = 3072
// -----------------------------------------------------------------------------
void test_three_stream_read_write_accuracy() {
  std::mt19937 rng(35028U);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

  std::vector<float> embd(kDim, 0.0f);
  std::vector<float> rms_w(kDim, 0.0f);
  std::vector<float> update(kDim, 0.0f);
  for (uint32_t d = 0U; d < kDim; ++d) {
    embd[d] = dist(rng);
    rms_w[d] = 0.5f + 0.5f * std::fabs(dist(rng));
    update[d] = dist(rng) * 0.25f;
  }

  // Stream init: repeat embedding across n_stream = 3 streams.
  WideResidualState state = init_wide_residual_streams(embd, kWideResidualStreams);
  check(state.valid(), "state should be valid after init");
  check(state.n_stream == 3U && state.dim == kDim, "state dimensions should be 3 x 3072");
  for (uint32_t s = 0U; s < kWideResidualStreams; ++s) {
    for (uint32_t d = 0U; d < kDim; ++d) {
      check(state.stream_ptr(s)[d] == embd[d], "stream init must repeat embedding verbatim");
    }
  }

  // Perturb each stream distinctly so weighted sum is non-trivial.
  for (uint32_t d = 0U; d < kDim; ++d) {
    state.stream_ptr(0)[d] = embd[d] * 1.1f + 0.05f;
    state.stream_ptr(1)[d] = embd[d] * -0.4f + 0.2f * std::sin(static_cast<float>(d));
    state.stream_ptr(2)[d] = embd[d] * 0.7f - 0.1f * std::cos(static_cast<float>(d));
  }

  const std::array<float, kWideResidualStreams> read_w{0.45f, -0.25f, 0.80f};
  const float eps = 1e-6f;
  const std::vector<float> got_read = read(state, read_w.data(), rms_w.data(), eps);
  check(got_read.size() == kDim, "read output size must equal dim=3072");

  // Independent FP64 reference for read().
  std::vector<double> ref_sum(kDim, 0.0);
  double ref_sq = 0.0;
  for (uint32_t d = 0U; d < kDim; ++d) {
    const double s0 = static_cast<double>(state.stream_ptr(0)[d]);
    const double s1 = static_cast<double>(state.stream_ptr(1)[d]);
    const double s2 = static_cast<double>(state.stream_ptr(2)[d]);
    ref_sum[d] = static_cast<double>(read_w[0]) * s0 +
                 static_cast<double>(read_w[1]) * s1 +
                 static_cast<double>(read_w[2]) * s2;
    ref_sq += ref_sum[d] * ref_sum[d];
  }
  const double ref_inv_rms =
      1.0 / std::sqrt(ref_sq / static_cast<double>(kDim) + static_cast<double>(eps));

  float max_read_err = 0.0f;
  for (uint32_t d = 0U; d < kDim; ++d) {
    const float ref_v = static_cast<float>(ref_sum[d] * ref_inv_rms * static_cast<double>(rms_w[d]));
    max_read_err = std::max(max_read_err, std::fabs(got_read[d] - ref_v));
  }
  check(max_read_err < 1e-5f, "read() max abs error must be < 1e-5f");

  // Test write_from_logits() vs explicit write(mix_diag, write_w).
  const std::array<float, kWideResidualStreams> ret_logits{6.9067547f, 2.0f, -1.5f};
  const std::array<float, kWideResidualStreams> write_logits{0.0f, 1.25f, -0.75f};
  const float max_forget = 0.2f;

  std::array<float, kWideResidualStreams> mix_diag{};
  std::array<float, kWideResidualStreams> write_w{};
  for (uint32_t s = 0U; s < kWideResidualStreams; ++s) {
    mix_diag[s] = compute_mix_diag(ret_logits[s], max_forget);
    write_w[s] = compute_write_weight(write_logits[s]);
    const double expected_m =
        1.0 - static_cast<double>(max_forget) / (1.0 + std::exp(static_cast<double>(ret_logits[s])));
    const double expected_w =
        2.0 / (1.0 + std::exp(-static_cast<double>(write_logits[s])));
    check(near_f32(mix_diag[s], static_cast<float>(expected_m), 1e-6f),
          "compute_mix_diag must match 1 - max_forget * sigmoid(-retention_logit)");
    check(near_f32(write_w[s], static_cast<float>(expected_w), 1e-6f),
          "compute_write_weight must match 2 * sigmoid(write_logit)");
  }

  WideResidualState state_direct = state;
  WideResidualState state_logits = state;
  check(write(state_direct, mix_diag.data(), write_w.data(), update.data()),
        "write() must succeed");
  check(write_from_logits(state_logits, ret_logits.data(), write_logits.data(), max_forget,
                          update.data()),
        "write_from_logits() must succeed");

  float max_write_err = 0.0f;
  for (uint32_t s = 0U; s < kWideResidualStreams; ++s) {
    for (uint32_t d = 0U; d < kDim; ++d) {
      const float expected = mix_diag[s] * state.stream_ptr(s)[d] + write_w[s] * update[d];
      const float got_d = state_direct.stream_ptr(s)[d];
      const float got_l = state_logits.stream_ptr(s)[d];
      max_write_err = std::max(max_write_err, std::fabs(got_d - expected));
      check(got_d == got_l, "write() and write_from_logits() must be bit-identical");
    }
  }
  check(max_write_err < 1e-6f, "write() max abs error must be < 1e-6f");
}

// -----------------------------------------------------------------------------
// Test 2: Diagonal retention stability over 40 blocks (80 writes)
// -----------------------------------------------------------------------------
void test_diagonal_retention_stability_40_blocks() {
  constexpr uint32_t kNumBlocks = 40U;
  std::mt19937 rng(4040U);
  std::normal_distribution<float> norm_dist(0.0f, 0.5f);

  std::vector<float> embd(kDim, 0.0f);
  for (uint32_t d = 0U; d < kDim; ++d) {
    embd[d] = norm_dist(rng);
  }

  // Part A: Pure zero-update retention decay over 40 blocks must match exact product m^40.
  WideResidualState decay_state = init_wide_residual_streams(embd);
  const std::vector<float> zero_update(kDim, 0.0f);
  const std::array<float, kWideResidualStreams> ret_logits{6.9067547f, 4.0f, 1.5f};
  const std::array<float, kWideResidualStreams> write_logits{0.0f, 0.0f, 0.0f};
  const float max_forget = 1.0f;

  std::array<double, kWideResidualStreams> expected_pow{1.0, 1.0, 1.0};
  for (uint32_t b = 0U; b < kNumBlocks; ++b) {
    check(write_from_logits(decay_state, ret_logits.data(), write_logits.data(), max_forget,
                            zero_update.data()),
          "retention decay write must succeed");
    for (uint32_t s = 0U; s < kWideResidualStreams; ++s) {
      expected_pow[s] *= static_cast<double>(compute_mix_diag(ret_logits[s], max_forget));
    }
  }

  for (uint32_t s = 0U; s < kWideResidualStreams; ++s) {
    float max_decay_err = 0.0f;
    for (uint32_t d = 0U; d < kDim; ++d) {
      const float ref = static_cast<float>(expected_pow[s] * static_cast<double>(embd[d]));
      max_decay_err = std::max(max_decay_err, std::fabs(decay_state.stream_ptr(s)[d] - ref));
    }
    check(max_decay_err < 1e-4f, "40-block pure retention decay must match m^40");
    // Stream 0 has retention_logit ~ ln(999) => mix_diag ~ 0.999 => 0.999^40 ~ 0.9608.
    if (s == 0U) {
      check(expected_pow[0] > 0.95 && expected_pow[0] < 0.97,
            "high-retention stream should retain ~96% energy after 40 blocks");
    }
  }

  // Part B: 40 full blocks (attention + MoE) with bounded normalized updates stay stable.
  WideResidualState state = init_wide_residual_streams(embd);
  std::vector<float> unit_norm(kDim, 1.0f);
  const double initial_norm = vec_l2_norm(state.streams);

  for (uint32_t b = 0U; b < kNumBlocks; ++b) {
    WideResidualBlockParams p{};
    p.hc_attn_read = {0.5f, 0.3f, 0.2f};
    p.attn_norm_w = unit_norm.data();
    p.attn_retention_logits = {6.9f, 5.0f, 3.5f};
    p.attn_write_logits = {-2.2f, -2.5f, -2.0f}; // write_w in ~[0.15, 0.24]
    p.hc_moe_read = {0.2f, 0.5f, 0.3f};
    p.ffn_pre_exp_norm_w = unit_norm.data();
    p.hc_ffn_read = {0.3f, 0.2f, 0.5f};
    p.ffn_norm_w = unit_norm.data();
    p.ffn_routed_norm_w = unit_norm.data();
    p.ffn_retention_logits = {6.9f, 5.0f, 3.5f};
    p.ffn_write_logits = {-2.2f, -2.5f, -2.0f};
    p.max_forget = 1.0f;
    p.shortcut_moe_pos1 = true;

    const bool ok = run_wide_residual_shortcut_block(
        state,
        p,
        [](const std::vector<float>& attn_in) {
          std::vector<float> out(attn_in.size(), 0.0f);
          for (std::size_t i = 0; i < attn_in.size(); ++i) {
            out[i] = 0.05f * std::tanh(attn_in[i]);
          }
          return out;
        },
        [](const std::vector<float>& cur, const std::vector<float>& routed_in) {
          MoeBranchOutputs branches;
          branches.routed_out.resize(cur.size(), 0.0f);
          branches.shared_out.resize(cur.size(), 0.0f);
          for (std::size_t i = 0; i < cur.size(); ++i) {
            branches.routed_out[i] = 0.05f * std::tanh(routed_in[i]);
            branches.shared_out[i] = 0.05f * std::tanh(cur[i]);
          }
          return branches;
        });
    check(ok, "40-block stability simulation step must succeed");
  }

  for (float v : state.streams) {
    check(std::isfinite(v), "all 3-stream values must remain finite after 40 blocks");
  }
  const double final_norm = vec_l2_norm(state.streams);
  check(final_norm > 0.1 * initial_norm && final_norm < 50.0 * initial_norm,
        "40-block stream L2 norm must remain well-conditioned (no blowup or collapse)");
}

// -----------------------------------------------------------------------------
// Test 3: shortcut_moe_pos1 causal ordering & ffn_routed_norm
// -----------------------------------------------------------------------------
void test_shortcut_moe_pos1_causal_ordering_and_routed_norm() {
  constexpr uint32_t kTestDim = 64U;
  std::mt19937 rng(9501U);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> embd(kTestDim, 0.0f);
  std::vector<float> attn_norm_w(kTestDim, 1.0f);
  std::vector<float> ffn_pre_exp_norm_w(kTestDim, 1.0f);
  std::vector<float> ffn_norm_w(kTestDim, 1.0f);
  std::vector<float> ffn_routed_norm_w(kTestDim, 1.0f);
  for (uint32_t d = 0U; d < kTestDim; ++d) {
    embd[d] = dist(rng);
    attn_norm_w[d] = 0.8f + 0.4f * std::fabs(dist(rng));
    ffn_pre_exp_norm_w[d] = 0.7f + 0.6f * std::fabs(dist(rng));
    ffn_norm_w[d] = 0.9f + 0.3f * std::fabs(dist(rng));
    ffn_routed_norm_w[d] = 1.5f;
  }

  WideResidualState base_state = init_wide_residual_streams(embd);
  for (uint32_t d = 0U; d < kTestDim; ++d) {
    base_state.stream_ptr(0)[d] += 0.3f * static_cast<float>(d % 5U);
    base_state.stream_ptr(1)[d] -= 0.2f * static_cast<float>(d % 7U);
    base_state.stream_ptr(2)[d] += 0.1f * static_cast<float>(d % 3U);
  }

  WideResidualBlockParams p{};
  p.hc_attn_read = {0.6f, 0.2f, 0.2f};
  p.attn_norm_w = attn_norm_w.data();
  p.attn_retention_logits = {2.0f, 2.0f, 2.0f};
  p.attn_write_logits = {1.0f, 1.0f, 1.0f}; // strong write_w (~1.46)
  p.hc_moe_read = {0.1f, 0.7f, 0.2f};
  p.ffn_pre_exp_norm_w = ffn_pre_exp_norm_w.data();
  p.hc_ffn_read = {0.25f, 0.25f, 0.5f};
  p.ffn_norm_w = ffn_norm_w.data();
  p.ffn_routed_norm_w = ffn_routed_norm_w.data();
  p.ffn_retention_logits = {2.0f, 2.0f, 2.0f};
  p.ffn_write_logits = {0.0f, 0.0f, 0.0f};
  p.max_forget = 0.5f;
  p.shortcut_moe_pos1 = true;

  // Expected shortcut computed directly BEFORE attention runs.
  const std::vector<float> expected_shortcut =
      read(base_state, p.hc_moe_read.data(), p.ffn_pre_exp_norm_w, p.rms_eps);

  // Run A: Attention returns zeros.
  WideResidualState state_a = base_state;
  ShortcutMoeInputs inputs_a{};
  std::vector<float> routed_seen_a;
  std::vector<float> shared_seen_a;
  const bool ok_a = run_wide_residual_shortcut_block(
      state_a,
      p,
      [](const std::vector<float>& attn_in) {
        return std::vector<float>(attn_in.size(), 0.0f);
      },
      [&](const std::vector<float>& cur, const std::vector<float>& routed_in) {
        shared_seen_a = cur;
        routed_seen_a = routed_in;
        MoeBranchOutputs out;
        out.routed_out = routed_in;
        out.shared_out = cur;
        return out;
      },
      &inputs_a);
  check(ok_a, "shortcut_moe_pos1 run A must succeed");

  // Run B: Attention returns a huge perturbation that heavily mutates all 3 streams.
  WideResidualState state_b = base_state;
  ShortcutMoeInputs inputs_b{};
  std::vector<float> routed_seen_b;
  std::vector<float> shared_seen_b;
  const bool ok_b = run_wide_residual_shortcut_block(
      state_b,
      p,
      [](const std::vector<float>& attn_in) {
        std::vector<float> huge(attn_in.size(), 0.0f);
        for (std::size_t i = 0; i < attn_in.size(); ++i) {
          huge[i] = 1000.0f * std::sin(static_cast<float>(i) * 0.37f + 0.5f);
        }
        return huge;
      },
      [&](const std::vector<float>& cur, const std::vector<float>& routed_in) {
        shared_seen_b = cur;
        routed_seen_b = routed_in;
        MoeBranchOutputs out;
        out.routed_out = routed_in;
        out.shared_out = cur;
        return out;
      },
      &inputs_b);
  check(ok_b, "shortcut_moe_pos1 run B must succeed");

  // Causal ordering proof:
  //   1) routed_in (shortcut) MUST be bit-identical between Run A and Run B,
  //      and bit-identical to pre-attention read(base_state, hc_moe_read, ffn_pre_exp_norm).
  check(routed_seen_a == expected_shortcut,
        "routed_in (shortcut) must match pre-attention read(streams, hc_moe_read, ffn_pre_exp_norm)");
  check(routed_seen_a == routed_seen_b,
        "shortcut_moe_pos1 must be completely unaffected by attention/GDP write");

  //   2) cur (shared_expert input) MUST differ significantly between Run A and Run B.
  float max_cur_diff = 0.0f;
  for (uint32_t d = 0U; d < kTestDim; ++d) {
    max_cur_diff = std::max(max_cur_diff, std::fabs(shared_seen_a[d] - shared_seen_b[d]));
  }
  check(max_cur_diff > 0.5f,
        "cur (shared_expert input) must reflect attention/GDP write");

  // Verify shortcut_moe_pos1 = false passes cur to both routed and shared branches.
  WideResidualBlockParams p_no_shortcut = p;
  p_no_shortcut.shortcut_moe_pos1 = false;
  WideResidualState state_c = base_state;
  ShortcutMoeInputs inputs_c{};
  const bool ok_c = run_wide_residual_shortcut_block(
      state_c,
      p_no_shortcut,
      [](const std::vector<float>& attn_in) {
        return std::vector<float>(attn_in.size(), 5.0f);
      },
      [](const std::vector<float>& cur, const std::vector<float>& routed_in) {
        check(cur == routed_in, "when shortcut_moe_pos1=false, routed_in must equal cur");
        return MoeBranchOutputs{routed_in, cur};
      },
      &inputs_c);
  check(ok_c, "non-shortcut run must succeed");
  check(inputs_c.cur == inputs_c.shortcut, "captured cur and shortcut must match when disabled");

  // Verify ffn_routed_norm RMS scaling directly.
  std::vector<float> routed_vec(kTestDim, 4.0f);
  check(apply_ffn_routed_norm(routed_vec.data(), ffn_routed_norm_w.data(), kTestDim, 1e-6f),
        "apply_ffn_routed_norm must succeed");
  // Constant 4.0 vector has RMS = 4.0 -> normalized = 1.0 -> scaled by 1.5 -> ~1.5.
  for (float v : routed_vec) {
    check(near_f32(v, 1.5f, 1e-5f), "ffn_routed_norm must RMS-normalize and apply weight");
  }
}

// -----------------------------------------------------------------------------
// Test 4: relu_clamp(16)^2 bounds [0, 256] including huge inputs (1e6, -1e6)
// -----------------------------------------------------------------------------
void test_relu_clamp_sqr_bounds() {
  const std::vector<float> test_inputs = {
      -std::numeric_limits<float>::infinity(),
      -1e6f,
      -1e3f,
      -16.0f,
      -1.0f,
      -1e-6f,
      0.0f,
      1e-6f,
      1.0f,
      4.0f,
      8.0f,
      16.0f,
      32.0f,
      100.0f,
      1e3f,
      1e6f,
      std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::quiet_NaN(),
  };

  for (float x : test_inputs) {
    const float y = build_relu_clamp_sqr(x, kSquaredReluTanhClamp);
    check(std::isfinite(y), "build_relu_clamp_sqr output must always be finite");
    check(y >= 0.0f && y <= 256.0f, "build_relu_clamp_sqr(x, 16) must stay strictly in [0, 256]");
  }

  check(build_relu_clamp_sqr(-1e6f) == 0.0f, "relu_clamp(-1e6)^2 must be 0");
  check(build_relu_clamp_sqr(0.0f) == 0.0f, "relu_clamp(0)^2 must be 0");
  check(near_f32(build_relu_clamp_sqr(1e6f), 256.0f, 1e-5f), "relu_clamp(1e6)^2 must be 256");
  check(near_f32(build_relu_clamp_sqr(std::numeric_limits<float>::infinity()), 256.0f, 1e-5f),
        "relu_clamp(+inf)^2 must be 256");
  check(build_relu_clamp_sqr(-std::numeric_limits<float>::infinity()) == 0.0f,
        "relu_clamp(-inf)^2 must be 0");
  check(build_relu_clamp_sqr(std::numeric_limits<float>::quiet_NaN()) == 0.0f,
        "relu_clamp(NaN)^2 must be 0");

  // Exact analytic spot-checks: (16 * tanh(x / 16))^2.
  for (float x : {1.0f, 4.0f, 16.0f, 32.0f}) {
    const double t = 16.0 * std::tanh(static_cast<double>(x) / 16.0);
    const float ref = static_cast<float>(t * t);
    check(near_f32(build_relu_clamp_sqr(x, 16.0f), ref, 1e-4f),
          "build_relu_clamp_sqr must match (16 * tanh(x/16))^2");
  }

  // Monotonicity on [0, 100].
  float prev = 0.0f;
  for (int i = 0; i <= 200; ++i) {
    const float x = static_cast<float>(i) * 0.5f;
    const float cur = build_relu_clamp_sqr(x, 16.0f);
    check(cur >= prev - 1e-6f, "build_relu_clamp_sqr must be non-decreasing on x >= 0");
    prev = cur;
  }

  // Vector helper + custom limit = 8.0f -> [0, 64].
  std::array<float, 4> in_v{-1e6f, 0.0f, 8.0f, 1e6f};
  std::array<float, 4> out_v{};
  build_relu_clamp_sqr_vec(in_v.data(), out_v.data(), in_v.size(), 8.0f);
  check(out_v[0] == 0.0f && out_v[1] == 0.0f && near_f32(out_v[3], 64.0f, 1e-5f),
        "build_relu_clamp_sqr_vec with limit=8 must bound to [0, 64]");
}

// -----------------------------------------------------------------------------
// Test 5: "logit" vs "score" router bias parity & unbiased sigmoid weights
// -----------------------------------------------------------------------------
void test_router_bias_space_logit_vs_score() {
  std::vector<float> logits(kMoeNumRoutedExperts, -5.0f);
  std::vector<float> bias(kMoeNumRoutedExperts, 0.0f);

  // Set experts 0..9 to high logits (2.0..2.9 -> sigmoid in [0.88, 0.95]).
  for (uint32_t e = 0U; e < 10U; ++e) {
    logits[e] = 2.0f + 0.1f * static_cast<float>(e);
    bias[e] = 0.0f;
  }
  // Set expert 100 to moderate logit 0.0 (sigmoid = 0.5) with bias +0.8:
  //   - In "logit" space: selection = 0.0 + 0.8 = 0.8 < 2.0 -> NOT selected!
  //   - In "score" space: selection = 0.5 + 0.8 = 1.3 > 0.95 -> SELECTED #1!
  logits[100] = 0.0f;
  bias[100] = 0.8f;

  // Set expert 200 to logit -0.5 (sigmoid ~ 0.3775) with bias +3.5:
  //   - In "logit" space: selection = -0.5 + 3.5 = 3.0 > 2.9 -> SELECTED #1!
  //   - In "score" space: selection = 0.3775 + 3.5 = 3.8775 -> SELECTED #1!
  logits[200] = -0.5f;
  bias[200] = 3.5f;

  const RouteTop10Result res_logit =
      route_top10_upstream(logits.data(), bias.data(), kMoeNumRoutedExperts, "logit", true,
                           kMoeRoutedScale);
  const RouteTop10Result res_score =
      route_top10_upstream(logits.data(), bias.data(), kMoeNumRoutedExperts, "score", true,
                           kMoeRoutedScale);

  check(res_logit.valid && res_score.valid, "both logit and score routing must succeed");
  check(res_logit.count == kMoeTopK && res_score.count == kMoeTopK, "top-k count must be 10");

  // Verify expert 200 is #1 in both modes, while expert 100 is selected ONLY in "score" mode.
  check(res_logit.expert_ids[0] == 200U, "expert 200 must be #1 in logit space");
  check(res_score.expert_ids[0] == 200U, "expert 200 must be #1 in score space");
  check(res_score.expert_ids[1] == 100U, "expert 100 must be #2 in score space");

  const bool has_100_in_logit =
      std::find(res_logit.expert_ids.begin(), res_logit.expert_ids.end(), 100U) !=
      res_logit.expert_ids.end();
  check(!has_100_in_logit, "expert 100 must NOT be selected in logit space");

  // Verify unbiased sigmoid(logits) is used for expert weights in BOTH modes,
  // and normalized weights sum to routed_scale = 3.16f.
  auto verify_weights = [&](const RouteTop10Result& r, bool normalized, const std::string& tag) {
    double expected_sig_sum = 0.0;
    for (uint32_t i = 0U; i < r.count; ++i) {
      const float expected_sig = safe_sigmoid(logits[r.expert_ids[i]]);
      check(near_f32(r.raw_sigmoids[i], expected_sig, 1e-6f),
            tag + ": raw_sigmoid must be unbiased sigmoid(logits[e])");
      expected_sig_sum += static_cast<double>(expected_sig);
    }
    double w_sum = 0.0;
    for (uint32_t i = 0U; i < r.count; ++i) {
      const double expected_w =
          normalized
              ? (static_cast<double>(r.raw_sigmoids[i]) / expected_sig_sum) *
                    static_cast<double>(kMoeRoutedScale)
              : static_cast<double>(r.raw_sigmoids[i]) * static_cast<double>(kMoeRoutedScale);
      check(near_f32(r.weights[i], static_cast<float>(expected_w), 1e-5f),
            tag + ": expert weight must match unbiased sigmoid formula");
      w_sum += static_cast<double>(r.weights[i]);
    }
    if (normalized) {
      check(near_f32(static_cast<float>(w_sum), kMoeRoutedScale, 1e-4f),
            tag + ": NORMALIZED_SIGMOID weights must sum to routed_scale (3.16)");
    }
  };

  verify_weights(res_logit, true, "logit+norm");
  verify_weights(res_score, true, "score+norm");

  // Unnormalized mode check.
  const RouteTop10Result res_score_unnorm =
      route_top10_upstream(logits.data(), bias.data(), kMoeNumRoutedExperts, "score", false,
                           kMoeRoutedScale);
  check(res_score_unnorm.valid, "unnormalized score routing must succeed");
  verify_weights(res_score_unnorm, false, "score+unnorm");

  // Zero-bias parity: with bias == nullptr (or all 0), "logit" and "score" must select
  // the exact same top-10 experts and identical weights.
  std::mt19937 rng(512U);
  std::uniform_real_distribution<float> ldist(-4.0f, 4.0f);
  for (uint32_t e = 0U; e < kMoeNumRoutedExperts; ++e) {
    logits[e] = ldist(rng);
  }
  const RouteTop10Result z_logit =
      route_top10_upstream(logits.data(), nullptr, kMoeNumRoutedExperts, "logit", true,
                           kMoeRoutedScale);
  const RouteTop10Result z_score =
      route_top10_upstream(logits.data(), nullptr, kMoeNumRoutedExperts, "score", true,
                           kMoeRoutedScale);
  check(z_logit.valid && z_score.valid, "zero-bias routing must succeed");
  check(z_logit.expert_ids == z_score.expert_ids,
        "zero-bias logit and score spaces must select identical top-10 experts");
  for (uint32_t i = 0U; i < kMoeTopK; ++i) {
    check(near_f32(z_logit.weights[i], z_score.weights[i], 1e-6f),
          "zero-bias logit and score weights must match");
  }

  // Invalid router_bias_space string must fail cleanly.
  const RouteTop10Result invalid_space =
      route_top10_upstream(logits.data(), nullptr, kMoeNumRoutedExperts, "invalid_mode");
  check(!invalid_space.valid, "unknown router_bias_space must return invalid result");
}

} // namespace

int main() {
  test_three_stream_read_write_accuracy();
  test_diagonal_retention_stability_40_blocks();
  test_shortcut_moe_pos1_causal_ordering_and_routed_norm();
  test_relu_clamp_sqr_bounds();
  test_router_bias_space_logit_vs_score();

  if (g_failures != 0) {
    std::cerr << "[FAIL] test_wide_residual_shortcut: " << g_failures << " failure(s).\n";
    return 1;
  }
  std::cout << "[PASS] test_wide_residual_shortcut: all upstream llama.cpp#35028 Wide Residual "
               "3-stream + shortcut_moe_pos1 + relu_clamp(16)^2 + router_bias_space + "
               "ffn_routed_norm checks passed.\n";
  return 0;
}
