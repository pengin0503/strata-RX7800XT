// C++20 host verification suite for NemoChonk GDP Householder-3 recurrent replay
// (ggml-org/llama.cpp#35025 + #35028):
//   - Pending ring/slot buffer sizing ((n_rs_seq + 1) * 3) and conv1d [window | pending] (k = 4)
//   - Exact upstream GDP math: L2-norm q/k (eps=1e-6), beta=sigmoid(w_beta(x)),
//     g=clamp(softplus(w_decay(x)+dt_bias)*(-exp(A_log)), ssm_decay_min, 0.0),
//     decay on update 0 (g zero-padded for updates 1..2), state read on update 2,
//     per-head RMSNorm + ssm_norm + silu(wo_gate(x))
//   - Partial MTP rollback (draft 3 tokens, accept 0, 1, 2, or 3 tokens, then continue decoding)
//     against direct sequential non-speculative reference:
//     max_abs_diff < 5e-6f, checkpoint_restores == 0, exact n_rep * 3 replay count,
//     and exact conv1d window alignment after rollback
//   - Multi-round ring-buffer wrap-around stress test and GQA head grouping test

#include "nemochonk_gdp_replay.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using strata::nemochonk::GdpLayerWeights;
using strata::nemochonk::GdpRecurrentReplayLayer;
using strata::nemochonk::GdpReplayConfig;

constexpr float kMaxAbsDiffTol = 5.0e-6f;

int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_failures;
  }
}

float det_val(uint32_t seed) {
  uint32_t x = seed * 747796405U + 2891336453U;
  x = ((x >> ((x >> 28U) + 4U)) ^ x) * 277803737U;
  x = (x >> 22U) ^ x;
  return (static_cast<float>(x & 0xFFFFU) / 32767.5f) - 1.0f;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) {
    return 1.0e9f;
  }
  float m = 0.0f;
  for (size_t i = 0U; i < a.size(); ++i) {
    const float d = std::fabs(a[i] - b[i]);
    if (d > m) {
      m = d;
    }
  }
  return m;
}

struct OwnedWeights {
  std::vector<float> conv_weight;
  std::vector<float> conv_bias;
  std::vector<float> w_q;
  std::vector<float> w_k;
  std::vector<float> w_v;
  std::vector<float> w_beta;
  std::vector<float> w_decay;
  std::vector<float> dt_bias;
  std::vector<float> a_log;
  std::vector<float> wo_gate;
  std::vector<float> ssm_norm;
  std::vector<float> w_out;

  static OwnedWeights make_deterministic(const GdpReplayConfig& cfg, uint32_t seed_base) {
    OwnedWeights ow;
    const size_t dim = cfg.dim;
    const size_t n_qk = cfg.num_qk_heads;
    const size_t n_v = cfg.num_v_heads;
    const size_t qk_dim = cfg.qk_dim;
    const size_t v_dim = cfg.v_dim;
    const size_t n_upd = cfg.n_upd;

    auto fill = [&](std::vector<float>& vec, size_t n, float scale, uint32_t salt) {
      vec.resize(n);
      for (size_t i = 0U; i < n; ++i) {
        vec[i] = scale * det_val(seed_base + salt * 131071U + static_cast<uint32_t>(i));
      }
    };

    fill(ow.conv_weight, dim * cfg.conv_kernel, 0.35f, 1U);
    fill(ow.conv_bias, dim, 0.05f, 2U);
    fill(ow.w_q, n_qk * qk_dim * dim, 0.25f, 3U);
    fill(ow.w_k, n_upd * n_qk * qk_dim * dim, 0.25f, 4U);
    fill(ow.w_v, n_upd * n_v * v_dim * dim, 0.25f, 5U);
    fill(ow.w_beta, n_upd * n_v * dim, 0.40f, 6U);
    fill(ow.w_decay, n_v * dim, 0.30f, 7U);
    fill(ow.dt_bias, n_v, 0.20f, 8U);
    fill(ow.a_log, n_v, 0.50f, 9U);
    fill(ow.wo_gate, n_v * v_dim * dim, 0.30f, 10U);
    ow.ssm_norm.resize(v_dim);
    for (size_t i = 0U; i < v_dim; ++i) {
      ow.ssm_norm[i] = 1.0f + 0.15f * det_val(seed_base + 11U * 131071U + static_cast<uint32_t>(i));
    }
    fill(ow.w_out, dim * n_v * v_dim, 0.20f, 12U);
    return ow;
  }

  GdpLayerWeights view() const noexcept {
    GdpLayerWeights w{};
    w.conv_weight = conv_weight.data();
    w.conv_bias = conv_bias.data();
    w.w_q = w_q.data();
    w.w_k = w_k.data();
    w.w_v = w_v.data();
    w.w_beta = w_beta.data();
    w.w_decay = w_decay.data();
    w.dt_bias = dt_bias.data();
    w.a_log = a_log.data();
    w.wo_gate = wo_gate.data();
    w.ssm_norm = ssm_norm.data();
    w.w_out = w_out.data();
    return w;
  }
};

std::vector<float> make_tokens(uint32_t count, uint32_t dim, uint32_t seed_base) {
  std::vector<float> xs(static_cast<size_t>(count) * dim, 0.0f);
  for (size_t i = 0U; i < xs.size(); ++i) {
    xs[i] = 0.65f * det_val(seed_base + static_cast<uint32_t>(i) * 17U + 3U);
  }
  return xs;
}

GdpReplayConfig make_small_cfg(uint32_t n_rs_seq = 3U,
                               uint32_t num_qk_heads = 4U,
                               uint32_t num_v_heads = 4U) {
  GdpReplayConfig cfg{};
  cfg.dim = 24U;
  cfg.num_qk_heads = num_qk_heads;
  cfg.num_v_heads = num_v_heads;
  cfg.qk_dim = 16U;
  cfg.v_dim = 8U;
  cfg.conv_kernel = 4U;
  cfg.n_upd = 3U;
  cfg.n_rs_seq = n_rs_seq;
  cfg.l2_norm_eps = 1.0e-6f;
  cfg.rms_norm_eps = 1.0e-6f;
  cfg.ssm_decay_min = -15.0f;
  cfg.conv_apply_silu = true;
  return cfg;
}

void test_buffer_sizing_and_guards() {
  const GdpReplayConfig cfg = make_small_cfg(/*n_rs_seq=*/3U);
  GdpRecurrentReplayLayer layer(cfg);
  check(layer.is_valid(), "layer is valid");
  check(layer.max_pending_tokens() == 4U, "max_pending_tokens == n_rs_seq + 1");
  check(layer.max_pending_updates() == 12U, "max_pending_updates == (n_rs_seq + 1) * 3");
  check(layer.pk_buffer().size() == 12U * cfg.num_qk_heads * cfg.qk_dim, "pk buffer size");
  check(layer.pv_buffer().size() == 12U * cfg.num_v_heads * cfg.v_dim, "pv buffer size");
  check(layer.pgb_buffer().size() == 12U * cfg.num_v_heads * 2U, "pgb buffer size");
  check(layer.conv_window().size() == (cfg.conv_kernel - 1U) * cfg.dim, "conv_window size");
  check(layer.checkpoint_restores() == 0ULL, "initial checkpoint_restores == 0");

  const OwnedWeights ow = OwnedWeights::make_deterministic(cfg, 100U);
  const GdpLayerWeights w = ow.view();
  const std::vector<float> xs = make_tokens(5U, cfg.dim, 200U);
  std::vector<float> ys(5U * cfg.dim, 0.0f);

  // Invalid draft counts must fail cleanly
  check(!layer.step_speculative(xs.data(), 0U, w, ys.data()), "n_draft == 0 rejected");
  check(!layer.step_speculative(xs.data(), 5U, w, ys.data()), "n_draft > n_rs_seq + 1 rejected");
  check(!layer.replay_accepted(1U), "replay_accepted > pending rejected");

  // Valid speculative call followed by double-speculative guard
  check(layer.step_speculative(xs.data(), 2U, w, ys.data()), "valid step_speculative(2)");
  check(layer.pending_tokens() == 2U, "pending_tokens == 2");
  check(layer.pending_updates() == 6U, "pending_updates == 6");
  check(!layer.step_speculative(xs.data(), 1U, w, ys.data()), "nested step_speculative rejected");
  check(!layer.step_sequential(xs.data(), w, ys.data()), "sequential while pending rejected");
  check(!layer.replay_accepted(3U), "replay_accepted(3) > pending(2) rejected");
  check(layer.discard_pending(), "discard_pending succeeds");
  check(layer.pending_tokens() == 0U, "pending_tokens == 0 after discard");
  check(layer.checkpoint_restores() == 0ULL, "checkpoint_restores still 0");

  std::printf("[PASS] test_buffer_sizing_and_guards\n");
}

void test_upstream_gdp_math_invariants() {
  const GdpReplayConfig cfg = make_small_cfg(/*n_rs_seq=*/3U);
  GdpRecurrentReplayLayer layer(cfg);
  const OwnedWeights ow = OwnedWeights::make_deterministic(cfg, 300U);
  const GdpLayerWeights w = ow.view();

  const std::vector<float> draft_x = make_tokens(2U, cfg.dim, 400U);
  std::vector<float> draft_y(2U * cfg.dim, 0.0f);

  check(layer.step_speculative(draft_x.data(), 2U, w, draft_y.data()),
        "step_speculative for math check");

  // Verify decay clamping & zero-padding on updates 1..2, and beta = sigmoid(...) in (0, 1)
  for (uint32_t t = 0U; t < 2U; ++t) {
    for (uint32_t h = 0U; h < cfg.num_v_heads; ++h) {
      float g0 = 1.0f;
      float b0 = -1.0f;
      float g1 = 1.0f;
      float b1 = -1.0f;
      float g2 = 1.0f;
      float b2 = -1.0f;
      check(layer.peek_pending_gb(t, 0U, h, &g0, &b0), "peek u=0");
      check(layer.peek_pending_gb(t, 1U, h, &g1, &b1), "peek u=1");
      check(layer.peek_pending_gb(t, 2U, h, &g2, &b2), "peek u=2");

      check(g0 >= cfg.ssm_decay_min && g0 <= 0.0f, "g on update 0 clamped in [ssm_decay_min, 0]");
      check(g1 == 0.0f, "g zero-padded on update 1");
      check(g2 == 0.0f, "g zero-padded on update 2");

      check(b0 > 0.0f && b0 < 1.0f, "beta on update 0 in (0, 1)");
      check(b1 > 0.0f && b1 < 1.0f, "beta on update 1 in (0, 1)");
      check(b2 > 0.0f && b2 < 1.0f, "beta on update 2 in (0, 1)");
    }
  }

  // Verify L2-norm of stored keys pk is ~1.0 (since eps = 1e-6)
  for (uint32_t u_slot = 0U; u_slot < 2U * cfg.n_upd; ++u_slot) {
    for (uint32_t h = 0U; h < cfg.num_qk_heads; ++h) {
      const size_t base =
          (static_cast<size_t>(u_slot) * cfg.num_qk_heads + h) * cfg.qk_dim;
      double norm_sq = 0.0;
      for (uint32_t d = 0U; d < cfg.qk_dim; ++d) {
        const double v = static_cast<double>(layer.pk_buffer()[base + d]);
        norm_sq += v * v;
      }
      const float norm = static_cast<float>(std::sqrt(norm_sq));
      check(norm > 0.99f && norm <= 1.0f + 1.0e-5f, "stored pk is L2-normalized");
    }
  }

  // Verify extreme decay input clamps cleanly at ssm_decay_min
  const float clamped_low =
      strata::nemochonk::detail::compute_gdp_decay_g(500.0f, 10.0f, 5.0f, cfg.ssm_decay_min);
  const float clamped_zero =
      strata::nemochonk::detail::compute_gdp_decay_g(-500.0f, 0.0f, 0.0f, cfg.ssm_decay_min);
  check(clamped_low == cfg.ssm_decay_min, "extreme positive decay clamps to ssm_decay_min");
  check(clamped_zero <= 0.0f && clamped_zero >= -1.0e-6f, "extreme negative decay approaches 0.0");

  check(layer.discard_pending(), "cleanup pending");
  std::printf("[PASS] test_upstream_gdp_math_invariants\n");
}

void test_partial_mtp_rollback_case(uint32_t n_rep) {
  constexpr uint32_t kPrefillTokens = 5U;
  constexpr uint32_t kDraftTokens = 3U;
  constexpr uint32_t kContinueTokens = 6U;

  const GdpReplayConfig cfg = make_small_cfg(/*n_rs_seq=*/3U);
  const OwnedWeights ow = OwnedWeights::make_deterministic(cfg, 1000U + n_rep * 97U);
  const GdpLayerWeights w = ow.view();

  const std::vector<float> prefill_x = make_tokens(kPrefillTokens, cfg.dim, 2000U + n_rep);
  const std::vector<float> draft_x = make_tokens(kDraftTokens, cfg.dim, 3000U + n_rep);
  const std::vector<float> cont_x = make_tokens(kContinueTokens, cfg.dim, 4000U + n_rep);

  GdpRecurrentReplayLayer replay_layer(cfg);
  GdpRecurrentReplayLayer ref_layer(cfg);

  std::vector<float> y_rep(cfg.dim, 0.0f);
  std::vector<float> y_ref(cfg.dim, 0.0f);

  // 1. Identical prefill on both layers
  for (uint32_t t = 0U; t < kPrefillTokens; ++t) {
    const float* xt = prefill_x.data() + static_cast<size_t>(t) * cfg.dim;
    check(replay_layer.step_sequential(xt, w, y_rep.data()), "replay prefill step");
    check(ref_layer.step_sequential(xt, w, y_ref.data()), "ref prefill step");
    check(max_abs_diff(y_rep, y_ref) == 0.0f, "prefill output exact match");
  }

  // Snapshot pre-speculative committed state and conv window only for test verification
  const std::vector<float> pre_spec_state = replay_layer.state();
  const std::vector<float> pre_spec_conv = replay_layer.conv_window();

  // 2. Speculative draft of 3 tokens (each = 3 updates)
  std::vector<float> spec_y(static_cast<size_t>(kDraftTokens) * cfg.dim, 0.0f);
  check(replay_layer.step_speculative(draft_x.data(), kDraftTokens, w, spec_y.data()),
        "step_speculative(3)");

  // Committed state and conv window MUST NOT be overwritten during speculative forward pass
  check(max_abs_diff(replay_layer.state(), pre_spec_state) == 0.0f,
        "committed state untouched by step_speculative");
  check(max_abs_diff(replay_layer.conv_window(), pre_spec_conv) == 0.0f,
        "committed conv_window untouched by step_speculative");

  // 3. Partial acceptance of n_rep tokens: replay exactly n_rep * 3 updates in-place
  check(replay_layer.replay_accepted(n_rep), "replay_accepted(n_rep)");

  check(replay_layer.checkpoint_restores() == 0ULL, "checkpoint_restores == 0");
  check(replay_layer.replayed_updates() == (n_rep == kDraftTokens ? 0ULL : static_cast<uint64_t>(n_rep) * 3ULL),
        "replay only partial accept");
  check(replay_layer.accepted_tokens() == static_cast<uint64_t>(kPrefillTokens + n_rep),
        "accepted_tokens == prefill + n_rep");

  // Advance sequential reference by ONLY the n_rep accepted draft tokens, verifying speculative outputs
  for (uint32_t t = 0U; t < n_rep; ++t) {
    const float* xt = draft_x.data() + static_cast<size_t>(t) * cfg.dim;
    check(ref_layer.step_sequential(xt, w, y_ref.data()), "ref accept step");
    std::vector<float> spec_yt(spec_y.begin() + static_cast<ptrdiff_t>(t * cfg.dim),
                               spec_y.begin() + static_cast<ptrdiff_t>((t + 1U) * cfg.dim));
    const float out_diff = max_abs_diff(spec_yt, y_ref);
    check(out_diff < kMaxAbsDiffTol, "speculative accepted token output < 5e-6f");
  }

  // Verify post-rollback recurrent state and conv1d window alignment
  const float state_diff = max_abs_diff(replay_layer.state(), ref_layer.state());
  const float conv_diff = max_abs_diff(replay_layer.conv_window(), ref_layer.conv_window());
  check(state_diff < kMaxAbsDiffTol, "post-rollback recurrent state max_abs_diff < 5e-6f");
  check(conv_diff == 0.0f, "post-rollback conv1d window exact alignment");

  // 4. Continue decoding new tokens after rollback and verify full parity
  float max_cont_diff = 0.0f;
  for (uint32_t t = 0U; t < kContinueTokens; ++t) {
    const float* xt = cont_x.data() + static_cast<size_t>(t) * cfg.dim;
    check(replay_layer.step_sequential(xt, w, y_rep.data()), "replay continuation step");
    check(ref_layer.step_sequential(xt, w, y_ref.data()), "ref continuation step");
    const float d = max_abs_diff(y_rep, y_ref);
    if (d > max_cont_diff) {
      max_cont_diff = d;
    }
    check(d < kMaxAbsDiffTol, "continuation output max_abs_diff < 5e-6f");
  }

  const float final_state_diff = max_abs_diff(replay_layer.state(), ref_layer.state());
  const float final_conv_diff = max_abs_diff(replay_layer.conv_window(), ref_layer.conv_window());
  check(final_state_diff < kMaxAbsDiffTol, "final state max_abs_diff < 5e-6f");
  check(final_conv_diff == 0.0f, "final conv_window exact alignment");
  check(replay_layer.checkpoint_restores() == 0ULL, "final checkpoint_restores == 0");

  std::printf(
      "[PASS] test_partial_mtp_rollback(n_rep=%u/3): state_diff=%.2e cont_diff=%.2e replayed=%llu restores=%llu\n",
      n_rep,
      static_cast<double>(state_diff),
      static_cast<double>(max_cont_diff),
      static_cast<unsigned long long>(replay_layer.replayed_updates()),
      static_cast<unsigned long long>(replay_layer.checkpoint_restores()));
}

void test_multi_round_ring_wraparound_and_gqa() {
  // Exercise GQA-style head ratio (num_v_heads=4, num_qk_heads=2) and ring wrap-around over 8 rounds
  const GdpReplayConfig cfg = make_small_cfg(/*n_rs_seq=*/3U, /*num_qk_heads=*/2U, /*num_v_heads=*/4U);
  const OwnedWeights ow = OwnedWeights::make_deterministic(cfg, 7777U);
  const GdpLayerWeights w = ow.view();

  GdpRecurrentReplayLayer replay_layer(cfg);
  GdpRecurrentReplayLayer ref_layer(cfg);

  struct RoundPlan {
    uint32_t n_draft;
    uint32_t n_rep;
    bool follow_with_seq;
  };
  const RoundPlan plan[] = {
      {3U, 0U, true},
      {3U, 2U, false},
      {4U, 1U, true},
      {3U, 3U, false},
      {2U, 0U, false},
      {4U, 4U, true},
      {3U, 1U, false},
      {3U, 2U, true},
  };

  uint64_t expected_replayed = 0ULL;
  uint64_t expected_accepted = 0ULL;
  float worst_diff = 0.0f;
  uint32_t seed = 9000U;

  std::vector<float> y_rep(cfg.dim, 0.0f);
  std::vector<float> y_ref(cfg.dim, 0.0f);

  for (const RoundPlan& rp : plan) {
    const std::vector<float> draft_x = make_tokens(rp.n_draft, cfg.dim, seed);
    seed += 503U;
    std::vector<float> spec_y(static_cast<size_t>(rp.n_draft) * cfg.dim, 0.0f);

    check(replay_layer.step_speculative(draft_x.data(), rp.n_draft, w, spec_y.data()),
          "multi-round step_speculative");
    check(replay_layer.replay_accepted(rp.n_rep), "multi-round replay_accepted");

    if (rp.n_rep != rp.n_draft) expected_replayed += static_cast<uint64_t>(rp.n_rep) * 3ULL;
    expected_accepted += static_cast<uint64_t>(rp.n_rep);

    for (uint32_t t = 0U; t < rp.n_rep; ++t) {
      const float* xt = draft_x.data() + static_cast<size_t>(t) * cfg.dim;
      check(ref_layer.step_sequential(xt, w, y_ref.data()), "multi-round ref accept");
      std::vector<float> spec_yt(spec_y.begin() + static_cast<ptrdiff_t>(t * cfg.dim),
                                 spec_y.begin() + static_cast<ptrdiff_t>((t + 1U) * cfg.dim));
      const float d = max_abs_diff(spec_yt, y_ref);
      if (d > worst_diff) worst_diff = d;
      check(d < kMaxAbsDiffTol, "multi-round speculative output < 5e-6f");
    }

    const float sd = max_abs_diff(replay_layer.state(), ref_layer.state());
    const float cd = max_abs_diff(replay_layer.conv_window(), ref_layer.conv_window());
    if (sd > worst_diff) worst_diff = sd;
    check(sd < kMaxAbsDiffTol, "multi-round state < 5e-6f");
    check(cd == 0.0f, "multi-round conv_window exact alignment");

    if (rp.follow_with_seq) {
      const std::vector<float> seq_x = make_tokens(1U, cfg.dim, seed);
      seed += 199U;
      check(replay_layer.step_sequential(seq_x.data(), w, y_rep.data()), "multi-round seq replay");
      check(ref_layer.step_sequential(seq_x.data(), w, y_ref.data()), "multi-round seq ref");
      ++expected_accepted;
      const float d = max_abs_diff(y_rep, y_ref);
      if (d > worst_diff) worst_diff = d;
      check(d < kMaxAbsDiffTol, "multi-round seq output < 5e-6f");
    }
  }

  check(replay_layer.checkpoint_restores() == 0ULL, "multi-round checkpoint_restores == 0");
  check(replay_layer.replayed_updates() == expected_replayed, "multi-round exact replayed_updates");
  check(replay_layer.accepted_tokens() == expected_accepted, "multi-round exact accepted_tokens");

  std::printf(
      "[PASS] test_multi_round_ring_wraparound_and_gqa: worst_diff=%.2e replayed=%llu accepted=%llu restores=%llu\n",
      static_cast<double>(worst_diff),
      static_cast<unsigned long long>(replay_layer.replayed_updates()),
      static_cast<unsigned long long>(replay_layer.accepted_tokens()),
      static_cast<unsigned long long>(replay_layer.checkpoint_restores()));
}

} // namespace

static_assert(strata::nemochonk::kGdpQkvProjDim == 16896U);

int main() {
  test_buffer_sizing_and_guards();
  test_upstream_gdp_math_invariants();
  for (uint32_t n_rep = 0U; n_rep <= 3U; ++n_rep) {
    test_partial_mtp_rollback_case(n_rep);
  }
  test_multi_round_ring_wraparound_and_gqa();

  if (g_failures != 0) {
    std::fprintf(stderr, "FAILED with %d errors\n", g_failures);
    return 1;
  }
  std::printf("ALL GDP RECURRENT REPLAY TESTS PASSED\n");
  return 0;
}
