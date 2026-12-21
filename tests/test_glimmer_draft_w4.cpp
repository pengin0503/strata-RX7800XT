// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// dest: tests/test_glimmer_draft_w4.cpp
//
// Unit tests for Track 8 (Session 11 Part 18, Wave 4):
//   glimmer_draft_w4_gfx1101.hpp

#include "glimmer_draft_w4_gfx1101.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

using namespace strata::glimmer::df2_hip::draft_w4;

void test_env_flag_default_zero() {
  unsetenv("STRATA_GLIMMER_DRAFT_W4");
  assert(!draft_w4_enabled());

  assert(!draft_w4_parse_env(nullptr));
  assert(!draft_w4_parse_env(""));
  assert(!draft_w4_parse_env("0"));
  assert(!draft_w4_parse_env("false"));
  assert(!draft_w4_parse_env("no"));
  assert(!draft_w4_parse_env("off"));

  assert(draft_w4_parse_env("1"));
  assert(draft_w4_parse_env("true"));
  assert(draft_w4_parse_env("TRUE"));
  assert(draft_w4_parse_env("yes"));
  assert(draft_w4_parse_env("on"));

  setenv("STRATA_GLIMMER_DRAFT_W4", "1", 1);
  assert(draft_w4_enabled());
  setenv("STRATA_GLIMMER_DRAFT_W4", "0", 1);
  assert(!draft_w4_enabled());
  unsetenv("STRATA_GLIMMER_DRAFT_W4");

  std::printf("[PASS] test_env_flag_default_zero\n");
}

void test_swa_ring_wrap_indexing() {
  constexpr int32_t W = 1024;
  constexpr int32_t KV_DIM = 128;
  static_assert(is_power_of_two_u32(W));
  static_assert(kDefaultSwaWindow == 1024);

  // Boundary wrap: 1023 -> 0
  assert(swa_ring_slot_w4(1022, 0, W) == 1022);
  assert(swa_ring_slot_w4(1022, 1, W) == 1023);
  assert(swa_ring_slot_w4(1022, 2, W) == 0);
  assert(swa_ring_slot_w4(1022, 3, W) == 1);
  assert(swa_ring_slot_w4(1023, 0, W) == 1023);
  assert(swa_ring_slot_w4(1023, 1, W) == 0);

  // Large pos = 262144 (256 * 1024)
  constexpr int64_t LARGE_POS = 262144;
  for (int32_t step = 0; step < 32; ++step) {
    const int32_t slot = swa_ring_slot_w4(LARGE_POS, step, W);
    assert(slot == step);
    assert(swa_kv_ring_offset_w4(LARGE_POS, step, W, KV_DIM) ==
           static_cast<std::size_t>(step) * static_cast<std::size_t>(KV_DIM));
  }

  // Wrap right before 262144
  assert(swa_ring_slot_w4(LARGE_POS - 2, 0, W) == 1022);
  assert(swa_ring_slot_w4(LARGE_POS - 2, 1, W) == 1023);
  assert(swa_ring_slot_w4(LARGE_POS - 2, 2, W) == 0);
  assert(swa_ring_slot_w4(LARGE_POS - 2, 3, W) == 1);

  // Non-power-of-2 fallback sanity
  assert(swa_ring_slot_w4(999, 1, 1000) == 0);
  assert(swa_ring_slot_w4(999, 2, 1000) == 1);
  assert(swa_ring_slot_w4(0, -1, 1000) == 999);
  assert(swa_ring_slot_w4(0, 0, 0) == 0);

  std::printf("[PASS] test_swa_ring_wrap_indexing\n");
}

void test_fused_rmsnorm_kv_append_fp32_parity() {
  constexpr int32_t W = 1024;
  constexpr int32_t M = 6;
  constexpr int32_t H = 35;      // non-multiple of 4 to cover tail
  constexpr int32_t KV_DIM = 19; // non-multiple of 4 to cover tail
  constexpr float EPS = 1e-5f;
  constexpr int64_t POS = 1021;  // wraps across 1023 -> 0 (slots: 1021, 1022, 1023, 0, 1, 2)

  std::vector<float> x_in(static_cast<std::size_t>(M) * H);
  std::vector<float> norm_w(H);
  std::vector<float> k_in(static_cast<std::size_t>(M) * KV_DIM);
  std::vector<float> v_in(static_cast<std::size_t>(M) * KV_DIM);
  std::vector<float> norm_out(static_cast<std::size_t>(M) * H, -999.0f);
  std::vector<float> k_ring(static_cast<std::size_t>(W) * KV_DIM, -1.0f);
  std::vector<float> v_ring(static_cast<std::size_t>(W) * KV_DIM, -2.0f);

  for (int32_t s = 0; s < M; ++s) {
    for (int32_t c = 0; c < H; ++c) {
      x_in[s * H + c] = std::sin(static_cast<float>(s * 17 + c) * 0.13f) * 2.5f;
    }
    for (int32_t d = 0; d < KV_DIM; ++d) {
      k_in[s * KV_DIM + d] = static_cast<float>(s * 100 + d) * 0.25f;
      v_in[s * KV_DIM + d] = -static_cast<float>(s * 100 + d) * 0.5f;
    }
  }
  for (int32_t c = 0; c < H; ++c) {
    norm_w[c] = 0.5f + 0.05f * static_cast<float>(c);
  }

  glimmer_draft_step_kv_append_w4_host(
      x_in.data(), norm_w.data(), k_in.data(), v_in.data(),
      norm_out.data(), k_ring.data(), v_ring.data(),
      POS, M, H, KV_DIM, W, EPS);

  // Independent FP32/FP64 RMSNorm + ring-wrap parity check
  for (int32_t s = 0; s < M; ++s) {
    double ss = 0.0;
    for (int32_t c = 0; c < H; ++c) {
      const double xv = x_in[s * H + c];
      ss += xv * xv;
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / H) + EPS);
    for (int32_t c = 0; c < H; ++c) {
      const float expected = x_in[s * H + c] * inv * norm_w[c];
      const float diff = std::fabs(norm_out[s * H + c] - expected);
      assert(diff < 1e-6f);
    }

    const int32_t expected_slot = static_cast<int32_t>((POS + s) & (W - 1));
    for (int32_t d = 0; d < KV_DIM; ++d) {
      assert(k_ring[expected_slot * KV_DIM + d] == k_in[s * KV_DIM + d]);
      assert(v_ring[expected_slot * KV_DIM + d] == v_in[s * KV_DIM + d]);
    }
  }

  // Verify untouched slots remain at sentinel values
  assert(k_ring[512 * KV_DIM] == -1.0f);
  assert(v_ring[512 * KV_DIM] == -2.0f);

  // Test nullptr norm_w (defaults to 1.0f) at large pos = 262144
  std::vector<float> norm_out_nw(static_cast<std::size_t>(M) * H, 0.0f);
  glimmer_draft_step_kv_append_w4_host(
      x_in.data(), nullptr, k_in.data(), v_in.data(),
      norm_out_nw.data(), k_ring.data(), v_ring.data(),
      262144, 2, H, KV_DIM, W, EPS);
  for (int32_t s = 0; s < 2; ++s) {
    double ss = 0.0;
    for (int32_t c = 0; c < H; ++c) {
      const double xv = x_in[s * H + c];
      ss += xv * xv;
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / H) + EPS);
    for (int32_t c = 0; c < H; ++c) {
      assert(std::fabs(norm_out_nw[s * H + c] - x_in[s * H + c] * inv) < 1e-6f);
    }
    for (int32_t d = 0; d < KV_DIM; ++d) {
      assert(k_ring[s * KV_DIM + d] == k_in[s * KV_DIM + d]);
      assert(v_ring[s * KV_DIM + d] == v_in[s * KV_DIM + d]);
    }
  }

  std::printf("[PASS] test_fused_rmsnorm_kv_append_fp32_parity\n");
}

void test_early_exit_controller_bounds_and_savings() {
  GlimmerDraftEarlyExitW4::Config cfg;
  cfg.min_steps = 4;
  cfg.max_steps = 16;
  cfg.tau = 0.25f;

  GlimmerDraftEarlyExitW4 ctrl(cfg);

  // High confidence sequence: 0.99^16 = 0.851 > 0.25 -> runs full max_steps (16)
  std::vector<float> high_p(16, 0.99f);
  const int32_t k_high = ctrl.decide_num_steps(high_p.data(), 16);
  assert(k_high == 16);
  assert(GlimmerDraftEarlyExitW4::steps_saved_fraction(k_high, 16) == 0.0f);

  // Medium confidence sequence: 0.80^k
  // k=4: 0.4096, k=5: 0.3277, k=6: 0.2621, k=7: 0.2097 < 0.25 -> halts at 7
  std::vector<float> med_p(16, 0.80f);
  const int32_t k_med = ctrl.decide_num_steps(med_p.data(), 16);
  assert(k_med == 7);
  assert(k_med >= cfg.min_steps && k_med <= cfg.max_steps);
  assert(std::fabs(GlimmerDraftEarlyExitW4::steps_saved_fraction(k_med, 16) - (9.0f / 16.0f)) < 1e-6f);

  // Low confidence sequence: drops below tau immediately, must still respect min_steps=4
  std::vector<float> low_p(16, 0.10f);
  const int32_t k_low = ctrl.decide_num_steps(low_p.data(), 16);
  assert(k_low == 4);
  assert(std::fabs(GlimmerDraftEarlyExitW4::steps_saved_fraction(k_low, 16) - 0.75f) < 1e-6f);

  // Monotonicity across confidence levels: k_low <= k_med <= k_high
  assert(k_low <= k_med && k_med <= k_high);

  // Monotonicity across thresholds tau on the same sequence
  GlimmerDraftEarlyExitW4 c_lo({4, 16, 0.10f});
  GlimmerDraftEarlyExitW4 c_mid({4, 16, 0.25f});
  GlimmerDraftEarlyExitW4 c_hi({4, 16, 0.50f});
  const int32_t s_lo = c_lo.decide_num_steps(med_p.data(), 16);
  const int32_t s_mid = c_mid.decide_num_steps(med_p.data(), 16);
  const int32_t s_hi = c_hi.decide_num_steps(med_p.data(), 16);
  assert(s_hi <= s_mid && s_mid <= s_lo);

  // Streaming stateful API + reset + NaN/clamp handling
  ctrl.reset();
  assert(!ctrl.halted());
  assert(ctrl.steps_completed() == 0);
  assert(ctrl.cum_prob() == 1.0f);

  assert(!ctrl.observe_prob(std::numeric_limits<float>::quiet_NaN()));  // step 1 (< min_steps)
  assert(!ctrl.observe_prob(-0.5f));                                     // step 2 (< min_steps)
  assert(!ctrl.observe_prob(1.5f));                                      // step 3 (< min_steps)
  assert(ctrl.observe_prob(0.9f));                                       // step 4 (>= min_steps, cum_prob=0 < tau)
  assert(ctrl.halted());
  assert(ctrl.steps_completed() == 4);
  assert(ctrl.observe_prob(1.0f));                                       // stays halted
  assert(ctrl.steps_completed() == 4);

  std::printf("[PASS] test_early_exit_controller_bounds_and_savings\n");
}

}  // namespace

int main() {
  test_env_flag_default_zero();
  test_swa_ring_wrap_indexing();
  test_fused_rmsnorm_kv_append_fp32_parity();
  test_early_exit_controller_bounds_and_savings();
  std::printf("ALL TRACK 8 W4 TESTS PASSED\n");
  return 0;
}
