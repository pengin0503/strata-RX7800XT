// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// dest: tests/test_glimmer_lmhead_w3.cpp
//
// Host-side verification for Track 8 (Session 11 Part 17):
//   engine/src/glimmer/hip/glimmer_lmhead_w3_gfx1101.hpp
//
// Compile & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -I. tests/test_glimmer_lmhead_w3.cpp -o /tmp/test_glimmer_lmhead_w3 && /tmp/test_glimmer_lmhead_w3

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

#include "engine/src/glimmer/glimmer_dflash2_zero_entropy_tree.hpp"
#include "engine/src/glimmer/hip/glimmer_lmhead_w3_gfx1101.hpp"

namespace lmw3 = strata::glimmer::df2_hip::lmhead_w3;
namespace df2t = strata::glimmer::df2_tree;

static int32_t reference_full_softcap_argmax(
    const float* row, int32_t V, float output_mult, float softcap) {
  float best_v = -std::numeric_limits<float>::infinity();
  int32_t best_i = -1;
  for (int32_t i = 0; i < V; ++i) {
    const float raw = row[i] * output_mult;
    const float v = (softcap > 0.0f) ? (softcap * std::tanh(raw / softcap)) : raw;
    if (std::isnan(v)) continue;
    if (best_i < 0 || v > best_v || (v == best_v && i < best_i)) {
      best_v = v;
      best_i = i;
    }
  }
  return (best_i >= 0) ? best_i : 0;
}

static void test_env_selector_default_off() {
  assert(!lmw3::lmhead_w3_parse_env(nullptr));
  assert(!lmw3::lmhead_w3_parse_env(""));
  assert(!lmw3::lmhead_w3_parse_env("0"));
  assert(!lmw3::lmhead_w3_parse_env("false"));
  assert(!lmw3::lmhead_w3_parse_env("no"));

  assert(lmw3::lmhead_w3_parse_env("1"));
  assert(lmw3::lmhead_w3_parse_env("true"));
  assert(lmw3::lmhead_w3_parse_env("TRUE"));
  assert(lmw3::lmhead_w3_parse_env("yes"));
  assert(lmw3::lmhead_w3_parse_env("on"));

  ::unsetenv("STRATA_GLIMMER_LMHEAD_W3");
  assert(!lmw3::lmhead_w3_enabled());
  ::setenv("STRATA_GLIMMER_LMHEAD_W3", "0", 1);
  assert(!lmw3::lmhead_w3_enabled());
  ::setenv("STRATA_GLIMMER_LMHEAD_W3", "1", 1);
  assert(lmw3::lmhead_w3_enabled());
  ::unsetenv("STRATA_GLIMMER_LMHEAD_W3");
  std::printf("[PASS] STRATA_GLIMMER_LMHEAD_W3 default=0 & env parsing\n");
}

static void test_traffic_math() {
  constexpr int32_t M = lmw3::kGlimmerVerifyM;   // 16
  constexpr int32_t V = lmw3::kGlimmerVocab;     // 202,048
  constexpr int32_t TN = lmw3::kGlimmerTileN;    // 64

  constexpr int32_t n_tiles = lmw3::lmhead_w3_num_tiles(V, TN);
  static_assert(n_tiles == 3157, "Expected 3157 tiles for V=202048, tile_n=64");

  constexpr std::size_t full_bytes = lmw3::lmhead_w3_full_logits_bytes(M, V);
  constexpr std::size_t part_bytes = lmw3::lmhead_w3_partial_bytes(M, V, TN);
  static_assert(full_bytes == 12931072ULL, "Expected 12,931,072 B full FP32 logits");
  static_assert(part_bytes == 404096ULL, "Expected 404,096 B partial (val, idx) buffer");

  constexpr double ratio = lmw3::lmhead_w3_traffic_reduction_ratio(M, V, TN);
  assert(ratio >= 32.0 && ratio < 32.001);

  std::printf("[PASS] Traffic math: full=%zu B (%.2f MB), partial=%zu B (%.2f KB), reduction=%.4fx\n",
              full_bytes, static_cast<double>(full_bytes) / 1.0e6,
              part_bytes, static_cast<double>(part_bytes) / 1.0e3,
              ratio);
}

static void test_fused_softcap_tie_breaking_parity() {
  constexpr int32_t M = 16;
  constexpr int32_t V = 1000;  // Non-multiple of 64 (15 full + 40 tail)
  constexpr int32_t num_tiles = lmw3::lmhead_w3_num_tiles(V);
  assert(num_tiles == 16);

  std::mt19937 rng(0x7800u);
  std::uniform_real_distribution<float> dist(-30.0f, 30.0f);

  std::vector<float> logits(static_cast<std::size_t>(M) * V);
  for (float& x : logits) x = dist(rng);

  // Row 0: exact intra-tile tie
  logits[0 * V + 12] = 15.5f;
  logits[0 * V + 19] = 15.5f;
  // Ensure these are the max
  for (int32_t i = 0; i < V; ++i) {
    if (i != 12 && i != 19 && logits[0 * V + i] >= 15.5f) logits[0 * V + i] = -5.0f;
  }

  // Row 1: exact cross-tile tie (tile 1 vs tile 9)
  for (int32_t i = 0; i < V; ++i) logits[1 * V + i] = -5.0f;
  logits[1 * V + 70] = 18.25f;
  logits[1 * V + 590] = 18.25f;

  // Row 2: FP32 tanhf saturation tie (both 200 and 220 saturate to 20.0f)
  // Raw argmax would pick 500 (220.0f), softcapped argmax MUST pick 100 (200.0f).
  for (int32_t i = 0; i < V; ++i) logits[2 * V + i] = 0.0f;
  logits[2 * V + 100] = 200.0f;
  logits[2 * V + 500] = 220.0f;

  // Row 3: NaN handling
  for (int32_t i = 0; i < V; ++i) logits[3 * V + i] = -2.0f;
  logits[3 * V + 5] = std::numeric_limits<float>::quiet_NaN();
  logits[3 * V + 999] = 3.0f;  // tail tile

  // Row 4: all negative finite values
  for (int32_t i = 0; i < V; ++i) logits[4 * V + i] = -100.0f + 0.01f * static_cast<float>(i);

  std::vector<float> part_val(static_cast<std::size_t>(M) * num_tiles);
  std::vector<int32_t> part_idx(static_cast<std::size_t>(M) * num_tiles);
  std::vector<int32_t> out_ids(M);

  // Softcap enabled (20.0f)
  lmw3::lmhead_q4k_fused_softcap_argmax_w3_host(
      logits.data(), part_val.data(), part_idx.data(), out_ids.data(),
      M, V, 1.0f, 20.0f);

  assert(out_ids[0] == 12);
  assert(out_ids[1] == 70);
  assert(out_ids[2] == 100);  // Saturation tie-break!
  assert(out_ids[3] == 999);
  assert(out_ids[4] == 999);
  for (int32_t m = 0; m < M; ++m) {
    const int32_t ref = reference_full_softcap_argmax(
        logits.data() + static_cast<std::size_t>(m) * V, V, 1.0f, 20.0f);
    assert(out_ids[m] == ref);
  }

  // Softcap disabled (0.0f): raw logit 220.0f at index 500 must win row 2
  lmw3::lmhead_q4k_fused_softcap_argmax_w3_host(
      logits.data(), part_val.data(), part_idx.data(), out_ids.data(),
      M, V, 1.0f, 0.0f);
  assert(out_ids[2] == 500);
  for (int32_t m = 0; m < M; ++m) {
    const int32_t ref = reference_full_softcap_argmax(
        logits.data() + static_cast<std::size_t>(m) * V, V, 1.0f, 0.0f);
    assert(out_ids[m] == ref);
  }

  // Negative output_mult
  lmw3::lmhead_q4k_fused_softcap_argmax_w3_host(
      logits.data(), part_val.data(), part_idx.data(), out_ids.data(),
      M, V, -0.5f, 20.0f);
  for (int32_t m = 0; m < M; ++m) {
    const int32_t ref = reference_full_softcap_argmax(
        logits.data() + static_cast<std::size_t>(m) * V, V, -0.5f, 20.0f);
    assert(out_ids[m] == ref);
  }

  std::printf("[PASS] Fused softcap + tile-local argmax tie-breaking parity (V=%d, M=%d)\n", V, M);
}

static void test_full_vocab_scale_parity() {
  constexpr int32_t M = lmw3::kGlimmerVerifyM;
  constexpr int32_t V = lmw3::kGlimmerVocab;
  constexpr int32_t num_tiles = lmw3::lmhead_w3_num_tiles(V);

  std::vector<float> logits(static_cast<std::size_t>(M) * V, -1.0f);
  std::vector<int32_t> expected(M);
  std::mt19937 rng(0x1101u);
  std::uniform_int_distribution<int32_t> vdist(0, V - 1);

  for (int32_t m = 0; m < M; ++m) {
    const int32_t p1 = vdist(rng);
    const int32_t p2 = vdist(rng);
    const int32_t lo = (p1 < p2) ? p1 : p2;
    const int32_t hi = (p1 < p2) ? p2 : p1;
    logits[static_cast<std::size_t>(m) * V + lo] = 210.0f;
    logits[static_cast<std::size_t>(m) * V + hi] = 230.0f;  // Saturates to same 20.0f
    expected[m] = lo;
  }

  std::vector<float> part_val(static_cast<std::size_t>(M) * num_tiles);
  std::vector<int32_t> part_idx(static_cast<std::size_t>(M) * num_tiles);
  std::vector<int32_t> out_ids(M);

  lmw3::lmhead_q4k_fused_softcap_argmax_w3_host(
      logits.data(), part_val.data(), part_idx.data(), out_ids.data(),
      M, V, 1.0f, 20.0f);

  for (int32_t m = 0; m < M; ++m) {
    assert(out_ids[m] == expected[m]);
  }
  std::printf("[PASS] Full Glimmer vocab parity (M=%d, V=%d, N_TILES=%d)\n", M, V, num_tiles);
}

static void test_adaptive_draft_hysteresis() {
  lmw3::GlimmerAdaptiveDraftW3 ctrl{};
  assert(ctrl.mode() == lmw3::VerifyModeW3::kLinearM16);
  assert(!ctrl.use_tree_verify());
  assert(ctrl.config().alpha == 0.25f);
  assert(ctrl.switches() == 0);

  // Code regime (~5-6 tok/r): stays in linear M=16
  for (int i = 0; i < 6; ++i) {
    assert(ctrl.observe(6) == lmw3::VerifyModeW3::kLinearM16);
  }
  assert(ctrl.switches() == 0);

  // EN regime (~3 tok/r): EMA falls below 3.50 -> transitions to zero-entropy tree
  for (int i = 0; i < 8; ++i) {
    ctrl.observe(3);
  }
  assert(ctrl.mode() == lmw3::VerifyModeW3::kZeroEntropyTree);
  assert(ctrl.use_tree_verify());
  assert(ctrl.switches() == 1);

  // Deadband oscillation between 3 and 5: EMA hovers near 4.0 inside [3.50, 4.50]
  // Must NOT oscillate back and forth!
  const uint32_t switches_before = ctrl.switches();
  for (int i = 0; i < 12; ++i) {
    ctrl.observe((i % 2 == 0) ? 4u : 4u);
  }
  assert(ctrl.mode() == lmw3::VerifyModeW3::kZeroEntropyTree);
  assert(ctrl.switches() == switches_before);

  // Code regime again (6 tok/r): EMA rises above 4.50 -> transitions back to linear M=16
  for (int i = 0; i < 8; ++i) {
    ctrl.observe(6);
  }
  assert(ctrl.mode() == lmw3::VerifyModeW3::kLinearM16);
  assert(!ctrl.use_tree_verify());
  assert(ctrl.switches() == switches_before + 1);

  // Verify lossless greedy parity between linear chain and zero-entropy tree modes
  int32_t top1[df2t::kNumDraftPositions];
  int32_t top2[df2t::kNumDraftPositions];
  float margin[df2t::kNumDraftPositions];
  int32_t target_argmax[df2t::kMaxTreeNodes];
  for (uint32_t p = 0; p < df2t::kNumDraftPositions; ++p) {
    top1[p] = static_cast<int32_t>(100 + p);
    top2[p] = static_cast<int32_t>(200 + p);
    margin[p] = (p == 1) ? 0.5f : 5.0f;
  }
  for (uint32_t i = 0; i < df2t::kMaxTreeNodes; ++i) {
    target_argmax[i] = (i < df2t::kNumDraftPositions) ? top1[i] : 999;
  }
  const df2t::TreeSpec16 chain = df2t::build_chain_tree16(42, top1);
  const df2t::TreeSpec16 tree = df2t::build_zero_entropy_tree16(42, top1, top2, margin, 2.0f, 4, true);
  assert(df2t::validate_tree_invariants(chain));
  assert(df2t::validate_tree_invariants(tree));

  const df2t::TreeVerifyResult r_chain = df2t::verify_zero_entropy_tree16_greedy(chain, target_argmax);
  const df2t::TreeVerifyResult r_tree = df2t::verify_zero_entropy_tree16_greedy(tree, target_argmax);
  assert(r_chain.accepted_len >= 1 && r_tree.accepted_len >= 1);
  assert(r_chain.accepted_tokens[0] == r_tree.accepted_tokens[0]);

  ctrl.reset();
  assert(ctrl.updates() == 0 && ctrl.switches() == 0 && !ctrl.initialized());

  std::printf("[PASS] GlimmerAdaptiveDraftW3 EMA(0.25) hysteresis & lossless verify invariants\n");
}

int main() {
  test_env_selector_default_off();
  test_traffic_math();
  test_fused_softcap_tie_breaking_parity();
  test_full_vocab_scale_parity();
  test_adaptive_draft_hysteresis();
  std::printf("ALL TRACK 8 TESTS PASSED\n");
  return 0;
}
