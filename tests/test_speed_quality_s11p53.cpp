// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Wave s11p53 hardware-free C++20 verification suite.
// Compile: g++ -std=c++20 -O2 -Wall -Wextra -Wconversion -Werror -fsanitize=address,undefined
//              -Iengine/src/glimmer -Iengine/include tests/test_speed_quality_s11p53.cpp -o /tmp/test_s11p53

#undef NDEBUG

#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "glimmer_config.hpp"
#include "glimmer_dflash2_adaptive_tree.hpp"
#include "glimmer_dflash2_drafter.hpp"
#include "glimmer_gpu_sampler.hpp"
#include "glimmer_hybrid_kv_cache.hpp"
#include "glimmer_kv_page_compactor.hpp"
#include "glimmer_rx7800xt_guard.hpp"
#include "glimmer_serve_prefix_reuse.hpp"
#include "glimmer_turboquant_kv.hpp"
#include "glimmer_w9_sse_keepalive_pcache_4g_gfx1101.hpp"
#include "hip/glimmer_lmhead_w3_gfx1101.hpp"

namespace {

void test_turboquant4_lloyd_max_codebook() {
  using namespace strata::glimmer::turboquant;
  static_assert(kCentroids4Bit.size() == 16U);
  static_assert(kMidpoints4Bit.size() == 15U);
  // Strictly ascending & antisymmetric
  for (size_t i = 0; i + 1U < kCentroids4Bit.size(); ++i) {
    assert(kCentroids4Bit[i] < kCentroids4Bit[i + 1U]);
    assert(kCentroids4Bit[i] < kMidpoints4Bit[i]);
    assert(kMidpoints4Bit[i] < kCentroids4Bit[i + 1U]);
  }
  for (size_t i = 0; i < 8U; ++i) {
    assert(std::fabs(kCentroids4Bit[i] + kCentroids4Bit[15U - i]) < 1e-6f);
  }
  assert(std::fabs(kMidpoints4Bit[7]) == 0.0f);
  // Verify outer centroid matches N(0, 1/128) Lloyd-Max (~0.241537, not compressed 0.173926)
  assert(kCentroids4Bit[15] > 0.24f && kCentroids4Bit[15] < 0.243f);
}

void test_hybrid_kv_q4_1_and_dequant_nan_inf_guards() {
  using namespace strata::glimmer::kv;
  float src[kQuantBlockElems]{};
  for (uint32_t i = 0; i < kQuantBlockElems; ++i) {
    src[i] = (i == 0U) ? -1.0e8f : ((i == 1U) ? 1.0e8f : static_cast<float>(i) * 0.25f);
  }
  BlockQ4_1 blk41{};
  quantize_q4_1_block(src, blk41);
  float out[kQuantBlockElems]{};
  dequantize_q4_1_block(blk41, out);
  for (float v : out) {
    assert(std::isfinite(v));
  }

  // Corrupt FP16 NaN/Inf scales in Q4_1, Q4_0, Q8_0 must dequantize to finite 0.0f
  blk41.d = 0x7E00U;  // FP16 qNaN
  blk41.m = 0x7C00U;  // FP16 +Inf
  dequantize_q4_1_block(blk41, out);
  for (float v : out) {
    assert(std::isfinite(v));
    assert(v == 0.0f);
  }

  BlockQ4_0 blk40{};
  blk40.d = 0x7E00U;
  dequantize_q4_0_block(blk40, out);
  for (float v : out) {
    assert(std::isfinite(v));
    assert(v == 0.0f);
  }

  BlockQ8_0 blk80{};
  blk80.d = 0xFC00U;  // FP16 -Inf
  for (auto& q : blk80.qs) q = 127;
  dequantize_q8_0_block(blk80, out);
  for (float v : out) {
    assert(std::isfinite(v));
    assert(v == 0.0f);
  }
}

void test_dflash2_proposer_penalty_alignment() {
  using namespace strata::glimmer::dflash2;
  static_assert(!kDefaultEnableProposerPenaltyAlign, "Proposer penalty align must be opt-in default OFF");

  std::vector<float> logits = {4.0f, 3.8f, -2.0f, 1.0f};
  std::vector<int32_t> history = {0, 0, 2, -5, 999};

  // Default OFF: logits untouched
  DFlash2PenaltyConfig cfg_off{};
  apply_proposer_penalties(logits, history, cfg_off);
  assert(logits[0] == 4.0f && logits[1] == 3.8f && logits[2] == -2.0f);

  // Opt-in ON: repeat + presence + frequency penalize repeated token 0 & negative logit token 2
  DFlash2PenaltyConfig cfg_on{};
  cfg_on.enable_proposer_penalty_align = true;
  cfg_on.repeat_penalty = 1.25f;
  cfg_on.presence_penalty = 0.5f;
  cfg_on.frequency_penalty = 0.25f;
  apply_proposer_penalties(logits, history, cfg_on);
  // Token 0 (count=2): 4.0 / 1.25 - (0.5 + 0.25 * 2) = 3.2 - 1.0 = 2.2
  assert(std::fabs(logits[0] - 2.2f) < 1e-5f);
  // Token 1 (unseen): unchanged 3.8
  assert(std::fabs(logits[1] - 3.8f) < 1e-5f);
  // Token 2 (count=1, negative): -2.0 * 1.25 - (0.5 + 0.25) = -3.25
  assert(std::fabs(logits[2] - (-3.25f)) < 1e-5f);
}

void test_adaptive_tree_specter_cost_model_wiring() {
  using namespace strata::glimmer::adaptive_tree;
  AdaptiveControllerConfig cfg_default{};
  assert(!cfg_default.enable_specter_cost_model);
  AdaptiveTreeTopologyController ctrl_default(cfg_default);
  const TopologyDecision dec_off = ctrl_default.evaluate(1.2f, 20.0f, 22.0f);
  assert(dec_off.specter_recommended_depth == 0);
  assert(ctrl_default.specter_cost_model().obs[2] == 0U);

  // Direct SpecterCostModel warmup sweep covers depths 1 -> 2 -> 3 and reset.
  strata::glimmer::specter_cost::SpecterCostModel model{};
  assert(model.choose_depth(3) == 1);
  model.update(1, 1, 0.5f, 17.0f, 0.90f);
  assert(model.choose_depth(3) == 2);
  model.update(2, 2, 1.0f, 19.0f, 0.90f);
  assert(model.choose_depth(3) == 3);
  model.update(3, 3, 1.5f, 21.0f, 0.90f);
  model = strata::glimmer::specter_cost::SpecterCostModel{};
  assert(model.choose_depth(3) == 1);

  AdaptiveControllerConfig cfg_on{};
  cfg_on.enable_specter_cost_model = true;
  cfg_on.specter_max_depth = 3;
  AdaptiveTreeTopologyController ctrl_on(cfg_on);
  const TopologyDecision dec_on = ctrl_on.evaluate(0.8f, 18.0f, 21.0f);
  assert(dec_on.specter_recommended_depth >= 1 && dec_on.specter_recommended_depth <= 3);
  ctrl_on.reset();
  assert(ctrl_on.specter_cost_model().obs[2] == 0U);
}

void test_sse_wait_window_uint64_max_termination() {
  using namespace strata::glimmer::w9_sse_pcache;
  SseKeepaliveTracker pacer(1000ULL);
  const uint64_t near_max = std::numeric_limits<uint64_t>::max() - 500ULL;
  uint32_t ticks = 0U;
  pacer.run_wait_window(
      near_max, 2000ULL, 1000ULL, KeepalivePhase::kLongPrefill, false,
      [&](const KeepaliveEmitResult&) { ++ticks; },
      [&](uint64_t) {});
  // Must terminate cleanly without hanging on uint64_t::max() saturation!
  assert(ticks <= 4U);
}

void test_serve_prefix_reuse_epoch_and_overflow_safety() {
  using namespace strata::glimmer::serve_prefix;
  PrefixKvCacheState st{};
  st.swa_window = 6;
  st.max_cached_tokens = 6;
  st.invalidate(5ULL);
  assert(st.lora_epoch == 5ULL);
  // Older epoch must never roll back lora_epoch
  st.invalidate(2ULL);
  assert(st.lora_epoch == 5ULL);

  // Overflow clears cached_tokens instead of truncating and masking SWA wrap
  const std::vector<int32_t> prompt = {1, 2, 3, 4};
  const std::vector<int32_t> gen = {5, 6, 7, 8};
  st.record_turn_completion(prompt, gen, 0U, 5ULL);
  assert(st.cached_tokens.empty());

  // Stale decision.expected_lora_epoch must be rejected
  st.record_turn_completion({1, 2}, {3}, 0U, 5ULL);
  assert(st.cached_tokens.size() == 3U);
  PrefixReuseDecision dec = st.plan_reuse({1, 2, 3, 4}, 5ULL);
  assert(dec.expected_lora_epoch == 5ULL);
  st.record_turn_completion({1, 2, 3, 4}, {9}, dec, 6ULL);
  assert(st.cached_tokens.size() == 3U);  // Rejected because expected_lora_epoch (5) != current (6)
}

void test_glimmer_config_validation_bounds() {
  using namespace strata::glimmer;
  GlimmerConfig cfg{};
  std::string err;
  assert(cfg.validate(&err));

  {
    GlimmerConfig bad = cfg;
    bad.vocab_size = 0U;
    assert(!bad.validate(&err));
  }
  {
    GlimmerConfig bad = cfg;
    bad.max_context = GlimmerConfig::kMaxContext + 1U;
    assert(!bad.validate(&err));
  }
  {
    GlimmerConfig bad = cfg;
    bad.qk_scale_factor = -1.0f;
    assert(!bad.validate(&err));
  }
  {
    GlimmerConfig bad = cfg;
    bad.rope_theta_local = -0.5f;
    assert(!bad.validate(&err));
  }
  {
    GlimmerConfig bad = cfg;
    bad.num_q_heads = 0x10000000U;
    bad.num_kv_heads = 0x10000000U;
    bad.head_dim = 64U;
    assert(!bad.validate(&err));
  }
}

void test_opt_in_default_off_invariants() {
  assert(strata::glimmer::guard::kDefaultEnableIq3I8Wmma);
  assert(!strata::glimmer::df2_hip::lmhead_w3::kDefaultLmheadW3NtWeights);
  assert(!strata::glimmer::dflash2::kDefaultEnableProposerPenaltyAlign);
  assert(!strata::glimmer::specter_cost::kDefaultEnableSpecterCostModel);
}

}  // namespace

int main() {
  test_turboquant4_lloyd_max_codebook();
  test_hybrid_kv_q4_1_and_dequant_nan_inf_guards();
  test_dflash2_proposer_penalty_alignment();
  test_adaptive_tree_specter_cost_model_wiring();
  test_sse_wait_window_uint64_max_termination();
  test_serve_prefix_reuse_epoch_and_overflow_safety();
  test_glimmer_config_validation_bounds();
  test_opt_in_default_off_invariants();
  std::cout << "[PASS] test_speed_quality_s11p53: all 8 test groups passed\n";
  return 0;
}
