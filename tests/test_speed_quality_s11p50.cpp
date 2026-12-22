// ============================================================================
// Wave s11p50 Host Unit Tests (C++20, hardware-free, ASan/UBSan clean)
// ============================================================================

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "engine/src/glimmer/glimmer_dflash2_adaptive_tree.hpp"
#include "engine/src/glimmer/glimmer_dflash2_adaptive_width.hpp"
#include "engine/src/glimmer/glimmer_dflash2_drafter.hpp"
#include "engine/src/glimmer/glimmer_mckp_quant_dispatch.hpp"
#include "engine/src/glimmer/glimmer_serve_prefix_reuse.hpp"
#include "engine/src/glimmer/glimmer_serve_sse_utils.hpp"
#include "engine/src/glimmer/hip/glimmer_rdna3_asm_lmhead_lora_w5_gfx1101.hpp"
#include "engine/src/glimmer/hip/glimmer_rdna3_p15_pk_f16_kquant_asm_gfx1101.hpp"

namespace strata::glimmer::cpu {
void centered_rmsnorm(std::span<const float> x,
                      std::span<const float> w,
                      std::span<float> y,
                      float eps,
                      float weight_shift) noexcept {
  const size_t n = x.size();
  if (n == 0 || w.size() != n || y.size() != n || !std::isfinite(eps) || eps < 0.0f) return;
  const double safe_eps = (eps > 0.0f) ? static_cast<double>(eps) : 1e-12;
  double sum_sq = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double v = std::isfinite(x[i]) ? static_cast<double>(x[i]) : 0.0;
    sum_sq += v * v;
  }
  const double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(n) + safe_eps);
  for (size_t i = 0; i < n; ++i) {
    const double v = std::isfinite(x[i]) ? static_cast<double>(x[i]) : 0.0;
    const double wi = std::isfinite(w[i]) ? static_cast<double>(w[i]) : 0.0;
    y[i] = static_cast<float>(v * inv_rms * (static_cast<double>(weight_shift) + wi));
  }
}

void apply_final_logit_softcap(std::span<float> logits,
                               float output_multiplier,
                               float softcap) noexcept {
  if (!std::isfinite(softcap) || softcap <= 0.0f || !std::isfinite(output_multiplier)) return;
  const float inv_cap = 1.0f / softcap;
  for (float& v : logits) {
    if (std::isnan(v)) { v = 0.0f; continue; }
    v = softcap * std::tanh((v * output_multiplier) * inv_cap);
  }
}
}  // namespace strata::glimmer::cpu

namespace {

void test_dflash2_drafter_validation_and_vocab_loop() {
  using namespace strata::glimmer::dflash2;

  // 1. Invalid weights (zero heads / mismatched mask_embed) rejected cleanly without OOB.
  SharedTargetEmbeddingViews shared{};
  std::vector<float> dummy(64, 0.1f);
  shared.vocab_size = 8U;
  shared.hidden_size = 8U;
  shared.tok_embeddings = dummy;
  shared.output_norm_w = std::span<const float>(dummy.data(), 8);
  shared.lm_head = dummy;

  DFlash2DrafterWeightsF32 bad_w{};
  bad_w.hidden_size = 8U;
  bad_w.num_q_heads = 0U;  // invalid
  bad_w.num_kv_heads = 0U;
  bad_w.head_dim = 0U;
  bad_w.intermediate_size = 8U;
  GlimmerDFlash2Drafter bad_drafter(bad_w, shared);
  assert(!bad_drafter.weights_valid());

  std::vector<int32_t> toks;
  std::vector<float> probs;
  bad_drafter.draft_block(1, 4U, {}, toks, probs);
  assert(toks.empty());
  assert(probs.empty());

  // 2. Valid synthetic drafter: run larger vocab first, then smaller vocab on same thread
  //    to verify thread_local scratch logits loop uses shared_.vocab_size, not logits.size().
  auto make_valid_w = [](uint32_t h) {
    DFlash2DrafterWeightsF32 w{};
    w.num_layers = 1U;
    w.hidden_size = h;
    w.intermediate_size = 16U;
    w.num_q_heads = 2U;
    w.num_kv_heads = 1U;
    w.head_dim = 4U;
    w.num_hooks = 5U;
    w.hook_proj_w.assign(h * (5U * h), 0.01f);
    w.hook_norm_w.assign(h, 1.0f);
    w.mask_embed.assign(h, 0.05f);
    DFlash2LayerWeightsF32 lw{};
    lw.norm_w.assign(h, 1.0f);
    lw.w_q.assign(8U * h, 0.01f);
    lw.w_k.assign(4U * h, 0.01f);
    lw.w_v.assign(4U * h, 0.01f);
    lw.w_o.assign(h * 8U, 0.01f);
    lw.ffn_norm_w.assign(h, 1.0f);
    lw.w_gate.assign(16U * h, 0.01f);
    lw.w_up.assign(16U * h, 0.01f);
    lw.w_down.assign(h * 16U, 0.01f);
    w.layers.push_back(std::move(lw));
    return w;
  };

  std::vector<float> embed_big(32U * 8U, 0.05f);
  std::vector<float> norm_big(8U, 1.0f);
  std::vector<float> lm_big(32U * 8U, 0.05f);
  SharedTargetEmbeddingViews sh_big{32U, 8U, embed_big, norm_big, lm_big};
  GlimmerDFlash2Drafter d_big(make_valid_w(8U), sh_big);
  assert(d_big.weights_valid());
  d_big.draft_block(1, 4U, {}, toks, probs);
  assert(toks.size() == 4U);
  assert(probs.size() == 4U);
  for (float p : probs) {
    assert(std::isfinite(p) && p >= 0.0f && p <= 1.0f);
  }

  std::vector<float> embed_small(4U * 8U, 0.05f);
  std::vector<float> lm_small(4U * 8U, 0.05f);
  SharedTargetEmbeddingViews sh_small{4U, 8U, embed_small, norm_big, lm_small};
  GlimmerDFlash2Drafter d_small(make_valid_w(8U), sh_small);
  assert(d_small.weights_valid());
  d_small.draft_block(1, 4U, {}, toks, probs);
  assert(toks.size() == 4U);
  for (int32_t t : toks) {
    assert(t >= 0 && t < 4);
  }
  for (float p : probs) {
    // Uniform 4-token vocab should have prob ~0.25 (not diluted by 32-token stale tail).
    assert(std::isfinite(p) && p > 0.20f && p <= 1.0f);
  }
}

void test_adaptive_width_sanitize_and_bounds() {
  using namespace strata::glimmer::adaptive_width;

  AdaptiveWidthConfig cfg{};
  cfg.enabled = true;
  cfg.shrink_threshold = std::numeric_limits<float>::max();
  cfg.grow_threshold = std::numeric_limits<float>::infinity();
  AdaptiveDraftWidthController ctrl(cfg);
  assert(ctrl.enabled());
  assert(ctrl.current_width(-5) == 0);
  assert(ctrl.current_width(16) == kWidthFull);
}

void test_adaptive_tree_overflow_and_thresholds() {
  using namespace strata::glimmer::adaptive_tree;

  // Overflowing branching_per_level must be rejected by valid().
  TreeTopologyShape bad{};
  bad.max_nodes = 16U;
  bad.max_depth = 4U;
  bad.branching_per_level = {1U, 0x80000000U, 0x80000000U, 0U, 0U};
  assert(!bad.valid());
  assert(bad.total_nodes() == 0xFFFFFFFFU);

  // Inverted / out-of-range thresholds must be sanitized cleanly.
  AdaptiveControllerConfig cfg{};
  cfg.wide_fan_accept_threshold = 0.9f;
  cfg.balanced_accept_threshold = 0.2f;
  cfg.deep_chain_accept_threshold = 2.5f;
  AdaptiveTreeTopologyController ctrl(cfg);
  ctrl.update_acceptance(10U, 12U);
  const auto dec = ctrl.evaluate(0.5f, 1.0e-12f, 2.0e-12f);
  assert(std::isfinite(dec.ema_accept_rate));
  assert(std::isfinite(dec.expected_accepted_drafts));
  assert(std::isfinite(dec.expected_ar_tps));
}

void test_prefix_reuse_epoch_and_generation_fence() {
  using namespace strata::glimmer::serve_prefix;

  PrefixKvCacheState cache;
  cache.lora_epoch = 5ULL;
  cache.cache_generation = 10ULL;

  // Stale epoch commit must be rejected (no rollback from 5 -> 3).
  cache.record_turn_completion({1, 2, 3}, {4, 5}, 0U, 3ULL);
  assert(cache.lora_epoch == 5ULL);
  assert(cache.cached_tokens.empty());
  assert(cache.total_requests == 0ULL);

  // Valid commit advances generation.
  const auto d1 = cache.plan_reuse({1, 2, 3}, 5ULL);
  cache.record_turn_completion({1, 2, 3}, {4, 5}, d1, 5ULL);
  assert(cache.cached_tokens.size() == 5U);
  assert(cache.cache_generation == 11ULL);

  // Concurrent invalidation before record_turn_completion(decision) must be rejected.
  const auto d2 = cache.plan_reuse({1, 2, 3, 4, 5, 6}, 5ULL);
  cache.invalidate(6ULL);
  cache.record_turn_completion({1, 2, 3, 4, 5, 6}, {7}, d2, 6ULL);
  assert(cache.cached_tokens.empty());
  assert(cache.lora_epoch == 6ULL);
}

void test_sse_utils_strict_rfc8259_and_stop_cap() {
  using namespace strata::glimmer::serve_sse;

  // Invalid escape sequence rejected.
  {
    std::string out;
    size_t pos = 0;
    assert(!parse_json_string("\"hello\\xworld\"", pos, out));
  }
  // Unescaped control character rejected.
  {
    std::string out;
    size_t pos = 0;
    std::string bad_ctrl = "\"a";
    bad_ctrl.push_back('\x07');
    bad_ctrl += "b\"";
    assert(!parse_json_string(bad_ctrl, pos, out));
  }
  // Valid escapes still accepted.
  {
    std::string out;
    size_t pos = 0;
    assert(parse_json_string("\"ok\\n\\t\\\"\\\\\"", pos, out));
    assert(out == "ok\n\t\"\\");
  }
  // Excessive empty stop array elements rejected (> 64).
  {
    std::string body = "{\"stop\":[";
    for (int i = 0; i < 70; ++i) {
      if (i > 0) body += ",";
      body += "\"\"";
    }
    body += "]}";
    StopSequenceConfig cfg{};
    assert(!parse_openai_stop_sequences(body, cfg));
  }
}

void test_mckp_quant_dispatch_f16_k_alignment() {
  using namespace strata::glimmer::mckp;

  // F16/BF16 with k_dim % 16 != 0 must fall back to CPU instead of WMMA.
  assert(select_gfx1101_route(GgmlType::kF16, 16, 100, false) == KernelRoute::kCpuFallback);
  assert(select_gfx1101_route(GgmlType::kBF16, 16, 100, false) == KernelRoute::kCpuFallback);
  assert(select_gfx1101_route(GgmlType::kF16, 16, 128, false) == KernelRoute::kGfx1101UniversalWmma);
}

void test_rdna3_w5_and_p15_safety() {
  // w5: null/non-positive n_pairs guard
  using namespace strata::glimmer::rdna3_asm_lmhead_lora_w5;
  assert(rdna3_pk_dot_f16x2(nullptr, nullptr, 16) == 0.0f);
  uint32_t dummy = 0u;
  assert(rdna3_pk_dot_f16x2(&dummy, &dummy, 0) == 0.0f);
  assert(rdna3_pk_dot_f16x2(&dummy, &dummy, -4) == 0.0f);

  // p15: simulate_wave32_dpp_softmax with all -inf / NaN produces finite 0.0f probs
  using namespace strata::glimmer::rdna3_p15;
  std::array<float, 32> all_ninf{};
  all_ninf.fill(-std::numeric_limits<float>::infinity());
  float out_max = 0.0f;
  float out_inv_sum = 0.0f;
  const auto probs = simulate_wave32_dpp_softmax(all_ninf, out_max, out_inv_sum);
  assert(out_inv_sum == 0.0f);
  for (float p : probs) {
    assert(std::isfinite(p) && p == 0.0f);
  }
}

}  // namespace

int main() {
  test_dflash2_drafter_validation_and_vocab_loop();
  test_adaptive_width_sanitize_and_bounds();
  test_adaptive_tree_overflow_and_thresholds();
  test_prefix_reuse_epoch_and_generation_fence();
  test_sse_utils_strict_rfc8259_and_stop_cap();
  test_mckp_quant_dispatch_f16_k_alignment();
  test_rdna3_w5_and_p15_safety();
  std::printf("test_speed_quality_s11p50: ALL PASS\n");
  return 0;
}
