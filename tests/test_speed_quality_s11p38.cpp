#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <vector>

#include "glimmer/glimmer_batched_lora_sgmv.hpp"
#include "glimmer/glimmer_dflash2_adaptive_tree.hpp"
#include "glimmer/glimmer_dflash2_speculative.hpp"
#include "glimmer/glimmer_kv_page_compactor.hpp"
#include "glimmer/glimmer_mtp_tree_spec.hpp"
#include "glimmer/glimmer_prefix_radix_cache.hpp"
#include "glimmer/glimmer_radix_topk_safe_sample.hpp"
#include "glimmer/glimmer_runtime_engine.hpp"
#include "glimmer/glimmer_vocab_shortlist_lmhead.hpp"

namespace {

void test_shortlist_lmhead_avx2_and_inf() {
  using namespace strata::glimmer::lmhead;

  // Verify AVX2/FMA dot_row_f32 matches scalar across odd & aligned dimensions.
  const std::array<uint32_t, 7> dims = {1U, 7U, 31U, 32U, 33U, 63U, 257U};
  for (uint32_t d : dims) {
    std::vector<float> x(d), w(d);
    double ref = 0.0;
    for (uint32_t i = 0U; i < d; ++i) {
      x[i] = static_cast<float>((static_cast<int>(i % 13) - 6)) * 0.125f;
      w[i] = static_cast<float>((static_cast<int>((i * 3U) % 11) - 5)) * 0.25f;
      ref += static_cast<double>(x[i]) * static_cast<double>(w[i]);
    }
    const float got = dot_row_f32(x.data(), w.data(), d);
    assert(std::isfinite(got));
    assert(std::fabs(got - static_cast<float>(ref)) < 1e-4f);
  }

  // +Inf and NaN must both sanitize to -Inf (cannot hijack Top-K).
  assert(sanitize_logit_f32(std::numeric_limits<float>::quiet_NaN()) ==
         -std::numeric_limits<float>::infinity());
  assert(sanitize_logit_f32(std::numeric_limits<float>::infinity()) ==
         -std::numeric_limits<float>::infinity());
  assert(sanitize_logit_f32(1.5f) == 1.5f);

  // Exact fallback must clear stale shortlist_top1_prob.
  LmHeadEvalConfig cfg{};
  cfg.vocab_size = 16U;
  cfg.hidden_size = 8U;
  cfg.tile_size = 4U;
  cfg.top_k = 4U;
  cfg.apply_softcap = false;

  std::vector<float> hidden(cfg.hidden_size, 1.0f);
  std::vector<float> weight(static_cast<size_t>(cfg.vocab_size) * cfg.hidden_size, 0.0f);
  for (uint32_t v = 0U; v < cfg.vocab_size; ++v) {
    weight[static_cast<size_t>(v) * cfg.hidden_size] = static_cast<float>(v) * 0.01f;
  }
  VocabShortlistIndex idx(cfg.vocab_size, 16U);
  for (int32_t tid = 0; tid < 4; ++tid) idx.add_token(tid);
  ShortlistGateConfig gate{};
  gate.eval = cfg;
  gate.min_top1_margin = 100.0f;  // Force fallback to exact full-vocab scan.
  gate.min_top1_prob = 0.99f;
  gate.min_top1_logit = 100.0f;

  const auto res = score_shortlist_with_exact_fallback(hidden, weight, idx, gate);
  assert(res.valid);
  assert(res.fell_back_to_exact);
  assert(!res.shortlist_accepted);
  assert(res.shortlist_top1_prob == 0.0f);
  assert(res.argmax_token_id == 15);
}

void test_radix_topk_zero_copy_safe_sample() {
  using namespace strata::glimmer;

  // Mixed finite + NaN + +Inf + -Inf + -0.0f/+0.0f tie-break.
  std::vector<float> logits = {
      std::numeric_limits<float>::quiet_NaN(),
      -0.0f,
      0.0f,
      std::numeric_limits<float>::infinity(),
      3.5f,
      -std::numeric_limits<float>::infinity(),
      3.5f,
      1.25f,
  };
  const auto dist = safe_topk_topp_normalize(logits.data(), logits.size(), 4U, 1.0f, 0.0f, 1.0f);
  assert(dist.sanitized_count == 3U);
  assert(!dist.all_nonfinite_fallback);
  assert(dist.indices.size() == 4U);
  // 3.5f at index 4 then index 6 (tie-break ascending index), then 1.25f at 7, then 0.0f at 1.
  assert(dist.indices[0] == 4U);
  assert(dist.indices[1] == 6U);
  assert(dist.indices[2] == 7U);
  assert(dist.indices[3] == 1U);
  double psum = 0.0;
  for (float p : dist.probs) {
    assert(std::isfinite(p) && p >= 0.0f);
    psum += p;
  }
  assert(std::fabs(psum - 1.0) < 1e-5);

  // All non-finite fallback produces uniform valid probabilities without allocating safe_logits.
  std::vector<float> all_bad(16U, std::numeric_limits<float>::quiet_NaN());
  all_bad[3] = std::numeric_limits<float>::infinity();
  const auto fb = safe_topk_topp_normalize(all_bad.data(), all_bad.size(), 4U, 1.0f, 0.0f, 1.0f);
  assert(fb.all_nonfinite_fallback);
  assert(fb.sanitized_count == 16U);
  assert(fb.indices.size() == 4U);
  for (uint32_t i = 0U; i < 4U; ++i) {
    assert(fb.indices[i] == i);
    assert(std::fabs(fb.probs[i] - 0.25f) < 1e-5f);
  }
}

void test_mtp_tree_stack_frontier_and_dedup() {
  using namespace strata::glimmer::tree_spec;
  using namespace strata::glimmer::dflash2;

  TreeExpandConfig cfg{};
  cfg.max_nodes = 8U;
  cfg.max_depth = 3U;
  cfg.branch_top_k = 3U;
  cfg.min_step_prob = std::numeric_limits<float>::quiet_NaN();  // Must sanitize to 0.0f
  cfg.min_cum_prob = -0.5f;                                     // Must sanitize to 0.0f

  std::array<DraftCandidateDist, 3> steps{};
  for (uint32_t d = 0U; d < 3U; ++d) {
    steps[d].count = 3U;
    steps[d].token_ids[0] = 10U + d;
    steps[d].probs[0] = 0.6f;
    steps[d].token_ids[1] = 10U + d;  // Duplicate token_id
    steps[d].probs[1] = 0.7f;
    steps[d].token_ids[2] = 20U + d;
    steps[d].probs[2] = 0.25f;
  }
  const SpecTokenTree tree = expand_confident_tree(1U, steps, cfg);
  assert(tree.node_count >= 2U && tree.node_count <= 8U);

  // Verify tree with duplicate proposal entries does not produce invalid token.
  std::vector<float> p_row(32U, 0.0f);
  p_row[10] = 0.1f;
  p_row[20] = 0.9f;
  std::vector<std::span<const float>> rows(tree.node_count, std::span<const float>(p_row));
  DraftSamplingParams sp{};
  sp.temperature = 1.0f;
  std::mt19937_64 rng(42ULL);
  const auto vr = verify_tree_lossless(0U, tree, rows, sp, rng);
  assert(vr.accepted_path_len >= 1U);
  assert(vr.bonus_token < 32U);
}

void test_adaptive_tree_p_gt_099_no_ub() {
  using namespace strata::glimmer::adaptive_tree;
  // Regression test for Wave s11p38 P1 fix: p > 0.99f previously triggered std::clamp(val, lo, hi) UB.
  const float e_wide = AdaptiveTreeTopologyController::estimate_expected_accepted_drafts(
      TreeTopologyPreset::kWideShallowFan, 1.0f, 0.2f);
  const float e_bal = AdaptiveTreeTopologyController::estimate_expected_accepted_drafts(
      TreeTopologyPreset::kDeepChain, 0.995f, 0.1f);
  assert(std::isfinite(e_wide) && e_wide > 0.0f);
  assert(std::isfinite(e_bal) && e_bal > 0.0f);
}

void test_batched_lora_unaligned_byte_buffer() {
  using namespace strata::glimmer::batched_lora;
  // Regression test for Wave s11p38 P1 fix: unaligned byte storage under ASan/UBSan.
  constexpr uint32_t kIn = 37U;
  constexpr uint32_t kOut = 19U;
  constexpr uint32_t kRank = 4U;

  std::vector<uint8_t> raw_a(kRank * kIn * sizeof(float) + 16U, 0U);
  std::vector<uint8_t> raw_b(kOut * kRank * sizeof(float) + 16U, 0U);
  uint8_t* ptr_a = raw_a.data() + 1U;  // Deliberately misaligned (1-byte offset)
  uint8_t* ptr_b = raw_b.data() + 3U;  // Deliberately misaligned (3-byte offset)

  for (uint32_t i = 0U; i < kRank * kIn; ++i) {
    float v = 0.05f * static_cast<float>((i % 7U) + 1U);
    std::memcpy(ptr_a + static_cast<size_t>(i) * sizeof(float), &v, sizeof(float));
  }
  for (uint32_t i = 0U; i < kOut * kRank; ++i) {
    float v = 0.02f * static_cast<float>((i % 5U) + 1U);
    std::memcpy(ptr_b + static_cast<size_t>(i) * sizeof(float), &v, sizeof(float));
  }

#if defined(__AVX2__) && defined(__FMA__)
  // Exercise unaligned byte-level AVX2 dot & expand directly under ASan/UBSan.
  std::vector<float> x(kIn, 1.0f);
  uint32_t simd_ops = 0U;
  const float dot_val = detail::dot_fp32_avx2(x.data(), ptr_a, kIn, simd_ops);
  assert(std::isfinite(dot_val) && dot_val > 0.0f);
  std::vector<float> z(kRank, 1.0f);
  std::vector<float> y(kOut, 0.0f);
  detail::expand_fp32_avx2(z.data(), ptr_b, y.data(), kOut, kRank, 1.0f, simd_ops);
  for (float v : y) {
    assert(std::isfinite(v) && v > 0.0f);
  }
#endif
}

void test_adaptive_spec_controller_ema_alpha_sanitize() {
  using namespace strata::glimmer::dflash2;
  AdaptiveSpecController::Config cfg{};
  cfg.ema_alpha = std::numeric_limits<float>::quiet_NaN();
  AdaptiveSpecController ctrl(cfg);
  ctrl.observe(4U, 3U, 10.0, 20.0);
  assert(std::isfinite(ctrl.ema_rho()));
  assert(std::isfinite(ctrl.ema_tau()));
}

void test_prefix_radix_cache_and_kv_compactor() {
  // Prefix radix cache node recycling preserves correctness across eviction/re-insert.
  {
    using namespace strata::glimmer::radix;
    RadixCacheConfig cfg{};
    cfg.page_tokens = 4U;
    cfg.max_pages = 4U;
    cfg.max_nodes = 16U;
    RadixPrefixCache cache(cfg);

    std::vector<int32_t> t1 = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<strata::glimmer::kv::BlockId> p1 = {10U, 11U};
    auto r1 = cache.insert_prefix(t1, p1);
    assert(r1.ok);

    std::vector<int32_t> t2 = {9, 10, 11, 12, 13, 14, 15, 16};
    std::vector<strata::glimmer::kv::BlockId> p2 = {20U, 21U};
    auto r2 = cache.insert_prefix(t2, p2);
    assert(r2.ok);

    // Forces eviction + recycling of node slots
    std::vector<int32_t> t3 = {17, 18, 19, 20, 21, 22, 23, 24};
    std::vector<strata::glimmer::kv::BlockId> p3 = {30U, 31U};
    auto r3 = cache.insert_prefix(t3, p3);
    assert(r3.ok);
    const auto m3 = cache.match_prefix(t3);
    assert(m3.cache_hit && m3.matched_tokens == 8U);
  }

  // KV page compactor UINT32_MAX guard & repeated hoisted-scratch compaction.
  {
    using namespace strata::glimmer::kv_compact;
    CompactorConfig cfg{};
    cfg.max_pages = 16U;
    cfg.sink_pages = 1U;
    cfg.recent_pages = 2U;
    KvPageCompactor comp(cfg);
    for (uint32_t i = 0U; i < 10U; ++i) {
      const auto pid = comp.append_page(static_cast<float>(i));
      assert(pid != kInvalidPage);
    }
    auto ev = comp.evict_cold_pages(10U);
    assert(ev.target_met);
    auto cp = comp.defragment_page_table();
    assert(cp.fragmentation_after <= cp.fragmentation_before + 1e-6f);
  }
}

void test_runtime_engine_hoisted_scratch() {
  using namespace strata::glimmer::runtime;
  auto weights = GlimmerModelWeightsF32::make_tiny_synthetic(2U, 32U, 64U, 2U, 1U, 16U, 64U);
  auto backend = std::make_shared<GlimmerCpuBackend>(std::move(weights));
  GlimmerInferenceEngine engine(backend, 64U);

  GenerationRequest req{};
  req.prompt_tokens = {1, 2, 3};
  req.max_new_tokens = 6U;
  req.sampling.temperature = 0.0f;
  std::vector<int32_t> out;
  GenerationStats stats{};
  assert(engine.generate(req, out, stats));
  assert(out.size() == 6U);
  assert(stats.generated_tokens == 6U);
}

}  // namespace

int main() {
  test_shortlist_lmhead_avx2_and_inf();
  test_radix_topk_zero_copy_safe_sample();
  test_mtp_tree_stack_frontier_and_dedup();
  test_adaptive_tree_p_gt_099_no_ub();
  test_batched_lora_unaligned_byte_buffer();
  test_adaptive_spec_controller_ema_alpha_sanitize();
  test_prefix_radix_cache_and_kv_compactor();
  test_runtime_engine_hoisted_scratch();
  std::printf("PASS: test_speed_quality_s11p38 (all 8 test groups passed)\n");
  return 0;
}
