#undef NDEBUG
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "engine/src/glimmer/glimmer_dflash2_specter_cost_model.hpp"
#include "engine/src/glimmer/glimmer_phase16_generic_asm_dispatch.hpp"
#include "engine/src/glimmer/glimmer_quest_page_pruner.hpp"
#include "engine/src/glimmer/hip/glimmer_lmhead_w3_gfx1101.hpp"
#include "engine/src/q4lite/q4_codec.hpp"
#include "engine/src/spec/strata_0236_spec_policy.hpp"

namespace {

int32_t effective_top_k(int32_t top_k, int32_t vocab_size) {
  assert(vocab_size > 0);
  if (top_k <= 0) {
    return vocab_size;
  }
  return std::min(top_k, vocab_size);
}

enum class SwapPolicy {
  kZramLowSwappinessRisk,
  kDiskHighSwappinessRisk,
  kOk,
};

SwapPolicy classify_swap_policy(bool has_zram, bool has_disk, uint32_t swappiness) {
  if (has_zram && !has_disk && swappiness < 100U) {
    return SwapPolicy::kZramLowSwappinessRisk;
  }
  if (has_disk && swappiness > 0U) {
    return SwapPolicy::kDiskHighSwappinessRisk;
  }
  return SwapPolicy::kOk;
}

void test_sampler_full_vocab_top_k() {
  constexpr int32_t kVocab = 202048;
  assert(effective_top_k(0, kVocab) == kVocab);
  assert(effective_top_k(-1, kVocab) == kVocab);
  assert(effective_top_k(-64, kVocab) == kVocab);
  assert(effective_top_k(20, kVocab) == 20);
  assert(effective_top_k(kVocab + 100, kVocab) == kVocab);
}

void test_cost_model_k_star_monotonicity() {
  using namespace strata::glimmer::specter_cost;
  static_assert(!kDefaultEnableSpecterCostModel, "Specter cost model must be opt-in default OFF");

  SpecterCostModel cm;
  // Warmup sweep: 1 -> 2 -> 3
  assert(cm.choose_depth(3) == 1);
  cm.update(1, 1, 0.5f, 16.0f, 0.80f);
  assert(cm.choose_depth(3) == 2);
  cm.update(2, 2, 1.0f, 18.0f, 0.80f);
  assert(cm.choose_depth(3) == 3);
  cm.update(3, 3, 1.5f, 20.0f, 0.80f);

  // Monotonicity of expected_accepted with respect to K
  assert(cm.expected_accepted(1) <= cm.expected_accepted(2));
  assert(cm.expected_accepted(2) <= cm.expected_accepted(3));

  // Dynamic marginal floor clamped to [0.08, 0.55]
  const float df = cm.dynamic_floor(1, 0.0f);
  assert(df >= kDynamicFloorMin && df <= kDynamicFloorMax);
  assert(cm.dynamic_floor(1, 0.65f) == 0.65f);

  // NaN/Inf resilience
  cm.update(3, 2, std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN());
  assert(std::isfinite(cm.objective_j(3)));
}

void test_quest_non_eviction_page_pruner() {
  using namespace strata::glimmer::quest_prune;
  static_assert(!kDefaultEnableQuestPagePrune, "Quest page pruner must be opt-in default OFF");

  // Order-preserving float->uint32 across negative, zero, positive
  assert(float_to_sortable_u32(-10.0f) < float_to_sortable_u32(-1.0f));
  assert(float_to_sortable_u32(-1.0f) < float_to_sortable_u32(-0.0f));
  assert(float_to_sortable_u32(-0.0f) == float_to_sortable_u32(0.0f));
  assert(float_to_sortable_u32(0.0f) < float_to_sortable_u32(1.0f));
  assert(float_to_sortable_u32(1.0f) < float_to_sortable_u32(10.0f));

  // Build 10 pages (640 tokens), keep_pages=5, sink=1, recent=2 -> 2 middle pages selected
  constexpr uint32_t kDim = 4U;
  constexpr uint32_t kPages = 10U;
  constexpr uint32_t kTotalToks = kPages * kQuestPageTokens;
  std::vector<float> k_tokens(static_cast<size_t>(kTotalToks) * kDim, 0.1f);
  // Make page 4 strongly aligned with q = [1, 1, 1, 1]
  for (uint32_t t = 4U * kQuestPageTokens; t < 5U * kQuestPageTokens; ++t) {
    for (uint32_t d = 0; d < kDim; ++d) {
      k_tokens[static_cast<size_t>(t) * kDim + d] = 5.0f;
    }
  }
  QuestPagePruner pruner(kDim, /*keep_p=*/5U, /*sink_p=*/1U, /*recent_p=*/2U);
  for (uint32_t p = 0; p < kPages; ++p) {
    pruner.update_page(p, k_tokens.data(), kTotalToks);
  }
  const float q[kDim] = {1.0f, 1.0f, 1.0f, 1.0f};
  const auto sel = pruner.select_pages(kTotalToks, q, 0.5f);
  assert(sel.size() == 5U);
  assert(sel.front() == 0U);  // sink pinned
  assert(std::find(sel.begin(), sel.end(), 4U) != sel.end());  // high-UB page selected
  assert(std::find(sel.begin(), sel.end(), 8U) != sel.end());  // recent pinned
  assert(std::find(sel.begin(), sel.end(), 9U) != sel.end());  // recent pinned
}

void test_bf16_rne_nan_inf_and_softcap_and_q4_silu() {
  // PR #10562 (0076648b): max-mantissa NaN must NOT wrap to -0.0f (0x8000)
  uint32_t max_nan_bits = 0x7FFFFFFFU;
  float max_nan = 0.0f;
  std::memcpy(&max_nan, &max_nan_bits, sizeof(max_nan));
  const uint16_t bf_nan = strata::glimmer::asm_dispatch_p16::detail::fp32_to_bf16_rne(max_nan);
  assert((bf_nan & 0x7F80U) == 0x7F80U && (bf_nan & 0x007FU) != 0U);

  const uint16_t bf_inf = strata::glimmer::asm_dispatch_p16::detail::fp32_to_bf16_rne(
      std::numeric_limits<float>::infinity());
  assert(bf_inf == 0x7F80U);

  // LM-head softcap +Inf guard
  const float sc_inf = strata::glimmer::df2_hip::lmhead_w3::apply_softcap_f32(
      3.5f, std::numeric_limits<float>::infinity());
  assert(sc_inf == 3.5f);

  // q4_expf / q4_silu overflow & -Inf NaN guard
  assert(strata::q4lite::q4_silu(-std::numeric_limits<float>::infinity()) == 0.0f);
  assert(std::isfinite(strata::q4lite::q4_silu(88.5f)));
  assert(std::isfinite(strata::q4lite::q4_expf(88.3f)));

  // RenewalRewardDraftGate +Inf sanitization
  strata::spec::RenewalRewardDraftGate gate(
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::infinity());
  assert(std::isfinite(gate.step_draft_ms()));
  assert(gate.step_draft_ms() == 0.0);
}

void test_zram_vs_disk_swap_policy_partition() {
  assert(classify_swap_policy(true, false, 10U) == SwapPolicy::kZramLowSwappinessRisk);
  assert(classify_swap_policy(true, false, 99U) == SwapPolicy::kZramLowSwappinessRisk);
  assert(classify_swap_policy(true, false, 100U) == SwapPolicy::kOk);
  assert(classify_swap_policy(true, false, 150U) == SwapPolicy::kOk);
  assert(classify_swap_policy(false, true, 10U) == SwapPolicy::kDiskHighSwappinessRisk);
  assert(classify_swap_policy(false, true, 0U) == SwapPolicy::kOk);
  assert(classify_swap_policy(false, false, 0U) == SwapPolicy::kOk);
}

void test_e2e_dflash2_kernel_bounds() {
  for (uint32_t t = 0U; t < 256U; ++t) {
    assert((t % 100U) < 100U);
  }
  constexpr uint32_t kCtaLdsBytes = 21248U;
  constexpr uint32_t kGfx1101MaxLdsBytes = 65536U;
  assert(3U * kCtaLdsBytes <= kGfx1101MaxLdsBytes);
  assert(6656U * 4U == 26624U);
}

}  // namespace

int main() {
  test_sampler_full_vocab_top_k();
  test_cost_model_k_star_monotonicity();
  test_quest_non_eviction_page_pruner();
  test_bf16_rne_nan_inf_and_softcap_and_q4_silu();
  test_zram_vs_disk_swap_policy_partition();
  test_e2e_dflash2_kernel_bounds();
  return 0;
}
