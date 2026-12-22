#undef NDEBUG
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "engine/src/glimmer/glimmer_gpu_sampler.hpp"
#include "engine/src/glimmer/glimmer_hip_backend.hpp"
#include "engine/src/glimmer/glimmer_hybrid_kv_cache.hpp"
#include "engine/src/glimmer/glimmer_json_grammar_masker.hpp"
#include "engine/src/glimmer/glimmer_memory_planner.hpp"
#include "engine/src/glimmer/glimmer_prefix_radix_cache.hpp"
#include "engine/src/glimmer/glimmer_weight_loader.hpp"
#include "engine/src/prefill/prefill_env_config.hpp"
#include "engine/src/prefill/rocblas_tuning.hpp"

namespace {

void test_radix_cache_no_self_cycle_on_eviction() {
  strata::glimmer::radix::RadixCacheConfig cfg{};
  cfg.page_tokens = 4U;
  cfg.max_pages = 2U;
  cfg.max_nodes = 2U;
  strata::glimmer::radix::RadixPrefixCache cache(cfg);

  const std::vector<int32_t> p1 = {1, 2, 3, 4};
  const std::vector<uint32_t> ids1 = {10U};
  const auto r1 = cache.insert_prefix(p1, ids1);
  assert(r1.ok);
  assert(r1.leaf_node_id != strata::glimmer::radix::kInvalidNode);

  // Extending p1 requires allocating a child under r1.leaf_node_id when node/page budget is tight.
  // Before s11p55, r1.leaf_node_id could be evicted and reused as its own child (self-cycle).
  const std::vector<int32_t> p2 = {1, 2, 3, 4, 5, 6, 7, 8};
  const std::vector<uint32_t> ids2 = {10U, 11U};
  const auto r2 = cache.insert_prefix(p2, ids2);
  if (r2.ok) {
    assert(r2.leaf_node_id != r1.leaf_node_id);
  } else {
    const auto m = cache.match_prefix(p1);
    assert(m.matched_page_ids.size() == 1U);
  }
}

void test_hip_backend_epoch_and_signature() {
  strata::glimmer::hip_backend::GlimmerHipBackendConfig cfg{};
  cfg.model_cfg.vocab_size = 16U;
  cfg.enable_hip_graph = false;
  strata::glimmer::hip_backend::GlimmerHipBackend backend(cfg, nullptr);

  std::vector<float> logits(16U, 0.0f);
  assert(backend.forward_token(1, 0U, logits, nullptr, nullptr));
  const uint32_t ep1 = backend.published_adapter_epoch();

  // Invalid token_id must fail without advancing published_adapter_epoch_.
  assert(!backend.forward_token(-1, 1U, logits, nullptr, nullptr));
  assert(backend.published_adapter_epoch() == ep1);

  // Changing LoRA adapter scale must bump adapter_epoch_ even when count stays 1.
  strata::glimmer::lora::GlimmerLoraAdapter adapter;
  std::string err;
  assert(adapter.init_synthetic(4U, 8.0f, strata::glimmer::lora::LoraDtype::kFp16, 1U, err));
  strata::glimmer::lora::LoraAdapterStack stack{};
  assert(stack.push(&adapter, 1.0f));
  assert(backend.forward_token(2, 1U, logits, &stack, nullptr));
  const uint32_t ep2 = backend.published_adapter_epoch();
  assert(ep2 > ep1);

  stack.set_scale(0U, 0.5f);
  assert(backend.forward_token(3, 2U, logits, &stack, nullptr));
  const uint32_t ep3 = backend.published_adapter_epoch();
  assert(ep3 > ep2);
}

void test_gpu_sampler_inf_temp_and_minp() {
  using namespace strata::glimmer::gpu_sampler;
  DeviceSamplerParams p{};
  p.temperature = std::numeric_limits<float>::infinity();
  assert(p.is_greedy());
  p.temperature = -std::numeric_limits<float>::infinity();
  assert(p.is_greedy());
  p.temperature = std::numeric_limits<float>::quiet_NaN();
  assert(p.is_greedy());
  p.temperature = 0.8f;
  assert(!p.is_greedy());

  // min_p > 1.0f must still retain top-1 candidate and not drop to token 0.
  const std::vector<float> logits = {-5.0f, -2.0f, 10.0f, -1.0f};
  p.vocab_size = 4U;
  p.min_p = 1.5f;
  p.top_p = 1.0f;
  p.top_k = 0U;
  const auto res = sample_token_zero_sync_cpu(logits, p, {});
  assert(res.accepted_count == 1U);
  assert(res.accepted_tokens[0] == 2);

  // logits_to_softmax_f32 with +Inf temperature must produce finite probabilities.
  std::vector<float> probs(4U, 0.0f);
  detail::logits_to_softmax_f32(logits, std::numeric_limits<float>::infinity(), probs);
  float sum = 0.0f;
  for (float v : probs) {
    assert(std::isfinite(v) && v >= 0.0f);
    sum += v;
  }
  assert(std::fabs(sum - 1.0f) < 1e-4f);
}

void test_json_grammar_utf8_and_stop_token() {
  using namespace strata::glimmer::grammar;

  // Valid UTF-8 Japanese string in JSON
  assert(is_valid_json("{\"msg\":\"\xE3\x81\x82\"}"));
  // Lone continuation byte 0x80 inside string must be rejected
  assert(!is_valid_json("{\"msg\":\"\x80\"}"));
  // Overlong 2-byte UTF-8 sequence 0xC0 0xAF must be rejected
  assert(!is_valid_json("{\"msg\":\"\xC0\xAF\"}"));
  // UTF-16 surrogate U+D800 (0xED 0xA0 0x80) must be rejected
  assert(!is_valid_json("{\"msg\":\"\xED\xA0\x80\"}"));

  // Stop token allowed only when FSM is complete
  IncrementalJsonFsm fsm;
  VocabBitmask202k mask{};
  const std::array<std::string_view, 3> vocab = {"{", "}", " "};
  const std::array<uint32_t, 1> eos = {10U};

  assert(fsm.advance_bytes("{"));
  assert(!fsm.is_complete());
  (void)build_allowed_token_mask(fsm, vocab, mask, eos);
  assert(!mask.is_allowed(10U));

  assert(fsm.advance_bytes("}"));
  assert(fsm.is_complete());
  (void)build_allowed_token_mask(fsm, vocab, mask, eos);
  assert(mask.is_allowed(10U));
}

void test_mall_budget_and_memory_planner_overflow_safety() {
  strata::glimmer::kv::MallResidencyBudget budget{};
  budget.pinned_hot_kv_bytes = std::numeric_limits<size_t>::max() - 16U;
  // Before s11p55, addition wrapped around and returned true!
  assert(!budget.can_pin_page(strata::glimmer::kv::GlobalKvDtype::kQ8_0));

  strata::glimmer::mem::TargetHardware hw{};
  strata::glimmer::mem::PlanRequest req{};
  const auto plan = strata::glimmer::mem::plan_0ssd(hw, req);
  assert(plan.gpu_layers + plan.ram_layers <= strata::glimmer::GlimmerConfig::kNumLayers);
}

void test_weight_loader_atomic_failure() {
  strata::glimmer::loader::GlimmerModelWeightMap wmap;
  strata::glimmer::loader::MappedGgufFile empty_file;
  std::string err;
  assert(!wmap.load_from_mapped(std::move(empty_file),
                                strata::glimmer::loader::ArtifactKind::kTargetModel, err));
  assert(wmap.tensors.empty());
  assert(wmap.total_tensor_bytes == 0ULL);
}

void test_rocblas_tuning_atomic_load_and_prefill_env() {
  strata::prefill::rocblas_tuning::Table tbl;
  std::string err;
  assert(!tbl.load("/nonexistent/path/rocblas_tuning_s11p55.csv", "gfx1101", "100500", err));
  assert(tbl.rows().empty());

  assert(!strata::prefill::env_cfg::value_default_off("0"));
  assert(!strata::prefill::env_cfg::value_default_off("false"));
  assert(!strata::prefill::env_cfg::value_default_off("off"));
  assert(!strata::prefill::env_cfg::value_default_off("invalid_garbage"));
  assert(strata::prefill::env_cfg::value_default_off("1"));
  assert(strata::prefill::env_cfg::value_default_off("true"));
}

}  // namespace

int main() {
  test_radix_cache_no_self_cycle_on_eviction();
  test_hip_backend_epoch_and_signature();
  test_gpu_sampler_inf_temp_and_minp();
  test_json_grammar_utf8_and_stop_token();
  test_mall_budget_and_memory_planner_overflow_safety();
  test_weight_loader_atomic_failure();
  test_rocblas_tuning_atomic_load_and_prefill_env();
  std::printf("test_speed_quality_s11p55: ALL PASS\n");
  return 0;
}
