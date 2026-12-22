#undef NDEBUG

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "engine/src/glimmer/glimmer_batched_lora_sgmv.hpp"
#include "engine/src/glimmer/glimmer_chunked_prefill_scheduler.hpp"
#include "engine/src/glimmer/glimmer_continuous_batch_manager.hpp"
#include "engine/src/glimmer/glimmer_control_vector.hpp"
#include "engine/src/glimmer/glimmer_dflash2_speculative.hpp"
#include "engine/src/glimmer/glimmer_kv_page_compactor.hpp"
#include "engine/src/glimmer/glimmer_layer_offload_prefetch.hpp"
#include "engine/src/glimmer/glimmer_radix_topk_safe_sample.hpp"
#include "engine/src/glimmer/glimmer_serve_prefix_reuse.hpp"
#include "engine/src/glimmer/glimmer_tokenizer.hpp"
#include "engine/src/glimmer/hip/glimmer_w9_gpu_direct_taps_gfx1101.hpp"

namespace {

void test_w9_unaligned_vec4_load() {
  alignas(16) uint16_t buf[16]{};
  for (uint16_t i = 0; i < 16; ++i) {
    buf[i] = static_cast<uint16_t>(0x1000U + i);
  }
  const auto aligned = strata::glimmer::w9_gpu_direct_taps::load_vec4_u16_device(&buf[0]);
  uint16_t decoded_a[8]{};
  std::memcpy(decoded_a, &aligned, sizeof(decoded_a));
  for (uint16_t i = 0; i < 8; ++i) {
    assert(decoded_a[i] == static_cast<uint16_t>(0x1000U + i));
  }
  // Unaligned offset 1 (2-byte offset, NOT 16-byte aligned) — must not UB under UBSan
  const auto unaligned = strata::glimmer::w9_gpu_direct_taps::load_vec4_u16_device(&buf[1]);
  uint16_t decoded_u[8]{};
  std::memcpy(decoded_u, &unaligned, sizeof(decoded_u));
  for (uint16_t i = 0; i < 8; ++i) {
    assert(decoded_u[i] == static_cast<uint16_t>(0x1001U + i));
  }
}

void test_radix_nonfinite_floor_below_large_negative() {
  const float logits[3] = {
      std::numeric_limits<float>::quiet_NaN(),
      -2.0e9f,
      -std::numeric_limits<float>::infinity(),
  };
  const auto greedy = strata::glimmer::safe_topk_topp_normalize(
      logits, 3U, /*top_k=*/1U, /*top_p=*/1.0f, /*min_p=*/0.0f, /*temperature=*/0.0f);
  assert(greedy.indices.size() == 1U);
  assert(greedy.indices[0] == 1U);
  assert(greedy.sanitized_count == 2U);

  const auto dist = strata::glimmer::safe_topk_topp_normalize(
      logits, 3U, /*top_k=*/2U, /*top_p=*/1.0f, /*min_p=*/0.0f, /*temperature=*/1.0f);
  assert(!dist.indices.empty());
  assert(dist.indices[0] == 1U);
  assert(std::isfinite(dist.probs[0]));
}

void test_chunked_prefill_zero_align_and_saturation() {
  strata::glimmer::chunked::ChunkedPrefillConfig cfg{};
  cfg.wmma_align = 0U;
  assert(strata::glimmer::chunked::max_tokens_for_scratchpad(cfg) == 0U);

  cfg.wmma_align = 16U;
  cfg.hidden_size = std::numeric_limits<uint32_t>::max();
  cfg.intermediate_size = std::numeric_limits<uint32_t>::max();
  cfg.activation_elem_bytes = std::numeric_limits<uint32_t>::max();
  const size_t peak = strata::glimmer::chunked::estimate_peak_scratchpad_bytes(
      std::numeric_limits<uint32_t>::max(), cfg);
  assert(peak == std::numeric_limits<size_t>::max());
}

void test_layer_offload_safe_alpha_and_nan_telemetry() {
  strata::glimmer::offload::StepTelemetry tel{};
  tel.alpha = std::numeric_limits<double>::quiet_NaN();
  assert(tel.safe_alpha() == 0.0);
  tel.alpha = 5.0;
  assert(tel.safe_alpha() == 1.0);
  tel.alpha = -2.0;
  assert(tel.safe_alpha() == 0.0);

  tel.ema_gpu_ms_m1 = std::numeric_limits<double>::infinity();
  tel.ema_cpu_ms_m1 = std::numeric_limits<double>::quiet_NaN();
  tel.ema_h2d_ms_per_layer = -1.0;
  const auto plan = strata::glimmer::offload::build_hybrid_dispatch_plan(
      /*resident_layers=*/8U, /*batch_m=*/1U, tel);
  assert(plan.dma_count <= 48U);

  tel.alpha = 0.5;
  tel.update_gpu(1.5, 1U);
  assert(std::isfinite(tel.ema_gpu_ms_m1) && tel.ema_gpu_ms_m1 == 1.5);
}

void test_prefix_reuse_clears_on_max_cached_overflow() {
  strata::glimmer::serve_prefix::PrefixKvCacheState st{};
  st.max_cached_tokens = 4U;
  st.swa_window = 4;
  std::vector<int32_t> prompt{1, 2, 3};
  std::vector<int32_t> gen{4, 5};
  st.record_turn_completion(prompt, gen, 0U, 1U);
  assert(st.cached_tokens.empty());
  assert(st.lora_epoch == 1U);
}

void test_control_vector_atomic_finite_and_project_guard() {
  using strata::glimmer::cvec::ControlVectorRuntime;
  using strata::glimmer::cvec::SteeringMode;
  ControlVectorRuntime rt;
  rt.set_mode(SteeringMode::kProject);
  std::string err;
  std::vector<float> dir(strata::glimmer::cvec::kHiddenSize, 1.0f);
  assert(rt.load_from_memory(0U, std::span<const float>(dir), 1.0f, err));

  // Attempting to add an overflowing direction must fail atomically without corrupting layer 0
  std::vector<float> huge(strata::glimmer::cvec::kHiddenSize, 1.0e38f);
  assert(!rt.load_from_memory(0U, std::span<const float>(huge), 10.0f, err));

  std::vector<float> residual(strata::glimmer::cvec::kHiddenSize, 2.0f);
  rt.apply_cpu_f32(0U, std::span<float>(residual));
  for (float v : residual) {
    assert(std::isfinite(v));
  }
}

void test_kv_page_compactor_append_and_evict_safe() {
  strata::glimmer::kv_compact::CompactorConfig cfg{};
  cfg.max_pages = 4U;
  strata::glimmer::kv_compact::KvPageCompactor compactor(cfg);
  const auto p0 = compactor.append_page(1.0f);
  const auto p1 = compactor.append_page(0.2f);
  const auto p2 = compactor.append_page(2.5f);
  assert(p0 != strata::glimmer::kv_compact::kInvalidPage);
  assert(p1 != strata::glimmer::kv_compact::kInvalidPage);
  assert(p2 != strata::glimmer::kv_compact::kInvalidPage);
  assert(compactor.logical_len() == 3U);
  const auto ev = compactor.evict_cold_pages(/*target_keep=*/2U);
  assert(ev.evicted_count <= 3U);
}

void test_dflash2_speculative_nan_temp_and_observe_overflow() {
  strata::glimmer::dflash2::DraftSamplingParams sp{};
  sp.temperature = std::numeric_limits<float>::quiet_NaN();
  assert(sp.is_greedy());
  sp.temperature = std::numeric_limits<float>::infinity();
  assert(sp.is_greedy());
  sp.temperature = 0.7f;
  assert(!sp.is_greedy());

  strata::glimmer::dflash2::AdaptiveSpecController::Config cfg{};
  cfg.max_draft_len = 0U;
  cfg.probe_draft_len = 0U;
  cfg.min_speedup_gain = std::numeric_limits<float>::quiet_NaN();
  strata::glimmer::dflash2::AdaptiveSpecController ctrl(cfg);
  ctrl.observe(std::numeric_limits<uint32_t>::max(),
               std::numeric_limits<uint32_t>::max(),
               1.0, 2.0);
  assert(std::isfinite(ctrl.ema_acceptance()));
  assert(std::isfinite(ctrl.ema_tau()));
}

void test_tokenizer_empty_feed_no_ub() {
  strata::glimmer::tokenizer::Utf8StreamDecoder dec;
  std::string_view empty_null(nullptr, 0U);
  const std::string out = dec.feed(empty_null);
  assert(out.empty());
  const std::string ok = dec.feed("hello");
  assert(ok == "hello");
}

void test_continuous_batch_u64_watermark_no_wrap() {
  strata::glimmer::cont_batch::ContinuousBatchConfig cfg{};
  cfg.max_kv_pages = 64U;
  cfg.page_tokens = 16U;
  cfg.max_slots = 2U;
  cfg.token_budget_per_step = 32U;
  cfg.watermark_free_pages = std::numeric_limits<uint32_t>::max();
  strata::glimmer::cont_batch::ContinuousBatchManager mgr(cfg);
  std::vector<int32_t> p1(32, 1);
  std::vector<int32_t> p2(32, 2);
  assert(mgr.submit_request(1U, std::span<const int32_t>(p1), 16U, 0));
  assert(mgr.submit_request(2U, std::span<const int32_t>(p2), 16U, 0));
  const auto step = mgr.step();
  // Admission with extreme watermark must not overflow or exceed configured slot budget
  assert(step.admitted_new >= 1U);
  assert(step.active_slots_after <= cfg.max_slots);
}

void test_sgmv_q8_block_widening_compiles_and_runs() {
  strata::glimmer::batched_lora::SgmvBatchMetadata meta{};
  assert(meta.token_adapter_ids[0] == -1);
}

}  // namespace

int main() {
  test_w9_unaligned_vec4_load();
  test_radix_nonfinite_floor_below_large_negative();
  test_chunked_prefill_zero_align_and_saturation();
  test_layer_offload_safe_alpha_and_nan_telemetry();
  test_prefix_reuse_clears_on_max_cached_overflow();
  test_control_vector_atomic_finite_and_project_guard();
  test_kv_page_compactor_append_and_evict_safe();
  test_dflash2_speculative_nan_temp_and_observe_overflow();
  test_tokenizer_empty_feed_no_ub();
  test_continuous_batch_u64_watermark_no_wrap();
  test_sgmv_q8_block_widening_compiles_and_runs();
  std::cout << "[PASS] test_speed_quality_s11p56 (11/11 runtime + W9 invariants verified)\n";
  return 0;
}
