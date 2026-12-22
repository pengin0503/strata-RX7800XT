// Wave s11p54 — Host-side C++20 ASan+UBSan verification for RX 7800 XT (gfx1101)
// P0/P1 safety fixes & optimizations across Prefill, Glimmer HIP/C++ runtime,
// Specter cost model, MTP tree, Shortlist LM-Head, PagedAttention, QuEST,
// Cascade Attention, Continuous Batch Manager, HIP Graph Bucket Cache, and
// Exclusive VRAM Arena.

#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "engine/src/prefill/hipblaslt_tuning.hpp"
#include "engine/src/prefill/qsa_prompt_attn_wave2_gfx1101.hpp"
#include "engine/src/prefill/swift_longctx_sdma_trim_w4_gfx1101.hpp"

#include "engine/src/glimmer/glimmer_cascade_attention.hpp"
#include "engine/src/glimmer/glimmer_continuous_batch_manager.hpp"
#include "engine/src/glimmer/glimmer_dflash2_specter_cost_model.hpp"
#include "engine/src/glimmer/glimmer_hip_graph_bucket_cache.hpp"
#include "engine/src/glimmer/glimmer_mtp_tree_spec.hpp"
#include "engine/src/glimmer/glimmer_paged_attn_block_table.hpp"
#include "engine/src/glimmer/glimmer_quest_page_pruner.hpp"
#include "engine/src/glimmer/glimmer_serve.hpp"
#include "engine/src/glimmer/glimmer_vocab_shortlist_lmhead.hpp"
#include "engine/src/glimmer/glimmer_w8_exclusive_vram_arena_gfx1101.hpp"
#include "engine/src/glimmer/hip/glimmer_draft_w4_gfx1101.hpp"
#include "engine/src/glimmer/hip/glimmer_w11_dflash2_flat_qsa_gfx1101.hpp"

namespace {

void test_hipblaslt_v2_same_major() {
  using strata::prefill::hipblaslt::v2_version_compatible;
  assert(v2_version_compatible(100500, 100500));
  assert(v2_version_compatible(100500, 100501));
  assert(!v2_version_compatible(100400, 100500));
  // Different major version must be rejected even when both >= 100500.
  assert(!v2_version_compatible(200500, 100500));
  assert(!v2_version_compatible(100500, 200500));
  assert(!v2_version_compatible(0, 100500));
  std::cout << "[PASS] hipblaslt_v2_same_major\n";
}

void test_sdma_coalesce_u64_no_wrap() {
  using strata::prefill::swift_longctx_w4::coalesce_sdma_page_spans;
  std::vector<uint32_t> pages = {0xFFFFFFFEu, 0xFFFFFFFFu, 0u};
  const auto res = coalesce_sdma_page_spans(pages);
  // 0xFFFFFFFE + 2 == 0x100000000 != 0, so page 0 MUST NOT coalesce with 0xFFFFFFFF.
  assert(res.spans.size() == 2u);
  assert(res.spans[0].start_page == 0u && res.spans[0].page_count == 1u);
  assert(res.spans[1].start_page == 0xFFFFFFFEu && res.spans[1].page_count == 2u);
  std::cout << "[PASS] sdma_coalesce_u64_no_wrap\n";
}

void test_qsa_negative_warp_dim0_rejected() {
  using strata::prefill::qsa_pair_w2::compute_kv_tile_addr;
  const auto bad = compute_kv_tile_addr(4, 128, 32, -1);
  assert(bad.row_kv_byte_off == 0 && bad.row_scale_elem_off == 0 && !bad.aligned_16b);
  const auto ok = compute_kv_tile_addr(4, 128, 32, 0);
  assert(ok.row_kv_byte_off == 512 && ok.aligned_16b);
  std::cout << "[PASS] qsa_negative_warp_dim0_rejected\n";
}

void test_draft_early_exit_nan_tau_sanitized() {
  using strata::glimmer::df2_hip::draft_w4::GlimmerDraftEarlyExitW4;
  GlimmerDraftEarlyExitW4::Config cfg{};
  cfg.min_steps = 1;
  cfg.max_steps = 4;
  cfg.tau = std::numeric_limits<float>::quiet_NaN();
  GlimmerDraftEarlyExitW4 ee(cfg);
  assert(std::isfinite(ee.config().tau));
  assert(ee.config().tau >= 0.0f && ee.config().tau <= 1.0f);

  cfg.tau = -5.0f;
  GlimmerDraftEarlyExitW4 ee_lo(cfg);
  assert(ee_lo.config().tau == 0.0f);

  cfg.tau = 5.0f;
  GlimmerDraftEarlyExitW4 ee_hi(cfg);
  assert(ee_hi.config().tau == 1.0f);
  std::cout << "[PASS] draft_early_exit_nan_tau_sanitized\n";
}

void test_flat_flash_view_bounds_and_overflow() {
  using strata::glimmer::w11_dflash2_flat_qsa::ContiguousFlatFlashView;
  using strata::glimmer::w11_dflash2_flat_qsa::FlatViewFallbackReason;
  using strata::glimmer::w11_dflash2_flat_qsa::PrefixSegmentSpan;

  ContiguousFlatFlashView view;
  // Base address near UINT64_MAX must fail with kInsufficientBytes (no wrap).
  PrefixSegmentSpan overflow_seg{};
  overflow_seg.base_addr = std::numeric_limits<uint64_t>::max() - 16ULL;
  overflow_seg.byte_size = 1024ULL;
  overflow_seg.token_offset = 0U;
  overflow_seg.token_count = 4U;
  overflow_seg.stride_bytes = 256U;
  overflow_seg.is_fp16 = true;
  auto dec_ov = view.configure(std::span<const PrefixSegmentSpan>(&overflow_seg, 1), 4U, 256U, true);
  assert(!dec_ov.use_flat_flash);
  assert(dec_ov.reason == FlatViewFallbackReason::kInsufficientBytes);

  // Valid flat view must reject out-of-bounds token_idx or in_token_byte_offset.
  PrefixSegmentSpan ok_seg{};
  ok_seg.base_addr = 0x200000ULL;
  ok_seg.byte_size = 1024ULL;
  ok_seg.token_offset = 0U;
  ok_seg.token_count = 4U;
  ok_seg.stride_bytes = 256U;
  ok_seg.is_fp16 = true;
  auto dec_ok = view.configure(std::span<const PrefixSegmentSpan>(&ok_seg, 1), 4U, 256U, true);
  assert(dec_ok.use_flat_flash);
  assert(view.resolve_token_addr(3U, 64U, {}, 255U) == 0x200000ULL + 3ULL * 256ULL + 255ULL);
  assert(view.resolve_token_addr(4U, 64U, {}, 0U) == 0ULL);
  assert(view.resolve_token_addr(0U, 64U, {}, 256U) == 0ULL);
  std::cout << "[PASS] flat_flash_view_bounds_and_overflow\n";
}

void test_glimmer_serve_json_extract_number_temperature() {
  // Verifies glimmer_serve.hpp compiles cleanly (P0 json_extract_double -> json_extract_number)
  // and extracts valid temperatures.
  const auto t = strata::glimmer::detail::json_extract_number(
      R"({"model":"glimmer","temperature":0.75,"stream":true})", "temperature");
  assert(t.has_value());
  assert(std::fabs(*t - 0.75) < 1e-6);
  std::cout << "[PASS] glimmer_serve_json_extract_number_temperature\n";
}

void test_specter_hysteresis_and_probe_rr() {
  using strata::glimmer::specter_cost::SpecterCostModel;
  SpecterCostModel m{};
  m.k_star = 1;
  m.obs = {1U, 1U, 1U, 1U, 1U};
  m.probe_rr = std::numeric_limits<int32_t>::max() - 1;
  m.steps_since_probe = 100;
  // Calling choose_depth must wrap probe_rr safely without signed overflow.
  const int32_t d1 = m.choose_depth(3, false);
  assert(d1 >= 1 && d1 <= 3);
  assert(m.probe_rr >= 0 && m.probe_rr < 3);
  std::cout << "[PASS] specter_hysteresis_and_probe_rr\n";
}

void test_mtp_tree_dup_prob_clamped() {
  using strata::glimmer::tree_spec::detail::collect_top_edges_for_node;
  using strata::glimmer::tree_spec::detail::StackFrontier;
  using strata::glimmer::tree_spec::TreeExpandConfig;
  using strata::glimmer::dflash2::DraftCandidateDist;

  DraftCandidateDist dist{};
  dist.count = 2U;
  dist.token_ids[0] = 42U;
  dist.probs[0] = 0.5f;
  dist.token_ids[1] = 42U;
  dist.probs[1] = 3.5f;  // Duplicate > 1.0 must be clamped to 1.0.

  TreeExpandConfig cfg{};
  cfg.branch_top_k = 4U;
  cfg.min_step_prob = 0.01f;
  cfg.min_cum_prob = 0.001f;
  StackFrontier frontier{};
  collect_top_edges_for_node(0, 0.0f, dist, cfg, frontier);
  assert(frontier.size == 1U);
  assert(frontier.data[0].token_id == 42U);
  assert(frontier.data[0].step_prob <= 1.0f);
  assert(frontier.data[0].cum_log_prob <= 0.0f);
  std::cout << "[PASS] mtp_tree_dup_prob_clamped\n";
}

void test_shortlist_nan_rejection_and_savings() {
  using strata::glimmer::lmhead::estimate_lmhead_savings;
  const auto rep = estimate_lmhead_savings(1U, 2048U, 16U, std::numeric_limits<double>::quiet_NaN());
  assert(std::isfinite(rep.expected_speedup_vs_naive));
  assert(rep.expected_speedup_vs_naive > 0.0);
  std::cout << "[PASS] shortlist_nan_rejection_and_savings\n";
}

void test_paged_attn_atomic_free_sequence() {
  using strata::glimmer::paged_attn::PagedKvBlockTable;
  PagedKvBlockTable tbl(8U, 64U);
  std::string err;
  assert(tbl.allocate_seq(1ULL, 128U, &err));
  assert(tbl.used_pages() == 2U);
  assert(tbl.free_pages() == 6U);
  assert(tbl.free_sequence(1ULL, &err));
  assert(tbl.used_pages() == 0U);
  assert(tbl.free_pages() == 8U);
  assert(!tbl.free_sequence(999ULL, &err));
  std::cout << "[PASS] paged_attn_atomic_free_sequence\n";
}

void test_quest_overflow_safe_pages() {
  using strata::glimmer::quest_prune::QuestPagePruner;
  QuestPagePruner pruner(4U, 1U, 1U, 4U);
  std::vector<float> k(4U * 4U, 1.0f);
  pruner.update_page(0U, k.data(), 4U);
  assert(pruner.pages[0].valid_tokens == 4U);
  // Large total_tokens near UINT32_MAX must not overflow select_pages.
  std::vector<float> q(4U, 1.0f);
  auto sel = pruner.select_pages(std::numeric_limits<uint32_t>::max(), q.data(), 0.5f);
  assert(sel.size() == 1U && sel[0] == 0U);
  std::cout << "[PASS] quest_overflow_safe_pages\n";
}

void test_cascade_attention_sink_budget_no_underflow() {
  using strata::glimmer::cascade::MallPrefixPinBudget;
  using strata::glimmer::cascade::MallPrefixPinConfig;
  MallPrefixPinConfig cfg{};
  cfg.mall_sink_budget_bytes = strata::glimmer::guard::kMallTotalBytes + 4096ULL;
  cfg.extra_mall_prefix_bytes = 1024ULL;
  MallPrefixPinBudget budget(cfg);
  const uint64_t b = budget.total_prefix_budget_bytes();
  assert(b <= strata::glimmer::guard::kMallTotalBytes);
  std::cout << "[PASS] cascade_attention_sink_budget_no_underflow\n";
}

void test_hip_graph_bucket_key_kv_bucket() {
  using strata::glimmer::graph_cache::GraphBucketKeyHash;
  using strata::glimmer::graph_cache::HipGraphBucketCache;
  using strata::glimmer::graph_cache::make_bucket_key;

  const auto k0 = make_bucket_key(4U, false, 1ULL, 2U, 0xABCULL, 0U);
  const auto k1 = make_bucket_key(4U, false, 1ULL, 2U, 0xABCULL, 1U);
  assert(!(k0 == k1));
  GraphBucketKeyHash hasher{};
  assert(hasher(k0) != hasher(k1));

  HipGraphBucketCache cache(8U);
  const auto r0 = cache.lookup_or_capture(k0, 100ULL);
  const auto r1 = cache.lookup_or_capture(k1, 200ULL);
  assert(!r0.hit && !r1.hit);
  assert(r0.graph_handle == 100ULL && r1.graph_handle == 200ULL);
  const auto r0_hit = cache.lookup_or_capture(k0, 999ULL);
  assert(r0_hit.hit && r0_hit.graph_handle == 100ULL);
  std::cout << "[PASS] hip_graph_bucket_key_kv_bucket\n";
}

void test_exclusive_vram_arena_sat_mul() {
  using strata::glimmer::w8_arena::ArenaBufferKind;
  using strata::glimmer::w8_arena::ExclusivePromptArenaPlanner;
  using strata::glimmer::w8_arena::GlimmerPromptShape;

  GlimmerPromptShape huge{};
  huge.batch = std::numeric_limits<uint32_t>::max();
  huge.hidden_size = std::numeric_limits<uint32_t>::max();
  const uint64_t bytes =
      ExclusivePromptArenaPlanner::raw_buffer_bytes(ArenaBufferKind::kCoreHiddenAct, huge);
  assert(bytes == std::numeric_limits<uint64_t>::max());
  std::cout << "[PASS] exclusive_vram_arena_sat_mul\n";
}

}  // namespace

int main() {
  test_hipblaslt_v2_same_major();
  test_sdma_coalesce_u64_no_wrap();
  test_qsa_negative_warp_dim0_rejected();
  test_draft_early_exit_nan_tau_sanitized();
  test_flat_flash_view_bounds_and_overflow();
  test_glimmer_serve_json_extract_number_temperature();
  test_specter_hysteresis_and_probe_rr();
  test_mtp_tree_dup_prob_clamped();
  test_shortlist_nan_rejection_and_savings();
  test_paged_attn_atomic_free_sequence();
  test_quest_overflow_safe_pages();
  test_cascade_attention_sink_budget_no_underflow();
  test_hip_graph_bucket_key_kv_bucket();
  test_exclusive_vram_arena_sat_mul();
  std::cout << "ALL S11P54 C++20 TESTS PASSED!\n";
  return 0;
}
