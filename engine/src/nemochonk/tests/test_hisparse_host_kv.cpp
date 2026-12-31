#include "nemochonk_hisparse_host_kv.hpp"
#include "nemochonk_moe_scheduler.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using namespace strata::nemochonk;

void test_architectural_constants_alignment() {
  assert(kHiSparseNumLayers == 40U);
  assert(kNumGdpLayers == 32U);
  assert(kNumDsaLayers == 8U);
  assert(kNumGdpLayers + kNumDsaLayers == kHiSparseNumLayers);
  assert(kDsaTopK == 2048U);
  assert(kMaxPositionEmbeddings == 1048576U);
  assert(kHiSparseIndexerPageTokens == 64U);
  assert(kv_payload_bytes_per_layer_per_token(HiSparseKvDtype::Fp8E4M3) == 512ULL);
  assert(kv_storage_bytes_per_layer_per_token(HiSparseKvDtype::Fp8E4M3) == 528ULL);
  assert(kv_storage_bytes_per_layer_per_token(HiSparseKvDtype::Q8_0) == 544ULL);
  assert(kv_storage_bytes_per_layer_per_token(HiSparseKvDtype::Bf16) == 1024ULL);
  assert(kHiSparseIndexerBytesPerToken == 1056ULL);
  std::printf("[PASS] test_architectural_constants_alignment\n");
}

void test_packed_block_geometry_and_hybrid_grouping() {
  HiSparseGeometryConfig cfg{};
  cfg.sparse_backend = SparseAttentionBackend::RocmAiterSparseMqa;
  cfg.indexer_page_tokens = 64U;
  cfg.context_tokens = 80000U;
  cfg.hot_cache_rows = 32768U;
  // Include 64 (must be rejected: never shrink sparse KV block to 64-token indexer page)
  // and 96 (not divisible by 64).
  cfg.candidate_pool_block_tokens = {64U, 96U, 128U, 256U, 512U, 1024U};

  const HiSparseBlockGeometry geom = resolve_hisparse_block_geometry(cfg);
  assert(geom.valid);
  assert(geom.num_layers == 40U);
  assert(geom.num_sparse_layers == 8U);
  assert(geom.num_gdp_layers == 32U);

  // Sparse block must NOT shrink to 64-token indexer page; backend min is 256 for ROCm AITER.
  assert(geom.sparse_kv_block_tokens >= 256U);
  assert(geom.sparse_kv_block_tokens > geom.indexer_page_tokens);
  assert(geom.indexer_page_tokens == 64U);
  assert((geom.sparse_kv_block_tokens % geom.indexer_page_tokens) == 0U);
  assert(geom.indexer_pages_per_sparse_block == geom.sparse_kv_block_tokens / 64U);

  // Verify 64 and 96 and 128 were rejected for RocmAiterSparseMqa (min 256).
  assert(geom.candidate_evals.size() == 6U);
  assert(!geom.candidate_evals[0].eligible); // 64
  assert(!geom.candidate_evals[1].eligible); // 96
  assert(!geom.candidate_evals[2].eligible); // 128 (< 256 backend min)
  assert(geom.candidate_evals[3].eligible);  // 256
  assert(geom.candidate_evals[4].eligible);  // 512
  assert(geom.candidate_evals[5].eligible);  // 1024

  // Verify independent GDP grouping vs naive unified-pool padding savings.
  assert(geom.gdp_state_gpu_group.kind == HybridLayerGroupKind::GdpRecurrentState);
  assert(geom.gdp_state_gpu_group.num_layers == 32U);
  assert(geom.gdp_state_gpu_group.block_tokens == 0U);
  assert(geom.gdp_state_gpu_group.total_group_bytes_per_request == kGdpTotalStateBytes);
  assert(geom.naive_padded_gpu_bytes_per_request > geom.packed_gpu_bytes_per_request);
  assert(geom.hybrid_grouping_savings_bytes ==
         (geom.naive_padded_gpu_bytes_per_request - geom.packed_gpu_bytes_per_request));
  // Naive padding inflates every sparse block (135 KiB) to GDP state size (792 KiB): > 500 MiB saved!
  assert(geom.hybrid_grouping_savings_bytes > 500ULL * kMiB);

  // Verify candidate selection picks least GPU bytes per request when hot_cache_rows isn't a multiple of 1024.
  HiSparseGeometryConfig odd_cfg = cfg;
  odd_cfg.hot_cache_rows = 4096U + 256U; // 4352: exact multiple of 256 (17 blocks), wastes 768 rows at 1024
  odd_cfg.candidate_pool_block_tokens = {256U, 512U, 1024U};
  const HiSparseBlockGeometry odd_geom = resolve_hisparse_block_geometry(odd_cfg);
  assert(odd_geom.valid);
  assert(odd_geom.sparse_kv_block_tokens == 256U);
  assert(odd_geom.candidate_evals[0].packed_gpu_bytes_per_request <
         odd_geom.candidate_evals[2].packed_gpu_bytes_per_request);

  // Verify explicit request to shrink sparse block to 64 is rejected.
  HiSparseGeometryConfig bad_cfg = cfg;
  bad_cfg.requested_sparse_block_tokens = 64U;
  const HiSparseBlockGeometry bad_geom = resolve_hisparse_block_geometry(bad_cfg);
  assert(!bad_geom.valid);

  // Verify replicated host pool sharing flag (`layer_tp_replicas` + `shared_host_pool`).
  HiSparseGeometryConfig shared_cfg = cfg;
  shared_cfg.layer_tp_replicas = 4U;
  shared_cfg.shared_host_pool = true;
  const HiSparseBlockGeometry shared_geom = resolve_hisparse_block_geometry(shared_cfg);
  assert(shared_geom.valid);

  HiSparseGeometryConfig unshared_cfg = shared_cfg;
  unshared_cfg.shared_host_pool = false;
  const HiSparseBlockGeometry unshared_geom = resolve_hisparse_block_geometry(unshared_cfg);
  assert(unshared_geom.valid);
  assert(unshared_geom.sparse_kv_host_group.total_group_bytes_per_request ==
         shared_geom.sparse_kv_host_group.total_group_bytes_per_request * 4ULL);

  std::printf("[PASS] test_packed_block_geometry_and_hybrid_grouping "
              "(sparse_blk=%u, idx_page=%u, grouping_savings=%.1f MiB)\n",
              geom.sparse_kv_block_tokens,
              geom.indexer_page_tokens,
              static_cast<double>(geom.hybrid_grouping_savings_bytes) / static_cast<double>(kMiB));
}

void test_vram_budget_80k_and_1m_rx7800xt() {
  // 80K FP8 KV: reproduces upstream Nano-95B (~0.23 GiB HiSparse vs ~0.45 GiB baseline).
  HiSparseVramPlanConfig cfg80k{};
  cfg80k.context_tokens = 80000U;
  cfg80k.kv_dtype = HiSparseKvDtype::Fp8E4M3;
  const HiSparseVramPlan p80k = plan_hisparse_vram_budget(cfg80k);
  assert(p80k.valid);
  assert(p80k.hisparse_gpu_kv_vram_gib >= 0.21 && p80k.hisparse_gpu_kv_vram_gib <= 0.26);
  assert(p80k.baseline_gpu_kv_vram_gib >= 0.43 && p80k.baseline_gpu_kv_vram_gib <= 0.47);
  assert(p80k.hisparse_gpu_kv_vram_bytes < p80k.baseline_gpu_kv_vram_bytes);
  assert(p80k.fits_rx7800xt_vram);
  assert(p80k.fits_host_ddr5_32gib);

  // 1M FP8 KV: reproduces upstream Nano-95B (~1.19 GiB HiSparse vs ~5.21 GiB baseline).
  HiSparseVramPlanConfig cfg1m{};
  cfg1m.context_tokens = kMaxPositionEmbeddings; // 1,048,576
  cfg1m.kv_dtype = HiSparseKvDtype::Fp8E4M3;
  const HiSparseVramPlan p1m = plan_hisparse_vram_budget(cfg1m);
  assert(p1m.valid);
  assert(p1m.hisparse_gpu_kv_vram_gib >= 1.15 && p1m.hisparse_gpu_kv_vram_gib <= 1.23);
  assert(p1m.baseline_gpu_kv_vram_gib >= 5.15 && p1m.baseline_gpu_kv_vram_gib <= 5.27);
  assert(p1m.gpu_vram_savings_ratio > 0.75); // >75% GPU KV VRAM saved at 1M
  assert(p1m.fits_rx7800xt_vram);
  assert(p1m.fits_host_ddr5_32gib);
  assert(p1m.hisparse_host_kv_ram_gib > 4.0 && p1m.hisparse_host_kv_ram_gib < 4.3);

  // 1M Q8_0 KV: fits RX 7800 XT VRAM + 32 GiB host DDR5 with 0-SSD swap.
  HiSparseVramPlanConfig cfg1m_q8 = cfg1m;
  cfg1m_q8.kv_dtype = HiSparseKvDtype::Q8_0;
  const HiSparseVramPlan p1m_q8 = plan_hisparse_vram_budget(cfg1m_q8);
  assert(p1m_q8.valid);
  assert(p1m_q8.fits_rx7800xt_vram);
  assert(p1m_q8.fits_host_ddr5_32gib);
  assert(p1m_q8.hisparse_host_kv_ram_bytes > p1m.hisparse_host_kv_ram_bytes);

  // 1M BF16 KV: 8.0 GiB host DDR5, still fits 10 GiB host KV headroom and 4 GiB GPU KV headroom.
  HiSparseVramPlanConfig cfg1m_bf16 = cfg1m;
  cfg1m_bf16.kv_dtype = HiSparseKvDtype::Bf16;
  const HiSparseVramPlan p1m_bf16 = plan_hisparse_vram_budget(cfg1m_bf16);
  assert(p1m_bf16.valid);
  assert(p1m_bf16.fits_rx7800xt_vram);
  assert(p1m_bf16.fits_host_ddr5_32gib);
  assert(std::fabs(p1m_bf16.hisparse_host_kv_ram_gib - 8.0) < 0.01);
  assert(p1m_bf16.baseline_gpu_kv_vram_gib > 9.0); // Would blow past RX 7800 XT headroom without HiSparse

  std::printf("[PASS] test_vram_budget_80k_and_1m_rx7800xt "
              "(80K: %.2f vs %.2f GiB; 1M FP8: %.2f vs %.2f GiB, host=%.2f GiB)\n",
              p80k.hisparse_gpu_kv_vram_gib,
              p80k.baseline_gpu_kv_vram_gib,
              p1m.hisparse_gpu_kv_vram_gib,
              p1m.baseline_gpu_kv_vram_gib,
              p1m.hisparse_host_kv_ram_gib);
}

void test_host_kv_pool_and_gather_hits_misses() {
  HiSparsePoolConfig cfg{};
  cfg.sparse_block_tokens = 256U;
  cfg.indexer_page_tokens = 64U;
  cfg.top_k = 16U;
  cfg.local_window_tokens = 16U;
  cfg.gpu_hot_cache_rows = 32U; // Holds local window (16) + 16 extra top-k rows
  cfg.kv_dtype = HiSparseKvDtype::Fp8E4M3;
  cfg.max_host_ram_bytes = 64ULL * kMiB;
  cfg.max_gpu_vram_bytes = 16ULL * kMiB;
  cfg.allocate_backing_storage = true;

  HiSparseHostKvPool pool(cfg);
  assert(pool.is_valid());
  const size_t row_sz = static_cast<size_t>(pool.row_bytes_all_layers());
  assert(row_sz == 8U * 528U);

  // Append 600 tokens (3 host pages of 256 tokens) with unique deterministic byte patterns.
  // Only promote the last 16 tokens (local window [584..599]) into GPU hot cache initially.
  constexpr uint32_t kTotalTokens = 600U;
  std::vector<uint8_t> row_buf(row_sz);
  for (uint32_t tok = 0U; tok < kTotalTokens; ++tok) {
    const uint8_t tag = static_cast<uint8_t>((tok * 37U + 11U) & 0xFFU);
    std::fill(row_buf.begin(), row_buf.end(), tag);
    // Stamp exact token id into first 4 bytes for strict integrity verification.
    std::memcpy(row_buf.data(), &tok, sizeof(tok));
    uint32_t out_idx = 0U;
    const bool promote = (tok >= kTotalTokens - cfg.local_window_tokens);
    assert(pool.append_token_row(row_buf, promote, &out_idx));
    assert(out_idx == tok);
  }
  assert(pool.seq_len() == kTotalTokens);
  assert(pool.allocated_host_pages() == 3U);

  // Gather 16 cold tokens from early pages (all misses on first gather).
  std::vector<uint32_t> cold_topk;
  for (uint32_t i = 0U; i < 16U; ++i) {
    cold_topk.push_back(i * 25U + 3U); // spans pages 0 and 1, outside local window [584..599]
  }

  const HiSparseGatherPlan plan1 = attend_paged_hisparse(pool, cold_topk, /*include_local_window=*/false);
  assert(plan1.valid);
  assert(plan1.total_selected_rows == 16U);
  assert(plan1.gpu_hit_count == 0U);
  assert(plan1.dma_miss_count == 16U);
  assert(plan1.hit_rate == 0.0);
  assert(plan1.dma_bytes == 16ULL * pool.row_bytes_all_layers());

  // Verify exact byte-for-byte payload integrity in GPU hot cache and page/offset mapping.
  for (const GatherSlotEntry& e : plan1.entries) {
    assert(!e.is_gpu_hit);
    assert(e.host_page_id == e.global_token_idx / 256U);
    assert(e.offset_in_page == e.global_token_idx % 256U);
    const auto gpu_row = pool.read_gpu_hot_slot(e.gpu_hot_slot);
    const auto host_row = pool.read_host_row(e.global_token_idx);
    assert(gpu_row.size() == row_sz);
    assert(host_row.size() == row_sz);
    assert(std::memcmp(gpu_row.data(), host_row.data(), row_sz) == 0);
    uint32_t stamped_tok = 0U;
    std::memcpy(&stamped_tok, gpu_row.data(), sizeof(stamped_tok));
    assert(stamped_tok == e.global_token_idx);
  }

  // Second gather of the exact same 16 rows -> 100% GPU hits, 0 DMA bytes.
  const HiSparseGatherPlan plan2 = attend_paged_hisparse(pool, cold_topk, /*include_local_window=*/false);
  assert(plan2.valid);
  assert(plan2.total_selected_rows == 16U);
  assert(plan2.gpu_hit_count == 16U);
  assert(plan2.dma_miss_count == 0U);
  assert(plan2.hit_rate == 1.0);
  assert(plan2.dma_bytes == 0ULL);

  // Mixed gather: 8 already-hot rows + 8 brand-new cold rows -> 50% hit rate,
  // and local window [584..599] must remain resident (protected from LRU eviction).
  std::vector<uint32_t> mixed_topk;
  for (uint32_t i = 0U; i < 8U; ++i) {
    mixed_topk.push_back(cold_topk[i]); // hot
  }
  for (uint32_t i = 0U; i < 8U; ++i) {
    mixed_topk.push_back(400U + i * 10U); // cold
  }
  const HiSparseGatherPlan plan3 = attend_paged_hisparse(pool, mixed_topk, /*include_local_window=*/false);
  assert(plan3.valid);
  assert(plan3.total_selected_rows == 16U);
  assert(plan3.gpu_hit_count == 8U);
  assert(plan3.dma_miss_count == 8U);
  assert(std::fabs(plan3.hit_rate - 0.5) < 1e-9);
  assert(plan3.dma_bytes == 8ULL * pool.row_bytes_all_layers());

  // Confirm all 16 local-window tokens are still resident in GPU hot cache (not evicted!).
  for (uint32_t tok = kTotalTokens - cfg.local_window_tokens; tok < kTotalTokens; ++tok) {
    assert(pool.is_token_in_gpu_hot(tok));
  }

  // Confirm host RAM ceiling enforcement (0-SSD swap invariant).
  HiSparsePoolConfig tiny_host_cfg = cfg;
  tiny_host_cfg.max_host_ram_bytes = pool.page_bytes_all_layers() * 2ULL; // Only 2 host pages allowed
  tiny_host_cfg.allocate_backing_storage = false;
  HiSparseHostKvPool bounded_pool(tiny_host_cfg);
  assert(bounded_pool.is_valid());
  assert(bounded_pool.max_host_pages() == 2U);
  assert(bounded_pool.append_bulk_rows(512U, false));
  assert(!bounded_pool.append_bulk_rows(1U, false)); // 513th token needs 3rd page -> rejected!

  // Dry-run 1M-context pool sizing check (metadata-only, fast).
  HiSparsePoolConfig full_1m_cfg{};
  full_1m_cfg.sparse_block_tokens = 256U;
  full_1m_cfg.indexer_page_tokens = 64U;
  full_1m_cfg.top_k = kDsaTopK;
  full_1m_cfg.local_window_tokens = 2048U;
  full_1m_cfg.gpu_hot_cache_rows = 4096U;
  full_1m_cfg.kv_dtype = HiSparseKvDtype::Fp8E4M3;
  full_1m_cfg.max_host_ram_bytes = 8ULL * kGiB;
  full_1m_cfg.max_gpu_vram_bytes = 2ULL * kGiB;
  full_1m_cfg.allocate_backing_storage = false;
  HiSparseHostKvPool pool_1m(full_1m_cfg);
  assert(pool_1m.is_valid());
  assert(pool_1m.append_bulk_rows(kMaxPositionEmbeddings, /*promote_tail_local_window=*/true));
  assert(pool_1m.allocated_host_pages() == kMaxPositionEmbeddings / 256U);
  assert(pool_1m.host_allocated_bytes() <= full_1m_cfg.max_host_ram_bytes);

  // Gather full top_k=2048 across 1M context + 2048 local window = 4096 slots.
  std::vector<uint32_t> topk_1m;
  topk_1m.reserve(kDsaTopK);
  for (uint32_t i = 0U; i < kDsaTopK; ++i) {
    topk_1m.push_back(i * 500U); // Spread across [0, 1,023,500]
  }
  const HiSparseGatherPlan plan_1m =
      attend_paged_hisparse(pool_1m, topk_1m, /*include_local_window=*/true);
  assert(plan_1m.valid);
  assert(plan_1m.total_selected_rows == 4096U);
  assert(plan_1m.gpu_hit_count == 2048U);  // Local window already resident
  assert(plan_1m.dma_miss_count == 2048U); // Cold top-k rows fetched via H2D DMA
  assert(std::fabs(plan_1m.hit_rate - 0.5) < 1e-9);

  std::printf("[PASS] test_host_kv_pool_and_gather_hits_misses "
              "(1M gather: %u hits / %u misses, dma=%.2f MiB)\n",
              plan_1m.gpu_hit_count,
              plan_1m.dma_miss_count,
              static_cast<double>(plan_1m.dma_bytes) / static_cast<double>(kMiB));
}

void test_sparse_mqa_prefill_rebase() {
  constexpr uint32_t kPrefix = 65536U;
  constexpr uint32_t kChunkLen = 512U;
  constexpr uint32_t kSparseBlock = 256U;

  SparseMqaPrefillRebase rebase(kPrefix, kChunkLen, kSparseBlock);
  assert(rebase.is_valid());
  assert(rebase.total_seq_len_after_chunk() == kPrefix + kChunkLen);

  // Round-trip coordinate integrity across chunk boundaries.
  for (uint32_t local = 0U; local < kChunkLen; local += 37U) {
    const auto g = rebase.local_to_global(local);
    assert(g.has_value());
    assert(*g == kPrefix + local);
    const auto back = rebase.global_to_local(*g);
    assert(back.has_value());
    assert(*back == local);
  }
  assert(!rebase.local_to_global(kChunkLen).has_value());
  assert(!rebase.global_to_local(kPrefix - 1U).has_value());
  assert(!rebase.global_to_local(kPrefix + kChunkLen).has_value());

  // Rebase mixed prefix + local + future (non-causal) + duplicate candidates for local_query_idx=100.
  // query_global_pos = 65536 + 100 = 65636.
  const std::vector<uint32_t> raw_candidates = {
      1024U, 0U, 65535U, 65536U, 65636U, 65637U, 65900U, 1024U, 30000U};
  const RebasedChunkSelection sel = rebase.rebase_selection(100U, raw_candidates, kDsaTopK);
  assert(sel.valid);
  assert(sel.query_global_pos == 65636U);
  // 65637 and 65900 filtered (future), duplicate 1024 removed -> 6 sorted causal rows.
  const std::vector<uint32_t> expected = {0U, 1024U, 30000U, 65535U, 65536U, 65636U};
  assert(sel.global_topk_rows == expected);
  assert(sel.host_page_ids.size() == expected.size());
  assert(sel.offsets_in_page.size() == expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    assert(sel.host_page_ids[i] * kSparseBlock + sel.offsets_in_page[i] == expected[i]);
    assert(sel.offsets_in_page[i] < kSparseBlock);
  }

  // Rebase chunk-local indices [0, 50, 100, 120] for local_query_idx=100 (120 must be masked).
  const std::vector<uint32_t> local_cands = {50U, 0U, 100U, 120U};
  const RebasedChunkSelection local_sel = rebase.rebase_local_indices(100U, local_cands, kDsaTopK);
  assert(local_sel.valid);
  assert(local_sel.global_topk_rows.size() == 3U);
  assert(local_sel.global_topk_rows[0] == kPrefix + 0U);
  assert(local_sel.global_topk_rows[1] == kPrefix + 50U);
  assert(local_sel.global_topk_rows[2] == kPrefix + 100U);

  // Overflow / context-bound guard.
  SparseMqaPrefillRebase overflow_rebase(kMaxPositionEmbeddings - 10U, 20U, kSparseBlock);
  assert(!overflow_rebase.is_valid());

  std::printf("[PASS] test_sparse_mqa_prefill_rebase\n");
}

void test_kv_resident_and_grow_plan() {
  { // Charge scale bytes, page padding and the resident indexer on the proper side.
    constexpr uint64_t row=8ULL*528ULL;
    auto fixed=nano_host_kv_footprint(true,257,true,32,false,16*kGiB);
    assert(fixed.ram_bytes==512*row && fixed.gpu_bytes==32*row+320*kHiSparseIndexerBytesPerToken);
    auto grow=nano_host_kv_footprint(true,257,true,32,true,16*kGiB);
    assert(grow.ram_bytes==fixed.ram_bytes && grow.gpu_bytes-fixed.gpu_bytes==225*row);
    auto off=nano_host_kv_footprint(false,257,true,32,false,16*kGiB);
    assert(!off.ram_bytes && !off.gpu_bytes);
    QuantCodecRegistry reg{}; HeterogeneousQuantPlan plan{}; plan.context_tokens=257;
    ResidencyBudget budget{}; auto old=evaluate_zero_ssd_plan(reg,plan,budget); assert(old.valid);
    plan.host_kv=fixed; budget.ram_budget_bytes=old.total_ram_bytes+fixed.ram_bytes-1;
    auto next=evaluate_zero_ssd_plan(reg,plan,budget);
    assert(next.valid && !next.fits_ram && next.total_ram_bytes==old.total_ram_bytes+fixed.ram_bytes);
    assert(next.dsa_kv_bytes==fixed.gpu_bytes);
  }
  {
    const NanoKvResidentGrowPlan p = plan_nano_kv_resident_grow(-1, -1, 131072U);
    assert(!p.host_kv_enabled && !p.kv_grow && p.gpu_hot_cache_rows == 4096U);
  }
  {
    const NanoKvResidentGrowPlan p = plan_nano_kv_resident_grow(0, 1, 131072U);
    assert(!p.host_kv_enabled && !p.kv_grow);  // explicit --kv-resident 0 wins over --kv-grow
  }
  {
    const NanoKvResidentGrowPlan p = plan_nano_kv_resident_grow(32768, -1, 131072U);
    assert(p.host_kv_enabled && !p.kv_grow && p.gpu_hot_cache_rows == 32768U);
    assert(std::strcmp(p.reason, "explicit (--kv-resident)") == 0);
  }
  {
    const NanoKvResidentGrowPlan p = plan_nano_kv_resident_grow(100, -1, 131072U);
    assert(p.host_kv_enabled && p.gpu_hot_cache_rows == kNanoKvResidentMinCells);
  }
  {
    const NanoKvResidentGrowPlan p = plan_nano_kv_resident_grow(4097, -1, 131072U);
    assert(p.host_kv_enabled && p.gpu_hot_cache_rows == 4352U);  // rounded up to 256 cells
  }
  {
    const NanoKvResidentGrowPlan p = plan_nano_kv_resident_grow(16384, 1, 131072U);
    assert(p.host_kv_enabled && p.kv_grow && p.gpu_hot_cache_rows == 16384U);
  }
  {
    const NanoKvResidentGrowPlan p = plan_nano_kv_resident_grow(-1, 1, 131072U);
    assert(p.host_kv_enabled && p.kv_grow && p.gpu_hot_cache_rows == 4096U);
    assert(std::strcmp(p.reason, "explicit (--kv-grow)") == 0);
  }
  {
    const NanoKvResidentGrowPlan p = plan_nano_kv_resident_grow(-1, 0, 131072U, 2048U);
    assert(p.host_kv_enabled && !p.kv_grow && p.gpu_hot_cache_rows == 2048U);
    assert(std::strcmp(p.reason, "explicit (--no-kv-grow)") == 0);
  }
  {
    const NanoKvResidentGrowPlan p = plan_nano_kv_resident_grow(131072, -1, 131072U);
    assert(!p.host_kv_enabled && !p.kv_grow);  // resident >= ctx -> VRAM KV path
    assert(std::strcmp(p.reason, "resident >= ctx (using VRAM KV)") == 0);
  }

  HiSparsePoolConfig base{};
  base.sparse_block_tokens = 256U;
  base.indexer_page_tokens = 64U;
  base.top_k = 16U;
  base.local_window_tokens = 8U;
  base.gpu_hot_cache_rows = 16U;
  base.max_gpu_hot_cache_rows = 64U;
  base.kv_dtype = HiSparseKvDtype::Fp8E4M3;
  base.max_host_ram_bytes = 64ULL * kMiB;
  base.max_gpu_vram_bytes = 64ULL * 528ULL * 8ULL;  // exactly 64 rows of 8 sparse layers
  base.allocate_backing_storage = true;

  {
    HiSparsePoolConfig cfg = base;
    cfg.kv_grow = true;
    HiSparseHostKvPool pool(cfg);
    assert(pool.is_valid());
    const size_t row_sz = static_cast<size_t>(pool.row_bytes_all_layers());
    assert(pool.gpu_hot_cache_bytes() == 16ULL * row_sz);
    std::vector<uint8_t> row(row_sz);
    const uint8_t* published = nullptr;
    for (uint32_t tok = 0U; tok < 20U; ++tok) {
      if (tok==1) published=pool.read_gpu_hot_slot(0).data();
      std::fill(row.begin(), row.end(), static_cast<uint8_t>(tok));
      std::memcpy(row.data(), &tok, sizeof(tok));
      assert(pool.append_token_row(row, /*promote_to_gpu_hot=*/true));
    }
    assert(published && pool.read_gpu_hot_slot(0).data()==published);
    // 16 -> 32 on the first append needing a 17th slot (doubling growth up to the cap).
    assert(pool.gpu_hot_cache_bytes() == 32ULL * row_sz);
    assert(pool.config().gpu_hot_cache_rows == 32U);
    for (uint32_t tok = 0U; tok < 20U; ++tok) {
      assert(pool.is_token_in_gpu_hot(tok));
    }
    // Grow to the 64-row cap and then keep capacity capped while LRU evicts.
    for (uint32_t tok = 20U; tok < 80U; ++tok) {
      std::fill(row.begin(), row.end(), static_cast<uint8_t>(tok));
      std::memcpy(row.data(), &tok, sizeof(tok));
      assert(pool.append_token_row(row, /*promote_to_gpu_hot=*/true));
    }
    assert(pool.gpu_hot_cache_bytes() == 64ULL * row_sz);
    assert(pool.config().gpu_hot_cache_rows == 64U);
    assert(pool.seq_len() == 80U);
    // Tail local window remains hot after eviction pressure.
    for (uint32_t tok = 72U; tok < 80U; ++tok) {
      assert(pool.is_token_in_gpu_hot(tok));
    }
    // Gather larger than the initial 16-row capacity grows/fits inside the 64-row cap.
    std::vector<uint32_t> rows;
    for (uint32_t tok = 0U; tok < 48U; ++tok) rows.push_back(tok);
    const HiSparseGatherPlan plan = attend_paged_hisparse(pool, rows, false);
    assert(plan.valid && plan.total_selected_rows == 48U);
  }
  // On checkpoint restore retain only whole growth slabs needed by live
  // rows or the incoming prompt. An ordinary MTP rewind does not churn slabs.
  for (bool materialize : {false, true}) {
    HiSparsePoolConfig cfg = base; cfg.kv_grow = true;
    cfg.allocate_backing_storage = materialize;
    HiSparseHostKvPool pool(cfg);
    const size_t rb = static_cast<size_t>(pool.row_bytes_all_layers());
    std::vector<uint8_t> row(rb, 91U);
    for (unsigned i=0; i<55; ++i) assert(pool.append_token_row(row));
    assert(pool.gpu_hot_cache_bytes() == 64U * rb);
    const auto* first = pool.read_gpu_hot_slot(0).data();
    assert(pool.rewind_to(24)); // speculative rejection: no premature trim
    assert(pool.gpu_hot_cache_bytes() == 64U * rb);
    assert(pool.rewind_to(24,48)); // new prompt will need the 64-slot slab
    assert(pool.gpu_hot_cache_bytes() == 64U * rb);
    assert(pool.rewind_to(24,24)); // tail now unneeded; preserve accepted slots
    assert(pool.gpu_hot_cache_bytes() == 32U * rb);
    for (unsigned i=0; i<24; ++i) assert(pool.is_token_in_gpu_hot(i));
    assert(pool.read_gpu_hot_slot(0).data() == first);
    // No truncated indices left in the free list, even after regrowth.
    for (unsigned i=24; i<46; ++i) assert(pool.append_token_row(row));
    for (unsigned i=0; i<46; ++i) assert(pool.is_token_in_gpu_hot(i));
    assert(pool.gpu_hot_cache_bytes() == 64U * rb);
    assert(pool.rewind_to(0,0));
    assert(pool.gpu_hot_cache_bytes() == 16U * rb);
    assert(pool.allocated_host_pages() == 0U);
  }
  {
    HiSparsePoolConfig cfg = base;
    cfg.kv_grow = false;
    HiSparseHostKvPool pool(cfg);
    assert(pool.is_valid());
    const size_t row_sz = static_cast<size_t>(pool.row_bytes_all_layers());
    std::vector<uint8_t> row(row_sz);
    for (uint32_t tok = 0U; tok < 20U; ++tok) {
      std::fill(row.begin(), row.end(), static_cast<uint8_t>(tok));
      assert(pool.append_token_row(row, true));
    }
    assert(pool.gpu_hot_cache_bytes() == 16ULL * row_sz);
    assert(pool.config().gpu_hot_cache_rows == 16U);
    assert(!pool.is_token_in_gpu_hot(0U));  // fixed ring evicted oldest
    assert(pool.is_token_in_gpu_hot(19U));
  }
  {
    HiSparsePoolConfig cfg = base;
    cfg.kv_grow = true;
    cfg.max_gpu_hot_cache_rows = 24U;
    HiSparseHostKvPool pool(cfg);
    assert(pool.is_valid());
    const size_t row_sz = static_cast<size_t>(pool.row_bytes_all_layers());
    std::vector<uint8_t> row(row_sz);
    for (uint32_t tok = 0U; tok < 30U; ++tok) {
      assert(pool.append_token_row(row, true));
    }
    assert(pool.gpu_hot_cache_bytes() == 24ULL * row_sz);  // growth respects max_gpu_hot_cache_rows
    assert(pool.config().gpu_hot_cache_rows == 24U);
  }
  std::printf("[PASS] test_kv_resident_and_grow_plan\n");
}

} // namespace

static void test_large_gather_slot_identity() {
  using namespace strata::nemochonk;
  HiSparsePoolConfig cfg{};
  cfg.gpu_hot_cache_rows=4096; cfg.local_window_tokens=2048; cfg.allocate_backing_storage=false;
  HiSparseHostKvPool pool(cfg);
  assert(pool.is_valid() && pool.append_bulk_rows(131072));
  uint32_t rng=33U;
  auto next=[&]{rng^=rng<<13; rng^=rng>>17; rng^=rng<<5; return rng;};
  // Same RNG history as the original LRU reference experiment, including
  // the 1M score samples; checksum covers actual slot, token and hit flag.
  for (uint32_t i=0;i<1048576;++i) (void)next();
  uint64_t checksum=0;
  std::vector<uint32_t> ids(2048);
  for (int i=0;i<500;++i) {
    for(auto& x:ids)x=next()%131072U;
    const auto plan=pool.attend_paged_hisparse(ids,true);
    assert(plan.valid);
    for(const auto& e:plan.entries)
      checksum=checksum*31U+e.gpu_hot_slot+e.global_token_idx+e.is_gpu_hit;
  }
  assert(checksum==14029769796102323924ULL);
  std::puts("[PASS] 500 large gather exact original LRU slot/hit identities");
}

static void test_bounded_rebase_oracle() {
  using namespace strata::nemochonk;
  uint32_t rng=41;auto next=[&]{rng=rng*1664525U+1013904223U;return rng;};
  SparseMqaPrefillRebase r(32000,32768,256,1048576);
  std::vector<uint32_t> ids(131072);
  for(uint32_t iter=0;iter<80;++iter) {
    for(auto& x:ids)x=next()%((iter%3==0)?4096U:65536U);
    if(iter%2==0)std::sort(ids.begin(),ids.end());
    const uint32_t k=1+next()%2048,q=next()%32768;
    for(int local=0;local<2;++local) {
      const auto result=local?r.rebase_local_indices(q,ids,k):r.rebase_selection(q,ids,k);
      std::vector<uint32_t> want;
      for(uint32_t v:ids)if(v<=(local?q:32000+q))want.push_back(v+(local?32000U:0U));
      std::sort(want.begin(),want.end());
      want.erase(std::unique(want.begin(),want.end()),want.end());
      if(want.size()>k)want.erase(want.begin(),want.end()-k);
      assert(result.valid&&result.global_topk_rows==want);
      for(size_t i=0;i<want.size();++i)assert(result.host_page_ids[i]==want[i]/256&&result.offsets_in_page[i]==want[i]%256);
    }
  }
  std::puts("[PASS] 160 long causal rebase cases match full-sort oracle");
}

static void test_mixed_row_publication_and_window_changes() {
  using namespace strata::nemochonk;
  HiSparsePoolConfig c{};c.num_sparse_layers=1;c.gpu_hot_cache_rows=8;c.max_gpu_hot_cache_rows=32;
  c.kv_grow=true;c.local_window_tokens=12;c.top_k=8;c.sparse_block_tokens=8;c.indexer_page_tokens=2;
  HiSparseHostKvPool pool(c);
  std::vector<uint8_t> row(pool.row_bytes_all_layers());
  std::vector<uint8_t> expected;
  uint32_t rng=42;auto next=[&]{rng=rng*1664525U+1013904223U;return rng;};
  for(uint32_t step=0;step<1200;++step) {
    const auto action=next()%7;
    if(action==0 && !expected.empty()) {
      const uint32_t n=next()%static_cast<uint32_t>(expected.size());
      assert(pool.rewind_to(n,n+8));
      expected.resize(n);
    }else if(action==1) {
      const uint32_t n=1+next()%12;
      assert(pool.append_bulk_rows(n,next()%2!=0));
      expected.resize(expected.size()+n,0);
    }else{
      const uint8_t v=static_cast<uint8_t>(next()>>24);
      std::fill(row.begin(),row.end(),v);
      assert(pool.append_token_row(row,next()%2!=0));
      expected.push_back(v);
    }
    if(expected.empty())continue;
    std::vector<uint32_t> ids(8);
    for(auto& t:ids)t=next()%static_cast<uint32_t>(expected.size());
    const auto plan=pool.attend_paged_hisparse(ids,true);
    assert(plan.valid);
    for(const auto& entry:plan.entries) {
      const auto h=pool.read_host_row(entry.global_token_idx);
      const auto g=pool.read_gpu_hot_slot(entry.gpu_hot_slot);
      assert(h.size()==row.size() && g.size()==h.size());
      assert(std::all_of(h.begin(),h.end(),[&](uint8_t v){return v==expected[entry.global_token_idx];}));
      assert(std::equal(h.begin(),h.end(),g.begin(),g.end()));
    }
  }
  std::puts("[PASS] 1200 mixed append, bulk zero, rewind, grow, trim and gather row publications");
}

int main() {
  test_bounded_rebase_oracle();
  test_mixed_row_publication_and_window_changes();
  test_large_gather_slot_identity();
  {
    HiSparsePoolConfig c{}; c.num_sparse_layers = 1; c.gpu_hot_cache_rows = 4;
    c.top_k = 2; c.local_window_tokens = 2; c.sparse_block_tokens = 4; c.indexer_page_tokens = 2;
    HiSparseHostKvPool pool(c);
    std::vector<uint8_t> data(pool.row_bytes_all_layers());
    for (int i=0;i<12;++i) { std::fill(data.begin(),data.end(),uint8_t(i+1)); assert(pool.append_token_row(data)); }
    assert(pool.rewind_to(9) && !pool.rewind_to(10)); // preserve accepted prefix, reject advancement
    assert(pool.is_token_in_gpu_hot(8) && !pool.is_token_in_gpu_hot(9));
    assert(pool.allocated_host_pages() == 3 && pool.read_host_row(9).empty());
    assert(pool.append_bulk_rows(1,true)); // must not resurrect rejected bytes in partial page
    uint32_t slot=99; assert(pool.is_token_in_gpu_hot(9,&slot));
    for (uint8_t v: pool.read_gpu_hot_slot(slot)) assert(v==0);
    assert(pool.rewind_to(4)); assert(pool.allocated_host_pages()==1);
    assert(pool.rewind_to(0) && pool.allocated_host_pages()==0);
    assert(!pool.is_token_in_gpu_hot(8) && pool.read_gpu_hot_slot(slot).empty());
    c.max_gpu_hot_cache_rows=3; assert(!HiSparseHostKvPool(c).is_valid());
  }
  assert(!auto_nano_kv_resident_grow(-1,131072U,16*kGiB,HiSparseKvDtype::Fp8E4M3).host_kv_enabled);
  assert(auto_nano_kv_resident_grow(-1,1048576U,16*kGiB,HiSparseKvDtype::Fp8E4M3).gpu_hot_cache_rows==16384);
  assert(auto_nano_kv_resident_grow(-1,524288U,12*kGiB,HiSparseKvDtype::Bf16).gpu_hot_cache_rows==8192);
  assert(auto_nano_kv_resident_grow(1,1048576U,16*kGiB,HiSparseKvDtype::Fp8E4M3).kv_grow);
  {
    ZeroSsdExpertTierCache shaped(1,true), legacy(1);
    for(int i=0;i<48;++i) { shaped.access(0); legacy.access(0); }
    for(int i=1;i<=16;++i) for(int j=0;j<2;++j) {
      shaped.access(static_cast<uint16_t>(i)); legacy.access(static_cast<uint16_t>(i));
    }
    assert(shaped.tier_of(0)==ExpertResidencyTier::VramHot && legacy.tier_of(0)==ExpertResidencyTier::RamCold);
    for(int i=0;i<512;++i) shaped.access(8);
    assert(shaped.tier_of(8)==ExpertResidencyTier::VramHot && shaped.verify_zero_ssd_conservation());
  }
  test_architectural_constants_alignment();
  test_packed_block_geometry_and_hybrid_grouping();
  test_vram_budget_80k_and_1m_rx7800xt();
  test_host_kv_pool_and_gather_hits_misses();
  test_sparse_mqa_prefill_rebase();
  test_kv_resident_and_grow_plan();
  std::printf("ALL HISPARSE HOST KV TESTS PASSED\n");
  return 0;
}
