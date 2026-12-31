#pragma once

#include "nemochonk_config.hpp"
#include "nemochonk_dsa_kv.hpp"
#include "nemochonk_quant_codec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::nemochonk {

// ---------------------------------------------------------------------------
// HiSparse Host-Offloaded Sparse MQA KV Cache + Packed Hybrid Block Geometry
//
// Ports:
//   - vllm-project/vllm#75369: [HiSparse] Support Mistral sparse MQA (NemoChonk)
//   - vllm-project/vllm#75372: [HiSparse] Keep the model's packed block geometry
//                              for hybrid models
//
// Target: Mistral 5 NemoChonk-Nano-95B-A7B-Preview on AMD RX 7800 XT
//         (16 GiB VRAM + 32 GiB DDR5-5600 RAM, 0-SSD swap).
//
// Architectural alignment (from nemochonk_config.hpp):
//   - 40 attention/recurrent layers total: 32 GDP linear-attention + 8 DSA sparse-MQA
//   - DSA sparse MQA: 16 Q heads, 1 KV head, head_dim=256, top_k=2048
//   - DSA Lightning Indexer: 4 heads, head_dim=128, kernel page_size=64 tokens
//   - Max context: 1,048,576 tokens (1M)
//   - GDP recurrent state: 32 layers * 811,008 B = 25,952,256 B (~24.75 MiB)
// ---------------------------------------------------------------------------

inline constexpr uint32_t kHiSparseNumLayers = kNumGdpLayers + kNumDsaLayers; // 40
inline constexpr uint32_t kHiSparseIndexerPageTokens = 64U;
inline constexpr uint32_t kHiSparseDefaultSparseBlockTokens = 256U;
inline constexpr uint32_t kHiSparseDefaultLocalWindowTokens = 2048U;
inline constexpr uint32_t kHiSparseDefaultHotCacheRows = 32768U; // 128 blocks * 256 tokens

// Target hardware envelope (AMD RX 7800 XT + 32 GiB DDR5-5600, 0-SSD swap).
inline constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kMiB = 1024ULL * 1024ULL;
inline constexpr uint64_t kRx7800XtVramBytes = 16ULL * kGiB;
inline constexpr uint64_t kHostDdr5RamBytes = 32ULL * kGiB;
inline constexpr uint64_t kDefaultMaxHostKvRamBytes = 8ULL * kGiB;
inline constexpr uint64_t kDefaultMaxGpuKvVramBytes = 4ULL * kGiB;

// Per-token FP8 Indexer footprint per DSA layer:
// 128 B FP8 key + 4 B FP32 block scale = 132 B/layer -> 1,056 B/token across 8 DSA layers.
inline constexpr uint64_t kHiSparseIndexerScaleBytesPerLayer = 4ULL;
inline constexpr uint64_t kHiSparseIndexerBytesPerLayerPerToken =
    static_cast<uint64_t>(kDsaIndexerHeadDim) + kHiSparseIndexerScaleBytesPerLayer; // 132 B
inline constexpr uint64_t kHiSparseIndexerBytesPerToken =
    static_cast<uint64_t>(kNumDsaLayers) * kHiSparseIndexerBytesPerLayerPerToken; // 1,056 B

enum class HiSparseKvDtype : uint8_t {
  Fp8E4M3 = 0, // 1 B/elem + 2x4B tile scales per K and V (512 + 16 = 528 B/layer)
  Q8_0 = 1,    // 34 B per 32 elems (2 * 8 * 34 = 544 B/layer)
  Bf16 = 2,    // 2 B/elem (2 * 256 * 2 = 1024 B/layer)
};

enum class SparseAttentionBackend : uint8_t {
  RocmAiterSparseMqa = 0, // Preferred RX 7800 XT / gfx1101 paged sparse MQA (256-token block)
  FlashAttention = 1,     // FlashAttention-style paged sparse MQA (256-token block)
  TritonPagedSparse = 2,  // Triton paged sparse MQA (128-token block)
  GenericPaged = 3,       // Generic paged sparse backend (256-token block)
};

enum class HybridLayerGroupKind : uint8_t {
  SparseMqaKv = 0,
  DsaIndexer = 1,
  GdpRecurrentState = 2,
};

// Raw [K | V] payload bytes per DSA layer per token (without tile scales for FP8).
inline constexpr uint64_t kv_payload_bytes_per_layer_per_token(HiSparseKvDtype dtype) noexcept {
  switch (dtype) {
    case HiSparseKvDtype::Fp8E4M3:
      return static_cast<uint64_t>(2U * kDsaNumKvHeads * kDsaHeadDim); // 512 B
    case HiSparseKvDtype::Q8_0: {
      // 32 elements per Q8_0 block, 34 bytes per block (2B fp16 scale + 32B int8).
      constexpr uint64_t kBlocksPerVec = static_cast<uint64_t>(kDsaHeadDim / 32U);
      return 2ULL * static_cast<uint64_t>(kDsaNumKvHeads) * kBlocksPerVec * 34ULL; // 544 B
    }
    case HiSparseKvDtype::Bf16:
      return static_cast<uint64_t>(2U * kDsaNumKvHeads * kDsaHeadDim) * 2ULL; // 1024 B
  }
  return static_cast<uint64_t>(2U * kDsaNumKvHeads * kDsaHeadDim);
}

// Total [K | V] storage bytes per DSA layer per token including per-tile quantization scales.
inline constexpr uint64_t kv_storage_bytes_per_layer_per_token(HiSparseKvDtype dtype) noexcept {
  switch (dtype) {
    case HiSparseKvDtype::Fp8E4M3:
      // 256B K + 256B V + 2*(2 tiles * 4B FP32 scale) = 528 B/layer
      return kv_payload_bytes_per_layer_per_token(dtype) + 16ULL;
    case HiSparseKvDtype::Q8_0:
      // Q8_0 already embeds FP16 block scales inside the 34B blocks.
      return kv_payload_bytes_per_layer_per_token(dtype);
    case HiSparseKvDtype::Bf16:
      return kv_payload_bytes_per_layer_per_token(dtype);
  }
  return kv_payload_bytes_per_layer_per_token(dtype);
}

inline constexpr uint64_t kv_storage_bytes_all_layers_per_token(
    HiSparseKvDtype dtype,
    uint32_t num_sparse_layers = kNumDsaLayers) noexcept {
  return static_cast<uint64_t>(num_sparse_layers) * kv_storage_bytes_per_layer_per_token(dtype);
}

inline constexpr uint32_t default_sparse_backend_block_tokens(
    SparseAttentionBackend backend) noexcept {
  switch (backend) {
    case SparseAttentionBackend::RocmAiterSparseMqa:
      return 256U;
    case SparseAttentionBackend::FlashAttention:
      return 256U;
    case SparseAttentionBackend::TritonPagedSparse:
      return 128U;
    case SparseAttentionBackend::GenericPaged:
      return 256U;
  }
  return kHiSparseDefaultSparseBlockTokens;
}

inline constexpr uint64_t ceil_div_u64(uint64_t num, uint64_t den) noexcept {
  return ceil_div_u64_safe(num, den);
}

// ---------------------------------------------------------------------------
// 1. Packed Hybrid Block Geometry (#75372)
// ---------------------------------------------------------------------------

struct HiSparseGeometryConfig {
  uint32_t num_layers = kHiSparseNumLayers;            // 40 (32 GDP + 8 DSA)
  uint32_t num_sparse_layers = kNumDsaLayers;          // 8
  uint32_t num_gdp_layers = kNumGdpLayers;             // 32
  SparseAttentionBackend sparse_backend = SparseAttentionBackend::RocmAiterSparseMqa;
  uint32_t requested_sparse_block_tokens = 0U;         // 0 => resolve from sparse_backend only
  uint32_t indexer_page_tokens = kHiSparseIndexerPageTokens; // 64 (never shrinks sparse block)
  uint32_t top_k = kDsaTopK;                           // 2048
  uint32_t local_window_tokens = kHiSparseDefaultLocalWindowTokens;
  uint32_t hot_cache_rows = kHiSparseDefaultHotCacheRows;
  uint32_t context_tokens = 80000U;
  HiSparseKvDtype kv_dtype = HiSparseKvDtype::Fp8E4M3;
  uint32_t layer_tp_replicas = 1U;                     // Single-GPU RX 7800 XT: 1 replica
  bool shared_host_pool = true;                        // Replicated/shared host DDR5 pool flag
  std::vector<uint32_t> candidate_pool_block_tokens = {128U, 256U, 512U, 1024U};
};

struct HybridLayerGroupSpec {
  HybridLayerGroupKind kind = HybridLayerGroupKind::SparseMqaKv;
  uint32_t num_layers = 0U;
  uint32_t block_tokens = 0U;       // 0 for fixed-size recurrent state (GDP)
  uint64_t bytes_per_block_per_layer = 0ULL;
  uint64_t total_group_bytes_per_request = 0ULL;
  bool resident_on_gpu = true;
};

struct CandidatePoolBlockEval {
  uint32_t sparse_block_tokens = 0U;
  uint32_t indexer_pages_per_sparse_block = 0U;
  uint64_t sparse_block_bytes_per_layer = 0ULL;
  uint64_t packed_gpu_bytes_per_request = 0ULL;
  uint64_t naive_padded_gpu_bytes_per_request = 0ULL;
  bool eligible = false;
};

struct HiSparseBlockGeometry {
  uint32_t num_layers = 0U;
  uint32_t num_sparse_layers = 0U;
  uint32_t num_gdp_layers = 0U;
  uint32_t sparse_kv_block_tokens = 0U;
  uint32_t indexer_page_tokens = 0U;
  uint32_t indexer_pages_per_sparse_block = 0U;
  uint32_t layer_tp_replicas = 1U;
  bool shared_host_pool = true;

  HybridLayerGroupSpec sparse_kv_host_group{};
  HybridLayerGroupSpec sparse_kv_gpu_hot_group{};
  HybridLayerGroupSpec dsa_indexer_gpu_group{};
  HybridLayerGroupSpec gdp_state_gpu_group{};

  uint64_t packed_gpu_bytes_per_request = 0ULL;
  uint64_t naive_padded_gpu_bytes_per_request = 0ULL;
  uint64_t hybrid_grouping_savings_bytes = 0ULL;
  std::vector<CandidatePoolBlockEval> candidate_evals{};
  bool valid = false;
};

// Resolves packed hybrid block geometry per vllm#75372:
//  - Sparse MQA KV block size is determined solely from the sparse attention backend
//    (or explicit positive multiple of indexer_page_tokens) and is NEVER shrunk down
//    to the 64-token DSA indexer kernel page.
//  - The 64-token indexer kernel page divides the sparse block evenly.
//  - GDP recurrent-state layers are grouped independently from sparse KV blocks so
//    fixed-size 792 KiB GDP states never force sparse KV pages into oversized padded blocks.
//  - Evaluates candidate pool block sizes and selects the least-GPU-bytes-per-request geometry.
inline HiSparseBlockGeometry resolve_hisparse_block_geometry(const HiSparseGeometryConfig& cfg) {
  HiSparseBlockGeometry out{};
  if (cfg.num_sparse_layers == 0U || cfg.num_gdp_layers == 0U ||
      static_cast<uint64_t>(cfg.num_sparse_layers) + static_cast<uint64_t>(cfg.num_gdp_layers) !=
          static_cast<uint64_t>(cfg.num_layers) ||
      cfg.indexer_page_tokens == 0U || cfg.context_tokens == 0U ||
      cfg.context_tokens > kMaxPositionEmbeddings || cfg.layer_tp_replicas == 0U) {
    return out;
  }

  if (cfg.indexer_page_tokens > (std::numeric_limits<uint32_t>::max() / 2U)) {
    return out;
  }
  const uint32_t backend_min_block = default_sparse_backend_block_tokens(cfg.sparse_backend);
  const uint32_t min_sparse_block = std::max(backend_min_block, cfg.indexer_page_tokens * 2U);

  std::vector<uint32_t> candidates = cfg.candidate_pool_block_tokens;
  if (cfg.requested_sparse_block_tokens != 0U) {
    candidates.clear();
    candidates.push_back(cfg.requested_sparse_block_tokens);
  } else if (candidates.empty()) {
    candidates.push_back(backend_min_block);
  }

  const uint64_t kv_bytes_per_layer_tok = kv_storage_bytes_per_layer_per_token(cfg.kv_dtype);
  const uint64_t idx_bytes_per_layer_tok = kHiSparseIndexerBytesPerLayerPerToken;
  const uint64_t effective_hot_rows = std::max<uint64_t>(
      cfg.hot_cache_rows,
      static_cast<uint64_t>(cfg.top_k) + static_cast<uint64_t>(cfg.local_window_tokens));

  // Indexer stays at its own 64-token page granularity on GPU regardless of sparse KV block size.
  auto checked_mul = [](uint64_t a, uint64_t b, uint64_t& res) -> bool {
    if (a != 0ULL && b > std::numeric_limits<uint64_t>::max() / a) return false;
    res = a * b;
    return true;
  };
  auto checked_add = [](uint64_t a, uint64_t b, uint64_t& res) -> bool {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    res = a + b;
    return true;
  };

  const uint64_t indexer_pages = ceil_div_u64(cfg.context_tokens, cfg.indexer_page_tokens);
  uint64_t indexer_block_bytes_per_layer = 0ULL;
  uint64_t indexer_layer_total = 0ULL;
  uint64_t indexer_total_gpu_bytes = 0ULL;
  uint64_t gdp_total_gpu_bytes = 0ULL;
  if (!checked_mul(static_cast<uint64_t>(cfg.indexer_page_tokens), idx_bytes_per_layer_tok,
                   indexer_block_bytes_per_layer) ||
      !checked_mul(indexer_pages, indexer_block_bytes_per_layer, indexer_layer_total) ||
      !checked_mul(indexer_layer_total, static_cast<uint64_t>(cfg.num_sparse_layers),
                   indexer_total_gpu_bytes) ||
      !checked_mul(static_cast<uint64_t>(cfg.num_gdp_layers), kGdpStateBytesPerLayer,
                   gdp_total_gpu_bytes)) {
    return out;
  }

  uint32_t best_block_tokens = 0U;
  uint64_t best_packed_gpu_bytes = std::numeric_limits<uint64_t>::max();
  uint64_t best_naive_padded_gpu_bytes = 0ULL;

  out.candidate_evals.reserve(candidates.size());
  for (uint32_t cand : candidates) {
    CandidatePoolBlockEval ev{};
    ev.sparse_block_tokens = cand;

    // Enforce #75372 invariant:
    // 1) indexer_page_tokens must evenly divide sparse_block_tokens.
    // 2) sparse_block_tokens must NOT be shrunk to the 64-token indexer page
    //    (must be >= min_sparse_block unless user explicitly requested a valid multiple > indexer_page).
    const bool divides = (cand > cfg.indexer_page_tokens) &&
                         ((cand % cfg.indexer_page_tokens) == 0U);
    const bool meets_backend = (cfg.requested_sparse_block_tokens != 0U)
                                   ? divides
                                   : (divides && cand >= min_sparse_block);
    if (!meets_backend) {
      ev.eligible = false;
      out.candidate_evals.push_back(ev);
      continue;
    }

    ev.indexer_pages_per_sparse_block = cand / cfg.indexer_page_tokens;
    if (!checked_mul(static_cast<uint64_t>(cand), kv_bytes_per_layer_tok,
                     ev.sparse_block_bytes_per_layer)) {
      ev.eligible = false;
      out.candidate_evals.push_back(ev);
      continue;
    }

    const uint64_t hot_blocks = ceil_div_u64(effective_hot_rows, cand);
    uint64_t hot_kv_per_layer = 0ULL, hot_kv_gpu_bytes = 0ULL, packed_tmp = 0ULL;
    const uint64_t unified_pool_slot_bytes =
        std::max(kGdpStateBytesPerLayer, ev.sparse_block_bytes_per_layer);
    uint64_t naive_per_layer = 0ULL, naive_sparse_gpu_bytes = 0ULL, naive_tmp = 0ULL;
    if (!checked_mul(hot_blocks, ev.sparse_block_bytes_per_layer, hot_kv_per_layer) ||
        !checked_mul(hot_kv_per_layer, static_cast<uint64_t>(cfg.num_sparse_layers), hot_kv_gpu_bytes) ||
        !checked_add(hot_kv_gpu_bytes, indexer_total_gpu_bytes, packed_tmp) ||
        !checked_add(packed_tmp, gdp_total_gpu_bytes, ev.packed_gpu_bytes_per_request) ||
        !checked_mul(hot_blocks, unified_pool_slot_bytes, naive_per_layer) ||
        !checked_mul(naive_per_layer, static_cast<uint64_t>(cfg.num_sparse_layers), naive_sparse_gpu_bytes) ||
        !checked_add(naive_sparse_gpu_bytes, indexer_total_gpu_bytes, naive_tmp) ||
        !checked_add(naive_tmp, gdp_total_gpu_bytes, ev.naive_padded_gpu_bytes_per_request)) {
      ev.eligible = false;
      out.candidate_evals.push_back(ev);
      continue;
    }
    ev.eligible = true;

    out.candidate_evals.push_back(ev);

    if (ev.packed_gpu_bytes_per_request < best_packed_gpu_bytes ||
        (ev.packed_gpu_bytes_per_request == best_packed_gpu_bytes &&
         (best_block_tokens == 0U || cand < best_block_tokens))) {
      best_packed_gpu_bytes = ev.packed_gpu_bytes_per_request;
      best_naive_padded_gpu_bytes = ev.naive_padded_gpu_bytes_per_request;
      best_block_tokens = cand;
    }
  }

  if (best_block_tokens == 0U) {
    return out;
  }

  const uint64_t sparse_block_bytes_per_layer =
      static_cast<uint64_t>(best_block_tokens) * kv_bytes_per_layer_tok;
  const uint64_t host_sparse_blocks = ceil_div_u64(cfg.context_tokens, best_block_tokens);
  const uint64_t hot_sparse_blocks = ceil_div_u64(effective_hot_rows, best_block_tokens);

  // Replicated host pool sharing: when shared_host_pool is true, all TP replicas share
  // one host DDR5 allocation (replica_multiplier = 1); otherwise each replica owns a copy.
  const uint64_t host_replica_mult =
      cfg.shared_host_pool ? 1ULL : static_cast<uint64_t>(cfg.layer_tp_replicas);

  out.num_layers = cfg.num_layers;
  out.num_sparse_layers = cfg.num_sparse_layers;
  out.num_gdp_layers = cfg.num_gdp_layers;
  out.sparse_kv_block_tokens = best_block_tokens;
  out.indexer_page_tokens = cfg.indexer_page_tokens;
  out.indexer_pages_per_sparse_block = best_block_tokens / cfg.indexer_page_tokens;
  out.layer_tp_replicas = cfg.layer_tp_replicas;
  out.shared_host_pool = cfg.shared_host_pool;

  uint64_t host_per_layer = 0ULL, host_all_layers = 0ULL, host_total_bytes = 0ULL;
  uint64_t hot_per_layer = 0ULL, hot_total_bytes = 0ULL;
  if (!checked_mul(host_sparse_blocks, sparse_block_bytes_per_layer, host_per_layer) ||
      !checked_mul(host_per_layer, static_cast<uint64_t>(cfg.num_sparse_layers), host_all_layers) ||
      !checked_mul(host_all_layers, host_replica_mult, host_total_bytes) ||
      !checked_mul(hot_sparse_blocks, sparse_block_bytes_per_layer, hot_per_layer) ||
      !checked_mul(hot_per_layer, static_cast<uint64_t>(cfg.num_sparse_layers), hot_total_bytes)) {
    return HiSparseBlockGeometry{};
  }

  out.sparse_kv_host_group = HybridLayerGroupSpec{
      HybridLayerGroupKind::SparseMqaKv,
      cfg.num_sparse_layers,
      best_block_tokens,
      sparse_block_bytes_per_layer,
      host_total_bytes,
      false,
  };

  out.sparse_kv_gpu_hot_group = HybridLayerGroupSpec{
      HybridLayerGroupKind::SparseMqaKv,
      cfg.num_sparse_layers,
      best_block_tokens,
      sparse_block_bytes_per_layer,
      hot_total_bytes,
      true,
  };

  out.dsa_indexer_gpu_group = HybridLayerGroupSpec{
      HybridLayerGroupKind::DsaIndexer,
      cfg.num_sparse_layers,
      cfg.indexer_page_tokens,
      indexer_block_bytes_per_layer,
      indexer_total_gpu_bytes,
      true,
  };

  out.gdp_state_gpu_group = HybridLayerGroupSpec{
      HybridLayerGroupKind::GdpRecurrentState,
      cfg.num_gdp_layers,
      0U,
      kGdpStateBytesPerLayer,
      gdp_total_gpu_bytes,
      true,
  };

  out.packed_gpu_bytes_per_request = best_packed_gpu_bytes;
  out.naive_padded_gpu_bytes_per_request = best_naive_padded_gpu_bytes;
  out.hybrid_grouping_savings_bytes =
      (best_naive_padded_gpu_bytes > best_packed_gpu_bytes)
          ? (best_naive_padded_gpu_bytes - best_packed_gpu_bytes)
          : 0ULL;
  out.valid = true;
  return out;
}

// ---------------------------------------------------------------------------
// 2. Exact FP8 / Q8_0 / BF16 GPU KV VRAM & Host DDR5 Budget Planner
// ---------------------------------------------------------------------------

struct HiSparseVramPlanConfig {
  uint32_t context_tokens = 80000U;
  HiSparseKvDtype kv_dtype = HiSparseKvDtype::Fp8E4M3;
  uint32_t num_sparse_layers = kNumDsaLayers;
  uint32_t num_gdp_layers = kNumGdpLayers;
  uint32_t hot_cache_rows = kHiSparseDefaultHotCacheRows; // 32,768 rows (~0.129 GiB FP8)
  uint32_t sparse_block_tokens = kHiSparseDefaultSparseBlockTokens;
  uint32_t indexer_page_tokens = kHiSparseIndexerPageTokens;
  uint32_t layer_tp_replicas = 1U;
  bool shared_host_pool = true;
  uint64_t gpu_vram_total_bytes = kRx7800XtVramBytes;      // 16 GiB RX 7800 XT
  uint64_t gpu_weights_and_act_bytes = 12ULL * kGiB;       // Reserved for trunk/active experts/acts
  uint64_t host_ram_total_bytes = kHostDdr5RamBytes;       // 32 GiB DDR5-5600
  uint64_t host_os_and_experts_bytes = 22ULL * kGiB;       // Reserved for OS + offloaded experts
};

struct HiSparseVramPlan {
  uint32_t context_tokens = 0U;
  HiSparseKvDtype kv_dtype = HiSparseKvDtype::Fp8E4M3;

  // Component breakdowns (bytes)
  uint64_t full_kv_bytes = 0ULL;
  uint64_t gpu_hot_kv_bytes = 0ULL;
  uint64_t gpu_indexer_bytes = 0ULL;
  uint64_t gpu_gdp_state_bytes = 0ULL;
  uint64_t baseline_metadata_bytes = 0ULL;
  uint64_t hisparse_metadata_bytes = 0ULL;

  // Totals (bytes & GiB)
  uint64_t baseline_gpu_kv_vram_bytes = 0ULL;
  uint64_t hisparse_gpu_kv_vram_bytes = 0ULL;
  uint64_t hisparse_host_kv_ram_bytes = 0ULL;
  uint64_t gpu_vram_savings_bytes = 0ULL;

  double baseline_gpu_kv_vram_gib = 0.0;
  double hisparse_gpu_kv_vram_gib = 0.0;
  double hisparse_host_kv_ram_gib = 0.0;
  double gpu_vram_savings_ratio = 0.0;

  bool fits_rx7800xt_vram = false;
  bool fits_host_ddr5_32gib = false;
  bool valid = false;
};

// Reproduces the upstream NemoChonk-Nano-95B HiSparse savings profile:
//   - 80K FP8 KV: ~0.23 GiB HiSparse GPU VRAM vs ~0.45 GiB baseline GPU VRAM
//   - 1M  FP8 KV: ~1.19 GiB HiSparse GPU VRAM vs ~5.21 GiB baseline GPU VRAM
//   - Full [K|V] resides in Host DDR5 (4.125 GiB at 1M FP8), fitting 32 GiB RAM with 0-SSD swap.
inline HiSparseVramPlan plan_hisparse_vram_budget(const HiSparseVramPlanConfig& cfg) {
  HiSparseVramPlan plan{};
  if (cfg.context_tokens == 0U || cfg.context_tokens > kMaxPositionEmbeddings ||
      cfg.num_sparse_layers == 0U || cfg.num_gdp_layers == 0U ||
      cfg.sparse_block_tokens == 0U || cfg.indexer_page_tokens == 0U ||
      cfg.layer_tp_replicas == 0U) {
    return plan;
  }

  const uint64_t kv_per_tok =
      kv_storage_bytes_all_layers_per_token(cfg.kv_dtype, cfg.num_sparse_layers);
  const uint64_t idx_per_tok =
      static_cast<uint64_t>(cfg.num_sparse_layers) * kHiSparseIndexerBytesPerLayerPerToken;

  const uint64_t aligned_ctx_tokens =
      ceil_div_u64(cfg.context_tokens, cfg.indexer_page_tokens) * cfg.indexer_page_tokens;
  const uint64_t effective_hot_rows =
      std::min<uint64_t>(aligned_ctx_tokens, cfg.hot_cache_rows);
  const uint64_t aligned_hot_rows =
      ceil_div_u64(effective_hot_rows, cfg.sparse_block_tokens) * cfg.sparse_block_tokens;

  const uint64_t host_replica_mult =
      cfg.shared_host_pool ? 1ULL : static_cast<uint64_t>(cfg.layer_tp_replicas);

  plan.context_tokens = cfg.context_tokens;
  plan.kv_dtype = cfg.kv_dtype;

  auto checked_mul = [](uint64_t a, uint64_t b, uint64_t& res) -> bool {
    if (a != 0ULL && b > std::numeric_limits<uint64_t>::max() / a) return false;
    res = a * b;
    return true;
  };
  auto checked_add = [](uint64_t a, uint64_t b, uint64_t& res) -> bool {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    res = a + b;
    return true;
  };

  plan.baseline_metadata_bytes = 32ULL * kMiB;
  plan.hisparse_metadata_bytes = 4ULL * kMiB;

  uint64_t base_t1 = 0ULL, base_t2 = 0ULL;
  uint64_t hs_t1 = 0ULL, hs_t2 = 0ULL;
  if (!checked_mul(aligned_ctx_tokens, kv_per_tok, plan.full_kv_bytes) ||
      !checked_mul(aligned_hot_rows, kv_per_tok, plan.gpu_hot_kv_bytes) ||
      !checked_mul(aligned_ctx_tokens, idx_per_tok, plan.gpu_indexer_bytes) ||
      !checked_mul(static_cast<uint64_t>(cfg.num_gdp_layers), kGdpStateBytesPerLayer,
                   plan.gpu_gdp_state_bytes) ||
      !checked_add(plan.full_kv_bytes, plan.gpu_indexer_bytes, base_t1) ||
      !checked_add(base_t1, plan.gpu_gdp_state_bytes, base_t2) ||
      !checked_add(base_t2, plan.baseline_metadata_bytes, plan.baseline_gpu_kv_vram_bytes) ||
      !checked_add(plan.gpu_hot_kv_bytes, plan.gpu_indexer_bytes, hs_t1) ||
      !checked_add(hs_t1, plan.gpu_gdp_state_bytes, hs_t2) ||
      !checked_add(hs_t2, plan.hisparse_metadata_bytes, plan.hisparse_gpu_kv_vram_bytes) ||
      !checked_mul(plan.full_kv_bytes, host_replica_mult, plan.hisparse_host_kv_ram_bytes)) {
    return HiSparseVramPlan{};
  }

  plan.gpu_vram_savings_bytes =
      (plan.baseline_gpu_kv_vram_bytes > plan.hisparse_gpu_kv_vram_bytes)
          ? (plan.baseline_gpu_kv_vram_bytes - plan.hisparse_gpu_kv_vram_bytes)
          : 0ULL;

  const double gib_d = static_cast<double>(kGiB);
  plan.baseline_gpu_kv_vram_gib = static_cast<double>(plan.baseline_gpu_kv_vram_bytes) / gib_d;
  plan.hisparse_gpu_kv_vram_gib = static_cast<double>(plan.hisparse_gpu_kv_vram_bytes) / gib_d;
  plan.hisparse_host_kv_ram_gib = static_cast<double>(plan.hisparse_host_kv_ram_bytes) / gib_d;
  plan.gpu_vram_savings_ratio =
      (plan.baseline_gpu_kv_vram_bytes > 0ULL)
          ? (static_cast<double>(plan.gpu_vram_savings_bytes) /
             static_cast<double>(plan.baseline_gpu_kv_vram_bytes))
          : 0.0;

  const uint64_t available_gpu_vram =
      (cfg.gpu_vram_total_bytes > cfg.gpu_weights_and_act_bytes)
          ? (cfg.gpu_vram_total_bytes - cfg.gpu_weights_and_act_bytes)
          : 0ULL;
  const uint64_t available_host_ram =
      (cfg.host_ram_total_bytes > cfg.host_os_and_experts_bytes)
          ? (cfg.host_ram_total_bytes - cfg.host_os_and_experts_bytes)
          : 0ULL;

  plan.fits_rx7800xt_vram = (plan.hisparse_gpu_kv_vram_bytes <= available_gpu_vram);
  plan.fits_host_ddr5_32gib = (plan.hisparse_host_kv_ram_bytes <= available_host_ram);
  plan.valid = true;
  return plan;
}

// ---------------------------------------------------------------------------
// 3. SparseMqaPrefillRebase (#75369)
// ---------------------------------------------------------------------------

struct RebasedChunkSelection {
  uint32_t query_global_pos = 0U;
  uint32_t chunk_start_offset = 0U;
  uint32_t chunk_len = 0U;
  std::vector<uint32_t> global_topk_rows{};
  std::vector<uint32_t> host_page_ids{};
  std::vector<uint32_t> offsets_in_page{};
  bool valid = false;
};

// Handles chunked prefill and prefix-cache coordinate rebasing for sparse MQA.
// Ensures local chunk offsets [0, chunk_len) map deterministically onto global sequence
// positions [prefix_cached_tokens, prefix_cached_tokens + chunk_len) and that selected
// top-k rows strictly obey causal bounds and page-aligned (page_id, offset_in_page) integrity.
class SparseMqaPrefillRebase {
 public:
  SparseMqaPrefillRebase(uint32_t prefix_cached_tokens,
                         uint32_t chunk_len,
                         uint32_t sparse_block_tokens,
                         uint32_t max_context_tokens = kMaxPositionEmbeddings) noexcept
      : prefix_cached_tokens_(prefix_cached_tokens),
        chunk_len_(chunk_len),
        sparse_block_tokens_(sparse_block_tokens),
        max_context_tokens_(max_context_tokens) {}

  bool is_valid() const noexcept {
    if (sparse_block_tokens_ == 0U || chunk_len_ == 0U || max_context_tokens_ == 0U) {
      return false;
    }
    if (prefix_cached_tokens_ > max_context_tokens_) {
      return false;
    }
    return chunk_len_ <= (max_context_tokens_ - prefix_cached_tokens_);
  }

  uint32_t prefix_cached_tokens() const noexcept { return prefix_cached_tokens_; }
  uint32_t chunk_len() const noexcept { return chunk_len_; }
  uint32_t total_seq_len_after_chunk() const noexcept {
    return prefix_cached_tokens_ + chunk_len_;
  }
  uint32_t sparse_block_tokens() const noexcept { return sparse_block_tokens_; }

  // Convert local chunk token index [0, chunk_len) -> global sequence position.
  std::optional<uint32_t> local_to_global(uint32_t local_idx) const noexcept {
    if (!is_valid() || local_idx >= chunk_len_) {
      return std::nullopt;
    }
    return prefix_cached_tokens_ + local_idx;
  }

  // Convert global sequence position -> local chunk token index if inside active chunk.
  std::optional<uint32_t> global_to_local(uint32_t global_pos) const noexcept {
    if (!is_valid() || global_pos < prefix_cached_tokens_) {
      return std::nullopt;
    }
    const uint32_t local_idx = global_pos - prefix_cached_tokens_;
    if (local_idx >= chunk_len_) {
      return std::nullopt;
    }
    return local_idx;
  }

  // Rebase a query's candidate top-k row indices (which may include prefix indices and
  // newly appended local chunk indices) for a query at `local_query_idx` in [0, chunk_len).
  // Filters out any future (> query_global_pos) positions, deduplicates, sorts ascending,
  // truncates to `top_k`, and computes exact (host_page_id, offset_in_page) pairs.
  RebasedChunkSelection rebase_selection(uint32_t local_query_idx,
                                         std::span<const uint32_t> raw_global_candidates,
                                         uint32_t top_k = kDsaTopK) const {
    RebasedChunkSelection res{};
    if (!is_valid() || local_query_idx >= chunk_len_ || top_k == 0U) {
      return res;
    }

    const uint32_t q_global=prefix_cached_tokens_+local_query_idx;
    return finish_selection(local_query_idx,causal_recent(raw_global_candidates,q_global,0U,top_k));
  }

 private:
  static void trim_recent(std::vector<uint32_t>& values,size_t limit) {
    if(!std::is_sorted(values.begin(),values.end()))std::sort(values.begin(),values.end());
    values.erase(std::unique(values.begin(),values.end()),values.end());
    if(values.size()>limit)
      values.erase(values.begin(),values.end()-static_cast<std::ptrdiff_t>(limit));
  }

  static std::vector<uint32_t> causal_recent(std::span<const uint32_t> input,uint32_t causal_max,
                                              uint32_t offset,uint32_t top_k) {
    std::vector<uint32_t> out;
    const size_t k=std::min<size_t>(top_k,input.size());
    if(!k)return out;
    // The Lightning indexer normally returns sorted IDs. Reverse from the
    // last causal row and stop at K unique IDs, not a whole-history copy.
    if(std::is_sorted(input.begin(),input.end())) {
      out.reserve(k);
      auto at=std::upper_bound(input.begin(),input.end(),causal_max);
      while(at!=input.begin() && out.size()<k) {
        const uint32_t id=*--at+offset;
        if(out.empty()||out.back()!=id)out.push_back(id);
      }
      std::reverse(out.begin(),out.end());
      return out;
    }
    // Arbitrarily long unsorted input: bound workspace to 2K, deduplicate
    // before dropping old rows. A discarded smaller position cannot become
    // one of the latest K unique positions by adding further candidates.
    const size_t batch=k+std::min(k,input.size()-k);
    out.reserve(batch);
    uint32_t floor=0;
    bool full=false;
    for(uint32_t pos:input)if(pos<=causal_max) {
      const uint32_t id=pos+offset;
      if(full && id<=floor)continue;
      out.push_back(id);
      if(out.size()==batch) {
        trim_recent(out,k);
        if(out.size()==k){full=true;floor=out.front();}
      }
    }
    trim_recent(out,k);
    return out;
  }

  RebasedChunkSelection finish_selection(uint32_t local_query_idx,std::vector<uint32_t> filtered) const {
    RebasedChunkSelection res{};
    res.query_global_pos=prefix_cached_tokens_+local_query_idx;
    res.chunk_start_offset=prefix_cached_tokens_;
    res.chunk_len=chunk_len_;

    res.global_topk_rows = std::move(filtered);
    res.host_page_ids.resize(res.global_topk_rows.size());
    res.offsets_in_page.resize(res.global_topk_rows.size());
    for (size_t i = 0; i < res.global_topk_rows.size(); ++i) {
      const uint32_t pos = res.global_topk_rows[i];
      res.host_page_ids[i] = pos / sparse_block_tokens_;
      res.offsets_in_page[i] = pos % sparse_block_tokens_;
    }

    res.valid = true;
    return res;
  }

 public:
  // Rebase a chunk-relative index list [0, chunk_len) into global coordinates and map to pages.
  RebasedChunkSelection rebase_local_indices(uint32_t local_query_idx,
                                             std::span<const uint32_t> local_indices,
                                             uint32_t top_k = kDsaTopK) const {
    if (!is_valid() || local_query_idx >= chunk_len_) {
      return {};
    }
    if (top_k == 0U) return {};
    return finish_selection(local_query_idx,
        causal_recent(local_indices,local_query_idx,prefix_cached_tokens_,top_k));
  }

 private:
  uint32_t prefix_cached_tokens_ = 0U;
  uint32_t chunk_len_ = 0U;
  uint32_t sparse_block_tokens_ = kHiSparseDefaultSparseBlockTokens;
  uint32_t max_context_tokens_ = kMaxPositionEmbeddings;
};

// ---------------------------------------------------------------------------
// 4. HiSparseHostKvPool & attend_paged_hisparse(...) Gather Planner (#75369)
// ---------------------------------------------------------------------------

struct HiSparsePoolConfig {
  uint32_t num_sparse_layers = kNumDsaLayers;                // 8
  uint32_t sparse_block_tokens = kHiSparseDefaultSparseBlockTokens; // 256
  uint32_t indexer_page_tokens = kHiSparseIndexerPageTokens; // 64
  uint32_t top_k = kDsaTopK;                                 // 2048
  uint32_t local_window_tokens = kHiSparseDefaultLocalWindowTokens; // 2048
  uint32_t gpu_hot_cache_rows = 4096U;                       // Active GPU hot slots (>= top_k)
  bool kv_grow = false;                                      // --kv-grow: grow GPU-resident slots on demand up to max_gpu_hot_cache_rows / VRAM cap
  uint32_t max_gpu_hot_cache_rows = 0U;                      // 0: bounded by max_gpu_vram_bytes and kMaxPositionEmbeddings
  HiSparseKvDtype kv_dtype = HiSparseKvDtype::Fp8E4M3;
  uint64_t max_host_ram_bytes = kDefaultMaxHostKvRamBytes;   // Bounded safely inside 32 GiB RAM
  uint64_t max_gpu_vram_bytes = kDefaultMaxGpuKvVramBytes;   // Bounded safely inside 16 GiB VRAM
  uint32_t layer_tp_replicas = 1U;
  bool shared_host_pool = true;
  bool allocate_backing_storage = true; // Set false for dry-run metadata-only sizing
};

// Pure planner for upstream Nano --kv-resident / --kv-grow CLI semantics on the HiSparse host-KV pool.
// cli_kv_resident: -1 = auto/unset, 0 = force off host streaming (VRAM KV), >0 = requested VRAM resident cells.
// cli_kv_grow: -1 = auto/unset, 0 = fixed GPU hot cache, 1 = grow the GPU hot cache on demand as context grows.
struct NanoKvResidentGrowPlan {
  bool host_kv_enabled = false;
  bool kv_grow = false;
  uint32_t gpu_hot_cache_rows = 4096U;
  const char* reason = "default";
};

inline constexpr uint32_t kNanoKvResidentMinCells = 4096U;  // 2x DSA top-k=2048 window floor (upstream kKvResidentMinCells)

inline NanoKvResidentGrowPlan plan_nano_kv_resident_grow(
    int cli_kv_resident,
    int cli_kv_grow,
    uint32_t max_context_tokens,
    uint32_t default_hot_rows = 4096U) noexcept {
  NanoKvResidentGrowPlan p{};
  p.gpu_hot_cache_rows = (default_hot_rows == 0U) ? 4096U : default_hot_rows;
  const uint32_t ctx = std::max<uint32_t>(
      1U, std::min<uint32_t>(max_context_tokens, kMaxPositionEmbeddings));
  if (cli_kv_resident == 0) {
    p.reason = "disabled (--kv-resident 0)";
    return p;
  }
  if (cli_kv_resident > 0) {
    uint64_t cells = (static_cast<uint64_t>(cli_kv_resident) + 255ULL) & ~255ULL;
    if (cells < static_cast<uint64_t>(kNanoKvResidentMinCells)) cells = kNanoKvResidentMinCells;
    if (cells > static_cast<uint64_t>(ctx)) cells = ctx;
    if (cells >= static_cast<uint64_t>(ctx)) {
      p.reason = "resident >= ctx (using VRAM KV)";
      return p;
    }
    p.host_kv_enabled = true;
    p.kv_grow = (cli_kv_grow > 0);
    p.gpu_hot_cache_rows = static_cast<uint32_t>(cells);
    p.reason = "explicit (--kv-resident)";
    return p;
  }
  if (cli_kv_grow > 0) {
    p.host_kv_enabled = true;
    p.kv_grow = true;
    p.reason = "explicit (--kv-grow)";
    return p;
  }
  if (cli_kv_grow == 0) {
    p.host_kv_enabled = true;
    p.kv_grow = false;
    p.reason = "explicit (--no-kv-grow)";
    return p;
  }
  return p;
}

// Adapt v0.2.47 ncx's per-device VRAM pressure rule to our actual row
// format, including the indexer's permanently resident scales and keys.
// Only used when the CLI explicitly requests --kv-resident auto.
inline NanoKvResidentGrowPlan auto_nano_kv_resident_grow(
    int grow, uint32_t ctx, uint64_t vram_bytes, HiSparseKvDtype dtype) noexcept {
  if (grow >= 0 || ctx < 131072U || ctx > kMaxPositionEmbeddings || vram_bytes == 0)
    return plan_nano_kv_resident_grow(-1, grow, ctx);
  const uint64_t row_bytes = kv_storage_bytes_all_layers_per_token(dtype) + kHiSparseIndexerBytesPerToken;
  const uint64_t full = row_bytes * ctx;
  // ceil(18% of vram), without integer overflow or float rounding.
  const uint64_t threshold = vram_bytes / 100 * 18 + ((vram_bytes % 100) * 18 + 99) / 100;
  if (full < threshold && !(vram_bytes <= 8704ULL * kMiB && full >= 1280ULL * kMiB))
    return plan_nano_kv_resident_grow(-1, grow, ctx);
  auto p = plan_nano_kv_resident_grow(vram_bytes <= 12800ULL*kMiB ? 8192 : 16384, grow, ctx);
  p.reason = "auto (per-device KV pressure)";
  return p;
}

// Account for the full reachable payload, not just the initial hot window.
// Host KV uses complete sparse pages and the indexer remains on device.
inline HostKvFootprint nano_host_kv_footprint(bool enabled, uint32_t ctx, bool fp8,
      uint32_t hot_rows, bool grow, uint64_t usable_vram) noexcept {
  if (!enabled || !ctx || ctx > kMaxPositionEmbeddings) return {};
  const uint64_t row = kv_storage_bytes_all_layers_per_token(fp8 ? HiSparseKvDtype::Fp8E4M3 : HiSparseKvDtype::Bf16);
  const uint64_t start = std::min<uint32_t>(ctx, hot_rows ? hot_rows : 2048U);
  const uint64_t peak = grow ? std::max(start, std::min<uint64_t>(ctx, std::min(kDefaultMaxGpuKvVramBytes, usable_vram)/row)) : start;
  const uint64_t idx_rows = ceil_div_u64(ctx, kHiSparseIndexerPageTokens) * kHiSparseIndexerPageTokens;
  const uint64_t host_rows = ceil_div_u64(ctx, kHiSparseDefaultSparseBlockTokens) * kHiSparseDefaultSparseBlockTokens;
  return {peak * row + idx_rows * kHiSparseIndexerBytesPerToken, host_rows * row};
}

struct GatherSlotEntry {
  uint32_t global_token_idx = 0U;
  uint32_t host_page_id = 0U;
  uint32_t offset_in_page = 0U;
  uint32_t gpu_hot_slot = 0U;
  bool is_gpu_hit = false;
  bool is_local_window = false;
};

struct HiSparseGatherPlan {
  std::vector<GatherSlotEntry> entries{};
  uint32_t total_selected_rows = 0U;
  uint32_t gpu_hit_count = 0U;
  uint32_t dma_miss_count = 0U;
  double hit_rate = 0.0;
  uint64_t dma_bytes = 0ULL;
  bool valid = false;
};

class HiSparseHostKvPool {
 public:
  explicit HiSparseHostKvPool(const HiSparsePoolConfig& cfg) : cfg_(cfg) {
    if (cfg_.num_sparse_layers == 0U || cfg_.sparse_block_tokens == 0U ||
        cfg_.indexer_page_tokens == 0U ||
        (cfg_.sparse_block_tokens % cfg_.indexer_page_tokens) != 0U ||
        cfg_.sparse_block_tokens <= cfg_.indexer_page_tokens ||
        cfg_.gpu_hot_cache_rows == 0U || cfg_.top_k == 0U ||
        cfg_.layer_tp_replicas == 0U) {
      valid_ = false;
      return;
    }

    bool ovf = false;
    row_bytes_all_layers_ = checked_mul_u64(
        static_cast<uint64_t>(cfg_.num_sparse_layers),
        kv_storage_bytes_per_layer_per_token(cfg_.kv_dtype), &ovf);
    page_bytes_all_layers_ = checked_mul_u64(
        row_bytes_all_layers_, static_cast<uint64_t>(cfg_.sparse_block_tokens), &ovf);
    const uint64_t gpu_hot_bytes = checked_mul_u64(
        row_bytes_all_layers_, static_cast<uint64_t>(cfg_.gpu_hot_cache_rows), &ovf);
    const uint64_t host_replica_mult =
        cfg_.shared_host_pool ? 1ULL : static_cast<uint64_t>(cfg_.layer_tp_replicas);
    const uint64_t effective_page_budget =
        checked_mul_u64(page_bytes_all_layers_, host_replica_mult, &ovf);

    if (ovf || !row_bytes_all_layers_ || page_bytes_all_layers_ > std::numeric_limits<size_t>::max() || gpu_hot_bytes > cfg_.max_gpu_vram_bytes ||
        gpu_hot_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
        effective_page_budget == 0ULL || effective_page_budget > cfg_.max_host_ram_bytes) {
      valid_ = false;
      return;
    }

    uint64_t max_gpu_rows = static_cast<uint64_t>(cfg_.max_gpu_vram_bytes / row_bytes_all_layers_);
    if (max_gpu_rows > static_cast<uint64_t>(kMaxPositionEmbeddings)) {
      max_gpu_rows = static_cast<uint64_t>(kMaxPositionEmbeddings);
    }
    if (cfg_.max_gpu_hot_cache_rows != 0U &&
        max_gpu_rows > static_cast<uint64_t>(cfg_.max_gpu_hot_cache_rows)) {
      max_gpu_rows = static_cast<uint64_t>(cfg_.max_gpu_hot_cache_rows);
    }
    if (max_gpu_rows < static_cast<uint64_t>(cfg_.gpu_hot_cache_rows)) {
      return; // explicit cap/context is a limit, not permission to overallocate.
    }
    max_gpu_hot_cache_rows_ = static_cast<uint32_t>(max_gpu_rows);
    initial_gpu_rows_ = gpu_capacity_rows_ = cfg_.gpu_hot_cache_rows;

    max_host_pages_ = static_cast<uint32_t>(
        std::min<uint64_t>(cfg_.max_host_ram_bytes / effective_page_budget,
                           static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())));

    gpu_slot_to_token_.assign(cfg_.gpu_hot_cache_rows, kInvalidToken);
    gpu_lru_.resize(cfg_.gpu_hot_cache_rows);

    gpu_slabs_.push_back({0U, alloc_bytes(static_cast<size_t>(gpu_hot_bytes))});

    valid_ = true;
  }

  bool is_valid() const noexcept { return valid_; }
  const HiSparsePoolConfig& config() const noexcept { return cfg_; }
  uint64_t row_bytes_all_layers() const noexcept { return row_bytes_all_layers_; }
  uint64_t page_bytes_all_layers() const noexcept { return page_bytes_all_layers_; }
  uint32_t max_host_pages() const noexcept { return max_host_pages_; }
  uint32_t allocated_host_pages() const noexcept {
    return static_cast<uint32_t>(host_pages_.size());
  }
  uint32_t seq_len() const noexcept { return seq_len_; }

  uint64_t host_allocated_bytes() const noexcept {
    const uint64_t mult =
        cfg_.shared_host_pool ? 1ULL : static_cast<uint64_t>(cfg_.layer_tp_replicas);
    return static_cast<uint64_t>(host_pages_.size()) * page_bytes_all_layers_ * mult;
  }

  uint64_t gpu_hot_cache_bytes() const noexcept {
    return static_cast<uint64_t>(gpu_capacity_rows_) * row_bytes_all_layers_;
  }

  // Append a single token's [K | V] row (across all sparse layers) to host DDR5 storage,
  // and optionally insert it into the GPU hot cache as part of the recent local window.
  bool append_token_row(std::span<const uint8_t> row_bytes,
                        bool promote_to_gpu_hot = true,
                        uint32_t* out_global_token_idx = nullptr) {
    if (!valid_ || seq_len_ >= kMaxPositionEmbeddings) {
      return false;
    }
    if (cfg_.allocate_backing_storage &&
        row_bytes.size() != static_cast<size_t>(row_bytes_all_layers_)) {
      return false;
    }

    const uint32_t token_idx = seq_len_;
    const uint32_t page_id = token_idx / cfg_.sparse_block_tokens;
    const uint32_t offset_in_page = token_idx % cfg_.sparse_block_tokens;

    if (!ensure_host_page(page_id)) {
      return false;
    }

    if (cfg_.allocate_backing_storage) {
      uint8_t* dst = host_pages_[page_id].get() +
                     static_cast<size_t>(offset_in_page) *
                         static_cast<size_t>(row_bytes_all_layers_);
      std::memcpy(dst, row_bytes.data(), static_cast<size_t>(row_bytes_all_layers_));
    }

    ++seq_len_;
    update_window_start();
    if (promote_to_gpu_hot) {
      bool was_hit = false;
      (void)touch_or_insert_gpu_hot(token_idx, /*pin_local=*/true, &was_hit);
    }

    if (out_global_token_idx != nullptr) {
      *out_global_token_idx = token_idx;
    }
    return true;
  }

  // Discard rejected/replaced rows before their positions are reused (upstream #12303).
  // Keep the accepted prefix hot; slots of discarded rows can immediately be reused.
  // keep_for_tokens reserves room for the incoming prompt. Omit it on speculative
  // rollback to avoid allocation churn. Whole unused growth slabs only; live
  // slots are never compacted and published pointers are not relocated.
  bool rewind_to(uint32_t length, uint32_t keep_for_tokens = std::numeric_limits<uint32_t>::max()) {
    if (!valid_ || length > seq_len_) return false;
    if (length == seq_len_) { trim_unused_slabs(keep_for_tokens); return true; }
    if (length == 0) {
      host_pages_.clear();
      token_to_gpu_slot_.clear();
      oldest_slot_=newest_slot_=kInvalidSlot;
      outside_count_=0;
      recycled_slots_.clear();
      std::fill_n(gpu_slot_to_token_.begin(), next_free_slot_, kInvalidToken);
      next_free_slot_ = 0U;
    } else {
      // A short speculative rewind is O(rejected tokens), a long one O(cache slots).
      auto forget = [&](auto it) {
        uint32_t slot = it->second;
        recycled_slots_.push_back(slot);
        unlink_lru(slot);
        if(it->first<window_start_) --outside_count_;
        gpu_slot_to_token_[slot] = kInvalidToken;
        return token_to_gpu_slot_.erase(it);
      };
      if (seq_len_ - length <= token_to_gpu_slot_.size()) {
        for (uint32_t t = length; t < seq_len_; ++t) {
          auto it = token_to_gpu_slot_.find(t);
          if (it != token_to_gpu_slot_.end()) forget(it);
        }
      } else {
        for (auto it = token_to_gpu_slot_.begin(); it != token_to_gpu_slot_.end(); ) {
          if (it->first >= length) it = forget(it);
          else ++it;
        }
      }
      const uint32_t keep_pages = static_cast<uint32_t>(ceil_div_u64(length, cfg_.sparse_block_tokens));
      host_pages_.resize(keep_pages);
      // Inaccessible rejected rows need not be scrubbed. Every append
      // publishes a fully written row, including synthetic zero bulk rows.
    }
    seq_len_ = length;
    update_window_start();
    trim_unused_slabs(keep_for_tokens);
    return true;
  }

  // Bulk-append `num_tokens` zero/synthetic rows (useful for fast long-context pool setup).
  bool append_bulk_rows(uint32_t num_tokens, bool promote_tail_local_window = true) {
    if (!valid_ || num_tokens == 0U || num_tokens > (kMaxPositionEmbeddings - seq_len_)) {
      return false;
    }
    const uint32_t new_seq_len = seq_len_ + num_tokens;
    const uint32_t needed_pages = static_cast<uint32_t>(
        ceil_div_u64(new_seq_len, cfg_.sparse_block_tokens));
    if (needed_pages > max_host_pages_) {
      return false;
    }
    for (uint32_t p = static_cast<uint32_t>(host_pages_.size()); p < needed_pages; ++p) {
      if (!ensure_host_page(p)) {
        return false;
      }
    }
    // New pages are uninitialized: fill only the rows we actually publish.
    // Previously rewinds scrubbed tails even when immediately overwritten.
    if(cfg_.allocate_backing_storage) {
      for(uint32_t at=seq_len_;at<new_seq_len;) {
        const uint32_t off=at%cfg_.sparse_block_tokens;
        const uint32_t n=std::min(new_seq_len-at,cfg_.sparse_block_tokens-off);
        std::memset(host_pages_[at/cfg_.sparse_block_tokens].get()+size_t(off*row_bytes_all_layers_),
                    0,size_t(n*row_bytes_all_layers_));
        at+=n;
      }
    }
    seq_len_ = new_seq_len;
    update_window_start();

    if (promote_tail_local_window) {
      const uint32_t win = std::min(seq_len_, cfg_.local_window_tokens);
      const uint32_t start = seq_len_ - win;
      for (uint32_t tok = start; tok < seq_len_; ++tok) {
        bool was_hit = false;
        (void)touch_or_insert_gpu_hot(tok, /*pin_local=*/true, &was_hit);
      }
    }
    return true;
  }

  bool is_token_in_gpu_hot(uint32_t global_token_idx, uint32_t* out_slot = nullptr) const noexcept {
    auto it = token_to_gpu_slot_.find(global_token_idx);
    if (it == token_to_gpu_slot_.end()) {
      return false;
    }
    if (out_slot != nullptr) {
      *out_slot = it->second;
    }
    return true;
  }

  // Read back a token's [K | V] row from Host DDR5 storage.
  std::span<const uint8_t> read_host_row(uint32_t global_token_idx) const noexcept {
    if (!valid_ || !cfg_.allocate_backing_storage || global_token_idx >= seq_len_) {
      return {};
    }
    const uint32_t page_id = global_token_idx / cfg_.sparse_block_tokens;
    const uint32_t offset_in_page = global_token_idx % cfg_.sparse_block_tokens;
    if (page_id >= host_pages_.size()) {
      return {};
    }
    const uint8_t* ptr = host_pages_[page_id].get() +
                         static_cast<size_t>(offset_in_page) *
                             static_cast<size_t>(row_bytes_all_layers_);
    return std::span<const uint8_t>(ptr, static_cast<size_t>(row_bytes_all_layers_));
  }

  // Read back a GPU hot-cache slot's [K | V] row.
  std::span<const uint8_t> read_gpu_hot_slot(uint32_t gpu_slot) const noexcept {
    if (!valid_ || !cfg_.allocate_backing_storage || gpu_slot >= gpu_capacity_rows_ ||
        gpu_slot_to_token_[gpu_slot] == kInvalidToken) {
      return {};
    }
    const uint8_t* ptr = gpu_slot_bytes(gpu_slot);
    return std::span<const uint8_t>(ptr, static_cast<size_t>(row_bytes_all_layers_));
  }

  // Plans paged HiSparse gather for a query's selected top-k rows:
  //   - Resolves each row against the GPU hot cache (hit => 0 DMA, miss => H2D DMA + slot assign)
  //   - Protects the active local window [seq_len - local_window, seq_len) from eviction
  //   - When backing storage is enabled, materializes H2D DMA misses into the slot’s backing slab
  HiSparseGatherPlan attend_paged_hisparse(std::span<const uint32_t> selected_topk_rows,
                                           bool include_local_window = false) {
    HiSparseGatherPlan plan{};
    if (!valid_ || seq_len_ == 0U) {
      return plan;
    }

    const uint32_t local_window_start =
        (seq_len_ > cfg_.local_window_tokens) ? (seq_len_ - cfg_.local_window_tokens) : 0U;

    auto& rows=gather_rows_;
    rows.clear();
    rows.reserve(selected_topk_rows.size() +
                 (include_local_window ? static_cast<size_t>(seq_len_ - local_window_start) : 0U));
    for (uint32_t tok : selected_topk_rows) {
      if (tok < (include_local_window ? local_window_start : seq_len_)) {
        rows.push_back(tok);
      }
    }
    // The local window is already sorted and disjoint from filtered IDs.
    // Do not sort/duplicate its potentially thousands of rows.
    if (!std::is_sorted(rows.begin(), rows.end()))
      std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    if (include_local_window)
      for (uint32_t tok = local_window_start; tok < seq_len_; ++tok)
        rows.push_back(tok);

    if (rows.empty()) {
      return plan;
    }
    if (rows.size() > static_cast<size_t>(gpu_capacity_rows_) &&
        !ensure_gpu_capacity(static_cast<uint32_t>(rows.size()))) {
      return plan;
    }
    if (rows.size() > static_cast<size_t>(gpu_capacity_rows_)) {
      return plan;
    }

    // Lazily scan LRU only when the first miss actually needs a victim.
    // Every inserted/touched row belongs to this request, so the relative
    // order of unprotected victims remains unchanged throughout the gather.
    GatherVictims victims{rows, gather_outside_, gather_inside_, 0, 0, false};

    plan.entries.reserve(rows.size());
    for (uint32_t tok : rows) {
      const bool in_local = (tok >= local_window_start);
      bool was_hit = false;
      const uint32_t slot = touch_or_insert_gpu_hot_protected(
          tok, local_window_start, &victims, &was_hit);
      if (slot == kInvalidSlot) {
        return HiSparseGatherPlan{};
      }

      GatherSlotEntry entry{};
      entry.global_token_idx = tok;
      entry.host_page_id = tok / cfg_.sparse_block_tokens;
      entry.offset_in_page = tok % cfg_.sparse_block_tokens;
      entry.gpu_hot_slot = slot;
      entry.is_gpu_hit = was_hit;
      entry.is_local_window = in_local;
      plan.entries.push_back(entry);

      if (was_hit) {
        ++plan.gpu_hit_count;
      } else {
        ++plan.dma_miss_count;
      }
    }

    plan.total_selected_rows = static_cast<uint32_t>(plan.entries.size());
    plan.hit_rate = (plan.total_selected_rows > 0U)
                        ? (static_cast<double>(plan.gpu_hit_count) /
                           static_cast<double>(plan.total_selected_rows))
                        : 0.0;
    plan.dma_bytes = static_cast<uint64_t>(plan.dma_miss_count) * row_bytes_all_layers_;
    plan.valid = true;
    return plan;
  }

 private:
  static constexpr uint32_t kInvalidToken = std::numeric_limits<uint32_t>::max();
  static constexpr uint32_t kInvalidSlot = std::numeric_limits<uint32_t>::max();

  bool ensure_host_page(uint32_t page_id) {
    if (page_id < host_pages_.size()) {
      return true;
    }
    if (page_id >= max_host_pages_) {
      return false;
    }
    while (host_pages_.size() <= static_cast<size_t>(page_id)) {
      host_pages_.push_back(alloc_bytes(static_cast<size_t>(page_bytes_all_layers_)));
    }
    return true;
  }

  // Adapt v0.2.48 ncx_serve/kv_arena restore trimming to RX slab ownership.
  void trim_unused_slabs(uint32_t keep_for_tokens) {
    const uint32_t floor = std::max(initial_gpu_rows_, keep_for_tokens);
    const uint32_t before = gpu_capacity_rows_;
    while (gpu_slabs_.size() > 1U && gpu_slabs_.back().first >= floor) {
      const uint32_t first = gpu_slabs_.back().first;
      if (first < next_free_slot_ && std::any_of(gpu_slot_to_token_.begin() + first,
          gpu_slot_to_token_.begin() + next_free_slot_, [](uint32_t t) { return t != kInvalidToken; })) break;
      gpu_slabs_.pop_back();
      gpu_capacity_rows_ = first;
      next_free_slot_ = std::min(next_free_slot_, first);
    }
    if (before == gpu_capacity_rows_) return;
    recycled_slots_.erase(std::remove_if(recycled_slots_.begin(), recycled_slots_.end(),
        [&](uint32_t s) { return s >= gpu_capacity_rows_; }), recycled_slots_.end());
    gpu_slot_to_token_.resize(gpu_capacity_rows_);
    gpu_lru_.resize(gpu_capacity_rows_);
    cfg_.gpu_hot_cache_rows = gpu_capacity_rows_;
  }

  bool ensure_gpu_capacity(uint32_t need_rows) {
    if (need_rows <= gpu_capacity_rows_) return true;
    if (!cfg_.kv_grow || need_rows > max_gpu_hot_cache_rows_) return false;
    uint64_t target = std::min<uint64_t>(
        static_cast<uint64_t>(max_gpu_hot_cache_rows_),
        std::max<uint64_t>(need_rows, static_cast<uint64_t>(gpu_capacity_rows_) * 2ULL));
    if (target < need_rows) return false;
    const uint64_t new_bytes = target * row_bytes_all_layers_;
    if (new_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) return false;
    try {
      gpu_slot_to_token_.resize(static_cast<size_t>(target), kInvalidToken);
      gpu_lru_.resize(static_cast<size_t>(target));
      // Metadata-only runs keep identical slab boundaries without payload.
      const size_t delta = cfg_.allocate_backing_storage
          ? static_cast<size_t>((target - gpu_capacity_rows_) * row_bytes_all_layers_) : 0U;
      gpu_slabs_.push_back({gpu_capacity_rows_, alloc_bytes(delta)});
    } catch (...) {
      return false;
    }
    gpu_capacity_rows_ = static_cast<uint32_t>(target);
    cfg_.gpu_hot_cache_rows = gpu_capacity_rows_;
    return true;
  }

  // Payload is private until a token or slot is published. Avoid writing
  // entire unused pages/slabs at allocation, especially on long contexts.
  std::unique_ptr<uint8_t[]> alloc_bytes(size_t n) const {
    return cfg_.allocate_backing_storage ? std::make_unique_for_overwrite<uint8_t[]>(n) : nullptr;
  }
  struct GpuSlab { uint32_t first; std::unique_ptr<uint8_t[]> bytes; };
  struct SlotLinks { uint32_t prev=kInvalidSlot,next=kInvalidSlot; };
  void unlink_lru(uint32_t s) noexcept {
    const auto [p,n]=gpu_lru_[s];
    if(p!=kInvalidSlot)gpu_lru_[p].next=n;else oldest_slot_=n;
    if(n!=kInvalidSlot)gpu_lru_[n].prev=p;else newest_slot_=p;
    gpu_lru_[s]={};
  }
  void push_recent(uint32_t s) noexcept {
    gpu_lru_[s]={newest_slot_,kInvalidSlot};
    if(newest_slot_!=kInvalidSlot)gpu_lru_[newest_slot_].next=s;else oldest_slot_=s;
    newest_slot_=s;
  }
  // Maintain only a count, not a second ordered structure. Window changes
  // touch just crossing positions, or scan residents if the jump is larger.
  // Knowing there are no outside-window victims makes all-local insertion
  // O(1), even when the recent window is much larger than the cache.
  void update_window_start() noexcept {
    const uint32_t next=seq_len_>cfg_.local_window_tokens ? seq_len_-cfg_.local_window_tokens : 0U;
    const uint32_t lo=std::min(window_start_,next),hi=std::max(window_start_,next);
    if(hi-lo<=token_to_gpu_slot_.size()) {
      for(uint32_t t=lo;t<hi;++t)if(token_to_gpu_slot_.contains(t)) {
        if(next>window_start_)++outside_count_;else --outside_count_;
      }
    }else{
      outside_count_=0;
      for(const auto& [t,slot]:token_to_gpu_slot_)if(t<next)++outside_count_;
    }
    window_start_=next;
  }
  size_t gpu_slab_for(uint32_t slot) const noexcept {
    if (gpu_slabs_.size()==1U) return 0U;
    const auto next = std::upper_bound(gpu_slabs_.begin()+1,gpu_slabs_.end(),slot,
      [](uint32_t s,const GpuSlab& slab){ return s < slab.first; });
    return static_cast<size_t>(next-gpu_slabs_.begin()-1);
  }
  const uint8_t* gpu_slot_bytes(uint32_t slot) const noexcept {
    const auto& slab = gpu_slabs_[gpu_slab_for(slot)];
    return slab.bytes.get() + static_cast<size_t>((slot-slab.first)*row_bytes_all_layers_);
  }
  uint8_t* gpu_slot_bytes(uint32_t slot) noexcept {
    auto& slab = gpu_slabs_[gpu_slab_for(slot)];
    return slab.bytes.get() + static_cast<size_t>((slot-slab.first)*row_bytes_all_layers_);
  }

  void copy_host_row_to_gpu_slot(uint32_t token_idx, uint32_t slot) noexcept {
    if (!cfg_.allocate_backing_storage) {
      return;
    }
    const uint32_t page_id = token_idx / cfg_.sparse_block_tokens;
    const uint32_t offset_in_page = token_idx % cfg_.sparse_block_tokens;
    const uint8_t* src = host_pages_[page_id].get() +
                         static_cast<size_t>(offset_in_page) *
                             static_cast<size_t>(row_bytes_all_layers_);
    uint8_t* dst = gpu_slot_bytes(slot);
    std::memcpy(dst, src, static_cast<size_t>(row_bytes_all_layers_));
  }

  uint32_t touch_or_insert_gpu_hot(uint32_t token_idx, bool, bool* out_was_hit) {
    const uint32_t local_window_start =
        (seq_len_ > cfg_.local_window_tokens) ? (seq_len_ - cfg_.local_window_tokens) : 0U;
    return touch_or_insert_gpu_hot_protected(
        token_idx, local_window_start, nullptr, out_was_hit);
  }

  struct GatherVictims {
    std::span<const uint32_t> protected_rows;
    std::vector<uint32_t>& outside;
    std::vector<uint32_t>& inside;
    size_t outside_at = 0, inside_at = 0;
    bool built = false;
  };
  uint32_t touch_or_insert_gpu_hot_protected(
      uint32_t token_idx,
      uint32_t local_window_start,
      GatherVictims* victims,
      bool* out_was_hit) {
    auto it = token_to_gpu_slot_.find(token_idx);
    if (it != token_to_gpu_slot_.end()) {
      const uint32_t slot = it->second;
      unlink_lru(slot);
      push_recent(slot);
      if (out_was_hit != nullptr) *out_was_hit = true;
      return slot;
    }

    if (out_was_hit != nullptr) *out_was_hit = false;

    // 0. --kv-grow: grow the GPU resident ring on demand up to the VRAM/context cap.
    if (recycled_slots_.empty() && next_free_slot_ >= gpu_capacity_rows_ && cfg_.kv_grow &&
        ensure_gpu_capacity(gpu_capacity_rows_ + 1U)) {
      // Fall through to the free-slot path below.
    }

    // 1. Prefer a free slot first.
    if (!recycled_slots_.empty() || next_free_slot_ < gpu_capacity_rows_) {
      const uint32_t slot = recycled_slots_.empty() ? next_free_slot_++ : recycled_slots_.back();
      if (!recycled_slots_.empty()) recycled_slots_.pop_back();
      gpu_slot_to_token_[slot] = token_idx;
      push_recent(slot);
      if(token_idx<window_start_)++outside_count_;
      token_to_gpu_slot_.emplace(token_idx, slot);
      copy_host_row_to_gpu_slot(token_idx, slot);
      return slot;
    }

    // Preserve the same oldest-outside-window, then oldest-inside-window
    // preference. A large gather scans cache residents at most once.
    uint32_t victim = kInvalidSlot;
    if (victims) {
      if (!victims->built) {
        victims->built = true;
        // Slot IDs are dense even at 1M token positions; one byte per
        // live slot replaces thousands of binary searches and node allocations.
        victims->outside.clear();
        victims->inside.clear();
        auto& protected_slots=gather_protected_slots_;
        protected_slots.assign(next_free_slot_,0);
        for (uint32_t tok : victims->protected_rows) {
          auto it = token_to_gpu_slot_.find(tok);
          if (it != token_to_gpu_slot_.end()) protected_slots[it->second] = 1;
        }
        for (uint32_t s=oldest_slot_;s!=kInvalidSlot;s=gpu_lru_[s].next) {
          const uint32_t resident = gpu_slot_to_token_[s];
          if (protected_slots[s]) continue;
          (resident < local_window_start ? victims->outside : victims->inside).push_back(s);
        }
      }
      if (victims->outside_at < victims->outside.size()) victim = victims->outside[victims->outside_at++];
      else if (victims->inside_at < victims->inside.size()) victim = victims->inside[victims->inside_at++];
    } else if(outside_count_==0) {
      victim=oldest_slot_;
    } else {
      for (uint32_t s=oldest_slot_;s!=kInvalidSlot;s=gpu_lru_[s].next) {
        if (victim == kInvalidSlot) victim = s;
        if (gpu_slot_to_token_[s] < local_window_start) { victim=s; break; }
      }
    }
    if (victim == kInvalidSlot) {
      return kInvalidSlot;
    }

    const uint32_t evicted_token = gpu_slot_to_token_[victim];
    // Recycle the hash node too: no allocation per full-cache miss.
    auto map_node=token_to_gpu_slot_.extract(evicted_token);
    map_node.key()=token_idx;
    token_to_gpu_slot_.insert(std::move(map_node));
    if(evicted_token<window_start_)--outside_count_;
    if(token_idx<window_start_)++outside_count_;
    gpu_slot_to_token_[victim] = token_idx;
    unlink_lru(victim);
    push_recent(victim);
    copy_host_row_to_gpu_slot(token_idx, victim);
    return victim;
  }

  HiSparsePoolConfig cfg_{};
  bool valid_ = false;
  uint64_t row_bytes_all_layers_ = 0ULL;
  uint64_t page_bytes_all_layers_ = 0ULL;
  uint32_t max_host_pages_ = 0U;
  uint32_t max_gpu_hot_cache_rows_ = 0U;
  uint32_t initial_gpu_rows_ = 0U;
  uint32_t gpu_capacity_rows_ = 0U;
  uint32_t seq_len_ = 0U;
  std::vector<uint32_t> recycled_slots_;
  uint32_t next_free_slot_ = 0U;
  std::vector<std::unique_ptr<uint8_t[]>> host_pages_{};
  std::vector<GpuSlab> gpu_slabs_{};
  std::vector<uint32_t> gpu_slot_to_token_{};
  std::vector<SlotLinks> gpu_lru_{};
  std::vector<uint32_t> gather_rows_,gather_outside_,gather_inside_;
  std::vector<uint8_t> gather_protected_slots_;
  uint32_t oldest_slot_=kInvalidSlot,newest_slot_=kInvalidSlot;
  uint32_t window_start_=0,outside_count_=0;
  std::unordered_map<uint32_t, uint32_t> token_to_gpu_slot_{};
};

// Free-function convenience wrapper matching upstream `attend_paged_hisparse(...)` naming.
inline HiSparseGatherPlan attend_paged_hisparse(HiSparseHostKvPool& pool,
                                                std::span<const uint32_t> selected_topk_rows,
                                                bool include_local_window = false) {
  return pool.attend_paged_hisparse(selected_topk_rows, include_local_window);
}

} // namespace strata::nemochonk
