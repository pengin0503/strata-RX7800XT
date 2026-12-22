#pragma once
// Wave s11p73: Clean-room Wave 3 RDNA3 (gfx1101, Wave32, 60 CUs, 64 KiB LDS/CU, 64 MiB MALL)
// and Zen 5 (Ryzen 7 9700X, 8C/16T, AVX-512 VPDPBUSD only / NO VPDPBSSD, 32 GiB DDR5, 0-SSD)
// adaptations from external upstream repositories:
//   - Track 6: ROCm/composable_kernel (f819a96e), ROCm/aiter (4e91f53e), ROCm/hipBLASLt (3a609b06)
//   - Track 7: IST-DASLab/marlin (1f25790b), turboderp-org/exllamav2 (7dc12af3), kvcache-ai/ktransformers (ae67a6b0)
//   - Track 8: vllm-project/vllm (#73225/#74749/#49203/#71962/#54843), sgl-project/sglang (#60183/#54153/#52772)
//   - Track 9: HazyResearch/ThunderKittens (c581269a), LMCache/LMCache (b8dbd97e, RAM-only 0-SSD tier)
//   - Track 10: ml-explore/mlx (45a87ab8 SIMD32), ggml-org/llama.cpp (#32741/#31234/#32930/#30885)
//
// Zero runtime env calls, zero duplicate __global__, pure C++20 constexpr/inline.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_W3_HD __host__ __device__
#else
#define STRATA_W3_HD
#endif

namespace strata::gfx1101::ext_wave3 {

// Hardware invariants for RX 7800 XT (gfx1101) + Ryzen 7 9700X (Zen 5)
inline constexpr uint32_t kNumCus = 60U;
inline constexpr uint32_t kWaveSize = 32U;
inline constexpr uint32_t kLdsBytesPerCu = 65536U;
inline constexpr uint32_t kLdsBankCount = 32U;
inline constexpr uint32_t kLdsBankWidthBytes = 4U;
inline constexpr uint32_t kLdsRowStrideBytes = kLdsBankCount * kLdsBankWidthBytes;  // 128 B
inline constexpr uint32_t kMaxVgprsPerThreadGuard = 64U;
inline constexpr uint32_t kFlagPadBytes = 256U;
inline constexpr bool kZen5HasVpdpbssd = false;  // Zen 5 supports VPDPBUSD/VPDPWSSD only

// ============================================================================
// Track 6: ROCm/composable_kernel, ROCm/aiter & ROCm/hipBLASLt
// ============================================================================
struct StreamK60CuPlanV2 {
  uint64_t total_tiles = 0ULL;
  uint64_t total_iters = 0ULL;
  uint64_t dp_tiles = 0ULL;
  uint64_t sk_tiles = 0ULL;
  uint32_t max_active_wgs = kNumCus;
  uint32_t flag_stride_bytes = kFlagPadBytes;
  bool dp_balanced_on_cus = true;
  bool store_use_glc_dlc = false;
  bool load_use_glc_dlc = false;  // Default cached loads avoid unnecessary L2 thrash on gfx11
};

// Overflow-safe 64-bit Stream-K partitioner for 60 CUs with 256B flag padding.
[[nodiscard]] STRATA_W3_HD constexpr StreamK60CuPlanV2 plan_streamk_60cu_v2(
    uint64_t total_tiles, uint64_t iters_per_tile, uint32_t wgs_per_cu = 1U) noexcept {
  StreamK60CuPlanV2 p{};
  const uint32_t clamped_occ = std::clamp(wgs_per_cu, 1U, 2U);
  const uint32_t max_wgs = kNumCus * clamped_occ;
  p.total_tiles = total_tiles;
  p.total_iters = (iters_per_tile == 0ULL) ? 0ULL : (total_tiles * iters_per_tile);
  p.max_active_wgs = max_wgs;
  if (total_tiles == 0ULL || iters_per_tile == 0ULL) {
    return p;
  }
  if (total_tiles <= max_wgs || (total_tiles % max_wgs) == 0ULL) {
    p.dp_tiles = total_tiles;
    p.sk_tiles = 0ULL;
    p.dp_balanced_on_cus = true;
    p.store_use_glc_dlc = false;
    return p;
  }
  const uint64_t full_waves = total_tiles / max_wgs;
  const uint64_t dp_waves = (full_waves > 1ULL) ? (full_waves - 1ULL) : 0ULL;
  p.dp_tiles = dp_waves * max_wgs;
  p.sk_tiles = total_tiles - p.dp_tiles;
  p.dp_balanced_on_cus = false;
  p.store_use_glc_dlc = true;
  return p;
}

struct TileCoord2D {
  uint32_t m_idx = 0U;
  uint32_t n_idx = 0U;
};

// N-major 2D tile remap for better MALL locality across consecutive K/V or weight tiles.
[[nodiscard]] STRATA_W3_HD constexpr TileCoord2D remap_n_major_2d_tile(
    uint32_t linear_tile_id, uint32_t num_m_tiles, uint32_t num_n_tiles) noexcept {
  if (num_m_tiles == 0U || num_n_tiles == 0U) return {};
  const uint32_t n_idx = linear_tile_id % num_n_tiles;
  const uint32_t m_idx = (linear_tile_id / num_n_tiles) % num_m_tiles;
  return {m_idx, n_idx};
}

struct MoeGateWave32Plan {
  uint32_t rows_per_wave = 1U;
  uint32_t max_bytes_per_ldg = 16U;
  uint32_t waves_needed = 1U;
  bool use_grouped_sigmoid_bias_top2 = false;
};

// AITER Wave32 MoE gate planner: packs multiple token rows per Wave32 when E is small.
[[nodiscard]] STRATA_W3_HD constexpr MoeGateWave32Plan plan_moe_gate_wave32(
    uint32_t num_tokens, uint32_t num_experts, uint32_t elem_bytes = 2U) noexcept {
  MoeGateWave32Plan p{};
  if (num_tokens == 0U || num_experts == 0U || elem_bytes == 0U) return p;
  if (num_experts <= 32U) {
    p.rows_per_wave = 4U;
    p.max_bytes_per_ldg = 4U;
  } else if (num_experts <= 64U) {
    p.rows_per_wave = 2U;
    p.max_bytes_per_ldg = 8U;
  } else {
    p.rows_per_wave = 1U;
    p.max_bytes_per_ldg = 16U;
  }
  p.waves_needed = (num_tokens + p.rows_per_wave - 1U) / p.rows_per_wave;
  p.use_grouped_sigmoid_bias_top2 = (num_experts >= 64U && num_experts <= 512U);
  return p;
}

// Non-power-of-2 safe partial RoPE partner lane (fixes XOR bug for rotary_dim=96 -> delta=48).
[[nodiscard]] STRATA_W3_HD constexpr uint32_t partial_rope_partner_lane(
    uint32_t lane, uint32_t rotary_half_dim) noexcept {
  if (rotary_half_dim == 0U || lane >= (rotary_half_dim * 2U)) return lane;
  return (lane < rotary_half_dim) ? (lane + rotary_half_dim) : (lane - rotary_half_dim);
}

// Branchless order-preserving key for positive-float atomicMax via integer bitcast.
[[nodiscard]] inline int32_t pos_f32_atomic_max_key(float v) noexcept {
  const float clamped = (v > 0.0f) ? v : 0.0f;
  return std::bit_cast<int32_t>(clamped);
}

// hipBLASLt gfx1101 -> navi32 Wave32 guard (upstream GlobalParameters defaults to CDNA Wave64).
[[nodiscard]] STRATA_W3_HD constexpr bool hipblaslt_wave32_arch_ok(
    uint32_t wavefront_size, bool is_navi32_override) noexcept {
  return wavefront_size == kWaveSize && is_navi32_override;
}

// ============================================================================
// Track 7: IST-DASLab/marlin, turboderp-org/exllamav2 & kvcache-ai/ktransformers
// ============================================================================
// Software equivalent of RDNA3 v_and_or_b32 (replaces NVIDIA lop3.b32 in Marlin/EXL2 dequant).
[[nodiscard]] STRATA_W3_HD constexpr uint32_t rdna3_and_or_b32(
    uint32_t a, uint32_t b, uint32_t c) noexcept {
  return (a & b) | c;
}

// Branchless symmetric INT4 -> FP16 magic-bias exponent trick constants (Marlin/ExLlamaV2).
inline constexpr uint32_t kInt4Fp16MagicExp = 0x64006400U;      // 2^10 = 1024.0 in packed fp16x2
inline constexpr uint32_t kInt4Fp16MagicBias = 0xE408E408U;     // -(1024 + 8) in packed fp16x2
inline constexpr uint32_t kInt4LoNibbleMask = 0x000F000FU;

// Extract 2 symmetric INT4 nibbles (offset-8 signed) into packed FP16x2 bit pattern using exact math.
[[nodiscard]] STRATA_W3_HD constexpr uint32_t extract_int4x2_to_fp16x2_magic(
    uint32_t packed_u4_pair) noexcept {
  return rdna3_and_or_b32(packed_u4_pair, kInt4LoNibbleMask, kInt4Fp16MagicExp);
}

struct MarlinStripeRange {
  uint32_t block_id = 0U;
  uint32_t tile_start = 0U;
  uint32_t tile_end = 0U;
  uint32_t k_start = 0U;
  uint32_t k_end = 0U;
  bool uses_agent_scope_atomic = true;
};

// Deterministic stripe partitioner for 60 CUs / 120 resident blocks (2 blocks/CU default).
[[nodiscard]] STRATA_W3_HD constexpr MarlinStripeRange init_stripe(
    uint32_t block_id, uint32_t num_blocks, uint32_t total_tiles, uint32_t k_iters) noexcept {
  MarlinStripeRange r{};
  r.block_id = block_id;
  if (num_blocks == 0U || total_tiles == 0U || k_iters == 0U || block_id >= num_blocks) return r;
  const uint64_t total_work = static_cast<uint64_t>(total_tiles) * static_cast<uint64_t>(k_iters);
  const uint64_t start = (total_work * block_id) / num_blocks;
  const uint64_t end = (total_work * (block_id + 1U)) / num_blocks;
  r.tile_start = static_cast<uint32_t>(start / k_iters);
  r.tile_end = static_cast<uint32_t>((end > start) ? ((end - 1ULL) / k_iters + 1ULL) : r.tile_start);
  r.k_start = static_cast<uint32_t>(start % k_iters);
  r.k_end = static_cast<uint32_t>((end > start) ? (((end - 1ULL) % k_iters) + 1ULL) : r.k_start);
  r.uses_agent_scope_atomic = (r.tile_end - r.tile_start > 0U);
  return r;
}

// KTransformers hot-expert residency mask: global top-K plus per-layer floor.
[[nodiscard]] inline std::vector<uint8_t> build_hot_expert_mask(
    const std::vector<float>& scores_row_major,
    uint32_t num_layers,
    uint32_t num_experts,
    uint32_t global_budget,
    uint32_t per_layer_floor) {
  const size_t total = static_cast<size_t>(num_layers) * static_cast<size_t>(num_experts);
  std::vector<uint8_t> mask(total, 0U);
  if (num_layers == 0U || num_experts == 0U || scores_row_major.size() < total) return mask;

  uint32_t assigned = 0U;
  std::vector<uint32_t> idx(num_experts);
  for (uint32_t l = 0U; l < num_layers; ++l) {
    for (uint32_t e = 0U; e < num_experts; ++e) idx[e] = e;
    const size_t base = static_cast<size_t>(l) * num_experts;
    const uint32_t take = std::min<uint32_t>(per_layer_floor, num_experts);
    std::partial_sort(idx.begin(), idx.begin() + take, idx.end(),
                      [&](uint32_t a, uint32_t b) { return scores_row_major[base + a] > scores_row_major[base + b]; });
    for (uint32_t i = 0U; i < take && assigned < global_budget; ++i) {
      mask[base + idx[i]] = 1U;
      ++assigned;
    }
  }

  if (assigned < global_budget) {
    std::vector<size_t> rem;
    rem.reserve(total - assigned);
    for (size_t i = 0U; i < total; ++i) {
      if (mask[i] == 0U) rem.push_back(i);
    }
    const size_t extra = std::min<size_t>(global_budget - assigned, rem.size());
    std::partial_sort(rem.begin(), rem.begin() + static_cast<ptrdiff_t>(extra), rem.end(),
                      [&](size_t a, size_t b) { return scores_row_major[a] > scores_row_major[b]; });
    for (size_t i = 0U; i < extra; ++i) mask[rem[i]] = 1U;
  }
  return mask;
}

// Depth-2 pinned host-to-CPU cold-expert ring slot (Zen 5 VPDPBUSD only, NO VPDPBSSD).
struct alignas(64) ColdExpertRingSlot {
  static constexpr uint32_t kRingDepth = 2U;
  static constexpr bool kUseVpdpbssd = kZen5HasVpdpbssd;
  uint32_t layer_id = 0U;
  uint32_t expert_id = 0U;
  uint32_t ready_flag = 0U;
  uint32_t generation = 0U;
};
static_assert(!ColdExpertRingSlot::kUseVpdpbssd, "Zen 5 lacks VPDPBSSD; use VPDPBUSD offset-128 path");

// ============================================================================
// Track 8: vllm-project/vllm & sgl-project/sglang (2025-2026 PRs)
// ============================================================================
// vLLM #73225: 2-bank 64-bit on-path IRLS acceptance calibrator.
struct TreeIrlsBank {
  static constexpr float kFisherFloor = 1e-4f;
  static constexpr float kMaxSlopeStep = 0.5f;
  double bank_a[2]{0.0, 0.0};  // [sum_w, sum_wy]
  double bank_b[2]{0.0, 0.0};  // [sum_wx, sum_wxx]
  float intercept = 0.0f;
  float slope = 1.0f;

  void update_sample(float x, float y, float weight = 1.0f) noexcept {
    const float z = intercept + slope * x;
    const float p = 1.0f / (1.0f + std::exp(-std::clamp(z, -20.0f, 20.0f)));
    const double w = static_cast<double>(weight) * std::max<double>(p * (1.0 - p), kFisherFloor);
    const double dx = static_cast<double>(x);
    const double dy = static_cast<double>(y) - static_cast<double>(p);
    bank_a[0] += w;
    bank_a[1] += w * dy;
    bank_b[0] += w * dx;
    bank_b[1] += w * dx * dx;
    if (bank_b[1] > kFisherFloor) {
      const float step = std::clamp(static_cast<float>(bank_a[1] / bank_b[1]), -kMaxSlopeStep, kMaxSlopeStep);
      slope += step;
    }
  }
};

struct CommitCostModel {
  float per_token_verify_us = 12.0f;
  float per_tree_overhead_us = 85.0f;

  [[nodiscard]] constexpr bool worth_committing(uint32_t expected_accepted, uint32_t num_candidates) const noexcept {
    if (num_candidates == 0U) return false;
    const float cost = per_tree_overhead_us + per_token_verify_us * static_cast<float>(num_candidates);
    const float gain = per_token_verify_us * static_cast<float>(expected_accepted) * 2.5f;
    return gain >= cost;
  }
};

// Keep only rooted-subtree nodes whose ancestor chain is closed within [0, max_nodes).
[[nodiscard]] inline std::vector<int32_t> trim_ancestor_closed(
    const std::vector<int32_t>& parents, const std::vector<uint8_t>& keep_mask, uint32_t max_nodes) {
  std::vector<int32_t> out;
  const size_t n = std::min(parents.size(), keep_mask.size());
  if (n == 0U || max_nodes == 0U) return out;
  std::vector<uint8_t> kept(n, 0U);
  for (size_t i = 0U; i < n && out.size() < max_nodes; ++i) {
    if (keep_mask[i] == 0U) continue;
    const int32_t par = parents[i];
    if (par < 0 || (static_cast<size_t>(par) < i && kept[static_cast<size_t>(par)] != 0U)) {
      kept[i] = 1U;
      out.push_back(static_cast<int32_t>(i));
    }
  }
  return out;
}

template <size_t Depth = 16U>
struct ReplaySsmRingMeta {
  std::array<uint64_t, Depth> step_ids{};
  std::array<uint32_t, Depth> seq_offsets{};
  size_t head = 0U;

  void record(uint64_t step_id, uint32_t seq_offset) noexcept {
    const size_t slot = head % Depth;
    step_ids[slot] = step_id;
    seq_offsets[slot] = seq_offset;
    ++head;
  }
};

struct HybridPoolSizing {
  uint64_t full_attn_bytes = 0ULL;
  uint64_t swa_bytes = 0ULL;
};

// SGLang #60183 / vLLM #74749: concurrency-aware SWA pool floor inside a fixed byte budget.
[[nodiscard]] STRATA_W3_HD constexpr HybridPoolSizing size_hybrid_pools(
    uint64_t total_budget_bytes, uint32_t concurrency, uint64_t swa_bytes_per_req,
    float min_swa_fraction = 0.15f) noexcept {
  HybridPoolSizing s{};
  if (total_budget_bytes == 0ULL) return s;
  const uint64_t floor_by_ratio = static_cast<uint64_t>(static_cast<double>(total_budget_bytes) * min_swa_fraction);
  const uint64_t floor_by_conc = static_cast<uint64_t>(concurrency) * swa_bytes_per_req;
  const uint64_t target_swa = std::max(floor_by_ratio, floor_by_conc);
  s.swa_bytes = std::min(target_swa, total_budget_bytes);
  s.full_attn_bytes = total_budget_bytes - s.swa_bytes;
  return s;
}

// EAGLE/MTP lookahead shift=1 block-drop mask for SWA caching.
[[nodiscard]] STRATA_W3_HD constexpr bool should_cache_swa_block(
    uint32_t block_end_tok, uint32_t seq_len, uint32_t swa_window, uint32_t lookahead_shift = 1U) noexcept {
  if (swa_window == 0U || seq_len <= swa_window + lookahead_shift) return true;
  const uint32_t keep_after = seq_len - swa_window - lookahead_shift;
  return block_end_tok > keep_after;
}

// vLLM #49203: monotonic-epoch sense-reversing barrier state (avoids multi-CTA livelock).
struct SenseReversingGridBarrier {
  uint32_t expected_wgs = kNumCus;
  uint32_t arrived = 0U;
  uint32_t epoch = 0U;

  [[nodiscard]] constexpr bool arrive_is_last() noexcept {
    if (expected_wgs == 0U) return true;
    ++arrived;
    if (arrived >= expected_wgs) {
      arrived = 0U;
      ++epoch;
      return true;
    }
    return false;
  }
};

// vLLM #71962 / #54843: Gumbel-keyed score defaulting to FP32 (RDNA3 FP64 is 1/32 rate).
template <bool UseFp64 = false>
[[nodiscard]] inline double gumbel_keyed_score(float logit, float u_uniform_01) noexcept {
  if constexpr (UseFp64) {
    const double u = std::clamp(static_cast<double>(u_uniform_01), 1e-12, 1.0 - 1e-12);
    return static_cast<double>(logit) - std::log(-std::log(u));
  } else {
    const float u = std::clamp(u_uniform_01, 1e-6f, 1.0f - 1e-6f);
    return static_cast<double>(logit - std::log(-std::log(u)));
  }
}

// ============================================================================
// Track 9: HazyResearch/ThunderKittens & LMCache/LMCache (0-SSD RAM Tier Only)
// ============================================================================
struct SwizzledTileLayout {
  uint32_t swizzle_repeat_bytes = 1024U;

  // XOR swizzle for 32-bank x 4B = 128B RDNA3 LDS row stride.
  [[nodiscard]] STRATA_W3_HD constexpr uint32_t swizzle_offset(uint32_t addr_bytes) const noexcept {
    if (swizzle_repeat_bytes == 0U) return addr_bytes;
    return addr_bytes ^ (((addr_bytes & (swizzle_repeat_bytes - 1U)) >> 7U) << 4U);
  }
};

struct PhaseBitRing {
  static constexpr uint32_t kPhaseMask = 0xFFFF0000U;
  uint32_t slot = 0U;
  uint32_t phase = 0U;
  uint32_t depth = 2U;

  STRATA_W3_HD constexpr void advance() noexcept {
    if (depth == 0U) return;
    ++slot;
    if (slot >= depth) {
      slot = 0U;
      phase ^= 1U;
    }
  }
};

struct LdsPipePlan {
  uint32_t stages = 2U;
  uint32_t bytes_per_stage = 16384U;
  uint32_t vgprs_per_thread = kMaxVgprsPerThreadGuard;

  [[nodiscard]] STRATA_W3_HD constexpr bool fits_gfx1101() const noexcept {
    const uint64_t total_lds = static_cast<uint64_t>(stages) * static_cast<uint64_t>(bytes_per_stage);
    return total_lds <= kLdsBytesPerCu && vgprs_per_thread <= kMaxVgprsPerThreadGuard;
  }
};

// LMCache incremental rolling chunk prefix hash + disjoint partial tail hash.
struct ChunkPrefixState {
  uint64_t rolling_hash = 0xCBF29CE484222325ULL;
  uint64_t tail_hash = 0ULL;
  uint32_t full_chunks = 0U;
  uint32_t tail_tokens = 0U;

  constexpr void push_full_chunk(uint64_t chunk_digest) noexcept {
    rolling_hash ^= chunk_digest + 0x9E3779B97F4A7C15ULL + (rolling_hash << 6U) + (rolling_hash >> 2U);
    ++full_chunks;
    tail_hash = 0ULL;
    tail_tokens = 0U;
  }

  constexpr void set_partial_tail(uint64_t digest, uint32_t tokens) noexcept {
    tail_hash = digest;
    tail_tokens = tokens;
  }
};

struct ContiguousHitBitmap {
  uint64_t bits = 0ULL;

  [[nodiscard]] constexpr int leading_contiguous_hits() const noexcept {
    return std::countr_one(bits);
  }
};

struct PinnedSegmentSpanGuard {
  uint64_t seg_size_bytes = 0ULL;

  [[nodiscard]] STRATA_W3_HD constexpr bool span_valid(uint64_t offset, uint64_t len) const noexcept {
    if (seg_size_bytes == 0ULL || len == 0ULL) return false;
    return (offset / seg_size_bytes) == ((offset + len - 1ULL) / seg_size_bytes);
  }
};

// Strictly 0-SSD RAM tier prefetch gate (no disk/GDS/CacheGen AC).
struct PrefetchGateConfig {
  bool allow_disk_tier = false;
  bool allow_ram_pinned_tier = true;
  uint32_t min_hit_chunks = 2U;
  uint64_t max_ram_prefetch_bytes = 512ULL * 1024ULL * 1024ULL;
};

// ============================================================================
// Track 10: ml-explore/mlx (SIMD32) & ggml-org/llama.cpp Latest gfx11 Commits
// ============================================================================
// llama.cpp #32741 (9eb67f8f): tiered sparse FlashAttention break-even for RDNA3.
[[nodiscard]] STRATA_W3_HD constexpr bool should_use_sparse_fa_rdna3(
    uint32_t nq, uint32_t n_kv, uint32_t n_kv_max, bool is_quant_kv) noexcept {
  if (n_kv == 0U || n_kv_max == 0U || is_quant_kv) return false;
  // Hard reject when active fraction >= 50%.
  if (n_kv * 2U >= n_kv_max) return false;
  // Fast accept when active fraction < 25%.
  if (n_kv * 4U < n_kv_max) return true;
  // 25%..50% band: accept only if query amortization covers index overhead.
  return static_cast<uint64_t>(nq) * static_cast<uint64_t>(n_kv_max) <=
         4ULL * static_cast<uint64_t>(n_kv);
}

[[nodiscard]] STRATA_W3_HD constexpr uint32_t sparse_mask_compact_threads(uint32_t n_kv_max) noexcept {
  const uint32_t w = (n_kv_max + kWaveSize - 1U) / kWaveSize;
  return std::clamp(w * kWaveSize, kWaveSize, 256U);
}

// llama.cpp #31234 (fe1563f3): quantized-tile FA gate for RDNA3.
[[nodiscard]] STRATA_W3_HD constexpr bool should_use_quant_tile_fa_rdna3(
    uint32_t head_dim, uint32_t n_kv, bool has_wmma_f16) noexcept {
  return has_wmma_f16 && head_dim >= 64U && head_dim <= 256U && n_kv >= 256U;
}

// llama.cpp #32930 (30b90018): maskless wide WMMA FA when sequence aligns cleanly to tile_n.
[[nodiscard]] STRATA_W3_HD constexpr bool allow_maskless_wide_wmma_fa(
    uint32_t n_kv, uint32_t tile_n, bool is_causal) noexcept {
  return !is_causal && tile_n > 0U && (n_kv % tile_n) == 0U;
}

// MLX SIMD32 (1:1 with RDNA3 Wave32) QMV quad layout: 8 quads x 4 lanes x 8 rows.
struct Wave32QmvQuadConfig {
  static constexpr uint32_t kSimdWidth = 32U;
  static constexpr uint32_t kQuadsPerWave = 8U;
  static constexpr uint32_t kLanesPerQuad = 4U;
  static constexpr uint32_t kRowsPerQuad = 8U;
  static constexpr uint32_t kXorReduceSteps = 2U;  // offset 1, 2 within quad
};

// MLX 2-pass SDPA config adapted for Wave32: disable KV prefetch when head_dim >= 512.
struct Wave32Sdpa2PassConfig {
  uint32_t bn = 32U;
  uint32_t bd = 32U;
  bool enable_kv_prefetch = true;

  [[nodiscard]] static constexpr Wave32Sdpa2PassConfig make(uint32_t head_dim) noexcept {
    Wave32Sdpa2PassConfig c{};
    c.enable_kv_prefetch = (head_dim < 512U);
    return c;
  }
};

}  // namespace strata::gfx1101::ext_wave3
