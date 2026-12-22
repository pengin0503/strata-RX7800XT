#pragma once
// Wave s11p72: Clean-room adaptations from 5 additional external upstream repositories
// tailored for AMD RX 7800 XT (gfx1101, Wave32, 60 CUs, 16 GiB VRAM, 64 MiB MALL) +
// Ryzen 7 9700X (8C/16T Zen 5, 1 MiB L2/core, 32 MiB L3, 32 GiB DDR5-5600, 0-SSD / swap=0):
//   - Track 6: NVIDIA/TensorRT-LLM (reuse_adjusted_compute, fit_draft_tokens, wave-tail score, U_usable, batch draft schedule)
//   - Track 7: ggerganov/ggml & google/highway (Zen 5 AVX-512 VPDPBUSD 6-chain unroll, no-VPDPBSSD guard, L2/L3 tiling, DDR5 NTA)
//   - Track 8: triton-lang/triton gfx11 & microsoft/DeepSpeed FastGen (LDS stage budget, SplitFuse concavity equal-split)
//   - Track 9: flashinfer-ai/flashinfer (Cascade Attention break-even, base-2 LSE merge, binary-search Split-KV partition)
//   - Track 10: mlc-ai/xgrammar & guidance-ai/llguidance (AdaptiveMaskStoreType, 3-way uint32 bitmask apply, jump-forward heal)
//
// Zero runtime env calls, zero duplicate SSOT helpers, pure C++20.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::core::ext_wave2 {

// ============================================================================
// Track 6: NVIDIA/TensorRT-LLM Clean-Room Algorithmic Adaptations
// ============================================================================
[[nodiscard]] constexpr uint32_t reuse_adjusted_compute(
    uint32_t chunk_size, uint32_t estimated_reusable, uint32_t remaining_len,
    bool is_first_chunk) noexcept {
  const uint32_t r = is_first_chunk ? std::min(estimated_reusable, remaining_len) : 0U;
  if (r == 0U || (r + chunk_size) < remaining_len) {
    return chunk_size;
  }
  return (remaining_len > r) ? (remaining_len - r) : 0U;
}

// Cap draft tokens on the final context chunk so they never force a new KV page allocation.
[[nodiscard]] constexpr uint32_t fit_draft_tokens_in_page(
    uint32_t chunk_size, uint32_t kv_page_size) noexcept {
  if (kv_page_size == 0U) return 0U;
  const uint32_t rem = chunk_size % kv_page_size;
  return (rem == 0U) ? 0U : (kv_page_size - rem);
}

// Never cache uncomputed tokens or the last token not yet written to KV cache.
[[nodiscard]] constexpr uint32_t kv_usable_reuse_cap(
    uint32_t unique_tokens, uint32_t context_cur_pos, uint32_t remaining_len) noexcept {
  const uint32_t u_mat = (remaining_len > 0U) ? std::min(unique_tokens, context_cur_pos) : unique_tokens;
  return (u_mat > 0U) ? (u_mat - 1U) : 0U;
}

// Round context_recompute_tail down to a KV page multiple (default 64) for DFlash hidden-state warmth.
[[nodiscard]] constexpr uint32_t context_recompute_tail_aligned(
    uint32_t tail_tokens, uint32_t kv_page_size = 64U) noexcept {
  return (kv_page_size == 0U) ? 0U : (tail_tokens / kv_page_size) * kv_page_size;
}

// Wave-tail idle-CU score in [0, 1): lower is better; cutoff disables Split-K for n >= 60 * 256 = 15,360.
inline constexpr uint32_t kTrtllmSplitKDisableN60Cu = 60U * 256U;  // 15,360
inline constexpr float kTrtllmWaveScoreSlack = 0.10f;

[[nodiscard]] constexpr bool trtllm_splitk_allowed_60cu(uint32_t n_cols) noexcept {
  return n_cols < kTrtllmSplitKDisableN60Cu;
}

[[nodiscard]] constexpr float trtllm_wave_tail_score(
    uint32_t m, uint32_t n, uint32_t tile_m, uint32_t tile_n,
    uint32_t split_k, uint32_t occ_per_cu, uint32_t num_cus = 60U) noexcept {
  if (tile_m == 0U || tile_n == 0U || occ_per_cu == 0U || num_cus == 0U) return 1.0f;
  const uint64_t g = static_cast<uint64_t>((m + tile_m - 1U) / tile_m) *
                     static_cast<uint64_t>((n + tile_n - 1U) / tile_n) *
                     static_cast<uint64_t>(split_k);
  const uint64_t w_cap = static_cast<uint64_t>(occ_per_cu) * static_cast<uint64_t>(num_cus);
  const uint64_t waves = (g + w_cap - 1ULL) / w_cap;
  return static_cast<float>(waves) - (static_cast<float>(g) / static_cast<float>(w_cap));
}

// Inclusive upper-bound batch-size draft schedule (e.g. B<=4 -> 3, B<=8 -> 2, B>=9 -> 0).
[[nodiscard]] constexpr uint32_t batch_keyed_draft_len(uint32_t total_batch_size) noexcept {
  if (total_batch_size <= 4U) return 3U;
  if (total_batch_size <= 8U) return 2U;
  return 0U;
}

// ============================================================================
// Track 7: Zen 5 (Ryzen 7 9700X) AVX-512 VNNI & L2/L3 Cache Tiling Profile
// ============================================================================
struct Zen5Avx512Profile {
  static constexpr uint32_t kVpdpbusdLatencyCyc = 3U;
  static constexpr float kVpdpbusdRecipThroughput = 0.50f;  // 2 ZMM instr/cycle on FP01
  static constexpr uint32_t kMinAccumChains = 6U;           // ceil(3 / 0.5) = 6 independent ZMMs
  static constexpr bool kHasVpdpbssd = false;               // Absent on Zen 5 (arrives in Zen 6)
  static constexpr uint32_t kL1dBytesPerCore = 48U * 1024U;
  static constexpr uint32_t kL2BytesPerCore = 1024U * 1024U;
  static constexpr uint32_t kL2TileBudgetBytes = 768U * 1024U;
  static constexpr uint32_t kL3SharedBytes = 32U * 1024U * 1024U;
  static constexpr uint32_t kL3HotExpertBudgetBytes = 24U * 1024U * 1024U;
  static constexpr uint32_t kDdr5NtaMinLines = 12U;         // 768 B (Little's Law @ 85ns, 10.7 GB/s/core)
  static constexpr uint32_t kDdr5NtaMaxLines = 16U;         // 1024 B
};

[[nodiscard]] constexpr uint32_t compute_zen5_l2_row_tile(
    uint32_t row_stride_bytes, uint32_t act_bytes_nt) noexcept {
  if (row_stride_bytes == 0U || act_bytes_nt >= Zen5Avx512Profile::kL2TileBudgetBytes) return 16U;
  const uint32_t avail = Zen5Avx512Profile::kL2TileBudgetBytes - act_bytes_nt;
  const uint32_t rows = (avail / row_stride_bytes / 16U) * 16U;
  return (rows >= 16U) ? rows : 16U;
}

// ============================================================================
// Track 8: Triton RDNA3 gfx11 LDS Pipeline & DeepSpeed FastGen SplitFuse
// ============================================================================
[[nodiscard]] constexpr bool triton_gfx1101_stages_fit_lds(
    uint32_t num_stages, uint32_t tile_a_bytes, uint32_t tile_b_bytes,
    uint32_t epilogue_lds_bytes = 0U, uint32_t lds_limit_bytes = 65536U) noexcept {
  const uint64_t total = static_cast<uint64_t>(num_stages) *
                         (static_cast<uint64_t>(tile_a_bytes) + static_cast<uint64_t>(tile_b_bytes)) +
                         static_cast<uint64_t>(epilogue_lds_bytes);
  return total <= static_cast<uint64_t>(lds_limit_bytes);
}

// DeepSpeed FastGen concavity equal-split smoothing: avoid tiny memory-bound tail chunks.
[[nodiscard]] constexpr uint32_t splitfuse_equal_chunk_tokens(
    uint32_t remaining_prompt_tokens, uint32_t avail_token_budget,
    uint32_t wmma_align = 16U) noexcept {
  if (remaining_prompt_tokens == 0U || avail_token_budget == 0U) return 0U;
  if (remaining_prompt_tokens <= avail_token_budget) return remaining_prompt_tokens;
  const uint32_t passes = (remaining_prompt_tokens + avail_token_budget - 1U) / avail_token_budget;
  const uint32_t raw_chunk = (remaining_prompt_tokens + passes - 1U) / passes;
  const uint32_t aligned = ((raw_chunk + wmma_align - 1U) / wmma_align) * wmma_align;
  return std::clamp(aligned, wmma_align, avail_token_budget);
}

// ============================================================================
// Track 9: FlashInfer Cascade Attention & Binary-Search Split-KV Planner
// ============================================================================
// Bandwidth-bound Cascade Attention break-even:
// (B - 1) * L_p * b_kv_bytes > 2 * B * (H_q / H_kv) * head_dim * 4
[[nodiscard]] constexpr bool cascade_attention_breakeven_ok(
    uint32_t batch_size, uint32_t shared_prefix_len, uint32_t kv_bytes_per_tok_head,
    uint32_t gqa_ratio, uint32_t head_dim = 128U) noexcept {
  if (batch_size <= 1U || shared_prefix_len == 0U) return false;
  const uint64_t saved_bytes = static_cast<uint64_t>(batch_size - 1U) *
                               static_cast<uint64_t>(shared_prefix_len) *
                               static_cast<uint64_t>(kv_bytes_per_tok_head);
  const uint64_t merge_bytes = 2ULL * static_cast<uint64_t>(batch_size) *
                               static_cast<uint64_t>(gqa_ratio) *
                               static_cast<uint64_t>(head_dim) * 4ULL;
  return saved_bytes > merge_bytes;
}

struct Base2LseMergeWeights {
  float w_a = 0.0f;
  float w_b = 0.0f;
  float lse_out_log2 = -std::numeric_limits<float>::infinity();
};

// FlashInfer state_t::merge in native base-2 domain (NaN-safe for -INFINITY).
[[nodiscard]] inline Base2LseMergeWeights flashinfer_base2_lse_merge(
    float s_a_log2, float s_b_log2) noexcept {
  Base2LseMergeWeights out{};
  const float s_max = (s_a_log2 > s_b_log2) ? s_a_log2 : s_b_log2;
  if (!std::isfinite(s_max)) return out;
  const float da = std::isfinite(s_a_log2) ? (s_a_log2 - s_max) : -std::numeric_limits<float>::infinity();
  const float db = std::isfinite(s_b_log2) ? (s_b_log2 - s_max) : -std::numeric_limits<float>::infinity();
  const float ea = (da > -126.0f) ? std::exp2(da) : 0.0f;
  const float eb = (db > -126.0f) ? std::exp2(db) : 0.0f;
  const float d = ea + eb;
  if (d > 0.0f) {
    out.w_a = ea / d;
    out.w_b = eb / d;
    out.lse_out_log2 = s_max + std::log2(d);
  }
  return out;
}

// FlashInfer PartitionPagedKVCacheBinarySearchMinNumPagePerBatch for 60 CUs.
[[nodiscard]] inline uint32_t partition_paged_kv_binary_search(
    const std::vector<uint32_t>& num_pages_per_req,
    uint32_t gdy_kv_heads,
    uint32_t page_size = 16U,
    uint32_t max_grid_size = 120U) noexcept {
  if (num_pages_per_req.empty() || gdy_kv_heads == 0U) return 1U;
  uint32_t max_pages = 1U;
  for (uint32_t p : num_pages_per_req) {
    if (p > max_pages) max_pages = p;
  }
  const uint32_t min_pages = std::max<uint32_t>(1U, (page_size > 0U) ? (128U / page_size) : 1U);
  if (min_pages >= max_pages) return max_pages;
  uint32_t lo = min_pages;
  uint32_t hi = max_pages;
  while (lo < hi) {
    const uint32_t mid = lo + (hi - lo) / 2U;
    uint64_t total_blocks = 0ULL;
    for (uint32_t p : num_pages_per_req) {
      total_blocks += static_cast<uint64_t>((p + mid - 1U) / mid) * gdy_kv_heads;
    }
    if (total_blocks <= static_cast<uint64_t>(max_grid_size)) {
      hi = mid;
    } else {
      lo = mid + 1U;
    }
  }
  return lo;
}

// ============================================================================
// Track 10: XGrammar & llguidance Constrained Decoding Primitives
// ============================================================================
enum class AdaptiveMaskStoreType : uint8_t {
  kAcceptedSparse = 0,   // |A| < 1000 && |A| <= |R|
  kRejectedSparse = 1,   // |R| < 1000 && |R| < |A|
  kAcceptedBitset = 2    // |A| >= 1000 && |R| >= 1000
};

inline constexpr uint32_t kXgrammarBitsetThreshold = 1000U;
inline constexpr uint32_t kLlguidanceMaxHealTokens = 4U;
inline constexpr uint32_t kLlguidanceMaxHealBytes = 7U;

[[nodiscard]] constexpr AdaptiveMaskStoreType select_adaptive_mask_store(
    uint32_t num_accepted, uint32_t num_rejected) noexcept {
  if (num_accepted >= kXgrammarBitsetThreshold && num_rejected >= kXgrammarBitsetThreshold) {
    return AdaptiveMaskStoreType::kAcceptedBitset;
  }
  return (num_accepted <= num_rejected) ? AdaptiveMaskStoreType::kAcceptedSparse
                                        : AdaptiveMaskStoreType::kRejectedSparse;
}

// 3-way uint32_t word bitmask application matching XGrammar LogitsBitmaskKernel:
// word == 0xFFFFFFFF -> skip (0 writes); word == 0 -> blind -inf fill; else partial mask.
inline void apply_uint32_bitmask_3way(
    float* logits, const uint32_t* bitmask_words, size_t vocab_size) noexcept {
  if (logits == nullptr || bitmask_words == nullptr || vocab_size == 0U) return;
  const float neg_inf = -std::numeric_limits<float>::infinity();
  const size_t full_words = vocab_size >> 5U;
  for (size_t w = 0U; w < full_words; ++w) {
    const uint32_t mask = bitmask_words[w];
    if (mask == 0xFFFFFFFFU) continue;
    float* dst = logits + (w << 5U);
    if (mask == 0U) {
      for (int b = 0; b < 32; ++b) dst[b] = neg_inf;
      continue;
    }
    uint32_t inv = ~mask;
    while (inv != 0U) {
      const int bit = __builtin_ctz(inv);
      dst[bit] = neg_inf;
      inv &= (inv - 1U);
    }
  }
  const size_t tail_base = full_words << 5U;
  if (tail_base < vocab_size) {
    const uint32_t mask = bitmask_words[full_words];
    for (size_t i = tail_base; i < vocab_size; ++i) {
      if (((mask >> (i - tail_base)) & 1U) == 0U) logits[i] = neg_inf;
    }
  }
}

// XGrammar / llguidance prefix-healing pop rule: drop trailing forced token if it is a strict
// prefix of a longer valid ordinary token to avoid non-canonical tokenization traps.
inline void heal_jump_forward_tokens(std::vector<int32_t>& forced_tokens, bool last_is_prefix) {
  if (last_is_prefix && !forced_tokens.empty()) {
    forced_tokens.pop_back();
  }
}

}  // namespace strata::core::ext_wave2
