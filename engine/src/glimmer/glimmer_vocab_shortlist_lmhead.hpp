#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Phase 8: Fused Tiled LM-Head + Online Top-K Reducer
// & Two-Stage Confidence-Gated Vocab Shortlist
//
// Target geometry (Meta Muse Glimmer 1.5 30B, RX 7800 XT gfx1101, 624 GB/s):
//   - vocab_size  = 202,048 (200,000 BPE + 2,048 special)
//   - hidden_size = 6,656   (26 Q6_K super-blocks of 256 -> 5,460 B/row)
//   - Q6_K weight = 1,103,182,080 B (~1.10 GB; ~1.77-2.06 ms/tok on RX 7800 XT)
//   - Naive FP32 logits VRAM buffer eliminated:
//       * M = 1  :    808,192 B (~0.81 MB)
//       * M = 16 : 12,931,072 B (~12.93 MB)
//
// Components:
//   1. Fused Tiled LM-Head + Online Top-K Reducer (tiled_lmhead_topk_f32)
//   2. Two-Stage Confidence-Gated Vocab Shortlist (VocabShortlistIndex +
//      score_shortlist_with_exact_fallback)
//   3. Bandwidth & Latency Estimator (LmHeadSavingsReport)
// ============================================================================

#include "glimmer_config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace strata::glimmer::lmhead {

// ============================================================================
// Architecture & Format Constants
// ============================================================================
static constexpr uint32_t kDefaultVocabSize = GlimmerConfig::kVocabSize;   // 202,048
static constexpr uint32_t kDefaultHiddenSize = GlimmerConfig::kHiddenSize; // 6,656
static constexpr uint32_t kDefaultTileSize = 4096U;
static constexpr uint32_t kMaxTopK = 64U;
static constexpr uint32_t kMaxShortlistCapacity = 16384U;

static constexpr uint32_t kQ6KSuperBlockElems = 256U;
static constexpr uint32_t kQ6KSuperBlockBytes = 210U;
static constexpr uint32_t kQ6KRowBytes =
    (kDefaultHiddenSize / kQ6KSuperBlockElems) * kQ6KSuperBlockBytes; // 5,460 B
static constexpr uint64_t kQ6KWeightBytes =
    static_cast<uint64_t>(kDefaultVocabSize) * static_cast<uint64_t>(kQ6KRowBytes);
static constexpr double kRx7800XtPeakBandwidthGbS = 624.0;

static_assert((kDefaultHiddenSize % kQ6KSuperBlockElems) == 0U,
              "hidden_size must be a multiple of Q6_K super-block size (256)");
static_assert(kQ6KRowBytes == 5460U, "Q6_K LM-head row size must be 5,460 bytes");

// Wave s11p57: GSQ-RCO LM-head row byte calculator (IQ4_XS=136B, IQ3_S/Q3_K=110B, Q4_K=144B, Q6_K=210B).
[[nodiscard]] constexpr uint32_t lmhead_row_bytes_for_ggml_type(
    uint32_t ggml_type_id,
    uint32_t hidden_size = kDefaultHiddenSize) noexcept {
  if (hidden_size == 0U || (hidden_size % 256U) != 0U) return 0U;
  uint32_t bb = 0U;
  switch (ggml_type_id) {
    case 11U: bb = 110U; break;  // Q3_K
    case 12U: bb = 144U; break;  // Q4_K
    case 14U: bb = 210U; break;  // Q6_K
    case 21U: bb = 110U; break;  // IQ3_S
    case 23U: bb = 136U; break;  // IQ4_XS
    default: return 0U;
  }
  return (hidden_size / 256U) * bb;
}
static_assert(lmhead_row_bytes_for_ggml_type(23U) == 3536U, "IQ4_XS LM-head row size must be 3,536 bytes");
static_assert(lmhead_row_bytes_for_ggml_type(21U) == 2860U, "IQ3_S LM-head row size must be 2,860 bytes");
static_assert(lmhead_row_bytes_for_ggml_type(11U) == 2860U, "Q3_K LM-head row size must be 2,860 bytes");

// ============================================================================
// Numeric & Ordering Helpers
// ============================================================================
[[nodiscard]] inline float sanitize_logit_f32(float x) noexcept {
  // Wave s11p38: guard both NaN and +Inf so a non-finite overflow cannot hijack top-k.
  if (std::isnan(x) || (std::isinf(x) && x > 0.0f)) {
    return -std::numeric_limits<float>::infinity();
  }
  return x;
}

[[nodiscard]] inline float apply_glimmer_softcap(float raw_logit,
                                                 float output_multiplier,
                                                 float softcap) noexcept {
  const float scaled = sanitize_logit_f32(raw_logit * output_multiplier);
  if (softcap > 0.0f && std::isfinite(softcap)) {
    return softcap * std::tanh(scaled / softcap);
  }
  return scaled;
}

[[nodiscard]] inline float dot_row_f32(const float* x,
                                       const float* w_row,
                                       uint32_t hidden_size) noexcept {
  // Wave s11p38: 4-accumulator AVX2+FMA FP32 dot product (32 floats/iter) with scalar tail.
  uint32_t j = 0U;
  float acc = 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
  __m256 v0 = _mm256_setzero_ps();
  __m256 v1 = _mm256_setzero_ps();
  __m256 v2 = _mm256_setzero_ps();
  __m256 v3 = _mm256_setzero_ps();
  for (; j + 32U <= hidden_size; j += 32U) {
    v0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + j), _mm256_loadu_ps(w_row + j), v0);
    v1 = _mm256_fmadd_ps(_mm256_loadu_ps(x + j + 8U), _mm256_loadu_ps(w_row + j + 8U), v1);
    v2 = _mm256_fmadd_ps(_mm256_loadu_ps(x + j + 16U), _mm256_loadu_ps(w_row + j + 16U), v2);
    v3 = _mm256_fmadd_ps(_mm256_loadu_ps(x + j + 24U), _mm256_loadu_ps(w_row + j + 24U), v3);
  }
  __m256 vs = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
  for (; j + 8U <= hidden_size; j += 8U) {
    vs = _mm256_fmadd_ps(_mm256_loadu_ps(x + j), _mm256_loadu_ps(w_row + j), vs);
  }
  __m128 hi = _mm256_extractf128_ps(vs, 1);
  __m128 lo = _mm256_castps256_ps128(vs);
  __m128 sum4 = _mm_add_ps(lo, hi);
  sum4 = _mm_add_ps(sum4, _mm_movehl_ps(sum4, sum4));
  sum4 = _mm_add_ss(sum4, _mm_shuffle_ps(sum4, sum4, 1));
  acc = _mm_cvtss_f32(sum4);
#else
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (; j + 4U <= hidden_size; j += 4U) {
    acc0 += x[j] * w_row[j];
    acc1 += x[j + 1U] * w_row[j + 1U];
    acc2 += x[j + 2U] * w_row[j + 2U];
    acc3 += x[j + 3U] * w_row[j + 3U];
  }
  acc = (acc0 + acc1) + (acc2 + acc3);
#endif
  for (; j < hidden_size; ++j) {
    acc += x[j] * w_row[j];
  }
  return sanitize_logit_f32(acc);
}

// ============================================================================
// Component 1: Online Fixed-Size Top-K Buffer & Tiled LM-Head Reducer
// ============================================================================
struct TopKCandidate {
  int32_t token_id = -1;
  float logit = -std::numeric_limits<float>::infinity();
};

// Strict weak ordering: higher logit wins; smaller token_id breaks ties.
[[nodiscard]] inline bool candidate_better(const TopKCandidate& a,
                                           const TopKCandidate& b) noexcept {
  if (a.logit != b.logit) {
    return a.logit > b.logit;
  }
  if (a.token_id < 0) {
    return false;
  }
  if (b.token_id < 0) {
    return true;
  }
  return a.token_id < b.token_id;
}

// Fixed-size stack-allocated min-heap tracking the top K candidates (K <= 64).
// The root items[0] is always the worst candidate among the kept K items,
// enabling O(1) rejection for the vast majority of vocabulary rows.
struct TopKBuffer {
  std::array<TopKCandidate, kMaxTopK> items{};
  uint32_t capacity = 0U;
  uint32_t count = 0U;
  bool sorted = false;

  void reset(uint32_t k) noexcept {
    capacity = std::clamp(k, 1U, kMaxTopK);
    count = 0U;
    sorted = false;
    for (uint32_t i = 0; i < capacity; ++i) {
      items[i] = TopKCandidate{};
    }
  }

  void consider(int32_t token_id, float logit) noexcept {
    if (capacity == 0U || token_id < 0) {
      return;
    }
    const TopKCandidate cand{token_id, sanitize_logit_f32(logit)};

    if (count < capacity) {
      sorted = false;
      items[count] = cand;
      sift_up(count);
      ++count;
      return;
    }

    // Min-heap root is the worst element currently retained.
    if (candidate_better(cand, items[0])) {
      sorted = false;
      items[0] = cand;
      sift_down(0U);
    }
  }

  void finalize_sorted() noexcept {
    if (sorted) {
      return;
    }
    std::sort(items.begin(),
              items.begin() + static_cast<std::ptrdiff_t>(count),
              candidate_better);
    sorted = true;
  }

  [[nodiscard]] int32_t argmax_token_id() const noexcept {
    if (count == 0U) {
      return -1;
    }
    if (sorted) {
      return items[0].token_id;
    }
    uint32_t best = 0U;
    for (uint32_t i = 1U; i < count; ++i) {
      if (candidate_better(items[i], items[best])) {
        best = i;
      }
    }
    return items[best].token_id;
  }

  [[nodiscard]] float top1_logit() const noexcept {
    if (count == 0U) {
      return -std::numeric_limits<float>::infinity();
    }
    if (sorted) {
      return items[0].logit;
    }
    uint32_t best = 0U;
    for (uint32_t i = 1U; i < count; ++i) {
      if (candidate_better(items[i], items[best])) {
        best = i;
      }
    }
    return items[best].logit;
  }

 private:
  void sift_up(uint32_t idx) noexcept {
    while (idx > 0U) {
      const uint32_t parent = (idx - 1U) / 2U;
      // Keep the WORST element at the root of the min-heap.
      if (candidate_better(items[parent], items[idx])) {
        std::swap(items[parent], items[idx]);
        idx = parent;
      } else {
        break;
      }
    }
  }

  void sift_down(uint32_t idx) noexcept {
    for (;;) {
      const uint32_t left = 2U * idx + 1U;
      const uint32_t right = left + 1U;
      uint32_t worst = idx;
      if (left < count && candidate_better(items[worst], items[left])) {
        worst = left;
      }
      if (right < count && candidate_better(items[worst], items[right])) {
        worst = right;
      }
      if (worst == idx) {
        break;
      }
      std::swap(items[idx], items[worst]);
      idx = worst;
    }
  }
};

struct LmHeadEvalConfig {
  uint32_t vocab_size = kDefaultVocabSize;
  uint32_t hidden_size = kDefaultHiddenSize;
  uint32_t tile_size = kDefaultTileSize;
  uint32_t top_k = 16U;
  float output_multiplier = GlimmerConfig::kOutputMultiplier;
  float final_logit_softcap = GlimmerConfig::kFinalLogitSoftcap;
  bool apply_softcap = false;
};

struct TiledLmHeadStats {
  uint32_t num_tokens = 0U;
  uint32_t tiles_processed = 0U;
  uint64_t rows_scored = 0U;
  uint64_t avoided_logits_bytes = 0U;
  bool valid = false;
};

// Computes exact Top-K logits (and optional argmax) for a batch of num_tokens
// hidden vectors without allocating or writing a [num_tokens, vocab_size] FP32
// logits buffer.
[[nodiscard]] inline TiledLmHeadStats tiled_lmhead_topk_f32(
    std::span<const float> hidden,
    std::span<const float> weight,
    uint32_t num_tokens,
    const LmHeadEvalConfig& cfg,
    std::span<TopKBuffer> out_topk,
    std::span<int32_t> out_argmax = {}) noexcept {
  TiledLmHeadStats stats{};
  if (num_tokens == 0U || cfg.vocab_size == 0U || cfg.hidden_size == 0U ||
      cfg.tile_size == 0U || cfg.top_k == 0U || cfg.top_k > kMaxTopK) {
    return stats;
  }

  const size_t required_hidden =
      static_cast<size_t>(num_tokens) * static_cast<size_t>(cfg.hidden_size);
  const size_t required_weight =
      static_cast<size_t>(cfg.vocab_size) * static_cast<size_t>(cfg.hidden_size);
  if (hidden.size() < required_hidden || weight.size() < required_weight ||
      out_topk.size() < num_tokens) {
    return stats;
  }
  if (!out_argmax.empty() && out_argmax.size() < num_tokens) {
    return stats;
  }

  for (uint32_t t = 0U; t < num_tokens; ++t) {
    out_topk[t].reset(cfg.top_k);
  }

  // Tile across the vocabulary so weight rows stay cache-hot while per-token
  // online Top-K heaps remain in registers/L1.
  for (uint32_t v0 = 0U; v0 < cfg.vocab_size; v0 += cfg.tile_size) {
    const uint32_t v1 = std::min(v0 + cfg.tile_size, cfg.vocab_size);
    ++stats.tiles_processed;

    for (uint32_t v = v0; v < v1; ++v) {
      const float* w_row =
          weight.data() + static_cast<size_t>(v) * static_cast<size_t>(cfg.hidden_size);
      const int32_t token_id = static_cast<int32_t>(v);

      for (uint32_t t = 0U; t < num_tokens; ++t) {
        const float* x_row =
            hidden.data() + static_cast<size_t>(t) * static_cast<size_t>(cfg.hidden_size);
        float logit = dot_row_f32(x_row, w_row, cfg.hidden_size);
        if (cfg.apply_softcap) {
          logit = apply_glimmer_softcap(
              logit, cfg.output_multiplier, cfg.final_logit_softcap);
        }
        out_topk[t].consider(token_id, logit);
      }
      ++stats.rows_scored;
    }
  }

  for (uint32_t t = 0U; t < num_tokens; ++t) {
    out_topk[t].finalize_sorted();
    if (!out_argmax.empty()) {
      out_argmax[t] = out_topk[t].items[0].token_id;
    }
  }

  stats.num_tokens = num_tokens;
  stats.avoided_logits_bytes = static_cast<uint64_t>(num_tokens) *
                               static_cast<uint64_t>(cfg.vocab_size) *
                               sizeof(float);
  stats.valid = true;
  return stats;
}

// ============================================================================
// Component 2: Two-Stage Confidence-Gated Vocab Shortlist
// ============================================================================
class VocabShortlistIndex {
 public:
  explicit VocabShortlistIndex(uint32_t vocab_size = kDefaultVocabSize,
                               uint32_t max_capacity = kMaxShortlistCapacity)
      : vocab_size_(vocab_size),
        max_capacity_(std::min(max_capacity, kMaxShortlistCapacity)),
        seen_bits_((static_cast<size_t>(vocab_size) + 63U) / 64U, 0ULL) {
    ids_.reserve(max_capacity_);
  }

  void clear() noexcept {
    for (const int32_t id : ids_) {
      if (id >= 0 && static_cast<uint32_t>(id) < vocab_size_) {
        const uint32_t u = static_cast<uint32_t>(id);
        seen_bits_[u >> 6U] &= ~(1ULL << (u & 63U));
      }
    }
    ids_.clear();
  }

  bool add_token(int32_t token_id) {
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= vocab_size_) {
      return false;
    }
    if (ids_.size() >= max_capacity_) {
      return false;
    }
    const uint32_t u = static_cast<uint32_t>(token_id);
    const size_t word_idx = static_cast<size_t>(u >> 6U);
    const uint64_t mask = 1ULL << (u & 63U);
    if ((seen_bits_[word_idx] & mask) != 0ULL) {
      return false;
    }
    seen_bits_[word_idx] |= mask;
    ids_.push_back(token_id);
    return true;
  }

  uint32_t add_tokens(std::span<const int32_t> tokens) {
    uint32_t added = 0U;
    for (const int32_t id : tokens) {
      if (ids_.size() >= max_capacity_) {
        break;
      }
      if (add_token(id)) {
        ++added;
      }
    }
    return added;
  }

  // Rebuilds the shortlist with priority order: draft -> recent -> hot.
  // All duplicates and out-of-range IDs are discarded; total <= max_capacity.
  void build_from_sources(std::span<const int32_t> hot_tokens,
                          std::span<const int32_t> recent_tokens,
                          std::span<const int32_t> draft_tokens) {
    clear();
    (void)add_tokens(draft_tokens);
    (void)add_tokens(recent_tokens);
    (void)add_tokens(hot_tokens);
  }

  [[nodiscard]] bool contains(int32_t token_id) const noexcept {
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= vocab_size_) {
      return false;
    }
    const uint32_t u = static_cast<uint32_t>(token_id);
    return (seen_bits_[u >> 6U] & (1ULL << (u & 63U))) != 0ULL;
  }

  [[nodiscard]] std::span<const int32_t> token_ids() const noexcept {
    return ids_;
  }

  [[nodiscard]] uint32_t size() const noexcept {
    return static_cast<uint32_t>(ids_.size());
  }

  [[nodiscard]] uint32_t capacity() const noexcept {
    return max_capacity_;
  }

  [[nodiscard]] uint32_t vocab_size() const noexcept {
    return vocab_size_;
  }

  [[nodiscard]] double coverage_fraction() const noexcept {
    if (vocab_size_ == 0U) {
      return 0.0;
    }
    return static_cast<double>(ids_.size()) / static_cast<double>(vocab_size_);
  }

 private:
  uint32_t vocab_size_ = kDefaultVocabSize;
  uint32_t max_capacity_ = kMaxShortlistCapacity;
  std::vector<uint64_t> seen_bits_{};
  std::vector<int32_t> ids_{};
};

struct ShortlistGateConfig {
  LmHeadEvalConfig eval{};
  float min_top1_margin = 1.5f;
  float min_top1_logit = -std::numeric_limits<float>::infinity();
  float min_top1_prob = 0.0f;
  bool force_exact_when_shortlist_too_small = true;
};

struct ShortlistScoreResult {
  TopKBuffer topk{};
  int32_t argmax_token_id = -1;
  float top1_logit = -std::numeric_limits<float>::infinity();
  float top2_logit = -std::numeric_limits<float>::infinity();
  float top1_margin = 0.0f;
  float shortlist_top1_prob = 0.0f;
  bool shortlist_accepted = false;
  bool fell_back_to_exact = false;
  uint32_t shortlist_rows_scored = 0U;
  uint64_t total_rows_scored = 0U;
  bool valid = false;
};

// Stage 1: scores only the deduplicated shortlist candidate rows and tracks
//          online Top-K + online softmax denominator (zero heap allocation).
// Stage 2: accepts if confidence gates (margin, logit floor, softmax prob)
//          all pass; otherwise automatically runs exact full-vocab tiled Top-K.
[[nodiscard]] inline ShortlistScoreResult score_shortlist_with_exact_fallback(
    std::span<const float> hidden_row,
    std::span<const float> weight,
    const VocabShortlistIndex& shortlist,
    const ShortlistGateConfig& gate) noexcept {
  ShortlistScoreResult res{};
  const LmHeadEvalConfig& cfg = gate.eval;

  if (cfg.vocab_size == 0U || cfg.hidden_size == 0U || cfg.tile_size == 0U ||
      cfg.top_k == 0U || cfg.top_k > kMaxTopK) {
    return res;
  }

  const size_t required_weight =
      static_cast<size_t>(cfg.vocab_size) * static_cast<size_t>(cfg.hidden_size);
  if (hidden_row.size() < cfg.hidden_size || weight.size() < required_weight) {
    return res;
  }

  const auto ids = shortlist.token_ids();
  const uint32_t min_rows = std::max(2U, cfg.top_k);
  const bool shortlist_too_small =
      gate.force_exact_when_shortlist_too_small && (ids.size() < min_rows);

  if (!ids.empty() && !shortlist_too_small) {
    res.topk.reset(cfg.top_k);
    double online_max = -std::numeric_limits<double>::infinity();
    double online_sum_exp = 0.0;

    for (const int32_t token_id : ids) {
      if (token_id < 0 || static_cast<uint32_t>(token_id) >= cfg.vocab_size) {
        continue;
      }
      const float* w_row = weight.data() + static_cast<size_t>(token_id) *
                                               static_cast<size_t>(cfg.hidden_size);
      float logit = dot_row_f32(hidden_row.data(), w_row, cfg.hidden_size);
      if (cfg.apply_softcap) {
        logit = apply_glimmer_softcap(
            logit, cfg.output_multiplier, cfg.final_logit_softcap);
      }
      res.topk.consider(token_id, logit);

      const double dlogit = static_cast<double>(logit);
      if (std::isfinite(dlogit)) {
        if (dlogit > online_max) {
          if (std::isfinite(online_max)) {
            online_sum_exp *= std::exp(online_max - dlogit);
          } else {
            online_sum_exp = 0.0;
          }
          online_max = dlogit;
          online_sum_exp += 1.0;
        } else {
          online_sum_exp += std::exp(dlogit - online_max);
        }
      }
      ++res.shortlist_rows_scored;
    }

    res.total_rows_scored = static_cast<uint64_t>(res.shortlist_rows_scored);
    res.topk.finalize_sorted();

    if (res.topk.count >= 1U) {
      res.argmax_token_id = res.topk.items[0].token_id;
      res.top1_logit = res.topk.items[0].logit;
    }
    if (res.topk.count >= 2U) {
      res.top2_logit = res.topk.items[1].logit;
      res.top1_margin = (std::isfinite(res.top1_logit) && std::isfinite(res.top2_logit))
                            ? (res.top1_logit - res.top2_logit)
                            : 0.0f;
    } else {
      res.top2_logit = -std::numeric_limits<float>::infinity();
      res.top1_margin = 0.0f;
    }

    if (online_sum_exp > 0.0 && std::isfinite(online_sum_exp)) {
      res.shortlist_top1_prob = static_cast<float>(1.0 / online_sum_exp);
    }

    const bool finite_ok = std::isfinite(res.top1_logit) &&
                           std::isfinite(res.top1_margin) &&
                           online_sum_exp > 0.0 &&
                           std::isfinite(online_sum_exp);
    const bool margin_ok = res.top1_margin >= gate.min_top1_margin;
    const bool logit_ok = res.top1_logit >= gate.min_top1_logit;
    const bool prob_ok = res.shortlist_top1_prob >= gate.min_top1_prob;

    if (finite_ok && res.shortlist_rows_scored >= min_rows && margin_ok && logit_ok && prob_ok) {
      res.shortlist_accepted = true;
      res.fell_back_to_exact = false;
      res.valid = true;
      return res;
    }
  }

  // Exact full-vocabulary fallback: guarantees 0 quality loss when uncertain.
  std::span<TopKBuffer> out_span(&res.topk, 1U);
  const TiledLmHeadStats exact_stats = tiled_lmhead_topk_f32(
      hidden_row.first(cfg.hidden_size), weight, 1U, cfg, out_span);
  if (!exact_stats.valid) {
    return res;
  }

  res.shortlist_accepted = false;
  res.fell_back_to_exact = true;
  res.shortlist_top1_prob = 0.0f;
  res.total_rows_scored += exact_stats.rows_scored;
  res.argmax_token_id = res.topk.items[0].token_id;
  res.top1_logit = res.topk.items[0].logit;
  res.top2_logit = (res.topk.count >= 2U)
                       ? res.topk.items[1].logit
                       : -std::numeric_limits<float>::infinity();
  res.top1_margin = (res.topk.count >= 2U && std::isfinite(res.top1_logit) &&
                     std::isfinite(res.top2_logit))
                        ? (res.top1_logit - res.top2_logit)
                        : 0.0f;
  res.valid = true;
  return res;
}

// ============================================================================
// Component 3: Bandwidth & Latency Estimator (RX 7800 XT, 624 GB/s GDDR6)
// ============================================================================
struct LmHeadHardwareSpec {
  double peak_vram_bw_gb_s = kRx7800XtPeakBandwidthGbS;
  uint32_t vocab_size = kDefaultVocabSize;
  uint32_t hidden_size = kDefaultHiddenSize;
  uint32_t weight_row_bytes = kQ6KRowBytes;
  uint32_t logit_bytes = static_cast<uint32_t>(sizeof(float));
  double kernel_launch_overhead_us = 4.0;
};

struct LmHeadSavingsReport {
  uint32_t num_tokens = 1U;
  uint32_t vocab_size = kDefaultVocabSize;
  uint32_t shortlist_size = 0U;
  uint32_t top_k = 16U;

  uint64_t weight_total_bytes = 0U;
  uint64_t shortlist_weight_bytes = 0U;
  uint64_t naive_logits_vram_write_bytes = 0U;
  uint64_t naive_logits_vram_read_bytes = 0U;
  uint64_t tiled_topk_output_bytes = 0U;
  uint64_t avoided_logits_bytes = 0U;

  double naive_total_bytes = 0.0;
  double tiled_total_bytes = 0.0;
  double shortlist_hit_total_bytes = 0.0;

  double naive_latency_ms = 0.0;
  double tiled_latency_ms = 0.0;
  double shortlist_hit_latency_ms = 0.0;
  double shortlist_fallback_latency_ms = 0.0;
  double expected_latency_ms = 0.0;

  double tiled_speedup_vs_naive = 1.0;
  double shortlist_hit_speedup_vs_naive = 1.0;
  double expected_speedup_vs_naive = 1.0;
};

[[nodiscard]] constexpr uint64_t q6k_lmhead_bytes(uint32_t vocab_size,
                                                  uint32_t hidden_size) noexcept {
  const uint64_t blocks_per_row =
      (static_cast<uint64_t>(hidden_size) + kQ6KSuperBlockElems - 1ULL) /
      kQ6KSuperBlockElems;
  return static_cast<uint64_t>(vocab_size) * blocks_per_row * kQ6KSuperBlockBytes;
}

[[nodiscard]] inline LmHeadSavingsReport estimate_lmhead_savings(
    uint32_t num_tokens,
    uint32_t shortlist_size,
    uint32_t top_k,
    double expected_hit_rate = 0.70,
    const LmHeadHardwareSpec& hw = {}) noexcept {
  LmHeadSavingsReport r{};
  const uint32_t m = std::max(1U, num_tokens);
  const uint32_t k = std::clamp(top_k, 1U, kMaxTopK);
  const uint32_t s = std::min(shortlist_size, hw.vocab_size);
  const double hit = std::isfinite(expected_hit_rate)
                         ? std::clamp(expected_hit_rate, 0.0, 1.0)
                         : 0.0;
  const double bw_bytes_per_ms =
      std::max(1e-9, hw.peak_vram_bw_gb_s * 1e6); // GB/s -> bytes/ms
  const double launch_ms = hw.kernel_launch_overhead_us * 1e-3;

  r.num_tokens = m;
  r.vocab_size = hw.vocab_size;
  r.shortlist_size = s;
  r.top_k = k;

  r.weight_total_bytes =
      static_cast<uint64_t>(hw.vocab_size) * static_cast<uint64_t>(hw.weight_row_bytes);
  r.shortlist_weight_bytes =
      static_cast<uint64_t>(s) * static_cast<uint64_t>(hw.weight_row_bytes);

  const uint64_t act_read_bytes =
      static_cast<uint64_t>(m) * static_cast<uint64_t>(hw.hidden_size) * sizeof(uint16_t);
  r.naive_logits_vram_write_bytes =
      static_cast<uint64_t>(m) * static_cast<uint64_t>(hw.vocab_size) * hw.logit_bytes;
  r.naive_logits_vram_read_bytes = r.naive_logits_vram_write_bytes;
  r.tiled_topk_output_bytes =
      static_cast<uint64_t>(m) * static_cast<uint64_t>(k) * sizeof(TopKCandidate);

  const uint64_t naive_roundtrip =
      r.naive_logits_vram_write_bytes + r.naive_logits_vram_read_bytes;
  r.avoided_logits_bytes =
      (naive_roundtrip > r.tiled_topk_output_bytes)
          ? (naive_roundtrip - r.tiled_topk_output_bytes)
          : 0U;

  // Naive: LM-head GEMV (write FP32 logits) + separate Top-K/sampler kernel (read FP32 logits)
  r.naive_total_bytes =
      static_cast<double>(r.weight_total_bytes + act_read_bytes + naive_roundtrip +
                          r.tiled_topk_output_bytes);
  // Tiled fused: single kernel reads weights once and emits only Top-K candidates
  r.tiled_total_bytes =
      static_cast<double>(r.weight_total_bytes + act_read_bytes +
                          r.tiled_topk_output_bytes);
  // Shortlist hit: single kernel reads only shortlist weight rows and emits Top-K
  r.shortlist_hit_total_bytes =
      static_cast<double>(r.shortlist_weight_bytes + act_read_bytes +
                          r.tiled_topk_output_bytes);

  r.naive_latency_ms = (r.naive_total_bytes / bw_bytes_per_ms) + 2.0 * launch_ms;
  r.tiled_latency_ms = (r.tiled_total_bytes / bw_bytes_per_ms) + launch_ms;
  r.shortlist_hit_latency_ms =
      (r.shortlist_hit_total_bytes / bw_bytes_per_ms) + launch_ms;
  r.shortlist_fallback_latency_ms =
      r.shortlist_hit_latency_ms + r.tiled_latency_ms;
  r.expected_latency_ms = hit * r.shortlist_hit_latency_ms +
                          (1.0 - hit) * r.shortlist_fallback_latency_ms;

  r.tiled_speedup_vs_naive =
      (r.tiled_latency_ms > 0.0) ? (r.naive_latency_ms / r.tiled_latency_ms) : 1.0;
  r.shortlist_hit_speedup_vs_naive =
      (r.shortlist_hit_latency_ms > 0.0)
          ? (r.naive_latency_ms / r.shortlist_hit_latency_ms)
          : 1.0;
  r.expected_speedup_vs_naive =
      (r.expected_latency_ms > 0.0)
          ? (r.naive_latency_ms / r.expected_latency_ms)
          : 1.0;

  return r;
}

} // namespace strata::glimmer::lmhead
