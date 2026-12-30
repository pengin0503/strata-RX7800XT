#pragma once
// ============================================================================
// Meta Muse Glimmer 1.5 30B — Tiled Online-Softmax FlashAttention-2 Prefill
// Engine (Br=64, Bc=32) with Hybrid SWA-4096 + Global NoPE + Per-Head
// sigmoid(attn_gate) Fusion.
//
// Drop-in C++20 header (namespace strata::glimmer::flash_prefill).
// Zero GPU/CUDA/HIP dependencies; compiles cleanly under:
//   g++ -std=c++20 -O2 -Wall -Wextra -Wconversion -Werror
//
// Tensor layouts (contiguous row-major FP32):
//   Q         : [seq_q,  num_q_heads,  head_dim]
//   K         : [seq_kv, num_kv_heads, head_dim]
//   V         : [seq_kv, num_kv_heads, head_dim]
//   attn_gate : [seq_q,  num_q_heads] (optional; pass empty span to skip)
//   Out       : [seq_q,  num_q_heads,  head_dim]
//
// Glimmer 1.5 30B defaults:
//   head_dim = 128, num_q_heads = 32, num_kv_heads = 2 (16:1 GQA),
//   Br = 64, Bc = 32, swa_window = 4096, attn_scale = 3.87 / sqrt(128).
// ============================================================================

#include "glimmer_config.hpp"

#include <algorithm>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace strata::glimmer::flash_prefill {

inline constexpr size_t kRdna3LdsBudgetBytes = 32768U;  // 32 KiB/WG RDNA3 gfx1101 LDS cap
inline constexpr uint32_t kDefaultBr = 64U;
inline constexpr uint32_t kDefaultBc = 32U;
inline constexpr uint32_t kDefaultSwaWindow = GlimmerConfig::kSwaWindow;

// ============================================================================
// Configuration & RDNA3 LDS Estimation
// ============================================================================
struct FlashPrefillConfig {
  uint32_t br = kDefaultBr;
  uint32_t bc = kDefaultBc;
  uint32_t head_dim = GlimmerConfig::kHeadDim;        // 128
  uint32_t num_q_heads = GlimmerConfig::kNumQHeads;   // 32
  uint32_t num_kv_heads = GlimmerConfig::kNumKvHeads; // 2 (GQA 16:1)
  uint32_t swa_window = kDefaultSwaWindow;            // 4096 (hybrid SWA-4096)
  bool is_global_layer = false;                       // true = Global NoPE
  bool apply_attn_gate = true;                        // Out *= sigmoid(gate)
  bool causal = true;                                 // k_pos <= q_pos
  float attn_scale = GlimmerConfig::kAttnScale;       // 3.87 / sqrt(128)

  [[nodiscard]] constexpr uint32_t gqa_group_size() const noexcept {
    return (num_kv_heads > 0U) ? (num_q_heads / num_kv_heads) : 0U;
  }

  [[nodiscard]] constexpr bool is_valid() const noexcept {
    return br > 0U && bc > 0U && head_dim > 0U && num_q_heads > 0U &&
           num_kv_heads > 0U && (num_q_heads % num_kv_heads == 0U) &&
           attn_scale > 0.0f && std::isfinite(attn_scale);
  }
};

struct FlashPrefillLdsBreakdown {
  size_t k_tile_bytes = 0U;     // FP16/BF16 staged K tile [Bc, D]
  size_t v_tile_bytes = 0U;     // FP16/BF16 staged V tile [Bc, D]
  size_t s_tile_bytes = 0U;     // FP32 score scratch [Br, Bc]
  size_t row_stats_bytes = 0U;  // FP32 online-softmax (m_i, l_i, alpha) [Br, 3]
  size_t total_bytes = 0U;
  bool fits_rdna3_64kib = false;
};

[[nodiscard]] constexpr FlashPrefillLdsBreakdown
estimate_flash_prefill_lds_breakdown(const FlashPrefillConfig& cfg) noexcept {
  FlashPrefillLdsBreakdown b{};
  const size_t br = static_cast<size_t>(cfg.br);
  const size_t bc = static_cast<size_t>(cfg.bc);
  const size_t d = static_cast<size_t>(cfg.head_dim);

  // K and V tiles staged in FP16/BF16 (2 bytes/elem); scores & row stats in FP32.
  b.k_tile_bytes = bc * d * sizeof(uint16_t);
  b.v_tile_bytes = bc * d * sizeof(uint16_t);
  b.s_tile_bytes = br * bc * sizeof(float);
  b.row_stats_bytes = br * 3U * sizeof(float);
  b.total_bytes = b.k_tile_bytes + b.v_tile_bytes + b.s_tile_bytes + b.row_stats_bytes;
  b.fits_rdna3_64kib = (b.total_bytes <= kRdna3LdsBudgetBytes);
  return b;
}

[[nodiscard]] constexpr size_t
estimate_flash_prefill_lds_bytes(const FlashPrefillConfig& cfg) noexcept {
  return estimate_flash_prefill_lds_breakdown(cfg).total_bytes;
}

// ============================================================================
// Telemetry & Tile-Skip Accounting
// ============================================================================
struct FlashPrefillStats {
  uint64_t total_tiles = 0U;
  uint64_t active_tiles = 0U;
  uint64_t skipped_causal_tiles = 0U;
  uint64_t skipped_swa_tiles = 0U;
  uint64_t non_finite_guards_triggered = 0U;

  [[nodiscard]] constexpr uint64_t skipped_tiles() const noexcept {
    return skipped_causal_tiles + skipped_swa_tiles;
  }

  [[nodiscard]] constexpr double causal_skip_ratio() const noexcept {
    return (total_tiles == 0U)
               ? 0.0
               : static_cast<double>(skipped_causal_tiles) /
                     static_cast<double>(total_tiles);
  }

  [[nodiscard]] constexpr double swa_skip_ratio() const noexcept {
    return (total_tiles == 0U)
               ? 0.0
               : static_cast<double>(skipped_swa_tiles) /
                     static_cast<double>(total_tiles);
  }

  [[nodiscard]] constexpr double tile_skip_ratio() const noexcept {
    return (total_tiles == 0U)
               ? 0.0
               : static_cast<double>(skipped_tiles()) /
                     static_cast<double>(total_tiles);
  }
};

// ============================================================================
// Numerical Helpers (NaN/Inf Guarded)
// ============================================================================
[[nodiscard]] inline bool is_position_allowed(uint64_t q_pos,
                                              uint64_t k_pos,
                                              const FlashPrefillConfig& cfg) noexcept {
  if (cfg.causal && k_pos > q_pos) {
    return false;
  }
  if (!cfg.is_global_layer && cfg.swa_window > 0U) {
    if (q_pos >= k_pos && (q_pos - k_pos) >= static_cast<uint64_t>(cfg.swa_window)) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] inline float safe_sigmoid_f32(float x,
                                            uint64_t* guard_counter = nullptr) noexcept {
  if (!std::isfinite(x)) {
    if (guard_counter != nullptr) {
      ++(*guard_counter);
    }
    if (std::isnan(x)) {
      return 0.0f;
    }
    return (x > 0.0f) ? 1.0f : 0.0f;
  }
  if (x >= 0.0f) {
    const float z = std::exp(-x);
    return 1.0f / (1.0f + z);
  }
  const float z = std::exp(x);
  return z / (1.0f + z);
}

[[nodiscard]] constexpr uint32_t ceil_div_u32(uint32_t num, uint32_t den) noexcept {
  return (den == 0U || num == 0U) ? 0U : (1U + (num - 1U) / den);
}

struct ActiveTileSpan { uint32_t begin, end; };

[[nodiscard]] constexpr ActiveTileSpan active_tile_span(uint64_t q_first, uint64_t q_last,
    uint32_t seq_kv, uint32_t tiles, const FlashPrefillConfig& cfg) noexcept {
  const auto end = cfg.causal
      ? static_cast<uint32_t>(std::min<uint64_t>(tiles, q_last / cfg.bc + 1))
      : tiles;
  const uint64_t low = !cfg.is_global_layer && cfg.swa_window && q_first >= cfg.swa_window
      ? q_first - cfg.swa_window + 1 : 0;
  // Last KV tile can be partial. A lower bound past the final real key
  // excludes it too, even when low still lies inside its padded storage.
  const auto begin = low >= seq_kv ? end :
      static_cast<uint32_t>(std::min<uint64_t>(end, low / cfg.bc));
  return {begin, end};
}

constexpr void count_tiles(FlashPrefillStats& s, ActiveTileSpan span, uint32_t count) noexcept {
  s.total_tiles += count;
  s.skipped_causal_tiles += count - span.end;
  s.skipped_swa_tiles += span.begin;
  s.active_tiles += span.end - span.begin;
}

[[nodiscard]] constexpr FlashPrefillStats
compute_tile_skip_stats(uint32_t seq_q,
                        uint32_t seq_kv,
                        uint32_t q_pos_offset,
                        const FlashPrefillConfig& cfg) noexcept {
  FlashPrefillStats stats{};
  if (!cfg.is_valid() || seq_q == 0U || seq_kv == 0U) {
    return stats;
  }
  const uint32_t num_q_tiles = ceil_div_u32(seq_q, cfg.br);
  const uint32_t num_kv_tiles = ceil_div_u32(seq_kv, cfg.bc);

  for (uint32_t qt = 0U; qt < num_q_tiles; ++qt) {
    const uint64_t q_start =
        static_cast<uint64_t>(q_pos_offset) + static_cast<uint64_t>(qt) * cfg.br;
    const uint64_t q_end = q_pos_offset + std::min<uint64_t>(seq_q - 1U,
        static_cast<uint64_t>(qt) * cfg.br + cfg.br - 1);
    count_tiles(stats, active_tile_span(q_start, q_end, seq_kv, num_kv_tiles, cfg), num_kv_tiles);
  }
  return stats;
}

namespace detail {

[[nodiscard]] inline bool validate_buffers(std::span<const float> q,
                                           std::span<const float> k,
                                           std::span<const float> v,
                                           std::span<const float> attn_gate,
                                           std::span<float> out,
                                           uint32_t seq_q,
                                           uint32_t seq_kv,
                                           const FlashPrefillConfig& cfg) noexcept {
  if (!cfg.is_valid()) {
    return false;
  }
  const uint64_t q_rows = uint64_t(seq_q) * cfg.num_q_heads;
  const uint64_t kv_rows = uint64_t(seq_kv) * cfg.num_kv_heads;
  const auto max_rows = std::numeric_limits<size_t>::max() / sizeof(float) / cfg.head_dim;
  if (q_rows > max_rows || kv_rows > max_rows) return false;
  const size_t q_elems = static_cast<size_t>(q_rows) * cfg.head_dim;
  const size_t kv_elems = static_cast<size_t>(kv_rows) * cfg.head_dim;
  if (q.size() != q_elems || out.size() != q_elems ||
      k.size() != kv_elems || v.size() != kv_elems) {
    return false;
  }
  if (cfg.apply_attn_gate && !attn_gate.empty()) {
    const size_t gate_elems =
        static_cast<size_t>(seq_q) * static_cast<size_t>(cfg.num_q_heads);
    if (attn_gate.size() != gate_elems) {
      return false;
    }
  }
  return true;
}

}  // namespace detail

// ============================================================================
// Tiled Online-Softmax FlashAttention-2 Prefill Engine (Br=64, Bc=32)
// ============================================================================
// Processes Q tiles of height Br and KV tiles of width Bc with exact
// FlashAttention-2 online-softmax rescaling:
//   m_new = max(m_i, m_ij)
//   alpha = exp(m_i - m_new)
//   l_new = alpha * l_i + sum_j exp(s_ij - m_new)
//   O     = alpha * O + sum_j exp(s_ij - m_new) * V_j
//   Out   = (O / l_i) * sigmoid(attn_gate)
//
// Supports:
//   - GQA (num_q_heads / num_kv_heads, default 16:1)
//   - Causal masking (k_pos <= q_pos)
//   - Hybrid SWA-4096 window (q_pos - k_pos < swa_window) when !is_global_layer
//   - Global NoPE attention when is_global_layer == true
//   - Chunked prefill continuation via q_pos_offset > 0
//   - Full NaN/Inf guards on scores, softmax denominator, gate, and output
[[nodiscard]] inline bool flash_prefill_online_softmax_f32(
    std::span<const float> Q,
    std::span<const float> K,
    std::span<const float> V,
    std::span<const float> attn_gate,
    std::span<float> Out,
    uint32_t seq_q,
    uint32_t seq_kv,
    uint32_t q_pos_offset,
    const FlashPrefillConfig& cfg,
    FlashPrefillStats* stats_out = nullptr) {
  if (!detail::validate_buffers(Q, K, V, attn_gate, Out, seq_q, seq_kv, cfg)) {
    return false;
  }

  FlashPrefillStats local_stats{};
  if (seq_q == 0U || seq_kv == 0U) {
    std::fill(Out.begin(), Out.end(), 0.0f);
    if (stats_out != nullptr) {
      *stats_out = local_stats;
    }
    return true;
  }

  const uint32_t d = cfg.head_dim;
  const uint32_t h_q_total = cfg.num_q_heads;
  const uint32_t h_kv_total = cfg.num_kv_heads;
  const uint32_t gqa = cfg.gqa_group_size();
  const uint32_t br = cfg.br;
  const uint32_t bc = cfg.bc;
  const uint32_t num_q_tiles = ceil_div_u32(seq_q, br);
  const uint32_t num_kv_tiles = ceil_div_u32(seq_kv, bc);
  const bool use_gate = cfg.apply_attn_gate && !attn_gate.empty();
  const float neg_inf = -std::numeric_limits<float>::infinity();

  // Wave s11p37: zero-alloc thread_local scratch + contiguous [c_begin, c_end) clamp + AVX2/FMA dot/scale/axpy.
  struct FlashPrefillScratch {
    std::vector<float> acc, m_row, l_row, scores;
    void ensure(uint32_t br_in, uint32_t bc_in, uint32_t d_in) {
      const size_t acc_n = static_cast<size_t>(br_in) * static_cast<size_t>(d_in);
      if (acc.size() < acc_n) acc.resize(acc_n);
      if (m_row.size() < br_in) m_row.resize(br_in);
      if (l_row.size() < br_in) l_row.resize(br_in);
      if (scores.size() < bc_in) scores.resize(bc_in);
    }
  };
  thread_local FlashPrefillScratch scratch;
  scratch.ensure(std::min(br, seq_q), std::min(bc, seq_kv), d);
  auto& acc = scratch.acc;
  auto& m_row = scratch.m_row;
  auto& l_row = scratch.l_row;
  auto& scores = scratch.scores;
  const bool use_swa = !cfg.is_global_layer && cfg.swa_window > 0U;
  const uint64_t swa_w = static_cast<uint64_t>(cfg.swa_window);
  auto dot_f32 = [](const float* a, const float* b, uint32_t n) noexcept -> float {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
    uint32_t i = 0U;
    for (; n - i >= 16U; i += 16U) {
      v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), v0);
      v1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8U), _mm256_loadu_ps(b + i + 8U), v1);
    }
    for (; n - i >= 8U; i += 8U) {
      v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), v0);
    }
    v0 = _mm256_add_ps(v0, v1);
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v0), _mm256_extractf128_ps(v0, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    float sum = _mm_cvtss_f32(s);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (uint32_t i = 0U; i < n; ++i) sum += a[i] * b[i];
    return sum;
#endif
  };
  auto scale_f32 = [](float* dst, float s, uint32_t n) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 vs = _mm256_set1_ps(s);
    uint32_t i = 0U;
    for (; n - i >= 8U; i += 8U) _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(dst + i), vs));
    for (; i < n; ++i) dst[i] *= s;
#else
    for (uint32_t i = 0U; i < n; ++i) dst[i] *= s;
#endif
  };
  auto axpy_f32 = [](float* dst, float p, const float* src, uint32_t n) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 vp = _mm256_set1_ps(p);
    uint32_t i = 0U;
    for (; n - i >= 8U; i += 8U) _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vp, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
    for (; i < n; ++i) dst[i] += p * src[i];
#else
    for (uint32_t i = 0U; i < n; ++i) dst[i] += p * src[i];
#endif
  };

  for (uint32_t h_q = 0U; h_q < h_q_total; ++h_q) {
    const uint32_t h_kv = h_q / gqa;

    for (uint32_t qt = 0U; qt < num_q_tiles; ++qt) {
      const uint32_t q_tile_start = qt * br;
      const uint32_t q_tile_len = std::min(br, seq_q - q_tile_start);
      const uint64_t q_abs_start =
          static_cast<uint64_t>(q_pos_offset) + q_tile_start;
      const uint64_t q_abs_end = q_abs_start + (q_tile_len - 1U);

      std::fill_n(acc.begin(), static_cast<size_t>(q_tile_len) * d, 0.0f);
      std::fill_n(m_row.begin(), q_tile_len, neg_inf);
      std::fill_n(l_row.begin(), q_tile_len, 0.0f);

      const auto span = active_tile_span(q_abs_start, q_abs_end, seq_kv, num_kv_tiles, cfg);
      count_tiles(local_stats, span, num_kv_tiles);
      for (uint32_t kt = span.begin; kt < span.end; ++kt) {
        const uint32_t kv_tile_start = kt * bc;
        const uint32_t kv_tile_len = std::min(bc, seq_kv - kv_tile_start);

        // Process each query row inside the Br tile against this Bc KV tile
        for (uint32_t r = 0U; r < q_tile_len; ++r) {
          const uint32_t q_idx = q_tile_start + r;
          const uint64_t q_pos =
              static_cast<uint64_t>(q_pos_offset) + q_idx;
          const size_t q_base =
              (static_cast<size_t>(q_idx) * h_q_total + h_q) * d;

          const uint64_t kv_abs_start = static_cast<uint64_t>(kv_tile_start);
          uint32_t c_begin = 0U;
          if (use_swa && q_pos + 1ULL > swa_w) {
            const uint64_t k_min = q_pos + 1ULL - swa_w;
            if (k_min > kv_abs_start) {
              const uint64_t diff = k_min - kv_abs_start;
              c_begin = (diff >= kv_tile_len) ? kv_tile_len : static_cast<uint32_t>(diff);
            }
          }
          uint32_t c_end = kv_tile_len;
          if (cfg.causal) {
            if (q_pos < kv_abs_start) {
              c_end = 0U;
            } else {
              const uint64_t diff = (q_pos - kv_abs_start) + 1ULL;
              c_end = (diff >= kv_tile_len) ? kv_tile_len : static_cast<uint32_t>(diff);
            }
          }
          if (c_begin >= c_end) {
            continue;
          }

          float m_ij = neg_inf;
          for (uint32_t c = c_begin; c < c_end; ++c) {
            const uint32_t k_idx = kv_tile_start + c;
            const size_t k_base =
                (static_cast<size_t>(k_idx) * h_kv_total + h_kv) * d;
            const float dot = dot_f32(Q.data() + q_base, K.data() + k_base, d);
            const float s = dot * cfg.attn_scale;
            if (!std::isfinite(s)) {
              scores[c] = neg_inf;
              ++local_stats.non_finite_guards_triggered;
            } else {
              scores[c] = s;
              if (s > m_ij) {
                m_ij = s;
              }
            }
          }

          // Skip row update if every key in this tile is masked or non-finite
          if (!std::isfinite(m_ij)) {
            continue;
          }

          const float m_old = m_row[r];
          const float l_old = l_row[r];
          const float m_new = std::max(m_old, m_ij);
          const bool need_rescale = (l_old > 0.0f);
          const float alpha = !need_rescale ? 0.0f : (m_old == m_new ? 1.0f : std::exp(m_old - m_new));

          float sum_p = 0.0f;
          for (uint32_t c = c_begin; c < c_end; ++c) {
            if (!std::isfinite(scores[c])) {
              scores[c] = 0.0f;
              continue;
            }
            const float p = std::exp(scores[c] - m_new);
            if (!std::isfinite(p)) {
              scores[c] = 0.0f;
              ++local_stats.non_finite_guards_triggered;
            } else {
              scores[c] = p;
              sum_p += p;
            }
          }

          const float l_new = alpha * l_old + sum_p;
          float* row_acc = acc.data() + static_cast<size_t>(r) * d;
          if (need_rescale && alpha != 1.0f) {
            scale_f32(row_acc, alpha, d);
          }
          for (uint32_t c = c_begin; c < c_end; ++c) {
            const float p = scores[c];
            if (p == 0.0f) {
              continue;
            }
            const uint32_t v_idx = kv_tile_start + c;
            const size_t v_base =
                (static_cast<size_t>(v_idx) * h_kv_total + h_kv) * d;
            axpy_f32(row_acc, p, V.data() + v_base, d);
          }

          m_row[r] = m_new;
          l_row[r] = l_new;
        }
      }

      // Normalize online accumulator & fuse per-head sigmoid(attn_gate)
      for (uint32_t r = 0U; r < q_tile_len; ++r) {
        const uint32_t q_idx = q_tile_start + r;
        const size_t out_base =
            (static_cast<size_t>(q_idx) * h_q_total + h_q) * d;
        const float l_final = l_row[r];
        const float inv_l = (l_final > 0.0f && std::isfinite(l_final))
                                ? (1.0f / l_final)
                                : 0.0f;
        const float gate =
            use_gate ? safe_sigmoid_f32(
                           attn_gate[static_cast<size_t>(q_idx) * h_q_total + h_q],
                           &local_stats.non_finite_guards_triggered)
                     : 1.0f;
        const float scale_out = inv_l * gate;
        const float* row_acc = acc.data() + static_cast<size_t>(r) * d;

        for (uint32_t dim = 0U; dim < d; ++dim) {
          float y = row_acc[dim] * scale_out;
          if (!std::isfinite(y)) {
            y = 0.0f;
            ++local_stats.non_finite_guards_triggered;
          }
          Out[out_base + dim] = y;
        }
      }
    }
  }

  if (stats_out != nullptr) {
    *stats_out = local_stats;
  }
  return true;
}

// ============================================================================
// Exact Un-Tiled 2-Pass Reference Implementation (for Verification)
// ============================================================================
[[nodiscard]] inline bool naive_prefill_attention_ref_f32(
    std::span<const float> Q,
    std::span<const float> K,
    std::span<const float> V,
    std::span<const float> attn_gate,
    std::span<float> Out,
    uint32_t seq_q,
    uint32_t seq_kv,
    uint32_t q_pos_offset,
    const FlashPrefillConfig& cfg) {
  if (!detail::validate_buffers(Q, K, V, attn_gate, Out, seq_q, seq_kv, cfg)) {
    return false;
  }
  if (seq_q == 0U || seq_kv == 0U) {
    std::fill(Out.begin(), Out.end(), 0.0f);
    return true;
  }

  const uint32_t d = cfg.head_dim;
  const uint32_t h_q_total = cfg.num_q_heads;
  const uint32_t h_kv_total = cfg.num_kv_heads;
  const uint32_t gqa = cfg.gqa_group_size();
  const bool use_gate = cfg.apply_attn_gate && !attn_gate.empty();
  const float neg_inf = -std::numeric_limits<float>::infinity();

  std::vector<float> scores(seq_kv, neg_inf);
  std::vector<float> acc(d, 0.0f);

  for (uint32_t h_q = 0U; h_q < h_q_total; ++h_q) {
    const uint32_t h_kv = h_q / gqa;

    for (uint32_t q_idx = 0U; q_idx < seq_q; ++q_idx) {
      const uint64_t q_pos = static_cast<uint64_t>(q_pos_offset) + q_idx;
      const size_t q_base =
          (static_cast<size_t>(q_idx) * h_q_total + h_q) * d;
      const size_t out_base = q_base;

      float max_s = neg_inf;
      for (uint32_t k_idx = 0U; k_idx < seq_kv; ++k_idx) {
        if (!is_position_allowed(q_pos, static_cast<uint64_t>(k_idx), cfg)) {
          scores[k_idx] = neg_inf;
          continue;
        }
        const size_t k_base =
            (static_cast<size_t>(k_idx) * h_kv_total + h_kv) * d;
        float dot = 0.0f;
        for (uint32_t dim = 0U; dim < d; ++dim) {
          dot += Q[q_base + dim] * K[k_base + dim];
        }
        const float s = dot * cfg.attn_scale;
        if (!std::isfinite(s)) {
          scores[k_idx] = neg_inf;
        } else {
          scores[k_idx] = s;
          if (s > max_s) {
            max_s = s;
          }
        }
      }

      if (!std::isfinite(max_s)) {
        for (uint32_t dim = 0U; dim < d; ++dim) {
          Out[out_base + dim] = 0.0f;
        }
        continue;
      }

      std::fill(acc.begin(), acc.end(), 0.0f);
      float sum_p = 0.0f;
      for (uint32_t k_idx = 0U; k_idx < seq_kv; ++k_idx) {
        if (!std::isfinite(scores[k_idx])) {
          continue;
        }
        const float p = std::exp(scores[k_idx] - max_s);
        if (!std::isfinite(p)) {
          continue;
        }
        sum_p += p;
        const size_t v_base =
            (static_cast<size_t>(k_idx) * h_kv_total + h_kv) * d;
        for (uint32_t dim = 0U; dim < d; ++dim) {
          acc[dim] += p * V[v_base + dim];
        }
      }

      const float inv_l = (sum_p > 0.0f && std::isfinite(sum_p))
                              ? (1.0f / sum_p)
                              : 0.0f;
      const float gate =
          use_gate ? safe_sigmoid_f32(
                         attn_gate[static_cast<size_t>(q_idx) * h_q_total + h_q])
                   : 1.0f;
      const float scale_out = inv_l * gate;

      for (uint32_t dim = 0U; dim < d; ++dim) {
        const float y = acc[dim] * scale_out;
        Out[out_base + dim] = std::isfinite(y) ? y : 0.0f;
      }
    }
  }

  return true;
}

}  // namespace strata::glimmer::flash_prefill
