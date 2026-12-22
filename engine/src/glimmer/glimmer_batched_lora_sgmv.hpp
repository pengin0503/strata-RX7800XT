#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Punica / SGMV-Style Multi-Adapter Batched LoRA Engine
//
// Fuses heterogeneous LoRA adapters across tokens in a continuous-batching
// decode/prefill microbatch (M <= 16, max_adapters = 64, max_rank = 64) in a
// single dispatch:
//
//     Y[m] += (scale_adapter * scale_token) * ((X[m] @ A_a^T) @ B_a^T)
//
// Key invariants:
//   1. Stack scratchpad strictly <= 4 KiB (16 * 64 * 4 = 4096 B).
//   2. Zero cross-request leakage: tokens with adapter_id < 0 (base-model only)
//      are never written; their Y_batch rows remain bit-exact untouched.
//   3. Layer-range gating: an adapter only applies when
//      layer_start <= layer_idx && layer_idx < layer_end.
//   4. NaN/Inf sanitization on inputs, weights, intermediates, scales, and
//      adapted outputs so a corrupted token/adapter cannot poison the batch.
//   5. Supports FP32 ([out_dim, rank] B) and Q8_0 (transposed [rank, out_dim] B,
//      34 B / 32 elems) matching glimmer_lora_adapter.hpp conventions.
// ============================================================================

#include "glimmer_config.hpp"
#include "glimmer_lora_adapter.hpp"
#include <algorithm>
#if __has_include("strata/core/external_wave2_adapt.hpp")
#include "strata/core/external_wave2_adapt.hpp"
#define STRATA_LORA_SGMV_HAS_EXT_WAVE2 1
#else
#define STRATA_LORA_SGMV_HAS_EXT_WAVE2 0
#endif
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace strata::glimmer::batched_lora {

inline constexpr uint32_t kMaxBatchedAdapters = 64U;
inline constexpr uint32_t kMaxBatchedRank = 64U;
inline constexpr uint32_t kMaxBatchTokens = 16U;
inline constexpr std::size_t kMaxScratchBytes =
    static_cast<std::size_t>(kMaxBatchTokens) * static_cast<std::size_t>(kMaxBatchedRank) *
    sizeof(float);

static_assert(kMaxScratchBytes == 4096U, "SGMV scratchpad must be exactly 4 KiB");

struct BatchedLoraDescriptor {
  int32_t adapter_id = -1;  // [0, kMaxBatchedAdapters); < 0 disables descriptor
  uint32_t rank = 0U;       // [1, kMaxBatchedRank]
  float scale = 1.0f;       // adapter-level scale (e.g. alpha / rank)
  uint32_t layer_start = 0U;
  uint32_t layer_end = GlimmerConfig::kNumLayers;  // exclusive upper bound
  lora::LoraDtype dtype = lora::LoraDtype::kFp32;
  const uint8_t* A_weights = nullptr;  // [rank, in_dim] row-major
  const uint8_t* B_weights = nullptr;  // [out_dim, rank] for FP32/FP16/BF16; [rank, out_dim] for Q8_0

  [[nodiscard]] static BatchedLoraDescriptor make_fp32(
      int32_t id,
      uint32_t r,
      float s,
      uint32_t l_start,
      uint32_t l_end,
      const float* a_row_major,
      const float* b_row_major) noexcept {
    BatchedLoraDescriptor d{};
    d.adapter_id = id;
    d.rank = r;
    d.scale = s;
    d.layer_start = l_start;
    d.layer_end = l_end;
    d.dtype = lora::LoraDtype::kFp32;
    d.A_weights = reinterpret_cast<const uint8_t*>(a_row_major);
    d.B_weights = reinterpret_cast<const uint8_t*>(b_row_major);
    return d;
  }

  [[nodiscard]] static BatchedLoraDescriptor make_q8_0(
      int32_t id,
      uint32_t r,
      float s,
      uint32_t l_start,
      uint32_t l_end,
      const uint8_t* a_q8_0,
      const uint8_t* b_q8_0_transposed) noexcept {
    BatchedLoraDescriptor d{};
    d.adapter_id = id;
    d.rank = r;
    d.scale = s;
    d.layer_start = l_start;
    d.layer_end = l_end;
    d.dtype = lora::LoraDtype::kQ8_0;
    d.A_weights = a_q8_0;
    d.B_weights = b_q8_0_transposed;
    return d;
  }

  [[nodiscard]] bool is_valid_shape() const noexcept {
    return adapter_id >= 0 && static_cast<uint32_t>(adapter_id) < kMaxBatchedAdapters &&
           rank > 0U && rank <= kMaxBatchedRank && std::isfinite(scale) &&
           layer_start < layer_end && A_weights != nullptr && B_weights != nullptr;
  }

  [[nodiscard]] bool applies_to_layer(uint32_t layer_idx) const noexcept {
    return layer_start <= layer_idx && layer_idx < layer_end;
  }
};

struct SgmvBatchMetadata {
  std::array<int32_t, kMaxBatchTokens> token_adapter_ids{};
  std::array<float, kMaxBatchTokens> token_scales{};

  SgmvBatchMetadata() noexcept {
    token_adapter_ids.fill(-1);
    token_scales.fill(1.0f);
  }

  void set_token(uint32_t token_idx, int32_t adapter_id, float scale = 1.0f) noexcept {
    if (token_idx < kMaxBatchTokens) {
      token_adapter_ids[token_idx] = adapter_id;
      token_scales[token_idx] = scale;
    }
  }
};

struct SgmvResult {
  bool ok = false;
  uint32_t tokens_adapted = 0U;
  uint32_t tokens_base_only = 0U;
  uint32_t tokens_layer_skipped = 0U;
  uint32_t tokens_invalid_adapter = 0U;
  uint32_t unique_adapters_active = 0U;
  uint32_t sanitized_nonfinite = 0U;
  std::size_t scratch_bytes_used = 0U;
};

namespace detail {

[[nodiscard]] inline float sanitize_f32(float v, uint32_t& sanitized_count) noexcept {
  if (!std::isfinite(v)) {
    ++sanitized_count;
    return 0.0f;
  }
  return v;
}

[[nodiscard]] inline float read_weight_sanitized(const uint8_t* base,
                                                 std::size_t row,
                                                 std::size_t col,
                                                 std::size_t cols,
                                                 lora::LoraDtype dt,
                                                 uint32_t& sanitized_count) noexcept {
  return sanitize_f32(lora::read_lora_elem(base, row, col, cols, dt), sanitized_count);
}

#if defined(__AVX2__) && defined(__FMA__)
// Wave s11p37: specialized FP32 & Q8_0 AVX2/FMA shrink/expand kernels eliminating per-element switch(dt).
[[nodiscard]] inline float dot_fp32_avx2(const float* xm,
                                         const uint8_t* a_row_bytes,
                                         uint32_t in_dim,
                                         uint32_t& san) noexcept {
  const __m256 v_exp_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7F800000));
  __m256 acc = _mm256_setzero_ps();
  uint32_t i = 0;
  for (; i + 8U <= in_dim; i += 8U) {
    const __m256 vx = _mm256_loadu_ps(xm + i);
    alignas(32) float a_tmp[8];
    std::memcpy(a_tmp, a_row_bytes + static_cast<std::size_t>(i) * sizeof(float), sizeof(a_tmp));
    const __m256 va = _mm256_load_ps(a_tmp);
    const __m256 mx = _mm256_cmp_ps(_mm256_and_ps(vx, v_exp_mask), v_exp_mask, _CMP_EQ_OQ);
    const __m256 ma = _mm256_cmp_ps(_mm256_and_ps(va, v_exp_mask), v_exp_mask, _CMP_EQ_OQ);
    const int bmx = _mm256_movemask_ps(mx);
    const int bma = _mm256_movemask_ps(ma);
    if (__builtin_expect((bmx | bma) != 0, 0)) {
      san += static_cast<uint32_t>(__builtin_popcount(static_cast<unsigned>(bmx)) +
                                   __builtin_popcount(static_cast<unsigned>(bma)));
      acc = _mm256_fmadd_ps(_mm256_andnot_ps(mx, vx), _mm256_andnot_ps(ma, va), acc);
    } else {
      acc = _mm256_fmadd_ps(vx, va, acc);
    }
  }
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  float sum = _mm_cvtss_f32(s);
  for (; i < in_dim; ++i) {
    float av = 0.0f;
    std::memcpy(&av, a_row_bytes + static_cast<std::size_t>(i) * sizeof(float), sizeof(float));
    sum += sanitize_f32(xm[i], san) * sanitize_f32(av, san);
  }
  return sanitize_f32(sum, san);
}

inline void expand_fp32_avx2(const float* zm, const uint8_t* b_ptr, float* ym,
                             uint32_t out_dim, uint32_t rank,
                             float eff_scale, uint32_t& san) noexcept {
#if STRATA_LORA_SGMV_HAS_EXT_WAVE2
  static_assert(strata::core::ext_wave2::Zen5Avx512Profile::kMinAccumChains == 6U);
  static_assert(strata::core::ext_wave2::Zen5Avx512Profile::kDdr5NtaMinLines == 12U);
  static_assert(!strata::core::ext_wave2::Zen5Avx512Profile::kHasVpdpbssd);
#endif
  const __m256 v_exp_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7F800000));
  for (uint32_t o = 0; o < out_dim; ++o) {
    if (o + 12U < out_dim) {
      _mm_prefetch(reinterpret_cast<const char*>(b_ptr + static_cast<std::size_t>(o + 12U) * rank * sizeof(float)), _MM_HINT_NTA);
    }
    const uint8_t* br = b_ptr + static_cast<std::size_t>(o) * rank * sizeof(float);
    __m256 acc = _mm256_setzero_ps();
    uint32_t r = 0;
    for (; r + 8U <= rank; r += 8U) {
      const __m256 vz = _mm256_loadu_ps(zm + r);
      alignas(32) float b_tmp[8];
      std::memcpy(b_tmp, br + static_cast<std::size_t>(r) * sizeof(float), sizeof(b_tmp));
      const __m256 vb = _mm256_load_ps(b_tmp);
      const __m256 mb = _mm256_cmp_ps(_mm256_and_ps(vb, v_exp_mask), v_exp_mask, _CMP_EQ_OQ);
      const int bmb = _mm256_movemask_ps(mb);
      if (__builtin_expect(bmb != 0, 0)) {
        san += static_cast<uint32_t>(__builtin_popcount(static_cast<unsigned>(bmb)));
        acc = _mm256_fmadd_ps(vz, _mm256_andnot_ps(mb, vb), acc);
      } else {
        acc = _mm256_fmadd_ps(vz, vb, acc);
      }
    }
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    float sum = _mm_cvtss_f32(s);
    for (; r < rank; ++r) {
      float bv = 0.0f;
      std::memcpy(&bv, br + static_cast<std::size_t>(r) * sizeof(float), sizeof(float));
      sum += zm[r] * sanitize_f32(bv, san);
    }
    const float delta = sanitize_f32(eff_scale * sum, san);
    const float updated = ym[o] + delta;
    ym[o] = std::isfinite(updated) ? updated : sanitize_f32(updated, san);
  }
}

#if defined(__F16C__)
[[nodiscard]] inline float dot_q8_0_avx2(const float* xm,
                                         const uint8_t* a_row,
                                         uint32_t in_dim,
                                         uint32_t& san) noexcept {
  const __m256 v_exp_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7F800000));
  const std::size_t n_blocks = (static_cast<std::size_t>(in_dim) + lora::kQ8_0BlockElems - 1U) / lora::kQ8_0BlockElems;
  __m256 acc = _mm256_setzero_ps();
  for (std::size_t b = 0; b < n_blocks; ++b) {
    const uint8_t* bp = a_row + b * lora::kQ8_0BlockBytes;
    uint16_t d_bits = 0U;
    std::memcpy(&d_bits, bp, sizeof(uint16_t));
    const float d = _cvtsh_ss(d_bits);
    const std::size_t base = b * lora::kQ8_0BlockElems;
    const std::size_t rem = std::min<std::size_t>(lora::kQ8_0BlockElems, in_dim - base);
    if (__builtin_expect(!std::isfinite(d), 0)) {
      for (std::size_t j = 0; j < rem; ++j) {
        (void)sanitize_f32(xm[base + j], san);
        (void)sanitize_f32(static_cast<float>(static_cast<int8_t>(bp[2 + j])) * d, san);
      }
      continue;
    }
    const __m256 vd = _mm256_set1_ps(d);
    if (__builtin_expect(rem == 32U, 1)) {
      const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
      const float* xp = xm + base;
      for (std::size_t k = 0; k < 32U; k += 8U) {
        const __m256 qf = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + k)))),
            vd);
        const __m256 vx = _mm256_loadu_ps(xp + k);
        const __m256 mx = _mm256_cmp_ps(_mm256_and_ps(vx, v_exp_mask), v_exp_mask, _CMP_EQ_OQ);
        const int bmx = _mm256_movemask_ps(mx);
        if (__builtin_expect(bmx != 0, 0)) {
          san += static_cast<uint32_t>(__builtin_popcount(static_cast<unsigned>(bmx)));
          acc = _mm256_fmadd_ps(_mm256_andnot_ps(mx, vx), qf, acc);
        } else {
          acc = _mm256_fmadd_ps(vx, qf, acc);
        }
      }
    } else {
      float sub = 0.0f;
      for (std::size_t j = 0; j < rem; ++j) {
        sub += sanitize_f32(xm[base + j], san) *
               sanitize_f32(static_cast<float>(static_cast<int8_t>(bp[2 + j])) * d, san);
      }
      acc = _mm256_add_ps(acc, _mm256_set_ps(0, 0, 0, 0, 0, 0, 0, sub));
    }
  }
  const __m128 lo = _mm256_castps256_ps128(acc);
  const __m128 hi = _mm256_extractf128_ps(acc, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return sanitize_f32(_mm_cvtss_f32(s), san);
}

inline void expand_q8_0_avx2(const float* zm, const uint8_t* b_ptr, float* ym,
                             uint32_t out_dim, uint32_t rank,
                             float eff_scale, uint32_t& san) noexcept {
  const std::size_t blocks_per_row = (static_cast<std::size_t>(out_dim) + lora::kQ8_0BlockElems - 1U) / lora::kQ8_0BlockElems;
  alignas(32) float acc_blk[32];
  for (std::size_t b = 0; b < blocks_per_row; ++b) {
    const std::size_t base = b * lora::kQ8_0BlockElems;
    const std::size_t rem = std::min<std::size_t>(lora::kQ8_0BlockElems, out_dim - base);
    if (__builtin_expect(rem == 32U, 1)) {
      __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
      __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
      for (uint32_t r = 0; r < rank; ++r) {
        const uint8_t* bp = b_ptr + (static_cast<std::size_t>(r) * blocks_per_row + b) * lora::kQ8_0BlockBytes;
        uint16_t d_bits = 0U;
        std::memcpy(&d_bits, bp, sizeof(uint16_t));
        const float d = _cvtsh_ss(d_bits);
        if (__builtin_expect(!std::isfinite(d), 0)) { san += 32U; continue; }
        const __m256 vz = _mm256_set1_ps(zm[r] * d);
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
        a0 = _mm256_fmadd_ps(vz, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs +  0)))), a0);
        a1 = _mm256_fmadd_ps(vz, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs +  8)))), a1);
        a2 = _mm256_fmadd_ps(vz, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 16)))), a2);
        a3 = _mm256_fmadd_ps(vz, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 24)))), a3);
      }
      const __m256 vsc = _mm256_set1_ps(eff_scale);
      _mm256_store_ps(acc_blk +  0, _mm256_mul_ps(a0, vsc));
      _mm256_store_ps(acc_blk +  8, _mm256_mul_ps(a1, vsc));
      _mm256_store_ps(acc_blk + 16, _mm256_mul_ps(a2, vsc));
      _mm256_store_ps(acc_blk + 24, _mm256_mul_ps(a3, vsc));
      for (std::size_t j = 0; j < 32U; ++j) {
        const float delta = sanitize_f32(acc_blk[j], san);
        const float updated = ym[base + j] + delta;
        ym[base + j] = std::isfinite(updated) ? updated : sanitize_f32(updated, san);
      }
    } else {
      for (std::size_t j = 0; j < rem; ++j) {
        const uint32_t o = static_cast<uint32_t>(base + j);
        float acc = 0.0f;
        for (uint32_t r = 0; r < rank; ++r) {
          acc += zm[r] * read_weight_sanitized(b_ptr, r, o, out_dim, lora::LoraDtype::kQ8_0, san);
        }
        const float delta = sanitize_f32(eff_scale * acc, san);
        const float updated = ym[o] + delta;
        ym[o] = std::isfinite(updated) ? updated : sanitize_f32(updated, san);
      }
    }
  }
}
#endif
#endif

}  // namespace detail

// Punica / SGMV-style grouped multi-adapter batched LoRA addition:
//   For each token m in [0, M):
//     if meta.token_adapter_ids[m] < 0 -> base-model only (Y_batch[m] untouched)
//     else resolve adapter a in `adapters`:
//       if layer_idx in [a.layer_start, a.layer_end):
//         Y_batch[m] += (a.scale * meta.token_scales[m]) * ((X_batch[m] @ A_a^T) @ B_a^T)
//
// Groups tokens by adapter_id so each adapter's A and B weight tiles are reused
// across all tokens assigned to that adapter within the microbatch.
[[nodiscard]] inline SgmvResult sgmv_batched_lora_add_f32(
    const float* X_batch,
    float* Y_batch,
    uint32_t M,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t layer_idx,
    std::span<const BatchedLoraDescriptor> adapters,
    const SgmvBatchMetadata& meta) noexcept {
  SgmvResult res{};
  if (X_batch == nullptr || Y_batch == nullptr || M > kMaxBatchTokens || in_dim == 0U ||
      out_dim == 0U) {
    res.ok = false;
    return res;
  }
  res.ok = true;
  if (M == 0U) {
    return res;
  }

  // O(1) lookup table indexed by adapter_id in [0, kMaxBatchedAdapters).
  std::array<const BatchedLoraDescriptor*, kMaxBatchedAdapters> lut{};
  lut.fill(nullptr);
  for (const auto& desc : adapters) {
    if (desc.is_valid_shape()) {
      lut[static_cast<std::size_t>(desc.adapter_id)] = &desc;
    }
  }

  // Fixed stack scratchpad <= 4 KiB: holds intermediate z[m, r] = X[m] @ A_a^T.
  alignas(64) std::array<float, kMaxBatchTokens * kMaxBatchedRank> z_scratch{};
  static_assert(sizeof(z_scratch) <= kMaxScratchBytes,
                "SGMV stack scratchpad exceeded 4 KiB budget");

  // Group token indices by unique adapter_id (simple O(M^2) gather for M <= 16).
  std::array<int32_t, kMaxBatchTokens> unique_ids{};
  std::array<uint32_t, kMaxBatchTokens> token_group{};
  uint32_t num_groups = 0U;
  std::array<float, kMaxBatchTokens> eff_scales{};
  std::array<bool, kMaxBatchTokens> token_active{};
  token_active.fill(false);

  uint32_t max_active_rank = 0U;

  for (uint32_t m = 0U; m < M; ++m) {
    const int32_t aid = meta.token_adapter_ids[m];
    if (aid < 0) {
      ++res.tokens_base_only;
      continue;
    }
    if (static_cast<uint32_t>(aid) >= kMaxBatchedAdapters) {
      ++res.tokens_invalid_adapter;
      continue;
    }
    const BatchedLoraDescriptor* desc = lut[static_cast<std::size_t>(aid)];
    if (desc == nullptr) {
      ++res.tokens_invalid_adapter;
      continue;
    }
    if (!desc->applies_to_layer(layer_idx)) {
      ++res.tokens_layer_skipped;
      continue;
    }
    const float tok_scale = detail::sanitize_f32(meta.token_scales[m], res.sanitized_nonfinite);
    const float eff_scale = detail::sanitize_f32(desc->scale * tok_scale, res.sanitized_nonfinite);
    if (eff_scale == 0.0f) {
      ++res.tokens_adapted;
      continue;
    }

    uint32_t g_idx = num_groups;
    for (uint32_t g = 0U; g < num_groups; ++g) {
      if (unique_ids[g] == aid) {
        g_idx = g;
        break;
      }
    }
    if (g_idx == num_groups) {
      unique_ids[num_groups++] = aid;
    }

    token_group[m] = g_idx;
    eff_scales[m] = eff_scale;
    token_active[m] = true;
    ++res.tokens_adapted;
    if (desc->rank > max_active_rank) {
      max_active_rank = desc->rank;
    }
  }

  res.unique_adapters_active = num_groups;
  res.scratch_bytes_used = static_cast<std::size_t>(M) *
                           static_cast<std::size_t>(max_active_rank) * sizeof(float);

  // Stage 1 + Stage 2 grouped by active adapter (Punica / SGMV fusion pattern).
  for (uint32_t g = 0U; g < num_groups; ++g) {
    const int32_t aid = unique_ids[g];
    const BatchedLoraDescriptor* desc = lut[static_cast<std::size_t>(aid)];
    const uint32_t rank = desc->rank;
    const lora::LoraDtype dt = desc->dtype;
    const uint8_t* a_ptr = desc->A_weights;
    const uint8_t* b_ptr = desc->B_weights;

    // Stage 1 (Shrink): z[m, r] = sum_i X[m, i] * A_a[r, i]
    for (uint32_t m = 0U; m < M; ++m) {
      if (!token_active[m] || token_group[m] != g) {
        continue;
      }
      const float* xm = X_batch + static_cast<std::size_t>(m) * in_dim;
      float* zm = z_scratch.data() + static_cast<std::size_t>(m) * kMaxBatchedRank;
#if defined(__AVX2__) && defined(__FMA__)
      if (dt == lora::LoraDtype::kFp32) {
        for (uint32_t r = 0U; r < rank; ++r) {
          zm[r] = detail::dot_fp32_avx2(
              xm, a_ptr + static_cast<std::size_t>(r) * in_dim * sizeof(float), in_dim, res.sanitized_nonfinite);
        }
      }
#if defined(__F16C__)
      else if (dt == lora::LoraDtype::kQ8_0) {
        const auto* a_q8 = static_cast<const uint8_t*>(a_ptr);
        const std::size_t row_bytes =
            ((static_cast<std::size_t>(in_dim) + lora::kQ8_0BlockElems - 1U) / lora::kQ8_0BlockElems) * lora::kQ8_0BlockBytes;
        for (uint32_t r = 0U; r < rank; ++r) {
          zm[r] = detail::dot_q8_0_avx2(
              xm, a_q8 + static_cast<std::size_t>(r) * row_bytes, in_dim, res.sanitized_nonfinite);
        }
      }
#endif
      else
#endif
      {
        for (uint32_t r = 0U; r < rank; ++r) {
          float acc = 0.0f;
          for (uint32_t i = 0U; i < in_dim; ++i) {
            const float xv = detail::sanitize_f32(xm[i], res.sanitized_nonfinite);
            const float av = detail::read_weight_sanitized(
                a_ptr, r, i, in_dim, dt, res.sanitized_nonfinite);
            acc += xv * av;
          }
          zm[r] = detail::sanitize_f32(acc, res.sanitized_nonfinite);
        }
      }
    }

    // Stage 2 (Expand): Y[m, o] += eff_scale * sum_r z[m, r] * B_a[o, r]
    for (uint32_t m = 0U; m < M; ++m) {
      if (!token_active[m] || token_group[m] != g) {
        continue;
      }
      const float* zm = z_scratch.data() + static_cast<std::size_t>(m) * kMaxBatchedRank;
      float* ym = Y_batch + static_cast<std::size_t>(m) * out_dim;
      const float eff_scale = eff_scales[m];

#if defined(__AVX2__) && defined(__FMA__)
      if (dt == lora::LoraDtype::kFp32) {
        detail::expand_fp32_avx2(
            zm, b_ptr, ym, out_dim, rank, eff_scale,
            res.sanitized_nonfinite);
      }
#if defined(__F16C__)
      else if (dt == lora::LoraDtype::kQ8_0) {
        detail::expand_q8_0_avx2(
            zm, static_cast<const uint8_t*>(b_ptr), ym, out_dim, rank, eff_scale,
            res.sanitized_nonfinite);
      }
#endif
      else
#endif
      {
        for (uint32_t o = 0U; o < out_dim; ++o) {
          float acc = 0.0f;
          for (uint32_t r = 0U; r < rank; ++r) {
            const float bv = (dt == lora::LoraDtype::kQ8_0)
                                 ? detail::read_weight_sanitized(
                                       b_ptr, r, o, out_dim, dt, res.sanitized_nonfinite)
                                 : detail::read_weight_sanitized(
                                       b_ptr, o, r, rank, dt, res.sanitized_nonfinite);
            acc += zm[r] * bv;
          }
          const float delta = detail::sanitize_f32(eff_scale * acc, res.sanitized_nonfinite);
          const float updated = ym[o] + delta;
          ym[o] = std::isfinite(updated) ? updated
                                         : detail::sanitize_f32(updated, res.sanitized_nonfinite);
        }
      }
    }
  }

  return res;
}

}  // namespace strata::glimmer::batched_lora
