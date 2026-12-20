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

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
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

    // Stage 2 (Expand): Y[m, o] += eff_scale * sum_r z[m, r] * B_a[o, r]
    for (uint32_t m = 0U; m < M; ++m) {
      if (!token_active[m] || token_group[m] != g) {
        continue;
      }
      const float* zm = z_scratch.data() + static_cast<std::size_t>(m) * kMaxBatchedRank;
      float* ym = Y_batch + static_cast<std::size_t>(m) * out_dim;
      const float eff_scale = eff_scales[m];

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

  return res;
}

}  // namespace strata::glimmer::batched_lora
