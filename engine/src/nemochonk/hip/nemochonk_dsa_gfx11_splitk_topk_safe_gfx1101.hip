// Dedicated AMD RDNA 3 (gfx1101 / RX 7800 XT) Wave32 HIP kernels + C++20 host
// reference implementations for NemoChonk-Nano-95B-A7B-Preview:
//   Port of 3 upstream ROCm / gfx11 PRs:
//     1. vllm#59628 + #61774: Sparse MLA / MQA split-K decode on gfx11 for
//        non-power-of-two head layouts (e.g., 512 + 64 = 576 or NemoChonk 256)
//        past 512 tokens without power-of-2 arange failure, matching single-pass.
//     2. vllm#75400 ([Model][ROCm] Mistral5 nemochonk):
//        - Widen FP8 indexer logits row offset to int64_t BEFORE multiplying by
//          stride (at 1M context, row 2048 * 1,048,576 = 2,147,483,648 overflows int32_t).
//        - Non-donating RMSNorm for Nano's latent shortcut (shortcut_moe_pos1)
//          retaining the original residual tensor bit-for-bit untouched.
//     3. vllm#69176 ([Bugfix][Kernel] Do not split strided logits in top_k_per_row_decode):
//        - Route stride1 != 1 (at width >= 200,000, e.g., 262,144 vocab / wide DSA rows)
//          to unsplit single-block top-k so rowStart is never double-added;
//          contiguous stride1 == 1 retains fast split path.
//
// Phase 10 RDNA 3 (gfx1101 / __GFX11__) inline ISA upgrades:
//   - Single-instruction v_exp_f32 (exp2(x * 1.4426950408889634f)) for online
//     softmax and split-K log-sum-exp combine
//   - Wave32 zero-LDS v_permlanex16_b32 + safe __builtin_amdgcn_update_dpp
//     (bound_ctrl=true, zero mov_dpp) for split-K max/sum reduction
//   - Preserves the gfx1101 topK >= 2048 split-K race fix, non-Po2 576 layout,
//     int64_t indexer offset widening, non-donating RMSNorm, and strided top-k guard
//   - __launch_bounds__(256, 2) on every __global__ kernel
//   - 16-byte aligned static LDS (alignas(16) __shared__)
//   - Zero static getenv, zero raw atoi, zero hipGraph, zero nontemporal loads

#pragma once

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "../nemochonk_config.hpp"

#if __has_include("strata/gfx1101/arch_and_mem.cuh")
#include "strata/gfx1101/arch_and_mem.cuh"
#include "strata/gfx1101/wave32_dpp.cuh"
#include "strata/gfx1101/fast_math_asm.cuh"
#include "strata/gfx1101/quant_cvt.cuh"
#else
#include "../../../include/strata/gfx1101/arch_and_mem.cuh"
#include "../../../include/strata/gfx1101/wave32_dpp.cuh"
#include "../../../include/strata/gfx1101/fast_math_asm.cuh"
#include "../../../include/strata/gfx1101/quant_cvt.cuh"
#endif

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define NC_DSA_SAFE_HD __host__ __device__ __forceinline__
#define NC_DSA_SAFE_DEV __device__ __forceinline__
#else
#define NC_DSA_SAFE_HD inline
#endif

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE != 32)
#error "nemochonk_dsa_gfx11_splitk_topk_safe_gfx1101.hip requires Wave32 (__AMDGCN_WAVEFRONT_SIZE == 32) on gfx1101."
#endif
#endif

namespace strata::nemochonk::hip {

inline constexpr uint32_t kDsaSafeWaveSize = 32u;
inline constexpr uint32_t kDsaSafeBlockThreads = 256u; // 8 Wave32 waves
inline constexpr uint32_t kDsaSafeWavesPerBlock = kDsaSafeBlockThreads / kDsaSafeWaveSize;
inline constexpr int32_t kDsaSafeMlaNopeDim = 512;
inline constexpr int32_t kDsaSafeMlaRopeDim = 64;
inline constexpr int32_t kDsaSafeMlaTotalQkDim = kDsaSafeMlaNopeDim + kDsaSafeMlaRopeDim; // 576
inline constexpr int64_t kDsaSafeTopKSplitWidthThreshold = 200000;
inline constexpr int32_t kDsaSafeTopKMaxSupportedK = 2048;
inline constexpr float kDsaSafeDefaultRmsEps = 1.0e-6f;

static_assert(kDsaSafeBlockThreads == kDsaSafeWaveSize * kDsaSafeWavesPerBlock,
              "Block size must be an exact multiple of Wave32");
static_assert(kDsaSafeMlaTotalQkDim == 576, "DeepSeek-V3.2 / GLM-5.3 non-Po2 head dim is 512+64=576");

// ---------------------------------------------------------------------------
// Portable Math + RDNA3 v_exp_f32 + OCP FP8 E4M3FN Helper
// ---------------------------------------------------------------------------

// Single-instruction RDNA3 v_exp_f32 (exp2(x * log2(e))) on gfx1101;
// exact expf / std::exp fallback on non-gfx11 / C++20 host.
NC_DSA_SAFE_HD float dsa_safe_exp_f32(float x) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
  constexpr float kLog2E = 1.4426950408889634f;
  const float scaled = x * kLog2E;
  float out;
  asm("v_exp_f32 %0, %1" : "=v"(out) : "v"(scaled));
  return out;
#elif defined(__HIP_DEVICE_COMPILE__)
  return expf(x);
#else
  return std::exp(x);
#endif
}

NC_DSA_SAFE_HD float dsa_safe_log_f32(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
  return logf(x);
#else
  return std::log(x);
#endif
}

NC_DSA_SAFE_HD float dsa_safe_sqrt_f32(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
  return sqrtf(x);
#else
  return std::sqrt(x);
#endif
}

NC_DSA_SAFE_HD float dsa_safe_fma_f32(float a, float b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
  return fmaf(a, b, c);
#else
  return std::fma(a, b, c);
#endif
}

NC_DSA_SAFE_HD float dsa_safe_fmax_f32(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
  return fmaxf(a, b);
#else
  return std::fmax(a, b);
#endif
}

NC_DSA_SAFE_HD float dsa_safe_u32_to_f32(uint32_t u) {
  float x = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
  x = __uint_as_float(u);
#else
  std::memcpy(&x, &u, sizeof(x));
#endif
  return x;
}

// OCP FP8 E4M3FN (bias=7, max=448.0, NaN=0x7F/0xFF) decode to FP32.
NC_DSA_SAFE_HD float dsa_safe_fp8_e4m3_to_f32(uint8_t bits) {
  return strata::gfx1101::math::sanitize_finite_f32(
      strata::gfx1101::cvt::fp8_e4m3fn_to_f32(bits));
}

// ---------------------------------------------------------------------------
// PR 1 (vllm#59628 + #61774): Non-Po2 Split-K Decode Config & Helpers
// ---------------------------------------------------------------------------

struct DsaSplitKDecodeConfig {
  int32_t batch_size = 1;
  int32_t num_heads = 16;
  int32_t head_dim_qk = kDsaSafeMlaTotalQkDim; // 576 (512 + 64) or 256 (NemoChonk)
  int32_t head_dim_v = kDsaSafeMlaNopeDim;     // 512 or 256 (NemoChonk)
  int32_t num_selected_kv = 1024;              // > 512 tokens
  int32_t num_splits = 8;                      // Split-K partition count
  float scale = 0.0f;                          // <= 0 defaults to 1 / sqrt(head_dim_qk)
};

NC_DSA_SAFE_HD bool is_valid_dsa_splitk_config(const DsaSplitKDecodeConfig& cfg) {
  return cfg.batch_size > 0 && cfg.num_heads > 0 &&
         cfg.head_dim_qk > 0 && cfg.head_dim_v > 0 &&
         cfg.num_selected_kv > 0 && cfg.num_splits > 0;
}

// ---------------------------------------------------------------------------
// PR 2 (vllm#75400): int64_t FP8 Indexer Row Offset & Non-Donating RMSNorm
// ---------------------------------------------------------------------------

// Widens BOTH row_idx and row_stride to int64_t BEFORE multiplying.
// At 1M context (row_stride = 1,048,576), row_idx = 2048 produces
// 2,147,483,648 (2^31) which overflows int32_t if multiplied in 32-bit.
NC_DSA_SAFE_HD int64_t dsa_fp8_indexer_row_offset_i64(int32_t row_idx, int32_t row_stride) {
  return static_cast<int64_t>(row_idx) * static_cast<int64_t>(row_stride);
}

NC_DSA_SAFE_HD int64_t dsa_fp8_indexer_elem_offset_i64(
    int32_t row_idx,
    int32_t row_stride,
    int32_t col_idx) {
  return dsa_fp8_indexer_row_offset_i64(row_idx, row_stride) + static_cast<int64_t>(col_idx);
}

// Checks non-donating alias safety for NemoChonk-Nano shortcut_moe_pos1:
// residual_in MUST NOT overlap norm_out or residual_sum_out when shortcut_moe_pos1 is true.
inline bool can_run_non_donating_rms_norm(
    const float* residual_in,
    const float* norm_out,
    const float* residual_sum_out,
    size_t num_elems,
    bool shortcut_moe_pos1) {
  if (residual_in == nullptr || norm_out == nullptr) {
    return false;
  }
  if (!shortcut_moe_pos1 || num_elems == 0u) {
    return true;
  }
  if (num_elems > std::numeric_limits<size_t>::max() / sizeof(float)) {
    return false;
  }
  const uintptr_t bytes = static_cast<uintptr_t>(num_elems * sizeof(float));
  const uintptr_t res_begin = reinterpret_cast<uintptr_t>(residual_in);
  const uintptr_t out_begin = reinterpret_cast<uintptr_t>(norm_out);
  if (bytes > std::numeric_limits<uintptr_t>::max() - res_begin ||
      bytes > std::numeric_limits<uintptr_t>::max() - out_begin) {
    return false;
  }
  const uintptr_t res_end = res_begin + bytes;
  const uintptr_t out_end = out_begin + bytes;
  if (!(out_end <= res_begin || res_end <= out_begin)) {
    return false;
  }
  if (residual_sum_out != nullptr) {
    const uintptr_t sum_begin = reinterpret_cast<uintptr_t>(residual_sum_out);
    if (bytes > std::numeric_limits<uintptr_t>::max() - sum_begin) {
      return false;
    }
    const uintptr_t sum_end = sum_begin + bytes;
    if (!(sum_end <= res_begin || res_end <= sum_begin)) {
      return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// PR 3 (vllm#69176): Strided Top-K Per Row Decode Route Policy
// ---------------------------------------------------------------------------

enum class TopKDecodeRoute : uint8_t {
  FastSplitContiguous = 0,
  UnsplitSingleBlockStrided = 1,
};

// vllm#69176 exact dispatch rule:
//   - If stride1 != 1, NEVER split the row (even at width >= 200,000),
//     routing to UnsplitSingleBlockStrided so rowStart is never double-added.
//   - If stride1 == 1 and width >= 200,000, use FastSplitContiguous.
//   - If stride1 == 1 and width < 200,000, single-block unsplit suffices.
NC_DSA_SAFE_HD TopKDecodeRoute select_topk_per_row_decode_route(
    int64_t width,
    int64_t stride1) {
  if (stride1 != 1) {
    return TopKDecodeRoute::UnsplitSingleBlockStrided;
  }
  if (width >= kDsaSafeTopKSplitWidthThreshold) {
    return TopKDecodeRoute::FastSplitContiguous;
  }
  return TopKDecodeRoute::UnsplitSingleBlockStrided;
}

NC_DSA_SAFE_HD int64_t topk_strided_elem_offset_i64(
    int32_t row_idx,
    int64_t stride0,
    int64_t col_idx,
    int64_t stride1) {
  return static_cast<int64_t>(row_idx) * stride0 + col_idx * stride1;
}

// ===========================================================================
// PART 1: HIP Device Kernels (__HIPCC__ only, gfx1101 Wave32)
// ===========================================================================
#if defined(__HIPCC__)

// Wave32 zero-LDS sum reduction: permlanex16 (old=0) + update_dpp (old=0).
NC_DSA_SAFE_DEV float dsa_safe_wave32_reduce_sum(float v) {
  return strata::gfx1101::wave32::reduce_sum_f32<
      32, strata::gfx1101::wave32::ReduceOrder::Desc>(v);
}

// Wave32 zero-LDS max reduction via canonical strata::gfx1101::wave32.
NC_DSA_SAFE_DEV float dsa_safe_wave32_reduce_max(float v) {
  return strata::gfx1101::wave32::reduce_max_f32<
      strata::gfx1101::wave32::ReduceOrder::Desc>(v);
}

// ---------------------------------------------------------------------------
// Kernel 1a (vllm#59628 + #61774): dsa_gfx11_splitk_decode_stage1_kernel
//   Non-Po2 head_dim_qk (e.g. 576 = 512 + 64, or 256) split-K decode stage 1.
//   Uses Wave32 strided loops with explicit d < head_dim_qk bounds checks
//   (zero power-of-two arange assumptions), preserving the gfx1101 topK >= 2048
//   split-K race fix with strict per-split exclusive outputs and barriers.
//   Grid:  (num_splits, num_heads, batch_size)
//   Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2)
void dsa_gfx11_splitk_decode_stage1_kernel(
    const float* __restrict__ q_in,              // [batch, num_heads, head_dim_qk]
    const float* __restrict__ k_cache,           // [total_kv_slots, head_dim_qk]
    const float* __restrict__ v_cache,           // [total_kv_slots, head_dim_v]
    const int32_t* __restrict__ topk_indices,    // [batch, num_selected_kv]
    float* __restrict__ partial_m_out,           // [batch, num_heads, num_splits]
    float* __restrict__ partial_l_out,           // [batch, num_heads, num_splits]
    float* __restrict__ partial_o_out,           // [batch, num_heads, num_splits, head_dim_v]
    int32_t batch_size,
    int32_t num_heads,
    int32_t head_dim_qk,
    int32_t head_dim_v,
    int32_t num_selected_kv,
    int32_t num_splits,
    float scale) {
  const int32_t split_id = static_cast<int32_t>(blockIdx.x);
  const int32_t head_id = static_cast<int32_t>(blockIdx.y);
  const int32_t batch_id = static_cast<int32_t>(blockIdx.z);
  if (num_splits <= 0 || num_selected_kv <= 0 ||
      split_id >= num_splits || head_id >= num_heads || batch_id >= batch_size) {
    return;
  }

  alignas(16) __shared__ float smem_wave_dots[kDsaSafeWavesPerBlock];
  alignas(16) __shared__ float smem_score;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave_id = tid >> 5;
  const int32_t lane = tid & 31;

  const int64_t kv_per_split_64 =
      (static_cast<int64_t>(num_selected_kv) + static_cast<int64_t>(num_splits) - 1LL) /
      static_cast<int64_t>(num_splits);
  const int64_t kv_begin_64 = static_cast<int64_t>(split_id) * kv_per_split_64;
  const int64_t kv_end_64 = (kv_begin_64 + kv_per_split_64 < static_cast<int64_t>(num_selected_kv))
                                ? (kv_begin_64 + kv_per_split_64)
                                : static_cast<int64_t>(num_selected_kv);
  const int32_t kv_begin = (kv_begin_64 < static_cast<int64_t>(num_selected_kv))
                               ? static_cast<int32_t>(kv_begin_64)
                               : num_selected_kv;
  const int32_t kv_end = static_cast<int32_t>(kv_end_64);

  const int64_t bh_idx = static_cast<int64_t>(batch_id) * num_heads + head_id;
  const int64_t bhs_idx = bh_idx * num_splits + split_id;
  const int64_t q_base = bh_idx * head_dim_qk;
  const int64_t po_base = bhs_idx * head_dim_v;
  const int64_t idx_base = static_cast<int64_t>(batch_id) * num_selected_kv;

  if (kv_begin >= kv_end) {
    if (tid == 0) {
      partial_m_out[bhs_idx] = -std::numeric_limits<float>::infinity();
      partial_l_out[bhs_idx] = 0.0f;
    }
    for (int32_t dv = tid; dv < head_dim_v; dv += static_cast<int32_t>(kDsaSafeBlockThreads)) {
      partial_o_out[po_base + dv] = 0.0f;
    }
    return;
  }

  // Zero partial_o_out accumulator before online softmax loop.
  for (int32_t dv = tid; dv < head_dim_v; dv += static_cast<int32_t>(kDsaSafeBlockThreads)) {
    partial_o_out[po_base + dv] = 0.0f;
  }
  __syncthreads();

  float m_cur = -std::numeric_limits<float>::infinity();
  float l_cur = 0.0f;

  for (int32_t t = kv_begin; t < kv_end; ++t) {
    const int32_t kv_slot = topk_indices[idx_base + t];
    if (kv_slot < 0) {
      continue;
    }
    const int64_t k_base = static_cast<int64_t>(kv_slot) * head_dim_qk;
    const int64_t v_base = static_cast<int64_t>(kv_slot) * head_dim_v;

    // Non-Po2 safe dot product across arbitrary head_dim_qk (e.g. 576 = 512 + 64)
    float local_dot = 0.0f;
    for (int32_t d = tid; d < head_dim_qk; d += static_cast<int32_t>(kDsaSafeBlockThreads)) {
      local_dot = dsa_safe_fma_f32(q_in[q_base + d], k_cache[k_base + d], local_dot);
    }
    const float wave_sum = dsa_safe_wave32_reduce_sum(local_dot);
    if (lane == 0) {
      smem_wave_dots[wave_id] = wave_sum;
    }
    __syncthreads();

    if (tid == 0) {
      float total_dot = 0.0f;
      for (uint32_t w = 0u; w < kDsaSafeWavesPerBlock; ++w) {
        total_dot += smem_wave_dots[w];
      }
      smem_score = total_dot * scale;
    }
    __syncthreads();

    const float score = smem_score;
    if (!isfinite(score)) {
      __syncthreads();
      continue;
    }
    const float m_new = dsa_safe_fmax_f32(m_cur, score);
    const float alpha = (l_cur > 0.0f) ? dsa_safe_exp_f32(m_cur - m_new) : 0.0f;
    const float p = dsa_safe_exp_f32(score - m_new);
    const float l_new = alpha * l_cur + p;

    for (int32_t dv = tid; dv < head_dim_v; dv += static_cast<int32_t>(kDsaSafeBlockThreads)) {
      partial_o_out[po_base + dv] =
          dsa_safe_fma_f32(p, v_cache[v_base + dv], alpha * partial_o_out[po_base + dv]);
    }
    m_cur = m_new;
    l_cur = l_new;
    __syncthreads();
  }

  if (tid == 0) {
    partial_m_out[bhs_idx] = m_cur;
    partial_l_out[bhs_idx] = l_cur;
  }
  if (l_cur > 0.0f) {
    const float inv_l = 1.0f / l_cur;
    for (int32_t dv = tid; dv < head_dim_v; dv += static_cast<int32_t>(kDsaSafeBlockThreads)) {
      partial_o_out[po_base + dv] *= inv_l;
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 1b (vllm#59628 + #61774): dsa_gfx11_splitk_decode_reduce_kernel
//   Combines split-K partial outputs with exact log-sum-exp weighting using
//   Phase 10 RDNA3 single-instruction v_exp_f32 and zero-LDS Wave32
//   permlanex16 + update_dpp split-K max/sum reduction (zero barriers).
//   Preserves the gfx1101 topK >= 2048 split-K race fix.
//   Grid:  (num_heads, batch_size, 1)
//   Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2)
void dsa_gfx11_splitk_decode_reduce_kernel(
    const float* __restrict__ partial_m,  // [batch, num_heads, num_splits]
    const float* __restrict__ partial_l,  // [batch, num_heads, num_splits]
    const float* __restrict__ partial_o,  // [batch, num_heads, num_splits, head_dim_v]
    float* __restrict__ out,              // [batch, num_heads, head_dim_v]
    int32_t batch_size,
    int32_t num_heads,
    int32_t head_dim_v,
    int32_t num_splits) {
  const int32_t head_id = static_cast<int32_t>(blockIdx.x);
  const int32_t batch_id = static_cast<int32_t>(blockIdx.y);
  if (head_id >= num_heads || batch_id >= batch_size) {
    return;
  }

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int64_t bh_idx = static_cast<int64_t>(batch_id) * num_heads + head_id;
  const int64_t split_base = bh_idx * num_splits;
  const int64_t out_base = bh_idx * head_dim_v;

  // Wave32 zero-LDS split-K max reduction via permlanex16 + update_dpp.
  float local_m = -FLT_MAX;
  for (int32_t s = lane; s < num_splits; s += static_cast<int32_t>(kDsaSafeWaveSize)) {
    if (partial_l[split_base + s] > 0.0f) {
      local_m = dsa_safe_fmax_f32(local_m, partial_m[split_base + s]);
    }
  }
  const float m_max = dsa_safe_wave32_reduce_max(local_m);

  // Wave32 zero-LDS log-sum-exp denominator reduction via v_exp_f32 + update_dpp.
  float local_denom = 0.0f;
  for (int32_t s = lane; s < num_splits; s += static_cast<int32_t>(kDsaSafeWaveSize)) {
    const float ls = partial_l[split_base + s];
    if (ls > 0.0f) {
      local_denom = dsa_safe_fma_f32(
          ls, dsa_safe_exp_f32(partial_m[split_base + s] - m_max), local_denom);
    }
  }
  const float denom = dsa_safe_wave32_reduce_sum(local_denom);

  for (int32_t dv = tid; dv < head_dim_v; dv += static_cast<int32_t>(kDsaSafeBlockThreads)) {
    float acc = 0.0f;
    if (denom > 0.0f) {
      for (int32_t s = 0; s < num_splits; ++s) {
        const float ls = partial_l[split_base + s];
        if (ls > 0.0f) {
          const float w = ls * dsa_safe_exp_f32(partial_m[split_base + s] - m_max);
          const int64_t po_idx = (split_base + s) * head_dim_v + dv;
          acc = dsa_safe_fma_f32(w, partial_o[po_idx], acc);
        }
      }
      acc /= denom;
    }
    out[out_base + dv] = acc;
  }
}

// ---------------------------------------------------------------------------
// Kernel 2a (vllm#75400): dsa_fp8_indexer_logits_i64_kernel
//   Widens row_idx * row_stride to int64_t BEFORE multiplying so 1M context
//   (row=2048, stride=1,048,576 -> 2,147,483,648) never overflows int32_t.
//   Grid:  (ceil(num_cols / 256), num_rows, 1)
//   Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2)
void dsa_fp8_indexer_logits_i64_kernel(
    const float* __restrict__ q_idx,         // [num_rows, idx_heads, idx_dim]
    const float* __restrict__ head_weights,  // [num_rows, idx_heads]
    const uint8_t* __restrict__ k_idx_fp8,   // [num_cols, idx_dim]
    float* __restrict__ logits_out,          // indexed via int64_t (row_idx * row_stride + col)
    int32_t row_start,
    int32_t num_rows,
    int32_t num_cols,
    int32_t row_stride,
    int32_t idx_heads,
    int32_t idx_dim,
    float k_scale) {
  const int32_t col = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
  const int32_t local_row = static_cast<int32_t>(blockIdx.y);
  if (col >= num_cols || local_row >= num_rows) {
    return;
  }

  const int32_t global_row = row_start + local_row;
  // Critical vllm#75400 fix: widen to int64_t BEFORE multiplying by row_stride.
  const int64_t out_offset = dsa_fp8_indexer_elem_offset_i64(global_row, row_stride, col);
  const int64_t k_base = static_cast<int64_t>(col) * idx_dim;

  float total_score = 0.0f;
  for (int32_t h = 0; h < idx_heads; ++h) {
    const int64_t q_base = (static_cast<int64_t>(local_row) * idx_heads + h) * idx_dim;
    float dot = 0.0f;
    for (int32_t d = 0; d < idx_dim; ++d) {
      const float kv = dsa_safe_fp8_e4m3_to_f32(k_idx_fp8[k_base + d]) * k_scale;
      dot = dsa_safe_fma_f32(q_idx[q_base + d], kv, dot);
    }
    const float relu_dot = (dot > 0.0f) ? dot : 0.0f;
    const float w = head_weights[static_cast<int64_t>(local_row) * idx_heads + h];
    total_score = dsa_safe_fma_f32(w, relu_dot, total_score);
  }
  logits_out[out_offset] = total_score;
}

// ---------------------------------------------------------------------------
// Kernel 2b (vllm#75400): dsa_non_donating_rms_norm_kernel
//   Non-donating add + RMSNorm for NemoChonk-Nano shortcut_moe_pos1:
//   residual_in is strictly const and NEVER mutated.
//   Grid:  (ceil(num_rows / 8), 1, 1)
//   Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2)
void dsa_non_donating_rms_norm_kernel(
    const float* __restrict__ x_in,             // [num_rows, dim]
    const float* __restrict__ residual_in,      // [num_rows, dim] (STRICTLY READ-ONLY)
    const float* __restrict__ weight,           // [dim]
    float* __restrict__ norm_out,               // [num_rows, dim]
    float* __restrict__ residual_sum_out,       // [num_rows, dim] or nullptr
    int32_t num_rows,
    int32_t dim,
    float eps) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave_id = tid >> 5;
  const int32_t lane = tid & 31;

  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kDsaSafeWavesPerBlock) + wave_id;
  if (row >= static_cast<int64_t>(num_rows) || dim <= 0) {
    return;
  }

  const int64_t row_base = row * static_cast<int64_t>(dim);
  float sq_acc = 0.0f;
  for (int32_t i = lane; i < dim; i += static_cast<int32_t>(kDsaSafeWaveSize)) {
    const float s = x_in[row_base + i] + residual_in[row_base + i];
    if (residual_sum_out != nullptr) {
      residual_sum_out[row_base + i] = s;
    }
    sq_acc = dsa_safe_fma_f32(s, s, sq_acc);
  }
  const float sum_sq = dsa_safe_wave32_reduce_sum(sq_acc);
  const float safe_eps = (isfinite(eps) && eps > 0.0f) ? eps : kDsaSafeDefaultRmsEps;
  const float mean_sq = isfinite(sum_sq) ? fmaxf(sum_sq / static_cast<float>(dim), 0.0f) : 0.0f;
  const float inv_rms = 1.0f / dsa_safe_sqrt_f32(mean_sq + safe_eps);

  for (int32_t i = lane; i < dim; i += static_cast<int32_t>(kDsaSafeWaveSize)) {
    const float s = x_in[row_base + i] + residual_in[row_base + i];
    const float w = (weight != nullptr) ? weight[i] : 1.0f;
    norm_out[row_base + i] = (s * inv_rms) * w;
  }
}

// ---------------------------------------------------------------------------
// Kernel 3a (vllm#69176): top_k_per_row_decode_unsplit_strided_kernel
//   Single-block unsplit top-k for strided logits (stride1 != 1) or narrow rows.
//   Reads logits[row * stride0 + col * stride1] directly so rowStart is NEVER
//   double-added across split sub-blocks.
//   Grid:  (num_rows, 1, 1)
//   Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2)
void top_k_per_row_decode_unsplit_strided_kernel(
    const float* __restrict__ logits,     // strided [num_rows, width]
    int32_t* __restrict__ topk_indices,   // [num_rows, k]
    float* __restrict__ topk_values,      // [num_rows, k] or nullptr
    int32_t num_rows,
    int64_t width,
    int64_t stride0,
    int64_t stride1,
    int32_t k) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_rows || width <= 0 ||
      width > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) || k <= 0) {
    return;
  }
  const int32_t eff_k = (static_cast<int64_t>(k) < width) ? k : static_cast<int32_t>(width);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  alignas(16) __shared__ float smem_best_val[kDsaSafeBlockThreads];
  alignas(16) __shared__ int32_t smem_best_idx[kDsaSafeBlockThreads];

  // Iterative parallel argmax extraction with exact tie-breaking (smaller col wins).
  float prev_threshold = std::numeric_limits<float>::infinity();
  int32_t prev_idx = -1;

  for (int32_t rank = 0; rank < eff_k; ++rank) {
    float local_val = -std::numeric_limits<float>::infinity();
    int32_t local_idx = -1;

    for (int64_t col = static_cast<int64_t>(tid); col < width;
         col += static_cast<int64_t>(kDsaSafeBlockThreads)) {
      const float v = logits[topk_strided_elem_offset_i64(row, stride0, col, stride1)];
      const int32_t c32 = static_cast<int32_t>(col);
      const bool v_nan = isnan(v);
      const bool prev_nan = isnan(prev_threshold);
      const bool local_nan = isnan(local_val);
      const bool eligible = prev_nan
                                ? (v_nan && c32 > prev_idx)
                                : (v_nan || (v < prev_threshold) || (v == prev_threshold && c32 > prev_idx));
      const bool better = (local_idx < 0)
                              ? true
                              : (v_nan != local_nan ? !v_nan
                                                    : (!v_nan && v != local_val ? (v > local_val)
                                                                                : (c32 < local_idx)));
      if (eligible && better) {
        local_val = v;
        local_idx = c32;
      }
    }

    smem_best_val[tid] = local_val;
    smem_best_idx[tid] = local_idx;
    __syncthreads();

    for (uint32_t step = kDsaSafeBlockThreads >> 1u; step > 0u; step >>= 1u) {
      if (tid < static_cast<int32_t>(step)) {
        const float rv = smem_best_val[tid + static_cast<int32_t>(step)];
        const int32_t ri = smem_best_idx[tid + static_cast<int32_t>(step)];
        const float lv = smem_best_val[tid];
        const int32_t li = smem_best_idx[tid];
        const bool r_nan = isnan(rv);
        const bool l_nan = isnan(lv);
        const bool r_better =
            (li < 0) || (r_nan != l_nan ? !r_nan : (!r_nan && rv != lv ? (rv > lv) : (ri < li)));
        if (ri >= 0 && r_better) {
          smem_best_val[tid] = rv;
          smem_best_idx[tid] = ri;
        }
      }
      __syncthreads();
    }

    if (tid == 0) {
      const int64_t out_pos = static_cast<int64_t>(row) * k + rank;
      topk_indices[out_pos] = smem_best_idx[0];
      if (topk_values != nullptr) {
        topk_values[out_pos] = smem_best_val[0];
      }
    }
    prev_threshold = smem_best_val[0];
    prev_idx = smem_best_idx[0];
    __syncthreads();
  }
}

#endif // defined(__HIPCC__)

// ===========================================================================
// PART 2: C++20 Host Reference / Emulation Implementations
// ===========================================================================

// PR 1 (vllm#59628 + #61774) Host Reference: Single-pass sparse decode
inline bool dsa_gfx11_single_pass_decode_ref(
    const float* q_in,
    const float* k_cache,
    const float* v_cache,
    const int32_t* topk_indices,
    float* out,
    const DsaSplitKDecodeConfig& cfg) {
  if (!is_valid_dsa_splitk_config(cfg) ||
      q_in == nullptr || k_cache == nullptr || v_cache == nullptr ||
      topk_indices == nullptr || out == nullptr) {
    return false;
  }
  const float scale = (cfg.scale > 0.0f)
                          ? cfg.scale
                          : (1.0f / dsa_safe_sqrt_f32(static_cast<float>(cfg.head_dim_qk)));
  std::vector<float> acc(static_cast<size_t>(cfg.head_dim_v), 0.0f);

  for (int32_t b = 0; b < cfg.batch_size; ++b) {
    const int64_t idx_base = static_cast<int64_t>(b) * cfg.num_selected_kv;
    for (int32_t h = 0; h < cfg.num_heads; ++h) {
      const int64_t bh = static_cast<int64_t>(b) * cfg.num_heads + h;
      const int64_t q_base = bh * cfg.head_dim_qk;
      const int64_t o_base = bh * cfg.head_dim_v;
      std::fill(acc.begin(), acc.end(), 0.0f);
      float m_cur = -std::numeric_limits<float>::infinity();
      float l_cur = 0.0f;

      for (int32_t t = 0; t < cfg.num_selected_kv; ++t) {
        const int32_t slot = topk_indices[idx_base + t];
        if (slot < 0) {
          continue;
        }
        const int64_t k_base = static_cast<int64_t>(slot) * cfg.head_dim_qk;
        const int64_t v_base = static_cast<int64_t>(slot) * cfg.head_dim_v;
        float dot = 0.0f;
        for (int32_t d = 0; d < cfg.head_dim_qk; ++d) {
          dot = dsa_safe_fma_f32(q_in[q_base + d], k_cache[k_base + d], dot);
        }
        const float score = dot * scale;
        if (!std::isfinite(score)) {
          continue;
        }
        const float m_new = dsa_safe_fmax_f32(m_cur, score);
        const float alpha = (l_cur > 0.0f) ? dsa_safe_exp_f32(m_cur - m_new) : 0.0f;
        const float p = dsa_safe_exp_f32(score - m_new);
        l_cur = alpha * l_cur + p;
        for (int32_t dv = 0; dv < cfg.head_dim_v; ++dv) {
          acc[static_cast<size_t>(dv)] =
              dsa_safe_fma_f32(p, v_cache[v_base + dv], alpha * acc[static_cast<size_t>(dv)]);
        }
        m_cur = m_new;
      }

      const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
      for (int32_t dv = 0; dv < cfg.head_dim_v; ++dv) {
        out[o_base + dv] = acc[static_cast<size_t>(dv)] * inv_l;
      }
    }
  }
  return true;
}

// PR 1 (vllm#59628 + #61774) Host Emulation: 2-stage non-Po2 Split-K decode
inline bool dsa_gfx11_splitk_decode_host(
    const float* q_in,
    const float* k_cache,
    const float* v_cache,
    const int32_t* topk_indices,
    float* out,
    const DsaSplitKDecodeConfig& cfg) {
  if (!is_valid_dsa_splitk_config(cfg) ||
      q_in == nullptr || k_cache == nullptr || v_cache == nullptr ||
      topk_indices == nullptr || out == nullptr) {
    return false;
  }
  const float scale = (cfg.scale > 0.0f)
                          ? cfg.scale
                          : (1.0f / dsa_safe_sqrt_f32(static_cast<float>(cfg.head_dim_qk)));
  const size_t total_bhs =
      static_cast<size_t>(cfg.batch_size) * static_cast<size_t>(cfg.num_heads) *
      static_cast<size_t>(cfg.num_splits);
  std::vector<float> partial_m(total_bhs, -std::numeric_limits<float>::infinity());
  std::vector<float> partial_l(total_bhs, 0.0f);
  std::vector<float> partial_o(total_bhs * static_cast<size_t>(cfg.head_dim_v), 0.0f);

  const int64_t kv_per_split_64 =
      (static_cast<int64_t>(cfg.num_selected_kv) + static_cast<int64_t>(cfg.num_splits) - 1LL) /
      static_cast<int64_t>(cfg.num_splits);

  // Stage 1: Split-K online softmax across arbitrary non-Po2 head_dim_qk
  for (int32_t b = 0; b < cfg.batch_size; ++b) {
    const int64_t idx_base = static_cast<int64_t>(b) * cfg.num_selected_kv;
    for (int32_t h = 0; h < cfg.num_heads; ++h) {
      const int64_t bh = static_cast<int64_t>(b) * cfg.num_heads + h;
      const int64_t q_base = bh * cfg.head_dim_qk;
      for (int32_t s = 0; s < cfg.num_splits; ++s) {
        const int64_t kv_begin_64 = static_cast<int64_t>(s) * kv_per_split_64;
        const int64_t kv_end_64 =
            std::min<int64_t>(kv_begin_64 + kv_per_split_64, static_cast<int64_t>(cfg.num_selected_kv));
        const int32_t kv_begin = (kv_begin_64 < static_cast<int64_t>(cfg.num_selected_kv))
                                     ? static_cast<int32_t>(kv_begin_64)
                                     : cfg.num_selected_kv;
        const int32_t kv_end = static_cast<int32_t>(kv_end_64);
        const size_t bhs = static_cast<size_t>(bh * cfg.num_splits + s);
        const size_t po_base = bhs * static_cast<size_t>(cfg.head_dim_v);
        if (kv_begin >= kv_end) {
          continue;
        }
        float m_cur = -std::numeric_limits<float>::infinity();
        float l_cur = 0.0f;
        for (int32_t t = kv_begin; t < kv_end; ++t) {
          const int32_t slot = topk_indices[idx_base + t];
          if (slot < 0) {
            continue;
          }
          const int64_t k_base = static_cast<int64_t>(slot) * cfg.head_dim_qk;
          const int64_t v_base = static_cast<int64_t>(slot) * cfg.head_dim_v;
          float dot = 0.0f;
          for (int32_t d = 0; d < cfg.head_dim_qk; ++d) {
            dot = dsa_safe_fma_f32(q_in[q_base + d], k_cache[k_base + d], dot);
          }
          const float score = dot * scale;
          if (!std::isfinite(score)) {
            continue;
          }
          const float m_new = dsa_safe_fmax_f32(m_cur, score);
          const float alpha = (l_cur > 0.0f) ? dsa_safe_exp_f32(m_cur - m_new) : 0.0f;
          const float p = dsa_safe_exp_f32(score - m_new);
          l_cur = alpha * l_cur + p;
          for (int32_t dv = 0; dv < cfg.head_dim_v; ++dv) {
            partial_o[po_base + static_cast<size_t>(dv)] = dsa_safe_fma_f32(
                p, v_cache[v_base + dv], alpha * partial_o[po_base + static_cast<size_t>(dv)]);
          }
          m_cur = m_new;
        }
        partial_m[bhs] = m_cur;
        partial_l[bhs] = l_cur;
        if (l_cur > 0.0f) {
          const float inv_l = 1.0f / l_cur;
          for (int32_t dv = 0; dv < cfg.head_dim_v; ++dv) {
            partial_o[po_base + static_cast<size_t>(dv)] *= inv_l;
          }
        }
      }
    }
  }

  // Stage 2: Log-sum-exp combine across num_splits
  for (int32_t b = 0; b < cfg.batch_size; ++b) {
    for (int32_t h = 0; h < cfg.num_heads; ++h) {
      const int64_t bh = static_cast<int64_t>(b) * cfg.num_heads + h;
      const size_t split_base = static_cast<size_t>(bh * cfg.num_splits);
      const int64_t o_base = bh * cfg.head_dim_v;
      float m_max = -std::numeric_limits<float>::infinity();
      for (int32_t s = 0; s < cfg.num_splits; ++s) {
        if (partial_l[split_base + static_cast<size_t>(s)] > 0.0f) {
          m_max = dsa_safe_fmax_f32(m_max, partial_m[split_base + static_cast<size_t>(s)]);
        }
      }
      float denom = 0.0f;
      for (int32_t s = 0; s < cfg.num_splits; ++s) {
        const float ls = partial_l[split_base + static_cast<size_t>(s)];
        if (ls > 0.0f) {
          denom += ls * dsa_safe_exp_f32(partial_m[split_base + static_cast<size_t>(s)] - m_max);
        }
      }
      for (int32_t dv = 0; dv < cfg.head_dim_v; ++dv) {
        float acc = 0.0f;
        if (denom > 0.0f) {
          for (int32_t s = 0; s < cfg.num_splits; ++s) {
            const float ls = partial_l[split_base + static_cast<size_t>(s)];
            if (ls > 0.0f) {
              const float w =
                  ls * dsa_safe_exp_f32(partial_m[split_base + static_cast<size_t>(s)] - m_max);
              const size_t po_idx =
                  (split_base + static_cast<size_t>(s)) * static_cast<size_t>(cfg.head_dim_v) +
                  static_cast<size_t>(dv);
              acc = dsa_safe_fma_f32(w, partial_o[po_idx], acc);
            }
          }
          acc /= denom;
        }
        out[o_base + dv] = acc;
      }
    }
  }
  return true;
}

// PR 2a (vllm#75400) Host Emulation: FP8 indexer logits with int64_t row offset widening.
// Supports optional `base_offset_i64` windowing so tests can verify global row=2048,
// stride=1,048,576 (offset = 2,147,483,648 > INT32_MAX) into a compact output window.
inline bool dsa_fp8_indexer_logits_i64_host(
    const float* q_idx,
    const float* head_weights,
    const uint8_t* k_idx_fp8,
    float* logits_window_out,
    int64_t logits_window_base_i64,
    int64_t logits_window_len,
    int32_t row_start,
    int32_t num_rows,
    int32_t num_cols,
    int32_t row_stride,
    int32_t idx_heads,
    int32_t idx_dim,
    float k_scale,
    int64_t* out_max_computed_offset_i64 = nullptr) {
  if (q_idx == nullptr || head_weights == nullptr || k_idx_fp8 == nullptr ||
      logits_window_out == nullptr || num_rows <= 0 || num_cols <= 0 ||
      row_stride < num_cols || idx_heads <= 0 || idx_dim <= 0) {
    return false;
  }
  int64_t max_off = -1;
  for (int32_t local_row = 0; local_row < num_rows; ++local_row) {
    const int32_t global_row = row_start + local_row;
    const int64_t row_off = dsa_fp8_indexer_row_offset_i64(global_row, row_stride);
    if (row_off < 0) {
      return false;
    }
    for (int32_t col = 0; col < num_cols; ++col) {
      const int64_t elem_off = row_off + static_cast<int64_t>(col);
      if (elem_off > max_off) {
        max_off = elem_off;
      }
      const int64_t rel = elem_off - logits_window_base_i64;
      if (rel < 0 || rel >= logits_window_len) {
        return false;
      }
      const int64_t k_base = static_cast<int64_t>(col) * idx_dim;
      float total_score = 0.0f;
      for (int32_t h = 0; h < idx_heads; ++h) {
        const int64_t q_base = (static_cast<int64_t>(local_row) * idx_heads + h) * idx_dim;
        float dot = 0.0f;
        for (int32_t d = 0; d < idx_dim; ++d) {
          const float kv = dsa_safe_fp8_e4m3_to_f32(k_idx_fp8[k_base + d]) * k_scale;
          dot = dsa_safe_fma_f32(q_idx[q_base + d], kv, dot);
        }
        const float relu_dot = (dot > 0.0f) ? dot : 0.0f;
        const float w = head_weights[static_cast<int64_t>(local_row) * idx_heads + h];
        total_score = dsa_safe_fma_f32(w, relu_dot, total_score);
      }
      logits_window_out[rel] = total_score;
    }
  }
  if (out_max_computed_offset_i64 != nullptr) {
    *out_max_computed_offset_i64 = max_off;
  }
  return true;
}

// PR 2b (vllm#75400) Host Emulation: Non-donating RMSNorm (retains residual_in untouched).
inline bool dsa_non_donating_rms_norm_host(
    const float* x_in,
    const float* residual_in,
    const float* weight,
    float* norm_out,
    float* residual_sum_out,
    int32_t num_rows,
    int32_t dim,
    float eps,
    bool shortcut_moe_pos1 = kShortcutMoePos1) {
  if (x_in == nullptr || residual_in == nullptr || norm_out == nullptr ||
      num_rows < 0 || dim <= 0) {
    return false;
  }
  if (num_rows == 0) {
    return true;
  }
  const size_t total = static_cast<size_t>(num_rows) * static_cast<size_t>(dim);
  if (!can_run_non_donating_rms_norm(residual_in, norm_out, residual_sum_out, total, shortcut_moe_pos1)) {
    return false;
  }
  const float safe_eps = (std::isfinite(eps) && eps > 0.0f) ? eps : kDsaSafeDefaultRmsEps;
  for (int32_t r = 0; r < num_rows; ++r) {
    const int64_t base = static_cast<int64_t>(r) * dim;
    float sq_sum = 0.0f;
    for (int32_t i = 0; i < dim; ++i) {
      const float s = x_in[base + i] + residual_in[base + i];
      if (residual_sum_out != nullptr) {
        residual_sum_out[base + i] = s;
      }
      sq_sum = dsa_safe_fma_f32(s, s, sq_sum);
    }
    const float mean_sq = std::isfinite(sq_sum) ? std::max(sq_sum / static_cast<float>(dim), 0.0f) : 0.0f;
    const float inv_rms = 1.0f / dsa_safe_sqrt_f32(mean_sq + safe_eps);
    for (int32_t i = 0; i < dim; ++i) {
      const float s = x_in[base + i] + residual_in[base + i];
      const float w = (weight != nullptr) ? weight[i] : 1.0f;
      norm_out[base + i] = (s * inv_rms) * w;
    }
  }
  return true;
}

// PR 3 (vllm#69176) Host Emulation: top_k_per_row_decode with strided-logit split guard.
// Contiguous stride1 == 1 on width >= 200,000 uses multi-partition split top-k;
// strided stride1 != 1 ALWAYS routes to unsplit single-block top-k (never double-adds rowStart).
struct TopKPair {
  float value = -std::numeric_limits<float>::infinity();
  int32_t index = -1;
};

inline bool topk_pair_better(const TopKPair& a, const TopKPair& b) {
  const bool a_nan = std::isnan(a.value);
  const bool b_nan = std::isnan(b.value);
  if (a_nan != b_nan) {
    return !a_nan;
  }
  if (!a_nan && a.value != b.value) {
    return a.value > b.value;
  }
  return a.index < b.index;
}

inline bool top_k_per_row_decode_host(
    const float* logits,
    int32_t* topk_indices_out,
    float* topk_values_out,
    int32_t num_rows,
    int64_t width,
    int64_t stride0,
    int64_t stride1,
    int32_t k,
    TopKDecodeRoute* out_selected_route = nullptr) {
  if (logits == nullptr || topk_indices_out == nullptr ||
      num_rows <= 0 || width <= 0 ||
      width > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      stride1 <= 0 || k <= 0 || k > kDsaSafeTopKMaxSupportedK) {
    return false;
  }
  const TopKDecodeRoute route = select_topk_per_row_decode_route(width, stride1);
  if (out_selected_route != nullptr) {
    *out_selected_route = route;
  }
  const int32_t eff_k = (static_cast<int64_t>(k) < width) ? k : static_cast<int32_t>(width);

  if (route == TopKDecodeRoute::FastSplitContiguous) {
    // Fast split path: ONLY entered when stride1 == 1 and width >= 200,000.
    // Partition row into 8 contiguous chunks, take per-chunk top-k, then merge.
    constexpr int64_t kNumPartitions = 8;
    const int64_t part_size = (width + kNumPartitions - 1) / kNumPartitions;
    std::vector<TopKPair> part_buf;
    std::vector<TopKPair> merged;
    merged.reserve(static_cast<size_t>(kNumPartitions) * static_cast<size_t>(eff_k));

    for (int32_t r = 0; r < num_rows; ++r) {
      merged.clear();
      const int64_t row_base = static_cast<int64_t>(r) * stride0;
      for (int64_t p = 0; p < kNumPartitions; ++p) {
        const int64_t col_start = p * part_size;
        if (col_start >= width) {
          break;
        }
        const int64_t col_end = std::min(col_start + part_size, width);
        const size_t part_len = static_cast<size_t>(col_end - col_start);
        part_buf.resize(part_len);
        for (int64_t c = col_start; c < col_end; ++c) {
          part_buf[static_cast<size_t>(c - col_start)] =
              TopKPair{logits[row_base + c], static_cast<int32_t>(c)};
        }
        const size_t keep = std::min(static_cast<size_t>(eff_k), part_len);
        if (keep < part_len) {
          std::nth_element(
              part_buf.begin(),
              part_buf.begin() + static_cast<ptrdiff_t>(keep),
              part_buf.end(),
              topk_pair_better);
        }
        merged.insert(
            merged.end(),
            part_buf.begin(),
            part_buf.begin() + static_cast<ptrdiff_t>(keep));
      }
      if (merged.size() > static_cast<size_t>(eff_k)) {
        std::nth_element(
            merged.begin(),
            merged.begin() + static_cast<ptrdiff_t>(eff_k),
            merged.end(),
            topk_pair_better);
        merged.resize(static_cast<size_t>(eff_k));
      }
      std::sort(merged.begin(), merged.end(), topk_pair_better);
      const int64_t out_base = static_cast<int64_t>(r) * k;
      for (int32_t i = 0; i < eff_k; ++i) {
        topk_indices_out[out_base + i] = merged[static_cast<size_t>(i)].index;
        if (topk_values_out != nullptr) {
          topk_values_out[out_base + i] = merged[static_cast<size_t>(i)].value;
        }
      }
    }
    return true;
  }

  // UnsplitSingleBlockStrided path: reads logits[r * stride0 + col * stride1] directly
  // in a single pass with zero split chunk offset arithmetic.
  std::vector<TopKPair> row_buf(static_cast<size_t>(width));
  for (int32_t r = 0; r < num_rows; ++r) {
    for (int64_t col = 0; col < width; ++col) {
      const int64_t off = topk_strided_elem_offset_i64(r, stride0, col, stride1);
      row_buf[static_cast<size_t>(col)] = TopKPair{logits[off], static_cast<int32_t>(col)};
    }
    if (static_cast<size_t>(eff_k) < row_buf.size()) {
      std::nth_element(
          row_buf.begin(),
          row_buf.begin() + static_cast<ptrdiff_t>(eff_k),
          row_buf.end(),
          topk_pair_better);
    }
    std::sort(
        row_buf.begin(),
        row_buf.begin() + static_cast<ptrdiff_t>(eff_k),
        topk_pair_better);
    const int64_t out_base = static_cast<int64_t>(r) * k;
    for (int32_t i = 0; i < eff_k; ++i) {
      topk_indices_out[out_base + i] = row_buf[static_cast<size_t>(i)].index;
      if (topk_values_out != nullptr) {
        topk_values_out[out_base + i] = row_buf[static_cast<size_t>(i)].value;
      }
    }
  }
  return true;
}

} // namespace strata::nemochonk::hip
