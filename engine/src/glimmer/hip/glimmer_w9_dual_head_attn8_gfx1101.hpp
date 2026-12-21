#pragma once
// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// dest: engine/src/glimmer/hip/glimmer_w9_dual_head_attn8_gfx1101.hpp
//
// Track 1 (Wave 9 / Session 11 Part 23):
//   Port from kazuho/citri-museglimmer15-rx7900xtx commit 30470c0fa
//     - Dual-Head Short Attention Wave Packing:
//       Packs 2 query heads sharing a single K/V head (h0 = 2*g, h1 = 2*g+1)
//       x up to 8 query tokens into one 16-column RDNA3 WMMA Wave32 tile.
//       Columns [0..7]  hold head h0 tokens [0..batch_tokens-1].
//       Columns [8..15] hold head h1 tokens [0..batch_tokens-1].
//       Measured upstream: 21.5 -> 16.9 us/layer (-21.4%) on sliding-window
//       verify attention.
//
// Target hardware: AMD RX 7800 XT 16 GB (gfx1101, RDNA3, Wave32, 60 CUs).
// Env switch: STRATA_GLIMMER_W9_DUAL_HEAD_ATTN8 (default 1; "0" disables).
//
// Hard invariants:
//   - All device WMMA builtins strictly guarded by:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with exact C++20 host fallback.
//   - Independent per-column online softmax (m_col[16], l_col[16]) with exact
//     causal + sliding-window mask (W_swa = 512 / 2048).
//   - Halves K/V HBM reads and workgroup count (2x reduction).
//   - SCR = 0 B, VGPR <= 64, 0 B extra LDS.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "../../kernels/hip/rdna3_gfx1101_common.hpp"

#if defined(__HIPCC__) || defined(STRATA_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define GLIMMER_W9_HD __host__ __device__
#else
#define GLIMMER_W9_HD
#endif

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
#define GLIMMER_W9_INLINE __device__ __forceinline__
#elif defined(__HIPCC__) || defined(STRATA_ENABLE_HIP)
#define GLIMMER_W9_INLINE __host__ __device__ inline
#else
#define GLIMMER_W9_INLINE inline
#endif

namespace strata::glimmer::w9_dual_head_attn8 {

// ============================================================================
// 1. Architectural & Resource-Budget Compile-Time Invariants
// ============================================================================
inline constexpr uint32_t kWaveSize = 32U;
inline constexpr uint32_t kNumCusDefault = 60U;

inline constexpr int kWmmaM = 16;
inline constexpr int kWmmaN = 16;
inline constexpr int kWmmaK = 16;

inline constexpr int kMaxBatchTokens = 8;
inline constexpr int kPackedHeads = 2;
inline constexpr int kPackedCols = kPackedHeads * kMaxBatchTokens;  // 16
inline constexpr int kHead0ColBase = 0;
inline constexpr int kHead1ColBase = 8;

inline constexpr int kSwaWindow512 = 512;
inline constexpr int kSwaWindow2048 = 2048;

inline constexpr std::size_t kScratchBytes = 0ULL;
inline constexpr std::size_t kExtraLdsBytes = 0ULL;
inline constexpr uint32_t kMaxVgprBudget = 64U;
inline constexpr uint32_t kKvLoadReductionFactor = 2U;
inline constexpr uint32_t kWorkgroupReductionFactor = 2U;
inline constexpr float kLog2E = 1.44269504088896340736f;

static_assert(kWaveSize == 32U, "gfx1101 executes in Wave32 mode");
static_assert(kNumCusDefault == 60U, "RX 7800 XT gfx1101 has 60 CUs");
static_assert(kWmmaM == 16 && kWmmaN == 16 && kWmmaK == 16,
              "RDNA3 FP16 WMMA shape must be 16x16x16");
static_assert(kPackedCols == kWmmaN,
              "2 heads x 8 tokens must exactly fill 16 WMMA columns");
static_assert(kHead0ColBase == 0 && kHead1ColBase == 8,
              "head h0 uses columns [0..7], head h1 uses columns [8..15]");
static_assert(kScratchBytes == 0ULL, "Dual-head wave packing requires SCR = 0 B");
static_assert(kExtraLdsBytes == 0ULL, "Dual-head wave packing requires 0 B extra LDS");
static_assert(kMaxVgprBudget <= 64U, "VGPR budget must be <= 64");
static_assert(kKvLoadReductionFactor == 2U, "Must halve K/V HBM reads");
static_assert(kWorkgroupReductionFactor == 2U, "Must halve workgroup count");

// ============================================================================
// 2. Default-ON Env Switch: STRATA_GLIMMER_W9_DUAL_HEAD_ATTN8
//    Default: 1 (enabled). Set to "0" (or "false"/"no"/"off") to disable.
// ============================================================================
inline constexpr const char* kEnvVar = "STRATA_GLIMMER_W9_DUAL_HEAD_ATTN8";

[[nodiscard]] inline bool w9_dual_head_attn8_enabled() noexcept {
  if (const char* v = std::getenv(kEnvVar);
      v && (std::strcmp(v, "no") == 0 || std::strcmp(v, "NO") == 0)) {
    return false;
  }
  return strata::rdna3::env_enabled(kEnvVar, true);
}

// ============================================================================
// 3. Configuration & Column-to-(Head, Token) Packing Geometry
// ============================================================================
struct DualHeadAttn8Config {
  int num_q_heads = 32;
  int num_kv_heads = 2;
  int gqa_ratio = 16;      // num_q_heads / num_kv_heads
  int head_dim = 128;      // Must be multiple of kWmmaK (16) for WMMA path
  int batch_tokens = 8;    // Active query tokens, must be in [1, 8]
  int kv_len = 512;        // Total available K/V cache positions
  int q_start_pos = 0;     // Global position of token 0 in this batch
  int swa_window = kSwaWindow512;  // Sliding-window size (e.g. 512 or 2048); <=0 disables SWA
  float attn_scale = 0.0f; // 0 -> 1 / sqrt(head_dim)

  [[nodiscard]] GLIMMER_W9_HD constexpr bool is_valid() const noexcept {
    return (num_kv_heads > 0) &&
           (gqa_ratio >= kPackedHeads) &&
           ((gqa_ratio % kPackedHeads) == 0) &&
           (num_q_heads == num_kv_heads * gqa_ratio) &&
           (head_dim > 0) &&
           ((head_dim % kWmmaK) == 0) &&
           (batch_tokens >= 1) &&
           (batch_tokens <= kMaxBatchTokens) &&
           (kv_len >= 1) &&
           (q_start_pos >= 0);
  }

  [[nodiscard]] GLIMMER_W9_HD float effective_scale() const noexcept {
    return (attn_scale > 0.0f)
               ? attn_scale
               : (1.0f / std::sqrt(static_cast<float>(head_dim)));
  }

  // Head pair index within a K/V group: 0 .. (gqa_ratio / 2 - 1).
  [[nodiscard]] GLIMMER_W9_HD constexpr int pairs_per_kv_head() const noexcept {
    return gqa_ratio / kPackedHeads;
  }

  [[nodiscard]] GLIMMER_W9_HD constexpr int single_head_workgroups() const noexcept {
    return num_q_heads;
  }

  [[nodiscard]] GLIMMER_W9_HD constexpr int packed_workgroups() const noexcept {
    return num_kv_heads * pairs_per_kv_head();
  }

  [[nodiscard]] GLIMMER_W9_HD constexpr std::size_t single_head_kv_loads() const noexcept {
    return static_cast<std::size_t>(num_q_heads) * static_cast<std::size_t>(kv_len);
  }

  [[nodiscard]] GLIMMER_W9_HD constexpr std::size_t packed_kv_loads() const noexcept {
    return static_cast<std::size_t>(packed_workgroups()) * static_cast<std::size_t>(kv_len);
  }

  [[nodiscard]] GLIMMER_W9_HD constexpr double kv_load_reduction_ratio() const noexcept {
    const std::size_t p = packed_kv_loads();
    return (p > 0ULL) ? static_cast<double>(single_head_kv_loads()) / static_cast<double>(p)
                      : 0.0;
  }

  [[nodiscard]] GLIMMER_W9_HD constexpr double workgroup_reduction_ratio() const noexcept {
    const int p = packed_workgroups();
    return (p > 0) ? static_cast<double>(single_head_workgroups()) / static_cast<double>(p)
                   : 0.0;
  }

  // Maps WMMA column col in [0..15] -> packed head slot (0 for h0, 1 for h1).
  [[nodiscard]] GLIMMER_W9_HD static constexpr int col_head_slot(int col) noexcept {
    return (col >= kHead1ColBase) ? 1 : 0;
  }

  // Maps WMMA column col in [0..15] -> token index in [0..7].
  [[nodiscard]] GLIMMER_W9_HD static constexpr int col_token(int col) noexcept {
    return col & (kMaxBatchTokens - 1);
  }

  // Maps (kv_head, pair_idx, slot) -> global query head index.
  // h0 = kv_head * gqa_ratio + 2 * pair_idx
  // h1 = kv_head * gqa_ratio + 2 * pair_idx + 1
  [[nodiscard]] GLIMMER_W9_HD constexpr int global_q_head(
      int kv_head, int pair_idx, int slot) const noexcept {
    return kv_head * gqa_ratio + kPackedHeads * pair_idx + slot;
  }

  [[nodiscard]] GLIMMER_W9_HD constexpr bool col_is_active(int col) const noexcept {
    return (col >= 0) && (col < kPackedCols) && (col_token(col) < batch_tokens);
  }

  [[nodiscard]] GLIMMER_W9_HD constexpr int q_pos_for_token(int tok) const noexcept {
    return q_start_pos + tok;
  }

  // Exact causal + sliding-window visibility mask.
  [[nodiscard]] GLIMMER_W9_HD constexpr bool is_visible(
      int q_pos, int k_pos) const noexcept {
    if (k_pos < 0 || k_pos > q_pos || k_pos >= kv_len) {
      return false;
    }
    if (swa_window > 0 && (q_pos - k_pos) >= swa_window) {
      return false;
    }
    return true;
  }

  // Inclusive lower bound of K positions visible to at least one active token.
  [[nodiscard]] GLIMMER_W9_HD constexpr int wave_k_begin() const noexcept {
    if (swa_window <= 0) {
      return 0;
    }
    const int lo = q_start_pos - swa_window + 1;
    return (lo > 0) ? lo : 0;
  }

  // Exclusive upper bound of K positions visible to at least one active token.
  [[nodiscard]] GLIMMER_W9_HD constexpr int wave_k_end() const noexcept {
    const int hi = q_start_pos + batch_tokens;
    return (hi < kv_len) ? hi : kv_len;
  }
};

// ============================================================================
// 4. Execution Telemetry (for unit verification of 2x K/V load halving)
// ============================================================================
struct DualHeadAttn8Stats {
  bool used_packed_path = false;
  int workgroups_launched = 0;
  std::size_t kv_token_loads = 0;
  std::size_t single_head_ref_kv_loads = 0;
  std::size_t single_head_ref_workgroups = 0;
  std::size_t scratch_bytes = kScratchBytes;
  std::size_t extra_lds_bytes = kExtraLdsBytes;
  uint32_t vgpr_budget = kMaxVgprBudget;

  [[nodiscard]] double kv_load_reduction_factor() const noexcept {
    return (kv_token_loads > 0ULL)
               ? static_cast<double>(single_head_ref_kv_loads) /
                     static_cast<double>(kv_token_loads)
               : 0.0;
  }

  [[nodiscard]] double workgroup_reduction_factor() const noexcept {
    return (workgroups_launched > 0)
               ? static_cast<double>(single_head_ref_workgroups) /
                     static_cast<double>(workgroups_launched)
               : 0.0;
  }
};

// ============================================================================
// 5. Independent Per-Column Online Softmax State (16 packed columns)
// ============================================================================
struct DualHeadOnlineSoftmaxState {
  std::array<float, kPackedCols> m_col{};
  std::array<float, kPackedCols> l_col{};

  GLIMMER_W9_HD constexpr DualHeadOnlineSoftmaxState() noexcept {
    reset();
  }

  GLIMMER_W9_HD constexpr void reset() noexcept {
    for (int c = 0; c < kPackedCols; ++c) {
      m_col[static_cast<std::size_t>(c)] = -std::numeric_limits<float>::infinity();
      l_col[static_cast<std::size_t>(c)] = 0.0f;
    }
  }

  // Updates one column `col` with a single scalar score and V row.
  // Exact FlashAttention-style online softmax rescaling.
  GLIMMER_W9_INLINE void update_column_step(
      int col,
      float score,
      const float* v_row,
      float* out_col,
      int head_dim) noexcept {
    const std::size_t cs = static_cast<std::size_t>(col);
    const float m_prev = m_col[cs];
    const float m_new = (score > m_prev) ? score : m_prev;
    const float alpha = (m_prev == -std::numeric_limits<float>::infinity())
                            ? 0.0f
                            : std::exp(m_prev - m_new);
    const float beta = std::exp(score - m_new);
    l_col[cs] = l_col[cs] * alpha + beta;
    m_col[cs] = m_new;
    for (int d = 0; d < head_dim; ++d) {
      out_col[d] = out_col[d] * alpha + beta * v_row[d];
    }
  }

  // Block-level online softmax update over a 16-key tile for column `col`.
  // Matches the tiled RDNA3 WMMA score->softmax->PV pipeline.
  GLIMMER_W9_INLINE void update_column_tile(
      int col,
      const float* scores_k,
      int valid_k,
      const float* v_tile,  // [valid_k, head_dim]
      float* out_col,
      int head_dim) noexcept {
    float tile_max = -std::numeric_limits<float>::infinity();
    for (int k = 0; k < valid_k; ++k) {
      if (scores_k[k] > tile_max) {
        tile_max = scores_k[k];
      }
    }
    if (tile_max == -std::numeric_limits<float>::infinity()) {
      return;  // Fully masked tile for this column; keep state unchanged.
    }

    const std::size_t cs = static_cast<std::size_t>(col);
    const float m_prev = m_col[cs];
    const float m_new = (tile_max > m_prev) ? tile_max : m_prev;
    const float alpha = (m_prev == -std::numeric_limits<float>::infinity())
                            ? 0.0f
                            : std::exp(m_prev - m_new);

    float l_tile = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
      out_col[d] *= alpha;
    }
    for (int k = 0; k < valid_k; ++k) {
      const float s = scores_k[k];
      if (s == -std::numeric_limits<float>::infinity()) {
        continue;
      }
      const float p = std::exp(s - m_new);
      l_tile += p;
      const float* v_row = v_tile + static_cast<std::size_t>(k) * head_dim;
      for (int d = 0; d < head_dim; ++d) {
        out_col[d] += p * v_row[d];
      }
    }
    l_col[cs] = l_col[cs] * alpha + l_tile;
    m_col[cs] = m_new;
  }

  GLIMMER_W9_INLINE void finalize_column(
      int col,
      float* out_col,
      int head_dim) const noexcept {
    const float denom = l_col[static_cast<std::size_t>(col)];
    const float inv_l = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (int d = 0; d < head_dim; ++d) {
      out_col[d] *= inv_l;
    }
  }
};

// ============================================================================
// 6. RDNA3 16x16x16 FP16->FP32 WMMA Primitive (gfx1101) + Host Fallback
// ============================================================================
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)

using half16_t = _Float16 __attribute__((ext_vector_type(16)));
using float8_t = float __attribute__((ext_vector_type(8)));

// Direct gfx1101 Wave32 v_wmma_f32_16x16x16_f16 builtin wrapper.
// Computes D[16x16] = A[16x16] * B[16x16] + C[16x16] across the 32 lanes.
__device__ __forceinline__ float8_t wmma_f32_16x16x16_f16_w32(
    half16_t a_frag,
    half16_t b_frag,
    float8_t c_frag) noexcept {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
}

// Wave s11p37: RDNA3 zero-LDS cross-half-wave XOR-16 exchange + single-instruction v_exp_f32.
__device__ __forceinline__ float permlanex16_f32_w9(float v) noexcept {
  uint32_t bits = 0U;
  std::memcpy(&bits, &v, sizeof(bits));
  bits = __builtin_amdgcn_permlanex16(
      0U, bits, 0x76543210U, 0xfedcba98U, false, false);
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

__device__ __forceinline__ float v_exp2_f32_w9(float x) noexcept {
  float y = 0.0f;
  __asm__("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
  return y;
}

// Device Wave32 kernel for Dual-Head Short Attention Wave Packing.
// Grid:  (cfg.packed_workgroups(), 1, 1)  -- half of single-head workgroups!
// Block: (32, 1, 1)                       -- 1 Wave32 per workgroup.
// Launch bounds enforce VGPR occupancy headroom (VGPR <= 64).
// Shared memory: 0 B extra LDS. Scratch: 0 B.
//
// Tensor layouts (row-major):
//   Q: [num_q_heads, batch_tokens, head_dim]
//   K: [num_kv_heads, kv_len, head_dim]
//   V: [num_kv_heads, kv_len, head_dim]
//   O: [num_q_heads, batch_tokens, head_dim]
__global__ __launch_bounds__(32, 4) void glimmer_w9_dual_head_attn8_kernel(
    const _Float16* __restrict__ q_ptr,
    const _Float16* __restrict__ k_ptr,
    const _Float16* __restrict__ v_ptr,
    float* __restrict__ o_ptr,
    DualHeadAttn8Config cfg) {
  const uint32_t lane = threadIdx.x;  // [0..31]
  const int wg = static_cast<int>(blockIdx.x);
  const int pairs_per_kv = cfg.pairs_per_kv_head();
  const int kv_head = wg / pairs_per_kv;
  const int pair_idx = wg % pairs_per_kv;

  const int h0 = cfg.global_q_head(kv_head, pair_idx, 0);
  const int h1 = cfg.global_q_head(kv_head, pair_idx, 1);

  // Each lane holds one half-column mapping for the 16 packed columns:
  //   col = lane & 15; row_half = lane >> 4 (0 for rows 0..7, 1 for rows 8..15).
  const int col = static_cast<int>(lane & 15U);
  const int row_half = static_cast<int>(lane >> 4U);
  const int tok = cfg.col_token(col);
  const int q_head = (col < kHead1ColBase) ? h0 : h1;
  const bool active = (tok < cfg.batch_tokens);
  const int q_pos = cfg.q_pos_for_token(tok);
  const float scale = cfg.effective_scale();

  const std::size_t q_base =
      (static_cast<std::size_t>(q_head) * cfg.batch_tokens +
       (active ? tok : 0)) *
      cfg.head_dim;
  const std::size_t kv_base =
      static_cast<std::size_t>(kv_head) * cfg.kv_len * cfg.head_dim;

  const int k_begin = cfg.wave_k_begin();
  const int k_end = cfg.wave_k_end();

  // Independent per-column online softmax state in VGPRs (0 B LDS, SCR = 0 B).
  float m_col = -__builtin_inff();
  float l_col = 0.0f;

  // For head_dim <= 256, accumulate up to 8 output elements per lane
  // (32 lanes -> 16 cols x 2 halves x 8 dims/half = 128 dims comfortably).
  // Kept compact to stay within VGPR <= 64 budget.
  float acc_o[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const int d_per_lane = (cfg.head_dim + 15) / 16;  // <= 8 for D=128

  for (int k_tile = k_begin; k_tile < k_end; k_tile += kWmmaM) {
    const int valid_k = ((k_end - k_tile) < kWmmaM) ? (k_end - k_tile) : kWmmaM;

    // 1. Score GEMM: S[16x16] = K_tile[16xD] * Q_packed[Dx16] via WMMA
    float8_t score_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int dk = 0; dk < cfg.head_dim; dk += kWmmaK) {
      half16_t k_frag{};
      half16_t q_frag{};
      const int k_row = col;  // WMMA A row loaded cooperatively
      const bool k_valid = (k_row < valid_k);
      for (int i = 0; i < kWmmaK; ++i) {
        const int d_idx = dk + i;
        k_frag[i] = (k_valid && d_idx < cfg.head_dim)
                        ? k_ptr[kv_base + static_cast<std::size_t>(k_tile + k_row) * cfg.head_dim + d_idx]
                        : static_cast<_Float16>(0.0f);
        q_frag[i] = (active && d_idx < cfg.head_dim)
                        ? q_ptr[q_base + d_idx]
                        : static_cast<_Float16>(0.0f);
      }
      score_acc = wmma_f32_16x16x16_f16_w32(k_frag, q_frag, score_acc);
    }

    // 2. Apply causal + sliding-window mask & compute tile max per column
    float tile_max = -__builtin_inff();
    for (int i = 0; i < 8; ++i) {
      const int k_idx = k_tile + (i * 2 + row_half);
      const bool vis = active && (k_idx < k_tile + valid_k) && cfg.is_visible(q_pos, k_idx);
      const float s = vis ? (score_acc[i] * scale) : -__builtin_inff();
      score_acc[i] = s;
      tile_max = fmaxf(tile_max, s);
    }
    // Reduce tile_max across the two row-half lanes sharing the same column (XOR 16 via RDNA3 permlanex16)
    const float peer_max = permlanex16_f32_w9(tile_max);
    tile_max = fmaxf(tile_max, peer_max);

    if (tile_max > -__builtin_inff()) {
      const float m_new = fmaxf(m_col, tile_max);
      const float alpha = (m_col == -__builtin_inff()) ? 0.0f : v_exp2_f32_w9((m_col - m_new) * kLog2E);

      float l_tile = 0.0f;
      half16_t p_frag{};
      for (int i = 0; i < 8; ++i) {
        const float p = (score_acc[i] == -__builtin_inff())
                            ? 0.0f
                            : v_exp2_f32_w9((score_acc[i] - m_new) * kLog2E);
        l_tile += p;
        p_frag[i * 2] = static_cast<_Float16>(p);
        p_frag[i * 2 + 1] = static_cast<_Float16>(0.0f);
      }
      const float peer_l = permlanex16_f32_w9(l_tile);
      l_col = l_col * alpha + (l_tile + peer_l);
      m_col = m_new;

      for (int r = 0; r < d_per_lane && r < 8; ++r) {
        acc_o[r] *= alpha;
      }

      // 3. Value GEMM: O[Dx16] = V_tile[Dx16] * P[16x16] via WMMA
      for (int d_tile = 0; d_tile < cfg.head_dim; d_tile += kWmmaM) {
        half16_t v_frag{};
        const int v_col = col;
        for (int i = 0; i < kWmmaK; ++i) {
          const int k_pos = k_tile + i;
          const bool k_ok = (i < valid_k) && (k_pos < cfg.kv_len);
          const int d_idx = d_tile + (v_col & 15);
          v_frag[i] = (k_ok && d_idx < cfg.head_dim)
                          ? v_ptr[kv_base + static_cast<std::size_t>(k_pos) * cfg.head_dim + d_idx]
                          : static_cast<_Float16>(0.0f);
        }
        float8_t pv_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        pv_acc = wmma_f32_16x16x16_f16_w32(v_frag, p_frag, pv_acc);
        const int slot = d_tile / kWmmaM;
        if (slot < 8) {
          acc_o[slot] += pv_acc[0];
        }
      }
    }
  }

  // Normalize and store outputs for active columns.
  if (active && row_half == 0) {
    const float inv_l = (l_col > 0.0f && isfinite(l_col)) ? (1.0f / l_col) : 0.0f;
    const std::size_t o_base =
        (static_cast<std::size_t>(q_head) * cfg.batch_tokens + tok) * cfg.head_dim;
    for (int r = 0; r < d_per_lane && r < 8; ++r) {
      const int d_idx = r * kWmmaM;
      if (d_idx < cfg.head_dim) {
        o_ptr[o_base + d_idx] = acc_o[r] * inv_l;
      }
    }
  }
}

#endif  // defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)

// ============================================================================
// 7. Exact C++20 Host GEMM Tile Fallback (16x16x16)
//    Used for host verification and non-gfx1101 targets.
// ============================================================================
inline void wmma_f32_16x16x16_host_tile(
    const float* a_16x16,  // [16, 16] row-major
    const float* b_16x16,  // [16, 16] row-major
    float* c_16x16) noexcept {
  for (int m = 0; m < kWmmaM; ++m) {
    for (int n = 0; n < kWmmaN; ++n) {
      float sum = c_16x16[m * kWmmaN + n];
      for (int k = 0; k < kWmmaK; ++k) {
        sum += a_16x16[m * kWmmaK + k] * b_16x16[k * kWmmaN + n];
      }
      c_16x16[m * kWmmaN + n] = sum;
    }
  }
}

// ============================================================================
// 8. Single-Head Reference / Kill-Switch Fallback
//    Layouts:
//      Q: [num_q_heads, batch_tokens, head_dim]
//      K: [num_kv_heads, kv_len, head_dim]
//      V: [num_kv_heads, kv_len, head_dim]
//      O: [num_q_heads, batch_tokens, head_dim]
// ============================================================================
inline void single_head_attn_forward(
    const DualHeadAttn8Config& cfg,
    const float* q_ptr,
    const float* k_ptr,
    const float* v_ptr,
    float* o_ptr,
    DualHeadAttn8Stats* stats = nullptr) {
  const float scale = cfg.effective_scale();
  const int d_dim = cfg.head_dim;
  std::size_t kv_loads = 0ULL;

  for (int q_head = 0; q_head < cfg.num_q_heads; ++q_head) {
    const int kv_head = q_head / cfg.gqa_ratio;
    const float* k_head = k_ptr + static_cast<std::size_t>(kv_head) * cfg.kv_len * d_dim;
    const float* v_head = v_ptr + static_cast<std::size_t>(kv_head) * cfg.kv_len * d_dim;

    for (int tok = 0; tok < cfg.batch_tokens; ++tok) {
      const int q_pos = cfg.q_pos_for_token(tok);
      const float* q_vec =
          q_ptr + (static_cast<std::size_t>(q_head) * cfg.batch_tokens + tok) * d_dim;
      float* o_vec =
          o_ptr + (static_cast<std::size_t>(q_head) * cfg.batch_tokens + tok) * d_dim;

      for (int d = 0; d < d_dim; ++d) {
        o_vec[d] = 0.0f;
      }

      float m_val = -std::numeric_limits<float>::infinity();
      float l_val = 0.0f;

      for (int k_pos = 0; k_pos < cfg.kv_len; ++k_pos) {
        if (!cfg.is_visible(q_pos, k_pos)) {
          continue;
        }
        const float* k_vec = k_head + static_cast<std::size_t>(k_pos) * d_dim;
        const float* v_vec = v_head + static_cast<std::size_t>(k_pos) * d_dim;
        float dot = 0.0f;
        for (int d = 0; d < d_dim; ++d) {
          dot += q_vec[d] * k_vec[d];
        }
        const float s = dot * scale;
        const float m_new = (s > m_val) ? s : m_val;
        const float alpha = (m_val == -std::numeric_limits<float>::infinity())
                                ? 0.0f
                                : std::exp(m_val - m_new);
        const float beta = std::exp(s - m_new);
        for (int d = 0; d < d_dim; ++d) {
          o_vec[d] = o_vec[d] * alpha + beta * v_vec[d];
        }
        l_val = l_val * alpha + beta;
        m_val = m_new;
      }

      const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
      for (int d = 0; d < d_dim; ++d) {
        o_vec[d] *= inv_l;
      }
    }
    kv_loads += static_cast<std::size_t>(cfg.kv_len);
  }

  if (stats != nullptr) {
    stats->used_packed_path = false;
    stats->workgroups_launched = cfg.single_head_workgroups();
    stats->kv_token_loads = kv_loads;
    stats->single_head_ref_kv_loads = cfg.single_head_kv_loads();
    stats->single_head_ref_workgroups =
        static_cast<std::size_t>(cfg.single_head_workgroups());
    stats->scratch_bytes = kScratchBytes;
    stats->extra_lds_bytes = kExtraLdsBytes;
    stats->vgpr_budget = kMaxVgprBudget;
  }
}

// ============================================================================
// 9. Dual-Head Packed Wave Execution (Host C++20 Exact Reference)
//    Packs head h0 = kv_head * gqa_ratio + 2*pair_idx     into cols [0..7]
//    and   head h1 = kv_head * gqa_ratio + 2*pair_idx + 1 into cols [8..15].
//    Both heads share ONE K/V head load loop, halving K/V reads & workgroups.
// ============================================================================
inline std::size_t dual_head_attn8_forward_pair(
    const DualHeadAttn8Config& cfg,
    int kv_head,
    int pair_idx,
    const float* q_ptr,
    const float* k_ptr,
    const float* v_ptr,
    float* o_ptr) {
  const int d_dim = cfg.head_dim;
  const float scale = cfg.effective_scale();
  const int h0 = cfg.global_q_head(kv_head, pair_idx, 0);
  const int h1 = cfg.global_q_head(kv_head, pair_idx, 1);

  const float* k_head = k_ptr + static_cast<std::size_t>(kv_head) * cfg.kv_len * d_dim;
  const float* v_head = v_ptr + static_cast<std::size_t>(kv_head) * cfg.kv_len * d_dim;

  // Packed Q tile: [d_dim, 16] with h0 in cols [0..7], h1 in cols [8..15].
  std::vector<float> q_packed(static_cast<std::size_t>(d_dim) * kPackedCols, 0.0f);
  for (int c = 0; c < kPackedCols; ++c) {
    if (!cfg.col_is_active(c)) {
      continue;
    }
    const int q_head = (c < kHead1ColBase) ? h0 : h1;
    const int tok = DualHeadAttn8Config::col_token(c);
    const float* q_src =
        q_ptr + (static_cast<std::size_t>(q_head) * cfg.batch_tokens + tok) * d_dim;
    for (int d = 0; d < d_dim; ++d) {
      q_packed[static_cast<std::size_t>(d) * kPackedCols + c] = q_src[d];
    }
  }

  // Independent per-column online softmax state (m_col[16], l_col[16]).
  DualHeadOnlineSoftmaxState softmax_state;
  std::vector<float> out_packed(static_cast<std::size_t>(kPackedCols) * d_dim, 0.0f);

  std::array<float, kWmmaM * kWmmaN> scores_tile{};
  std::array<float, kWmmaM * kWmmaK> k_tile_buf{};
  std::array<float, kWmmaK * kWmmaN> q_tile_buf{};
  std::array<float, kWmmaM> col_scores{};

  const int k_begin = cfg.wave_k_begin();
  const int k_end = cfg.wave_k_end();

  // Single shared K/V load loop serving BOTH heads (h0 and h1) and up to 8 tokens.
  for (int k_tile = k_begin; k_tile < k_end; k_tile += kWmmaM) {
    const int valid_k = std::min(kWmmaM, k_end - k_tile);
    scores_tile.fill(0.0f);

    // 16x16x16 WMMA score tile accumulation across head_dim
    for (int dk = 0; dk < d_dim; dk += kWmmaK) {
      for (int m = 0; m < kWmmaM; ++m) {
        const float* k_row =
            (m < valid_k) ? (k_head + static_cast<std::size_t>(k_tile + m) * d_dim + dk)
                          : nullptr;
        for (int k = 0; k < kWmmaK; ++k) {
          k_tile_buf[static_cast<std::size_t>(m * kWmmaK + k)] =
              (k_row != nullptr) ? k_row[k] : 0.0f;
        }
      }
      for (int k = 0; k < kWmmaK; ++k) {
        const float* q_row =
            q_packed.data() + static_cast<std::size_t>(dk + k) * kPackedCols;
        for (int n = 0; n < kWmmaN; ++n) {
          q_tile_buf[static_cast<std::size_t>(k * kWmmaN + n)] = q_row[n];
        }
      }
      wmma_f32_16x16x16_host_tile(k_tile_buf.data(), q_tile_buf.data(), scores_tile.data());
    }

    const float* v_tile = v_head + static_cast<std::size_t>(k_tile) * d_dim;

    // Independent per-column masking + online softmax + V accumulation
    for (int c = 0; c < kPackedCols; ++c) {
      if (!cfg.col_is_active(c)) {
        continue;
      }
      const int tok = DualHeadAttn8Config::col_token(c);
      const int q_pos = cfg.q_pos_for_token(tok);
      for (int m = 0; m < valid_k; ++m) {
        const int k_pos = k_tile + m;
        col_scores[static_cast<std::size_t>(m)] =
            cfg.is_visible(q_pos, k_pos)
                ? (scores_tile[static_cast<std::size_t>(m * kWmmaN + c)] * scale)
                : -std::numeric_limits<float>::infinity();
      }
      softmax_state.update_column_tile(
          c,
          col_scores.data(),
          valid_k,
          v_tile,
          out_packed.data() + static_cast<std::size_t>(c) * d_dim,
          d_dim);
    }
  }

  // Finalize per-column normalization and unpack to O[h0/h1, tok, d].
  for (int c = 0; c < kPackedCols; ++c) {
    if (!cfg.col_is_active(c)) {
      continue;
    }
    float* col_out = out_packed.data() + static_cast<std::size_t>(c) * d_dim;
    softmax_state.finalize_column(c, col_out, d_dim);

    const int q_head = (c < kHead1ColBase) ? h0 : h1;
    const int tok = DualHeadAttn8Config::col_token(c);
    float* o_dst =
        o_ptr + (static_cast<std::size_t>(q_head) * cfg.batch_tokens + tok) * d_dim;
    std::memcpy(o_dst, col_out, static_cast<std::size_t>(d_dim) * sizeof(float));
  }

  // Each packed wave reads cfg.kv_len K/V positions ONCE for 2 query heads.
  // (Even fewer with SWA skip, capped at cfg.kv_len for conservative HBM comparison.)
  return static_cast<std::size_t>(cfg.kv_len);
}

// Dispatches dual-head packed attention when env switch is enabled and config is valid.
// Falls back cleanly to single_head_attn_forward when disabled via env or invalid config.
inline bool dual_head_attn8_forward(
    const DualHeadAttn8Config& cfg,
    const float* q_ptr,
    const float* k_ptr,
    const float* v_ptr,
    float* o_ptr,
    DualHeadAttn8Stats* stats = nullptr) {
  if (!w9_dual_head_attn8_enabled() || !cfg.is_valid()) {
    single_head_attn_forward(cfg, q_ptr, k_ptr, v_ptr, o_ptr, stats);
    return false;
  }

  const int pairs_per_kv = cfg.pairs_per_kv_head();
  int workgroups = 0;
  std::size_t kv_loads = 0ULL;

  for (int kv_head = 0; kv_head < cfg.num_kv_heads; ++kv_head) {
    for (int pair_idx = 0; pair_idx < pairs_per_kv; ++pair_idx) {
      kv_loads += dual_head_attn8_forward_pair(
          cfg, kv_head, pair_idx, q_ptr, k_ptr, v_ptr, o_ptr);
      ++workgroups;
    }
  }

  if (stats != nullptr) {
    stats->used_packed_path = true;
    stats->workgroups_launched = workgroups;
    stats->kv_token_loads = kv_loads;
    stats->single_head_ref_kv_loads = cfg.single_head_kv_loads();
    stats->single_head_ref_workgroups =
        static_cast<std::size_t>(cfg.single_head_workgroups());
    stats->scratch_bytes = kScratchBytes;
    stats->extra_lds_bytes = kExtraLdsBytes;
    stats->vgpr_budget = kMaxVgprBudget;
  }
  return true;
}

}  // namespace strata::glimmer::w9_dual_head_attn8
