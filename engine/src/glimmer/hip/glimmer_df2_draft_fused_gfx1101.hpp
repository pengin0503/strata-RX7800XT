#pragma once
// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// dest: engine/src/glimmer/hip/glimmer_df2_draft_fused_gfx1101.hpp
//
// Track 7: DFlash-2 5-Layer Drafter Fusion & Launch/Bandwidth Reduction
// (RX 7800 XT gfx1101, Wave32, opt-in STRATA_GLIMMER_DF2_DRAFT_FUSE=0|1).
//
// Measured baseline (Session 11 Part 3, docs/RX7800XT_MEASURED_LEDGER.md):
//   Muse Glimmer 1.5-30B DFlash-2 Code (84.16 tok/s):
//   verify = 54.53 ms, draft = 7.67 ms (~12% of round), ctx = 0.92 ms.
//
// Design guarantees:
//   - Opt-in runtime selector STRATA_GLIMMER_DF2_DRAFT_FUSE=0|1 (default: 0).
//   - Zero raw v_dot4_i32_i8 inline ASM.
//   - Zero static float* s_scratch.
//   - Zero hipMalloc / heap allocation during HIP-Graph capture.
//   - SCR = 0 B target on all three kernels.
//
// Three optimizations in this header:
//   1. Fused two-side grouped dynamic conv (side=1) + residual add + next RMSNorm
//      (eliminates 10 launches/round and 10x M*H*4 global round-trips on d_h),
//      plus vectorized float4 side=0 grouped dynamic conv (4x fewer d_row loads).
//   2. Direct-A Q4_K M<=16 drafter projection fast-path (eliminates 8,448 B s_X LDS
//      and 2x __syncthreads() per kb across the 25 Q4_K projections in 5 layers).
//   3. Vectorized Wave32 BF16 Top-16 Markov selector walk (1x Wave32, 0 B LDS,
//      0 barriers, coalesced 128-bit uint4 = 8x BF16 loads for rank=256, exact
//      strict-'>' lowest-k tie-breaking).

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "../rdna3_vgpr_audit.hpp"

#ifdef STRATA_ENABLE_HIP
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif

namespace strata::glimmer::df2_hip {

// --- Opt-in Env Selector: STRATA_GLIMMER_DF2_DRAFT_FUSE=0|1 (default: 0) ---
inline bool df2_draft_fuse_parse_env(const char* val) noexcept {
  if (val == nullptr || val[0] == '\0') return false;
  return std::strcmp(val, "1") == 0 ||
         std::strcmp(val, "true") == 0 ||
         std::strcmp(val, "TRUE") == 0 ||
         std::strcmp(val, "yes") == 0 ||
         std::strcmp(val, "on") == 0;
}

inline bool df2_draft_fuse_enabled() noexcept {
  return df2_draft_fuse_parse_env(std::getenv("STRATA_GLIMMER_DF2_DRAFT_FUSE"));
}

// --- Architectural / Sizing Constants ---
inline constexpr int32_t kDf2DraftFusedConvNormLdsBytes = 8 * sizeof(float);  // 32 B
inline constexpr int32_t kDf2DraftDirectALdsBytes = 0;                       // 0 B (vs 8,448 B s_X)
inline constexpr int32_t kDf2DraftOldSxLdsBytes = 16 * 264 * 2;              // 8,448 B
inline constexpr int32_t kDf2DraftSelectorW32LdsBytes = 0;                   // 0 B (vs 1,088 B)
inline constexpr int32_t kDf2DraftOldSelectorLdsBytes =
    256 * sizeof(float) + 16 * sizeof(float) + sizeof(int32_t);              // 1,092 B
inline constexpr int32_t kDf2DraftSelectorRankVec8 = 256;
inline constexpr int32_t kDf2DraftSelectorTopK = 16;

// --- Pure Host+Device Indexing & Math Helpers (unit-testable without HIP) ---
inline constexpr std::size_t df2_q4k_tile16_bytes() noexcept { return 2304ULL; }
inline constexpr std::size_t df2_q4k_row_block_bytes() noexcept { return 144ULL; }

inline constexpr void df2_q4k_scale_min(
    int j, const uint8_t* q, uint8_t& sc, uint8_t& m) noexcept {
  if (j < 4) {
    sc = static_cast<uint8_t>(q[j] & 63U);
    m = static_cast<uint8_t>(q[j + 4] & 63U);
  } else {
    sc = static_cast<uint8_t>((q[j + 4] & 0x0FU) | ((q[j - 4] >> 6) << 4));
    m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
  }
}

inline constexpr std::size_t df2_q4k_direct_a_tile_offset(int grp, int nb, int kb) noexcept {
  return (static_cast<std::size_t>(grp) * static_cast<std::size_t>(nb) +
          static_cast<std::size_t>(kb)) * df2_q4k_tile16_bytes();
}

inline constexpr std::size_t df2_q4k_direct_a_row_offset(int row, int nb, int kb) noexcept {
  return (static_cast<std::size_t>(row) * static_cast<std::size_t>(nb) +
          static_cast<std::size_t>(kb)) * df2_q4k_row_block_bytes();
}

inline constexpr std::size_t df2_q4k_direct_a_x_offset(
    int gm, int K, int k_base, int j64, int sub16) noexcept {
  return static_cast<std::size_t>(gm) * static_cast<std::size_t>(K) +
         static_cast<std::size_t>(k_base + j64 * 64 + sub16);
}

inline constexpr int df2_q4k_direct_a_n_row(
    int block_x, int wave, int lane16, int bn_waves) noexcept {
  return (block_x * bn_waves + wave) * 16 + lane16;
}

inline constexpr int df2_q4k_direct_a_out_m(int vg, int is_hi) noexcept {
  return vg * 2 + is_hi;
}

inline constexpr int df2_conv_group_idx(int c) noexcept {
  return c >> 4;  // group_size = 16
}

inline constexpr std::size_t df2_conv_dyn_offset(
    int b, int H, int side, int tap, int c) noexcept {
  const int n_groups = H >> 4;
  return static_cast<std::size_t>(b) * static_cast<std::size_t>(4 * n_groups) +
         static_cast<std::size_t>(side) * static_cast<std::size_t>(2 * n_groups) +
         static_cast<std::size_t>(tap) * static_cast<std::size_t>(n_groups) +
         static_cast<std::size_t>(c >> 4);
}

inline constexpr std::size_t df2_conv_base_offset(
    int H, int side, int tap, int c) noexcept {
  return static_cast<std::size_t>(side) * static_cast<std::size_t>(2 * H) +
         static_cast<std::size_t>(tap) * static_cast<std::size_t>(H) +
         static_cast<std::size_t>(c);
}

inline float df2_bf16_to_f32_host(uint16_t b) noexcept {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

inline uint16_t df2_f32_to_bf16_host_trunc(float f) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(uint32_t));
  if ((u & 0x7F800000U) == 0x7F800000U) {
    const uint16_t upper = static_cast<uint16_t>(u >> 16U);
    return ((u & 0x007FFFFFU) != 0U) ? static_cast<uint16_t>(upper | 0x0040U) : upper;
  }
  const uint32_t round_bias = 0x00007FFFU + ((u >> 16U) & 1U);
  return static_cast<uint16_t>((u + round_bias) >> 16U);
}

// Host-side reference for fused conv(side=1) + res + rmsnorm.
inline void df2_conv_s1_res_rmsnorm_fused_host(
    const float* x,
    const float* dyn,
    const float* base,
    float* res_f32,
    const float* w_next,
    float* out_f32,
    int M,
    int H,
    float eps) noexcept {
  const int n_groups = H >> 4;
  for (int b = 0; b < M; ++b) {
    const float* d_row = dyn + static_cast<std::size_t>(b) * (4 * n_groups) + 2 * n_groups;
    const float* b_side = base + static_cast<std::size_t>(2 * H);
    float* r_row = res_f32 + static_cast<std::size_t>(b) * H;
    double ss = 0.0;
    const int H4 = H & ~3;
    for (int c = 0; c < H4; c += 4) {
      const int g = c >> 4;
      const float d0 = d_row[g];
      const float d1 = (b > 0) ? d_row[n_groups + g] : 0.0f;
      for (int j = 0; j < 4; ++j) {
        const int cj = c + j;
        const float w0 = b_side[cj] + d0;
        float acc = w0 * x[static_cast<std::size_t>(b) * H + cj];
        if (b > 0) {
          const float w1 = b_side[H + cj] + d1;
          acc = std::fma(w1, x[static_cast<std::size_t>(b - 1) * H + cj], acc);
        }
        const float h = r_row[cj] + acc;
        r_row[cj] = h;
        ss += static_cast<double>(h) * static_cast<double>(h);
      }
    }
    for (int c = H4; c < H; ++c) {
      const int g = c >> 4;
      const float w0 = b_side[c] + d_row[g];
      float acc = w0 * x[static_cast<std::size_t>(b) * H + c];
      if (b > 0) {
        const float w1 = b_side[H + c] + d_row[n_groups + g];
        acc = std::fma(w1, x[static_cast<std::size_t>(b - 1) * H + c], acc);
      }
      const float h = r_row[c] + acc;
      r_row[c] = h;
      ss += static_cast<double>(h) * static_cast<double>(h);
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss) / static_cast<float>(H) + eps);
    float* o_row = out_f32 + static_cast<std::size_t>(b) * H;
    for (int c = 0; c < H; ++c) {
      o_row[c] = r_row[c] * inv * (w_next ? w_next[c] : 1.0f);
    }
  }
}

// Host-side mirror of df2_selector_walk_w32_vec8_kernel (exact lowest-k tie-breaking).
inline void df2_selector_walk_w32_vec8_host(
    const float* top16_val,
    const int32_t* top16_idx,
    const float* gate,
    const uint16_t* pred_cb,
    const uint16_t* succ_cb,
    int32_t anchor_tok,
    int M_slots,
    int rank,
    int use_selector,
    int32_t* out_draft_toks) noexcept {
  out_draft_toks[0] = anchor_tok;
  int32_t pred = anchor_tok;
  for (int slot = 0; slot < M_slots; ++slot) {
    if (!use_selector) {
      out_draft_toks[slot + 1] = top16_idx[slot * 16 + 0];
      continue;
    }
    const uint16_t* p_row = pred_cb + static_cast<std::size_t>(pred) * static_cast<std::size_t>(rank);
    const float* g_row = gate + static_cast<std::size_t>(slot) * static_cast<std::size_t>(rank);
    int best_k = 0;
    float best_s = -INFINITY;
    for (int k = 0; k < 16; ++k) {
      const int32_t cand = top16_idx[slot * 16 + k];
      float score = -INFINITY;
      if (cand >= 0) {
        const uint16_t* sc_row = succ_cb + static_cast<std::size_t>(cand) * static_cast<std::size_t>(rank);
        float acc = 0.0f;
        if (rank == 256) {
          float lane_sum[32]{};
          for (int lane = 0; lane < 32; ++lane) {
            float lacc = 0.0f;
            const int base = lane * 8;
            for (int j = 0; j < 8; ++j) {
              const int r = base + j;
              const float ph = df2_bf16_to_f32_host(p_row[r]) * g_row[r];
              lacc = std::fma(ph, df2_bf16_to_f32_host(sc_row[r]), lacc);
            }
            lane_sum[lane] = lacc;
          }
          // Match warp_sum32 butterfly tree (offset 16, 8, 4, 2, 1)
          for (int o = 16; o >= 1; o >>= 1) {
            float next[32];
            for (int lane = 0; lane < 32; ++lane) {
              next[lane] = lane_sum[lane] + lane_sum[lane ^ o];
            }
            for (int lane = 0; lane < 32; ++lane) lane_sum[lane] = next[lane];
          }
          acc = lane_sum[0];
        } else {
          for (int r = 0; r < rank; ++r) {
            const float ph = df2_bf16_to_f32_host(p_row[r]) * g_row[r];
            acc = std::fma(ph, df2_bf16_to_f32_host(sc_row[r]), acc);
          }
        }
        score = top16_val[slot * 16 + k] + acc;
      }
      if (std::isfinite(score) && (k == 0 || !std::isfinite(best_s) || score > best_s)) {
        best_s = score;
        best_k = k;
      }
    }
    const int32_t chosen = top16_idx[slot * 16 + best_k];
    out_draft_toks[slot + 1] = chosen;
    pred = chosen;
  }
}

// --- Compile-time RDNA3 (gfx1101) Occupancy & Resource Static Assertions ---
static_assert(strata::glimmer::roofline::rdna_vgpr_granule("gfx1101") == 16,
              "gfx1101 VGPR granule must be 16");
static_assert(kDf2DraftFusedConvNormLdsBytes == 32,
              "Fused conv(side=1)+res+rmsnorm must use exactly 32 B LDS");
static_assert(kDf2DraftDirectALdsBytes == 0,
              "Direct-A Q4_K drafter projection must use 0 B LDS");
static_assert(kDf2DraftSelectorW32LdsBytes == 0,
              "Vectorized Wave32 selector walk must use 0 B LDS");

#ifdef STRATA_ENABLE_HIP

namespace df2_draft_fuse_detail {

using half16_t = _Float16 __attribute__((ext_vector_type(16)));
using float8_t = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float warp_sum32_fused(float v) {
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) {
    v += __shfl_xor(v, o, 32);
  }
  return v;
}

__device__ __forceinline__ float bf16_to_f32_fused(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ void get_scale_min_k4_fused(
    int j, const uint8_t* q, uint8_t& sc, uint8_t& m) {
  if (j < 4) {
    sc = q[j] & 63U;
    m = q[j + 4] & 63U;
  } else {
    sc = (q[j + 4] & 0x0FU) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

__device__ __forceinline__ half16_t shfl_xor16_half16_fused(half16_t v) {
  union {
    half16_t h;
    uint32_t u[8];
  } src, dst;
  src.h = v;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    dst.u[i] = static_cast<uint32_t>(__shfl_xor(static_cast<int>(src.u[i]), 16, 32));
  }
  return dst.h;
}

__device__ __forceinline__ half16_t load_a_frag_global_fused(
    const uint16_t* X, int gm, int M, int K, int k_off) {
  union {
    half16_t h;
    uint4 u[2];
  } tmp;
  if (gm < M) {
    const uint4* p = reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k_off);
    tmp.u[0] = p[0];
    tmp.u[1] = p[1];
  } else {
    tmp.u[0] = {0u, 0u, 0u, 0u};
    tmp.u[1] = {0u, 0u, 0u, 0u};
  }
  return tmp.h;
}

__device__ __forceinline__ half16_t dequant_q4k_16_fused(
    const uint8_t* qs16, float d_sc, float dm_m, int hi_nibble) {
  half16_t b;
  const uint32_t* p32 = reinterpret_cast<const uint32_t*>(qs16);
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    uint32_t q4 = p32[w];
    if (hi_nibble) q4 >>= 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float qv = static_cast<float>((q4 >> (8 * j)) & 0x0FU);
      b[w * 4 + j] = static_cast<_Float16>(fmaf(d_sc, qv, -dm_m));
    }
  }
  return b;
}

__device__ __forceinline__ half16_t dequant_q4k_16_u4_fused(
    uint4 q16, float d_sc, float dm_m, int hi_nibble) {
  half16_t b;
  const uint32_t words[4] = {q16.x, q16.y, q16.z, q16.w};
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    uint32_t q4 = words[w];
    if (hi_nibble) q4 >>= 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float qv = static_cast<float>((q4 >> (8 * j)) & 0x0FU);
      b[w * 4 + j] = static_cast<_Float16>(fmaf(d_sc, qv, -dm_m));
    }
  }
  return b;
}

}  // namespace df2_draft_fuse_detail

// ============================================================================
// 1a. Vectorized float4 side=0 grouped dynamic conv (4x fewer d_row loads)
// ============================================================================
__global__ void __launch_bounds__(256) df2_conv_s0_vec4_f16_kernel(
    const float* __restrict__ x,
    const float* __restrict__ dyn,
    const float* __restrict__ base,
    uint16_t* __restrict__ out_f16,
    int M, int H) {
  const int b = blockIdx.y;
  if (b >= M) return;
  const int c4 = (blockIdx.x * blockDim.x + threadIdx.x) << 2;
  if (c4 >= H) return;

  const int n_groups = H >> 4;
  if (n_groups <= 0) return;
  const int g = (c4 >> 4) < n_groups ? (c4 >> 4) : (n_groups - 1);  // all 4 channels in [c4..c4+3] belong to group g
  const float* d_row = dyn + static_cast<size_t>(b) * (4 * n_groups);
  const float d0 = d_row[g];
  const float d1 = (b > 0) ? d_row[n_groups + g] : 0.0f;

  const size_t row_off = static_cast<size_t>(b) * H;
  const bool vec4_ok = ((H & 3) == 0) &&
                       ((reinterpret_cast<uintptr_t>(x) & 15ULL) == 0ULL) &&
                       ((reinterpret_cast<uintptr_t>(base) & 15ULL) == 0ULL) &&
                       ((reinterpret_cast<uintptr_t>(out_f16) & 7ULL) == 0ULL);
  if (vec4_ok && c4 + 3 < H) {
    const float4 xv = *reinterpret_cast<const float4*>(x + row_off + c4);
    const float4 b0 = *reinterpret_cast<const float4*>(base + c4);
    float4 acc;
    acc.x = (b0.x + d0) * xv.x;
    acc.y = (b0.y + d0) * xv.y;
    acc.z = (b0.z + d0) * xv.z;
    acc.w = (b0.w + d0) * xv.w;
    if (b > 0) {
      const float4 xp = *reinterpret_cast<const float4*>(x + static_cast<size_t>(b - 1) * H + c4);
      const float4 b1 = *reinterpret_cast<const float4*>(base + H + c4);
      acc.x = fmaf(b1.x + d1, xp.x, acc.x);
      acc.y = fmaf(b1.y + d1, xp.y, acc.y);
      acc.z = fmaf(b1.z + d1, xp.z, acc.z);
      acc.w = fmaf(b1.w + d1, xp.w, acc.w);
    }
    ushort4 out4;
    out4.x = __half_as_ushort(__float2half(acc.x));
    out4.y = __half_as_ushort(__float2half(acc.y));
    out4.z = __half_as_ushort(__float2half(acc.z));
    out4.w = __half_as_ushort(__float2half(acc.w));
    *reinterpret_cast<ushort4*>(out_f16 + row_off + c4) = out4;
  } else {
    for (int c = c4; c < H; ++c) {
      const float w0 = base[c] + d0;
      float acc = w0 * x[row_off + c];
      if (b > 0) {
        acc = fmaf(base[H + c] + d1, x[static_cast<size_t>(b - 1) * H + c], acc);
      }
      out_f16[row_off + c] = __half_as_ushort(__float2half(acc));
    }
  }
}

// ============================================================================
// 1b. Fused side=1 grouped dynamic conv + residual add + next RMSNorm
//     Eliminates 10 launches/round and 10x M*H*4 global round-trips on d_h.
//     LDS: 32 B (8 floats). SCR: 0 B. HIP-Graph safe.
// ============================================================================
__global__ void __launch_bounds__(256) df2_conv_s1_res_rmsnorm_f16_kernel(
    const float* __restrict__ x,
    const float* __restrict__ dyn,
    const float* __restrict__ base,
    float* __restrict__ res_f32,
    const float* __restrict__ w_next,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int M, int H, float eps) {
  const int b = blockIdx.x;
  if (b >= M) return;
  const int tid = threadIdx.x;
  if (H <= 0 || (H >> 4) <= 0) return;

  const int n_groups = H >> 4;
  const float* d_row = dyn + static_cast<size_t>(b) * (4 * n_groups) + 2 * n_groups;
  const float* b_side = base + static_cast<size_t>(2 * H);
  const size_t row_off = static_cast<size_t>(b) * H;
  const size_t prev_off = (b > 0) ? (static_cast<size_t>(b - 1) * H) : 0;
  float* r_row = res_f32 + row_off;

  const bool vec4_ok = ((H & 3) == 0) &&
      ((reinterpret_cast<uintptr_t>(x) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(b_side) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(r_row) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(w_next) & 15ULL) == 0ULL) &&
      (out_f32 == nullptr || ((reinterpret_cast<uintptr_t>(out_f32 + row_off) & 15ULL) == 0ULL)) &&
      (out_f16 == nullptr || ((reinterpret_cast<uintptr_t>(out_f16 + row_off) & 7ULL) == 0ULL));
  const int H4 = vec4_ok ? (H & ~3) : 0;
  float ss = 0.0f;

  // Pass 1: fused conv(side=1) + res_f32 += acc + sum-of-squares (float4 vectorized)
  for (int c = tid * 4; c < H4; c += 256 * 4) {
    const int g_raw = c >> 4;
    const int g = (g_raw < n_groups) ? g_raw : (n_groups - 1);
    const float d0 = d_row[g];
    const float4 xv = *reinterpret_cast<const float4*>(x + row_off + c);
    const float4 b0 = *reinterpret_cast<const float4*>(b_side + c);
    float4 acc;
    acc.x = (b0.x + d0) * xv.x;
    acc.y = (b0.y + d0) * xv.y;
    acc.z = (b0.z + d0) * xv.z;
    acc.w = (b0.w + d0) * xv.w;
    if (b > 0) {
      const float d1 = d_row[n_groups + g];
      const float4 xp = *reinterpret_cast<const float4*>(x + prev_off + c);
      const float4 b1 = *reinterpret_cast<const float4*>(b_side + H + c);
      acc.x = fmaf(b1.x + d1, xp.x, acc.x);
      acc.y = fmaf(b1.y + d1, xp.y, acc.y);
      acc.z = fmaf(b1.z + d1, xp.z, acc.z);
      acc.w = fmaf(b1.w + d1, xp.w, acc.w);
    }
    float4 rv = *reinterpret_cast<const float4*>(r_row + c);
    rv.x += acc.x;
    rv.y += acc.y;
    rv.z += acc.z;
    rv.w += acc.w;
    *reinterpret_cast<float4*>(r_row + c) = rv;
    ss = fmaf(rv.x, rv.x, ss);
    ss = fmaf(rv.y, rv.y, ss);
    ss = fmaf(rv.z, rv.z, ss);
    ss = fmaf(rv.w, rv.w, ss);
  }
  for (int c = H4 + tid; c < H; c += 256) {
    const int g_raw = c >> 4;
    const int g = (g_raw < n_groups) ? g_raw : (n_groups - 1);
    float acc = (b_side[c] + d_row[g]) * x[row_off + c];
    if (b > 0) {
      acc = fmaf(b_side[H + c] + d_row[n_groups + g], x[prev_off + c], acc);
    }
    const float h = r_row[c] + acc;
    r_row[c] = h;
    ss = fmaf(h, h, ss);
  }

  __shared__ float s_red[8];
  ss = df2_draft_fuse_detail::warp_sum32_fused(ss);
  if ((tid & 31) == 0) s_red[tid >> 5] = ss;
  __syncthreads();
  float tot = (tid < 8) ? s_red[tid] : 0.0f;
  if (tid < 32) tot = df2_draft_fuse_detail::warp_sum32_fused(tot);
  if (tid == 0) {
    const float raw = tot / static_cast<float>(H) + eps;
    s_red[0] = isfinite(raw) ? rsqrtf(fmaxf(raw, 1.0e-12f)) : 0.0f;
  }
  __syncthreads();
  const float inv = s_red[0];

  // Pass 2: RMSNorm output (L1-resident r_row just written by this thread)
  float* dst32 = out_f32 ? (out_f32 + row_off) : nullptr;
  uint16_t* dst16 = out_f16 ? (out_f16 + row_off) : nullptr;
  for (int c = tid * 4; c < H4; c += 256 * 4) {
    const float4 rv = *reinterpret_cast<const float4*>(r_row + c);
    const float4 wv = w_next ? *reinterpret_cast<const float4*>(w_next + c)
                             : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    const float4 y = make_float4(
        rv.x * inv * wv.x, rv.y * inv * wv.y, rv.z * inv * wv.z, rv.w * inv * wv.w);
    if (dst32) *reinterpret_cast<float4*>(dst32 + c) = y;
    if (dst16) {
      ushort4 o4;
      o4.x = __half_as_ushort(__float2half(y.x));
      o4.y = __half_as_ushort(__float2half(y.y));
      o4.z = __half_as_ushort(__float2half(y.z));
      o4.w = __half_as_ushort(__float2half(y.w));
      *reinterpret_cast<ushort4*>(dst16 + c) = o4;
    }
  }
  for (int c = H4 + tid; c < H; c += 256) {
    const float y = r_row[c] * inv * (w_next ? w_next[c] : 1.0f);
    if (dst32) dst32[c] = y;
    if (dst16) dst16[c] = __half_as_ushort(__float2half(y));
  }
}

template <int SplitK>
__global__ void __launch_bounds__(256) df2_conv_s1_res_rmsnorm_f16_splitk_kernel(
    const float* __restrict__ x,
    const float* __restrict__ dyn,
    const float* __restrict__ base,
    float* __restrict__ res_f32,
    const float* __restrict__ w_next,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int M, int H, float eps) {
  const int b = blockIdx.x;
  if (b >= M) return;
  const int tid = threadIdx.x;
  if (H <= 0 || (H >> 4) <= 0) return;

  const int n_groups = H >> 4;
  const float* d_row = dyn + static_cast<size_t>(b) * (4 * n_groups) + 2 * n_groups;
  const float* b_side = base + static_cast<size_t>(2 * H);
  const size_t row_off = static_cast<size_t>(b) * H;
  const size_t prev_off = (b > 0) ? (static_cast<size_t>(b - 1) * H) : 0;
  const size_t split_stride = static_cast<size_t>(M) * static_cast<size_t>(H);
  float* r_row = res_f32 + row_off;

  const bool vec4_ok = ((H & 3) == 0) &&
      ((reinterpret_cast<uintptr_t>(x) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(b_side) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(r_row) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(w_next) & 15ULL) == 0ULL) &&
      (out_f32 == nullptr || ((reinterpret_cast<uintptr_t>(out_f32 + row_off) & 15ULL) == 0ULL)) &&
      (out_f16 == nullptr || ((reinterpret_cast<uintptr_t>(out_f16 + row_off) & 7ULL) == 0ULL));
  const int H4 = vec4_ok ? (H & ~3) : 0;
  float ss = 0.0f;

  for (int c = tid * 4; c < H4; c += 256 * 4) {
    const int g_raw = c >> 4;
    const int g = (g_raw < n_groups) ? g_raw : (n_groups - 1);
    const float d0 = d_row[g];
    float4 xv = *reinterpret_cast<const float4*>(x + row_off + c);
#pragma unroll
    for (int sk = 1; sk < SplitK; ++sk) {
      const float4 a = *reinterpret_cast<const float4*>(x + static_cast<size_t>(sk) * split_stride + row_off + c);
      xv.x += a.x; xv.y += a.y; xv.z += a.z; xv.w += a.w;
    }
    const float4 b0 = *reinterpret_cast<const float4*>(b_side + c);
    float4 acc;
    acc.x = (b0.x + d0) * xv.x;
    acc.y = (b0.y + d0) * xv.y;
    acc.z = (b0.z + d0) * xv.z;
    acc.w = (b0.w + d0) * xv.w;
    if (b > 0) {
      const float d1 = d_row[n_groups + g];
      float4 xp = *reinterpret_cast<const float4*>(x + prev_off + c);
#pragma unroll
      for (int sk = 1; sk < SplitK; ++sk) {
        const float4 a = *reinterpret_cast<const float4*>(x + static_cast<size_t>(sk) * split_stride + prev_off + c);
        xp.x += a.x; xp.y += a.y; xp.z += a.z; xp.w += a.w;
      }
      const float4 b1 = *reinterpret_cast<const float4*>(b_side + H + c);
      acc.x = fmaf(b1.x + d1, xp.x, acc.x);
      acc.y = fmaf(b1.y + d1, xp.y, acc.y);
      acc.z = fmaf(b1.z + d1, xp.z, acc.z);
      acc.w = fmaf(b1.w + d1, xp.w, acc.w);
    }
    float4 rv = *reinterpret_cast<const float4*>(r_row + c);
    rv.x += acc.x;
    rv.y += acc.y;
    rv.z += acc.z;
    rv.w += acc.w;
    *reinterpret_cast<float4*>(r_row + c) = rv;
    ss = fmaf(rv.x, rv.x, ss);
    ss = fmaf(rv.y, rv.y, ss);
    ss = fmaf(rv.z, rv.z, ss);
    ss = fmaf(rv.w, rv.w, ss);
  }
  for (int c = H4 + tid; c < H; c += 256) {
    const int g_raw = c >> 4;
    const int g = (g_raw < n_groups) ? g_raw : (n_groups - 1);
    float xv = x[row_off + c];
#pragma unroll
    for (int sk = 1; sk < SplitK; ++sk) xv += x[static_cast<size_t>(sk) * split_stride + row_off + c];
    float acc = (b_side[c] + d_row[g]) * xv;
    if (b > 0) {
      float xp = x[prev_off + c];
#pragma unroll
      for (int sk = 1; sk < SplitK; ++sk) xp += x[static_cast<size_t>(sk) * split_stride + prev_off + c];
      acc = fmaf(b_side[H + c] + d_row[n_groups + g], xp, acc);
    }
    const float h = r_row[c] + acc;
    r_row[c] = h;
    ss = fmaf(h, h, ss);
  }

  __shared__ float s_red[8];
  ss = df2_draft_fuse_detail::warp_sum32_fused(ss);
  if ((tid & 31) == 0) s_red[tid >> 5] = ss;
  __syncthreads();
  float tot = (tid < 8) ? s_red[tid] : 0.0f;
  if (tid < 32) tot = df2_draft_fuse_detail::warp_sum32_fused(tot);
  if (tid == 0) {
    const float raw = tot / static_cast<float>(H) + eps;
    s_red[0] = isfinite(raw) ? rsqrtf(fmaxf(raw, 1.0e-12f)) : 0.0f;
  }
  __syncthreads();
  const float inv = s_red[0];

  float* dst32 = out_f32 ? (out_f32 + row_off) : nullptr;
  uint16_t* dst16 = out_f16 ? (out_f16 + row_off) : nullptr;
  for (int c = tid * 4; c < H4; c += 256 * 4) {
    const float4 rv = *reinterpret_cast<const float4*>(r_row + c);
    const float4 wv = w_next ? *reinterpret_cast<const float4*>(w_next + c)
                             : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    const float4 y = make_float4(
        rv.x * inv * wv.x, rv.y * inv * wv.y, rv.z * inv * wv.z, rv.w * inv * wv.w);
    if (dst32) *reinterpret_cast<float4*>(dst32 + c) = y;
    if (dst16) {
      ushort4 o4;
      o4.x = __half_as_ushort(__float2half(y.x));
      o4.y = __half_as_ushort(__float2half(y.y));
      o4.z = __half_as_ushort(__float2half(y.z));
      o4.w = __half_as_ushort(__float2half(y.w));
      *reinterpret_cast<ushort4*>(dst16 + c) = o4;
    }
  }
  for (int c = H4 + tid; c < H; c += 256) {
    const float y = r_row[c] * inv * (w_next ? w_next[c] : 1.0f);
    if (dst32) dst32[c] = y;
    if (dst16) dst16[c] = __half_as_ushort(__float2half(y));
  }
}

template __global__ void df2_conv_s1_res_rmsnorm_f16_splitk_kernel<2>(
    const float*, const float*, const float*, float*, const float*, float*, uint16_t*, int, int, float);
template __global__ void df2_conv_s1_res_rmsnorm_f16_splitk_kernel<4>(
    const float*, const float*, const float*, float*, const float*, float*, uint16_t*, int, int, float);

// ============================================================================
// 2. Direct-A Q4_K M<=16 Drafter Projection Fast-Path (0 B LDS, 0 barriers)
//    Replaces s_X[16][264] (8,448 B LDS, 2x __syncthreads()/kb) for the
//    25 Q4_K projections (wq, wk, wv, wo, ffn_down x 5 layers) in the drafter.
// ============================================================================
template <bool REPACK16 = true, int BN_WAVES = 4>
__global__ void __launch_bounds__(BN_WAVES * 32) df2_gemm_wmma_q4k_m16_direct_a_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K,
    float output_mult,
    float softcap) {
  using df2_draft_fuse_detail::dequant_q4k_16_fused;
  using df2_draft_fuse_detail::dequant_q4k_16_u4_fused;
  using df2_draft_fuse_detail::float8_t;
  using df2_draft_fuse_detail::get_scale_min_k4_fused;
  using df2_draft_fuse_detail::half16_t;
  using df2_draft_fuse_detail::load_a_frag_global_fused;
  using df2_draft_fuse_detail::shfl_xor16_half16_fused;

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;

  const int grp = blockIdx.x * BN_WAVES + wave;
  const int n_row = grp * 16 + lane16;
  const int nb = K >> 8;
  if (grp * 16 >= N) return;

  const int safe_row = (n_row < N) ? n_row : (N - 1);
  const uint8_t* w_base = REPACK16
      ? (W + static_cast<size_t>(grp) * nb * 2304ULL)
      : (W + static_cast<size_t>(safe_row) * nb * 144ULL);

  float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int kb = 0; kb < nb; ++kb) {
    const int k_base = kb * 256;
    if constexpr (REPACK16) {
      const uint8_t* tile = w_base + static_cast<size_t>(kb) * 2304ULL;
      const uint32_t dm_u32 = reinterpret_cast<const uint32_t*>(tile)[lane16];
      const __half2 dm = *reinterpret_cast<const __half2*>(&dm_u32);
      const float d_raw = __half2float(__low2half(dm));
      const float dmin_raw = __half2float(__high2half(dm));
      const float d = isfinite(d_raw) ? d_raw : 0.0f;
      const float dmin = isfinite(dmin_raw) ? dmin_raw : 0.0f;
      const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 64);
      uint32_t sc_u32[3] = {sc_arr[lane16], sc_arr[16 + lane16], sc_arr[32 + lane16]};
      const uint8_t* sc_ptr = reinterpret_cast<const uint8_t*>(sc_u32);
      const uint4* qs_arr = reinterpret_cast<const uint4*>(tile + 256);

#pragma unroll
      for (int j64 = 0; j64 < 4; ++j64) {
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4_fused(2 * j64, sc_ptr, sc0, m0);
        get_scale_min_k4_fused(2 * j64 + 1, sc_ptr, sc1, m1);
        const uint4 q16 = qs_arr[j64 * 32 + lane];
        {
          const half16_t b_own = dequant_q4k_16_u4_fused(q16, d * sc0, dmin * m0, 0);
          const half16_t b_oth = shfl_xor16_half16_fused(b_own);
          const half16_t a0 = load_a_frag_global_fused(X, lane16, M, K, k_base + j64 * 64);
          acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? b_oth : b_own, acc);
          const half16_t a1 = load_a_frag_global_fused(X, lane16, M, K, k_base + j64 * 64 + 16);
          acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? b_own : b_oth, acc);
        }
        {
          const half16_t b_own = dequant_q4k_16_u4_fused(q16, d * sc1, dmin * m1, 1);
          const half16_t b_oth = shfl_xor16_half16_fused(b_own);
          const half16_t a0 = load_a_frag_global_fused(X, lane16, M, K, k_base + j64 * 64 + 32);
          acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? b_oth : b_own, acc);
          const half16_t a1 = load_a_frag_global_fused(X, lane16, M, K, k_base + j64 * 64 + 48);
          acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? b_own : b_oth, acc);
        }
      }
    } else {
      const uint8_t* blk = w_base + static_cast<size_t>(kb) * 144ULL;
      const __half2 dm = *reinterpret_cast<const __half2*>(blk);
      const float d_raw = __half2float(__low2half(dm));
      const float dmin_raw = __half2float(__high2half(dm));
      const float d = isfinite(d_raw) ? d_raw : 0.0f;
      const float dmin = isfinite(dmin_raw) ? dmin_raw : 0.0f;
      const uint8_t* sc_ptr = blk + 4;
      const uint8_t* qs = blk + 16;

#pragma unroll
      for (int j64 = 0; j64 < 4; ++j64) {
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4_fused(2 * j64, sc_ptr, sc0, m0);
        get_scale_min_k4_fused(2 * j64 + 1, sc_ptr, sc1, m1);
        const uint8_t* q32 = qs + j64 * 32;
        {
          const half16_t b_own = dequant_q4k_16_fused(q32 + is_hi * 16, d * sc0, dmin * m0, 0);
          const half16_t b_oth = shfl_xor16_half16_fused(b_own);
          const half16_t a0 = load_a_frag_global_fused(X, lane16, M, K, k_base + j64 * 64);
          acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? b_oth : b_own, acc);
          const half16_t a1 = load_a_frag_global_fused(X, lane16, M, K, k_base + j64 * 64 + 16);
          acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? b_own : b_oth, acc);
        }
        {
          const half16_t b_own = dequant_q4k_16_fused(q32 + is_hi * 16, d * sc1, dmin * m1, 1);
          const half16_t b_oth = shfl_xor16_half16_fused(b_own);
          const half16_t a0 = load_a_frag_global_fused(X, lane16, M, K, k_base + j64 * 64 + 32);
          acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? b_oth : b_own, acc);
          const half16_t a1 = load_a_frag_global_fused(X, lane16, M, K, k_base + j64 * 64 + 48);
          acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? b_own : b_oth, acc);
        }
      }
    }
  }

  if (n_row < N) {
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = vg * 2 + is_hi;
      if (gm < M) {
        float v = acc[vg] * output_mult;
        if (isfinite(softcap) && softcap > 0.0f) {
          v = softcap * tanhf(v / softcap);
        }
        Y[static_cast<size_t>(gm) * N + n_row] = v;
      }
    }
  }
}

// ============================================================================
// 3. Vectorized Wave32 BF16 Top-16 Markov Selector Walk
//    1 Wave32 (32 threads), 0 B LDS, 0 __syncthreads() barriers.
//    For rank == 256: 1x coalesced 128-bit uint4 (8x BF16) load per lane.
//    Strict '>' lowest-k tie-breaking identical to df2_selector_walk_kernel.
// ============================================================================
__global__ void __launch_bounds__(32) df2_selector_walk_w32_vec8_kernel(
    const float* __restrict__ top16_val,
    const int32_t* __restrict__ top16_idx,
    const float* __restrict__ gate,
    const uint16_t* __restrict__ pred_cb,
    const uint16_t* __restrict__ succ_cb,
    int32_t anchor_tok_arg,
    int M_slots,
    int rank,
    int use_selector,
    int32_t* __restrict__ out_draft_toks,
    const int32_t* __restrict__ d_anchor_ptr) {
  const int lane = threadIdx.x;  // 0..31
  int32_t pred = d_anchor_ptr ? *d_anchor_ptr : anchor_tok_arg;
  if (lane == 0) {
    out_draft_toks[0] = pred;
  }

  if (!use_selector) {
    if (lane == 0) {
      for (int slot = 0; slot < M_slots; ++slot) {
        out_draft_toks[slot + 1] = top16_idx[slot * 16 + 0];
      }
    }
    return;
  }

  for (int slot = 0; slot < M_slots; ++slot) {
    if (pred < 0) {
      if (lane == 0) {
        for (int s = slot; s < M_slots; ++s) {
          out_draft_toks[s + 1] = top16_idx[s * 16 + 0];
        }
      }
      break;
    }
    int best_k = 0;
    float best_s = -INFINITY;

    if (rank == 256) {
      const int r0 = lane * 8;
      const uint4 p_u4 = *reinterpret_cast<const uint4*>(
          pred_cb + static_cast<size_t>(pred) * 256ULL + r0);
      const uint16_t* p_h = reinterpret_cast<const uint16_t*>(&p_u4);
      const float* g_ptr = gate + static_cast<size_t>(slot) * 256ULL + r0;
      const float4 g0 = *reinterpret_cast<const float4*>(g_ptr);
      const float4 g1 = *reinterpret_cast<const float4*>(g_ptr + 4);
      float ph[8];
      ph[0] = df2_draft_fuse_detail::bf16_to_f32_fused(p_h[0]) * g0.x;
      ph[1] = df2_draft_fuse_detail::bf16_to_f32_fused(p_h[1]) * g0.y;
      ph[2] = df2_draft_fuse_detail::bf16_to_f32_fused(p_h[2]) * g0.z;
      ph[3] = df2_draft_fuse_detail::bf16_to_f32_fused(p_h[3]) * g0.w;
      ph[4] = df2_draft_fuse_detail::bf16_to_f32_fused(p_h[4]) * g1.x;
      ph[5] = df2_draft_fuse_detail::bf16_to_f32_fused(p_h[5]) * g1.y;
      ph[6] = df2_draft_fuse_detail::bf16_to_f32_fused(p_h[6]) * g1.z;
      ph[7] = df2_draft_fuse_detail::bf16_to_f32_fused(p_h[7]) * g1.w;

#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const int32_t cand = top16_idx[slot * 16 + k];
        float score = -INFINITY;
        if (cand >= 0) {
          const uint4 sc_u4 = *reinterpret_cast<const uint4*>(
              succ_cb + static_cast<size_t>(cand) * 256ULL + r0);
          const uint16_t* sc_h = reinterpret_cast<const uint16_t*>(&sc_u4);
          float acc = 0.0f;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            acc = fmaf(ph[j], df2_draft_fuse_detail::bf16_to_f32_fused(sc_h[j]), acc);
          }
          acc = df2_draft_fuse_detail::warp_sum32_fused(acc);
          score = top16_val[slot * 16 + k] + acc;
        }
        if (lane == 0 && isfinite(score) && (k == 0 || !isfinite(best_s) || score > best_s)) {
          best_s = score;
          best_k = k;
        }
      }
    } else {
      const uint16_t* p_row = pred_cb + static_cast<size_t>(pred) * static_cast<size_t>(rank);
      const float* g_row = gate + static_cast<size_t>(slot) * static_cast<size_t>(rank);
      for (int k = 0; k < 16; ++k) {
        const int32_t cand = top16_idx[slot * 16 + k];
        float score = -INFINITY;
        if (cand >= 0) {
          const uint16_t* sc_row = succ_cb + static_cast<size_t>(cand) * static_cast<size_t>(rank);
          float acc = 0.0f;
          for (int r = lane; r < rank; r += 32) {
            const float ph = df2_draft_fuse_detail::bf16_to_f32_fused(p_row[r]) * g_row[r];
            acc = fmaf(ph, df2_draft_fuse_detail::bf16_to_f32_fused(sc_row[r]), acc);
          }
          acc = df2_draft_fuse_detail::warp_sum32_fused(acc);
          score = top16_val[slot * 16 + k] + acc;
        }
        if (lane == 0 && isfinite(score) && (k == 0 || !isfinite(best_s) || score > best_s)) {
          best_s = score;
          best_k = k;
        }
      }
    }

    int32_t chosen = 0;
    if (lane == 0) {
      chosen = top16_idx[slot * 16 + best_k];
      out_draft_toks[slot + 1] = chosen;
    }
    pred = __shfl(chosen, 0, 32);
  }
}

// --- HIP Launch Wrappers (opt-in guarded, zero-alloc, HIP-Graph safe) ---
inline void launch_df2_conv_s0_vec4_f16(
    const float* d_x_f32, const float* d_dyn_f32, const float* d_base_f32,
    uint16_t* d_out_f16, int M, int H, hipStream_t stream) {
  if (M <= 0 || H <= 0 || !d_x_f32 || !d_dyn_f32 || !d_base_f32 || !d_out_f16) return;
  const int n_vec4 = (H + 3) / 4;
  dim3 grid((n_vec4 + 255) / 256, M);
  df2_conv_s0_vec4_f16_kernel<<<grid, 256, 0, stream>>>(
      d_x_f32, d_dyn_f32, d_base_f32, d_out_f16, M, H);
}

inline void launch_df2_gemm_wmma_q4k_m16_direct_a(
    const uint8_t* d_w_q4k, const uint16_t* d_x_f16, float* d_y_f32,
    int M, int N, int K, float output_mult, float softcap,
    hipStream_t stream, bool repacked16) {
  if (M <= 0 || M > 16 || N <= 0 || K < 256 || (K & 255) != 0 || !d_w_q4k || !d_x_f16 || !d_y_f32) return;
  const dim3 grid((N + 63) / 64);
  if (repacked16) {
    df2_gemm_wmma_q4k_m16_direct_a_kernel<true, 4><<<grid, 128, 0, stream>>>(
        d_w_q4k, d_x_f16, d_y_f32, M, N, K, output_mult, softcap);
  } else {
    df2_gemm_wmma_q4k_m16_direct_a_kernel<false, 4><<<grid, 128, 0, stream>>>(
        d_w_q4k, d_x_f16, d_y_f32, M, N, K, output_mult, softcap);
  }
}

inline void launch_df2_selector_walk_w32_vec8(
    const float* d_top16_val, const int32_t* d_top16_idx,
    const float* d_gate_f32, const uint16_t* d_pred_cb_bf16,
    const uint16_t* d_succ_cb_bf16, int32_t anchor_tok,
    int M_slots, int rank, int use_selector,
    int32_t* d_out_draft_toks, const int32_t* d_anchor_ptr,
    hipStream_t stream) {
  if (M_slots <= 0 || !d_top16_val || !d_top16_idx || !d_out_draft_toks) return;
  df2_selector_walk_w32_vec8_kernel<<<1, 32, 0, stream>>>(
      d_top16_val, d_top16_idx, d_gate_f32, d_pred_cb_bf16, d_succ_cb_bf16,
      anchor_tok, M_slots, rank, use_selector, d_out_draft_toks, d_anchor_ptr);
}

#endif  // STRATA_ENABLE_HIP

}  // namespace strata::glimmer::df2_hip
