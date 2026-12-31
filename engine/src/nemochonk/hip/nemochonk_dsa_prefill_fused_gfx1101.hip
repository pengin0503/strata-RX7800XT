// engine/src/nemochonk/hip/nemochonk_dsa_prefill_fused_gfx1101.hip
//
// Dedicated AMD RDNA 3 (gfx1101 / RX 7800 XT) Wave32 HIP kernels + C++20 host
// reference implementations porting ddalcu/mlx-serve#1853 perf(nemochonk)
// zero-copy prefill kernels for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview):
//
//   1. dsa_sparse_mqa_prefill_w32:
//      Fused zero-copy Flash Sparse MQA prefill reading packed [K, k_idx] cache
//      views directly with zero k_sel/v_sel/logits/probs materialization for
//      T >= 16, plus a direct low-latency fast path for 0 < T < 16 (MTP verify).
//      Eliminates the T_all > 2048 prefill cliff.
//
//   2. dsa_indexer_scores_tiled_w32:
//      Tiled INDEXER_Q_TILE = 512 Lightning Indexer scoring with early causal
//      tile-skip (skips KV tiles strictly after max query position in the tile)
//      and bounded scratch (<= 32 MiB at 16K context, zero [T, H_idx, T_all]
//      materialization).
//
//   3. gdp_conv_silu_l2_strided_w32:
//      Fused strided depthwise causal Conv1d (FP32, kernel=4) + SiLU +
//      single-pass per-head L2-norm reading fused in_proj output directly with
//      zero qkv/gate slice copies.
//
// Phase 10 RDNA 3 (gfx1101 / __GFX11__) inline ISA upgrades:
//   - global_load_b128 dlc + s_waitcnt vmcnt(1) double-buffered K/V tile streaming
//     (zero 64 MiB MALL pollution on cold sparse KV reads)
//   - Single-instruction v_exp_f32 (exp2(x * 1.4426950408889634f)) for online
//     FlashAttention softmax and SiLU
//   - Strict Wave32 zero-LDS v_permlanex16_b32 + safe __builtin_amdgcn_update_dpp
//     (bound_ctrl=true, zero mov_dpp)
//   - Explicit __launch_bounds__(256, 4) on every __global__ kernel
//   - 16B-aligned __shared__ arrays (__align__(16)) with 33-stride padding
//     (zero LDS bank conflicts)
//   - Zero static getenv, zero raw atoi, zero hipGraph, zero nontemporal loads
//   - Dual-compilable: #ifdef __HIPCC__ device kernels + clean C++20 host paths

#pragma once

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <bit>
#include "gfx1101_rdna3_isa_primitives.cuh"
#if __has_include("strata/gfx1101/arch_and_mem.cuh")
#include "strata/gfx1101/arch_and_mem.cuh"
#include "strata/gfx1101/wave32_dpp.cuh"
#include "strata/gfx1101/fast_math_asm.cuh"
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"
#else
#include "../../../include/strata/gfx1101/arch_and_mem.cuh"
#include "../../../include/strata/gfx1101/wave32_dpp.cuh"
#include "../../../include/strata/gfx1101/fast_math_asm.cuh"
#include "../../../include/strata/gfx1101/rdna3_external_wave5_adapt.hpp"
#endif

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE != 32)
#error "nemochonk_dsa_prefill_fused_gfx1101.hip requires strict Wave32 on gfx1101"
#endif
#endif

namespace strata::nemochonk::hip_gfx1101 {

// ---------------------------------------------------------------------------
// Architectural & Tile Constants (synchronized with nemochonk_config.hpp)
// ---------------------------------------------------------------------------

inline constexpr uint32_t kPrefillWaveSize = 32u;
inline constexpr uint32_t kPrefillWave32Mask = 0xffffffffu;
inline constexpr uint32_t kPrefillBlockThreads = 256u; // 8 Wave32 waves
inline constexpr uint32_t kPrefillWavesPerBlock = kPrefillBlockThreads / kPrefillWaveSize; // 8u
inline constexpr uint32_t kPrefillLaunchMinBlocks = 4u;

inline constexpr uint32_t kPrefillDsaNumHeads = 16u;
inline constexpr uint32_t kPrefillDsaHeadDim = 256u;
inline constexpr uint32_t kPrefillDsaTopK = 2048u;
inline constexpr uint32_t kPrefillDsaMtpFastThreshold = 16u; // 0 < T < 16 -> MTP verify fast path

inline constexpr uint32_t kIndexerQTile = 512u;   // INDEXER_Q_TILE = 512
inline constexpr uint32_t kIndexerKvTile = 64u;   // Matches block-64 paged KV granularity
inline constexpr uint32_t kIndexerNumHeads = 4u;
inline constexpr uint32_t kIndexerHeadDim = 128u;
inline constexpr uint64_t kIndexerMaxScratchBytes = 32ULL * 1024ULL * 1024ULL; // 32 MiB ceiling

inline constexpr uint32_t kGdpPrefillConvKernel = 4u;
inline constexpr uint32_t kGdpPrefillConvStateLen = kGdpPrefillConvKernel - 1u; // 3u
inline constexpr uint32_t kGdpPrefillNumQkHeads = 24u;
inline constexpr uint32_t kGdpPrefillNumVHeads = 24u;
inline constexpr uint32_t kGdpPrefillQkDim = 128u;
inline constexpr uint32_t kGdpPrefillVDim = 64u;
inline constexpr float kGdpDefaultL2Eps = 1.0e-6f;

static_assert(kPrefillBlockThreads == kPrefillWaveSize * kPrefillWavesPerBlock,
              "Workgroup size must be an exact multiple of Wave32");
static_assert(kIndexerQTile == 512u, "INDEXER_Q_TILE must be 512");
static_assert(static_cast<uint64_t>(kIndexerQTile) * 16384ULL * sizeof(float) <=
                  kIndexerMaxScratchBytes,
              "512-query indexer tile scratch at 16K context must fit within 32 MiB");
static_assert(kGdpPrefillConvKernel == 4u, "GDP depthwise causal conv kernel must be 4");

// ---------------------------------------------------------------------------
// Dispatch / Telemetry Structs
// ---------------------------------------------------------------------------

enum class DsaPrefillPath : uint8_t {
  kNone = 0u,
  kMtpVerifyFast = 1u,      // 0 < T < 16 direct low-latency path
  kFusedFlashLongPrefill = 2u, // T >= 16 zero-copy streaming Flash Sparse MQA
};

struct DsaSparseMqaPrefillStats {
  DsaPrefillPath path = DsaPrefillPath::kNone;
  uint64_t scratch_bytes = 0ULL; // Strictly 0 (zero k_sel/v_sel/logits/probs materialization)
  uint64_t valid_kv_pairs = 0ULL;
};

struct DsaIndexerTiledStats {
  uint32_t q_tile_size = 0u;
  uint32_t kv_tile_size = kIndexerKvTile;
  uint64_t total_tile_pairs = 0ULL;
  uint64_t evaluated_tile_pairs = 0ULL;
  uint64_t skipped_causal_tile_pairs = 0ULL;
  uint64_t scratch_bytes = 0ULL;
  bool materialized_3d_scores = false; // Strictly false (zero [T, H_idx, T_all] materialization)
};

// Compute bounded query tile size so per-tile score scratch stays <= 32 MiB.
inline uint32_t compute_bounded_indexer_q_tile(uint32_t t_all) noexcept {
  if (t_all == 0u) {
    return 0u;
  }
  const uint64_t row_bytes = static_cast<uint64_t>(t_all) * static_cast<uint64_t>(sizeof(float));
  const uint64_t max_rows = kIndexerMaxScratchBytes / row_bytes;
  if (max_rows == 0ULL) {
    return 1u;
  }
  return static_cast<uint32_t>(
      std::min<uint64_t>(static_cast<uint64_t>(kIndexerQTile), max_rows));
}

inline uint64_t compute_indexer_tiled_scratch_bytes(uint32_t q_tile_rows,
                                                    uint32_t t_all) noexcept {
  return static_cast<uint64_t>(q_tile_rows) * static_cast<uint64_t>(t_all) *
         static_cast<uint64_t>(sizeof(float));
}

// ---------------------------------------------------------------------------
// HIP Device Kernels (RDNA 3 gfx1101 Wave32)
// ---------------------------------------------------------------------------

#ifdef __HIPCC__

// RDNA3 MALL-bypassing 128-bit load (dlc=1, glc=0, slc=0) for cold K/V tiles.
__device__ __forceinline__ float4 prefill_rdna3_global_load_b128_dlc(const float* addr) noexcept {
  const auto raw = strata::gfx1101::isa::global_load_b128_dlc(addr);
  return make_float4(std::bit_cast<float>(raw.w0), std::bit_cast<float>(raw.w1),
                     std::bit_cast<float>(raw.w2), std::bit_cast<float>(raw.w3));
}

__device__ __forceinline__ void prefill_rdna3_waitcnt_vmcnt0() noexcept {
  strata::gfx1101::isa::waitcnt_vmcnt<0>();
}
__device__ __forceinline__ void prefill_rdna3_waitcnt_vmcnt4() noexcept {
  strata::gfx1101::isa::waitcnt_vmcnt<4>();
}

// Single-instruction RDNA3 v_exp_f32: exp(x) = exp2(x * ext_wave5::kRcpLn2).
__device__ __forceinline__ float prefill_rdna3_exp2_f32(float x_log2) noexcept {
  return strata::gfx1101::math::exp2_f32(x_log2);
}

__device__ __forceinline__ float prefill_rdna3_exp_f32(float x) noexcept {
  return strata::gfx1101::math::exp_f32(x);
}

__device__ __forceinline__ float prefill_wave32_sum(float v) {
  (void)kPrefillWave32Mask;
  return strata::gfx1101::wave32::reduce_sum_f32<
      32, strata::gfx1101::wave32::ReduceOrder::Desc>(v);
}

__device__ __forceinline__ float prefill_safe_silu(float x) {
  return strata::gfx1101::math::safe_silu_f32(x);
}

// Helper: find next valid sparse KV position in strided sequence [s_cursor, effective_k).
__device__ __forceinline__ bool prefill_find_next_valid_kv(
    const int32_t* __restrict__ k_idx,
    uint64_t idx_row_base,
    uint32_t& s_cursor,
    uint32_t s_step,
    uint32_t effective_k,
    uint32_t t_all,
    uint64_t q_pos,
    uint32_t causal,
    uint32_t& out_k_pos) noexcept {
  while (s_cursor < effective_k) {
    const int32_t raw_pos = k_idx[idx_row_base + s_cursor];
    s_cursor += s_step;
    if (raw_pos < 0) {
      continue;
    }
    const uint32_t k_pos = static_cast<uint32_t>(raw_pos);
    if (k_pos >= t_all || (causal != 0u && k_pos > q_pos)) {
      continue;
    }
    out_k_pos = k_pos;
    return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// Kernel 1a: dsa_sparse_mqa_prefill_w32 (T >= 16 long prefill, zero-copy)
// ---------------------------------------------------------------------------
// Grid:  (num_heads, num_q_tokens, 1)
// Block: (256, 1, 1) = 8 Wave32 waves
//
// Reads packed [K_cache, V_cache] directly using k_idx[t, s] with zero
// k_sel / v_sel / logits / probs global materialization. Each lane owns
// (head_dim / 32) elements (8 floats for head_dim=256).
// On gfx1101 (__GFX11__) with 16B-aligned head_dim=256 KV tiles, streams K/V
// via double-buffered global_load_b128 dlc + s_waitcnt vmcnt(1) and evaluates
// online FlashAttention softmax with single-instruction v_exp_f32.
// LDS: s_m[8], s_l[8], s_acc[8][8][33] (16B-aligned, 33-float inner stride ->
// zero LDS bank conflicts, 8,512 B total).
extern "C" __global__ __launch_bounds__(256, 4)
void dsa_sparse_mqa_prefill_w32(
    const float* __restrict__ q,       // [T, num_heads, head_dim]
    const float* __restrict__ k_cache, // [T_all, kv_stride]
    const float* __restrict__ v_cache, // [T_all, kv_stride]
    const int32_t* __restrict__ k_idx, // [T, topk]
    float* __restrict__ out,           // [T, num_heads, head_dim]
    uint32_t num_q_tokens,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t t_all,
    uint32_t kv_stride,
    uint32_t topk,
    uint32_t q_offset,
    float sm_scale,
    uint32_t causal) {
  constexpr uint32_t kMaxElemsPerLane = kPrefillDsaHeadDim / kPrefillWaveSize; // 8

  __shared__ __align__(16) float s_m[kPrefillWavesPerBlock];
  __shared__ __align__(16) float s_l[kPrefillWavesPerBlock];
  __shared__ __align__(16) float s_acc[kPrefillWavesPerBlock][kMaxElemsPerLane][33];

  const uint32_t tok = blockIdx.x;
  const uint32_t head = blockIdx.y;
  if (head >= num_heads || tok >= num_q_tokens || head_dim == 0u ||
      head_dim > kPrefillDsaHeadDim || (head_dim % kPrefillWaveSize) != 0u) {
    return;
  }

  const uint32_t tid = threadIdx.x;
  const uint32_t wave_id = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t elems_per_lane = head_dim / kPrefillWaveSize;

  const uint64_t q_base =
      (static_cast<uint64_t>(tok) * num_heads + head) * head_dim +
      static_cast<uint64_t>(lane) * elems_per_lane;
  float q_reg[kMaxElemsPerLane];
  float acc[kMaxElemsPerLane];
#pragma unroll
  for (uint32_t j = 0u; j < kMaxElemsPerLane; ++j) {
    q_reg[j] = (j < elems_per_lane) ? q[q_base + j] : 0.0f;
    acc[j] = 0.0f;
  }

  const uint32_t effective_k = (topk < kPrefillDsaTopK) ? topk : kPrefillDsaTopK;
  const uint64_t idx_row_base = static_cast<uint64_t>(tok) * topk;
  const uint64_t q_pos = static_cast<uint64_t>(q_offset) + tok;

  const float sm_scale_log2 = sm_scale * ::strata::gfx1101::ext_wave5::kRcpLn2;
  float m_running = -FLT_MAX;
  float l_running = 0.0f;

  bool merge_log2 = false;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
  const bool use_vec128_dbuf =
      (elems_per_lane == kMaxElemsPerLane) &&
      ((kv_stride & 3u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(k_cache) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(v_cache) & 15u) == 0u);
  merge_log2 = use_vec128_dbuf;
  if (use_vec128_dbuf) {
    uint32_t s_cursor = wave_id;
    uint32_t cur_k_pos = 0u;
    bool has_cur = prefill_find_next_valid_kv(
        k_idx, idx_row_base, s_cursor, kPrefillWavesPerBlock,
        effective_k, t_all, q_pos, causal, cur_k_pos);

    if (has_cur) {
      // Double-buffered K/V register tiles: 2 x float4 per K/V (32B/lane = 1024B/wave).
      float4 k_tile_lo[2];
      float4 k_tile_hi[2];
      float4 v_tile_lo[2];
      float4 v_tile_hi[2];

      const uint64_t lane_off = static_cast<uint64_t>(lane) * kMaxElemsPerLane;
      const uint64_t kv_off0 = static_cast<uint64_t>(cur_k_pos) * kv_stride + lane_off;
      k_tile_lo[0] = prefill_rdna3_global_load_b128_dlc(k_cache + kv_off0);
      k_tile_hi[0] = prefill_rdna3_global_load_b128_dlc(k_cache + kv_off0 + 4u);
      v_tile_lo[0] = prefill_rdna3_global_load_b128_dlc(v_cache + kv_off0);
      v_tile_hi[0] = prefill_rdna3_global_load_b128_dlc(v_cache + kv_off0 + 4u);

      uint32_t buf = 0u;
      while (has_cur) {
        uint32_t next_k_pos = 0u;
        const bool has_next = prefill_find_next_valid_kv(
            k_idx, idx_row_base, s_cursor, kPrefillWavesPerBlock,
            effective_k, t_all, q_pos, causal, next_k_pos);
        const uint32_t next_buf = buf ^ 1u;

        if (has_next) {
          const uint64_t next_off = static_cast<uint64_t>(next_k_pos) * kv_stride + lane_off;
          k_tile_lo[next_buf] = prefill_rdna3_global_load_b128_dlc(k_cache + next_off);
          k_tile_hi[next_buf] = prefill_rdna3_global_load_b128_dlc(k_cache + next_off + 4u);
          v_tile_lo[next_buf] = prefill_rdna3_global_load_b128_dlc(v_cache + next_off);
          v_tile_hi[next_buf] = prefill_rdna3_global_load_b128_dlc(v_cache + next_off + 4u);
          // Overlap next tile's 4 global loads while draining current tile's 4 loads.
          prefill_rdna3_waitcnt_vmcnt4();
        } else {
          prefill_rdna3_waitcnt_vmcnt0();
        }

        const float4 klo = k_tile_lo[buf];
        const float4 khi = k_tile_hi[buf];
        float dot_local = fmaf(q_reg[0], klo.x, 0.0f);
        dot_local = fmaf(q_reg[1], klo.y, dot_local);
        dot_local = fmaf(q_reg[2], klo.z, dot_local);
        dot_local = fmaf(q_reg[3], klo.w, dot_local);
        dot_local = fmaf(q_reg[4], khi.x, dot_local);
        dot_local = fmaf(q_reg[5], khi.y, dot_local);
        dot_local = fmaf(q_reg[6], khi.z, dot_local);
        dot_local = fmaf(q_reg[7], khi.w, dot_local);

        const float score = prefill_wave32_sum(dot_local) * sm_scale_log2;
        const float m_new = fmaxf(m_running, score);
        const float alpha = (l_running > 0.0f) ? prefill_rdna3_exp2_f32(m_running - m_new) : 0.0f;
        const float beta = prefill_rdna3_exp2_f32(score - m_new);

        const float4 vlo = v_tile_lo[buf];
        const float4 vhi = v_tile_hi[buf];
        acc[0] = fmaf(beta, vlo.x, acc[0] * alpha);
        acc[1] = fmaf(beta, vlo.y, acc[1] * alpha);
        acc[2] = fmaf(beta, vlo.z, acc[2] * alpha);
        acc[3] = fmaf(beta, vlo.w, acc[3] * alpha);
        acc[4] = fmaf(beta, vhi.x, acc[4] * alpha);
        acc[5] = fmaf(beta, vhi.y, acc[5] * alpha);
        acc[6] = fmaf(beta, vhi.z, acc[6] * alpha);
        acc[7] = fmaf(beta, vhi.w, acc[7] * alpha);

        l_running = fmaf(l_running, alpha, beta);
        m_running = m_new;

        has_cur = has_next;
        buf = next_buf;
      }
    }
  } else
#endif
  {
    for (uint32_t s = wave_id; s < effective_k; s += kPrefillWavesPerBlock) {
      const int32_t raw_pos = k_idx[idx_row_base + s];
      if (raw_pos < 0) {
        continue;
      }
      const uint32_t k_pos = static_cast<uint32_t>(raw_pos);
      if (k_pos >= t_all || (causal != 0u && k_pos > q_pos)) {
        continue;
      }

      const uint64_t kv_off =
          static_cast<uint64_t>(k_pos) * kv_stride +
          static_cast<uint64_t>(lane) * elems_per_lane;
      const float* k_ptr = k_cache + kv_off;

      float dot_local = 0.0f;
#pragma unroll
      for (uint32_t j = 0u; j < kMaxElemsPerLane; ++j) {
        if (j < elems_per_lane) {
          dot_local = fmaf(q_reg[j], k_ptr[j], dot_local);
        }
      }

      const float score = prefill_wave32_sum(dot_local) * sm_scale;
      const float m_new = fmaxf(m_running, score);
      const float alpha = (l_running > 0.0f) ? prefill_rdna3_exp_f32(m_running - m_new) : 0.0f;
      const float beta = prefill_rdna3_exp_f32(score - m_new);

      const float* v_ptr = v_cache + kv_off;
#pragma unroll
      for (uint32_t j = 0u; j < kMaxElemsPerLane; ++j) {
        if (j < elems_per_lane) {
          acc[j] = fmaf(beta, v_ptr[j], acc[j] * alpha);
        }
      }

      l_running = fmaf(l_running, alpha, beta);
      m_running = m_new;
    }
  }

  if (lane == 0u) {
    s_m[wave_id] = m_running;
    s_l[wave_id] = l_running;
  }
#pragma unroll
  for (uint32_t j = 0u; j < kMaxElemsPerLane; ++j) {
    if (j < elems_per_lane) {
      s_acc[wave_id][j][lane] = acc[j];
    }
  }
  __syncthreads();

  if (wave_id == 0u) {
    float m_global = -FLT_MAX;
#pragma unroll
    for (uint32_t w = 0u; w < kPrefillWavesPerBlock; ++w) {
      if (s_l[w] > 0.0f) {
        m_global = fmaxf(m_global, s_m[w]);
      }
    }

    float l_global = 0.0f;
    float merged[kMaxElemsPerLane];
#pragma unroll
    for (uint32_t j = 0u; j < kMaxElemsPerLane; ++j) {
      merged[j] = 0.0f;
    }

#pragma unroll
    for (uint32_t w = 0u; w < kPrefillWavesPerBlock; ++w) {
      const float lw = s_l[w];
      if (lw > 0.0f) {
        // The vector path saves maxima in log2 units, the scalar path in natural logits.
        const float scale_w = merge_log2 ? prefill_rdna3_exp2_f32(s_m[w] - m_global)
                                         : prefill_rdna3_exp_f32(s_m[w] - m_global);
        l_global = fmaf(lw, scale_w, l_global);
#pragma unroll
        for (uint32_t j = 0u; j < kMaxElemsPerLane; ++j) {
          if (j < elems_per_lane) {
            merged[j] = fmaf(s_acc[w][j][lane], scale_w, merged[j]);
          }
        }
      }
    }

    const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    float* out_ptr = out + q_base;
#pragma unroll
    for (uint32_t j = 0u; j < kMaxElemsPerLane; ++j) {
      if (j < elems_per_lane) {
        out_ptr[j] = merged[j] * inv_l;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 1b: dsa_sparse_mqa_prefill_mtp_fast_w32 (0 < T < 16 MTP verify)
// ---------------------------------------------------------------------------
// Direct fast path for small verification batches (0 < T < 16): maps 1 Wave32
// per (tok, head) with zero LDS barrier overhead when effective_k is moderate,
// saturating CUs across (T * num_heads) without launching unused wave merges.
// Grid:  (ceil((num_q_tokens * num_heads) / 8), 1, 1)
// Block: (256, 1, 1) = 8 Wave32 waves
extern "C" __global__ __launch_bounds__(256, 4)
void dsa_sparse_mqa_prefill_mtp_fast_w32(
    const float* __restrict__ q,       // [T, num_heads, head_dim]
    const float* __restrict__ k_cache, // [T_all, kv_stride]
    const float* __restrict__ v_cache, // [T_all, kv_stride]
    const int32_t* __restrict__ k_idx, // [T, topk]
    float* __restrict__ out,           // [T, num_heads, head_dim]
    uint32_t num_q_tokens,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t t_all,
    uint32_t kv_stride,
    uint32_t topk,
    uint32_t q_offset,
    float sm_scale,
    uint32_t causal) {
  constexpr uint32_t kMaxElemsPerLane = kPrefillDsaHeadDim / kPrefillWaveSize; // 8

  const uint32_t tid = threadIdx.x;
  const uint32_t wave_in_block = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t global_wave = blockIdx.x * kPrefillWavesPerBlock + wave_in_block;
  const uint32_t total_qh = num_q_tokens * num_heads;

  if (global_wave >= total_qh || head_dim == 0u || head_dim > kPrefillDsaHeadDim ||
      (head_dim % kPrefillWaveSize) != 0u) {
    return;
  }

  const uint32_t tok = global_wave / num_heads;
  const uint32_t head = global_wave % num_heads;
  const uint32_t elems_per_lane = head_dim / kPrefillWaveSize;

  const uint64_t q_base =
      (static_cast<uint64_t>(tok) * num_heads + head) * head_dim +
      static_cast<uint64_t>(lane) * elems_per_lane;
  float q_reg[kMaxElemsPerLane];
  float acc[kMaxElemsPerLane];
#pragma unroll
  for (uint32_t j = 0u; j < kMaxElemsPerLane; ++j) {
    q_reg[j] = (j < elems_per_lane) ? q[q_base + j] : 0.0f;
    acc[j] = 0.0f;
  }

  const uint32_t effective_k = (topk < kPrefillDsaTopK) ? topk : kPrefillDsaTopK;
  const uint64_t idx_row_base = static_cast<uint64_t>(tok) * topk;
  const uint64_t q_pos = static_cast<uint64_t>(q_offset) + tok;

  const float sm_scale_log2 = sm_scale * ::strata::gfx1101::ext_wave5::kRcpLn2;
  float m_running = -FLT_MAX;
  float l_running = 0.0f;

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
  const bool use_vec128_dbuf =
      (elems_per_lane == kMaxElemsPerLane) &&
      ((kv_stride & 3u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(k_cache) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(v_cache) & 15u) == 0u);
  if (use_vec128_dbuf) {
    uint32_t s_cursor = 0u;
    uint32_t cur_k_pos = 0u;
    bool has_cur = prefill_find_next_valid_kv(
        k_idx, idx_row_base, s_cursor, 1u,
        effective_k, t_all, q_pos, causal, cur_k_pos);

    if (has_cur) {
      float4 k_tile_lo[2];
      float4 k_tile_hi[2];
      float4 v_tile_lo[2];
      float4 v_tile_hi[2];

      const uint64_t lane_off = static_cast<uint64_t>(lane) * kMaxElemsPerLane;
      const uint64_t kv_off0 = static_cast<uint64_t>(cur_k_pos) * kv_stride + lane_off;
      k_tile_lo[0] = prefill_rdna3_global_load_b128_dlc(k_cache + kv_off0);
      k_tile_hi[0] = prefill_rdna3_global_load_b128_dlc(k_cache + kv_off0 + 4u);
      v_tile_lo[0] = prefill_rdna3_global_load_b128_dlc(v_cache + kv_off0);
      v_tile_hi[0] = prefill_rdna3_global_load_b128_dlc(v_cache + kv_off0 + 4u);

      uint32_t buf = 0u;
      while (has_cur) {
        uint32_t next_k_pos = 0u;
        const bool has_next = prefill_find_next_valid_kv(
            k_idx, idx_row_base, s_cursor, 1u,
            effective_k, t_all, q_pos, causal, next_k_pos);
        const uint32_t next_buf = buf ^ 1u;

        if (has_next) {
          const uint64_t next_off = static_cast<uint64_t>(next_k_pos) * kv_stride + lane_off;
          k_tile_lo[next_buf] = prefill_rdna3_global_load_b128_dlc(k_cache + next_off);
          k_tile_hi[next_buf] = prefill_rdna3_global_load_b128_dlc(k_cache + next_off + 4u);
          v_tile_lo[next_buf] = prefill_rdna3_global_load_b128_dlc(v_cache + next_off);
          v_tile_hi[next_buf] = prefill_rdna3_global_load_b128_dlc(v_cache + next_off + 4u);
          prefill_rdna3_waitcnt_vmcnt4();
        } else {
          prefill_rdna3_waitcnt_vmcnt0();
        }

        const float4 klo = k_tile_lo[buf];
        const float4 khi = k_tile_hi[buf];
        float dot_local = fmaf(q_reg[0], klo.x, 0.0f);
        dot_local = fmaf(q_reg[1], klo.y, dot_local);
        dot_local = fmaf(q_reg[2], klo.z, dot_local);
        dot_local = fmaf(q_reg[3], klo.w, dot_local);
        dot_local = fmaf(q_reg[4], khi.x, dot_local);
        dot_local = fmaf(q_reg[5], khi.y, dot_local);
        dot_local = fmaf(q_reg[6], khi.z, dot_local);
        dot_local = fmaf(q_reg[7], khi.w, dot_local);

        const float score = prefill_wave32_sum(dot_local) * sm_scale_log2;
        const float m_new = fmaxf(m_running, score);
        const float alpha = (l_running > 0.0f) ? prefill_rdna3_exp2_f32(m_running - m_new) : 0.0f;
        const float beta = prefill_rdna3_exp2_f32(score - m_new);

        const float4 vlo = v_tile_lo[buf];
        const float4 vhi = v_tile_hi[buf];
        acc[0] = fmaf(beta, vlo.x, acc[0] * alpha);
        acc[1] = fmaf(beta, vlo.y, acc[1] * alpha);
        acc[2] = fmaf(beta, vlo.z, acc[2] * alpha);
        acc[3] = fmaf(beta, vlo.w, acc[3] * alpha);
        acc[4] = fmaf(beta, vhi.x, acc[4] * alpha);
        acc[5] = fmaf(beta, vhi.y, acc[5] * alpha);
        acc[6] = fmaf(beta, vhi.z, acc[6] * alpha);
        acc[7] = fmaf(beta, vhi.w, acc[7] * alpha);

        l_running = fmaf(l_running, alpha, beta);
        m_running = m_new;

        has_cur = has_next;
        buf = next_buf;
      }
    }
  } else
#endif
  {
    for (uint32_t s = 0u; s < effective_k; ++s) {
      const int32_t raw_pos = k_idx[idx_row_base + s];
      if (raw_pos < 0) {
        continue;
      }
      const uint32_t k_pos = static_cast<uint32_t>(raw_pos);
      if (k_pos >= t_all || (causal != 0u && k_pos > q_pos)) {
        continue;
      }

      const uint64_t kv_off =
          static_cast<uint64_t>(k_pos) * kv_stride +
          static_cast<uint64_t>(lane) * elems_per_lane;
      const float* k_ptr = k_cache + kv_off;

      float dot_local = 0.0f;
#pragma unroll
      for (uint32_t j = 0u; j < kMaxElemsPerLane; ++j) {
        if (j < elems_per_lane) {
          dot_local = fmaf(q_reg[j], k_ptr[j], dot_local);
        }
      }

      const float score = prefill_wave32_sum(dot_local) * sm_scale;
      const float m_new = fmaxf(m_running, score);
      const float alpha = (l_running > 0.0f) ? prefill_rdna3_exp_f32(m_running - m_new) : 0.0f;
      const float beta = prefill_rdna3_exp_f32(score - m_new);

      const float* v_ptr = v_cache + kv_off;
#pragma unroll
      for (uint32_t j = 0u; j < kMaxElemsPerLane; ++j) {
        if (j < elems_per_lane) {
          acc[j] = fmaf(beta, v_ptr[j], acc[j] * alpha);
        }
      }

      l_running = fmaf(l_running, alpha, beta);
      m_running = m_new;
    }
  }

  const float inv_l = (l_running > 0.0f) ? (1.0f / l_running) : 0.0f;
  float* out_ptr = out + q_base;
#pragma unroll
  for (uint32_t j = 0u; j < kMaxElemsPerLane; ++j) {
    if (j < elems_per_lane) {
      out_ptr[j] = acc[j] * inv_l;
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: dsa_indexer_scores_tiled_w32 (INDEXER_Q_TILE=512 + early skip)
// ---------------------------------------------------------------------------
// Computes fused weighted-ReLU Lightning Indexer scores for one query tile
// [q_tile_start, q_tile_start + q_tile_len) into a bounded [q_tile_len, T_all]
// scratch buffer (<= 32 MiB at 16K context, zero [T, H_idx, T_all] buffer).
//
// Early causal tile-skip:
//   Each block (kv_tile_id, q_local) exits immediately before loading K if
//   kv_tile_id * kIndexerKvTile > max_q_pos_in_tile (and fills -FLT_MAX only
//   for in-tile causal triangles).
//
// Grid:  (num_kv_tiles, q_tile_len, 1)
// Block: (256, 1, 1) = 8 Wave32 waves, each wave scores 8 keys in the 64-key tile.
extern "C" __global__ __launch_bounds__(256, 4)
void dsa_indexer_scores_tiled_w32(
    const float* __restrict__ q_idx,            // [T, H_idx, D_idx]
    const float* __restrict__ k_idx,            // [T_all, D_idx]
    const float* __restrict__ idx_head_weights, // [T, H_idx] if per_token else [H_idx]
    float* __restrict__ tile_scores_out,        // [q_tile_len, T_all]
    uint32_t q_tile_start,
    uint32_t q_tile_len,
    uint32_t t_all,
    uint32_t q_offset,
    uint32_t num_idx_heads,
    uint32_t idx_head_dim,
    uint32_t weights_per_token,
    uint32_t use_relu,
    uint32_t causal) {
  constexpr uint32_t kKeysPerWave = kIndexerKvTile / kPrefillWavesPerBlock; // 8
  constexpr uint32_t kMaxCompsPerLane = kIndexerHeadDim / kPrefillWaveSize; // 4

  __shared__ __align__(16) float s_q[kIndexerNumHeads][kMaxCompsPerLane][33];
  __shared__ __align__(16) float s_w[kIndexerNumHeads];

  const uint32_t kv_tile = blockIdx.x;
  const uint32_t q_local = blockIdx.y;
  if (q_local >= q_tile_len || num_idx_heads == 0u || num_idx_heads > kIndexerNumHeads ||
      idx_head_dim == 0u || idx_head_dim > kIndexerHeadDim ||
      (idx_head_dim % kPrefillWaveSize) != 0u) {
    return;
  }

  const uint32_t k_tile_start = kv_tile * kIndexerKvTile;
  if (k_tile_start >= t_all) {
    return;
  }

  const uint64_t q_tok = static_cast<uint64_t>(q_tile_start) + static_cast<uint64_t>(q_local);
  const uint64_t q_pos = static_cast<uint64_t>(q_offset) + q_tok;
  const uint64_t max_q_pos_in_tile =
      static_cast<uint64_t>(q_offset) + static_cast<uint64_t>(q_tile_start) +
      static_cast<uint64_t>(q_tile_len) - 1ull;

  // Early causal tile-skip: skip any KV tile strictly after max_q_pos_in_tile
  // (and any KV tile strictly after this query's own causal position).
  if (causal != 0u && (static_cast<uint64_t>(k_tile_start) > max_q_pos_in_tile ||
                       static_cast<uint64_t>(k_tile_start) > q_pos)) {
    const uint32_t tid_skip = threadIdx.x;
    if (tid_skip < kIndexerKvTile) {
      const uint32_t k_pos = k_tile_start + tid_skip;
      if (k_pos < t_all) {
        tile_scores_out[static_cast<uint64_t>(q_local) * t_all + k_pos] = -FLT_MAX;
      }
    }
    return;
  }

  const uint32_t tid = threadIdx.x;
  const uint32_t wave_id = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t comps_per_lane = idx_head_dim / kPrefillWaveSize;

  // Cooperatively stage q_idx[q_tok, 0..H_idx-1, 0..D_idx-1] into conflict-free LDS.
  const uint32_t total_q_elems = num_idx_heads * idx_head_dim;
  const uint64_t q_tok_base = static_cast<uint64_t>(q_tok) * total_q_elems;
  for (uint32_t i = tid; i < total_q_elems; i += kPrefillBlockThreads) {
    const uint32_t h = i / idx_head_dim;
    const uint32_t d = i % idx_head_dim;
    const uint32_t l_idx = d / comps_per_lane;
    const uint32_t c_idx = d % comps_per_lane;
    s_q[h][c_idx][l_idx] = q_idx[q_tok_base + i];
  }
  if (tid < num_idx_heads) {
    if (idx_head_weights == nullptr) {
      s_w[tid] = 1.0f;
    } else if (weights_per_token != 0u) {
      s_w[tid] = idx_head_weights[static_cast<uint64_t>(q_tok) * num_idx_heads + tid];
    } else {
      s_w[tid] = idx_head_weights[tid];
    }
  }
  __syncthreads();

  const uint32_t slot_begin = wave_id * kKeysPerWave;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
  const bool k_vec128_aligned =
      (comps_per_lane == kMaxCompsPerLane) &&
      ((reinterpret_cast<uintptr_t>(k_idx) & 15u) == 0u);
#endif

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
  if (k_vec128_aligned) {
    const uint32_t max_k = (causal != 0u && q_pos + 1ull < static_cast<uint64_t>(t_all))
                               ? static_cast<uint32_t>(q_pos + 1ull)
                               : t_all;
    const uint32_t k_base = k_tile_start + slot_begin;
    const uint64_t lane_off = static_cast<uint64_t>(lane) * kMaxCompsPerLane;
    if (k_base < max_k) {
      float4 k_buf[2];
      k_buf[0] = prefill_rdna3_global_load_b128_dlc(
          k_idx + static_cast<uint64_t>(k_base) * idx_head_dim + lane_off);
      uint32_t cur = 0u;
      for (uint32_t t = 0u; t < kKeysPerWave && (k_base + t) < max_k; ++t) {
        const uint32_t k_pos = k_base + t;
        const bool has_next = (t + 1u < kKeysPerWave) && (k_pos + 1u < max_k);
        const uint32_t nxt = cur ^ 1u;
        if (has_next) {
          k_buf[nxt] = prefill_rdna3_global_load_b128_dlc(
              k_idx + static_cast<uint64_t>(k_pos + 1u) * idx_head_dim + lane_off);
          strata::gfx1101::isa::waitcnt_vmcnt<1>();
        } else {
          prefill_rdna3_waitcnt_vmcnt0();
        }
        const float4 kv = k_buf[cur];
        const float k_reg[4] = {kv.x, kv.y, kv.z, kv.w};
        float total_score = 0.0f;
        for (uint32_t h = 0u; h < num_idx_heads; ++h) {
          float dot_h = 0.0f;
#pragma unroll
          for (uint32_t c = 0u; c < kMaxCompsPerLane; ++c) {
            dot_h = fmaf(s_q[h][c][lane], k_reg[c], dot_h);
          }
          dot_h = prefill_wave32_sum(dot_h);
          if (lane == 0u) {
            if (use_relu != 0u) {
              dot_h = fmaxf(0.0f, dot_h);
            }
            total_score = fmaf(s_w[h], dot_h, total_score);
          }
        }
        if (lane == 0u) {
          tile_scores_out[static_cast<uint64_t>(q_local) * t_all + k_pos] = total_score;
        }
        cur = nxt;
      }
    }
    if (causal != 0u && lane == 0u) {
      for (uint32_t t = 0u; t < kKeysPerWave; ++t) {
        const uint32_t k_pos = k_base + t;
        if (k_pos >= t_all) break;
        if (k_pos > q_pos) {
          tile_scores_out[static_cast<uint64_t>(q_local) * t_all + k_pos] = -FLT_MAX;
        }
      }
    }
    return;
  }
#endif
  for (uint32_t t = 0u; t < kKeysPerWave; ++t) {
    const uint32_t k_pos = k_tile_start + slot_begin + t;
    if (k_pos >= t_all) {
      break;
    }
    if (causal != 0u && k_pos > q_pos) {
      if (lane == 0u) {
        tile_scores_out[static_cast<uint64_t>(q_local) * t_all + k_pos] = -FLT_MAX;
      }
      continue;
    }

    const float* k_ptr =
        k_idx + static_cast<uint64_t>(k_pos) * idx_head_dim +
        static_cast<uint64_t>(lane) * comps_per_lane;
    float k_reg[kMaxCompsPerLane];
    {
#pragma unroll
      for (uint32_t c = 0u; c < kMaxCompsPerLane; ++c) {
        k_reg[c] = (c < comps_per_lane) ? k_ptr[c] : 0.0f;
      }
    }

    float total_score = 0.0f;
    for (uint32_t h = 0u; h < num_idx_heads; ++h) {
      float dot_h = 0.0f;
#pragma unroll
      for (uint32_t c = 0u; c < kMaxCompsPerLane; ++c) {
        if (c < comps_per_lane) {
          dot_h = fmaf(s_q[h][c][lane], k_reg[c], dot_h);
        }
      }
      dot_h = prefill_wave32_sum(dot_h);
      if (lane == 0u) {
        if (use_relu != 0u) {
          dot_h = fmaxf(0.0f, dot_h);
        }
        total_score = fmaf(s_w[h], dot_h, total_score);
      }
    }

    if (lane == 0u) {
      tile_scores_out[static_cast<uint64_t>(q_local) * t_all + k_pos] = total_score;
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 3: gdp_conv_silu_l2_strided_w32
// ---------------------------------------------------------------------------
// Fused strided depthwise causal Conv1d (FP32, kernel=4) + SiLU + single-pass
// per-head L2-norm reading fused in_proj output directly with zero qkv/gate
// slice copies.
//
// Each Wave32 wave handles 1 head (Q, K, or V) for 1 token:
//   - Q heads [0, num_qk_heads):      Conv1d(k=4) + SiLU + Wave32 L2-norm
//   - K heads [num_qk_heads, 2*H_qk): Conv1d(k=4) + SiLU + Wave32 L2-norm
//   - V heads [2*H_qk, 2*H_qk+H_v):   Conv1d(k=4) + SiLU
//   - On tok == num_tokens - 1, updates conv_state_out[c, 0..2].
//
// Grid:  (ceil((2*num_qk_heads + num_v_heads) / 8), num_tokens, 1)
// Block: (256, 1, 1) = 8 Wave32 waves (zero LDS, pure Wave32 DPP reduction)
extern "C" __global__ __launch_bounds__(256, 4)
void gdp_conv_silu_l2_strided_w32(
    const float* __restrict__ in_proj,        // [T, in_proj_stride]
    const float* __restrict__ conv_state_in,  // [conv_channels, 3] or nullptr
    const float* __restrict__ conv_weight,    // [conv_channels, 4]
    const float* __restrict__ conv_bias,      // [conv_channels] or nullptr
    float* __restrict__ q_out,                // [T, num_qk_heads, qk_dim]
    float* __restrict__ k_out,                // [T, num_qk_heads, qk_dim]
    float* __restrict__ v_out,                // [T, num_v_heads, v_dim]
    float* __restrict__ conv_state_out,       // [conv_channels, 3] or nullptr
    uint32_t num_tokens,
    uint32_t in_proj_stride,
    uint32_t q_offset,
    uint32_t k_offset,
    uint32_t v_offset,
    uint32_t num_qk_heads,
    uint32_t num_v_heads,
    uint32_t qk_dim,
    uint32_t v_dim,
    float l2_eps) {
  constexpr uint32_t kMaxLaneElems = kGdpPrefillQkDim / kPrefillWaveSize; // 4

  const uint32_t tid = threadIdx.x;
  const uint32_t wave_in_block = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t tok = blockIdx.x;
  const uint32_t head_global = blockIdx.y * kPrefillWavesPerBlock + wave_in_block;

  const uint32_t total_heads = 2u * num_qk_heads + num_v_heads;
  if (tok >= num_tokens || head_global >= total_heads) {
    return;
  }

  const bool is_q = (head_global < num_qk_heads);
  const bool is_k = (!is_q && head_global < 2u * num_qk_heads);
  const bool apply_l2 = (is_q || is_k);

  const uint32_t q_total = num_qk_heads * qk_dim;
  const uint32_t k_total = num_qk_heads * qk_dim;

  uint32_t local_head = 0u;
  uint32_t hdim = 0u;
  uint32_t proj_base_col = 0u;
  uint32_t conv_base_ch = 0u;
  float* out_base = nullptr;

  if (is_q) {
    local_head = head_global;
    hdim = qk_dim;
    proj_base_col = q_offset + local_head * qk_dim;
    conv_base_ch = local_head * qk_dim;
    out_base = q_out + (static_cast<uint64_t>(tok) * num_qk_heads + local_head) * qk_dim;
  } else if (is_k) {
    local_head = head_global - num_qk_heads;
    hdim = qk_dim;
    proj_base_col = k_offset + local_head * qk_dim;
    conv_base_ch = q_total + local_head * qk_dim;
    out_base = k_out + (static_cast<uint64_t>(tok) * num_qk_heads + local_head) * qk_dim;
  } else {
    local_head = head_global - 2u * num_qk_heads;
    hdim = v_dim;
    proj_base_col = v_offset + local_head * v_dim;
    conv_base_ch = q_total + k_total + local_head * v_dim;
    out_base = v_out + (static_cast<uint64_t>(tok) * num_v_heads + local_head) * v_dim;
  }

  if (hdim == 0u || hdim > kGdpPrefillQkDim || (hdim % kPrefillWaveSize) != 0u) {
    return;
  }
  const uint32_t elems_per_lane = hdim / kPrefillWaveSize;

  float act[kMaxLaneElems];
  float local_sum_sq = 0.0f;

#pragma unroll
  for (uint32_t j = 0u; j < kMaxLaneElems; ++j) {
    if (j >= elems_per_lane) {
      act[j] = 0.0f;
      continue;
    }
    const uint32_t d = lane * elems_per_lane + j;
    const uint32_t col = proj_base_col + d;
    const uint32_t ch = conv_base_ch + d;

    // Gather 4 causal taps directly from conv_state_in and strided in_proj.
    float taps[kGdpPrefillConvKernel];
#pragma unroll
    for (uint32_t k = 0u; k < kGdpPrefillConvKernel; ++k) {
      const int64_t src_t =
          static_cast<int64_t>(tok) - static_cast<int64_t>(kGdpPrefillConvKernel - 1u - k);
      if (src_t >= 0) {
        taps[k] = in_proj[static_cast<uint64_t>(src_t) * in_proj_stride + col];
      } else if (conv_state_in != nullptr) {
        const uint32_t state_idx =
            static_cast<uint32_t>(static_cast<int64_t>(kGdpPrefillConvStateLen) + src_t);
        taps[k] = conv_state_in[static_cast<uint64_t>(ch) * kGdpPrefillConvStateLen + state_idx];
      } else {
        taps[k] = 0.0f;
      }
    }

    const float* w_ptr = conv_weight + static_cast<uint64_t>(ch) * kGdpPrefillConvKernel;
    float acc = (conv_bias != nullptr) ? conv_bias[ch] : 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < kGdpPrefillConvKernel; ++k) {
      acc = fmaf(taps[k], w_ptr[k], acc);
    }

    const float y = prefill_safe_silu(acc);
    act[j] = y;
    if (apply_l2) {
      local_sum_sq = fmaf(y, y, local_sum_sq);
    }

    if (conv_state_out != nullptr && tok == (num_tokens - 1u)) {
      float* st_out = conv_state_out + static_cast<uint64_t>(ch) * kGdpPrefillConvStateLen;
      st_out[0] = taps[1];
      st_out[1] = taps[2];
      st_out[2] = taps[3];
    }
  }

  float scale = 1.0f;
  if (apply_l2) {
    const float sum_sq = prefill_wave32_sum(local_sum_sq);
    const float safe_eps = (isfinite(l2_eps) && l2_eps > 0.0f) ? l2_eps : kGdpDefaultL2Eps;
    scale = rsqrtf(sum_sq + safe_eps);
  }

#pragma unroll
  for (uint32_t j = 0u; j < kMaxLaneElems; ++j) {
    if (j < elems_per_lane) {
      const uint32_t d = lane * elems_per_lane + j;
      out_base[d] = act[j] * scale;
    }
  }
}

// ---------------------------------------------------------------------------
// HIP Host Launch Wrappers
// ---------------------------------------------------------------------------

inline hipError_t launch_dsa_sparse_mqa_prefill_w32(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    const int32_t* k_idx,
    float* out,
    uint32_t num_q_tokens,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t t_all,
    uint32_t kv_stride,
    uint32_t topk,
    uint32_t q_offset,
    float sm_scale,
    bool causal,
    hipStream_t stream) {
  if (q == nullptr || k_cache == nullptr || v_cache == nullptr ||
      k_idx == nullptr || out == nullptr ||
      num_q_tokens == 0u || num_heads == 0u || head_dim == 0u ||
      head_dim > kPrefillDsaHeadDim || (head_dim % kPrefillWaveSize) != 0u ||
      t_all == 0u || kv_stride < head_dim || topk == 0u) {
    return hipErrorInvalidValue;
  }

  if (num_q_tokens < kPrefillDsaMtpFastThreshold) {
    const uint64_t total_qh = static_cast<uint64_t>(num_q_tokens) * static_cast<uint64_t>(num_heads);
    const uint64_t num_blocks_64 =
        (total_qh + static_cast<uint64_t>(kPrefillWavesPerBlock) - 1ull) /
        static_cast<uint64_t>(kPrefillWavesPerBlock);
    if (num_blocks_64 > 0x7FFFFFFFull) {
      return hipErrorInvalidConfiguration;
    }
    const uint32_t num_blocks = static_cast<uint32_t>(num_blocks_64);
    hipLaunchKernelGGL(
        dsa_sparse_mqa_prefill_mtp_fast_w32,
        dim3(num_blocks, 1u, 1u),
        dim3(kPrefillBlockThreads, 1u, 1u),
        0u,
        stream,
        q,
        k_cache,
        v_cache,
        k_idx,
        out,
        num_q_tokens,
        num_heads,
        head_dim,
        t_all,
        kv_stride,
        topk,
        q_offset,
        sm_scale,
        causal ? 1u : 0u);
    return hipGetLastError();
  }

  if (num_heads > 65535u || num_q_tokens > 0x7FFFFFFFu) {
    return hipErrorInvalidConfiguration;
  }
  hipLaunchKernelGGL(
      dsa_sparse_mqa_prefill_w32,
      dim3(num_q_tokens, num_heads, 1u),
      dim3(kPrefillBlockThreads, 1u, 1u),
      0u,
      stream,
      q,
      k_cache,
      v_cache,
      k_idx,
      out,
      num_q_tokens,
      num_heads,
      head_dim,
      t_all,
      kv_stride,
      topk,
      q_offset,
      sm_scale,
      causal ? 1u : 0u);
  return hipGetLastError();
}

inline hipError_t launch_dsa_indexer_scores_tiled_w32(
    const float* q_idx,
    const float* k_idx,
    const float* idx_head_weights,
    float* tile_scores_out,
    uint32_t q_tile_start,
    uint32_t q_tile_len,
    uint32_t t_all,
    uint32_t q_offset,
    uint32_t num_idx_heads,
    uint32_t idx_head_dim,
    bool weights_per_token,
    bool use_relu,
    bool causal,
    hipStream_t stream) {
  if (q_idx == nullptr || k_idx == nullptr || idx_head_weights == nullptr ||
      tile_scores_out == nullptr ||
      q_tile_len == 0u || q_tile_len > kIndexerQTile || t_all == 0u ||
      num_idx_heads == 0u || num_idx_heads > kIndexerNumHeads ||
      idx_head_dim == 0u || idx_head_dim > kIndexerHeadDim ||
      (idx_head_dim % kPrefillWaveSize) != 0u) {
    return hipErrorInvalidValue;
  }
  const uint64_t num_kv_tiles_64 =
      (static_cast<uint64_t>(t_all) + static_cast<uint64_t>(kIndexerKvTile) - 1ull) /
      static_cast<uint64_t>(kIndexerKvTile);
  if (num_kv_tiles_64 > 0x7FFFFFFFull) {
    return hipErrorInvalidConfiguration;
  }
  const uint32_t num_kv_tiles = static_cast<uint32_t>(num_kv_tiles_64);
  hipLaunchKernelGGL(
      dsa_indexer_scores_tiled_w32,
      dim3(num_kv_tiles, q_tile_len, 1u),
      dim3(kPrefillBlockThreads, 1u, 1u),
      0u,
      stream,
      q_idx,
      k_idx,
      idx_head_weights,
      tile_scores_out,
      q_tile_start,
      q_tile_len,
      t_all,
      q_offset,
      num_idx_heads,
      idx_head_dim,
      weights_per_token ? 1u : 0u,
      use_relu ? 1u : 0u,
      causal ? 1u : 0u);
  return hipGetLastError();
}

inline hipError_t launch_gdp_conv_silu_l2_strided_w32(
    const float* in_proj,
    const float* conv_state_in,
    const float* conv_weight,
    const float* conv_bias,
    float* q_out,
    float* k_out,
    float* v_out,
    float* conv_state_out,
    uint32_t num_tokens,
    uint32_t in_proj_stride,
    uint32_t q_offset,
    uint32_t k_offset,
    uint32_t v_offset,
    uint32_t num_qk_heads,
    uint32_t num_v_heads,
    uint32_t qk_dim,
    uint32_t v_dim,
    float l2_eps,
    hipStream_t stream) {
  if (in_proj == nullptr || conv_weight == nullptr || q_out == nullptr ||
      k_out == nullptr || v_out == nullptr ||
      num_tokens == 0u || num_qk_heads == 0u || num_v_heads == 0u ||
      qk_dim == 0u || qk_dim > kGdpPrefillQkDim || (qk_dim % kPrefillWaveSize) != 0u ||
      v_dim == 0u || v_dim > kGdpPrefillQkDim || (v_dim % kPrefillWaveSize) != 0u) {
    return hipErrorInvalidValue;
  }
  const uint64_t q_span = static_cast<uint64_t>(num_qk_heads) * static_cast<uint64_t>(qk_dim);
  const uint64_t v_span = static_cast<uint64_t>(num_v_heads) * static_cast<uint64_t>(v_dim);
  if (static_cast<uint64_t>(q_offset) + q_span > static_cast<uint64_t>(in_proj_stride) ||
      static_cast<uint64_t>(k_offset) + q_span > static_cast<uint64_t>(in_proj_stride) ||
      static_cast<uint64_t>(v_offset) + v_span > static_cast<uint64_t>(in_proj_stride)) {
    return hipErrorInvalidValue;
  }
  if (num_tokens > 1u && conv_state_in != nullptr && conv_state_out != nullptr) {
    const uint64_t total_ch = 2ull * q_span + v_span;
    const uint64_t state_bytes = total_ch * static_cast<uint64_t>(kGdpPrefillConvStateLen) * sizeof(float);
    const uintptr_t in_beg = reinterpret_cast<uintptr_t>(conv_state_in);
    const uintptr_t out_beg = reinterpret_cast<uintptr_t>(conv_state_out);
    if (state_bytes > std::numeric_limits<uintptr_t>::max() - in_beg ||
        state_bytes > std::numeric_limits<uintptr_t>::max() - out_beg) {
      return hipErrorInvalidValue;
    }
    const uintptr_t in_end = in_beg + static_cast<uintptr_t>(state_bytes);
    const uintptr_t out_end = out_beg + static_cast<uintptr_t>(state_bytes);
    if (!(out_end <= in_beg || in_end <= out_beg)) {
      return hipErrorInvalidValue;
    }
  }
  const uint64_t total_heads_64 =
      2ull * static_cast<uint64_t>(num_qk_heads) + static_cast<uint64_t>(num_v_heads);
  const uint64_t head_blocks_64 =
      (total_heads_64 + static_cast<uint64_t>(kPrefillWavesPerBlock) - 1ull) /
      static_cast<uint64_t>(kPrefillWavesPerBlock);
  if (head_blocks_64 > 65535ull || num_tokens > 0x7FFFFFFFu) {
    return hipErrorInvalidConfiguration;
  }
  const uint32_t head_blocks = static_cast<uint32_t>(head_blocks_64);
  hipLaunchKernelGGL(
      gdp_conv_silu_l2_strided_w32,
      dim3(num_tokens, head_blocks, 1u),
      dim3(kPrefillBlockThreads, 1u, 1u),
      0u,
      stream,
      in_proj,
      conv_state_in,
      conv_weight,
      conv_bias,
      q_out,
      k_out,
      v_out,
      conv_state_out,
      num_tokens,
      in_proj_stride,
      q_offset,
      k_offset,
      v_offset,
      num_qk_heads,
      num_v_heads,
      qk_dim,
      v_dim,
      l2_eps);
  return hipGetLastError();
}

#endif // __HIPCC__

// ---------------------------------------------------------------------------
// Clean C++20 Host Reference Implementations (Dual-Compilable)
// ---------------------------------------------------------------------------

inline float host_safe_silu(float x) noexcept {
  if (x >= 0.0f) {
    return x / (1.0f + std::exp(-x));
  }
  const float ex = std::exp(x);
  return x * (ex / (1.0f + ex));
}

// Host implementation mirroring dsa_sparse_mqa_prefill_w32 (both T >= 16
// zero-copy Flash Sparse MQA and 0 < T < 16 MTP verify fast path).
// Zero k_sel / v_sel / logits / probs allocations.
inline DsaSparseMqaPrefillStats dsa_sparse_mqa_prefill_w32_host(
    const float* q,       // [T, num_heads, head_dim]
    const float* k_cache, // [T_all, kv_stride]
    const float* v_cache, // [T_all, kv_stride]
    const int32_t* k_idx, // [T, topk]
    float* out,           // [T, num_heads, head_dim]
    uint32_t num_q_tokens,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t t_all,
    uint32_t kv_stride,
    uint32_t topk,
    uint32_t q_offset,
    float sm_scale,
    bool causal = true) {
  DsaSparseMqaPrefillStats stats{};
  if (q == nullptr || k_cache == nullptr || v_cache == nullptr || k_idx == nullptr ||
      out == nullptr || num_q_tokens == 0u || num_heads == 0u || head_dim == 0u ||
      t_all == 0u || kv_stride < head_dim || topk == 0u) {
    return stats;
  }

  const uint32_t effective_k = std::min(topk, kPrefillDsaTopK);
  stats.scratch_bytes = 0ULL;

  if (num_q_tokens < kPrefillDsaMtpFastThreshold) {
    // Direct MTP verify fast path (0 < T < 16): single-wave online softmax per (tok, head).
    stats.path = DsaPrefillPath::kMtpVerifyFast;
    std::vector<float> acc(head_dim, 0.0f);

    for (uint32_t tok = 0u; tok < num_q_tokens; ++tok) {
      const uint64_t q_pos = static_cast<uint64_t>(q_offset) + tok;
      const int32_t* idx_row = k_idx + static_cast<size_t>(tok) * topk;

      for (uint32_t h = 0u; h < num_heads; ++h) {
        const size_t q_base = (static_cast<size_t>(tok) * num_heads + h) * head_dim;
        const float* q_ptr = q + q_base;
        float* o_ptr = out + q_base;

        std::fill(acc.begin(), acc.end(), 0.0f);
        float m_running = -std::numeric_limits<float>::max();
        float l_running = 0.0f;

        for (uint32_t s = 0u; s < effective_k; ++s) {
          const int32_t raw_pos = idx_row[s];
          if (raw_pos < 0) {
            continue;
          }
          const uint32_t k_pos = static_cast<uint32_t>(raw_pos);
          if (k_pos >= t_all || (causal && k_pos > q_pos)) {
            continue;
          }
          ++stats.valid_kv_pairs;

          const float* k_ptr = k_cache + static_cast<size_t>(k_pos) * kv_stride;
          float dot = 0.0f;
          for (uint32_t d = 0u; d < head_dim; ++d) {
            dot = std::fma(q_ptr[d], k_ptr[d], dot);
          }

          const float score = dot * sm_scale;
          const float m_new = std::max(m_running, score);
          const float alpha = (l_running > 0.0f) ? std::exp(m_running - m_new) : 0.0f;
          const float beta = std::exp(score - m_new);

          const float* v_ptr = v_cache + static_cast<size_t>(k_pos) * kv_stride;
          for (uint32_t d = 0u; d < head_dim; ++d) {
            acc[d] = std::fma(beta, v_ptr[d], acc[d] * alpha);
          }
          l_running = std::fma(l_running, alpha, beta);
          m_running = m_new;
        }

        const float inv_l = (l_running > 0.0f) ? (1.0f / l_running) : 0.0f;
        for (uint32_t d = 0u; d < head_dim; ++d) {
          o_ptr[d] = acc[d] * inv_l;
        }
      }
    }
    return stats;
  }

  // Long prefill path (T >= 16): mirrors 8-wave strided Flash Sparse MQA + wave merge.
  stats.path = DsaPrefillPath::kFusedFlashLongPrefill;
  std::vector<float> wave_acc(static_cast<size_t>(kPrefillWavesPerBlock) * head_dim, 0.0f);
  float wave_m[kPrefillWavesPerBlock];
  float wave_l[kPrefillWavesPerBlock];

  for (uint32_t tok = 0u; tok < num_q_tokens; ++tok) {
    const uint64_t q_pos = static_cast<uint64_t>(q_offset) + tok;
    const int32_t* idx_row = k_idx + static_cast<size_t>(tok) * topk;

    for (uint32_t h = 0u; h < num_heads; ++h) {
      const size_t q_base = (static_cast<size_t>(tok) * num_heads + h) * head_dim;
      const float* q_ptr = q + q_base;
      float* o_ptr = out + q_base;

      std::fill(wave_acc.begin(), wave_acc.end(), 0.0f);
      for (uint32_t w = 0u; w < kPrefillWavesPerBlock; ++w) {
        wave_m[w] = -std::numeric_limits<float>::max();
        wave_l[w] = 0.0f;
      }

      for (uint32_t w = 0u; w < kPrefillWavesPerBlock; ++w) {
        float* w_acc = wave_acc.data() + static_cast<size_t>(w) * head_dim;
        float m_running = -std::numeric_limits<float>::max();
        float l_running = 0.0f;

        for (uint32_t s = w; s < effective_k; s += kPrefillWavesPerBlock) {
          const int32_t raw_pos = idx_row[s];
          if (raw_pos < 0) {
            continue;
          }
          const uint32_t k_pos = static_cast<uint32_t>(raw_pos);
          if (k_pos >= t_all || (causal && k_pos > q_pos)) {
            continue;
          }
          ++stats.valid_kv_pairs;

          const float* k_ptr = k_cache + static_cast<size_t>(k_pos) * kv_stride;
          float dot = 0.0f;
          for (uint32_t d = 0u; d < head_dim; ++d) {
            dot = std::fma(q_ptr[d], k_ptr[d], dot);
          }

          const float score = dot * sm_scale;
          const float m_new = std::max(m_running, score);
          const float alpha = (l_running > 0.0f) ? std::exp(m_running - m_new) : 0.0f;
          const float beta = std::exp(score - m_new);

          const float* v_ptr = v_cache + static_cast<size_t>(k_pos) * kv_stride;
          for (uint32_t d = 0u; d < head_dim; ++d) {
            w_acc[d] = std::fma(beta, v_ptr[d], w_acc[d] * alpha);
          }
          l_running = std::fma(l_running, alpha, beta);
          m_running = m_new;
        }
        wave_m[w] = m_running;
        wave_l[w] = l_running;
      }

      float m_global = -std::numeric_limits<float>::max();
      for (uint32_t w = 0u; w < kPrefillWavesPerBlock; ++w) {
        if (wave_l[w] > 0.0f) {
          m_global = std::max(m_global, wave_m[w]);
        }
      }

      float l_global = 0.0f;
      std::fill(o_ptr, o_ptr + head_dim, 0.0f);
      for (uint32_t w = 0u; w < kPrefillWavesPerBlock; ++w) {
        if (wave_l[w] > 0.0f) {
          const float scale_w = std::exp(wave_m[w] - m_global);
          l_global = std::fma(wave_l[w], scale_w, l_global);
          const float* w_acc = wave_acc.data() + static_cast<size_t>(w) * head_dim;
          for (uint32_t d = 0u; d < head_dim; ++d) {
            o_ptr[d] = std::fma(w_acc[d], scale_w, o_ptr[d]);
          }
        }
      }

      const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
      for (uint32_t d = 0u; d < head_dim; ++d) {
        o_ptr[d] *= inv_l;
      }
    }
  }
  return stats;
}

// Host implementation mirroring dsa_indexer_scores_tiled_w32 with
// INDEXER_Q_TILE = 512, early causal tile-skip, bounded <= 32 MiB scratch,
// and top-k selection per query without ever materializing [T, H_idx, T_all].
inline DsaIndexerTiledStats dsa_indexer_scores_tiled_w32_host(
    const float* q_idx,            // [T, H_idx, D_idx]
    const float* k_idx,            // [T_all, D_idx]
    const float* idx_head_weights, // [T, H_idx] if weights_per_token else [H_idx] (or nullptr)
    int32_t* topk_indices_out,     // [T, topk]
    float* topk_scores_out,        // [T, topk] (may be nullptr)
    uint32_t num_q_tokens,
    uint32_t t_all,
    uint32_t q_offset,
    uint32_t num_idx_heads,
    uint32_t idx_head_dim,
    uint32_t topk,
    bool weights_per_token = true,
    bool use_relu = true,
    bool causal = true) {
  DsaIndexerTiledStats stats{};
  if (q_idx == nullptr || k_idx == nullptr || topk_indices_out == nullptr ||
      num_q_tokens == 0u || t_all == 0u || num_idx_heads == 0u ||
      idx_head_dim == 0u || topk == 0u) {
    return stats;
  }

  const uint32_t q_tile_cap = compute_bounded_indexer_q_tile(t_all);
  const uint32_t q_tile_rows = std::min(q_tile_cap, num_q_tokens);
  const uint32_t num_kv_tiles = 1u + (t_all - 1u) / kIndexerKvTile;

  stats.q_tile_size = q_tile_cap;
  stats.kv_tile_size = kIndexerKvTile;
  stats.scratch_bytes = compute_indexer_tiled_scratch_bytes(q_tile_rows, t_all);
  stats.materialized_3d_scores = false;

  // Single reusable tile scratch buffer [q_tile_rows, t_all] (<= 32 MiB at 16K).
  std::vector<float> tile_scores(static_cast<size_t>(q_tile_rows) * t_all,
                                 -std::numeric_limits<float>::max());
  std::vector<uint32_t> order(t_all);

  for (uint32_t q_start = 0u; q_start < num_q_tokens; q_start += q_tile_cap) {
    const uint32_t q_len = std::min(q_tile_cap, num_q_tokens - q_start);
    const uint64_t max_q_pos_in_tile = static_cast<uint64_t>(q_offset) + q_start + q_len - 1u;

    // Every score in the causal prefix (or the full row if noncausal) is
    // overwritten below. Selection never reads the rest, including tile tails.

    for (uint32_t kv_tile = 0u; kv_tile < num_kv_tiles; ++kv_tile) {
      ++stats.total_tile_pairs;
      const uint32_t k_start = kv_tile * kIndexerKvTile;
      const uint32_t k_end = k_start + std::min(kIndexerKvTile, t_all - k_start);

      // Early causal tile-skip: entire KV tile lies strictly after max_q_pos_in_tile.
      if (causal && k_start > max_q_pos_in_tile) {
        const uint64_t remaining = static_cast<uint64_t>(num_kv_tiles - kv_tile);
        stats.skipped_causal_tile_pairs += remaining;
        stats.total_tile_pairs += (remaining - 1ULL);
        break;
      }

      ++stats.evaluated_tile_pairs;

      for (uint32_t q_local = 0u; q_local < q_len; ++q_local) {
        const uint32_t q_tok = q_start + q_local;
        const uint64_t q_pos = static_cast<uint64_t>(q_offset) + q_tok;
        if (causal && k_start > q_pos) {
          continue;
        }
        const uint32_t valid_k_end =
            causal ? static_cast<uint32_t>(std::min<uint64_t>(k_end, q_pos + 1u)) : k_end;
        const size_t q_tok_base =
            static_cast<size_t>(q_tok) * num_idx_heads * idx_head_dim;
        float* score_row = tile_scores.data() + static_cast<size_t>(q_local) * t_all;

        for (uint32_t k_pos = k_start; k_pos < valid_k_end; ++k_pos) {
          const float* k_ptr = k_idx + static_cast<size_t>(k_pos) * idx_head_dim;
          float total_score = 0.0f;

          for (uint32_t h = 0u; h < num_idx_heads; ++h) {
            const float* q_ptr =
                q_idx + q_tok_base + static_cast<size_t>(h) * idx_head_dim;
            float dot = 0.0f;
            for (uint32_t d = 0u; d < idx_head_dim; ++d) {
              dot = std::fma(q_ptr[d], k_ptr[d], dot);
            }
            if (use_relu) {
              dot = std::max(0.0f, dot);
            }
            const float w = (idx_head_weights == nullptr)
                                ? 1.0f
                                : (weights_per_token
                                       ? idx_head_weights[static_cast<size_t>(q_tok) *
                                                              num_idx_heads +
                                                          h]
                                       : idx_head_weights[h]);
            total_score = std::fma(w, dot, total_score);
          }
          score_row[k_pos] = total_score;
        }
      }
    }

    // Extract deterministic top-k per query in this tile.
    for (uint32_t q_local = 0u; q_local < q_len; ++q_local) {
      const uint32_t q_tok = q_start + q_local;
      const uint64_t q_pos = static_cast<uint64_t>(q_offset) + q_tok;
      const uint32_t avail = causal ? static_cast<uint32_t>(std::min<uint64_t>(t_all, q_pos + 1u)) : t_all;
      const uint32_t take = std::min(topk, avail);
      const float* score_row = tile_scores.data() + static_cast<size_t>(q_local) * t_all;

      for (uint32_t i = 0u; i < avail; ++i) {
        order[i] = i;
      }

      auto cmp = [score_row](uint32_t a, uint32_t b) {
        const float lhs = score_row[a], rhs = score_row[b];
        // Keep the comparator total even if a malformed input yields NaN.
        // Non-NaNs rank before NaNs; equal scores retain token-index order.
        if (std::isnan(lhs) != std::isnan(rhs)) return !std::isnan(lhs);
        if (lhs > rhs) return true;
        if (lhs < rhs) return false;
        return a < b;
      };

      if (take < avail) {
        std::nth_element(order.begin(),
                         order.begin() + static_cast<std::ptrdiff_t>(take),
                         order.begin() + static_cast<std::ptrdiff_t>(avail),
                         cmp);
      }
      std::sort(order.begin(),
                order.begin() + static_cast<std::ptrdiff_t>(take),
                cmp);

      int32_t* idx_dst = topk_indices_out + static_cast<size_t>(q_tok) * topk;
      float* sc_dst = (topk_scores_out != nullptr)
                          ? (topk_scores_out + static_cast<size_t>(q_tok) * topk)
                          : nullptr;
      for (uint32_t i = 0u; i < take; ++i) {
        idx_dst[i] = static_cast<int32_t>(order[i]);
        if (sc_dst != nullptr) {
          sc_dst[i] = score_row[order[i]];
        }
      }
      for (uint32_t i = take; i < topk; ++i) {
        idx_dst[i] = -1;
        if (sc_dst != nullptr) {
          sc_dst[i] = -std::numeric_limits<float>::max();
        }
      }
    }
  }

  return stats;
}

// Host implementation mirroring gdp_conv_silu_l2_strided_w32:
// Fused strided depthwise causal Conv1d (FP32, kernel=4) + SiLU + single-pass
// per-head L2-norm reading fused in_proj directly with zero qkv/gate slice copies.
inline void gdp_conv_silu_l2_strided_w32_host(
    const float* in_proj,        // [T, in_proj_stride]
    const float* conv_state_in,  // [conv_channels, 3] or nullptr
    const float* conv_weight,    // [conv_channels, 4]
    const float* conv_bias,      // [conv_channels] or nullptr
    float* q_out,                // [T, num_qk_heads, qk_dim]
    float* k_out,                // [T, num_qk_heads, qk_dim]
    float* v_out,                // [T, num_v_heads, v_dim]
    float* conv_state_out,       // [conv_channels, 3] or nullptr
    uint32_t num_tokens,
    uint32_t in_proj_stride,
    uint32_t q_offset,
    uint32_t k_offset,
    uint32_t v_offset,
    uint32_t num_qk_heads,
    uint32_t num_v_heads,
    uint32_t qk_dim,
    uint32_t v_dim,
    float l2_eps = kGdpDefaultL2Eps) {
  if (in_proj == nullptr || conv_weight == nullptr || q_out == nullptr ||
      k_out == nullptr || v_out == nullptr || num_tokens == 0u ||
      num_qk_heads == 0u || num_v_heads == 0u || qk_dim == 0u || v_dim == 0u) {
    return;
  }
  const uint64_t q_span_chk = static_cast<uint64_t>(num_qk_heads) * static_cast<uint64_t>(qk_dim);
  const uint64_t v_span_chk = static_cast<uint64_t>(num_v_heads) * static_cast<uint64_t>(v_dim);
  if (static_cast<uint64_t>(q_offset) + q_span_chk > static_cast<uint64_t>(in_proj_stride) ||
      static_cast<uint64_t>(k_offset) + q_span_chk > static_cast<uint64_t>(in_proj_stride) ||
      static_cast<uint64_t>(v_offset) + v_span_chk > static_cast<uint64_t>(in_proj_stride)) {
    return;
  }

  const uint32_t q_total = num_qk_heads * qk_dim;
  const uint32_t k_total = num_qk_heads * qk_dim;

  auto run_head_group = [&](uint32_t num_heads,
                            uint32_t hdim,
                            uint32_t proj_base_offset,
                            uint32_t conv_ch_offset,
                            float* dst,
                            bool apply_l2) {
    for (uint32_t tok = 0u; tok < num_tokens; ++tok) {
      for (uint32_t h = 0u; h < num_heads; ++h) {
        float* head_dst =
            dst + (static_cast<size_t>(tok) * num_heads + h) * hdim;
        float sum_sq = 0.0f;

        for (uint32_t d = 0u; d < hdim; ++d) {
          const uint32_t col = proj_base_offset + h * hdim + d;
          const uint32_t ch = conv_ch_offset + h * hdim + d;

          float taps[kGdpPrefillConvKernel];
          for (uint32_t k = 0u; k < kGdpPrefillConvKernel; ++k) {
            const int64_t src_t =
                static_cast<int64_t>(tok) -
                static_cast<int64_t>(kGdpPrefillConvKernel - 1u - k);
            if (src_t >= 0) {
              taps[k] = in_proj[static_cast<size_t>(src_t) * in_proj_stride + col];
            } else if (conv_state_in != nullptr) {
              const uint32_t st_idx = static_cast<uint32_t>(
                  static_cast<int64_t>(kGdpPrefillConvStateLen) + src_t);
              taps[k] = conv_state_in[static_cast<size_t>(ch) * kGdpPrefillConvStateLen +
                                      st_idx];
            } else {
              taps[k] = 0.0f;
            }
          }

          const float* w_ptr =
              conv_weight + static_cast<size_t>(ch) * kGdpPrefillConvKernel;
          float acc = (conv_bias != nullptr) ? conv_bias[ch] : 0.0f;
          for (uint32_t k = 0u; k < kGdpPrefillConvKernel; ++k) {
            acc = std::fma(taps[k], w_ptr[k], acc);
          }

          const float y = host_safe_silu(acc);
          head_dst[d] = y;
          if (apply_l2) {
            sum_sq = std::fma(y, y, sum_sq);
          }

          if (conv_state_out != nullptr && tok == (num_tokens - 1u)) {
            float* st_out =
                conv_state_out + static_cast<size_t>(ch) * kGdpPrefillConvStateLen;
            st_out[0] = taps[1];
            st_out[1] = taps[2];
            st_out[2] = taps[3];
          }
        }

        if (apply_l2) {
          const float safe_eps = (std::isfinite(l2_eps) && l2_eps > 0.0f) ? l2_eps : kGdpDefaultL2Eps;
          const float inv_norm = 1.0f / std::sqrt(sum_sq + safe_eps);
          for (uint32_t d = 0u; d < hdim; ++d) {
            head_dst[d] *= inv_norm;
          }
        }
      }
    }
  };

  run_head_group(num_qk_heads, qk_dim, q_offset, 0u, q_out, true);
  run_head_group(num_qk_heads, qk_dim, k_offset, q_total, k_out, true);
  run_head_group(num_v_heads, v_dim, v_offset, q_total + k_total, v_out, false);
}

} // namespace strata::nemochonk::hip_gfx1101
