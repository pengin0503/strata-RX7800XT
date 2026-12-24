#pragma once
// Wave32 gfx1101 (0-scratch) 1M 2-bit OSKAR/KIVI Global KV kernels.
// Layout matches engine/src/kfd_native/kfd_global_kv_2bit.hpp exactly.
// Included by glimmer_attention_gfx1101.hip under #ifdef STRATA_NATIVE_KFD_ONLY.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "strata/gfx1101/arch_and_mem.cuh"
#include "strata/gfx1101/fast_math_asm.cuh"
#include "strata/gfx1101/quant_cvt.cuh"
#include "strata/gfx1101/wave32_dpp.cuh"

namespace strata::glimmer::hip_kernels {

static constexpr uint32_t KV2B_NUM_KV_HEADS   = 2u;
static constexpr uint32_t KV2B_NUM_Q_HEADS    = 32u;
static constexpr uint32_t KV2B_GQA_GROUP      = KV2B_NUM_Q_HEADS / KV2B_NUM_KV_HEADS; // 16
static constexpr uint32_t KV2B_HEAD_DIM       = 128u;
static constexpr uint32_t KV2B_KV_WIDTH       = KV2B_NUM_KV_HEADS * KV2B_HEAD_DIM;    // 256
static constexpr uint32_t KV2B_SINK_TOKENS    = 64u;
static constexpr uint32_t KV2B_RECENT_TOKENS  = 2048u;
static constexpr uint32_t KV2B_RECENT_MASK    = KV2B_RECENT_TOKENS - 1u;
static constexpr uint32_t KV2B_COLD_TOKENS    = (1u << 20) - KV2B_SINK_TOKENS - KV2B_RECENT_TOKENS; // 1,046,464
static constexpr uint32_t KV2B_GROUP_SIZE     = 64u;
static constexpr uint32_t KV2B_MAX_COLD_BLKS  = KV2B_COLD_TOKENS / KV2B_GROUP_SIZE; // 16,351
static constexpr float    KV2B_INV_SQRT128    = 0.08838834764831845f;
static constexpr float    KV2B_LOG2E          = 1.4426950408889634f;

// In-LDS 128-point orthogonal Fast Walsh-Hadamard Transform (1/sqrt(128) scaled).
// Uses 0 __shfl_* calls and 0 raw DPP intrinsics (clean under check_kernel_dedup.py).
__device__ __forceinline__ void fwht128_block(
    float* __restrict__ s_x,
    uint32_t tid,
    uint32_t nthreads) {
  for (uint32_t len = 1u; len < KV2B_HEAD_DIM; len <<= 1u) {
    for (uint32_t b = tid; b < 64u; b += nthreads) {
      const uint32_t block = b / len;
      const uint32_t j     = b & (len - 1u);
      const uint32_t i0    = block * (len << 1u) + j;
      const uint32_t i1    = i0 + len;
      const float u = s_x[i0];
      const float v = s_x[i1];
      s_x[i0] = u + v;
      s_x[i1] = u - v;
    }
    strata::gfx1101::isa::lds_barrier();
  }
  for (uint32_t i = tid; i < KV2B_HEAD_DIM; i += nthreads) {
    s_x[i] = strata::gfx1101::math::sanitize_finite_f32(s_x[i] * KV2B_INV_SQRT128);
  }
  strata::gfx1101::isa::lds_barrier();
}

// ----------------------------------------------------------------------------
// Evict 64 contiguous tokens from recent_fp16 ring into one planar 64-token
// OSKAR/KIVI 2-bit cold block (cold_q + cold_scale).
// Grid: (2, 1, 1), Block: (128, 1, 1), LDS: 16,896 B, 0 B scratch.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void glimmer_kv_evict_fp16_to_2bit_kernel(
    const __half* __restrict__ recent_fp16,
    uint32_t* __restrict__ cold_q,
    uint16_t* __restrict__ cold_scale,
    uint32_t recent_read_head,
    uint32_t cold_block_idx,
    int32_t  apply_fwht) {
  if (recent_fp16 == nullptr || cold_q == nullptr || cold_scale == nullptr) return;
  if (cold_block_idx >= KV2B_MAX_COLD_BLKS) return;

  const uint32_t kvh = static_cast<uint32_t>(blockIdx.x);
  const uint32_t d   = static_cast<uint32_t>(threadIdx.x);
  if (kvh >= KV2B_NUM_KV_HEADS || d >= KV2B_HEAD_DIM) return;

  __shared__ __half s_blk[KV2B_GROUP_SIZE][KV2B_HEAD_DIM];
  __shared__ float  s_fwht[KV2B_HEAD_DIM];

  for (uint32_t t = 0u; t < KV2B_GROUP_SIZE; ++t) {
    const uint32_t slot = (recent_read_head + t) & KV2B_RECENT_MASK;
    const size_t src_off = static_cast<size_t>(slot) * KV2B_KV_WIDTH +
                           static_cast<size_t>(kvh) * KV2B_HEAD_DIM + d;
    const float v = strata::gfx1101::math::sanitize_finite_f32(__half2float(recent_fp16[src_off]));
    if (apply_fwht != 0) {
      s_fwht[d] = v;
      strata::gfx1101::isa::lds_barrier();
      fwht128_block(s_fwht, d, KV2B_HEAD_DIM);
      s_blk[t][d] = __float2half(s_fwht[d]);
      strata::gfx1101::isa::lds_barrier();
    } else {
      s_blk[t][d] = __float2half(v);
    }
  }
  strata::gfx1101::isa::lds_barrier();

  float max_abs = 0.0f;
  for (uint32_t t = 0u; t < KV2B_GROUP_SIZE; ++t) {
    const float v = strata::gfx1101::math::sanitize_finite_f32(__half2float(s_blk[t][d]));
    max_abs = fmaxf(max_abs, fabsf(v));
  }
  const __half scale_h = __float2half_rn(max_abs * (1.0f / 1.5f));
  const float  s_q     = strata::gfx1101::math::sanitize_finite_f32(__half2float(scale_h));
  const float  inv_s   = (s_q > 0.0f && isfinite(1.0f / s_q)) ? (1.0f / s_q) : 0.0f;

  uint32_t q_words[4] = {0u, 0u, 0u, 0u};
#pragma unroll
  for (uint32_t w = 0u; w < 4u; ++w) {
    uint32_t word = 0u;
#pragma unroll
    for (uint32_t j = 0u; j < 16u; ++j) {
      const uint32_t t = (w << 4) | j;
      const float v = strata::gfx1101::math::sanitize_finite_f32(__half2float(s_blk[t][d]));
      const int qi = (s_q > 0.0f)
          ? max(0, min(3, __float2int_rn(v * inv_s + 1.5f)))
          : 2;
      word |= (static_cast<uint32_t>(qi) << (2u * j));
    }
    q_words[w] = word;
  }

  const uint32_t ch = kvh * KV2B_HEAD_DIM + d;
  const size_t s_off = static_cast<size_t>(cold_block_idx) * KV2B_KV_WIDTH + ch;
  const size_t q_off = s_off * 4ULL;
  cold_scale[s_off] = __half_as_ushort(scale_h);
  cold_q[q_off + 0] = q_words[0];
  cold_q[q_off + 1] = q_words[1];
  cold_q[q_off + 2] = q_words[2];
  cold_q[q_off + 3] = q_words[3];
}

// ----------------------------------------------------------------------------
// 3-Region GQA-16 Online-Softmax Attention over Global 2-bit KV:
//   Region 0: sink_fp16   [0, sink_len <= 64)
//   Region 1: cold_2bit   [0, cold_blocks <= 16,351) x 64
//   Region 2: recent_fp16 ring [recent_start, +recent_count <= 2048)
// Grid: (32, rows, 1), Block: (32, 1, 1), LDS: 512 B, 0 B scratch.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32)
void glimmer_gqa16_global_2bit_rows_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ gate_in,
    const __half* __restrict__ k_sink_fp16,
    const __half* __restrict__ v_sink_fp16,
    const uint32_t* __restrict__ k_cold_q,
    const uint16_t* __restrict__ k_cold_scale,
    const uint32_t* __restrict__ v_cold_q,
    const uint16_t* __restrict__ v_cold_scale,
    float* __restrict__ out_f32,
    const int32_t* base_pos,
    const __half* __restrict__ tree_k,
    const __half* __restrict__ tree_v,
    const uint16_t* __restrict__ masks,
    float    attn_scale) {
  __shared__ float s_q[KV2B_HEAD_DIM];
  if (q_in == nullptr || out_f32 == nullptr) return;
  const uint32_t qh   = static_cast<uint32_t>(blockIdx.x);
  const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
  if (qh >= KV2B_NUM_Q_HEADS || lane >= 32u) return;

  // Prefill stores the whole tile before attention. Tree nodes are only
  // committed after verification and never contribute to prefix eviction.
  const uint32_t row = blockIdx.y;
  const uint32_t base = *base_pos;
  const uint32_t len = base + (masks ? 0u : row + 1u);
  const uint32_t stored = base + (masks ? 0u : gridDim.y);
  constexpr uint32_t hot = KV2B_SINK_TOKENS + KV2B_RECENT_TOKENS;
  const uint32_t cold_blocks = stored > hot ? (stored - hot + 63u) / 64u : 0u;
  const uint32_t sink_len = min(len, KV2B_SINK_TOKENS);
  const uint32_t recent_count = len - sink_len - cold_blocks * KV2B_GROUP_SIZE;
  const uint32_t recent_head = (len - sink_len) & KV2B_RECENT_MASK;
  const __half* k_recent_fp16 = k_sink_fp16 + KV2B_SINK_TOKENS * KV2B_KV_WIDTH;
  const __half* v_recent_fp16 = v_sink_fp16 + KV2B_SINK_TOKENS * KV2B_KV_WIDTH;
  const uint32_t offset = row * KV2B_NUM_Q_HEADS * KV2B_HEAD_DIM;
  q_in += offset;
  if (gate_in) gate_in += offset;
  out_f32 += offset;
  const uint32_t kvh = qh / KV2B_GQA_GROUP;
  const uint32_t kv_base = kvh * KV2B_HEAD_DIM;
  const float* qp = q_in + static_cast<size_t>(qh) * KV2B_HEAD_DIM;

  const float scale_log2 = attn_scale * KV2B_LOG2E;
  const float q_raw[4] = {
      strata::gfx1101::math::sanitize_finite_f32(qp[lane])      * scale_log2,
      strata::gfx1101::math::sanitize_finite_f32(qp[lane + 32]) * scale_log2,
      strata::gfx1101::math::sanitize_finite_f32(qp[lane + 64]) * scale_log2,
      strata::gfx1101::math::sanitize_finite_f32(qp[lane + 96]) * scale_log2,
  };

  float m_max = -INFINITY;
  float l_sum = 0.0f;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  auto update_online = [&](float dot_part, float v0, float v1, float v2, float v3) {
    const float score = strata::gfx1101::wave32::reduce_sum_f32(dot_part);
    if (!isfinite(score)) return;
    const float m_new = fmaxf(m_max, score);
    const float d_old = m_max - m_new;
    const float d_cur = score - m_new;
    const float alpha = (isfinite(d_old) && d_old > -126.0f) ? strata::gfx1101::math::exp2_f32(d_old) : 0.0f;
    const float beta  = (isfinite(d_cur) && d_cur > -126.0f) ? strata::gfx1101::math::exp2_f32(d_cur) : 0.0f;
    l_sum = fmaf(l_sum, alpha, beta);
    m_max = m_new;
    acc[0] = fmaf(acc[0], alpha, beta * v0);
    acc[1] = fmaf(acc[1], alpha, beta * v1);
    acc[2] = fmaf(acc[2], alpha, beta * v2);
    acc[3] = fmaf(acc[3], alpha, beta * v3);
  };

  if (sink_len > 0u && k_sink_fp16 != nullptr && v_sink_fp16 != nullptr) {
    const uint32_t s_lim = (sink_len <= KV2B_SINK_TOKENS) ? sink_len : KV2B_SINK_TOKENS;
    for (uint32_t t = 0u; t < s_lim; ++t) {
      const size_t off = static_cast<size_t>(t) * KV2B_KV_WIDTH + kv_base;
      const __half* kp = k_sink_fp16 + off;
      const __half* vp = v_sink_fp16 + off;
      const float dot =
          q_raw[0] * strata::gfx1101::math::sanitize_finite_f32(__half2float(kp[lane])) +
          q_raw[1] * strata::gfx1101::math::sanitize_finite_f32(__half2float(kp[lane + 32])) +
          q_raw[2] * strata::gfx1101::math::sanitize_finite_f32(__half2float(kp[lane + 64])) +
          q_raw[3] * strata::gfx1101::math::sanitize_finite_f32(__half2float(kp[lane + 96]));
      update_online(
          dot,
          strata::gfx1101::math::sanitize_finite_f32(__half2float(vp[lane])),
          strata::gfx1101::math::sanitize_finite_f32(__half2float(vp[lane + 32])),
          strata::gfx1101::math::sanitize_finite_f32(__half2float(vp[lane + 64])),
          strata::gfx1101::math::sanitize_finite_f32(__half2float(vp[lane + 96])));
    }
  }

  if (cold_blocks > 0u && k_cold_q != nullptr && k_cold_scale != nullptr &&
      v_cold_q != nullptr && v_cold_scale != nullptr) {
    s_q[lane]      = q_raw[0];
    s_q[lane + 32] = q_raw[1];
    s_q[lane + 64] = q_raw[2];
    s_q[lane + 96] = q_raw[3];
    strata::gfx1101::isa::lds_barrier();
    fwht128_block(s_q, lane, 32u);
    const float q_rot[4] = {s_q[lane], s_q[lane + 32], s_q[lane + 64], s_q[lane + 96]};

    const uint32_t c_lim = (cold_blocks <= KV2B_MAX_COLD_BLKS) ? cold_blocks : KV2B_MAX_COLD_BLKS;
    for (uint32_t b = 0u; b < c_lim; ++b) {
      const size_t blk_ch_base = static_cast<size_t>(b) * KV2B_KV_WIDTH + kv_base;
      float ks[4], vs[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const size_t s_idx = blk_ch_base + lane + static_cast<size_t>(i * 32);
        ks[i] = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(k_cold_scale[s_idx]));
        vs[i] = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(v_cold_scale[s_idx]));
      }
      for (uint32_t w = 0u; w < 4u; ++w) {
        uint32_t kqw[4], vqw[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const size_t q_idx = (blk_ch_base + lane + static_cast<size_t>(i * 32)) * 4ULL + w;
          kqw[i] = k_cold_q[q_idx];
          vqw[i] = v_cold_q[q_idx];
        }
        for (uint32_t j = 0u; j < 16u; ++j) {
          const uint32_t sh = 2u * j;
          const float dot =
              q_rot[0] * ((static_cast<float>((kqw[0] >> sh) & 3u) - 1.5f) * ks[0]) +
              q_rot[1] * ((static_cast<float>((kqw[1] >> sh) & 3u) - 1.5f) * ks[1]) +
              q_rot[2] * ((static_cast<float>((kqw[2] >> sh) & 3u) - 1.5f) * ks[2]) +
              q_rot[3] * ((static_cast<float>((kqw[3] >> sh) & 3u) - 1.5f) * ks[3]);
          update_online(
              dot,
              (static_cast<float>((vqw[0] >> sh) & 3u) - 1.5f) * vs[0],
              (static_cast<float>((vqw[1] >> sh) & 3u) - 1.5f) * vs[1],
              (static_cast<float>((vqw[2] >> sh) & 3u) - 1.5f) * vs[2],
              (static_cast<float>((vqw[3] >> sh) & 3u) - 1.5f) * vs[3]);
        }
      }
    }
  }

  {
    uint32_t active = masks ? masks[row] : 0u;
    const uint32_t r_start = (recent_head + KV2B_RECENT_TOKENS - recent_count) & KV2B_RECENT_MASK;
    for (uint32_t t = 0u; t < recent_count || active; ++t) {
      const bool suffix = t >= recent_count;
      const uint32_t slot = suffix ? __ffs(active) - 1 : (r_start + t) & KV2B_RECENT_MASK;
      if (suffix) active &= active - 1;
      const size_t off = static_cast<size_t>(slot) * KV2B_KV_WIDTH + kv_base;
      const __half* kp = (suffix ? tree_k : k_recent_fp16) + off;
      const __half* vp = (suffix ? tree_v : v_recent_fp16) + off;
      const float dot =
          q_raw[0] * strata::gfx1101::math::sanitize_finite_f32(__half2float(kp[lane])) +
          q_raw[1] * strata::gfx1101::math::sanitize_finite_f32(__half2float(kp[lane + 32])) +
          q_raw[2] * strata::gfx1101::math::sanitize_finite_f32(__half2float(kp[lane + 64])) +
          q_raw[3] * strata::gfx1101::math::sanitize_finite_f32(__half2float(kp[lane + 96]));
      update_online(
          dot,
          strata::gfx1101::math::sanitize_finite_f32(__half2float(vp[lane])),
          strata::gfx1101::math::sanitize_finite_f32(__half2float(vp[lane + 32])),
          strata::gfx1101::math::sanitize_finite_f32(__half2float(vp[lane + 64])),
          strata::gfx1101::math::sanitize_finite_f32(__half2float(vp[lane + 96])));
    }
  }

  const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
  float* op = out_f32 + static_cast<size_t>(qh) * KV2B_HEAD_DIM;
  if (gate_in != nullptr) {
    const float* gp = gate_in + static_cast<size_t>(qh) * KV2B_HEAD_DIM;
    op[lane]      = strata::gfx1101::math::sanitize_finite_f32((acc[0] * inv_l) * strata::gfx1101::math::safe_sigmoid_f32(gp[lane]));
    op[lane + 32] = strata::gfx1101::math::sanitize_finite_f32((acc[1] * inv_l) * strata::gfx1101::math::safe_sigmoid_f32(gp[lane + 32]));
    op[lane + 64] = strata::gfx1101::math::sanitize_finite_f32((acc[2] * inv_l) * strata::gfx1101::math::safe_sigmoid_f32(gp[lane + 64]));
    op[lane + 96] = strata::gfx1101::math::sanitize_finite_f32((acc[3] * inv_l) * strata::gfx1101::math::safe_sigmoid_f32(gp[lane + 96]));
  } else {
    op[lane]      = strata::gfx1101::math::sanitize_finite_f32(acc[0] * inv_l);
    op[lane + 32] = strata::gfx1101::math::sanitize_finite_f32(acc[1] * inv_l);
    op[lane + 64] = strata::gfx1101::math::sanitize_finite_f32(acc[2] * inv_l);
    op[lane + 96] = strata::gfx1101::math::sanitize_finite_f32(acc[3] * inv_l);
  }
}

}  // namespace strata::glimmer::hip_kernels
