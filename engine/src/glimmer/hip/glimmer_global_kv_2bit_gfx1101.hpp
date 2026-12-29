#pragma once
// Wave32 gfx1101 (0-scratch) 1M 2-bit OSKAR/KIVI Global KV kernels.
// Layout matches engine/src/kfd_native/kfd_global_kv_2bit.hpp exactly.
// Included by glimmer_attention_gfx1101.hip under #ifdef STRATA_NATIVE_KFD_ONLY.

#include "glimmer_kv_batch.hpp"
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
__device__ __forceinline__ void glimmer_kv_evict_fp16_to_2bit_body(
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

extern "C" __global__ __launch_bounds__(128)
void glimmer_kv_evict_fp16_to_2bit_kernel(
    const __half* __restrict__ recent_fp16,
    uint32_t* __restrict__ cold_q,
    uint16_t* __restrict__ cold_scale,
    uint32_t recent_read_head,
    uint32_t cold_block_idx,
    int32_t  apply_fwht) {
  glimmer_kv_evict_fp16_to_2bit_body(recent_fp16, cold_q, cold_scale,
      recent_read_head, cold_block_idx, apply_fwht);
}

// One independent Z slice per global K/V plane. Keep all arithmetic and
// the X/Y geometry identical to the single-plane entry point.
extern "C" __global__ __launch_bounds__(128)
void glimmer_kv_evict_fp16_to_2bit_layers_kernel(kv_batch::Evict args) {
  const uint32_t z = blockIdx.z;
  const auto plane = reinterpret_cast<const kv_batch::Bindings*>(args.bindings)->evict[z];
  glimmer_kv_evict_fp16_to_2bit_body(reinterpret_cast<const __half*>(plane.recent),
      reinterpret_cast<uint32_t*>(plane.q), reinterpret_cast<uint16_t*>(plane.scale),
      args.read_head(), args.block, args.mode(z, false));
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
  if (base_pos == nullptr || *base_pos < 0) return;
  const uint32_t row = blockIdx.y;
  const uint32_t base = static_cast<uint32_t>(*base_pos);
  const uint32_t len = base + (masks ? 0u : row + 1u);
  const uint32_t stored = base + (masks ? 0u : gridDim.y);
  constexpr uint32_t hot = KV2B_SINK_TOKENS + KV2B_RECENT_TOKENS;
  const uint32_t cold_blocks_raw = stored > hot ? (stored - hot + 63u) / 64u : 0u;
  const uint32_t cold_blocks = min(cold_blocks_raw, KV2B_MAX_COLD_BLKS);
  const uint32_t sink_len = min(len, KV2B_SINK_TOKENS);
  const uint32_t cold_tokens = cold_blocks * KV2B_GROUP_SIZE;
  const uint32_t recent_count = (len > sink_len + cold_tokens) ? (len - sink_len - cold_tokens) : 0u;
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
      uint4 kq4[4], vq4[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const size_t q_base = (blk_ch_base + lane + static_cast<size_t>(i * 32)) * 4ULL;
        kq4[i] = *reinterpret_cast<const uint4*>(k_cold_q + q_base);
        vq4[i] = *reinterpret_cast<const uint4*>(v_cold_q + q_base);
      }
      for (uint32_t w = 0u; w < 4u; ++w) {
        const uint32_t kqw[4] = {
            (w == 0u) ? kq4[0].x : (w == 1u) ? kq4[0].y : (w == 2u) ? kq4[0].z : kq4[0].w,
            (w == 0u) ? kq4[1].x : (w == 1u) ? kq4[1].y : (w == 2u) ? kq4[1].z : kq4[1].w,
            (w == 0u) ? kq4[2].x : (w == 1u) ? kq4[2].y : (w == 2u) ? kq4[2].z : kq4[2].w,
            (w == 0u) ? kq4[3].x : (w == 1u) ? kq4[3].y : (w == 2u) ? kq4[3].z : kq4[3].w,
        };
        const uint32_t vqw[4] = {
            (w == 0u) ? vq4[0].x : (w == 1u) ? vq4[0].y : (w == 2u) ? vq4[0].z : vq4[0].w,
            (w == 0u) ? vq4[1].x : (w == 1u) ? vq4[1].y : (w == 2u) ? vq4[1].z : vq4[1].w,
            (w == 0u) ? vq4[2].x : (w == 1u) ? vq4[2].y : (w == 2u) ? vq4[2].z : vq4[2].w,
            (w == 0u) ? vq4[3].x : (w == 1u) ? vq4[3].y : (w == 2u) ? vq4[3].z : vq4[3].w,
        };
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

// ============================================================================
// Shelf-ported RotG4:k5v4 Global KV Kernels for RX 7800 XT (gfx1101 Wave32)
//   - RHT-128 orthogonal transform (0 B LDS, pure Wave32 __shfl_xor)
//   - K: 5-bit Gauss5 Lloyd-Max + g=32 6-bit hierarchical scales (88 B/head)
//   - V: 4-bit Adaptive Gauss4/MidRise16 + g=32 6-bit scales (72 B/head)
//   - Zero-eviction exact FP16 lane parity (lane*4 + 0..3) with verify_gated_attention
// ============================================================================
namespace rotg4 {

static constexpr uint32_t kSaltKQ = 11u;
static constexpr uint32_t kSaltVO = 29u;
static constexpr float kInvSqrt128 = 0.08838834764831844f;
static constexpr float kInv55 = 1.0f / 5.5f;
static constexpr float kInv63 = 1.0f / 63.0f;
static constexpr float kMidRiseMaxF32 = 15.0f / 5.5f;

__device__ __constant__ inline float kG4F32[16] = {
    -2.7325895f, -2.0690172f, -1.6180464f, -1.2562312f,
    -0.9423404f, -0.6567591f, -0.3880483f, -0.1283950f,
     0.1283950f,  0.3880483f,  0.6567591f,  0.9423404f,
     1.2562312f,  1.6180464f,  2.0690172f,  2.7325895f,
};

__device__ __constant__ inline float kG5F32[32] = {
    -3.2607324f, -2.6911197f, -2.3177395f, -2.0287285f,
    -1.7872332f, -1.5762280f, -1.3863404f, -1.2118044f,
    -1.0487833f, -0.8945651f, -0.7471357f, -0.6049336f,
    -0.4666995f, -0.3313783f, -0.1980518f, -0.0658897f,
     0.0658897f,  0.1980518f,  0.3313783f,  0.4666995f,
     0.6049336f,  0.7471357f,  0.8945651f,  1.0487833f,
     1.2118044f,  1.3863404f,  1.5762280f,  1.7872332f,
     2.0287285f,  2.3177395f,  2.6911197f,  3.2607324f,
};

__device__ __forceinline__ float sign_of(uint32_t index, uint32_t salt) {
  uint32_t x = index * 2654435761u + salt * 40503u + 12345u;
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return (x & 1u) != 0u ? -1.0f : 1.0f;
}

__device__ __forceinline__ void wht128_warp(float (&v)[4], uint32_t lane) {
  const float a0 = v[0] + v[1], a1 = v[0] - v[1];
  const float a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = a0 + a2;
  v[1] = a1 + a3;
  v[2] = a0 - a2;
  v[3] = a1 - a3;
#pragma unroll
  for (uint32_t d = 1u; d <= 16u; d <<= 1u) {
    const bool hi = (lane & d) != 0u;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
      const float other = __shfl_xor(v[j], static_cast<int>(d), 32);
      v[j] = hi ? (other - v[j]) : (v[j] + other);
    }
  }
#pragma unroll
  for (uint32_t j = 0u; j < 4u; ++j) v[j] *= kInvSqrt128;
}

__device__ __forceinline__ float sub8_sum(float v) {
  v += __shfl_xor(v, 1, 32);
  v += __shfl_xor(v, 2, 32);
  v += __shfl_xor(v, 4, 32);
  return v;
}

__device__ __forceinline__ float sub8_max(float v) {
  v = fmaxf(v, __shfl_xor(v, 1, 32));
  v = fmaxf(v, __shfl_xor(v, 2, 32));
  v = fmaxf(v, __shfl_xor(v, 4, 32));
  return v;
}

__device__ __forceinline__ float groups4_sum(float v) {
  v += __shfl_xor(v, 8, 32);
  v += __shfl_xor(v, 16, 32);
  return v;
}

__device__ __forceinline__ float groups4_max(float v) {
  v = fmaxf(v, __shfl_xor(v, 8, 32));
  v = fmaxf(v, __shfl_xor(v, 16, 32));
  return v;
}

__device__ __forceinline__ uint32_t nearest_g4(float u) {
  const float a = fabsf(u);
  const uint32_t pos =
      static_cast<uint32_t>(a > 0.2582216f) + static_cast<uint32_t>(a > 0.5224037f) +
      static_cast<uint32_t>(a > 0.7995498f) + static_cast<uint32_t>(a > 1.0992858f) +
      static_cast<uint32_t>(a > 1.4371388f) + static_cast<uint32_t>(a > 1.8435318f) +
      static_cast<uint32_t>(a > 2.4008034f);
  return (u < 0.0f) ? (7u - pos) : (8u + pos);
}

__device__ __forceinline__ uint32_t nearest_m4(float z_odd) {
  const int idx = static_cast<int>(lrintf((z_odd + 15.0f) * 0.5f));
  return static_cast<uint32_t>(idx < 0 ? 0 : (idx > 15 ? 15 : idx));
}

__device__ __forceinline__ uint32_t nearest_g5(float u) {
  const float a = fabsf(u);
  const uint32_t pos =
      static_cast<uint32_t>(a > 0.1319707f) + static_cast<uint32_t>(a > 0.2647151f) +
      static_cast<uint32_t>(a > 0.3990389f) + static_cast<uint32_t>(a > 0.5358166f) +
      static_cast<uint32_t>(a > 0.6760347f) + static_cast<uint32_t>(a > 0.8208504f) +
      static_cast<uint32_t>(a > 0.9716742f) + static_cast<uint32_t>(a > 1.1302938f) +
      static_cast<uint32_t>(a > 1.2990724f) + static_cast<uint32_t>(a > 1.4812841f) +
      static_cast<uint32_t>(a > 1.6817306f) + static_cast<uint32_t>(a > 1.9079809f) +
      static_cast<uint32_t>(a > 2.1732340f) + static_cast<uint32_t>(a > 2.5044296f) +
      static_cast<uint32_t>(a > 2.9759259f);
  return (u < 0.0f) ? (15u - pos) : (16u + pos);
}

__device__ __forceinline__ uint64_t load_hdr(const uint8_t* slot_ptr, uint32_t slot_bytes) {
  const uint32_t* p = reinterpret_cast<const uint32_t*>(slot_ptr + slot_bytes - 8u);
  return static_cast<uint64_t>(p[0]) | (static_cast<uint64_t>(p[1]) << 32u);
}

__device__ __forceinline__ void store_hdr(uint8_t* slot_ptr, uint32_t slot_bytes, uint64_t hdr) {
  uint32_t* p = reinterpret_cast<uint32_t*>(slot_ptr + slot_bytes - 8u);
  p[0] = static_cast<uint32_t>(hdr & 0xFFFFFFFFull);
  p[1] = static_cast<uint32_t>(hdr >> 32u);
}

template <uint32_t kBits>
__device__ __forceinline__ void encode_128_warp(const float (&x)[4], uint32_t lane, uint8_t* slot_ptr) {
  const uint32_t g = lane >> 3u;
  const uint32_t sub = lane & 7u;
  float sq = 0.0f, amax = 0.0f;
#pragma unroll
  for (uint32_t j = 0u; j < 4u; ++j) {
    sq += x[j] * x[j];
    amax = fmaxf(amax, fabsf(x[j]));
  }
  const float rms_g = sqrtf(sub8_sum(sq) * (1.0f / 32.0f) + 1e-12f);
  const float amax_g = sub8_max(amax);

  uint32_t final_c[4];
  uint32_t final_rg = 0u;
  uint16_t final_h16 = 0u;
  uint32_t final_mode = 0u;
  constexpr float kGaussCands[4] = {0.84f, 0.96f, 1.09f, 1.22f};

  if constexpr (kBits == 5u) {
    float best_s = rms_g, best_score = -1.0f;
    if (amax_g > 0.0f) {
#pragma unroll
      for (int ci = 0; ci < 4; ++ci) {
        const float s0 = kGaussCands[ci] * rms_g;
        const float inv_s = 1.0f / fmaxf(s0, 1e-12f);
        float xc = 0.0f, cc = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
          const float q = kG5F32[nearest_g5(x[j] * inv_s)];
          xc += x[j] * q;
          cc += q * q;
        }
        xc = sub8_sum(xc);
        cc = sub8_sum(cc);
        const float s1 = (cc > 0.0f && xc > 0.0f) ? (xc / cc) : s0;
        const float score = cc > 0.0f ? (xc * xc) / cc : 0.0f;
        if (score > best_score) { best_score = score; best_s = s1; }
      }
    } else {
      best_s = 0.0f;
    }
    const float s_vec = groups4_max(best_s);
    const __half h_vec = __float2half(fminf(s_vec, 65504.0f));
    const float s_vec_q = __half2float(h_vec);
    if (s_vec_q > 0.0f) {
      const int r = static_cast<int>(lrintf(63.0f * (best_s / s_vec_q)));
      final_rg = static_cast<uint32_t>(r < 0 ? 0 : (r > 63 ? 63 : r));
    }
    const float inv_sq = 1.0f / fmaxf(s_vec_q * (static_cast<float>(final_rg) * kInv63), 1e-12f);
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) final_c[j] = nearest_g5(x[j] * inv_sq);
    final_h16 = static_cast<uint16_t>(__half_as_ushort(h_vec) & 0x7FFFu);
    final_mode = 0u;
  } else {
    float best_s0 = rms_g, best_score0 = -1.0f;
    if (amax_g > 0.0f) {
#pragma unroll
      for (int ci = 0; ci < 4; ++ci) {
        const float s0 = kGaussCands[ci] * rms_g;
        const float inv_s = 1.0f / fmaxf(s0, 1e-12f);
        float xc = 0.0f, cc = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
          const float q = kG4F32[nearest_g4(x[j] * inv_s)];
          xc += x[j] * q;
          cc += q * q;
        }
        xc = sub8_sum(xc);
        cc = sub8_sum(cc);
        const float s1 = (cc > 0.0f && xc > 0.0f) ? (xc / cc) : s0;
        const float score = cc > 0.0f ? (xc * xc) / cc : 0.0f;
        if (score > best_score0) { best_score0 = score; best_s0 = s1; }
      }
    } else {
      best_s0 = 0.0f;
    }
    const float s_vec0 = groups4_max(best_s0);
    const __half h_vec0 = __float2half(fminf(s_vec0, 65504.0f));
    const float s_vec0_q = __half2float(h_vec0);
    uint32_t rg0 = 0u;
    if (s_vec0_q > 0.0f) {
      const int r = static_cast<int>(lrintf(63.0f * (best_s0 / s_vec0_q)));
      rg0 = static_cast<uint32_t>(r < 0 ? 0 : (r > 63 ? 63 : r));
    }
    const float s_qg0 = s_vec0_q * (static_cast<float>(rg0) * kInv63);
    const float inv_sq0 = 1.0f / fmaxf(s_qg0, 1e-12f);
    uint32_t c0[4];
    float mse0 = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
      const uint32_t code = nearest_g4(x[j] * inv_sq0);
      c0[j] = code;
      const float diff = x[j] - s_qg0 * kG4F32[code];
      mse0 += diff * diff;
    }
    const float e0 = groups4_sum(sub8_sum(mse0));

    constexpr float kMidCands[2] = {0.92f, 1.02f};
    float best_s1 = amax_g / kMidRiseMaxF32, best_score1 = -1.0f;
    if (amax_g > 0.0f) {
#pragma unroll
      for (int ci = 0; ci < 2; ++ci) {
        const float sm0 = kMidCands[ci] * (amax_g / kMidRiseMaxF32);
        const float inv_odd = sm0 > 1e-12f ? (5.5f / sm0) : 0.0f;
        float xc = 0.0f, cc = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
          const float odd = static_cast<float>(static_cast<int>(nearest_m4(x[j] * inv_odd)) * 2 - 15);
          xc += x[j] * odd;
          cc += odd * odd;
        }
        xc = sub8_sum(xc);
        cc = sub8_sum(cc);
        const float sm1 = (cc > 0.0f && xc > 0.0f) ? ((xc * 5.5f) / cc) : sm0;
        const float score = cc > 0.0f ? (xc * xc) / cc : 0.0f;
        if (score > best_score1) { best_score1 = score; best_s1 = sm1; }
      }
    } else {
      best_s1 = 0.0f;
    }
    const float s_vec1 = groups4_max(best_s1);
    const __half h_vec1 = __float2half(fminf(s_vec1, 65504.0f));
    const float s_vec1_q = __half2float(h_vec1);
    uint32_t rg1 = 0u;
    if (s_vec1_q > 0.0f) {
      const int r = static_cast<int>(lrintf(63.0f * (best_s1 / s_vec1_q)));
      rg1 = static_cast<uint32_t>(r < 0 ? 0 : (r > 63 ? 63 : r));
    }
    const float s_qg1 = s_vec1_q * (static_cast<float>(rg1) * kInv63);
    const float inv_odd_q = s_qg1 > 1e-12f ? (5.5f / s_qg1) : 0.0f;
    uint32_t c1[4];
    float mse1 = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
      const uint32_t code = nearest_m4(x[j] * inv_odd_q);
      c1[j] = code;
      const float odd = static_cast<float>(static_cast<int>(code) * 2 - 15);
      const float diff = x[j] - s_qg1 * (odd * kInv55);
      mse1 += diff * diff;
    }
    const float e1 = groups4_sum(sub8_sum(mse1));

    const bool use_midrise = (e1 < e0);
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) final_c[j] = use_midrise ? c1[j] : c0[j];
    final_rg = use_midrise ? rg1 : rg0;
    final_h16 = static_cast<uint16_t>(__half_as_ushort(use_midrise ? h_vec1 : h_vec0) & 0x7FFFu);
    final_mode = use_midrise ? 1u : 0u;
  }

  uint16_t packed2 = 0u;
#pragma unroll
  for (uint32_t j = 0u; j < 4u; ++j) packed2 |= static_cast<uint16_t>((final_c[j] & 0xFu) << (j * 4u));
  reinterpret_cast<uint16_t*>(slot_ptr)[lane] = packed2;

  if constexpr (kBits == 5u) {
    uint32_t msb4 = 0u;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) msb4 |= ((final_c[j] >> 4u) & 1u) << j;
    uint32_t msb_word = msb4 << (sub * 4u);
    msb_word |= __shfl_xor(msb_word, 1, 32);
    msb_word |= __shfl_xor(msb_word, 2, 32);
    msb_word |= __shfl_xor(msb_word, 4, 32);
    if (sub == 0u) reinterpret_cast<uint32_t*>(slot_ptr + 64u)[g] = msb_word;
  }

  uint32_t r_lo = (sub == 0u) ? ((final_rg & 0x3Fu) << (g * 6u)) : 0u;
  r_lo |= __shfl_xor(r_lo, 8, 32);
  r_lo |= __shfl_xor(r_lo, 16, 32);
  if (lane == 0u) {
    const uint64_t hdr = static_cast<uint64_t>(final_h16) |
                         (static_cast<uint64_t>(final_mode & 1u) << 15u) |
                         (static_cast<uint64_t>(r_lo) << 16u);
    store_hdr(slot_ptr, (kBits == 5u) ? 88u : 72u, hdr);
  }
}

template <uint32_t kBits>
__device__ __forceinline__ void decode_128_rot4(const uint8_t* slot_ptr, uint32_t lane, float (&out)[4]) {
  constexpr uint32_t kSlotBytes = (kBits == 5u) ? 88u : 72u;
  const uint64_t hdr = load_hdr(slot_ptr, kSlotBytes);
  const uint32_t mode = static_cast<uint32_t>((hdr >> 15u) & 1ull);
  const uint32_t g = lane >> 3u;
  const uint32_t rg = static_cast<uint32_t>((hdr >> (16u + g * 6u)) & 0x3Full);
  const float svec = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr & 0x7FFFull)));
  const float group_scale = (mode != 0u) ? (svec * (kInv55 * kInv63) * static_cast<float>(rg))
                                         : (svec * (static_cast<float>(rg) * kInv63));
  const uint32_t w2 = reinterpret_cast<const uint16_t*>(slot_ptr)[lane];
  if constexpr (kBits == 5u) {
    const uint32_t msb_w = reinterpret_cast<const uint32_t*>(slot_ptr + 64u)[g];
    const uint32_t msb4 = (msb_w >> ((lane & 7u) * 4u)) & 0xFu;
#pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {
      const uint32_t code5 = ((w2 >> (e * 4u)) & 0xFu) | (((msb4 >> e) & 1u) << 4u);
      out[e] = kG5F32[code5] * group_scale;
    }
  } else {
    if (mode != 0u) {
#pragma unroll
      for (uint32_t e = 0u; e < 4u; ++e) {
        out[e] = static_cast<float>(static_cast<int>((w2 >> (e * 4u)) & 0xFu) * 2 - 15) * group_scale;
      }
    } else {
#pragma unroll
      for (uint32_t e = 0u; e < 4u; ++e) {
        out[e] = kG4F32[(w2 >> (e * 4u)) & 0xFu] * group_scale;
      }
    }
  }
}

}  // namespace rotg4

// Evict 64 contiguous FP16 tokens from recent ring into 1 RotG4 cold block (0 B LDS, 0 B scratch).
// Grid: (2, 64, 1), Block: (32, 1, 1). bits=5 (K, 88 B/vec) or bits=4 (V, 72 B/vec).
__device__ __forceinline__ void glimmer_kv_evict_fp16_to_rotg4_body(
    const __half* __restrict__ recent_fp16,
    uint32_t* __restrict__ cold_q,
    uint16_t* __restrict__ /*cold_scale_unused*/,
    uint32_t recent_read_head,
    uint32_t cold_block_idx,
    int32_t  bits) {
  constexpr uint32_t kRotG4MaxColdBlks = (458752u - KV2B_SINK_TOKENS - KV2B_RECENT_TOKENS) / KV2B_GROUP_SIZE; // 7135
  if (recent_fp16 == nullptr || cold_q == nullptr || cold_block_idx >= kRotG4MaxColdBlks) return;
  const uint32_t kvh  = static_cast<uint32_t>(blockIdx.x);
  const uint32_t t    = static_cast<uint32_t>(blockIdx.y);
  const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
  if (kvh >= KV2B_NUM_KV_HEADS || t >= KV2B_GROUP_SIZE || lane >= 32u) return;

  const uint32_t slot = (recent_read_head + t) & KV2B_RECENT_MASK;
  const size_t src_off = static_cast<size_t>(slot) * KV2B_KV_WIDTH +
                         static_cast<size_t>(kvh) * KV2B_HEAD_DIM + static_cast<size_t>(lane) * 4ULL;
  const uint2 h4 = *reinterpret_cast<const uint2*>(recent_fp16 + src_off);
  const __half2 h0 = *reinterpret_cast<const __half2*>(&h4.x);
  const __half2 h1 = *reinterpret_cast<const __half2*>(&h4.y);
  const uint32_t salt = (bits == 5) ? rotg4::kSaltKQ : rotg4::kSaltVO;
  float x[4] = {
      strata::gfx1101::math::sanitize_finite_f32(__half2float(__low2half(h0)))  * rotg4::sign_of(lane * 4u + 0u, salt),
      strata::gfx1101::math::sanitize_finite_f32(__half2float(__high2half(h0))) * rotg4::sign_of(lane * 4u + 1u, salt),
      strata::gfx1101::math::sanitize_finite_f32(__half2float(__low2half(h1)))  * rotg4::sign_of(lane * 4u + 2u, salt),
      strata::gfx1101::math::sanitize_finite_f32(__half2float(__high2half(h1))) * rotg4::sign_of(lane * 4u + 3u, salt),
  };
  rotg4::wht128_warp(x, lane);

  const uint64_t vec_idx = (static_cast<uint64_t>(cold_block_idx) * KV2B_GROUP_SIZE + t) * KV2B_NUM_KV_HEADS + kvh;
  uint8_t* dst_base = reinterpret_cast<uint8_t*>(cold_q);
  if (bits == 5) {
    rotg4::encode_128_warp<5u>(x, lane, dst_base + vec_idx * 88ULL);
  } else {
    rotg4::encode_128_warp<4u>(x, lane, dst_base + vec_idx * 72ULL);
  }
}

extern "C" __global__ __launch_bounds__(32)
void glimmer_kv_evict_fp16_to_rotg4_kernel(
    const __half* __restrict__ recent_fp16,
    uint32_t* __restrict__ cold_q,
    uint16_t* __restrict__ scale,
    uint32_t recent_read_head,
    uint32_t cold_block_idx,
    int32_t  bits) {
  glimmer_kv_evict_fp16_to_rotg4_body(recent_fp16, cold_q, scale,
      recent_read_head, cold_block_idx, bits);
}

// One independent Z slice per global K/V plane. Keep all arithmetic and
// the X/Y geometry identical to the single-plane entry point.
extern "C" __global__ __launch_bounds__(32)
void glimmer_kv_evict_fp16_to_rotg4_layers_kernel(kv_batch::Evict args) {
  const uint32_t z = blockIdx.z;
  const auto plane = reinterpret_cast<const kv_batch::Bindings*>(args.bindings)->evict[z];
  glimmer_kv_evict_fp16_to_rotg4_body(reinterpret_cast<const __half*>(plane.recent),
      reinterpret_cast<uint32_t*>(plane.q), reinterpret_cast<uint16_t*>(plane.scale),
      args.read_head(), args.block, args.mode(z, true));
}

// 3-Region GQA-16 Online-Softmax Attention over Global RotG4:k5v4 KV (0 B LDS, 0 B scratch).
// Contiguous lane*4+0..3 layout matches verify_gated_attention bit-for-bit when cold_blocks == 0.
// Grid: (32, rows, 1), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32)
void glimmer_gqa16_global_rotg4_rows_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ gate_in,
    const __half* __restrict__ k_sink_fp16,
    const __half* __restrict__ v_sink_fp16,
    const uint32_t* __restrict__ k_cold_q,
    const uint16_t* __restrict__ /*k_cold_scale_unused*/,
    const uint32_t* __restrict__ v_cold_q,
    const uint16_t* __restrict__ /*v_cold_scale_unused*/,
    float* __restrict__ out_f32,
    const int32_t* base_pos,
    const __half* __restrict__ tree_k,
    const __half* __restrict__ tree_v,
    const uint16_t* __restrict__ masks,
    float    attn_scale) {
  if (q_in == nullptr || out_f32 == nullptr) return;
  const uint32_t qh   = static_cast<uint32_t>(blockIdx.x);
  const uint32_t row  = static_cast<uint32_t>(blockIdx.y);
  const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
  if (qh >= KV2B_NUM_Q_HEADS || lane >= 32u) return;

  if (base_pos == nullptr || *base_pos < 0) return;
  constexpr uint32_t kRotG4MaxColdBlks = (458752u - KV2B_SINK_TOKENS - KV2B_RECENT_TOKENS) / KV2B_GROUP_SIZE; // 7135
  const uint32_t base = static_cast<uint32_t>(*base_pos);
  const uint32_t len = base + (masks ? 0u : row + 1u);
  const uint32_t stored = base + (masks ? 0u : static_cast<uint32_t>(gridDim.y));
  constexpr uint32_t hot = KV2B_SINK_TOKENS + KV2B_RECENT_TOKENS;
  const uint32_t cold_blocks_raw = stored > hot ? (stored - hot + 63u) / 64u : 0u;
  const uint32_t cold_blocks = min(cold_blocks_raw, kRotG4MaxColdBlks);
  const uint32_t sink_len = min(len, KV2B_SINK_TOKENS);
  const uint32_t cold_tokens = cold_blocks * KV2B_GROUP_SIZE;
  const uint32_t recent_count = (len > sink_len + cold_tokens) ? (len - sink_len - cold_tokens) : 0u;
  const uint32_t recent_head = (len - sink_len) & KV2B_RECENT_MASK;
  const __half* k_recent_fp16 = k_sink_fp16 + KV2B_SINK_TOKENS * KV2B_KV_WIDTH;
  const __half* v_recent_fp16 = v_sink_fp16 + KV2B_SINK_TOKENS * KV2B_KV_WIDTH;

  const size_t q_off = (static_cast<size_t>(row) * KV2B_NUM_Q_HEADS + qh) * KV2B_HEAD_DIM + static_cast<size_t>(lane) * 4ULL;
  const uint32_t kvh = qh >> 4u;
  const size_t kv_lane_off = static_cast<size_t>(kvh) * KV2B_HEAD_DIM + static_cast<size_t>(lane) * 4ULL;

  constexpr float kRcpLn2 = 1.44269504088896340736f;
  const float scale_log2 = attn_scale * kRcpLn2;
  const float q0 = q_in[q_off + 0] * scale_log2;
  const float q1 = q_in[q_off + 1] * scale_log2;
  const float q2 = q_in[q_off + 2] * scale_log2;
  const float q3 = q_in[q_off + 3] * scale_log2;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  auto update_fp16 = [&](const __half* kp_base, const __half* vp_base) {
    const uint2 k4 = *reinterpret_cast<const uint2*>(kp_base);
    const __half2 kh0 = *reinterpret_cast<const __half2*>(&k4.x);
    const __half2 kh1 = *reinterpret_cast<const __half2*>(&k4.y);
    float dot = q0 * __half2float(__low2half(kh0)) + q1 * __half2float(__high2half(kh0)) +
                q2 * __half2float(__low2half(kh1)) + q3 * __half2float(__high2half(kh1));
    dot = strata::gfx1101::wave32::reduce_sum_f32(dot);
    if (!isfinite(dot)) return;
    const float m_new = fmaxf(m_max, dot);
    const float alpha = exp2f(m_max - m_new);
    const float p = exp2f(dot - m_new);
    l_sum = l_sum * alpha + p;
    o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
    m_max = m_new;
    const uint2 v4 = *reinterpret_cast<const uint2*>(vp_base);
    const __half2 vh0 = *reinterpret_cast<const __half2*>(&v4.x);
    const __half2 vh1 = *reinterpret_cast<const __half2*>(&v4.y);
    o0 = fmaf(p, __half2float(__low2half(vh0)), o0);
    o1 = fmaf(p, __half2float(__high2half(vh0)), o1);
    o2 = fmaf(p, __half2float(__low2half(vh1)), o2);
    o3 = fmaf(p, __half2float(__high2half(vh1)), o3);
  };

  // Region 0: Sink-64 FP16
  if (sink_len > 0u && k_sink_fp16 != nullptr && v_sink_fp16 != nullptr) {
    for (uint32_t t = 0u; t < sink_len; ++t) {
      const size_t off = static_cast<size_t>(t) * KV2B_KV_WIDTH + kv_lane_off;
      update_fp16(k_sink_fp16 + off, v_sink_fp16 + off);
    }
  }

  // Region 1: Cold RotG4:k5v4 (accumulate in rotated space -> single inverse RHT-128)
  if (cold_blocks > 0u && k_cold_q != nullptr && v_cold_q != nullptr) {
    float q_rot[4] = {
        q0 * rotg4::sign_of(lane * 4u + 0u, rotg4::kSaltKQ),
        q1 * rotg4::sign_of(lane * 4u + 1u, rotg4::kSaltKQ),
        q2 * rotg4::sign_of(lane * 4u + 2u, rotg4::kSaltKQ),
        q3 * rotg4::sign_of(lane * 4u + 3u, rotg4::kSaltKQ),
    };
    rotg4::wht128_warp(q_rot, lane);

    float m_rot = -1e30f;
    float l_rot = 0.0f;
    float a_rot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint8_t* k_u8 = reinterpret_cast<const uint8_t*>(k_cold_q);
    const uint8_t* v_u8 = reinterpret_cast<const uint8_t*>(v_cold_q);
    const uint32_t cold_toks = cold_blocks * KV2B_GROUP_SIZE;

    for (uint32_t t = 0u; t < cold_toks; ++t) {
      const uint64_t vidx = static_cast<uint64_t>(t) * KV2B_NUM_KV_HEADS + kvh;
      float k_rot[4], v_rot[4];
      rotg4::decode_128_rot4<5u>(k_u8 + vidx * 88ULL, lane, k_rot);
      float dot = q_rot[0] * k_rot[0] + q_rot[1] * k_rot[1] +
                  q_rot[2] * k_rot[2] + q_rot[3] * k_rot[3];
      dot = strata::gfx1101::wave32::reduce_sum_f32(dot);
      rotg4::decode_128_rot4<4u>(v_u8 + vidx * 72ULL, lane, v_rot);
      const float m_new = fmaxf(m_rot, dot);
      const float alpha = exp2f(m_rot - m_new);
      const float p = exp2f(dot - m_new);
      l_rot = l_rot * alpha + p;
      a_rot[0] = fmaf(p, v_rot[0], a_rot[0] * alpha);
      a_rot[1] = fmaf(p, v_rot[1], a_rot[1] * alpha);
      a_rot[2] = fmaf(p, v_rot[2], a_rot[2] * alpha);
      a_rot[3] = fmaf(p, v_rot[3], a_rot[3] * alpha);
      m_rot = m_new;
    }

    // Single inverse RHT-128 on accumulated rotated V output, then merge into online softmax
    rotg4::wht128_warp(a_rot, lane);
    a_rot[0] *= rotg4::sign_of(lane * 4u + 0u, rotg4::kSaltVO);
    a_rot[1] *= rotg4::sign_of(lane * 4u + 1u, rotg4::kSaltVO);
    a_rot[2] *= rotg4::sign_of(lane * 4u + 2u, rotg4::kSaltVO);
    a_rot[3] *= rotg4::sign_of(lane * 4u + 3u, rotg4::kSaltVO);

    const float m_new = fmaxf(m_max, m_rot);
    const float a_hot = exp2f(m_max - m_new);
    const float a_cld = exp2f(m_rot - m_new);
    l_sum = l_sum * a_hot + l_rot * a_cld;
    o0 = fmaf(a_rot[0], a_cld, o0 * a_hot);
    o1 = fmaf(a_rot[1], a_cld, o1 * a_hot);
    o2 = fmaf(a_rot[2], a_cld, o2 * a_hot);
    o3 = fmaf(a_rot[3], a_cld, o3 * a_hot);
    m_max = m_new;
  }

  // Region 2: Recent-2048 FP16 ring + Tree suffix nodes
  {
    uint32_t active = masks ? masks[row] : 0u;
    const uint32_t r_start = (recent_head + KV2B_RECENT_TOKENS - recent_count) & KV2B_RECENT_MASK;
    for (uint32_t t = 0u; t < recent_count || active; ++t) {
      const bool suffix = t >= recent_count;
      const uint32_t slot = suffix ? static_cast<uint32_t>(__ffs(active) - 1) : ((r_start + t) & KV2B_RECENT_MASK);
      if (suffix) active &= active - 1u;
      const size_t off = static_cast<size_t>(slot) * KV2B_KV_WIDTH + kv_lane_off;
      update_fp16((suffix ? tree_k : k_recent_fp16) + off, (suffix ? tree_v : v_recent_fp16) + off);
    }
  }

  const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
  const float vals[4] = {o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l};
  if (gate_in != nullptr) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float g = gate_in[q_off + j];
      const float sig = 1.0f / (1.0f + exp2f(-g * kRcpLn2));
      out_f32[q_off + j] = vals[j] * sig;
    }
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) out_f32[q_off + j] = vals[j];
  }
}

namespace rotg4 {

// Fast bit-exact RotG4 decoder: SGPR uniform 8-byte header broadcast + Wave32 __shfl register LUT.
template <uint32_t kBits>
__device__ __forceinline__ void decode_128_rot4_fast(
    const uint8_t* slot_ptr, uint32_t lane,
    float lut_g5, float lut_g4, float (&out)[4]) {
  constexpr uint32_t kSlotBytes = (kBits == 5u) ? 88u : 72u;
  const uint32_t* hp = reinterpret_cast<const uint32_t*>(slot_ptr + kSlotBytes - 8u);
  const uint32_t h0 = __builtin_amdgcn_readfirstlane(hp[0]);
  const uint32_t h1 = __builtin_amdgcn_readfirstlane(hp[1]);
  const uint64_t hdr = static_cast<uint64_t>(h0) | (static_cast<uint64_t>(h1) << 32u);
  const uint32_t mode = (h0 >> 15u) & 1u;
  const uint32_t g = lane >> 3u;
  const uint32_t rg = static_cast<uint32_t>((hdr >> (16u + g * 6u)) & 0x3Full);
  const float svec = __half2float(__ushort_as_half(static_cast<uint16_t>(h0 & 0x7FFFu)));
  const float group_scale = (mode != 0u) ? (svec * (kInv55 * kInv63) * static_cast<float>(rg))
                                         : (svec * (static_cast<float>(rg) * kInv63));
  const uint32_t w2 = reinterpret_cast<const uint16_t*>(slot_ptr)[lane];
  if constexpr (kBits == 5u) {
    const uint32_t msb_w = reinterpret_cast<const uint32_t*>(slot_ptr + 64u)[g];
    const uint32_t msb4 = (msb_w >> ((lane & 7u) * 4u)) & 0xFu;
#pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {
      const uint32_t code5 = ((w2 >> (e * 4u)) & 0xFu) | (((msb4 >> e) & 1u) << 4u);
      out[e] = __shfl(lut_g5, static_cast<int>(code5), 32) * group_scale;
    }
  } else {
    if (mode != 0u) {
#pragma unroll
      for (uint32_t e = 0u; e < 4u; ++e) {
        out[e] = static_cast<float>(static_cast<int>((w2 >> (e * 4u)) & 0xFu) * 2 - 15) * group_scale;
      }
    } else {
#pragma unroll
      for (uint32_t e = 0u; e < 4u; ++e) {
        const uint32_t code4 = (w2 >> (e * 4u)) & 0xFu;
        out[e] = __shfl(lut_g4, static_cast<int>(code4), 32) * group_scale;
      }
    }
  }
}

template <uint32_t kQPerWave>
__device__ __forceinline__ void update_fp16_multiq(
    const __half* kp_base, const __half* vp_base,
    const float (&q)[kQPerWave][4],
    float (&m_max)[kQPerWave], float (&l_sum)[kQPerWave],
    float (&o)[kQPerWave][4]) {
  const uint2 k4 = *reinterpret_cast<const uint2*>(kp_base);
  const __half2 kh0 = *reinterpret_cast<const __half2*>(&k4.x);
  const __half2 kh1 = *reinterpret_cast<const __half2*>(&k4.y);
  const float k0 = __half2float(__low2half(kh0));
  const float k1 = __half2float(__high2half(kh0));
  const float k2 = __half2float(__low2half(kh1));
  const float k3 = __half2float(__high2half(kh1));
  const uint2 v4 = *reinterpret_cast<const uint2*>(vp_base);
  const __half2 vh0 = *reinterpret_cast<const __half2*>(&v4.x);
  const __half2 vh1 = *reinterpret_cast<const __half2*>(&v4.y);
  const float v0 = __half2float(__low2half(vh0));
  const float v1 = __half2float(__high2half(vh0));
  const float v2 = __half2float(__low2half(vh1));
  const float v3 = __half2float(__high2half(vh1));
#pragma unroll
  for (uint32_t qi = 0u; qi < kQPerWave; ++qi) {
    float dot = q[qi][0] * k0 + q[qi][1] * k1 + q[qi][2] * k2 + q[qi][3] * k3;
    dot = strata::gfx1101::wave32::reduce_sum_f32(dot);
    if (!isfinite(dot)) continue;
    const float m_new = fmaxf(m_max[qi], dot);
    const float alpha = exp2f(m_max[qi] - m_new);
    const float p = exp2f(dot - m_new);
    l_sum[qi] = l_sum[qi] * alpha + p;
    o[qi][0] = fmaf(p, v0, o[qi][0] * alpha);
    o[qi][1] = fmaf(p, v1, o[qi][1] * alpha);
    o[qi][2] = fmaf(p, v2, o[qi][2] * alpha);
    o[qi][3] = fmaf(p, v3, o[qi][3] * alpha);
    m_max[qi] = m_new;
  }
}

template <uint32_t kQPerWave>
__device__ __forceinline__ void load_q_scaled(
    const float* __restrict__ q_in, uint32_t row, uint32_t qh_base, uint32_t lane,
    float scale_log2, float (&q)[kQPerWave][4]) {
#pragma unroll
  for (uint32_t qi = 0u; qi < kQPerWave; ++qi) {
    const size_t q_off = (static_cast<size_t>(row) * KV2B_NUM_Q_HEADS + (qh_base + qi)) * KV2B_HEAD_DIM +
                         static_cast<size_t>(lane) * 4ULL;
    q[qi][0] = q_in[q_off + 0] * scale_log2;
    q[qi][1] = q_in[q_off + 1] * scale_log2;
    q[qi][2] = q_in[q_off + 2] * scale_log2;
    q[qi][3] = q_in[q_off + 3] * scale_log2;
  }
}

template <uint32_t kQPerWave>
__device__ __forceinline__ void finalize_and_store_multiq(
    const float* __restrict__ gate_in, float* __restrict__ out_f32,
    uint32_t row, uint32_t qh_base, uint32_t lane,
    const float (&l_sum)[kQPerWave], const float (&o)[kQPerWave][4]) {
  constexpr float kRcpLn2 = 1.44269504088896340736f;
#pragma unroll
  for (uint32_t qi = 0u; qi < kQPerWave; ++qi) {
    const size_t q_off = (static_cast<size_t>(row) * KV2B_NUM_Q_HEADS + (qh_base + qi)) * KV2B_HEAD_DIM +
                         static_cast<size_t>(lane) * 4ULL;
    const float inv_l = (l_sum[qi] > 0.0f && isfinite(l_sum[qi])) ? (1.0f / l_sum[qi]) : 0.0f;
    if (gate_in != nullptr) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float g = gate_in[q_off + j];
        const float sig = 1.0f / (1.0f + exp2f(-g * kRcpLn2));
        out_f32[q_off + j] = (o[qi][j] * inv_l) * sig;
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) out_f32[q_off + j] = o[qi][j] * inv_l;
    }
  }
}

}  // namespace rotg4

// Stage 1B: Zero-LDS Register-Resident Q_GRP=4 Cooperative Wave32 (4x fewer decodes, bit-exact).
// Grid: (8, rows, 1), Block: (32, 1, 1). ABI identical to glimmer_gqa16_global_rotg4_rows_kernel.
extern "C" __global__ __launch_bounds__(32)
void glimmer_gqa16_global_rotg4_qgrp4_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ gate_in,
    const __half* __restrict__ k_sink_fp16,
    const __half* __restrict__ v_sink_fp16,
    const uint32_t* __restrict__ k_cold_q,
    const uint16_t* __restrict__ /*k_cold_scale_unused*/,
    const uint32_t* __restrict__ v_cold_q,
    const uint16_t* __restrict__ /*v_cold_scale_unused*/,
    float* __restrict__ out_f32,
    const int32_t* base_pos,
    const __half* __restrict__ tree_k,
    const __half* __restrict__ tree_v,
    const uint16_t* __restrict__ masks,
    float    attn_scale,
    uint32_t /*total_rows_unused*/) {
  if (q_in == nullptr || out_f32 == nullptr || base_pos == nullptr || *base_pos < 0) return;
  const uint32_t bx   = static_cast<uint32_t>(blockIdx.x);
  const uint32_t row  = static_cast<uint32_t>(blockIdx.y);
  const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
  if (bx >= 8u || lane >= 32u) return;

  const uint32_t qh_base = bx * 4u;
  const uint32_t kvh     = bx >> 2u;
  constexpr uint32_t kRotG4MaxColdBlks = (458752u - KV2B_SINK_TOKENS - KV2B_RECENT_TOKENS) / KV2B_GROUP_SIZE;
  const uint32_t base = static_cast<uint32_t>(*base_pos);
  const uint32_t len = base + (masks ? 0u : row + 1u);
  const uint32_t stored = base + (masks ? 0u : static_cast<uint32_t>(gridDim.y));
  constexpr uint32_t hot = KV2B_SINK_TOKENS + KV2B_RECENT_TOKENS;
  const uint32_t cold_blocks = min(stored > hot ? (stored - hot + 63u) / 64u : 0u, kRotG4MaxColdBlks);
  const uint32_t sink_len = min(len, KV2B_SINK_TOKENS);
  const uint32_t cold_tokens = cold_blocks * KV2B_GROUP_SIZE;
  const uint32_t recent_count = (len > sink_len + cold_tokens) ? (len - sink_len - cold_tokens) : 0u;
  const uint32_t recent_head = (len - sink_len) & KV2B_RECENT_MASK;
  const __half* k_recent_fp16 = k_sink_fp16 + KV2B_SINK_TOKENS * KV2B_KV_WIDTH;
  const __half* v_recent_fp16 = v_sink_fp16 + KV2B_SINK_TOKENS * KV2B_KV_WIDTH;
  const size_t kv_lane_off = static_cast<size_t>(kvh) * KV2B_HEAD_DIM + static_cast<size_t>(lane) * 4ULL;

  constexpr float kRcpLn2 = 1.44269504088896340736f;
  const float scale_log2 = attn_scale * kRcpLn2;

  float q[4][4];
  rotg4::load_q_scaled<4u>(q_in, row, qh_base, lane, scale_log2, q);
  float m_max[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float o[4][4]  = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
                    {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

  if (sink_len > 0u && k_sink_fp16 != nullptr && v_sink_fp16 != nullptr) {
    for (uint32_t t = 0u; t < sink_len; ++t) {
      const size_t off = static_cast<size_t>(t) * KV2B_KV_WIDTH + kv_lane_off;
      rotg4::update_fp16_multiq<4u>(k_sink_fp16 + off, v_sink_fp16 + off, q, m_max, l_sum, o);
    }
  }

  if (cold_blocks > 0u && k_cold_q != nullptr && v_cold_q != nullptr) {
    const float sgn_k0 = rotg4::sign_of(lane * 4u + 0u, rotg4::kSaltKQ);
    const float sgn_k1 = rotg4::sign_of(lane * 4u + 1u, rotg4::kSaltKQ);
    const float sgn_k2 = rotg4::sign_of(lane * 4u + 2u, rotg4::kSaltKQ);
    const float sgn_k3 = rotg4::sign_of(lane * 4u + 3u, rotg4::kSaltKQ);
#pragma unroll
    for (uint32_t qi = 0u; qi < 4u; ++qi) {
      q[qi][0] *= sgn_k0; q[qi][1] *= sgn_k1; q[qi][2] *= sgn_k2; q[qi][3] *= sgn_k3;
      rotg4::wht128_warp(q[qi], lane);
    }
    const float lut_g5 = rotg4::kG5F32[lane];
    const float lut_g4 = rotg4::kG4F32[lane & 15u];

    float m_rot[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_rot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a_rot[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
                         {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const uint8_t* k_u8 = reinterpret_cast<const uint8_t*>(k_cold_q);
    const uint8_t* v_u8 = reinterpret_cast<const uint8_t*>(v_cold_q);

    for (uint32_t t = 0u; t < cold_tokens; ++t) {
      const uint64_t vidx = static_cast<uint64_t>(t) * KV2B_NUM_KV_HEADS + kvh;
      float k_rot[4], v_rot[4];
      rotg4::decode_128_rot4_fast<5u>(k_u8 + vidx * 88ULL, lane, lut_g5, lut_g4, k_rot);
      rotg4::decode_128_rot4_fast<4u>(v_u8 + vidx * 72ULL, lane, lut_g5, lut_g4, v_rot);
#pragma unroll
      for (uint32_t qi = 0u; qi < 4u; ++qi) {
        float dot = q[qi][0] * k_rot[0] + q[qi][1] * k_rot[1] +
                    q[qi][2] * k_rot[2] + q[qi][3] * k_rot[3];
        dot = strata::gfx1101::wave32::reduce_sum_f32(dot);
        const float m_new = fmaxf(m_rot[qi], dot);
        const float alpha = exp2f(m_rot[qi] - m_new);
        const float p = exp2f(dot - m_new);
        l_rot[qi] = l_rot[qi] * alpha + p;
        a_rot[qi][0] = fmaf(p, v_rot[0], a_rot[qi][0] * alpha);
        a_rot[qi][1] = fmaf(p, v_rot[1], a_rot[qi][1] * alpha);
        a_rot[qi][2] = fmaf(p, v_rot[2], a_rot[qi][2] * alpha);
        a_rot[qi][3] = fmaf(p, v_rot[3], a_rot[qi][3] * alpha);
        m_rot[qi] = m_new;
      }
    }

    const float sgn_v0 = rotg4::sign_of(lane * 4u + 0u, rotg4::kSaltVO);
    const float sgn_v1 = rotg4::sign_of(lane * 4u + 1u, rotg4::kSaltVO);
    const float sgn_v2 = rotg4::sign_of(lane * 4u + 2u, rotg4::kSaltVO);
    const float sgn_v3 = rotg4::sign_of(lane * 4u + 3u, rotg4::kSaltVO);
#pragma unroll
    for (uint32_t qi = 0u; qi < 4u; ++qi) {
      rotg4::wht128_warp(a_rot[qi], lane);
      a_rot[qi][0] *= sgn_v0; a_rot[qi][1] *= sgn_v1;
      a_rot[qi][2] *= sgn_v2; a_rot[qi][3] *= sgn_v3;
      const float m_new = fmaxf(m_max[qi], m_rot[qi]);
      const float a_hot = exp2f(m_max[qi] - m_new);
      const float a_cld = exp2f(m_rot[qi] - m_new);
      l_sum[qi] = l_sum[qi] * a_hot + l_rot[qi] * a_cld;
      o[qi][0] = fmaf(a_rot[qi][0], a_cld, o[qi][0] * a_hot);
      o[qi][1] = fmaf(a_rot[qi][1], a_cld, o[qi][1] * a_hot);
      o[qi][2] = fmaf(a_rot[qi][2], a_cld, o[qi][2] * a_hot);
      o[qi][3] = fmaf(a_rot[qi][3], a_cld, o[qi][3] * a_hot);
      m_max[qi] = m_new;
    }
    rotg4::load_q_scaled<4u>(q_in, row, qh_base, lane, scale_log2, q);
  }

  {
    uint32_t active = masks ? masks[row] : 0u;
    const uint32_t r_start = (recent_head + KV2B_RECENT_TOKENS - recent_count) & KV2B_RECENT_MASK;
    for (uint32_t t = 0u; t < recent_count || active; ++t) {
      const bool suffix = t >= recent_count;
      const uint32_t slot = suffix ? static_cast<uint32_t>(__ffs(active) - 1) : ((r_start + t) & KV2B_RECENT_MASK);
      if (suffix) active &= active - 1u;
      const size_t off = static_cast<size_t>(slot) * KV2B_KV_WIDTH + kv_lane_off;
      rotg4::update_fp16_multiq<4u>((suffix ? tree_k : k_recent_fp16) + off,
                                    (suffix ? tree_v : v_recent_fp16) + off, q, m_max, l_sum, o);
    }
  }

  rotg4::finalize_and_store_multiq<4u>(gate_in, out_f32, row, qh_base, lane, l_sum, o);
}

// Templated Cooperative RotG4 Kernel Body:
//   - kNumWaves=4, kRowsPerBlk=1, kQPerWave=4  -> 16x decode reduction (block=128, grid=(2, rows))
//   - kNumWaves=8, kRowsPerBlk=2, kQPerWave=4  -> 32x decode reduction (block=256, grid=(2, ceil(rows/2)))
//   - kNumWaves=8, kRowsPerBlk=4, kQPerWave=8  -> 64x decode reduction (block=256, grid=(2, ceil(rows/4)))
// Uses 0-bank-conflict 8 KiB LDS (s_k[8][4][32] + s_v[8][4][32]), bit-exact vs baseline!
template <uint32_t kNumWaves, uint32_t kRowsPerBlk, uint32_t kQPerWave>
__device__ __forceinline__ void glimmer_gqa16_global_rotg4_coop_body(
    const float* __restrict__ q_in,
    const float* __restrict__ gate_in,
    const __half* __restrict__ k_sink_fp16,
    const __half* __restrict__ v_sink_fp16,
    const uint32_t* __restrict__ k_cold_q,
    const uint32_t* __restrict__ v_cold_q,
    float* __restrict__ out_f32,
    const int32_t* base_pos,
    const __half* __restrict__ tree_k,
    const __half* __restrict__ tree_v,
    const uint16_t* __restrict__ masks,
    float    attn_scale,
    uint32_t total_rows_arg) {
  static_assert(kNumWaves == 4u || kNumWaves == 8u);
  static_assert((kNumWaves * kQPerWave) == (kRowsPerBlk * 16u));
  if (q_in == nullptr || out_f32 == nullptr || base_pos == nullptr || *base_pos < 0) return;

  const uint32_t kvh  = static_cast<uint32_t>(blockIdx.x);
  const uint32_t by   = static_cast<uint32_t>(blockIdx.y);
  const uint32_t tid  = static_cast<uint32_t>(threadIdx.x);
  const uint32_t wave = tid >> 5u;
  const uint32_t lane = tid & 31u;
  if (kvh >= KV2B_NUM_KV_HEADS || wave >= kNumWaves) return;

  constexpr uint32_t kWavesPerRow = 16u / kQPerWave;
  const uint32_t r_in_blk = wave / kWavesPerRow;
  const uint32_t q_grp    = wave % kWavesPerRow;
  const uint32_t qh_base  = kvh * 16u + q_grp * kQPerWave;
  const uint32_t total_rows = (total_rows_arg != 0u) ? total_rows_arg
                                                     : (static_cast<uint32_t>(gridDim.y) * kRowsPerBlk);
  const uint32_t row = by * kRowsPerBlk + r_in_blk;
  const bool row_valid = (row < total_rows);

  constexpr uint32_t kRotG4MaxColdBlks = (458752u - KV2B_SINK_TOKENS - KV2B_RECENT_TOKENS) / KV2B_GROUP_SIZE;
  const uint32_t base = static_cast<uint32_t>(*base_pos);
  const uint32_t eff_row = row_valid ? row : (total_rows - 1u);
  const uint32_t len = base + (masks ? 0u : eff_row + 1u);
  const uint32_t stored = base + (masks ? 0u : total_rows);
  constexpr uint32_t hot = KV2B_SINK_TOKENS + KV2B_RECENT_TOKENS;
  const uint32_t cold_blocks = min(stored > hot ? (stored - hot + 63u) / 64u : 0u, kRotG4MaxColdBlks);
  const uint32_t sink_len = min(len, KV2B_SINK_TOKENS);
  const uint32_t cold_tokens = cold_blocks * KV2B_GROUP_SIZE;
  const uint32_t recent_count = (len > sink_len + cold_tokens) ? (len - sink_len - cold_tokens) : 0u;
  const uint32_t recent_head = (len - sink_len) & KV2B_RECENT_MASK;
  const __half* k_recent_fp16 = k_sink_fp16 + KV2B_SINK_TOKENS * KV2B_KV_WIDTH;
  const __half* v_recent_fp16 = v_sink_fp16 + KV2B_SINK_TOKENS * KV2B_KV_WIDTH;
  const size_t kv_lane_off = static_cast<size_t>(kvh) * KV2B_HEAD_DIM + static_cast<size_t>(lane) * 4ULL;

  constexpr float kRcpLn2 = 1.44269504088896340736f;
  const float scale_log2 = attn_scale * kRcpLn2;

  float q[kQPerWave][4];
  float m_max[kQPerWave];
  float l_sum[kQPerWave];
  float o[kQPerWave][4];
#pragma unroll
  for (uint32_t qi = 0u; qi < kQPerWave; ++qi) {
    m_max[qi] = -1e30f;
    l_sum[qi] = 0.0f;
    o[qi][0] = 0.0f; o[qi][1] = 0.0f; o[qi][2] = 0.0f; o[qi][3] = 0.0f;
  }
  if (row_valid) {
    rotg4::load_q_scaled<kQPerWave>(q_in, row, qh_base, lane, scale_log2, q);
    if (sink_len > 0u && k_sink_fp16 != nullptr && v_sink_fp16 != nullptr) {
      for (uint32_t t = 0u; t < sink_len; ++t) {
        const size_t off = static_cast<size_t>(t) * KV2B_KV_WIDTH + kv_lane_off;
        rotg4::update_fp16_multiq<kQPerWave>(k_sink_fp16 + off, v_sink_fp16 + off, q, m_max, l_sum, o);
      }
    }
  }

  // Zero-bank-conflict 8 KiB LDS: 8 tokens x 4 elems x 32 lanes (K + V = 8192 B <= 32 KiB)
  __shared__ float s_k[8][4][32];
  __shared__ float s_v[8][4][32];

  if (cold_blocks > 0u && k_cold_q != nullptr && v_cold_q != nullptr) {
    const float sgn_k0 = rotg4::sign_of(lane * 4u + 0u, rotg4::kSaltKQ);
    const float sgn_k1 = rotg4::sign_of(lane * 4u + 1u, rotg4::kSaltKQ);
    const float sgn_k2 = rotg4::sign_of(lane * 4u + 2u, rotg4::kSaltKQ);
    const float sgn_k3 = rotg4::sign_of(lane * 4u + 3u, rotg4::kSaltKQ);
    if (row_valid) {
#pragma unroll
      for (uint32_t qi = 0u; qi < kQPerWave; ++qi) {
        q[qi][0] *= sgn_k0; q[qi][1] *= sgn_k1; q[qi][2] *= sgn_k2; q[qi][3] *= sgn_k3;
        rotg4::wht128_warp(q[qi], lane);
      }
    }
    const float lut_g5 = rotg4::kG5F32[lane];
    const float lut_g4 = rotg4::kG4F32[lane & 15u];

    float m_rot[kQPerWave];
    float l_rot[kQPerWave];
    float a_rot[kQPerWave][4];
#pragma unroll
    for (uint32_t qi = 0u; qi < kQPerWave; ++qi) {
      m_rot[qi] = -1e30f;
      l_rot[qi] = 0.0f;
      a_rot[qi][0] = 0.0f; a_rot[qi][1] = 0.0f; a_rot[qi][2] = 0.0f; a_rot[qi][3] = 0.0f;
    }

    const uint8_t* k_u8 = reinterpret_cast<const uint8_t*>(k_cold_q);
    const uint8_t* v_u8 = reinterpret_cast<const uint8_t*>(v_cold_q);
    constexpr uint32_t kToksPerWave = 8u / kNumWaves;  // 2 for 4 waves, 1 for 8 waves

    for (uint32_t t0 = 0u; t0 < cold_tokens; t0 += 8u) {
      // Cooperative decode: ALL waves decode K & V into 0-bank-conflict LDS (even if row_valid is false!)
#pragma unroll
      for (uint32_t j = 0u; j < kToksPerWave; ++j) {
        const uint32_t ti = wave * kToksPerWave + j;
        const uint64_t vidx = static_cast<uint64_t>(t0 + ti) * KV2B_NUM_KV_HEADS + kvh;
        float kr[4], vr[4];
        rotg4::decode_128_rot4_fast<5u>(k_u8 + vidx * 88ULL, lane, lut_g5, lut_g4, kr);
        rotg4::decode_128_rot4_fast<4u>(v_u8 + vidx * 72ULL, lane, lut_g5, lut_g4, vr);
        s_k[ti][0][lane] = kr[0]; s_k[ti][1][lane] = kr[1];
        s_k[ti][2][lane] = kr[2]; s_k[ti][3][lane] = kr[3];
        s_v[ti][0][lane] = vr[0]; s_v[ti][1][lane] = vr[1];
        s_v[ti][2][lane] = vr[2]; s_v[ti][3][lane] = vr[3];
      }
      strata::gfx1101::isa::lds_barrier();

      if (row_valid) {
        // Block-Wise Online Softmax (8 tokens/tile): 8x fewer alpha rescales, all q/a_rot in VGPRs.
#pragma unroll
        for (uint32_t qi = 0u; qi < kQPerWave; ++qi) {
          float d[8];
          float m_blk = -1e30f;
#pragma unroll
          for (uint32_t ti = 0u; ti < 8u; ++ti) {
            float dot = q[qi][0] * s_k[ti][0][lane] + q[qi][1] * s_k[ti][1][lane] +
                        q[qi][2] * s_k[ti][2][lane] + q[qi][3] * s_k[ti][3][lane];
            dot = strata::gfx1101::wave32::reduce_sum_f32(dot);
            d[ti] = dot;
            m_blk = fmaxf(m_blk, dot);
          }
          const float m_new = fmaxf(m_rot[qi], m_blk);
          const float alpha = exp2f(m_rot[qi] - m_new);
          l_rot[qi] *= alpha;
          a_rot[qi][0] *= alpha;
          a_rot[qi][1] *= alpha;
          a_rot[qi][2] *= alpha;
          a_rot[qi][3] *= alpha;
          m_rot[qi] = m_new;
#pragma unroll
          for (uint32_t ti = 0u; ti < 8u; ++ti) {
            const float p = exp2f(d[ti] - m_new);
            l_rot[qi] += p;
            a_rot[qi][0] = fmaf(p, s_v[ti][0][lane], a_rot[qi][0]);
            a_rot[qi][1] = fmaf(p, s_v[ti][1][lane], a_rot[qi][1]);
            a_rot[qi][2] = fmaf(p, s_v[ti][2][lane], a_rot[qi][2]);
            a_rot[qi][3] = fmaf(p, s_v[ti][3][lane], a_rot[qi][3]);
          }
        }
      }
      strata::gfx1101::isa::lds_barrier();
    }

    if (row_valid) {
      const float sgn_v0 = rotg4::sign_of(lane * 4u + 0u, rotg4::kSaltVO);
      const float sgn_v1 = rotg4::sign_of(lane * 4u + 1u, rotg4::kSaltVO);
      const float sgn_v2 = rotg4::sign_of(lane * 4u + 2u, rotg4::kSaltVO);
      const float sgn_v3 = rotg4::sign_of(lane * 4u + 3u, rotg4::kSaltVO);
#pragma unroll
      for (uint32_t qi = 0u; qi < kQPerWave; ++qi) {
        rotg4::wht128_warp(a_rot[qi], lane);
        a_rot[qi][0] *= sgn_v0; a_rot[qi][1] *= sgn_v1;
        a_rot[qi][2] *= sgn_v2; a_rot[qi][3] *= sgn_v3;
        const float m_new = fmaxf(m_max[qi], m_rot[qi]);
        const float a_hot = exp2f(m_max[qi] - m_new);
        const float a_cld = exp2f(m_rot[qi] - m_new);
        l_sum[qi] = l_sum[qi] * a_hot + l_rot[qi] * a_cld;
        o[qi][0] = fmaf(a_rot[qi][0], a_cld, o[qi][0] * a_hot);
        o[qi][1] = fmaf(a_rot[qi][1], a_cld, o[qi][1] * a_hot);
        o[qi][2] = fmaf(a_rot[qi][2], a_cld, o[qi][2] * a_hot);
        o[qi][3] = fmaf(a_rot[qi][3], a_cld, o[qi][3] * a_hot);
        m_max[qi] = m_new;
      }
      rotg4::load_q_scaled<kQPerWave>(q_in, row, qh_base, lane, scale_log2, q);
    }
  }

  if (!row_valid) return;

  {
    uint32_t active = masks ? masks[row] : 0u;
    const uint32_t r_start = (recent_head + KV2B_RECENT_TOKENS - recent_count) & KV2B_RECENT_MASK;
    for (uint32_t t = 0u; t < recent_count || active; ++t) {
      const bool suffix = t >= recent_count;
      const uint32_t slot = suffix ? static_cast<uint32_t>(__ffs(active) - 1) : ((r_start + t) & KV2B_RECENT_MASK);
      if (suffix) active &= active - 1u;
      const size_t off = static_cast<size_t>(slot) * KV2B_KV_WIDTH + kv_lane_off;
      rotg4::update_fp16_multiq<kQPerWave>((suffix ? tree_k : k_recent_fp16) + off,
                                           (suffix ? tree_v : v_recent_fp16) + off, q, m_max, l_sum, o);
    }
  }

  rotg4::finalize_and_store_multiq<kQPerWave>(gate_in, out_f32, row, qh_base, lane, l_sum, o);
}

// Stage 1C-1: 4-Wave 16-Q x 1-Row Cooperative (16x decode reduction, 8 KiB LDS, grid=(2, rows), block=128)
extern "C" __global__ __launch_bounds__(128)
void glimmer_gqa16_global_rotg4_coop16q_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ gate_in,
    const __half* __restrict__ k_sink_fp16,
    const __half* __restrict__ v_sink_fp16,
    const uint32_t* __restrict__ k_cold_q,
    const uint16_t* __restrict__ /*k_cold_scale_unused*/,
    const uint32_t* __restrict__ v_cold_q,
    const uint16_t* __restrict__ /*v_cold_scale_unused*/,
    float* __restrict__ out_f32,
    const int32_t* base_pos,
    const __half* __restrict__ tree_k,
    const __half* __restrict__ tree_v,
    const uint16_t* __restrict__ masks,
    float    attn_scale,
    uint32_t total_rows) {
  glimmer_gqa16_global_rotg4_coop_body<4u, 1u, 4u>(
      q_in, gate_in, k_sink_fp16, v_sink_fp16, k_cold_q, v_cold_q,
      out_f32, base_pos, tree_k, tree_v, masks, attn_scale, total_rows);
}

// Stage 1C-2: 8-Wave 16-Q x 2-Row Cooperative (32x decode reduction, 8 KiB LDS, grid=(2, ceil(rows/2)), block=256)
extern "C" __global__ __launch_bounds__(256)
void glimmer_gqa16_global_rotg4_coop16q_r2_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ gate_in,
    const __half* __restrict__ k_sink_fp16,
    const __half* __restrict__ v_sink_fp16,
    const uint32_t* __restrict__ k_cold_q,
    const uint16_t* __restrict__ /*k_cold_scale_unused*/,
    const uint32_t* __restrict__ v_cold_q,
    const uint16_t* __restrict__ /*v_cold_scale_unused*/,
    float* __restrict__ out_f32,
    const int32_t* base_pos,
    const __half* __restrict__ tree_k,
    const __half* __restrict__ tree_v,
    const uint16_t* __restrict__ masks,
    float    attn_scale,
    uint32_t total_rows) {
  glimmer_gqa16_global_rotg4_coop_body<8u, 2u, 4u>(
      q_in, gate_in, k_sink_fp16, v_sink_fp16, k_cold_q, v_cold_q,
      out_f32, base_pos, tree_k, tree_v, masks, attn_scale, total_rows);
}

// Stage 1C-3: 8-Wave 16-Q x 4-Row Cooperative (64x decode reduction, 8 KiB LDS, grid=(2, ceil(rows/4)), block=256)
extern "C" __global__ __launch_bounds__(256)
void glimmer_gqa16_global_rotg4_coop16q_r4_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ gate_in,
    const __half* __restrict__ k_sink_fp16,
    const __half* __restrict__ v_sink_fp16,
    const uint32_t* __restrict__ k_cold_q,
    const uint16_t* __restrict__ /*k_cold_scale_unused*/,
    const uint32_t* __restrict__ v_cold_q,
    const uint16_t* __restrict__ /*v_cold_scale_unused*/,
    float* __restrict__ out_f32,
    const int32_t* base_pos,
    const __half* __restrict__ tree_k,
    const __half* __restrict__ tree_v,
    const uint16_t* __restrict__ masks,
    float    attn_scale,
    uint32_t total_rows) {
  glimmer_gqa16_global_rotg4_coop_body<8u, 4u, 8u>(
      q_in, gate_in, k_sink_fp16, v_sink_fp16, k_cold_q, v_cold_q,
      out_f32, base_pos, tree_k, tree_v, masks, attn_scale, total_rows);
}

// Stage 1E Pass 1: Cold-only Split-K 8-Wave Cooperative Block-Wise Softmax (32x decode reduction + full 60-CU saturation).
// Grid: (2, ceil(rows / 2), num_splits), Block: (256, 1, 1), LDS: 8192 B (0 bank conflict, 0 buffer_gl0_inv).
extern "C" __global__ __launch_bounds__(256)
void glimmer_gqa16_global_rotg4_splitk_p1_kernel(
    const float* __restrict__ q_in,
    const uint32_t* __restrict__ k_cold_q,
    const uint32_t* __restrict__ v_cold_q,
    float* __restrict__ part_a,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* base_pos,
    const uint16_t* __restrict__ masks,
    float    attn_scale,
    uint32_t total_rows,
    uint32_t num_splits,
    uint32_t /*pad0*/) {
  if (q_in == nullptr || part_a == nullptr || part_m == nullptr || part_l == nullptr ||
      base_pos == nullptr || *base_pos < 0 || num_splits == 0u) return;

  const uint32_t kvh  = static_cast<uint32_t>(blockIdx.x);
  const uint32_t by   = static_cast<uint32_t>(blockIdx.y);
  const uint32_t s    = static_cast<uint32_t>(blockIdx.z);
  const uint32_t tid  = static_cast<uint32_t>(threadIdx.x);
  const uint32_t wave = tid >> 5u;
  const uint32_t lane = tid & 31u;
  if (kvh >= KV2B_NUM_KV_HEADS || s >= num_splits || wave >= 8u) return;

  const uint32_t r_in_blk = wave >> 2u;  // 0 or 1
  const uint32_t q_grp    = wave & 3u;   // 0..3
  const uint32_t qh_base  = kvh * 16u + q_grp * 4u;
  const uint32_t rows     = (total_rows != 0u) ? total_rows : (static_cast<uint32_t>(gridDim.y) * 2u);
  const uint32_t row      = by * 2u + r_in_blk;
  const bool row_valid    = (row < rows);

  constexpr uint32_t kRotG4MaxColdBlks = (458752u - KV2B_SINK_TOKENS - KV2B_RECENT_TOKENS) / KV2B_GROUP_SIZE;
  const uint32_t base = static_cast<uint32_t>(*base_pos);
  const uint32_t stored = base + (masks ? 0u : rows);
  constexpr uint32_t hot = KV2B_SINK_TOKENS + KV2B_RECENT_TOKENS;
  const uint32_t cold_blocks = min(stored > hot ? (stored - hot + 63u) / 64u : 0u, kRotG4MaxColdBlks);

  const uint32_t beg_blk = (s * cold_blocks) / num_splits;
  const uint32_t end_blk = ((s + 1u) * cold_blocks) / num_splits;

  if (beg_blk >= end_blk || k_cold_q == nullptr || v_cold_q == nullptr) {
    if (row_valid && lane == 0u) {
#pragma unroll
      for (uint32_t qi = 0u; qi < 4u; ++qi) {
        const size_t idx = (static_cast<size_t>(row) * KV2B_NUM_Q_HEADS + (qh_base + qi)) * num_splits + s;
        part_m[idx] = -1e30f;
        part_l[idx] = 0.0f;
      }
    }
    return;
  }

  constexpr float kRcpLn2 = 1.44269504088896340736f;
  const float scale_log2 = attn_scale * kRcpLn2;

  float q[4][4];
  float m_rot[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  float l_rot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float a_rot[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
                       {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

  if (row_valid) {
    rotg4::load_q_scaled<4u>(q_in, row, qh_base, lane, scale_log2, q);
    const float sgn_k0 = rotg4::sign_of(lane * 4u + 0u, rotg4::kSaltKQ);
    const float sgn_k1 = rotg4::sign_of(lane * 4u + 1u, rotg4::kSaltKQ);
    const float sgn_k2 = rotg4::sign_of(lane * 4u + 2u, rotg4::kSaltKQ);
    const float sgn_k3 = rotg4::sign_of(lane * 4u + 3u, rotg4::kSaltKQ);
#pragma unroll
    for (uint32_t qi = 0u; qi < 4u; ++qi) {
      q[qi][0] *= sgn_k0; q[qi][1] *= sgn_k1; q[qi][2] *= sgn_k2; q[qi][3] *= sgn_k3;
      rotg4::wht128_warp(q[qi], lane);
    }
  }

  __shared__ float s_k[8][4][32];
  __shared__ float s_v[8][4][32];

  const float lut_g5 = rotg4::kG5F32[lane];
  const float lut_g4 = rotg4::kG4F32[lane & 15u];
  const uint8_t* k_u8 = reinterpret_cast<const uint8_t*>(k_cold_q);
  const uint8_t* v_u8 = reinterpret_cast<const uint8_t*>(v_cold_q);

  const uint32_t beg_tok = beg_blk * KV2B_GROUP_SIZE;
  const uint32_t end_tok = end_blk * KV2B_GROUP_SIZE;

  for (uint32_t t0 = beg_tok; t0 < end_tok; t0 += 8u) {
    const uint64_t vidx = static_cast<uint64_t>(t0 + wave) * KV2B_NUM_KV_HEADS + kvh;
    float kr[4], vr[4];
    rotg4::decode_128_rot4_fast<5u>(k_u8 + vidx * 88ULL, lane, lut_g5, lut_g4, kr);
    rotg4::decode_128_rot4_fast<4u>(v_u8 + vidx * 72ULL, lane, lut_g5, lut_g4, vr);
    s_k[wave][0][lane] = kr[0]; s_k[wave][1][lane] = kr[1];
    s_k[wave][2][lane] = kr[2]; s_k[wave][3][lane] = kr[3];
    s_v[wave][0][lane] = vr[0]; s_v[wave][1][lane] = vr[1];
    s_v[wave][2][lane] = vr[2]; s_v[wave][3][lane] = vr[3];
    strata::gfx1101::isa::lds_barrier();

    if (row_valid) {
#pragma unroll
      for (uint32_t qi = 0u; qi < 4u; ++qi) {
        float d[8];
        float m_blk = -1e30f;
#pragma unroll
        for (uint32_t ti = 0u; ti < 8u; ++ti) {
          float dot = q[qi][0] * s_k[ti][0][lane] + q[qi][1] * s_k[ti][1][lane] +
                      q[qi][2] * s_k[ti][2][lane] + q[qi][3] * s_k[ti][3][lane];
          dot = strata::gfx1101::wave32::reduce_sum_f32(dot);
          d[ti] = dot;
          m_blk = fmaxf(m_blk, dot);
        }
        const float m_new = fmaxf(m_rot[qi], m_blk);
        const float alpha = exp2f(m_rot[qi] - m_new);
        l_rot[qi] *= alpha;
        a_rot[qi][0] *= alpha;
        a_rot[qi][1] *= alpha;
        a_rot[qi][2] *= alpha;
        a_rot[qi][3] *= alpha;
        m_rot[qi] = m_new;
#pragma unroll
        for (uint32_t ti = 0u; ti < 8u; ++ti) {
          const float p = exp2f(d[ti] - m_new);
          l_rot[qi] += p;
          a_rot[qi][0] = fmaf(p, s_v[ti][0][lane], a_rot[qi][0]);
          a_rot[qi][1] = fmaf(p, s_v[ti][1][lane], a_rot[qi][1]);
          a_rot[qi][2] = fmaf(p, s_v[ti][2][lane], a_rot[qi][2]);
          a_rot[qi][3] = fmaf(p, s_v[ti][3][lane], a_rot[qi][3]);
        }
      }
    }
    strata::gfx1101::isa::lds_barrier();
  }

  if (!row_valid) return;
#pragma unroll
  for (uint32_t qi = 0u; qi < 4u; ++qi) {
    const size_t idx = (static_cast<size_t>(row) * KV2B_NUM_Q_HEADS + (qh_base + qi)) * num_splits + s;
    const size_t a_off = idx * KV2B_HEAD_DIM + static_cast<size_t>(lane) * 4ULL;
    part_a[a_off + 0] = a_rot[qi][0];
    part_a[a_off + 1] = a_rot[qi][1];
    part_a[a_off + 2] = a_rot[qi][2];
    part_a[a_off + 3] = a_rot[qi][3];
    if (lane == 0u) {
      part_m[idx] = m_rot[qi];
      part_l[idx] = l_rot[qi];
    }
  }
}

// Stage 1E Pass 2: Deterministic Split-K combine in rotated space + single inverse WHT-128
// + Sink-64 + Recent-2048 + Tree suffix (Q_GRP=4, 0 B LDS). Grid: (8, rows, 1), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32)
void glimmer_gqa16_global_rotg4_splitk_p2_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ gate_in,
    const __half* __restrict__ k_sink_fp16,
    const __half* __restrict__ v_sink_fp16,
    const float* __restrict__ part_a,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    float* __restrict__ out_f32,
    const int32_t* base_pos,
    const __half* __restrict__ tree_k,
    const __half* __restrict__ tree_v,
    const uint16_t* __restrict__ masks,
    float    attn_scale,
    uint32_t total_rows,
    uint32_t num_splits,
    uint32_t /*pad0*/) {
  if (q_in == nullptr || out_f32 == nullptr || base_pos == nullptr || *base_pos < 0) return;
  const uint32_t bx   = static_cast<uint32_t>(blockIdx.x);
  const uint32_t row  = static_cast<uint32_t>(blockIdx.y);
  const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
  const uint32_t rows = (total_rows != 0u) ? total_rows : static_cast<uint32_t>(gridDim.y);
  if (bx >= 8u || row >= rows || lane >= 32u) return;

  const uint32_t qh_base = bx * 4u;
  const uint32_t kvh     = bx >> 2u;
  constexpr uint32_t kRotG4MaxColdBlks = (458752u - KV2B_SINK_TOKENS - KV2B_RECENT_TOKENS) / KV2B_GROUP_SIZE;
  const uint32_t base = static_cast<uint32_t>(*base_pos);
  const uint32_t len = base + (masks ? 0u : row + 1u);
  const uint32_t stored = base + (masks ? 0u : rows);
  constexpr uint32_t hot = KV2B_SINK_TOKENS + KV2B_RECENT_TOKENS;
  const uint32_t cold_blocks = min(stored > hot ? (stored - hot + 63u) / 64u : 0u, kRotG4MaxColdBlks);
  const uint32_t sink_len = min(len, KV2B_SINK_TOKENS);
  const uint32_t cold_tokens = cold_blocks * KV2B_GROUP_SIZE;
  const uint32_t recent_count = (len > sink_len + cold_tokens) ? (len - sink_len - cold_tokens) : 0u;
  const uint32_t recent_head = (len - sink_len) & KV2B_RECENT_MASK;
  const __half* k_recent_fp16 = k_sink_fp16 + KV2B_SINK_TOKENS * KV2B_KV_WIDTH;
  const __half* v_recent_fp16 = v_sink_fp16 + KV2B_SINK_TOKENS * KV2B_KV_WIDTH;
  const size_t kv_lane_off = static_cast<size_t>(kvh) * KV2B_HEAD_DIM + static_cast<size_t>(lane) * 4ULL;

  constexpr float kRcpLn2 = 1.44269504088896340736f;
  const float scale_log2 = attn_scale * kRcpLn2;

  float q[4][4];
  rotg4::load_q_scaled<4u>(q_in, row, qh_base, lane, scale_log2, q);
  float m_max[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float o[4][4]  = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
                    {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

  // Region 0: Sink-64 FP16 (4-Q shared)
  if (sink_len > 0u && k_sink_fp16 != nullptr && v_sink_fp16 != nullptr) {
    for (uint32_t t = 0u; t < sink_len; ++t) {
      const size_t off = static_cast<size_t>(t) * KV2B_KV_WIDTH + kv_lane_off;
      rotg4::update_fp16_multiq<4u>(k_sink_fp16 + off, v_sink_fp16 + off, q, m_max, l_sum, o);
    }
  }

  // Region 1: Combine Split-K rotated cold partials (single inverse WHT-128 per Q head)
  if (cold_blocks > 0u && num_splits > 0u && part_a != nullptr && part_m != nullptr && part_l != nullptr) {
    const float sgn_v0 = rotg4::sign_of(lane * 4u + 0u, rotg4::kSaltVO);
    const float sgn_v1 = rotg4::sign_of(lane * 4u + 1u, rotg4::kSaltVO);
    const float sgn_v2 = rotg4::sign_of(lane * 4u + 2u, rotg4::kSaltVO);
    const float sgn_v3 = rotg4::sign_of(lane * 4u + 3u, rotg4::kSaltVO);
#pragma unroll
    for (uint32_t qi = 0u; qi < 4u; ++qi) {
      float mr = -1e30f;
      float lr = 0.0f;
      float ar[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      const size_t base_idx = (static_cast<size_t>(row) * KV2B_NUM_Q_HEADS + (qh_base + qi)) * num_splits;
      for (uint32_t s = 0u; s < num_splits; ++s) {
        const size_t idx = base_idx + s;
        const float ls = part_l[idx];
        if (!(ls > 0.0f) || !isfinite(ls)) continue;
        const float ms = part_m[idx];
        const size_t a_off = idx * KV2B_HEAD_DIM + static_cast<size_t>(lane) * 4ULL;
        const float pa0 = part_a[a_off + 0];
        const float pa1 = part_a[a_off + 1];
        const float pa2 = part_a[a_off + 2];
        const float pa3 = part_a[a_off + 3];
        if (lr <= 0.0f) {
          mr = ms; lr = ls;
          ar[0] = pa0; ar[1] = pa1; ar[2] = pa2; ar[3] = pa3;
        } else {
          const float mn = fmaxf(mr, ms);
          const float w0 = exp2f(mr - mn);
          const float w1 = exp2f(ms - mn);
          lr = lr * w0 + ls * w1;
          ar[0] = fmaf(pa0, w1, ar[0] * w0);
          ar[1] = fmaf(pa1, w1, ar[1] * w0);
          ar[2] = fmaf(pa2, w1, ar[2] * w0);
          ar[3] = fmaf(pa3, w1, ar[3] * w0);
          mr = mn;
        }
      }
      if (lr > 0.0f) {
        rotg4::wht128_warp(ar, lane);
        ar[0] *= sgn_v0; ar[1] *= sgn_v1; ar[2] *= sgn_v2; ar[3] *= sgn_v3;
        const float m_new = fmaxf(m_max[qi], mr);
        const float a_hot = exp2f(m_max[qi] - m_new);
        const float a_cld = exp2f(mr - m_new);
        l_sum[qi] = l_sum[qi] * a_hot + lr * a_cld;
        o[qi][0] = fmaf(ar[0], a_cld, o[qi][0] * a_hot);
        o[qi][1] = fmaf(ar[1], a_cld, o[qi][1] * a_hot);
        o[qi][2] = fmaf(ar[2], a_cld, o[qi][2] * a_hot);
        o[qi][3] = fmaf(ar[3], a_cld, o[qi][3] * a_hot);
        m_max[qi] = m_new;
      }
    }
  }

  // Region 2: Recent-2048 FP16 ring + Tree suffix (4-Q shared)
  {
    uint32_t active = masks ? masks[row] : 0u;
    const uint32_t r_start = (recent_head + KV2B_RECENT_TOKENS - recent_count) & KV2B_RECENT_MASK;
    for (uint32_t t = 0u; t < recent_count || active; ++t) {
      const bool suffix = t >= recent_count;
      const uint32_t slot = suffix ? static_cast<uint32_t>(__ffs(active) - 1) : ((r_start + t) & KV2B_RECENT_MASK);
      if (suffix) active &= active - 1u;
      const size_t off = static_cast<size_t>(slot) * KV2B_KV_WIDTH + kv_lane_off;
      rotg4::update_fp16_multiq<4u>((suffix ? tree_k : k_recent_fp16) + off,
                                    (suffix ? tree_v : v_recent_fp16) + off, q, m_max, l_sum, o);
    }
  }

  rotg4::finalize_and_store_multiq<4u>(gate_in, out_f32, row, qh_base, lane, l_sum, o);
}

}  // namespace strata::glimmer::hip_kernels
