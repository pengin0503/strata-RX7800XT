#pragma once
// ============================================================================
// Muse Glimmer 1.5-30B — RDNA3 (gfx1101) WMMA FlashAttention-2 Prefill (W12)
//
// BM=16 queries x BN=16 keys, D=128, 4 Wave32 (128 threads):
//   - Each CTA handles 4 Q-heads of the same KV-head (16:1 GQA) sharing the
//     staged K/V tiles in LDS.
//   - Score GEMM  : S^T[16 keys][16 queries] = K[16][128] * Q^T[128][16]
//   - Value GEMM  : O^T[16 dims][16 queries] = V^T[16][16]  * P^T[16][16]
//   - Per-lane softmax state is a single (m, l) pair (query column = lane&15)
//     with one peer-lane XOR-16 exchange for the row reduction.
//   - P fragment is assembled in registers (no score/P LDS round trip).
//   - LDS 27,904 B <= 32 KiB -> 2 CTAs/CU (8 waves/CU).
//   - Supports FP16 KV (SWA / Global) and Q8_0 KV (136 B/head).
//   - Epilogue stages 16x32 f32 blocks into the freed s_Q region and emits
//     out_f32 / out_f16 and fused INT8 + scale (for IQ3 i8-WMMA).
//
// Opt-in: STRATA_GLIMMER_SWA_WMMA_PREFILL / STRATA_GLIMMER_GLOBAL_Q8_WMMA.
// ============================================================================

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(STRATA_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif

#include "strata/core/hip_wave32_primitives.cuh"
#include "glimmer_device_common.cuh"

namespace strata::glimmer::df2_hip::w12 {

using half16_t_w12 = strata::glimmer::hip_common::gfx_half16_t;
using float8_t_w12 = float __attribute__((ext_vector_type(8)));

inline constexpr int kW12Rows = 16;
inline constexpr int kW12Dim = 128;
inline constexpr int kW12QStride = 136;   // 128 + 8 halfs padding (conflict-free frag loads)
inline constexpr int kW12VStride = 24;    // 16 + 8 halfs padding (conflict-free uint4 reads)
inline constexpr int kW12KStride = 136;
inline constexpr int kW12KeyTile = 16;
inline constexpr float kW12Scale =
    0.08838834764831845f * 1.44269504088896340736f;  // (1/sqrt(128)) * log2(e)
inline constexpr float kW12Log2E = 1.44269504088896340736f;

__device__ __forceinline__ uint32_t pack_half2_bits(float a, float b) {
  union {
    __half2 h2;
    uint32_t u;
  } tmp;
  tmp.h2 = __floats2half2_rn(a, b);
  return tmp.u;
}

template <bool Q8KV>
__device__ __forceinline__ void load_kv_tile(
    int tid,
    int slot_base,
    int tile_len,
    int kvh,
    const uint16_t* __restrict__ k_cache_f16,
    const uint16_t* __restrict__ v_cache_f16,
    const uint8_t* __restrict__ k_cache_q8,
    const uint8_t* __restrict__ v_cache_q8,
    _Float16 (*s_K)[kW12KStride],
    _Float16 (*s_VT)[kW12VStride]) {
  // --- K tile: row-major [16 keys][136 halfs] ---
  {
    const int r = tid >> 3;   // 0..15 key row
    const int c = tid & 7;    // 0..7 chunk of 16 dims
    uint4 lo = make_uint4(0, 0, 0, 0);
    uint4 hi4 = make_uint4(0, 0, 0, 0);
    if (r < tile_len) {
      const int slot = slot_base + r;
      if constexpr (Q8KV) {
        const uint8_t* head = k_cache_q8 +
            (static_cast<size_t>(slot) * 2ULL + static_cast<size_t>(kvh)) * 136ULL;
        const float dk = __half2float(__ushort_as_half(
            *reinterpret_cast<const uint16_t*>(head + (c >> 1) * 2)));
        const uint32_t* qw = reinterpret_cast<const uint32_t*>(head + 8 + c * 16);
        uint32_t wv[8];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const uint32_t word = qw[w];
#pragma unroll
          for (int b = 0; b < 2; ++b) {
            const int s = b * 16;
            const float v0 = dk * static_cast<float>(static_cast<int8_t>((word >> (s + 0)) & 0xFFU));
            const float v1 = dk * static_cast<float>(static_cast<int8_t>((word >> (s + 8)) & 0xFFU));
            wv[w * 2 + b] = pack_half2_bits(v0, v1);
          }
        }
        lo = make_uint4(wv[0], wv[1], wv[2], wv[3]);
        hi4 = make_uint4(wv[4], wv[5], wv[6], wv[7]);
      } else {
        const uint16_t* src = k_cache_f16 +
            (static_cast<size_t>(slot) * 2ULL + static_cast<size_t>(kvh)) * 128ULL;
        lo = *reinterpret_cast<const uint4*>(src + c * 8);
        hi4 = *reinterpret_cast<const uint4*>(src + 64 + c * 8);
      }
    }
    if constexpr (Q8KV) {
      // Q8 loader uses 16-dim chunks (c*16) of 16 halfs each.
      *reinterpret_cast<uint4*>(&s_K[r][c * 16]) = lo;
      *reinterpret_cast<uint4*>(&s_K[r][c * 16 + 8]) = hi4;
    } else {
      *reinterpret_cast<uint4*>(&s_K[r][c * 8]) = lo;
      *reinterpret_cast<uint4*>(&s_K[r][64 + c * 8]) = hi4;
    }
  }
  // --- V tile transposed [128 dims][24 halfs] (keys 0..15 stored contiguously) ---
  {
    const int d = tid;  // 0..127
    uint32_t pw[8];
#pragma unroll
    for (int w = 0; w < 8; ++w) pw[w] = 0;
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      uint32_t vbits = 0;
      if (r < tile_len) {
        const int slot = slot_base + r;
        if constexpr (Q8KV) {
          const uint8_t* head = v_cache_q8 +
              (static_cast<size_t>(slot) * 2ULL + static_cast<size_t>(kvh)) * 136ULL;
          const float dv = __half2float(__ushort_as_half(
              *reinterpret_cast<const uint16_t*>(head + (d >> 5) * 2)));
          const int8_t qv = static_cast<int8_t>(head[8 + d]);
          vbits = __half_as_ushort(__float2half(dv * static_cast<float>(qv)));
        } else {
          vbits = v_cache_f16[
              (static_cast<size_t>(slot) * 2ULL + static_cast<size_t>(kvh)) * 128ULL + d];
        }
      }
      if (r & 1) pw[r >> 1] |= (vbits << 16);
      else       pw[r >> 1] = vbits;
    }
    *reinterpret_cast<uint4*>(&s_VT[d][0]) = make_uint4(pw[0], pw[1], pw[2], pw[3]);
    *reinterpret_cast<uint4*>(&s_VT[d][8]) = make_uint4(pw[4], pw[5], pw[6], pw[7]);
  }
}

template <bool Q8KV>
__global__ void __launch_bounds__(128, 2) w12_gqa_attn_prefill_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ Gate,
    const uint16_t* __restrict__ k_cache_f16,
    const uint16_t* __restrict__ v_cache_f16,
    const uint8_t* __restrict__ k_cache_q8,
    const uint8_t* __restrict__ v_cache_q8,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int M,
    int start_pos,
    int is_swa,
    int swa_window,
    int kv_cap,
    const int32_t* __restrict__ d_pos_ptr,
    int8_t* __restrict__ out_q8,
    float* __restrict__ out_q8_scale) {
  __shared__ __align__(16) _Float16 s_Q[4][kW12Rows][kW12QStride];  // 17,408 B
  __shared__ __align__(16) _Float16 s_K[kW12Rows][kW12KStride];      //  4,352 B
  __shared__ __align__(16) _Float16 s_VT[kW12Dim][kW12VStride];      //  6,144 B

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;          // 0..3
  const int lane = tid & 31;          // 0..31
  const int l16 = lane & 15;          // query column / row-in-tile
  const int hi = lane >> 4;           // 0 or 1
  const int qh_group = static_cast<int>(blockIdx.x);  // 0..7
  const int m_base = static_cast<int>(blockIdx.y) * kW12Rows;
  const int cur_m = (m_base + kW12Rows <= M) ? kW12Rows : (M - m_base);
  if (cur_m <= 0) return;
  const int qh = qh_group * 4 + wave;
  const int kvh = qh >> 4;

  const int base_pos = d_pos_ptr ? *d_pos_ptr : start_pos;
  const int max_q_pos = base_pos + m_base + cur_m - 1;
  if (max_q_pos < 0) return;
  if (is_swa && (kv_cap <= 0 || swa_window <= 0)) return;

  const int q_min_pos = base_pos + m_base;
  const int k_min = (is_swa && q_min_pos >= swa_window) ? (q_min_pos - swa_window + 1) : 0;
  int k_limit = max_q_pos;
  if (!is_swa && k_limit >= kv_cap) k_limit = kv_cap - 1;
  const int k_start_loop = k_min;
  if (k_start_loop > k_limit) return;

  // --- Stage Q tile [16 rows][128 dims] as FP16 into per-wave LDS ---
  const uint2 zero_u2 = make_uint2(0, 0);
#pragma unroll
  for (int r = 0; r < kW12Rows; ++r) {
    uint2 packed = zero_u2;
    if (r < cur_m) {
      const size_t off =
          (static_cast<size_t>(m_base + r) * 32ULL + static_cast<size_t>(qh)) * 128ULL +
          static_cast<size_t>(lane * 4);
      const float4 qv = *reinterpret_cast<const float4*>(Q + off);
      packed.x = pack_half2_bits(qv.x, qv.y);
      packed.y = pack_half2_bits(qv.z, qv.w);
    }
    *reinterpret_cast<uint2*>(&s_Q[wave][r][lane * 4]) = packed;
  }

  // --- Query row metadata for this lane (query index = l16) ---
  int qpos = base_pos + m_base + l16;
  if (!is_swa && qpos >= kv_cap) qpos = kv_cap - 1;
  const bool q_active = (l16 < cur_m) && (qpos >= 0);

  float m_prev = -1e30f;
  float l_sum = 0.0f;
  float8_t_w12 o_acc[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) o_acc[j] = float8_t_w12{0.0f, 0.0f, 0.0f, 0.0f,
                                                     0.0f, 0.0f, 0.0f, 0.0f};

  // General wrap-safe run loop: avoids per-key '%' inside load_kv_tile while
  // remaining strictly in-bounds even if total_keys > kv_cap.
  int k_cur = k_start_loop;
  int slot_cur = is_swa ? (k_start_loop % kv_cap) : k_start_loop;
  while (k_cur <= k_limit) {
    const int rem = k_limit - k_cur + 1;
    const int run_keys = (is_swa && slot_cur + rem > kv_cap) ? (kv_cap - slot_cur) : rem;
    const int r_end = k_cur + run_keys - 1;
    for (int k_start = k_cur, slot_base = slot_cur;
         k_start <= r_end;
         k_start += kW12KeyTile, slot_base += kW12KeyTile) {
      const int tile_len = (r_end - k_start + 1 < kW12KeyTile)
                               ? (r_end - k_start + 1) : kW12KeyTile;
      load_kv_tile<Q8KV>(tid, slot_base, tile_len, kvh,
                         k_cache_f16, v_cache_f16, k_cache_q8, v_cache_q8, s_K, s_VT);
      __syncthreads();

    // --- Score GEMM: S^T = K tile x Q^T (16x128 * 128x16) ---
    // Two independent accumulator chains halve the WMMA latency exposure.
    float8_t_w12 s_acc0 = float8_t_w12{0.0f, 0.0f, 0.0f, 0.0f,
                                       0.0f, 0.0f, 0.0f, 0.0f};
    float8_t_w12 s_acc1 = float8_t_w12{0.0f, 0.0f, 0.0f, 0.0f,
                                       0.0f, 0.0f, 0.0f, 0.0f};
    const _Float16* krow = &s_K[l16][0];
    const _Float16* qrow = &s_Q[wave][l16][0];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const half16_t_w12 a0 = strata::glimmer::hip_common::load_half16_lds(krow + (2 * ks) * 16);
      const half16_t_w12 b0 = strata::glimmer::hip_common::load_half16_lds(qrow + (2 * ks) * 16);
      s_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, s_acc0);
      const half16_t_w12 a1 = strata::glimmer::hip_common::load_half16_lds(krow + (2 * ks + 1) * 16);
      const half16_t_w12 b1 = strata::glimmer::hip_common::load_half16_lds(qrow + (2 * ks + 1) * 16);
      s_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, s_acc1);
    }
    float8_t_w12 s_acc;
#pragma unroll
    for (int e = 0; e < 8; ++e) s_acc[e] = s_acc0[e] + s_acc1[e];

    // --- Online softmax over the 16-key tile (key = 2*e + hi) ---
    const bool whole = (cur_m == kW12Rows) && (tile_len == kW12KeyTile) &&
                       (k_start >= 0) && (k_start + kW12KeyTile - 1 <= q_min_pos) &&
                       (!is_swa || (k_start > max_q_pos - swa_window));
    float sc[8];
    float local_max = -1e30f;
    if (whole) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float raw = s_acc[e];
        const float v = isfinite(raw) ? raw * kW12Scale : -1e30f;
        sc[e] = v;
        local_max = fmaxf(local_max, v);
      }
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int key_idx = 2 * e + hi;
        const int kp = k_start + key_idx;
        const bool vis = q_active && (key_idx < tile_len) && (kp >= 0) && (kp <= qpos) &&
                         (!is_swa || (kp > qpos - swa_window));
        const float raw = s_acc[e];
        const float v = (vis && isfinite(raw)) ? raw * kW12Scale : -1e30f;
        sc[e] = v;
        local_max = fmaxf(local_max, v);
      }
    }
    const float peer_max = strata::core::wave32_shfl_xor_f32<16>(local_max);
    const float row_max = fmaxf(local_max, peer_max);
    const float m_new = fmaxf(m_prev, row_max);
    const float d_old = m_prev - m_new;
    const float alpha = (isfinite(d_old) && d_old > -126.0f) ? exp2f(d_old) : 0.0f;

    float p[8];
    float p_sum = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float d_cur = sc[e] - m_new;
      const float pe = (isfinite(d_cur) && d_cur > -126.0f) ? exp2f(d_cur) : 0.0f;
      p[e] = pe;
      p_sum += pe;
    }
    const float peer_psum = strata::core::wave32_shfl_xor_f32<16>(p_sum);
    l_sum = l_sum * alpha + (p_sum + peer_psum);
    m_prev = m_new;

    if (!__all(alpha == 1.0f)) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int e = 0; e < 8; ++e) o_acc[j][e] *= alpha;
      }
    }

    // --- Assemble P^T B-fragment (key order 0..15 for query = l16) ---
    // Pack this lane's 8 probabilities into 4 half2 words and exchange the
    // peer lane's 4 words once (4 shuffles instead of 8 float shuffles).
    union {
      half16_t_w12 h;
      uint32_t u[8];
    } pf;
    uint32_t own_w[4];
    uint32_t peer_w[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      own_w[w] = pack_half2_bits(p[2 * w], p[2 * w + 1]);
      peer_w[w] = strata::core::wave32_shfl_xor_u32<16>(own_w[w]);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const uint32_t own_pair = own_w[e >> 1];
      const uint32_t own_half = (e & 1) ? (own_pair >> 16) : (own_pair & 0xFFFFU);
      const uint32_t peer_pair = peer_w[e >> 1];
      const uint32_t peer_half = (e & 1) ? (peer_pair >> 16) : (peer_pair & 0xFFFFU);
      pf.u[e] = (hi == 0) ? (own_half | (peer_half << 16))
                          : (peer_half | (own_half << 16));
    }

    // --- Value GEMM: O^T[16 dims][16 queries] += V^T[16 dims][16 keys] * P^T ---
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const half16_t_w12 va = strata::glimmer::hip_common::load_half16_lds(&s_VT[16 * j + l16][0]);
      o_acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va, pf.h, o_acc[j]);
    }
      __syncthreads();
    }
    k_cur += run_keys;
    slot_cur = 0;
  }

  // --- Epilogue: stage 16x32 blocks in the freed s_Q region, then row-major store ---
  const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
  float* s_out = reinterpret_cast<float*>(&s_Q[0][0][0]);  // [4][16][36] floats = 9,216 B

#pragma unroll
  for (int blk = 0; blk < 4; ++blk) {
#pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
      const int j = 2 * blk + jj;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int dl = jj * 16 + 2 * e + hi;
        s_out[(wave * 16 + l16) * 36 + dl] = o_acc[j][e] * inv_l;
      }
    }
    __syncthreads();

    const int row = lane >> 1;  // 0..15
    const int seg = lane & 1;   // 0..1 (16 dims each -> 32-dim block)
    if (row < cur_m) {
      const int m = m_base + row;
      const int d0 = blk * 32 + seg * 16;
      const size_t q_off =
          (static_cast<size_t>(m) * 32ULL + static_cast<size_t>(qh)) * 128ULL +
          static_cast<size_t>(d0);
      const float* so = &s_out[(wave * 16 + row) * 36 + seg * 16];
      float y[16];
      if (Gate != nullptr) {
        const float4* g4p = reinterpret_cast<const float4*>(Gate + q_off);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float4 g4 = g4p[k];
          const float gs[4] = {g4.x, g4.y, g4.z, g4.w};
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int t = k * 4 + j;
            const float sig = 1.0f / (1.0f + exp2f(-gs[j] * kW12Log2E));
            y[t] = so[t] * sig;
          }
        }
      } else {
#pragma unroll
        for (int t = 0; t < 16; ++t) {
          y[t] = so[t];
        }
      }
      if (out_f32) {
        float* dst = out_f32 + q_off;
#pragma unroll
        for (int t = 0; t < 16; t += 4) {
          *reinterpret_cast<float4*>(dst + t) = make_float4(y[t], y[t + 1], y[t + 2], y[t + 3]);
        }
      }
      if (out_f16) {
        uint32_t w[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) w[t] = pack_half2_bits(y[2 * t], y[2 * t + 1]);
        uint16_t* dst = out_f16 + q_off;
        *reinterpret_cast<uint4*>(dst) = make_uint4(w[0], w[1], w[2], w[3]);
        *reinterpret_cast<uint4*>(dst + 8) = make_uint4(w[4], w[5], w[6], w[7]);
      }
      if (out_q8 && out_q8_scale) {
        float amax = 0.0f;
#pragma unroll
        for (int t = 0; t < 16; ++t) amax = fmaxf(amax, fabsf(y[t]));
        const float peer = strata::core::wave32_shfl_xor_f32<1>(amax);
        amax = fmaxf(amax, peer);
        const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int8_t* qdst = out_q8 + q_off;
#pragma unroll
        for (int t = 0; t < 16; ++t) {
          int q = __float2int_rn(y[t] * id);
          q = q < -127 ? -127 : (q > 127 ? 127 : q);
          qdst[t] = static_cast<int8_t>(q);
        }
        if (seg == 0) {
          out_q8_scale[(static_cast<size_t>(qh) * 4ULL + static_cast<size_t>(blk)) *
                           static_cast<size_t>(M) +
                       static_cast<size_t>(m)] = d;
        }
      }
    }
    __syncthreads();
  }
}

}  // namespace strata::glimmer::df2_hip::w12

// Next-Gen RX 7800 XT Tracks #1 (MX-Q8_K), #3 (tree32 lockstep), #6 (WMMA GQA-16 verify)
#include "glimmer_mx_q8k_gfx1101.hpp"
#include "glimmer_wmma_gqa16_verify_gfx1101.hpp"
#include "glimmer_tree32_lockstep_gfx1101.hpp"
