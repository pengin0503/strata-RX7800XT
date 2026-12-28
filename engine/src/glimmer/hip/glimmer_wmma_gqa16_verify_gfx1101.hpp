#pragma once
// ============================================================================
// Track #6: RDNA3 (gfx1101) Cooperative WMMA GQA-16 Verify Attention
// Target: AMD Radeon RX 7800 XT (Wave32, 60 CUs, 0 B scratch, 21,216 B LDS <= 32 KiB)
//
// Patched with Citri PR #22 single-barrier double-buffered K-loop + post-K-loop
// wave-0 layout_probe (qNaN 0x7fc00000u poison on WMMA C-layout mismatch).
//   - Grid  = (2 KV heads, row_groups, 1)
//   - Block = (256, 1, 1) = 8 Wave32 waves = 8 query rows sharing a 16-tok KV tile
//   - Static LDS (21,216 B total <= 32,768 B):
//       s_k[2][16][136] uint16_t  =  8,704 B (+8 half pad, bank-free)
//       s_v[2][128][24] uint16_t  = 12,288 B (+8 half pad, bank-free)
//       s_pos[2][16]    int32_t   =    128 B
//       s_ok[2][16]     uint8_t   =     32 B
//       s_probe[16]     uint32_t  =     64 B (post-K-loop wave-0 diagnostic)
//       Total                     = 21,216 B (42 x 512B GFX11 granules)
//   - __syncthreads(): 1 textual, ceil(kv_len / 16) dynamic (down from 2x)
// ============================================================================

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>

namespace strata::glimmer::nextgen::wmma_gqa16 {

static constexpr int kTileK = 16;
static constexpr int kHeadDim = 128;
static constexpr int kGqaGroup = 16;
static constexpr int kBlockWaves = 8;
static constexpr int kBlockThreads = 256;
static constexpr int kPadKStride = 136; // 128 + 8 half pad -> bank-free on RDNA3 32-bank LDS
static constexpr int kPadVStride = 24;  // 16 + 8 half pad -> bank-free on RDNA3 32-bank LDS
static constexpr int kPingPongStages = 2;

static constexpr size_t kLdsKBytes     = kPingPongStages * kTileK * kPadKStride * sizeof(uint16_t);   //  8,704 B
static constexpr size_t kLdsVBytes     = kPingPongStages * kHeadDim * kPadVStride * sizeof(uint16_t); // 12,288 B
static constexpr size_t kLdsPosBytes   = kPingPongStages * kTileK * sizeof(int32_t);                  //    128 B
static constexpr size_t kLdsOkBytes    = kPingPongStages * kTileK * sizeof(uint8_t);                  //     32 B
static constexpr size_t kLdsProbeBytes = kTileK * sizeof(uint32_t);                                   //     64 B
static constexpr size_t kTotalLdsBytes = kLdsKBytes + kLdsVBytes + kLdsPosBytes + kLdsOkBytes + kLdsProbeBytes;

static constexpr uint32_t kQuietNanBits = 0x7fc00000u;

static_assert(kLdsKBytes == 8704u);
static_assert(kLdsVBytes == 12288u);
static_assert(kLdsPosBytes == 128u);
static_assert(kLdsOkBytes == 32u);
static_assert(kLdsProbeBytes == 64u);
static_assert(kTotalLdsBytes == 21216u);
static_assert(kTotalLdsBytes <= 32768u);

using fp16x16_t = _Float16 __attribute__((ext_vector_type(16)));
using fp32x8_t  = float    __attribute__((ext_vector_type(8)));

__device__ __forceinline__ void load_kv_tile(
    int t0,
    int kv_h,
    int kv_len,
    int kv_cap,
    int tid,
    const _Float16* __restrict__ k_cache,
    const _Float16* __restrict__ v_cache,
    uint16_t s_k_buf[kTileK][kPadKStride],
    uint16_t s_v_buf[kHeadDim][kPadVStride],
    int32_t  s_pos_buf[kTileK],
    uint8_t  s_ok_buf[kTileK]) {
  for (int idx = tid; idx < kTileK * kHeadDim; idx += kBlockThreads) {
    const int tk = idx / kHeadDim;
    const int d  = idx % kHeadDim;
    const int pos = t0 + tk;
    uint16_t kv_k = 0u;
    uint16_t kv_v = 0u;
    if (pos < kv_len) {
      const int slot = pos % kv_cap;
      const size_t kv_off = (static_cast<size_t>(slot) * 2u + static_cast<size_t>(kv_h)) * 128u
                          + static_cast<size_t>(d);
      kv_k = *reinterpret_cast<const uint16_t*>(k_cache + kv_off);
      kv_v = *reinterpret_cast<const uint16_t*>(v_cache + kv_off);
    }
    s_k_buf[tk][d] = kv_k;
    s_v_buf[d][tk] = kv_v;
  }
  if (tid < kTileK) {
    const int pos = t0 + tid;
    s_pos_buf[tid] = pos;
    s_ok_buf[tid]  = (pos < kv_len) ? 1u : 0u;
  }
}

__device__ __forceinline__ bool run_wave0_layout_probe(int lane16, int is_hi) {
  fp16x16_t a_frag;
  fp16x16_t b_frag;
  #pragma unroll
  for (int j = 0; j < 16; ++j) {
    a_frag[j] = static_cast<_Float16>(0.0f);
    b_frag[j] = static_cast<_Float16>(0.0f);
  }
  a_frag[0] = static_cast<_Float16>(static_cast<float>(lane16));
  a_frag[1] = static_cast<_Float16>(1.0f);
  b_frag[0] = static_cast<_Float16>(1.0f);
  b_frag[1] = static_cast<_Float16>(static_cast<float>(lane16) * 0.03125f);

  fp32x8_t c_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#if defined(__gfx1101__) || defined(__gfx1100__) || defined(__gfx1102__)
  c_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_acc);
#else
  #pragma unroll
  for (int vg = 0; vg < 8; ++vg) {
    const int m = vg * 2 + is_hi;
    const float a0 = __shfl(static_cast<float>(a_frag[0]), m, 32);
    const float a1 = __shfl(static_cast<float>(a_frag[1]), m, 32);
    c_acc[vg] = a0 * static_cast<float>(b_frag[0]) + a1 * static_cast<float>(b_frag[1]);
  }
#endif

  bool lane_ok = true;
  #pragma unroll
  for (int vg = 0; vg < 8; ++vg) {
    const float expected = static_cast<float>(vg * 2 + is_hi)
                         + static_cast<float>(lane16) * 0.03125f;
    if (c_acc[vg] != expected) {
      lane_ok = false;
    }
  }
  return (__ballot(!lane_ok) == 0ULL);
}

__global__ __launch_bounds__(256, 1)
void glimmer_wmma_gqa16_verify_attn_kernel(
    const _Float16* __restrict__ q_f16,
    const _Float16* __restrict__ k_cache,
    const _Float16* __restrict__ v_cache,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ out_f32,
    int M,
    int kv_len,
    int kv_cap,
    int kv_base_pos,
    float attn_scale) {
  const int kv_h      = static_cast<int>(blockIdx.x);
  const int row_group = static_cast<int>(blockIdx.y);
  const int tid       = static_cast<int>(threadIdx.x);
  const int wave      = tid >> 5;
  const int lane      = tid & 31;
  const int lane16    = lane & 15;
  const int is_hi     = lane >> 4;
  const int m_row     = row_group * kBlockWaves + wave;

  __shared__ uint16_t s_k[kPingPongStages][kTileK][kPadKStride];
  __shared__ uint16_t s_v[kPingPongStages][kHeadDim][kPadVStride];
  __shared__ int32_t  s_pos[kPingPongStages][kTileK];
  __shared__ uint8_t  s_ok[kPingPongStages][kTileK];
  __shared__ uint32_t s_probe[kTileK];

  const bool row_active = (m_row < M);
  const uint32_t mask_bits = (row_active && tree_mask != nullptr) ? tree_mask[m_row] : 0xFFFFFFFFu;
  const int q_pos = kv_base_pos + m_row;

  float row_max[8];
  float row_sum[8];
  float acc_o[8][8];
  #pragma unroll
  for (int vg = 0; vg < 8; ++vg) {
    row_max[vg] = -1e30f;
    row_sum[vg] = 0.0f;
    #pragma unroll
    for (int d_blk = 0; d_blk < 8; ++d_blk) acc_o[vg][d_blk] = 0.0f;
  }

  fp16x16_t q_frag[8];
  const int q_head_base = kv_h * kGqaGroup;
  #pragma unroll
  for (int k_blk = 0; k_blk < 8; ++k_blk) {
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      if (row_active) {
        const size_t q_idx = (static_cast<size_t>(m_row) * 32u + static_cast<size_t>(q_head_base + lane16)) * 128u
                           + static_cast<size_t>(k_blk * 16 + j);
        q_frag[k_blk][j] = q_f16[q_idx];
      } else {
        q_frag[k_blk][j] = static_cast<_Float16>(0.0f);
      }
    }
  }

  if (kv_len > 0) {
    load_kv_tile(0, kv_h, kv_len, kv_cap, tid, k_cache, v_cache,
                 s_k[0], s_v[0], s_pos[0], s_ok[0]);
  }

  for (int t0 = 0, buf = 0; t0 < kv_len; t0 += kTileK, buf ^= 1) {
    __syncthreads();

    const int t_next = t0 + kTileK;
    if (t_next < kv_len) {
      const int next_buf = buf ^ 1;
      load_kv_tile(t_next, kv_h, kv_len, kv_cap, tid, k_cache, v_cache,
                   s_k[next_buf], s_v[next_buf], s_pos[next_buf], s_ok[next_buf]);
    }

    if (row_active) {
      fp32x8_t s_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int k_blk = 0; k_blk < 8; ++k_blk) {
        fp16x16_t k_frag;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
          k_frag[j] = *reinterpret_cast<const _Float16*>(&s_k[buf][lane16][k_blk * 16 + j]);
        }
#if defined(__gfx1101__) || defined(__gfx1100__) || defined(__gfx1102__)
        s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_frag[k_blk], k_frag, s_acc);
#else
        #pragma unroll
        for (int vg = 0; vg < 8; ++vg) {
          const int h_local = vg * 2 + is_hi;
          float sum = 0.0f;
          #pragma unroll
          for (int j = 0; j < 16; ++j) {
            const float qv = __shfl(static_cast<float>(q_frag[k_blk][j]), h_local, 32);
            sum += qv * static_cast<float>(k_frag[j]);
          }
          s_acc[vg] += sum;
        }
#endif
      }

      const int k_pos = s_pos[buf][lane16];
      bool allowed = (s_ok[buf][lane16] != 0u) && (k_pos <= q_pos);
      if (allowed && k_pos >= kv_base_pos && (k_pos - kv_base_pos) < 32) {
        allowed = ((mask_bits >> (k_pos - kv_base_pos)) & 1u) != 0u;
      }

      #pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const float sc = allowed ? (s_acc[vg] * attn_scale) : -1e30f;
        float tile_max = sc;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          tile_max = fmaxf(tile_max, __shfl_xor(tile_max, off, 32));
        }

        const float new_max = fmaxf(row_max[vg], tile_max);
        constexpr float kLog2E = 1.44269504088896340736f;
        const float rescale = (row_sum[vg] > 0.0f) ? exp2f((row_max[vg] - new_max) * kLog2E) : 0.0f;
        row_sum[vg] *= rescale;
        #pragma unroll
        for (int d_blk = 0; d_blk < 8; ++d_blk) acc_o[vg][d_blk] *= rescale;

        const float w = (sc > -1e20f) ? exp2f((sc - new_max) * kLog2E) : 0.0f;
        float tile_sum = w;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          tile_sum += __shfl_xor(tile_sum, off, 32);
        }
        row_sum[vg] += tile_sum;
        row_max[vg] = new_max;

        if (tile_sum > 0.0f) {
          #pragma unroll
          for (int tk = 0; tk < 16; ++tk) {
            const float p_tk = __shfl(w, (is_hi << 4) | tk, 32);
            #pragma unroll
            for (int d_blk = 0; d_blk < 8; ++d_blk) {
              const int d = d_blk * 16 + lane16;
              const float vf = static_cast<float>(*reinterpret_cast<const _Float16*>(&s_v[buf][d][tk]));
              acc_o[vg][d_blk] += p_tk * vf;
            }
          }
        }
      }
    }
  }

  // Run the 1-WMMA layout self-probe in every wave (0 extra LDS, 0 barrier)
  // so any toolchain/HW fragment layout regression poisons all 8 waves uniformly.
  const bool probe_ok = run_wave0_layout_probe(lane16, is_hi);
  if (wave == 0 && is_hi == 0) {
    s_probe[lane16] = probe_ok ? 0u : kQuietNanBits;
  }
  const bool wave_poison = !probe_ok;

  if (row_active) {
    const float qnan = __uint_as_float(kQuietNanBits);
    #pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int h_local = vg * 2 + is_hi;
      const float inv_l = (row_sum[vg] > 0.0f) ? (1.0f / row_sum[vg]) : 0.0f;
      const size_t out_base = (static_cast<size_t>(m_row) * 32u + static_cast<size_t>(q_head_base + h_local)) * 128u;
      #pragma unroll
      for (int d_blk = 0; d_blk < 8; ++d_blk) {
        const int d = d_blk * 16 + lane16;
        out_f32[out_base + static_cast<size_t>(d)] = wave_poison ? qnan : (acc_o[vg][d_blk] * inv_l);
      }
    }
  }
}

inline void launch_wmma_gqa16_verify_attn(
    const _Float16* d_q_f16,
    const _Float16* d_k_cache,
    const _Float16* d_v_cache,
    const uint32_t* d_tree_mask,
    float* d_out_f32,
    int M,
    int kv_len,
    int kv_cap,
    int kv_base_pos,
    float attn_scale,
    hipStream_t stream) {
  if (M <= 0 || kv_len <= 0 || kv_cap <= 0 || !d_q_f16 || !d_k_cache || !d_v_cache || !d_out_f32) return;
  const int row_groups = (M + kBlockWaves - 1) / kBlockWaves;
  const dim3 grid(2u, static_cast<unsigned>(row_groups), 1u);
  const dim3 block(static_cast<unsigned>(kBlockThreads), 1u, 1u);
  hipLaunchKernelGGL(glimmer_wmma_gqa16_verify_attn_kernel, grid, block, 0, stream,
                     d_q_f16, d_k_cache, d_v_cache, d_tree_mask, d_out_f32,
                     M, kv_len, kv_cap, kv_base_pos, attn_scale);
}

} // namespace strata::glimmer::nextgen::wmma_gqa16
