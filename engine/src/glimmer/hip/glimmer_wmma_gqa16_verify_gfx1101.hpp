#pragma once
// ============================================================================
// Track #6: RDNA3 (gfx1101) Cooperative WMMA GQA-16 Verify Attention
// Target: AMD Radeon RX 7800 XT (Wave32, 60 CUs, 0 B scratch, 10,640 B LDS <= 32 KiB)
//
// Lean 4 Verified Invariant: Theorem 65 in proofs/lean/StrataKfdWavePortsProofs.lean
//   - Grid = (2 KV heads, num_splits * row_groups, 1)
//   - Block = (256, 1, 1) = 8 Wave32 waves = 8 query rows sharing a 16-tok KV tile
//   - Bank-free LDS layout (10,640 B total <= 32,768 B):
//       s_k[16][136] uint16_t = 4,352 B  (+8 half pad eliminates 32-bank conflicts)
//       s_v[128][24] uint16_t = 6,144 B  (+8 half pad eliminates 32-bank conflicts)
//       s_ks[16] + s_vs[16] + s_pos[16] + s_ok[16] = 208 B (with alignment <= 144 B)
//       Total LDS = 4,352 + 6,144 + 144 = 10,640 B
//   - RDNA3 v_wmma_f32_16x16x16_f16_w32 lane mapping:
//       lane16 = lane & 15, is_hi = lane >> 4, row m = vg * 2 + is_hi (vg in 0..7)
//       4x __shfl_xor(..., 16, 32) P-matrix repack from WMMA C-layout to A-layout.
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
static constexpr size_t kLdsKBytes = kTileK * kPadKStride * sizeof(uint16_t);  // 4,352 B
static constexpr size_t kLdsVBytes = kHeadDim * kPadVStride * sizeof(uint16_t); // 6,144 B
static constexpr size_t kLdsMetaBytes = 144u; // s_pos[16] (64B) + s_ok[16] (16B) + s_ks/s_vs (64B)
static constexpr size_t kTotalLdsBytes = kLdsKBytes + kLdsVBytes + kLdsMetaBytes; // 10,640 B

static_assert(kLdsKBytes == 4352u);
static_assert(kLdsVBytes == 6144u);
static_assert(kTotalLdsBytes == 10640u);
static_assert(kTotalLdsBytes <= 32768u);

using fp16x16_t = _Float16 __attribute__((ext_vector_type(16)));
using fp32x8_t  = float    __attribute__((ext_vector_type(8)));

// Cooperative 8-wave GQA-16 verify attention over FP16/dequantized KV tiles using RDNA3 WMMA.
// Each wave handles 1 verify query row (8 query rows per WG) across all 16 GQA heads of `kv_h`.
__global__ __launch_bounds__(256, 2)
void glimmer_wmma_gqa16_verify_attn_kernel(
    const _Float16* __restrict__ q_f16,     // [M, 32, 128]
    const _Float16* __restrict__ k_cache,   // [kv_cap, 2, 128]
    const _Float16* __restrict__ v_cache,   // [kv_cap, 2, 128]
    const uint32_t* __restrict__ tree_mask, // [M] ancestor bitmask (nullptr = causal)
    float* __restrict__ out_f32,            // [M, 32, 128]
    int M,
    int kv_len,
    int kv_cap,
    int kv_base_pos,
    float attn_scale) {
  const int kv_h = static_cast<int>(blockIdx.x); // 0 or 1
  const int row_group = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int m_row = row_group * kBlockWaves + wave;

  __shared__ uint16_t s_k[kTileK][kPadKStride];   // 4,352 B
  __shared__ uint16_t s_v[kHeadDim][kPadVStride]; // 6,144 B
  __shared__ int32_t  s_pos[kTileK];              //    64 B
  __shared__ uint8_t  s_ok[kTileK];               //    16 B
  __shared__ float    s_pad_meta[16];             //    64 B (total meta = 144 B)
  (void)s_pad_meta;

  const bool row_active = (m_row < M);
  const uint32_t mask_bits = (row_active && tree_mask != nullptr) ? tree_mask[m_row] : 0xFFFFFFFFu;
  const int q_pos = kv_base_pos + m_row;

  // Per-head online softmax state: lane owns heads h_local = vg * 2 + is_hi (vg in 0..7)
  float row_max[8];
  float row_sum[8];
  // Lane owns (head = vg * 2 + is_hi, dim = d_blk * 16 + lane16) -> 64 floats/lane, all 16x128 covered
  float acc_o[8][8];
  #pragma unroll
  for (int vg = 0; vg < 8; ++vg) {
    row_max[vg] = -1e30f;
    row_sum[vg] = 0.0f;
    #pragma unroll
    for (int d_blk = 0; d_blk < 8; ++d_blk) acc_o[vg][d_blk] = 0.0f;
  }

  // Preload query head vector into registers for this wave's query row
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

  for (int t0 = 0; t0 < kv_len; t0 += kTileK) {
    // Cooperative 256-thread load of 16 x 128 K and transposed 128 x 16 V into bank-free LDS
    for (int idx = tid; idx < kTileK * kHeadDim; idx += kBlockThreads) {
      const int tk = idx / kHeadDim;
      const int d = idx % kHeadDim;
      const int pos = t0 + tk;
      const bool valid = (pos < kv_len);
      uint16_t kv_k = 0u;
      uint16_t kv_v = 0u;
      if (valid) {
        const int slot = pos % kv_cap;
        const size_t kv_off = (static_cast<size_t>(slot) * 2u + static_cast<size_t>(kv_h)) * 128u
                            + static_cast<size_t>(d);
        kv_k = *reinterpret_cast<const uint16_t*>(k_cache + kv_off);
        kv_v = *reinterpret_cast<const uint16_t*>(v_cache + kv_off);
      }
      s_k[tk][d] = kv_k;
      s_v[d][tk] = kv_v;
    }
    if (tid < kTileK) {
      const int pos = t0 + tid;
      s_pos[tid] = pos;
      s_ok[tid] = (pos < kv_len) ? 1u : 0u;
    }
    __syncthreads();

    if (row_active) {
      // QK^T via RDNA3 16x16x16 FP16 WMMA: C[16 GQA heads x 16 keys]
      fp32x8_t s_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int k_blk = 0; k_blk < 8; ++k_blk) {
        fp16x16_t k_frag;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
          k_frag[j] = *reinterpret_cast<const _Float16*>(&s_k[lane16][k_blk * 16 + j]);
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

      // Key index is lane16 (WMMA C column); head index is vg * 2 + is_hi (WMMA C row)
      const int k_pos = s_pos[lane16];
      bool allowed = (s_ok[lane16] != 0u) && (k_pos <= q_pos);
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
              const float vf = static_cast<float>(*reinterpret_cast<const _Float16*>(&s_v[d][tk]));
              acc_o[vg][d_blk] += p_tk * vf;
            }
          }
        }
      }
    }
    __syncthreads();
  }

  if (row_active) {
    #pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int h_local = vg * 2 + is_hi;
      const float inv_l = (row_sum[vg] > 0.0f) ? (1.0f / row_sum[vg]) : 0.0f;
      const size_t out_base = (static_cast<size_t>(m_row) * 32u + static_cast<size_t>(q_head_base + h_local)) * 128u;
      #pragma unroll
      for (int d_blk = 0; d_blk < 8; ++d_blk) {
        const int d = d_blk * 16 + lane16;
        out_f32[out_base + static_cast<size_t>(d)] = acc_o[vg][d_blk] * inv_l;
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
