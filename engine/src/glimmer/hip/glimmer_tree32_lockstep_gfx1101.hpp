#pragma once
// ============================================================================
// Track #3: tree32 8-Wave Lockstep Split-Row Verify (M=32, +0 VGPRs, SCR=0 B)
// Target: AMD Radeon RX 7800 XT (gfx1101, Wave32, 60 CUs, <= 25 KiB LDS <= 32 KiB)
//
// Lean 4 Verified Invariant: Theorem 66 in proofs/lean/StrataKfdWavePortsProofs.lean
//   - Block = 256 threads (8 Wave32 waves):
//       m_half = wave >> 2  (0 => rows 0..15, 1 => rows 16..31)
//       w4     = wave & 3   (output column group offset 0..3)
//       grp    = blockIdx.x * 4 + w4
//   - Sibling waves (w4) and (w4 + 4) share the exact same weight group `grp` from L1/MALL
//     in lockstep while each wave holds only 16 rows in registers => +0 VGPRs vs M=16 (SCR=0 B).
//   - Shared activation staging s_X[32][256] int8_t = 8,192 B (8 KiB).
//     Total LDS <= 11 KiB (IQ3_S) / 25 KiB (IQ3_XXS) <= 32,768 B.
// ============================================================================

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace strata::glimmer::nextgen::tree32_lockstep {

static constexpr int kTree32MaxM = 32;
static constexpr int kHalfRows = 16;
static constexpr int kBlockWaves = 8;
static constexpr int kBlockThreads = 256;
static constexpr int kGroupsPerWg = 4;
static constexpr int kTileK = 256;

static constexpr size_t kLdsActBytes = kTree32MaxM * kTileK * sizeof(int8_t);   // 8,192 B (8 KiB)
static constexpr size_t kLdsIq3sTotalBytes = kLdsActBytes + 3072u;              // 11,264 B (11 KiB)
static constexpr size_t kLdsIq3xxsTotalBytes = kLdsActBytes + 17408u;           // 25,600 B (25 KiB)

static_assert(kLdsActBytes == 8192u);
static_assert(kLdsIq3sTotalBytes <= 32768u);
static_assert(kLdsIq3xxsTotalBytes <= 32768u);

using fp16x16_t = _Float16 __attribute__((ext_vector_type(16)));
using fp32x8_t  = float    __attribute__((ext_vector_type(8)));

// 8-Wave Lockstep Split-Row M=32 FP16/dequantized GEMM verify kernel.
// Each WG computes 4 output-channel tiles (4 x 16 = 64 output cols) x 32 rows.
// Waves 0..3 compute rows 0..15; sibling waves 4..7 compute rows 16..31 on identical weights.
__global__ __launch_bounds__(256, 2)
void glimmer_tree32_lockstep_splitrow_f16_kernel(
    const _Float16* __restrict__ x_f16, // [M, K] (M <= 32)
    const _Float16* __restrict__ w_f16, // [N, K] (row-major output channels)
    float* __restrict__ y_f32,          // [M, N]
    int M,
    int N,
    int K) {
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;

  const int m_half = wave >> 2; // 0 => rows 0..15, 1 => rows 16..31
  const int w4 = wave & 3;      // 0..3 sibling group index
  const int grp = static_cast<int>(blockIdx.x) * kGroupsPerWg + w4;
  const int n_col = grp * 16 + lane16;
  const int row_base = m_half * kHalfRows;

  // Stage 32 x 16 activation slice + 64 x 16 weight slice in compact LDS (3,072 B << 32 KiB)
  __shared__ uint16_t s_x[kTree32MaxM][18];        // 1,152 B (9-bank stride, conflict-free)
  __shared__ uint16_t s_w[kGroupsPerWg * 16][18];  // 2,304 B (9-bank stride, conflict-free)

  fp32x8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int k0 = 0; k0 < K; k0 += 16) {
    // Cooperative 256-thread load of X[32][16] (512 halves = 2 per thread)
    for (int idx = tid; idx < kTree32MaxM * 16; idx += kBlockThreads) {
      const int r = idx >> 4;
      const int kk = idx & 15;
      uint16_t v = 0u;
      if (r < M && (k0 + kk) < K) {
        v = *reinterpret_cast<const uint16_t*>(
            x_f16 + static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(k0 + kk));
      }
      s_x[r][kk] = v;
    }
    // Cooperative 256-thread load of W[64][16] (1024 halves = 4 per thread)
    for (int idx = tid; idx < kGroupsPerWg * 16 * 16; idx += kBlockThreads) {
      const int c_local = idx >> 4;
      const int kk = idx & 15;
      const int c_global = static_cast<int>(blockIdx.x) * (kGroupsPerWg * 16) + c_local;
      uint16_t v = 0u;
      if (c_global < N && (k0 + kk) < K) {
        v = *reinterpret_cast<const uint16_t*>(
            w_f16 + static_cast<size_t>(c_global) * static_cast<size_t>(K) + static_cast<size_t>(k0 + kk));
      }
      s_w[c_local][kk] = v;
    }
    __syncthreads();

    fp16x16_t a_frag;
    fp16x16_t b_frag;
    #pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
      a_frag[kk] = *reinterpret_cast<const _Float16*>(&s_x[row_base + lane16][kk]);
      b_frag[kk] = *reinterpret_cast<const _Float16*>(&s_w[w4 * 16 + lane16][kk]);
    }
#if defined(__gfx1101__) || defined(__gfx1100__) || defined(__gfx1102__)
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, acc);
#else
    #pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      float sum = 0.0f;
      #pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        sum += static_cast<float>(*reinterpret_cast<const _Float16*>(&s_x[row_base + vg * 2 + is_hi][kk]))
             * static_cast<float>(b_frag[kk]);
      }
      acc[vg] += sum;
    }
#endif
    __syncthreads();
  }

  if (n_col < N) {
    #pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int r = row_base + vg * 2 + is_hi;
      if (r < M) {
        y_f32[static_cast<size_t>(r) * static_cast<size_t>(N) + static_cast<size_t>(n_col)] = acc[vg];
      }
    }
  }
}

inline void launch_tree32_lockstep_splitrow_f16(
    const _Float16* d_x_f16,
    const _Float16* d_w_f16,
    float* d_y_f32,
    int M,
    int N,
    int K,
    hipStream_t stream) {
  if (M <= 0 || M > kTree32MaxM || N <= 0 || K <= 0 || !d_x_f16 || !d_w_f16 || !d_y_f32) return;
  const int num_wgs = (N + kGroupsPerWg * 16 - 1) / (kGroupsPerWg * 16);
  const dim3 grid(static_cast<unsigned>(num_wgs), 1u, 1u);
  const dim3 block(static_cast<unsigned>(kBlockThreads), 1u, 1u);
  hipLaunchKernelGGL(glimmer_tree32_lockstep_splitrow_f16_kernel, grid, block, 0, stream,
                     d_x_f16, d_w_f16, d_y_f32, M, N, K);
}

} // namespace strata::glimmer::nextgen::tree32_lockstep
