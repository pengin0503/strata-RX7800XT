#pragma once
// ============================================================================
// Track #1: MX-Q8_K (E3M0 3-bit per-ib32 Micro-Exponent + v_mad_i32_i24)
// Target: AMD Radeon RX 7800 XT (gfx1101, Wave32, 0 B scratch, <= 32 KiB LDS)
//
// Lean 4 Verified Invariant: Theorem 63 in proofs/lean/StrataKfdWavePortsProofs.lean
//   - Per 256-K super-block `kb`: base scale d_256[m, kb] = A[m] / (127 * 64)
//   - Per ib32 sub-block (8 sub-blocks): 3-bit exponent p[ib32] in {0..6},
//     packed as 8 x 4-bit nibbles into one uint32_t `exp_nibbles`.
//   - Effective integer scale: sc_eff = (1 + 2 * sc_nib) << p
//     sc_nib in {0..15}, p in {0..6} => sc_eff in [1, 1984] < 2^23
//   - Per-sub-block signed dot |iv| <= 32 * 127 * 29 = 117,856 < 2^23
//   - 8-sub-block accumulator |acc_i32| <= 8 * 117,856 * 1,984 = 1,870,610,432 < 2^31 - 1
//     => Strictly non-overflowing signed 24-bit multiply-add (v_mad_i32_i24).
// ============================================================================

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>

namespace strata::glimmer::nextgen::mx_q8k {

static constexpr int kSuperBlockK = 256;
static constexpr int kSubBlocks = 8;
static constexpr int kSubBlockK = 32;
static constexpr int kMaxMicroExp = 6;
static constexpr int32_t kMaxScEff = (1 + 2 * 15) << kMaxMicroExp;           // 1,984
static constexpr int32_t kMaxSubBlockDot = 32 * 127 * 29;                    // 117,856
static constexpr int32_t kMaxAccI32 = kSubBlocks * kMaxSubBlockDot * kMaxScEff; // 1,870,610,432

struct alignas(16) MxQ8KBlock256 {
  float d_256;            // A[m, kb] / (127.0f * 64.0f)
  uint32_t exp_nibbles;   // 8 x 4-bit E3M0 micro-exponents p[ib32] in {0..6}
  uint32_t pad0;
  uint32_t pad1;
  int8_t qs[kSuperBlockK]; // 256 signed int8 activations
};
static_assert(sizeof(MxQ8KBlock256) == 272, "MxQ8KBlock256 must be 16-byte aligned (272 B)");

__device__ __forceinline__ int32_t mad_i32_i24_safe(int32_t a, int32_t b, int32_t c) {
#if defined(__gfx1101__) || defined(__HIP_DEVICE_COMPILE__)
  return __mul24(a, b) + c;
#else
  return a * b + c;
#endif
}

__device__ __forceinline__ uint32_t unpack_micro_exp(uint32_t exp_nibbles, int ib32) {
  const uint32_t p = (exp_nibbles >> (ib32 * 4)) & 0x7u;
  return p > static_cast<uint32_t>(kMaxMicroExp) ? static_cast<uint32_t>(kMaxMicroExp) : p;
}

// Quantize one 256-element FP32 activation super-block into MX-Q8_K with E3M0 micro-exponents.
// Grid: (num_superblocks, M, 1), Block: (32, 1, 1) — 1 Wave32 per super-block, 0 B scratch.
__global__ __launch_bounds__(32, 16)
void glimmer_mx_q8k_quantize_f32_kernel(
    const float* __restrict__ x_f32,
    MxQ8KBlock256* __restrict__ out_blocks,
    int M,
    int K) {
  const int kb = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int num_kb = K / kSuperBlockK;
  if (m >= M || kb >= num_kb) return;

  const float* row = x_f32 + static_cast<size_t>(m) * static_cast<size_t>(K)
                   + static_cast<size_t>(kb) * kSuperBlockK;

  float val[kSubBlocks];
  float sub_amax[kSubBlocks];
  float super_amax = 0.0f;
  #pragma unroll
  for (int ib = 0; ib < kSubBlocks; ++ib) {
    val[ib] = row[ib * kSubBlockK + lane];
    const float v = fabsf(val[ib]);
    float am = v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      am = fmaxf(am, __shfl_xor(am, off, 32));
    }
    sub_amax[ib] = am;
    super_amax = fmaxf(super_amax, am);
  }

  const float d_256 = (super_amax > 0.0f) ? (super_amax / (127.0f * 64.0f)) : 0.0f;
  uint32_t exp_nibbles = 0u;
  MxQ8KBlock256& dst = out_blocks[static_cast<size_t>(m) * static_cast<size_t>(num_kb) + kb];

  #pragma unroll
  for (int ib = 0; ib < kSubBlocks; ++ib) {
    uint32_t p = 0u;
    if (d_256 > 0.0f && sub_amax[ib] > 0.0f) {
      const float ratio = sub_amax[ib] / (127.0f * d_256);
      if (ratio > 1.0f) {
        int e = static_cast<int>(ceilf(log2f(ratio)));
        if (e < 0) e = 0;
        if (e > kMaxMicroExp) e = kMaxMicroExp;
        p = static_cast<uint32_t>(e);
      }
    }
    exp_nibbles |= (p << (ib * 4));
    const float sub_scale = d_256 * static_cast<float>(1u << p);
    const float inv_scale = (sub_scale > 0.0f) ? (1.0f / sub_scale) : 0.0f;
    const float qf = rintf(val[ib] * inv_scale);
    const int qi = static_cast<int>(fminf(127.0f, fmaxf(-127.0f, qf)));
    dst.qs[ib * kSubBlockK + lane] = static_cast<int8_t>(qi);
  }

  if (lane == 0) {
    dst.d_256 = d_256;
    dst.exp_nibbles = exp_nibbles;
    dst.pad0 = 0u;
    dst.pad1 = 0u;
  }
}

// Compute exact non-overflowing int32_t super-block dot product using v_mad_i32_i24.
// `sub_dot[ib]` is the signed integer dot product of ib32 weights (|w|<=29) with qs[ib*32..ib*32+31].
// `sc_nib[ib]` is the 4-bit IQ3_S sub-block scale nibble in {0..15}.
__device__ __forceinline__ float mx_q8k_accumulate_superblock_i24(
    const int32_t sub_dot[kSubBlocks],
    const uint8_t sc_nib[kSubBlocks],
    uint32_t exp_nibbles,
    float d_weight,
    float d_256) {
  int32_t acc_i32 = 0;
  #pragma unroll
  for (int ib = 0; ib < kSubBlocks; ++ib) {
    const uint32_t p = unpack_micro_exp(exp_nibbles, ib);
    const int32_t sc_eff = (1 + 2 * static_cast<int32_t>(sc_nib[ib] & 0xFu)) << p;
    acc_i32 = mad_i32_i24_safe(sub_dot[ib], sc_eff, acc_i32);
  }
  return static_cast<float>(acc_i32) * (d_weight * d_256);
}

inline void launch_mx_q8k_quantize_f32(
    const float* d_x_f32,
    MxQ8KBlock256* d_out_blocks,
    int M,
    int K,
    hipStream_t stream) {
  if (M <= 0 || K <= 0 || (K % kSuperBlockK) != 0 || !d_x_f32 || !d_out_blocks) return;
  const dim3 grid(static_cast<unsigned>(K / kSuperBlockK), static_cast<unsigned>(M), 1u);
  const dim3 block(32u, 1u, 1u);
  hipLaunchKernelGGL(glimmer_mx_q8k_quantize_f32_kernel, grid, block, 0, stream,
                     d_x_f32, d_out_blocks, M, K);
}

} // namespace strata::glimmer::nextgen::mx_q8k
