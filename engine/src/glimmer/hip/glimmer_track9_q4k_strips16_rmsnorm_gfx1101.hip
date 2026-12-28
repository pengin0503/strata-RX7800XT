// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// dest: engine/src/glimmer/hip/glimmer_track9_q4k_strips16_rmsnorm_gfx1101.hip
//
// Track 9 — Wave32 gfx1101 HIP Kernels:
//   1. q4k_strips16_matvec_w32:
//      Consumes `repack_q4k_row_strips_16` (132 B/256w primary strip payload:
//      4 B packed half2{d, dmin} + 128 B qs = 132 B/row-block; 16 rows x 132 B
//      = 2,112 B/strip-block, coalesced 16-lane uint4 loads). Optional companion
//      `w_scales16` plane carries the split 12 B/row-block (3 x uint32_t SoA,
//      192 B/strip-block); when nullptr, uniform/pre-folded scales (sc=1, m=0)
//      are used. Inner dot uses RDNA3 `v_dot4_i32_iu8` via `rdna3_sudot4_su`
//      with portable fallback.
//      Resources: 0 B LDS, 0 B scratch, 0 barriers.
//
//   2. rmsnorm_f32_w32_1024:
//      Replaces 32,772 B LDS overflow (`muse_norm.comp`) with register-resident
//      `x[8]` per thread + `__shared__ float wave_ss[32]` + `s_inv_rms`.
//      Resources: 132 B LDS (128 B + 4 B), 0 B scratch, 1024 threads (32 waves).
//      Fast path: H <= 8192 (8 elements/thread); strided multi-pass fallback for H > 8192.

#include "glimmer_device_common.cuh"

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace strata::glimmer::track9 {

inline constexpr uint32_t kWaveSize = 32U;
inline constexpr uint32_t kStripRows = 16U;
inline constexpr uint32_t kQ4KSuperBlockK = 256U;
inline constexpr uint32_t kQ4KSubBlocks = 8U;
inline constexpr uint32_t kQ4KSubBlockK = 32U;

inline constexpr uint32_t kQ4KStripDmBytesPerRow = 4U;
inline constexpr uint32_t kQ4KStripQsBytesPerRow = 128U;
inline constexpr uint32_t kQ4KStripPayloadBytesPerRow =
    kQ4KStripDmBytesPerRow + kQ4KStripQsBytesPerRow;  // 132 B
inline constexpr uint32_t kQ4KStripDmPlaneBytes =
    kStripRows * kQ4KStripDmBytesPerRow;              // 64 B (1 cache line)
inline constexpr uint32_t kQ4KStripQsPlaneBytes =
    kStripRows * kQ4KStripQsBytesPerRow;              // 2,048 B (128 x uint4)
inline constexpr uint32_t kQ4KStripBlockBytes =
    kStripRows * kQ4KStripPayloadBytesPerRow;         // 2,112 B

inline constexpr uint32_t kQ4KStripScalesBytesPerRow = 12U;
inline constexpr uint32_t kQ4KStripScalesBlockBytes =
    kStripRows * kQ4KStripScalesBytesPerRow;          // 192 B (3 x 64 B)

inline constexpr uint32_t kRmsNormThreads = 1024U;
inline constexpr uint32_t kRmsNormWaves = kRmsNormThreads / kWaveSize;  // 32
inline constexpr uint32_t kRmsNormRegsPerThread = 8U;
inline constexpr uint32_t kRmsNormMaxHidden =
    kRmsNormThreads * kRmsNormRegsPerThread;          // 8192
inline constexpr std::size_t kRmsNormLdsBytes =
    kRmsNormWaves * sizeof(float) + sizeof(float);    // 128 B + 4 B = 132 B

inline constexpr std::size_t kQ4KStripMatvecLdsBytes = 0ULL;
inline constexpr std::size_t kScratchBytes = 0ULL;

static_assert(kWaveSize == 32U, "gfx1101 executes in Wave32 mode");
static_assert(kQ4KStripPayloadBytesPerRow == 132U, "Strip payload must be 132 B/256w");
static_assert(kQ4KStripBlockBytes == 2112U, "16-row strip block must be 2,112 B");
static_assert(kQ4KStripScalesBlockBytes == 192U, "16-row scales plane must be 192 B");
static_assert(kRmsNormLdsBytes == 132ULL, "RMSNorm LDS must be exactly 132 B");
static_assert(kQ4KStripMatvecLdsBytes == 0ULL, "Q4_K strip matvec must use 0 B LDS");
static_assert(kScratchBytes == 0ULL, "Track 9 kernels must use 0 B scratch");

/// ABI struct for `q4k_strips16_matvec_w32` (56 bytes).
struct alignas(8) Q4KStrips16MatvecArgs {
  const uint8_t* w_strips16;
  const uint8_t* w_scales16;
  const int8_t*  x_q8;
  const float*   x_scale;
  float*         y_f32;
  int32_t        M;
  int32_t        N;
  int32_t        K;
  float          output_mult;
};
static_assert(sizeof(Q4KStrips16MatvecArgs) == 56U,
              "Q4KStrips16MatvecArgs ABI size check");

/// ABI struct for `rmsnorm_f32_w32_1024` (40 bytes).
struct alignas(8) RmsNormF32W32Args {
  const float* x_f32;
  const float* w_f32;
  float*       y_f32;
  int32_t      M;
  int32_t      H;
  float        eps;
  float        _pad;
};
static_assert(sizeof(RmsNormF32W32Args) == 40U,
              "RmsNormF32W32Args ABI size check");

__device__ __forceinline__ int32_t load_i32_le_unaligned(const int8_t* p) {
  int32_t v;
  __builtin_memcpy(&v, p, sizeof(v));
  return v;
}

__device__ __forceinline__ int32_t dot4_sum_i8(int32_t x4, int32_t acc) {
  return strata::glimmer::hip_common::rdna3_sudot4_su(x4, 0x01010101u, acc);
}

__device__ __forceinline__ void q4k_dot4_nib(
    uint32_t qw,
    uint32_t shift,
    int32_t x4,
    int32_t& sum_qx,
    int32_t& sum_x) {
  const uint32_t q4 = (qw >> shift) & 0x0F0F0F0Fu;
  sum_qx = strata::glimmer::hip_common::rdna3_sudot4_su(x4, q4, sum_qx);
  sum_x = dot4_sum_i8(x4, sum_x);
}

}  // namespace strata::glimmer::track9

// Strip-planar Q4_K 16-row matvec consumer matching repack_q4k_row_strips_16 bit-for-bit:
//   Per strip s: [nb * 2048 B codes][nb * 64 B factors]
//   codes_u4[c * 16 + lane16]: low nibble -> sub-block c elem 0..15, high nibble -> elem 16..31
//   factors[kb * 16 + lane16]: low 16b = fp16(d * sc), high 16b = fp16(dmin * -mn) (sign folded)
extern "C" __global__ __launch_bounds__(128, 4) void q4k_strips16_matvec_w32(
    const uint8_t* __restrict__ w_strips16,
    const uint8_t* __restrict__ /*w_scales16 - unused for pre-folded uniform strips*/,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_scale,
    float* __restrict__ y_f32,
    int32_t M,
    int32_t N,
    int32_t K,
    float output_mult) {
  using namespace strata::glimmer::track9;
  using strata::glimmer::hip_common::f16_bits_to_f32;

  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t wave = tid >> 5U;
  const uint32_t lane = tid & 31U;
  const uint32_t lane16 = lane & 15U;
  const uint32_t is_hi = lane >> 4U;
  const uint32_t nib_shift = is_hi << 2U;  // 0 (elem 0..15), 4 (elem 16..31)

  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t grp = static_cast<int32_t>(blockIdx.x) * 4 + static_cast<int32_t>(wave);
  const int32_t n_row = grp * static_cast<int32_t>(kStripRows) + static_cast<int32_t>(lane16);
  if (m >= M || grp * static_cast<int32_t>(kStripRows) >= N) {
    return;
  }

  const int32_t nb = K >> 8;
  const int32_t nb32 = K >> 5;

  const std::size_t strip_codes_bytes =
      static_cast<std::size_t>(nb) * kQ4KStripQsPlaneBytes;
  const uint8_t* strip_codes =
      w_strips16 + static_cast<std::size_t>(grp) * static_cast<std::size_t>(nb) * kQ4KStripBlockBytes;
  const uint32_t* strip_factors =
      reinterpret_cast<const uint32_t*>(strip_codes + strip_codes_bytes);

  const int8_t* x_row = x_q8 + static_cast<std::size_t>(m) * static_cast<std::size_t>(K);
  const float* xs_row = x_scale + static_cast<std::size_t>(m) * static_cast<std::size_t>(nb32);

  float acc = 0.0f;

  for (int32_t kb = 0; kb < nb; ++kb) {
    const uint32_t fxy = strip_factors[static_cast<std::size_t>(kb) * kStripRows + lane16];
    const float fx = f16_bits_to_f32(static_cast<uint16_t>(fxy & 0xFFFFu));
    const float fy = f16_bits_to_f32(static_cast<uint16_t>(fxy >> 16U));  // negative already folded

    const uint4* codes_u4 = reinterpret_cast<const uint4*>(
        strip_codes + static_cast<std::size_t>(kb) * kQ4KStripQsPlaneBytes);
    const int32_t x_kb = kb * static_cast<int32_t>(kQ4KSuperBlockK);
    const int32_t xs_kb = kb * static_cast<int32_t>(kQ4KSubBlocks);

#pragma unroll
    for (int32_t c = 0; c < static_cast<int32_t>(kQ4KSubBlocks); ++c) {
      const uint4 q16 = codes_u4[c * static_cast<int32_t>(kStripRows) + static_cast<int32_t>(lane16)];
      const uint32_t qwords[4] = {q16.x, q16.y, q16.z, q16.w};
      const int32_t x_base = x_kb + c * static_cast<int32_t>(kQ4KSubBlockK) + static_cast<int32_t>(is_hi) * 16;

      int32_t sum_qx = 0;
      int32_t sum_x = 0;
#pragma unroll
      for (int32_t w = 0; w < 4; ++w) {
        const int32_t x4 = load_i32_le_unaligned(x_row + x_base + w * 4);
        q4k_dot4_nib(qwords[w], nib_shift, x4, sum_qx, sum_x);
      }

      const float xs = xs_row[xs_kb + c];
      const float term = fmaf(fx, static_cast<float>(sum_qx), fy * static_cast<float>(sum_x));
      acc = fmaf(xs, term, acc);
    }
  }

  acc += __shfl_xor(acc, 16, 32);

  if (is_hi == 0U && n_row < N) {
    y_f32[static_cast<std::size_t>(m) * static_cast<std::size_t>(N) + static_cast<std::size_t>(n_row)] =
        acc * output_mult;
  }
}

extern "C" __global__ __launch_bounds__(1024, 1) void rmsnorm_f32_w32_1024(
    const float* __restrict__ x_f32,
    const float* __restrict__ w_f32,
    float* __restrict__ y_f32,
    int32_t M,
    int32_t H,
    float eps) {
  using namespace strata::glimmer::track9;

  __shared__ float wave_ss[kRmsNormWaves];  // 32 * 4 B = 128 B
  __shared__ float s_inv_rms;               //  1 * 4 B =   4 B

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= M || H <= 0 || !(eps > 0.0f)) {
    return;
  }

  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t wave = tid >> 5U;
  const uint32_t lane = tid & 31U;

  const float* x_row = x_f32 + static_cast<std::size_t>(row) * static_cast<std::size_t>(H);
  float* y_row = y_f32 + static_cast<std::size_t>(row) * static_cast<std::size_t>(H);

  const bool reg_fast_path = (H <= static_cast<int32_t>(kRmsNormMaxHidden));
  float x[kRmsNormRegsPerThread];
  float ss = 0.0f;

  if (reg_fast_path) {
#pragma unroll
    for (uint32_t i = 0U; i < kRmsNormRegsPerThread; ++i) {
      const int32_t idx = static_cast<int32_t>(tid + i * kRmsNormThreads);
      if (idx < H) {
        const float v = x_row[idx];
        x[i] = v;
        ss = fmaf(v, v, ss);
      } else {
        x[i] = 0.0f;
      }
    }
  } else {
    for (int32_t idx = static_cast<int32_t>(tid); idx < H; idx += static_cast<int32_t>(kRmsNormThreads)) {
      const float v = x_row[idx];
      ss = fmaf(v, v, ss);
    }
  }

#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) {
    ss += __shfl_xor(ss, o, 32);
  }
  if (lane == 0U) {
    wave_ss[wave] = ss;
  }
  __syncthreads();

  if (wave == 0U) {
    float total = wave_ss[lane];
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
      total += __shfl_xor(total, o, 32);
    }
    if (lane == 0U) {
      s_inv_rms = rsqrtf(total / static_cast<float>(H) + eps);
    }
  }
  __syncthreads();

  const float inv_rms = s_inv_rms;

  if (reg_fast_path) {
#pragma unroll
    for (uint32_t i = 0U; i < kRmsNormRegsPerThread; ++i) {
      const int32_t idx = static_cast<int32_t>(tid + i * kRmsNormThreads);
      if (idx < H) {
        const float gamma = (w_f32 != nullptr) ? w_f32[idx] : 1.0f;
        y_row[idx] = (x[i] * inv_rms) * gamma;
      }
    }
  } else {
    for (int32_t idx = static_cast<int32_t>(tid); idx < H; idx += static_cast<int32_t>(kRmsNormThreads)) {
      const float gamma = (w_f32 != nullptr) ? w_f32[idx] : 1.0f;
      y_row[idx] = (x_row[idx] * inv_rms) * gamma;
    }
  }
}

namespace strata::glimmer::track9 {

inline hipError_t launch_q4k_strips16_matvec_w32(
    const Q4KStrips16MatvecArgs& args,
    hipStream_t stream = nullptr) {
  if (!args.w_strips16 || !args.x_q8 || !args.x_scale || !args.y_f32) {
    return hipErrorInvalidValue;
  }
  if (args.M <= 0 || args.N <= 0 || (args.N & 15) != 0 || args.K < 256 || (args.K & 255) != 0) {
    return hipErrorInvalidValue;
  }
  const dim3 grid(static_cast<uint32_t>((args.N + 63) / 64),
                  static_cast<uint32_t>(args.M),
                  1U);
  const dim3 block(128U, 1U, 1U);
  q4k_strips16_matvec_w32<<<grid, block, 0, stream>>>(
      args.w_strips16,
      args.w_scales16,
      args.x_q8,
      args.x_scale,
      args.y_f32,
      args.M,
      args.N,
      args.K,
      args.output_mult);
  return hipGetLastError();
}

inline hipError_t launch_rmsnorm_f32_w32_1024(
    const RmsNormF32W32Args& args,
    hipStream_t stream = nullptr) {
  if (!args.x_f32 || !args.y_f32 || args.M <= 0 || args.H <= 0 || !(args.eps > 0.0f)) {
    return hipErrorInvalidValue;
  }
  const dim3 grid(static_cast<uint32_t>(args.M), 1U, 1U);
  const dim3 block(kRmsNormThreads, 1U, 1U);
  rmsnorm_f32_w32_1024<<<grid, block, 0, stream>>>(
      args.x_f32,
      args.w_f32,
      args.y_f32,
      args.M,
      args.H,
      args.eps);
  return hipGetLastError();
}

}  // namespace strata::glimmer::track9
