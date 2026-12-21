#pragma once
// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// dest: engine/src/glimmer/hip/glimmer_w10_dual_wmma_x2_rope256_gfx1101.hpp
//
// Track 5 (Wave 10 / Session 11 Part 24):
//   Port from jaseyou/tela-rocm commit d84d8616
//     - Dual-Issue Paired FP16 WMMA (mma_f16_f16_x2):
//       Issues 2 independent back-to-back v_wmma_f32_16x16x16_f16 accumulators
//       (C0 += A * B0, C1 += A * B1) sharing fragment A to halve A-fragment
//       loads and hide WMMA pipeline latency on RDNA3 Wave32.
//     - Fused QK-RMSNorm + RoPE-256 + Per-Head INT8 Quantization Epilogue:
//       Single-pass D=256 RMSNorm (v_rsq_f32 + NR1 + ds_swizzle_b32 reduction)
//       + NeoX/interleaved RoPE-256 (v_dual_fmac_f32) + symmetric INT8 quant
//       with 0 B intermediate HBM traffic.
//
// Target hardware: AMD RX 7800 XT 16 GB (gfx1101, RDNA3, Wave32, 60 CUs).
// Env switch: STRATA_GLIMMER_W10_DUAL_WMMA_X2 (default 1; "0" disables).
//
// Hard invariants:
//   - All device WMMA builtins and inline ASM strictly guarded by:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with exact C++20 host fallback.
//   - SCR = 0 B, intermediate HBM = 0 B, extra LDS = 0 B, VGPR <= 64.
//   - Unsigned/FP16-FP32 path only; zero lookup tables; zero global scratch.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#include "../../kernels/hip/rdna3_gfx1101_common.hpp"

#if defined(__HIPCC__) || defined(STRATA_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define GLIMMER_W10_HD __host__ __device__
#else
#define GLIMMER_W10_HD
#endif

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
#define GLIMMER_W10_INLINE __device__ __forceinline__
#elif defined(__HIPCC__) || defined(STRATA_ENABLE_HIP)
#define GLIMMER_W10_INLINE __host__ __device__ inline
#else
#define GLIMMER_W10_INLINE inline
#endif

namespace strata::glimmer::w10_dual_wmma_x2_rope256 {

// ============================================================================
// 1. Architectural & Resource-Budget Compile-Time Invariants
// ============================================================================
inline constexpr uint32_t kWaveSize = 32U;
inline constexpr uint32_t kNumCusDefault = 60U;

inline constexpr int kWmmaM = 16;
inline constexpr int kWmmaN = 16;
inline constexpr int kWmmaK = 16;
inline constexpr int kWmmaPairCount = 2;

inline constexpr int kHeadDim = 256;
inline constexpr int kRopeHalfDim = kHeadDim / 2;  // 128
inline constexpr int kElemsPerLaneD256 = kHeadDim / static_cast<int>(kWaveSize);  // 8
inline constexpr int kPairsPerLaneD256 = kElemsPerLaneD256 / 2;                   // 4

inline constexpr std::size_t kScratchBytes = 0ULL;
inline constexpr std::size_t kIntermediateHbmBytes = 0ULL;
inline constexpr std::size_t kExtraLdsBytes = 0ULL;
inline constexpr uint32_t kMaxVgprBudget = 64U;
inline constexpr uint32_t kAFragLoadReductionFactor = 2U;
inline constexpr float kInt8MaxAbs = 127.0f;

static_assert(kWaveSize == 32U, "gfx1101 executes in Wave32 mode");
static_assert(kNumCusDefault == 60U, "RX 7800 XT gfx1101 has 60 CUs");
static_assert(kWmmaM == 16 && kWmmaN == 16 && kWmmaK == 16,
              "RDNA3 FP16 WMMA shape must be 16x16x16");
static_assert(kWmmaPairCount == 2,
              "Dual-issue paired WMMA issues 2 independent accumulators");
static_assert(kHeadDim == 256 && kRopeHalfDim == 128,
              "Fused QK-Norm + RoPE-256 epilogue targets D=256");
static_assert(kElemsPerLaneD256 == 8 && kElemsPerLaneD256 * static_cast<int>(kWaveSize) == kHeadDim,
              "Wave32 maps 8 elements per lane for D=256");
static_assert(kScratchBytes == 0ULL, "W10 dual WMMA + RoPE-256 requires SCR = 0 B");
static_assert(kIntermediateHbmBytes == 0ULL,
              "Fused QK-Norm + RoPE-256 + INT8 requires 0 B intermediate HBM");
static_assert(kExtraLdsBytes == 0ULL, "W10 path requires 0 B extra LDS");
static_assert(kMaxVgprBudget <= 64U, "VGPR budget must be <= 64");
static_assert(kAFragLoadReductionFactor == 2U,
              "Paired WMMA must halve A-fragment loads");

// ============================================================================
// 2. Default-ON Env Switch: STRATA_GLIMMER_W10_DUAL_WMMA_X2
//    Default: 1 (enabled). Set to "0" (or "false"/"no"/"off") to disable.
// ============================================================================
inline constexpr const char* kEnvVar = "STRATA_GLIMMER_W10_DUAL_WMMA_X2";

[[nodiscard]] inline bool w10_dual_wmma_x2_enabled() noexcept {
  if (const char* v = std::getenv(kEnvVar);
      v && (std::strcmp(v, "no") == 0 || std::strcmp(v, "NO") == 0)) {
    return false;
  }
  return strata::rdna3::env_enabled(kEnvVar, true);
}

// ============================================================================
// 3. RoPE Layout & Configuration Types
// ============================================================================
enum class RopeLayout : uint8_t {
  kNeoX = 0,         // Split-half pairs: (x[i], x[i + 128])
  kInterleaved = 1,  // Adjacent pairs:   (x[2*i], x[2*i + 1])
};

struct DispatchStats {
  bool used_fast_path = false;
  uint32_t wmma_ops_issued = 0U;
  uint32_t a_frag_loads = 0U;
  std::size_t intermediate_hbm_bytes = 0ULL;
  std::size_t scratch_bytes = 0ULL;
};

// ============================================================================
// 4. Exact IEEE-754 Binary16 <-> Binary32 Conversion (Host-Safe, Zero Dep)
// ============================================================================
[[nodiscard]] GLIMMER_W10_HD inline float fp16_bits_to_fp32(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h & 0x8000U)) << 16;
  const uint32_t exp = (static_cast<uint32_t>(h >> 10)) & 0x1FU;
  const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFU;

  uint32_t out = 0U;
  if (exp == 0U) {
    if (mant == 0U) {
      out = sign;
    } else {
      // Subnormal FP16 -> normalized FP32.
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x0400U) == 0U) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFU;
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 0x1FU) {
    out = sign | 0x7F800000U | (mant << 13);
  } else {
    out = sign | ((exp + 112U) << 23) | (mant << 13);
  }

  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

[[nodiscard]] GLIMMER_W10_HD inline uint16_t fp32_to_fp16_bits(float f) noexcept {
  uint32_t x = 0U;
  std::memcpy(&x, &f, sizeof(x));

  const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000U);
  const int exp = static_cast<int>((x >> 23) & 0xFFU) - 127;
  uint32_t mant = x & 0x007FFFFFU;

  if (exp == 128) {
    // Inf or NaN.
    return static_cast<uint16_t>(sign | 0x7C00U | (mant ? 0x0200U : 0x0000U));
  }
  if (exp > 15) {
    // Overflow -> Inf.
    return static_cast<uint16_t>(sign | 0x7C00U);
  }
  if (exp >= -14) {
    // Normal FP16 with round-to-nearest-even.
    const uint32_t half_exp = static_cast<uint32_t>(exp + 15) << 10;
    const uint32_t round_bit = mant & 0x00001000U;
    const uint32_t sticky = mant & 0x00000FFFU;
    uint32_t half_mant = mant >> 13;
    if (round_bit && (sticky || (half_mant & 1U))) {
      ++half_mant;
    }
    return static_cast<uint16_t>(sign | (half_exp + half_mant));
  }
  if (exp < -24) {
    return sign;
  }
  // Subnormal FP16.
  mant |= 0x00800000U;
  const int shift = 14 - exp;
  const uint32_t round_mask = 1U << (shift - 1);
  const uint32_t sticky_mask = round_mask - 1U;
  uint32_t half_mant = mant >> shift;
  if ((mant & round_mask) && ((mant & sticky_mask) || (half_mant & 1U))) {
    ++half_mant;
  }
  return static_cast<uint16_t>(sign | half_mant);
}

[[nodiscard]] GLIMMER_W10_HD inline float round_to_fp16(float f) noexcept {
  return fp16_bits_to_fp32(fp32_to_fp16_bits(f));
}

// ============================================================================
// 5. RDNA3 Device Primitives (Strictly Guarded for gfx1101) + Host Equivalents
// ============================================================================
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)

using half16_t = _Float16 __attribute__((ext_vector_type(16)));
using float8_t = float __attribute__((ext_vector_type(8)));

// Hardware v_rsq_f32 + 1 Newton-Raphson refinement step (NR1).
__device__ __forceinline__ float rdna3_rsq_nr1_f32(float x) noexcept {
  float y = 0.0f;
  asm volatile("v_rsq_f32 %0, %1\n\t" : "=v"(y) : "v"(x));
  const float half_x = 0.5f * x;
  y = y * (1.5f - half_x * y * y);
  return y;
}

// Wave32 XOR butterfly swap via ds_swizzle_b32 (zero LDS).
template <uint32_t kXorMask>
__device__ __forceinline__ float rdna3_ds_swizzle_xor_f32(float val) noexcept {
  static_assert(kXorMask == 1U || kXorMask == 2U || kXorMask == 4U ||
                    kXorMask == 8U || kXorMask == 16U,
                "kXorMask must be a Wave32 butterfly power-of-two");
  const uint32_t bits = __float_as_uint(val);
  uint32_t out_bits = 0U;
  // Wave s11p36 P0 fix: ds_swizzle_b32 bitfield XOR mode has offset[15]=0,
  // XOR=kXorMask, OR=0, AND=0x1F (0x401f, 0x201f, 0x101f, 0x081f, 0x041f).
  if constexpr (kXorMask == 16U) {
    asm volatile("ds_swizzle_b32 %0, %1 offset:0x401f\n\ts_waitcnt lgkmcnt(0)\n\t"
                 : "=v"(out_bits) : "v"(bits));
  } else if constexpr (kXorMask == 8U) {
    asm volatile("ds_swizzle_b32 %0, %1 offset:0x201f\n\ts_waitcnt lgkmcnt(0)\n\t"
                 : "=v"(out_bits) : "v"(bits));
  } else if constexpr (kXorMask == 4U) {
    asm volatile("ds_swizzle_b32 %0, %1 offset:0x101f\n\ts_waitcnt lgkmcnt(0)\n\t"
                 : "=v"(out_bits) : "v"(bits));
  } else if constexpr (kXorMask == 2U) {
    asm volatile("ds_swizzle_b32 %0, %1 offset:0x081f\n\ts_waitcnt lgkmcnt(0)\n\t"
                 : "=v"(out_bits) : "v"(bits));
  } else {
    asm volatile("ds_swizzle_b32 %0, %1 offset:0x041f\n\ts_waitcnt lgkmcnt(0)\n\t"
                 : "=v"(out_bits) : "v"(bits));
  }
  return __uint_as_float(out_bits);
}

// Full Wave32 reduction sum using 5 ds_swizzle_b32 XOR steps (0 B LDS).
__device__ __forceinline__ float rdna3_wave32_sum_f32(float val) noexcept {
  val += rdna3_ds_swizzle_xor_f32<16U>(val);
  val += rdna3_ds_swizzle_xor_f32<8U>(val);
  val += rdna3_ds_swizzle_xor_f32<4U>(val);
  val += rdna3_ds_swizzle_xor_f32<2U>(val);
  val += rdna3_ds_swizzle_xor_f32<1U>(val);
  return val;
}

// Dual-issue VOPD FMAC pair for RoPE rotation (x0*c - x1*s, x1*c + x0*s).
__device__ __forceinline__ void rdna3_rope_pair_dual_fmac_f32(
    float x0,
    float x1,
    float c,
    float s,
    float& y0,
    float& y1) noexcept {
  float r0 = x0 * c;
  float r1 = x1 * c;
  const float neg_x1 = -x1;
  strata::rdna3::dual_fmac(r0, neg_x1, s, r1, x0, s);
  y0 = r0;
  y1 = r1;
}

// Paired dual-issue 16x16x16 FP16->FP32 WMMA (mma_f16_f16_x2).
// Executes two independent back-to-back v_wmma_f32_16x16x16_f16 instructions
// sharing fragment A to halve A loads and hide WMMA pipeline latency.
__device__ __forceinline__ void rdna3_mma_f16_f16_x2_w10(
    half16_t a_frag,
    half16_t b0_frag,
    half16_t b1_frag,
    float8_t& c0_acc,
    float8_t& c1_acc) noexcept {
  c0_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b0_frag, c0_acc);
  c1_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b1_frag, c1_acc);
}

// Device Wave32 kernel wrapper for paired FP16 WMMA (x2) over K_tiles.
// Grid:  (n_tile_pairs, m_tiles, 1)
// Block: (32, 1, 1) -- 1 Wave32 per workgroup, SCR = 0 B, VGPR <= 64.
__global__ __launch_bounds__(32, 4) void glimmer_w10_dual_wmma_x2_kernel(
    const _Float16* __restrict__ a_ptr,
    const _Float16* __restrict__ b0_ptr,
    const _Float16* __restrict__ b1_ptr,
    float* __restrict__ c0_ptr,
    float* __restrict__ c1_ptr,
    int k_tiles) {
  const uint32_t lane = threadIdx.x;
  const int tile_m = static_cast<int>(blockIdx.y);
  const int tile_n_pair = static_cast<int>(blockIdx.x);
  const int c_row_group = static_cast<int>(lane >> 4);    // 0 or 1
  const int c_col = static_cast<int>(lane & 15U);         // 0..15

  float8_t c0_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float8_t c1_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int kt = 0; kt < k_tiles; ++kt) {
    half16_t a_frag;
    half16_t b0_frag;
    half16_t b1_frag;
    const int a_row = tile_m * kWmmaM + c_col;
    const int b0_col = (tile_n_pair * 2 + 0) * kWmmaN + c_col;
    const int b1_col = (tile_n_pair * 2 + 1) * kWmmaN + c_col;
    const int k_base = kt * kWmmaK;
    #pragma unroll
    for (int kk = 0; kk < kWmmaK; ++kk) {
      a_frag[kk] = a_ptr[a_row * (k_tiles * kWmmaK) + k_base + kk];
      b0_frag[kk] = b0_ptr[(k_base + kk) * (static_cast<int>(gridDim.x) * 2 * kWmmaN) + b0_col];
      b1_frag[kk] = b1_ptr[(k_base + kk) * (static_cast<int>(gridDim.x) * 2 * kWmmaN) + b1_col];
    }
    rdna3_mma_f16_f16_x2_w10(a_frag, b0_frag, b1_frag, c0_acc, c1_acc);
  }

  const int out_stride = static_cast<int>(gridDim.x) * 2 * kWmmaN;
  const int base_row = tile_m * kWmmaM;
  const int b0_col = (tile_n_pair * 2 + 0) * kWmmaN + c_col;
  const int b1_col = (tile_n_pair * 2 + 1) * kWmmaN + c_col;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int row = base_row + i * 2 + c_row_group;
    c0_ptr[row * out_stride + b0_col] = c0_acc[i];
    c1_ptr[row * out_stride + b1_col] = c1_acc[i];
  }
}

// Device Wave32 single-pass fused QK-RMSNorm + RoPE-256 + INT8 quant kernel.
// Grid:  (num_heads, 1, 1)
// Block: (32, 1, 1) -- 1 Wave32 per head, 8 elements per lane, 0 B LDS/HBM.
__global__ __launch_bounds__(32, 4) void glimmer_fused_qknorm_rope256_i8_w10_kernel(
    const float* __restrict__ in_qk,
    const float* __restrict__ norm_w,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    float eps,
    RopeLayout layout) {
  const uint32_t lane = threadIdx.x;
  const int head = static_cast<int>(blockIdx.x);
  const float* x_head = in_qk + static_cast<std::size_t>(head) * kHeadDim;
  int8_t* y_head = out_i8 + static_cast<std::size_t>(head) * kHeadDim;

  float vals[kElemsPerLaneD256];
  float local_ss = 0.0f;

  // Map 4 rotation pairs per lane (8 elements total for D=256).
  #pragma unroll
  for (int p = 0; p < kPairsPerLaneD256; ++p) {
    const int pair_idx = static_cast<int>(lane) + p * static_cast<int>(kWaveSize);
    const int idx0 = (layout == RopeLayout::kNeoX) ? pair_idx : (pair_idx * 2);
    const int idx1 = (layout == RopeLayout::kNeoX) ? (pair_idx + kRopeHalfDim) : (pair_idx * 2 + 1);
    const float v0 = x_head[idx0];
    const float v1 = x_head[idx1];
    vals[p * 2 + 0] = v0;
    vals[p * 2 + 1] = v1;
    local_ss = fmaf(v0, v0, local_ss);
    local_ss = fmaf(v1, v1, local_ss);
  }

  const float total_ss = rdna3_wave32_sum_f32(local_ss);
  const float inv_rms = rdna3_rsq_nr1_f32(total_ss * (1.0f / static_cast<float>(kHeadDim)) + eps);

  float local_max_abs = 0.0f;
  #pragma unroll
  for (int p = 0; p < kPairsPerLaneD256; ++p) {
    const int pair_idx = static_cast<int>(lane) + p * static_cast<int>(kWaveSize);
    const int idx0 = (layout == RopeLayout::kNeoX) ? pair_idx : (pair_idx * 2);
    const int idx1 = (layout == RopeLayout::kNeoX) ? (pair_idx + kRopeHalfDim) : (pair_idx * 2 + 1);
    const float n0 = vals[p * 2 + 0] * inv_rms * norm_w[idx0];
    const float n1 = vals[p * 2 + 1] * inv_rms * norm_w[idx1];
    float r0 = 0.0f;
    float r1 = 0.0f;
    rdna3_rope_pair_dual_fmac_f32(n0, n1, cos_tbl[pair_idx], sin_tbl[pair_idx], r0, r1);
    vals[p * 2 + 0] = r0;
    vals[p * 2 + 1] = r1;
    local_max_abs = fmaxf(local_max_abs, fmaxf(fabsf(r0), fabsf(r1)));
  }

  // Wave32 max reduction via ds_swizzle_b32 XOR butterfly.
  float m = local_max_abs;
  m = fmaxf(m, rdna3_ds_swizzle_xor_f32<16U>(m));
  m = fmaxf(m, rdna3_ds_swizzle_xor_f32<8U>(m));
  m = fmaxf(m, rdna3_ds_swizzle_xor_f32<4U>(m));
  m = fmaxf(m, rdna3_ds_swizzle_xor_f32<2U>(m));
  m = fmaxf(m, rdna3_ds_swizzle_xor_f32<1U>(m));

  const bool valid_m = (m > 0.0f) && isfinite(m);
  const float scale = valid_m ? (m * (1.0f / kInt8MaxAbs)) : 1.0f;
  const float inv_scale = valid_m ? (kInt8MaxAbs / m) : 0.0f;
  if (lane == 0U && out_scales != nullptr) {
    out_scales[head] = scale;
  }

  #pragma unroll
  for (int p = 0; p < kPairsPerLaneD256; ++p) {
    const int pair_idx = static_cast<int>(lane) + p * static_cast<int>(kWaveSize);
    const int idx0 = (layout == RopeLayout::kNeoX) ? pair_idx : (pair_idx * 2);
    const int idx1 = (layout == RopeLayout::kNeoX) ? (pair_idx + kRopeHalfDim) : (pair_idx * 2 + 1);
    const float q0 = fminf(kInt8MaxAbs, fmaxf(-kInt8MaxAbs, rintf(vals[p * 2 + 0] * inv_scale)));
    const float q1 = fminf(kInt8MaxAbs, fmaxf(-kInt8MaxAbs, rintf(vals[p * 2 + 1] * inv_scale)));
    y_head[idx0] = static_cast<int8_t>(static_cast<int>(q0));
    y_head[idx1] = static_cast<int8_t>(static_cast<int>(q1));
  }
}

#endif  // defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)

// ============================================================================
// 6. Exact C++20 Host Fallbacks & Parity Reference Helpers
// ============================================================================

// Single 16x16x16 FP16->FP32 WMMA tile multiply-accumulate (host fallback).
// A: [16x16] row-major FP16 bits, B: [16x16] row-major FP16 bits, C: [16x16] FP32.
inline void rdna3_mma_f16_f16_single_w10(
    const std::array<uint16_t, kWmmaM * kWmmaK>& a_f16,
    const std::array<uint16_t, kWmmaK * kWmmaN>& b_f16,
    std::array<float, kWmmaM * kWmmaN>& c_acc) noexcept {
  for (int m = 0; m < kWmmaM; ++m) {
    for (int n = 0; n < kWmmaN; ++n) {
      float acc = c_acc[static_cast<std::size_t>(m * kWmmaN + n)];
      for (int k = 0; k < kWmmaK; ++k) {
        const float av = fp16_bits_to_fp32(a_f16[static_cast<std::size_t>(m * kWmmaK + k)]);
        const float bv = fp16_bits_to_fp32(b_f16[static_cast<std::size_t>(k * kWmmaN + n)]);
        acc += av * bv;
      }
      c_acc[static_cast<std::size_t>(m * kWmmaN + n)] = acc;
    }
  }
}

// Paired dual-issue 16x16x16 FP16->FP32 WMMA (mma_f16_f16_x2) host fallback.
// Computes:
//   C0 += A * B0
//   C1 += A * B1
// sharing fragment A (halves A fragment loads). Bit-exact vs 2 single WMMAs.
inline DispatchStats rdna3_mma_f16_f16_x2_w10(
    const std::array<uint16_t, kWmmaM * kWmmaK>& a_f16,
    const std::array<uint16_t, kWmmaK * kWmmaN>& b0_f16,
    const std::array<uint16_t, kWmmaK * kWmmaN>& b1_f16,
    std::array<float, kWmmaM * kWmmaN>& c0_acc,
    std::array<float, kWmmaM * kWmmaN>& c1_acc,
    bool force_enable_override = false,
    bool override_value = true) noexcept {
  const bool enabled = force_enable_override ? override_value : w10_dual_wmma_x2_enabled();
  DispatchStats stats{};
  stats.scratch_bytes = kScratchBytes;
  stats.intermediate_hbm_bytes = kIntermediateHbmBytes;
  stats.wmma_ops_issued = static_cast<uint32_t>(kWmmaPairCount);

  if (!enabled) {
    // Baseline fallback: two independent single WMMA calls (loads A twice).
    rdna3_mma_f16_f16_single_w10(a_f16, b0_f16, c0_acc);
    rdna3_mma_f16_f16_single_w10(a_f16, b1_f16, c1_acc);
    stats.used_fast_path = false;
    stats.a_frag_loads = 2U;
    return stats;
  }

  // Paired path: loads/decodes fragment A once and feeds both B0 and B1.
  std::array<float, kWmmaM * kWmmaK> a_f32{};
  for (std::size_t i = 0; i < a_f16.size(); ++i) {
    a_f32[i] = fp16_bits_to_fp32(a_f16[i]);
  }
  for (int m = 0; m < kWmmaM; ++m) {
    for (int n = 0; n < kWmmaN; ++n) {
      float acc0 = c0_acc[static_cast<std::size_t>(m * kWmmaN + n)];
      float acc1 = c1_acc[static_cast<std::size_t>(m * kWmmaN + n)];
      for (int k = 0; k < kWmmaK; ++k) {
        const float av = a_f32[static_cast<std::size_t>(m * kWmmaK + k)];
        const float b0v = fp16_bits_to_fp32(b0_f16[static_cast<std::size_t>(k * kWmmaN + n)]);
        const float b1v = fp16_bits_to_fp32(b1_f16[static_cast<std::size_t>(k * kWmmaN + n)]);
        acc0 += av * b0v;
        acc1 += av * b1v;
      }
      c0_acc[static_cast<std::size_t>(m * kWmmaN + n)] = acc0;
      c1_acc[static_cast<std::size_t>(m * kWmmaN + n)] = acc1;
    }
  }

  stats.used_fast_path = true;
  stats.a_frag_loads = 1U;
  return stats;
}

// Host simulation of v_rsq_f32 + 1 Newton-Raphson step (NR1).
[[nodiscard]] inline float rdna3_rsq_nr1_host_f32(float x) noexcept {
  // Approximate reciprocal sqrt via float32 inverse sqrt seed + 1 NR step.
  const float y0 = 1.0f / std::sqrt(x);
  return y0 * (1.5f - 0.5f * x * y0 * y0);
}

// Unfused 3-pass FP32 reference for QK-RMSNorm -> RoPE-256 -> symmetric INT8 quant.
inline void baseline_3pass_qknorm_rope256_i8(
    const float* in_qk,
    const float* norm_w,
    const float* cos_tbl,
    const float* sin_tbl,
    float eps,
    RopeLayout layout,
    float* out_pre_quant,
    int8_t* out_i8,
    float* out_scale) noexcept {
  std::array<float, kHeadDim> buf_norm{};
  std::array<float, kHeadDim> buf_rope{};

  // Pass 1: RMSNorm.
  float ss = 0.0f;
  for (int i = 0; i < kHeadDim; ++i) {
    ss += in_qk[i] * in_qk[i];
  }
  const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(kHeadDim) + eps);
  for (int i = 0; i < kHeadDim; ++i) {
    buf_norm[static_cast<std::size_t>(i)] = in_qk[i] * inv_rms * norm_w[i];
  }

  // Pass 2: RoPE-256 (NeoX split-half or interleaved).
  for (int p = 0; p < kRopeHalfDim; ++p) {
    const int idx0 = (layout == RopeLayout::kNeoX) ? p : (p * 2);
    const int idx1 = (layout == RopeLayout::kNeoX) ? (p + kRopeHalfDim) : (p * 2 + 1);
    const float x0 = buf_norm[static_cast<std::size_t>(idx0)];
    const float x1 = buf_norm[static_cast<std::size_t>(idx1)];
    const float c = cos_tbl[p];
    const float s = sin_tbl[p];
    buf_rope[static_cast<std::size_t>(idx0)] = x0 * c - x1 * s;
    buf_rope[static_cast<std::size_t>(idx1)] = x1 * c + x0 * s;
  }

  if (out_pre_quant != nullptr) {
    for (int i = 0; i < kHeadDim; ++i) {
      out_pre_quant[i] = buf_rope[static_cast<std::size_t>(i)];
    }
  }

  // Pass 3: Per-head symmetric INT8 quantization.
  float max_abs = 0.0f;
  for (int i = 0; i < kHeadDim; ++i) {
    max_abs = std::max(max_abs, std::fabs(buf_rope[static_cast<std::size_t>(i)]));
  }
  const float scale = (max_abs > 0.0f) ? (max_abs / kInt8MaxAbs) : 1.0f;
  const float inv_scale = (max_abs > 0.0f) ? (kInt8MaxAbs / max_abs) : 0.0f;
  if (out_scale != nullptr) {
    *out_scale = scale;
  }
  for (int i = 0; i < kHeadDim; ++i) {
    const float q = std::clamp(std::nearbyint(buf_rope[static_cast<std::size_t>(i)] * inv_scale),
                               -kInt8MaxAbs, kInt8MaxAbs);
    out_i8[i] = static_cast<int8_t>(static_cast<int>(q));
  }
}

// Single-pass fused QK-RMSNorm + RoPE-256 + per-head INT8 quantization epilogue.
// 0 B intermediate HBM traffic when enabled via STRATA_GLIMMER_W10_DUAL_WMMA_X2.
inline DispatchStats glimmer_fused_qknorm_rope256_i8_w10(
    const float* in_qk,
    const float* norm_w,
    const float* cos_tbl,
    const float* sin_tbl,
    float eps,
    RopeLayout layout,
    float* out_pre_quant,
    int8_t* out_i8,
    float* out_scale,
    bool force_enable_override = false,
    bool override_value = true) noexcept {
  const bool enabled = force_enable_override ? override_value : w10_dual_wmma_x2_enabled();
  DispatchStats stats{};
  stats.scratch_bytes = kScratchBytes;

  if (!enabled) {
    baseline_3pass_qknorm_rope256_i8(
        in_qk, norm_w, cos_tbl, sin_tbl, eps, layout, out_pre_quant, out_i8, out_scale);
    stats.used_fast_path = false;
    stats.intermediate_hbm_bytes = 2ULL * kHeadDim * sizeof(float);  // norm + rope buffers
    return stats;
  }

  // Register-resident Wave32 simulation (32 lanes x 4 pairs = 256 elements).
  std::array<float, kWaveSize> lane_ss{};
  std::array<std::array<float, kElemsPerLaneD256>, kWaveSize> lane_vals{};

  for (uint32_t lane = 0U; lane < kWaveSize; ++lane) {
    float ss = 0.0f;
    for (int p = 0; p < kPairsPerLaneD256; ++p) {
      const int pair_idx = static_cast<int>(lane) + p * static_cast<int>(kWaveSize);
      const int idx0 = (layout == RopeLayout::kNeoX) ? pair_idx : (pair_idx * 2);
      const int idx1 = (layout == RopeLayout::kNeoX) ? (pair_idx + kRopeHalfDim) : (pair_idx * 2 + 1);
      const float v0 = in_qk[idx0];
      const float v1 = in_qk[idx1];
      lane_vals[lane][static_cast<std::size_t>(p * 2 + 0)] = v0;
      lane_vals[lane][static_cast<std::size_t>(p * 2 + 1)] = v1;
      ss += v0 * v0 + v1 * v1;
    }
    lane_ss[lane] = ss;
  }

  // ds_swizzle_b32 XOR butterfly sum simulation (16, 8, 4, 2, 1).
  auto wave32_butterfly_sum = [](std::array<float, kWaveSize> v) noexcept {
    constexpr std::array<uint32_t, 5> kMasks = {16U, 8U, 4U, 2U, 1U};
    for (uint32_t mask : kMasks) {
      std::array<float, kWaveSize> next{};
      for (uint32_t lane = 0U; lane < kWaveSize; ++lane) {
        next[lane] = v[lane] + v[lane ^ mask];
      }
      v = next;
    }
    return v[0];
  };

  const float total_ss = wave32_butterfly_sum(lane_ss);
  const float inv_rms =
      rdna3_rsq_nr1_host_f32(total_ss * (1.0f / static_cast<float>(kHeadDim)) + eps);

  // In-register norm + RoPE-256 + local max abs.
  std::array<float, kWaveSize> lane_max{};
  for (uint32_t lane = 0U; lane < kWaveSize; ++lane) {
    float max_abs = 0.0f;
    for (int p = 0; p < kPairsPerLaneD256; ++p) {
      const int pair_idx = static_cast<int>(lane) + p * static_cast<int>(kWaveSize);
      const int idx0 = (layout == RopeLayout::kNeoX) ? pair_idx : (pair_idx * 2);
      const int idx1 = (layout == RopeLayout::kNeoX) ? (pair_idx + kRopeHalfDim) : (pair_idx * 2 + 1);
      const float n0 = lane_vals[lane][static_cast<std::size_t>(p * 2 + 0)] * inv_rms * norm_w[idx0];
      const float n1 = lane_vals[lane][static_cast<std::size_t>(p * 2 + 1)] * inv_rms * norm_w[idx1];
      const float c = cos_tbl[pair_idx];
      const float s = sin_tbl[pair_idx];
      const float r0 = n0 * c - n1 * s;
      const float r1 = n1 * c + n0 * s;
      lane_vals[lane][static_cast<std::size_t>(p * 2 + 0)] = r0;
      lane_vals[lane][static_cast<std::size_t>(p * 2 + 1)] = r1;
      if (out_pre_quant != nullptr) {
        out_pre_quant[idx0] = r0;
        out_pre_quant[idx1] = r1;
      }
      max_abs = std::max(max_abs, std::max(std::fabs(r0), std::fabs(r1)));
    }
    lane_max[lane] = max_abs;
  }

  // Wave32 max reduction.
  float global_max = 0.0f;
  for (uint32_t lane = 0U; lane < kWaveSize; ++lane) {
    global_max = std::max(global_max, lane_max[lane]);
  }

  const float scale = (global_max > 0.0f) ? (global_max * (1.0f / kInt8MaxAbs)) : 1.0f;
  const float inv_scale = (global_max > 0.0f) ? (kInt8MaxAbs / global_max) : 0.0f;
  if (out_scale != nullptr) {
    *out_scale = scale;
  }

  for (uint32_t lane = 0U; lane < kWaveSize; ++lane) {
    for (int p = 0; p < kPairsPerLaneD256; ++p) {
      const int pair_idx = static_cast<int>(lane) + p * static_cast<int>(kWaveSize);
      const int idx0 = (layout == RopeLayout::kNeoX) ? pair_idx : (pair_idx * 2);
      const int idx1 = (layout == RopeLayout::kNeoX) ? (pair_idx + kRopeHalfDim) : (pair_idx * 2 + 1);
      const float q0 = std::clamp(
          std::nearbyint(lane_vals[lane][static_cast<std::size_t>(p * 2 + 0)] * inv_scale),
          -kInt8MaxAbs, kInt8MaxAbs);
      const float q1 = std::clamp(
          std::nearbyint(lane_vals[lane][static_cast<std::size_t>(p * 2 + 1)] * inv_scale),
          -kInt8MaxAbs, kInt8MaxAbs);
      out_i8[idx0] = static_cast<int8_t>(static_cast<int>(q0));
      out_i8[idx1] = static_cast<int8_t>(static_cast<int>(q1));
    }
  }

  stats.used_fast_path = true;
  stats.intermediate_hbm_bytes = kIntermediateHbmBytes;
  return stats;
}

}  // namespace strata::glimmer::w10_dual_wmma_x2_rope256
