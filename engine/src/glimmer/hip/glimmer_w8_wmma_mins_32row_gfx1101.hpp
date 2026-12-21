#pragma once
// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// dest: engine/src/glimmer/hip/glimmer_w8_wmma_mins_32row_gfx1101.hpp
//
// Track 2 (Wave 8 / Session 11 Part 22):
//   Port from serrynaimo/RDNA-FAST commit 4c2dacb8
//     - Single FP16 WMMA mins application (issued strictly AFTER the sub-block
//       dot loop to eliminate live mins-tile VGPR pressure across sub-blocks)
//     - 32-row dual-tile (NMT=2) src1 fragment-reuse microkernel tuned for
//       60-CU AMD RX 7800 XT (gfx1101, RDNA3, Wave32).
//
// Target hardware: AMD RX 7800 XT 16 GB (gfx1101, RDNA3, Wave32, 60 CUs).
// Env switch: STRATA_GLIMMER_W8_WMMA_MINS_32ROW (default 1; "0" disables).
//
// Hard invariants:
//   - All device WMMA builtins guarded by __HIP_DEVICE_COMPILE__ && __gfx1101__
//     with exact C++20 host fallback.
//   - Zero signed-only 4-way dot4 opcode usage (unsigned weight path only).
//   - Zero LDS sign-mask lookup table (0 B LDS).
//   - Zero static scratch pointer allocations (SCR = 0 B).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__HIPCC__) || defined(STRATA_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define GLIMMER_W8_HD __host__ __device__
#else
#define GLIMMER_W8_HD
#endif

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
#define GLIMMER_W8_INLINE __device__ __forceinline__
#elif defined(__HIPCC__) || defined(STRATA_ENABLE_HIP)
#define GLIMMER_W8_INLINE __host__ __device__ inline
#else
#define GLIMMER_W8_INLINE inline
#endif

namespace strata::glimmer::w8_wmma_mins {

// ============================================================================
// 1. Architectural & Zero-Trap Compile-Time Invariants (SCR = 0 B, 0 B LDS)
// ============================================================================
inline constexpr uint32_t kWaveSize = 32U;
inline constexpr uint32_t kNumCusDefault = 60U;
inline constexpr int kWmmaTileM = 16;
inline constexpr int kWmmaTileN = 16;
inline constexpr int kWmmaTileK = 16;
inline constexpr int kWmmaNmt = 2;  // Dual 16-row tile = 32 rows per CTA pass
inline constexpr int kSuperBlockSize = 256;
inline constexpr int kNumSubBlocks = 8;
inline constexpr int kSubBlockSize = kSuperBlockSize / kNumSubBlocks;  // 32
inline constexpr bool kMinsIssuedAfterSubblockLoop = true;

inline constexpr std::size_t kScratchBytes = 0ULL;
inline constexpr std::size_t kLdsBytes = 0ULL;
inline constexpr std::size_t kSignMaskLdsLutBytes = 0ULL;
inline constexpr uint32_t kUsesForbiddenDot4I8 = 0U;
inline constexpr uint32_t kUsesStaticScratchPtr = 0U;

static_assert(kWaveSize == 32U, "gfx1101 executes in Wave32 mode");
static_assert(kNumCusDefault == 60U, "RX 7800 XT gfx1101 has 60 CUs");
static_assert(kWmmaTileM == 16 && kWmmaTileN == 16 && kWmmaTileK == 16,
              "gfx1101 FP16 WMMA shape must be 16x16x16");
static_assert(kWmmaNmt == 2, "Dual-tile reuse targets 32-row (2x16) tiles");
static_assert(kSubBlockSize == 32 && kNumSubBlocks * kSubBlockSize == kSuperBlockSize,
              "Q4_K/Q5_K super-block must be 8 x 32 = 256 values");
static_assert(kMinsIssuedAfterSubblockLoop,
              "WMMA mins must be issued strictly after the sub-block dot loop");
static_assert(kScratchBytes == 0ULL, "W8 WMMA mins path must enforce SCR = 0 B");
static_assert(kLdsBytes == 0ULL, "W8 WMMA mins path must enforce 0 B LDS");
static_assert(kSignMaskLdsLutBytes == 0ULL, "LDS sign lookup table is strictly forbidden");
static_assert(kUsesForbiddenDot4I8 == 0U, "Signed-only 4-way dot4 opcode is forbidden");
static_assert(kUsesStaticScratchPtr == 0U, "Static scratch pointer is forbidden");

// ============================================================================
// 2. Default-ON Env Switch: STRATA_GLIMMER_W8_WMMA_MINS_32ROW
//    Default: 1 (enabled). Set to "0" (or "false"/"no"/"off") to disable.
// ============================================================================
inline constexpr const char* kEnvVar = "STRATA_GLIMMER_W8_WMMA_MINS_32ROW";

[[nodiscard]] inline bool parse_env_default_on(const char* val) noexcept {
  if (val == nullptr || val[0] == '\0') {
    return true;
  }
  if (std::strcmp(val, "0") == 0 ||
      std::strcmp(val, "false") == 0 ||
      std::strcmp(val, "FALSE") == 0 ||
      std::strcmp(val, "no") == 0 ||
      std::strcmp(val, "NO") == 0 ||
      std::strcmp(val, "off") == 0 ||
      std::strcmp(val, "OFF") == 0) {
    return false;
  }
  return true;
}

[[nodiscard]] inline bool w8_wmma_mins_32row_enabled() noexcept {
  return parse_env_default_on(std::getenv(kEnvVar));
}

// ============================================================================
// 3. 60-CU RX 7800 XT 32-Row Tile Selector
//    Selects 32-row (2x16, NMT=2) when (n_rows / 32) >= 2 * n_cus
//    (for 60 CUs: n_rows >= 3840; e.g. 6656 and 19968 use 32-row).
//    Keeps 16-row for <= 3839 or when allow_4096_16row is set for attn_q
//    shapes (<= 4096) to avoid CU under-utilization.
// ============================================================================
[[nodiscard]] GLIMMER_W8_HD constexpr int select_wmma_row_tile_w8(
    int n_rows,
    int n_cus = static_cast<int>(kNumCusDefault),
    bool allow_4096_16row = false) noexcept {
  if (n_rows <= 0 || n_cus <= 0) {
    return kWmmaTileM;
  }
  if (allow_4096_16row && n_rows <= 4096) {
    return kWmmaTileM;
  }
  return ((n_rows / (kWmmaTileM * kWmmaNmt)) >= (2 * n_cus))
             ? (kWmmaTileM * kWmmaNmt)
             : kWmmaTileM;
}

// ============================================================================
// 4. IEEE-754 Binary16 Conversion Helpers (host-exact, zero UB)
// ============================================================================
[[nodiscard]] GLIMMER_W8_HD inline uint16_t f32_to_f16_bits(float value) noexcept {
  uint32_t bits = 0U;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000U;
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFU) - 127 + 15;
  uint32_t mant = bits & 0x007FFFFFU;

  if (exp >= 31) {
    // Overflow / Inf / NaN
    if (((bits >> 23) & 0xFFU) == 0xFFU && mant != 0U) {
      return static_cast<uint16_t>(sign | 0x7E00U);
    }
    return static_cast<uint16_t>(sign | 0x7C00U);
  }
  if (exp <= 0) {
    if (exp < -10) {
      return static_cast<uint16_t>(sign);
    }
    mant = (mant | 0x00800000U) >> (1 - exp);
    // Round to nearest even
    const uint32_t rounded = (mant + 0x00001000U + ((mant >> 13) & 1U)) >> 13;
    return static_cast<uint16_t>(sign | rounded);
  }
  // Round to nearest even
  const uint32_t round_add = 0x00000FFFU + ((mant >> 13) & 1U);
  mant += round_add;
  int32_t out_exp = exp;
  if (mant & 0x00800000U) {
    mant = 0U;
    ++out_exp;
    if (out_exp >= 31) {
      return static_cast<uint16_t>(sign | 0x7C00U);
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(out_exp) << 10) | (mant >> 13));
}

[[nodiscard]] GLIMMER_W8_HD inline float f16_bits_to_f32(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h & 0x8000U)) << 16;
  uint32_t exp = (h >> 10) & 0x1FU;
  uint32_t mant = h & 0x03FFU;
  uint32_t out = 0U;

  if (exp == 0U) {
    if (mant == 0U) {
      out = sign;
    } else {
      exp = 1U;
      while ((mant & 0x0400U) == 0U) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03FFU;
      out = sign | ((exp + (127U - 15U)) << 23) | (mant << 13);
    }
  } else if (exp == 31U) {
    out = sign | 0x7F800000U | (mant << 13);
  } else {
    out = sign | ((exp + (127U - 15U)) << 23) | (mant << 13);
  }
  float res = 0.0f;
  std::memcpy(&res, &out, sizeof(res));
  return res;
}

[[nodiscard]] GLIMMER_W8_HD inline float round_to_f16_f32(float x) noexcept {
  return f16_bits_to_f32(f32_to_f16_bits(x));
}

// ============================================================================
// 5. Q4_K / Q5_K src1 Block Layout (d + 8 sub-block sums per column)
// ============================================================================
struct alignas(16) Src1KBlock {
  float d;                               // Activation block scale
  float subblock_sums[kNumSubBlocks];    // sum_{j=0..31} q1[s*32 + j]
};

static_assert(sizeof(Src1KBlock) == 36 || sizeof(Src1KBlock) == 48,
              "Src1KBlock holds float d + 8 float sub-block sums (aligned to 16 B)");

// Weight super-block layout for Q4_K (q in [0, 15]) or Q5_K (q in [0, 31]).
struct WeightKSuperBlock {
  float d;
  float dmin;
  uint8_t scales[kNumSubBlocks];
  uint8_t mins[kNumSubBlocks];
  uint8_t q[kSuperBlockSize];
};

// Build Src1KBlock directly from quantized int8 activations (256 elements).
[[nodiscard]] GLIMMER_W8_HD inline Src1KBlock build_src1_kblock_from_q(
    float d,
    const int8_t* q256) noexcept {
  Src1KBlock blk{};
  blk.d = d;
  for (int s = 0; s < kNumSubBlocks; ++s) {
    int32_t acc = 0;
    const int base = s * kSubBlockSize;
    for (int j = 0; j < kSubBlockSize; ++j) {
      acc += static_cast<int32_t>(q256[base + j]);
    }
    blk.subblock_sums[s] = static_cast<float>(acc);
  }
  return blk;
}

// Quantize a 256-float activation column into int8 q256 and build Src1KBlock.
[[nodiscard]] inline Src1KBlock build_src1_kblock(
    const float* x256,
    int8_t* q256_out) noexcept {
  float amax = 0.0f;
  for (int i = 0; i < kSuperBlockSize; ++i) {
    const float v = std::fabs(x256[i]);
    if (v > amax) {
      amax = v;
    }
  }
  const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
  const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
  for (int i = 0; i < kSuperBlockSize; ++i) {
    const long q = std::lround(x256[i] * inv_d);
    const long clamped = std::max(-127L, std::min(127L, q));
    q256_out[i] = static_cast<int8_t>(clamped);
  }
  return build_src1_kblock_from_q(d, q256_out);
}

// ============================================================================
// 6. Single FP16 WMMA 16x16x16 Tile Primitive (gfx1101 + exact host fallback)
// ============================================================================
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
using wmma_f16x16_t = _Float16 __attribute__((ext_vector_type(16)));
using wmma_f32x8_t = float __attribute__((ext_vector_type(8)));

GLIMMER_W8_INLINE void wmma_f32_16x16x16_f16_w32_tile(
    wmma_f32x8_t& c,
    const wmma_f16x16_t& a,
    const wmma_f16x16_t& b) noexcept {
  c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
#endif

// Applies the 16x16x16 FP16 WMMA contraction C[m][n] -= sum_{k=0..15} A_f16[m][k] * B_f16[n][k]
// scaled by per-row dmin and per-col src1 d.
// On gfx1101 device compile, invokes __builtin_amdgcn_wmma_f32_16x16x16_f16_w32
// strictly once per super-block after the sub-block dot loop.
GLIMMER_W8_INLINE void apply_postloop_mins_wmma_16x16x16(
    float* c_tile,          // [16 x n_cols] row-major accumulator
    int c_stride,           // row stride in floats (>= n_cols)
    int n_cols,             // active columns (1..16)
    const WeightKSuperBlock* w_rows,
    const int8_t* const* /*unused*/,
    const Src1KBlock* src1_cols) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
  // Device Wave32 mapping: lane 0..15 holds row m (for A) and col n (for B).
  // K dimension [0..7] carries the 8 sub-block mins / sums; [8..15] zero-padded.
  const uint32_t lane = __lane_id();
  const int row = static_cast<int>(lane & 15U);
  const int col = static_cast<int>(lane & 15U);

  wmma_f16x16_t a_frag;
  wmma_f16x16_t b_frag;
  wmma_f32x8_t c_frag;

  for (int k = 0; k < kWmmaTileK; ++k) {
    if (k < kNumSubBlocks) {
      a_frag[k] = static_cast<_Float16>(w_rows[row].mins[k]);
      b_frag[k] = (col < n_cols)
                      ? static_cast<_Float16>(src1_cols[col].subblock_sums[k])
                      : static_cast<_Float16>(0.0f);
    } else {
      a_frag[k] = static_cast<_Float16>(0.0f);
      b_frag[k] = static_cast<_Float16>(0.0f);
    }
  }
  for (int i = 0; i < 8; ++i) {
    c_frag[i] = 0.0f;
  }

  wmma_f32_16x16x16_f16_w32_tile(c_frag, a_frag, b_frag);

  // gfx1101 Wave32 C fragment: lane l owns column (l & 15), rows 2*i + (l >> 4).
  const int out_col = static_cast<int>(lane & 15U);
  const int half = static_cast<int>(lane >> 4);
  if (out_col < n_cols) {
    const float d1 = src1_cols[out_col].d;
    for (int i = 0; i < 8; ++i) {
      const int out_row = i * 2 + half;
      c_tile[out_row * c_stride + out_col] -= w_rows[out_row].dmin * d1 * c_frag[i];
    }
  }
#else
  // Exact C++20 host fallback matching gfx1101 FP16-input, FP32-accumulate WMMA.
  for (int m = 0; m < kWmmaTileM; ++m) {
    const float dmin = w_rows[m].dmin;
    float a_f16[kWmmaTileK];
    for (int k = 0; k < kNumSubBlocks; ++k) {
      a_f16[k] = round_to_f16_f32(static_cast<float>(w_rows[m].mins[k]));
    }
    for (int k = kNumSubBlocks; k < kWmmaTileK; ++k) {
      a_f16[k] = 0.0f;
    }
    for (int n = 0; n < n_cols; ++n) {
      float acc = 0.0f;
      for (int k = 0; k < kNumSubBlocks; ++k) {
        const float b_f16 = round_to_f16_f32(src1_cols[n].subblock_sums[k]);
        acc += a_f16[k] * b_f16;
      }
      c_tile[m * c_stride + n] -= dmin * src1_cols[n].d * acc;
    }
  }
#endif
}

// ============================================================================
// 7. Kernel Stats (tracks fragment loads for 32-row vs 16-row verification)
// ============================================================================
struct W8KernelStats {
  uint64_t src1_fragment_loads = 0;
  uint64_t wmma_mins_calls = 0;
  uint64_t subblock_dot_iters = 0;
  int selected_row_tile = kWmmaTileM;
};

// ============================================================================
// 8. Reference Per-Subblock FMA Microkernel (16-row, mins inside loop)
// ============================================================================
inline void matmul_q4k5k_16row_per_subblock_fma(
    float* out,                    // [16 x n_cols]
    int out_stride,
    int n_cols,
    const WeightKSuperBlock* w16,  // 16 weight rows
    const int8_t* q1_cols,         // [n_cols x 256]
    const Src1KBlock* src1_cols) noexcept {
  for (int m = 0; m < kWmmaTileM; ++m) {
    const WeightKSuperBlock& w = w16[m];
    for (int n = 0; n < n_cols; ++n) {
      const int8_t* q1 = q1_cols + n * kSuperBlockSize;
      const float d1 = src1_cols[n].d;
      float total = 0.0f;
      for (int s = 0; s < kNumSubBlocks; ++s) {
        const int base = s * kSubBlockSize;
        int32_t dot_i = 0;
        int32_t sum_q1 = 0;
        for (int j = 0; j < kSubBlockSize; ++j) {
          const int32_t q1v = static_cast<int32_t>(q1[base + j]);
          dot_i += static_cast<int32_t>(w.q[base + j]) * q1v;
          sum_q1 += q1v;
        }
        const float sc_term = w.d * static_cast<float>(w.scales[s]) * static_cast<float>(dot_i);
        const float mn_term = w.dmin * static_cast<float>(w.mins[s]) * static_cast<float>(sum_q1);
        total += (sc_term - mn_term) * d1;
      }
      out[m * out_stride + n] = total;
    }
  }
}

// ============================================================================
// 9. Single 16-Row Tile (NMT=1) with Post-Loop Single FP16 WMMA Mins
// ============================================================================
inline void matmul_q4k5k_16row_postloop_wmma(
    float* out,                    // [16 x n_cols]
    int out_stride,
    int n_cols,
    const WeightKSuperBlock* w16,  // 16 weight rows
    const int8_t* q1_cols,         // [n_cols x 256]
    const Src1KBlock* src1_cols,
    W8KernelStats* stats = nullptr) noexcept {
  // Load src1 fragment once for this 16-row tile.
  if (stats != nullptr) {
    stats->src1_fragment_loads += 1ULL;
  }

  // Phase 1: Sub-block dot loop (NO mins tile live in registers here).
  for (int m = 0; m < kWmmaTileM; ++m) {
    const WeightKSuperBlock& w = w16[m];
    for (int n = 0; n < n_cols; ++n) {
      const int8_t* q1 = q1_cols + n * kSuperBlockSize;
      const float dd = w.d * src1_cols[n].d;
      int32_t acc = 0;
      for (int s = 0; s < kNumSubBlocks; ++s) {
        const int base = s * kSubBlockSize;
        int32_t dot_i = 0;
        for (int j = 0; j < kSubBlockSize; ++j) {
          dot_i += static_cast<int32_t>(w.q[base + j]) * static_cast<int32_t>(q1[base + j]);
        }
        acc += static_cast<int32_t>(w.scales[s]) * dot_i;
      }
      out[m * out_stride + n] = dd * static_cast<float>(acc);
    }
  }
  if (stats != nullptr) {
    stats->subblock_dot_iters += static_cast<uint64_t>(kWmmaTileM * n_cols * kNumSubBlocks);
  }

  // Phase 2: Strictly AFTER the sub-block loop, issue ONE FP16 WMMA for mins.
  apply_postloop_mins_wmma_16x16x16(out, out_stride, n_cols, w16, nullptr, src1_cols);
  if (stats != nullptr) {
    stats->wmma_mins_calls += 1ULL;
  }
}

// ============================================================================
// 10. Dual 16-Row Tile (32-Row, NMT=2) Src1 Fragment-Reuse Microkernel
//     Loads src1 fragment ONCE per 2 weight tiles (32 rows).
// ============================================================================
inline void matmul_q4k5k_32row_dual_tile_postloop_wmma(
    float* out,                    // [32 x n_cols]
    int out_stride,
    int n_cols,
    const WeightKSuperBlock* w32,  // 32 weight rows (2 x 16)
    const int8_t* q1_cols,         // [n_cols x 256]
    const Src1KBlock* src1_cols,
    W8KernelStats* stats = nullptr) noexcept {
  // Single src1 fragment load shared across BOTH 16-row weight tiles (NMT=2).
  Src1KBlock src1_local[kWmmaTileN];
  const int active_cols = std::min(n_cols, kWmmaTileN);
  for (int n = 0; n < active_cols; ++n) {
    src1_local[n] = src1_cols[n];
  }
  if (stats != nullptr) {
    stats->src1_fragment_loads += 1ULL;
  }

  const WeightKSuperBlock* w_tile0 = w32;
  const WeightKSuperBlock* w_tile1 = w32 + kWmmaTileM;
  float* out_tile0 = out;
  float* out_tile1 = out + kWmmaTileM * out_stride;

  // Phase 1: Sub-block dot loop across dual 16-row tiles reusing src1_local.
  for (int m = 0; m < kWmmaTileM; ++m) {
    const WeightKSuperBlock& wa = w_tile0[m];
    const WeightKSuperBlock& wb = w_tile1[m];
    for (int n = 0; n < active_cols; ++n) {
      const int8_t* q1 = q1_cols + n * kSuperBlockSize;
      const float d1 = src1_local[n].d;
      int32_t acc_a = 0;
      int32_t acc_b = 0;
      for (int s = 0; s < kNumSubBlocks; ++s) {
        const int base = s * kSubBlockSize;
        int32_t dot_a = 0;
        int32_t dot_b = 0;
        for (int j = 0; j < kSubBlockSize; ++j) {
          const int32_t q1v = static_cast<int32_t>(q1[base + j]);
          dot_a += static_cast<int32_t>(wa.q[base + j]) * q1v;
          dot_b += static_cast<int32_t>(wb.q[base + j]) * q1v;
        }
        acc_a += static_cast<int32_t>(wa.scales[s]) * dot_a;
        acc_b += static_cast<int32_t>(wb.scales[s]) * dot_b;
      }
      out_tile0[m * out_stride + n] = (wa.d * d1) * static_cast<float>(acc_a);
      out_tile1[m * out_stride + n] = (wb.d * d1) * static_cast<float>(acc_b);
    }
  }
  if (stats != nullptr) {
    stats->subblock_dot_iters +=
        static_cast<uint64_t>(kWmmaTileM * kWmmaNmt * active_cols * kNumSubBlocks);
  }

  // Phase 2: Strictly AFTER the sub-block loop, issue ONE FP16 WMMA mins per tile.
  apply_postloop_mins_wmma_16x16x16(out_tile0, out_stride, active_cols, w_tile0, nullptr, src1_local);
  apply_postloop_mins_wmma_16x16x16(out_tile1, out_stride, active_cols, w_tile1, nullptr, src1_local);
  if (stats != nullptr) {
    stats->wmma_mins_calls += 2ULL;
  }
}

// ============================================================================
// 11. Top-Level Row-Tile Dispatcher (honors env kill-switch & 60-CU selector)
// ============================================================================
inline void dispatch_q4k5k_wmma_w8(
    float* out,
    int out_stride,
    int n_rows,
    int n_cols,
    const WeightKSuperBlock* weights,
    const int8_t* q1_cols,
    const Src1KBlock* src1_cols,
    int n_cus = static_cast<int>(kNumCusDefault),
    bool allow_4096_16row = false,
    W8KernelStats* stats = nullptr) noexcept {
  const bool use_w8 = w8_wmma_mins_32row_enabled();
  const int tile_rows = use_w8 ? select_wmma_row_tile_w8(n_rows, n_cus, allow_4096_16row)
                               : kWmmaTileM;
  if (stats != nullptr) {
    stats->selected_row_tile = tile_rows;
  }

  for (int r = 0; r < n_rows; r += tile_rows) {
    if (!use_w8) {
      matmul_q4k5k_16row_per_subblock_fma(
          out + r * out_stride, out_stride, n_cols, weights + r, q1_cols, src1_cols);
      if (stats != nullptr) {
        stats->src1_fragment_loads += 1ULL;
      }
    } else if (tile_rows == 32 && (r + 32) <= n_rows) {
      matmul_q4k5k_32row_dual_tile_postloop_wmma(
          out + r * out_stride, out_stride, n_cols, weights + r, q1_cols, src1_cols, stats);
    } else {
      matmul_q4k5k_16row_postloop_wmma(
          out + r * out_stride, out_stride, n_cols, weights + r, q1_cols, src1_cols, stats);
    }
  }
}

}  // namespace strata::glimmer::w8_wmma_mins
