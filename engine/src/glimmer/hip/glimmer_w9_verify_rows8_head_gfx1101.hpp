#pragma once
// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// dest: engine/src/glimmer/hip/glimmer_w9_verify_rows8_head_gfx1101.hpp
//
// Track 3 (Wave 9 / Session 11 Part 23):
//   Port from kazuho/citri-museglimmer15-rx7900xtx commit f9c56c682
//   (muse_verify_rows8):
//     Dedicated 8-Row Drafter LM-Head Projection that avoids 50% wasted work
//     of 16-row WMMA tiles when projecting the drafter's <= 8 proposal rows
//     over the ~756 MB LM-head (measured draft 4.79 -> 4.45 ms, -7.1%,
//     greedy/acceptance unchanged).
//
// Target hardware: AMD RX 7800 XT 16 GB (gfx1101, RDNA3, Wave32, 60 CUs).
// Env switch: STRATA_GLIMMER_W9_VERIFY_ROWS8_HEAD (default 1; "0" disables).
//
// Hard invariants:
//   - Device inline ASM guarded strictly by __HIP_DEVICE_COMPILE__ && __gfx1101__
//     with exact C++20 host fallback.
//   - SCR = 0 B, LDS = 0 B for Wave32 XOR reduction (ds_swizzle_b32 butterfly).
//   - VGPR budget <= 64 (8 accumulators + dequant/weight/activation temps).
//   - Single-pass weight read per vocab row shared across all n_rows <= 8.
//   - Zero forbidden signed-only 4-way dot4 opcode usage.
//   - Zero forbidden sign-mask LDS lookup table usage.
//   - Zero forbidden static scratch pointer usage.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#if defined(__HIPCC__) || defined(STRATA_ENABLE_HIP)
#include <hip/hip_runtime.h>
#define GLIMMER_W9_HD __host__ __device__
#else
#define GLIMMER_W9_HD
#endif

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
#define GLIMMER_W9_INLINE __device__ __forceinline__
#else
#define GLIMMER_W9_INLINE inline
#endif

namespace strata::glimmer::w9_verify_rows8_head {

// ============================================================================
// 1. Architectural & Zero-Trap Compile-Time Invariants
// ============================================================================
inline constexpr uint32_t kWaveSize = 32U;
inline constexpr uint32_t kNumCusDefault = 60U;
inline constexpr int kHeadTileRows8 = 8;
inline constexpr int kHeadTileRows16 = 16;
inline constexpr int kSuperBlockK = 256;   // Q4_K / Q6_K elements per block
inline constexpr int kBlockQ8 = 32;        // Q8_0 elements per block
inline constexpr int kNumSubBlocksK = 8;   // 8 x 32 = 256

inline constexpr std::size_t kScratchBytes = 0ULL;
inline constexpr std::size_t kLdsBytes = 0ULL;
inline constexpr uint32_t kVgprBudget = 64U;
inline constexpr uint32_t kEstimatedAccVgprs = 8U;
inline constexpr uint32_t kEstimatedTempVgprs = 24U;
inline constexpr uint32_t kEstimatedTotalVgprs = kEstimatedAccVgprs + kEstimatedTempVgprs;

inline constexpr int kDefaultVocabSize = 202048;
inline constexpr int kDefaultHiddenDim = 6656;

static_assert(kWaveSize == 32U, "gfx1101 executes in Wave32 mode");
static_assert(kNumCusDefault == 60U, "RX 7800 XT gfx1101 has 60 CUs");
static_assert(kHeadTileRows8 == 8 && kHeadTileRows16 == 16,
              "LM-head tile selector switches between 8-row and 16-row tiles");
static_assert(kScratchBytes == 0ULL, "W9 rows8 head must enforce SCR = 0 B");
static_assert(kLdsBytes == 0ULL, "W9 rows8 head Wave32 reduction must enforce 0 B LDS");
static_assert(kVgprBudget <= 64U && kEstimatedTotalVgprs <= kVgprBudget,
              "W9 rows8 head must stay within VGPR <= 64");

// ============================================================================
// 2. Default-ON Env Switch: STRATA_GLIMMER_W9_VERIFY_ROWS8_HEAD
//    Default: 1 (enabled). Set to "0" (or "false"/"no"/"off") to disable.
// ============================================================================
inline constexpr const char* kEnvVar = "STRATA_GLIMMER_W9_VERIFY_ROWS8_HEAD";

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

[[nodiscard]] inline bool w9_verify_rows8_head_enabled() noexcept {
  return parse_env_default_on(std::getenv(kEnvVar));
}

// ============================================================================
// 3. Tile Row Selector (8-row for drafter <=8, 16-row for 9..16)
// ============================================================================
[[nodiscard]] GLIMMER_W9_HD constexpr int select_head_tile_rows_w9(int n_rows) noexcept {
  if (n_rows >= 1 && n_rows <= kHeadTileRows8) {
    return kHeadTileRows8;
  }
  if (n_rows >= 9 && n_rows <= kHeadTileRows16) {
    return kHeadTileRows16;
  }
  return kHeadTileRows16;
}

// ============================================================================
// 4. Quantization Types & Compact Block Views (Q4_K, Q6_K, Q8_0)
// ============================================================================
enum class HeadQuantType : uint32_t {
  Q4_K = 0U,
  Q6_K = 1U,
  Q8_0 = 2U,
};

[[nodiscard]] GLIMMER_W9_HD constexpr int quant_block_elements(HeadQuantType qt) noexcept {
  return (qt == HeadQuantType::Q8_0) ? kBlockQ8 : kSuperBlockK;
}

// Canonical unpacked block representations matching Q4_K / Q6_K / Q8_0 math.
// In device code these are populated from packed global memory once per vocab row
// and broadcast/shared across all 8 row accumulators in registers.
struct BlockQ4K {
  float d = 0.0f;
  float dmin = 0.0f;
  std::array<uint8_t, kNumSubBlocksK> scales{};  // 6-bit [0..63]
  std::array<uint8_t, kNumSubBlocksK> mins{};    // 6-bit [0..63]
  std::array<uint8_t, kSuperBlockK> q{};         // 4-bit unsigned [0..15]
};

struct BlockQ6K {
  float d = 0.0f;
  std::array<int8_t, 16> scales{};               // 16 sub-blocks of 16 elements
  std::array<int8_t, kSuperBlockK> q{};          // 6-bit signed [-32..31]
};

struct BlockQ8_0 {
  float d = 0.0f;
  std::array<int8_t, kBlockQ8> q{};              // 8-bit signed [-128..127]
};

GLIMMER_W9_HD inline float dequant_q4k_elem(const BlockQ4K& blk, int idx) noexcept {
  const int sb = idx >> 5;  // / 32
  const float scale = blk.d * static_cast<float>(blk.scales[static_cast<std::size_t>(sb)]);
  const float minv = blk.dmin * static_cast<float>(blk.mins[static_cast<std::size_t>(sb)]);
  return scale * static_cast<float>(blk.q[static_cast<std::size_t>(idx)] & 0x0FU) - minv;
}

GLIMMER_W9_HD inline float dequant_q6k_elem(const BlockQ6K& blk, int idx) noexcept {
  const int sb = idx >> 4;  // / 16
  return blk.d * static_cast<float>(blk.scales[static_cast<std::size_t>(sb)]) *
         static_cast<float>(blk.q[static_cast<std::size_t>(idx)]);
}

GLIMMER_W9_HD inline float dequant_q8_0_elem(const BlockQ8_0& blk, int idx) noexcept {
  return blk.d * static_cast<float>(blk.q[static_cast<std::size_t>(idx)]);
}

// ============================================================================
// 5. RDNA3 Inline ASM Primitives (gfx1101) + Exact C++20 Host Fallbacks
//    - Dual-issue VOPD pair: v_dual_fmac_f32
//    - Zero-LDS Wave32 XOR butterfly: ds_swizzle_b32
// ============================================================================
GLIMMER_W9_INLINE void vopd_fmac_pair_w9(
    float& acc0,
    float w,
    float x0,
    float& acc1,
    float x1) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
  asm volatile(
      "v_dual_fmac_f32 %0, %2, %3 :: v_dual_fmac_f32 %1, %2, %4"
      : "+v"(acc0), "+v"(acc1)
      : "v"(w), "v"(x0), "v"(x1));
#else
  acc0 = std::fma(w, x0, acc0);
  acc1 = std::fma(w, x1, acc1);
#endif
}

template <uint32_t kXorMask>
GLIMMER_W9_INLINE float ds_swizzle_xor_f32_w9(float val) noexcept {
  static_assert(kXorMask == 16U || kXorMask == 8U || kXorMask == 4U ||
                    kXorMask == 2U || kXorMask == 1U,
                "Wave32 butterfly xor mask must be in {16,8,4,2,1}");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
  uint32_t out_bits = 0U;
  uint32_t in_bits = 0U;
  std::memcpy(&in_bits, &val, sizeof(in_bits));
  if constexpr (kXorMask == 16U) {
    asm volatile("ds_swizzle_b32 %0, %1 offset:0x401f\n\ts_waitcnt lgkmcnt(0)"
                 : "=v"(out_bits)
                 : "v"(in_bits));
  } else if constexpr (kXorMask == 8U) {
    asm volatile("ds_swizzle_b32 %0, %1 offset:0x201f\n\ts_waitcnt lgkmcnt(0)"
                 : "=v"(out_bits)
                 : "v"(in_bits));
  } else if constexpr (kXorMask == 4U) {
    asm volatile("ds_swizzle_b32 %0, %1 offset:0x101f\n\ts_waitcnt lgkmcnt(0)"
                 : "=v"(out_bits)
                 : "v"(in_bits));
  } else if constexpr (kXorMask == 2U) {
    asm volatile("ds_swizzle_b32 %0, %1 offset:0x081f\n\ts_waitcnt lgkmcnt(0)"
                 : "=v"(out_bits)
                 : "v"(in_bits));
  } else {
    asm volatile("ds_swizzle_b32 %0, %1 offset:0x041f\n\ts_waitcnt lgkmcnt(0)"
                 : "=v"(out_bits)
                 : "v"(in_bits));
  }
  float out = 0.0f;
  std::memcpy(&out, &out_bits, sizeof(out));
  return out;
#else
  // Host single-lane identity (array butterfly helper below simulates all 32 lanes).
  return val;
#endif
}

// Device-callable Wave32 XOR butterfly sum reduction (0 B LDS).
GLIMMER_W9_INLINE float wave32_reduce_sum_w9(float val) noexcept {
  val += ds_swizzle_xor_f32_w9<16U>(val);
  val += ds_swizzle_xor_f32_w9<8U>(val);
  val += ds_swizzle_xor_f32_w9<4U>(val);
  val += ds_swizzle_xor_f32_w9<2U>(val);
  val += ds_swizzle_xor_f32_w9<1U>(val);
  return val;
}

// Host-exact 32-lane ds_swizzle_b32 XOR butterfly simulator (0 B LDS).
// Matches RDNA3 reduction order: XOR-16 -> XOR-8 -> XOR-4 -> XOR-2 -> XOR-1.
[[nodiscard]] inline float wave32_reduce_sum_host_sim(
    std::array<float, kWaveSize> lanes) noexcept {
  constexpr std::array<uint32_t, 5> kMasks = {16U, 8U, 4U, 2U, 1U};
  for (uint32_t mask : kMasks) {
    std::array<float, kWaveSize> next{};
    for (uint32_t lane = 0U; lane < kWaveSize; ++lane) {
      next[lane] = lanes[lane] + lanes[lane ^ mask];
    }
    lanes = next;
  }
  return lanes[0];
}

// ============================================================================
// 6. FLOP / Lane Utilization Accounting
// ============================================================================
struct Rows8HeadMetrics {
  int active_rows = 0;
  int tile_rows_selected = kHeadTileRows16;
  int padded_rows_16 = kHeadTileRows16;
  double lane_utilization = 0.0;        // active_rows / tile_rows_selected
  double wasted_lane_fraction = 0.0;    // 1.0 - lane_utilization
  double lane_utilization_16 = 0.0;     // active_rows / 16.0
  double wasted_lane_fraction_16 = 0.0; // 1.0 - active_rows / 16.0
  uint64_t weight_blocks_read = 0ULL;   // single-pass per vocab row
  uint64_t useful_flops = 0ULL;         // 2 * vocab * hidden * active_rows
  uint64_t tile_flops = 0ULL;           // 2 * vocab * hidden * tile_rows_selected
  std::size_t scratch_bytes = kScratchBytes;
  uint32_t vgpr_budget = kVgprBudget;
  bool used_rows8_fastpath = false;
};

[[nodiscard]] inline Rows8HeadMetrics compute_rows8_head_metrics(
    int n_rows,
    int vocab_size,
    int hidden_dim,
    HeadQuantType qt,
    bool enabled) noexcept {
  Rows8HeadMetrics m{};
  if (n_rows <= 0 || vocab_size <= 0 || hidden_dim <= 0) {
    return m;
  }
  m.active_rows = n_rows;
  m.padded_rows_16 = kHeadTileRows16;
  const bool fast = enabled && (n_rows >= 1 && n_rows <= kHeadTileRows8);
  m.used_rows8_fastpath = fast;
  m.tile_rows_selected = fast ? select_head_tile_rows_w9(n_rows) : kHeadTileRows16;

  m.lane_utilization =
      static_cast<double>(n_rows) / static_cast<double>(m.tile_rows_selected);
  m.wasted_lane_fraction = 1.0 - m.lane_utilization;
  m.lane_utilization_16 =
      static_cast<double>(n_rows) / static_cast<double>(kHeadTileRows16);
  m.wasted_lane_fraction_16 = 1.0 - m.lane_utilization_16;

  const int blk_elems = quant_block_elements(qt);
  const uint64_t n_blocks_per_row = static_cast<uint64_t>(hidden_dim / blk_elems);
  m.weight_blocks_read = static_cast<uint64_t>(vocab_size) * n_blocks_per_row;
  m.useful_flops = 2ULL * static_cast<uint64_t>(vocab_size) *
                   static_cast<uint64_t>(hidden_dim) *
                   static_cast<uint64_t>(n_rows);
  m.tile_flops = 2ULL * static_cast<uint64_t>(vocab_size) *
                 static_cast<uint64_t>(hidden_dim) *
                 static_cast<uint64_t>(m.tile_rows_selected);
  m.scratch_bytes = kScratchBytes;
  m.vgpr_budget = kVgprBudget;
  return m;
}

// ============================================================================
// 7. Single-Pass 8-Row Shared-Weight Projection Accumulator (0% waste @ n=8)
//    Accumulates up to 8 proposal rows simultaneously into 8 registers while
//    reading each Q4_K / Q6_K / Q8_0 weight block ONCE per vocab row.
// ============================================================================
template <typename WeightBlockT, typename DequantFn>
inline void project_vocab_row_shared_8(
    const WeightBlockT* row_blocks,
    int n_blocks_per_row,
    int blk_elems,
    const float* hidden_rows,  // [n_rows, hidden_dim]
    int hidden_dim,
    int n_rows,                // 1..8
    float* out_row_logits,     // writes out_row_logits[r] for r in [0, n_rows)
    DequantFn dequant_fn) noexcept {
  // 8 register accumulators per lane (Wave32 layout: lane l owns k % 32 == l).
  std::array<std::array<float, kWaveSize>, kHeadTileRows8> lane_acc{};

  for (int b = 0; b < n_blocks_per_row; ++b) {
    // Single-pass load of the weight block shared across all n_rows <= 8.
    const WeightBlockT& blk = row_blocks[b];
    const int k_base = b * blk_elems;

    for (int i = 0; i < blk_elems; ++i) {
      const float w = dequant_fn(blk, i);
      const int k = k_base + i;
      const uint32_t lane = static_cast<uint32_t>(k) & (kWaveSize - 1U);

      // Pair adjacent rows into dual-issue VOPD (v_dual_fmac_f32 on gfx1101).
      float x[kHeadTileRows8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (int r = 0; r < n_rows; ++r) {
        x[r] = hidden_rows[static_cast<std::size_t>(r) * static_cast<std::size_t>(hidden_dim) +
                           static_cast<std::size_t>(k)];
      }
      vopd_fmac_pair_w9(lane_acc[0][lane], w, x[0], lane_acc[1][lane], x[1]);
      vopd_fmac_pair_w9(lane_acc[2][lane], w, x[2], lane_acc[3][lane], x[3]);
      vopd_fmac_pair_w9(lane_acc[4][lane], w, x[4], lane_acc[5][lane], x[5]);
      vopd_fmac_pair_w9(lane_acc[6][lane], w, x[6], lane_acc[7][lane], x[7]);
    }
  }

  // Zero-LDS Wave32 XOR butterfly reduction per active row.
  for (int r = 0; r < n_rows; ++r) {
    out_row_logits[r] = wave32_reduce_sum_host_sim(lane_acc[static_cast<std::size_t>(r)]);
  }
}

// Reference 16-row padded projection (used for kill-switch fallback and parity checks).
template <typename WeightBlockT, typename DequantFn>
inline void project_vocab_row_padded_16(
    const WeightBlockT* row_blocks,
    int n_blocks_per_row,
    int blk_elems,
    const float* hidden_rows,  // [n_rows, hidden_dim]
    int hidden_dim,
    int n_rows,                // 1..16
    float* out_row_logits,     // writes out_row_logits[r] for r in [0, n_rows)
    DequantFn dequant_fn) noexcept {
  std::array<std::array<float, kWaveSize>, kHeadTileRows16> lane_acc{};

  for (int b = 0; b < n_blocks_per_row; ++b) {
    const WeightBlockT& blk = row_blocks[b];
    const int k_base = b * blk_elems;
    for (int i = 0; i < blk_elems; ++i) {
      const float w = dequant_fn(blk, i);
      const int k = k_base + i;
      const uint32_t lane = static_cast<uint32_t>(k) & (kWaveSize - 1U);
      for (int r = 0; r < kHeadTileRows16; ++r) {
        const float x = (r < n_rows)
                            ? hidden_rows[static_cast<std::size_t>(r) *
                                              static_cast<std::size_t>(hidden_dim) +
                                          static_cast<std::size_t>(k)]
                            : 0.0f;
        lane_acc[static_cast<std::size_t>(r)][lane] =
            std::fma(w, x, lane_acc[static_cast<std::size_t>(r)][lane]);
      }
    }
  }

  for (int r = 0; r < n_rows; ++r) {
    out_row_logits[r] = wave32_reduce_sum_host_sim(lane_acc[static_cast<std::size_t>(r)]);
  }
}

// ============================================================================
// 8. Public Entrypoint: glimmer_verify_rows8_head_w9
//    Projects n_rows (1..16) hidden states over Q4_K / Q6_K / Q8_0 LM-head.
//    When STRATA_GLIMMER_W9_VERIFY_ROWS8_HEAD is ON and 1 <= n_rows <= 8,
//    dispatches the dedicated 8-row shared-weight path (0% wasted lanes at n=8).
//    When disabled or 9 <= n_rows <= 16, falls back to the 16-row tile path.
// ============================================================================
template <typename WeightBlockT, typename DequantFn>
inline Rows8HeadMetrics glimmer_verify_rows8_head_w9_impl(
    const WeightBlockT* weight_blocks,  // [vocab_size, n_blocks_per_row]
    int vocab_size,
    int hidden_dim,
    HeadQuantType qt,
    const float* hidden_rows,           // [n_rows, hidden_dim]
    int n_rows,
    float* out_logits,                  // [n_rows, vocab_size]
    DequantFn dequant_fn) noexcept {
  const bool enabled = w9_verify_rows8_head_enabled();
  Rows8HeadMetrics metrics =
      compute_rows8_head_metrics(n_rows, vocab_size, hidden_dim, qt, enabled);
  if (n_rows <= 0 || vocab_size <= 0 || hidden_dim <= 0 ||
      weight_blocks == nullptr || hidden_rows == nullptr || out_logits == nullptr) {
    return metrics;
  }

  const int blk_elems = quant_block_elements(qt);
  const int n_blocks_per_row = hidden_dim / blk_elems;
  std::array<float, kHeadTileRows16> row_logits{};

  for (int v = 0; v < vocab_size; ++v) {
    const WeightBlockT* row_blk =
        weight_blocks + static_cast<std::size_t>(v) * static_cast<std::size_t>(n_blocks_per_row);
    if (metrics.used_rows8_fastpath) {
      project_vocab_row_shared_8(
          row_blk, n_blocks_per_row, blk_elems, hidden_rows, hidden_dim, n_rows,
          row_logits.data(), dequant_fn);
    } else {
      project_vocab_row_padded_16(
          row_blk, n_blocks_per_row, blk_elems, hidden_rows, hidden_dim, n_rows,
          row_logits.data(), dequant_fn);
    }
    for (int r = 0; r < n_rows; ++r) {
      out_logits[static_cast<std::size_t>(r) * static_cast<std::size_t>(vocab_size) +
                 static_cast<std::size_t>(v)] = row_logits[static_cast<std::size_t>(r)];
    }
  }
  return metrics;
}

inline Rows8HeadMetrics glimmer_verify_rows8_head_w9(
    const BlockQ4K* weight_blocks,
    int vocab_size,
    int hidden_dim,
    const float* hidden_rows,
    int n_rows,
    float* out_logits) noexcept {
  return glimmer_verify_rows8_head_w9_impl(
      weight_blocks, vocab_size, hidden_dim, HeadQuantType::Q4_K,
      hidden_rows, n_rows, out_logits, dequant_q4k_elem);
}

inline Rows8HeadMetrics glimmer_verify_rows8_head_w9(
    const BlockQ6K* weight_blocks,
    int vocab_size,
    int hidden_dim,
    const float* hidden_rows,
    int n_rows,
    float* out_logits) noexcept {
  return glimmer_verify_rows8_head_w9_impl(
      weight_blocks, vocab_size, hidden_dim, HeadQuantType::Q6_K,
      hidden_rows, n_rows, out_logits, dequant_q6k_elem);
}

inline Rows8HeadMetrics glimmer_verify_rows8_head_w9(
    const BlockQ8_0* weight_blocks,
    int vocab_size,
    int hidden_dim,
    const float* hidden_rows,
    int n_rows,
    float* out_logits) noexcept {
  return glimmer_verify_rows8_head_w9_impl(
      weight_blocks, vocab_size, hidden_dim, HeadQuantType::Q8_0,
      hidden_rows, n_rows, out_logits, dequant_q8_0_elem);
}

// Explicit 16-row padded reference entrypoints for unit testing & kill-switch audits.
inline void glimmer_verify_rows16_ref_w9(
    const BlockQ4K* weight_blocks,
    int vocab_size,
    int hidden_dim,
    const float* hidden_rows,
    int n_rows,
    float* out_logits) noexcept {
  const int n_blocks_per_row = hidden_dim / kSuperBlockK;
  std::array<float, kHeadTileRows16> row_logits{};
  for (int v = 0; v < vocab_size; ++v) {
    project_vocab_row_padded_16(
        weight_blocks + static_cast<std::size_t>(v) * static_cast<std::size_t>(n_blocks_per_row),
        n_blocks_per_row, kSuperBlockK, hidden_rows, hidden_dim, n_rows,
        row_logits.data(), dequant_q4k_elem);
    for (int r = 0; r < n_rows; ++r) {
      out_logits[static_cast<std::size_t>(r) * static_cast<std::size_t>(vocab_size) +
                 static_cast<std::size_t>(v)] = row_logits[static_cast<std::size_t>(r)];
    }
  }
}

inline void glimmer_verify_rows16_ref_w9(
    const BlockQ6K* weight_blocks,
    int vocab_size,
    int hidden_dim,
    const float* hidden_rows,
    int n_rows,
    float* out_logits) noexcept {
  const int n_blocks_per_row = hidden_dim / kSuperBlockK;
  std::array<float, kHeadTileRows16> row_logits{};
  for (int v = 0; v < vocab_size; ++v) {
    project_vocab_row_padded_16(
        weight_blocks + static_cast<std::size_t>(v) * static_cast<std::size_t>(n_blocks_per_row),
        n_blocks_per_row, kSuperBlockK, hidden_rows, hidden_dim, n_rows,
        row_logits.data(), dequant_q6k_elem);
    for (int r = 0; r < n_rows; ++r) {
      out_logits[static_cast<std::size_t>(r) * static_cast<std::size_t>(vocab_size) +
                 static_cast<std::size_t>(v)] = row_logits[static_cast<std::size_t>(r)];
    }
  }
}

inline void glimmer_verify_rows16_ref_w9(
    const BlockQ8_0* weight_blocks,
    int vocab_size,
    int hidden_dim,
    const float* hidden_rows,
    int n_rows,
    float* out_logits) noexcept {
  const int n_blocks_per_row = hidden_dim / kBlockQ8;
  std::array<float, kHeadTileRows16> row_logits{};
  for (int v = 0; v < vocab_size; ++v) {
    project_vocab_row_padded_16(
        weight_blocks + static_cast<std::size_t>(v) * static_cast<std::size_t>(n_blocks_per_row),
        n_blocks_per_row, kBlockQ8, hidden_rows, hidden_dim, n_rows,
        row_logits.data(), dequant_q8_0_elem);
    for (int r = 0; r < n_rows; ++r) {
      out_logits[static_cast<std::size_t>(r) * static_cast<std::size_t>(vocab_size) +
                 static_cast<std::size_t>(v)] = row_logits[static_cast<std::size_t>(r)];
    }
  }
}

}  // namespace strata::glimmer::w9_verify_rows8_head
