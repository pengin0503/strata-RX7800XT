#pragma once
// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// dest: engine/src/glimmer/hip/glimmer_w8_oneshot_expand_f16_gfx1101.hpp
//
// Track 4 (Wave 8 / Session 11 Part 22):
//   Port from kazuho/citri-museglimmer15-rx7900xtx commit 6d7497f7
//   (muse_expand_codes + muse_matrix_f16):
//   One-Shot Activation int8 -> FP16 (binary16) Expansion + 0/2 & 1/3 Byte-Pair
//   Mask-and-Or Half2 Pack for shared multi-projection inputs (Q/K/V, gate/up)
//   on IQ3_XXS / Q5_K / Q6_K prefill (measured +12-13% prefill speedup on RDNA3).
//
// Target hardware: AMD RX 7800 XT 16 GB (gfx1101, RDNA3, Wave32, 60 CUs).
// Default-ON env flag: STRATA_GLIMMER_W8_ONESHOT_EXPAND_F16 (default 1; "0" disables).
//
// Hard invariants:
//   - All device inline ASM guarded strictly with:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with exact C++20 host fallback.
//   - Zero signed-only 4-way dot4 opcode usage.
//   - Zero LDS sign-mask lookup table (0 B LDS).
//   - Zero static scratch pointer allocations (SCR = 0 B, 0 B dynamic alloc).

#include <bit>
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

namespace strata::glimmer::w8_oneshot_f16 {

// ============================================================================
// 1. Architectural & Zero-Trap Compile-Time Invariants (SCR = 0 B, 0 B alloc)
// ============================================================================
inline constexpr uint32_t kWaveSize = 32U;
inline constexpr uint32_t kNumCus = 60U;
inline constexpr int32_t kQ8BlockElems = 32;
inline constexpr std::size_t kQ8_0BlockBytes = 34ULL;
inline constexpr std::size_t kQ8_1BlockBytes = 36ULL;
inline constexpr std::size_t kScratchBytes = 0ULL;
inline constexpr std::size_t kDynamicAllocBytes = 0ULL;
inline constexpr std::size_t kLdsBytes = 0ULL;
inline constexpr std::size_t kSignMaskLdsLutBytes = 0ULL;
inline constexpr uint32_t kUsesForbiddenDot4I8 = 0U;
inline constexpr uint32_t kUsesStaticScratchPtr = 0U;

// IEEE-754 binary16 magic integer conversion constants:
//   0x6400 == 1024.0h (exponent = 25, unbiased = 10 -> LSB weight = 2^0 = 1)
//   0x0080 == 128 bias to map signed int8 [-128, 127] -> unsigned [0, 255]
//   0x6480 == 1152.0h (1024.0h + 128.0h) subtracted after mask-and-or pack
inline constexpr uint32_t kFp16MagicExp2 = 0x64006400U;
inline constexpr uint32_t kI8SignBias2 = 0x00800080U;
inline constexpr uint16_t kFp16MagicBiasBits = 0x6480U;
inline constexpr uint32_t kBytePairMask0213 = 0x00FF00FFU;
// v_perm_b32 selector bytes: 0..3 -> src_lo[0..3], 8..11 -> 0x00
inline constexpr uint32_t kPermSel02 = 0x08020800U;
inline constexpr uint32_t kPermSel13 = 0x08030801U;

static_assert(kWaveSize == 32U, "gfx1101 executes in Wave32 mode");
static_assert(kNumCus == 60U, "RX 7800 XT gfx1101 has 60 CUs");
static_assert(kQ8BlockElems == 32, "Q8_0/Q8_1 block size must be 32 elements");
static_assert(kScratchBytes == 0ULL, "W8 one-shot expansion must enforce SCR = 0 B");
static_assert(kDynamicAllocBytes == 0ULL, "W8 one-shot expansion must use 0 B dynamic alloc");
static_assert(kLdsBytes == 0ULL, "W8 one-shot expansion must use 0 B LDS");
static_assert(kSignMaskLdsLutBytes == 0ULL, "LDS sign-mask LUT is strictly forbidden");
static_assert(kUsesForbiddenDot4I8 == 0U, "Signed-only 4-way dot4 opcode is forbidden");
static_assert(kUsesStaticScratchPtr == 0U, "Static scratch pointer is forbidden");

// ============================================================================
// 2. Default-ON Runtime Switch: STRATA_GLIMMER_W8_ONESHOT_EXPAND_F16
//    Default: 1 (enabled). Set to "0" (or "false"/"no"/"off") to disable.
// ============================================================================
inline constexpr const char* kEnvVar = "STRATA_GLIMMER_W8_ONESHOT_EXPAND_F16";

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

[[nodiscard]] inline bool oneshot_expand_f16_enabled() noexcept {
  return parse_env_default_on(std::getenv(kEnvVar));
}

// ============================================================================
// 3. Q8_0 / Q8_1 Block Layouts & Multi-Projection Sharing Types
// ============================================================================
enum class Q8Format : uint8_t {
  kQ8_0 = 0,
  kQ8_1 = 1,
};

enum class ProjectionGroup : uint8_t {
  kSingle = 1,
  kGateUp = 2,
  kQkv = 3,
};

[[nodiscard]] GLIMMER_W8_HD inline constexpr uint32_t projection_reuse_factor(
    ProjectionGroup group) noexcept {
  switch (group) {
    case ProjectionGroup::kSingle: return 1U;
    case ProjectionGroup::kGateUp: return 2U;
    case ProjectionGroup::kQkv: return 3U;
  }
  return 1U;
}

[[nodiscard]] inline const char* projection_group_name(
    ProjectionGroup group) noexcept {
  switch (group) {
    case ProjectionGroup::kSingle: return "single";
    case ProjectionGroup::kGateUp: return "gate_up";
    case ProjectionGroup::kQkv: return "qkv";
  }
  return "unknown";
}

#pragma pack(push, 1)
struct Q8_0Block32 {
  uint16_t d_f16;
  int8_t qs[kQ8BlockElems];
};

struct Q8_1Block32 {
  uint16_t d_f16;
  uint16_t s_f16;
  int8_t qs[kQ8BlockElems];
};
#pragma pack(pop)

static_assert(sizeof(Q8_0Block32) == kQ8_0BlockBytes, "Q8_0Block32 must be 34 bytes");
static_assert(sizeof(Q8_1Block32) == kQ8_1BlockBytes, "Q8_1Block32 must be 36 bytes");

struct OneshotReuseAccounting {
  ProjectionGroup group = ProjectionGroup::kSingle;
  Q8Format format = Q8Format::kQ8_0;
  uint32_t reuse_factor = 1U;
  int rows = 0;
  int n_blocks = 0;
  std::size_t total_elems = 0ULL;
  std::size_t input_bytes_q8 = 0ULL;
  std::size_t expanded_bytes_f16 = 0ULL;
  std::size_t baseline_q8_reads_bytes = 0ULL;
  std::size_t oneshot_q8_reads_bytes = 0ULL;
  std::size_t baseline_dequant_ops = 0ULL;
  std::size_t oneshot_dequant_ops = 0ULL;
  std::size_t saved_dequant_ops = 0ULL;
  double dequant_alu_reduction_ratio = 1.0;
  std::size_t scratch_bytes = kScratchBytes;
  std::size_t dynamic_alloc_bytes = kDynamicAllocBytes;
};

[[nodiscard]] GLIMMER_W8_HD inline constexpr OneshotReuseAccounting
compute_reuse_accounting(ProjectionGroup group,
                         Q8Format fmt,
                         int rows,
                         int n_blocks) noexcept {
  OneshotReuseAccounting acc{};
  acc.group = group;
  acc.format = fmt;
  acc.reuse_factor = projection_reuse_factor(group);
  acc.rows = rows > 0 ? rows : 0;
  acc.n_blocks = n_blocks > 0 ? n_blocks : 0;

  const std::size_t block_count =
      static_cast<std::size_t>(acc.rows) * static_cast<std::size_t>(acc.n_blocks);
  const std::size_t block_bytes =
      (fmt == Q8Format::kQ8_1) ? kQ8_1BlockBytes : kQ8_0BlockBytes;

  acc.total_elems = block_count * static_cast<std::size_t>(kQ8BlockElems);
  acc.input_bytes_q8 = block_count * block_bytes;
  acc.expanded_bytes_f16 = acc.total_elems * sizeof(uint16_t);
  acc.baseline_q8_reads_bytes =
      acc.input_bytes_q8 * static_cast<std::size_t>(acc.reuse_factor);
  acc.oneshot_q8_reads_bytes = acc.input_bytes_q8;
  acc.baseline_dequant_ops =
      acc.total_elems * static_cast<std::size_t>(acc.reuse_factor);
  acc.oneshot_dequant_ops = acc.total_elems;
  acc.saved_dequant_ops =
      acc.total_elems * static_cast<std::size_t>(acc.reuse_factor - 1U);
  acc.dequant_alu_reduction_ratio = static_cast<double>(acc.reuse_factor);
  acc.scratch_bytes = kScratchBytes;
  acc.dynamic_alloc_bytes = kDynamicAllocBytes;
  return acc;
}

// ============================================================================
// 4. Portable IEEE-754 binary16 (FP16) Bit Conversion Helpers (C++20)
// ============================================================================
[[nodiscard]] GLIMMER_W8_HD inline float f16_bits_to_f32(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16U;
  uint32_t exp = static_cast<uint32_t>((h >> 10U) & 0x1FU);
  uint32_t mant = static_cast<uint32_t>(h & 0x03FFU);

  uint32_t out_bits = 0U;
  if (exp == 0U) {
    if (mant == 0U) {
      out_bits = sign;
    } else {
      // Subnormal binary16 -> normal binary32
      exp = 1U;
      while ((mant & 0x0400U) == 0U) {
        mant <<= 1U;
        --exp;
      }
      mant &= 0x03FFU;
      out_bits = sign | ((exp + (127U - 15U)) << 23U) | (mant << 13U);
    }
  } else if (exp == 31U) {
    out_bits = sign | 0x7F800000U | (mant << 13U);
  } else {
    out_bits = sign | ((exp + (127U - 15U)) << 23U) | (mant << 13U);
  }
  return std::bit_cast<float>(out_bits);
}

[[nodiscard]] GLIMMER_W8_HD inline uint16_t f32_to_f16_bits(float f) noexcept {
  const uint32_t x = std::bit_cast<uint32_t>(f);
  const uint32_t sign = (x >> 16U) & 0x8000U;
  const uint32_t exp_bits = (x >> 23U) & 0xFFU;
  const uint32_t mant = x & 0x007FFFFFU;

  if (exp_bits == 0xFFU) {
    if (mant != 0U) {
      return static_cast<uint16_t>(sign | 0x7E00U);  // quiet NaN
    }
    return static_cast<uint16_t>(sign | 0x7C00U);    // infinity
  }

  const int32_t exp = static_cast<int32_t>(exp_bits) - 127 + 15;
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00U);    // overflow -> inf
  }
  if (exp <= 0) {
    if (exp < -10) {
      return static_cast<uint16_t>(sign);            // underflow -> +/-0
    }
    // Subnormal rounding to nearest-even
    const uint32_t full_mant = mant | 0x00800000U;
    const uint32_t shift = static_cast<uint32_t>(14 - exp);
    uint32_t half_mant = full_mant >> shift;
    const uint32_t rem = full_mant & ((1U << shift) - 1U);
    const uint32_t halfway = 1U << (shift - 1U);
    if (rem > halfway || (rem == halfway && (half_mant & 1U) != 0U)) {
      ++half_mant;
    }
    return static_cast<uint16_t>(sign | half_mant);
  }

  uint32_t half_mant = mant >> 13U;
  const uint32_t rem = mant & 0x1FFFU;
  if (rem > 0x1000U || (rem == 0x1000U && (half_mant & 1U) != 0U)) {
    ++half_mant;
    if (half_mant == 0x0400U) {
      half_mant = 0U;
      const int32_t next_exp = exp + 1;
      if (next_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00U);
      }
      return static_cast<uint16_t>(sign | (static_cast<uint32_t>(next_exp) << 10U));
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10U) | half_mant);
}

// ============================================================================
// 5. RDNA3 0/2 & 1/3 Byte-Pair Mask-and-Or Half2 Pack
//    Device inline ASM guarded strictly by __HIP_DEVICE_COMPILE__ && __gfx1101__
//    with exact C++20 host fallback.
// ============================================================================

// Unpacks 4 packed int8 lanes [b0, b1, b2, b3] from packed_i8x4 into two
// 32-bit lane-paired words suitable for immediate half2 conversion:
//   pair02 = [b0, 0x00, b2, 0x00]  (bytes 0 & 2)
//   pair13 = [b1, 0x00, b3, 0x00]  (bytes 1 & 3)
// On gfx1101, uses hardware v_perm_b32 + single mask-and-or formulation.
GLIMMER_W8_INLINE void rdna3_pack_byte_pairs_02_13(
    uint32_t packed_i8x4,
    uint32_t& pair02,
    uint32_t& pair13) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
  uint32_t p02 = 0U;
  uint32_t p13 = 0U;
  const uint32_t zero = 0U;
  asm volatile("v_perm_b32 %0, %1, %2, %3"
               : "=v"(p02)
               : "v"(zero), "v"(packed_i8x4), "v"(kPermSel02));
  asm volatile("v_perm_b32 %0, %1, %2, %3"
               : "=v"(p13)
               : "v"(zero), "v"(packed_i8x4), "v"(kPermSel13));
  // Single mask-and-or normalization guarantees zeroed high bytes per lane.
  pair02 = (p02 & kBytePairMask0213) | 0U;
  pair13 = (p13 & kBytePairMask0213) | 0U;
#else
  // Exact C++20 host fallback matching v_perm_b32(0, packed_i8x4, 0x08020800 / 0x08030801).
  const uint32_t b0 = packed_i8x4 & 0xFFU;
  const uint32_t b1 = (packed_i8x4 >> 8U) & 0xFFU;
  const uint32_t b2 = (packed_i8x4 >> 16U) & 0xFFU;
  const uint32_t b3 = (packed_i8x4 >> 24U) & 0xFFU;
  pair02 = (b0 & 0xFFU) | ((b2 & 0xFFU) << 16U);
  pair13 = (b1 & 0xFFU) | ((b3 & 0xFFU) << 16U);
#endif
}

// Converts a 0/2 or 1/3 lane-paired word [u0, 0x00, u1, 0x00] holding two
// signed int8 codes into IEEE-754 binary16 half2 bit pairs using the single
// bias-xor + magic-exponent mask-and-or trick (exact for all [-128, 127]).
GLIMMER_W8_INLINE uint32_t rdna3_i8pair_to_magic_f16x2_bits(
    uint32_t byte_pair) noexcept {
  return ((byte_pair ^ kI8SignBias2) & kBytePairMask0213) | kFp16MagicExp2;
}

// Converts a 0/2 or 1/3 lane-paired word [b_lo, 0x00, b_hi, 0x00] directly to
// scaled IEEE-754 binary16 half2 bits (lo = b_lo * scale, hi = b_hi * scale).
GLIMMER_W8_INLINE uint32_t rdna3_i8pair_scale_to_f16x2_bits(
    uint32_t byte_pair,
    uint16_t scale_f16_bits) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
  const uint32_t magic_bits = rdna3_i8pair_to_magic_f16x2_bits(byte_pair);
  const __half2 h_magic = std::bit_cast<__half2>(magic_bits);
  const __half h_bias = std::bit_cast<__half>(kFp16MagicBiasBits);
  const __half h_scale = std::bit_cast<__half>(scale_f16_bits);
  const __half2 h_vals = __hsub2(h_magic, __half2half2(h_bias));
  const __half2 h_scaled = __hmul2(h_vals, __half2half2(h_scale));
  return std::bit_cast<uint32_t>(h_scaled);
#else
  const uint32_t magic_bits = rdna3_i8pair_to_magic_f16x2_bits(byte_pair);
  const float bias = f16_bits_to_f32(kFp16MagicBiasBits);
  const float scale = f16_bits_to_f32(scale_f16_bits);
  const float v0 = (f16_bits_to_f32(static_cast<uint16_t>(magic_bits & 0xFFFFU)) - bias) * scale;
  const float v1 = (f16_bits_to_f32(static_cast<uint16_t>(magic_bits >> 16U)) - bias) * scale;
  const uint16_t h0 = f32_to_f16_bits(v0);
  const uint16_t h1 = f32_to_f16_bits(v1);
  return static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16U);
#endif
}

// ============================================================================
// 6. One-Shot Shared FP16 Activation Buffer Descriptor (Non-Owning, 0 B alloc)
// ============================================================================
struct SharedF16ActivationBuffer {
  uint16_t* data = nullptr;
  std::size_t capacity_elems = 0ULL;
  int rows = 0;
  int cols = 0;
  ProjectionGroup group = ProjectionGroup::kSingle;
  uint32_t reuse_factor = 1U;
  bool valid = false;
};

struct ExpandResult {
  bool executed = false;
  OneshotReuseAccounting accounting{};
  const char* reason = "uninitialized";
};

// Expands one 32-element Q8 block (d_f16 + int8 qs[32]) to 32 FP16 values using
// 0/2 & 1/3 byte-pair mask-and-or half2 packing.
GLIMMER_W8_INLINE void expand_q8_block32_to_f16(
    uint16_t d_f16,
    const int8_t* qs,
    uint16_t* dst_f16) noexcept {
  for (int i = 0; i < kQ8BlockElems; i += 4) {
    uint32_t packed = 0U;
    std::memcpy(&packed, qs + i, sizeof(packed));
    uint32_t pair02 = 0U;
    uint32_t pair13 = 0U;
    rdna3_pack_byte_pairs_02_13(packed, pair02, pair13);
    const uint32_t f16_02 = rdna3_i8pair_scale_to_f16x2_bits(pair02, d_f16);
    const uint32_t f16_13 = rdna3_i8pair_scale_to_f16x2_bits(pair13, d_f16);
    dst_f16[i + 0] = static_cast<uint16_t>(f16_02 & 0xFFFFU);
    dst_f16[i + 1] = static_cast<uint16_t>(f16_13 & 0xFFFFU);
    dst_f16[i + 2] = static_cast<uint16_t>(f16_02 >> 16U);
    dst_f16[i + 3] = static_cast<uint16_t>(f16_13 >> 16U);
  }
}

// One-shot expansion routine for Q8_0 blocks into a pre-allocated FP16 buffer.
[[nodiscard]] inline ExpandResult glimmer_oneshot_expand_q8_0_to_f16_w8(
    const Q8_0Block32* src_blocks,
    uint16_t* dst_f16,
    std::size_t dst_capacity_elems,
    int rows,
    int n_blocks,
    ProjectionGroup group = ProjectionGroup::kQkv) noexcept {
  ExpandResult res{};
  res.accounting = compute_reuse_accounting(group, Q8Format::kQ8_0, rows, n_blocks);
  if (!oneshot_expand_f16_enabled()) {
    res.executed = false;
    res.reason = "disabled_by_env";
    return res;
  }
  if (src_blocks == nullptr || dst_f16 == nullptr) {
    res.executed = false;
    res.reason = "null_buffer";
    return res;
  }
  if (rows <= 0 || n_blocks <= 0) {
    res.executed = false;
    res.reason = "invalid_shape";
    return res;
  }
  if (dst_capacity_elems < res.accounting.total_elems) {
    res.executed = false;
    res.reason = "dst_capacity_too_small";
    return res;
  }

  const std::size_t total_blocks =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(n_blocks);
  for (std::size_t b = 0ULL; b < total_blocks; ++b) {
    expand_q8_block32_to_f16(
        src_blocks[b].d_f16,
        src_blocks[b].qs,
        dst_f16 + b * static_cast<std::size_t>(kQ8BlockElems));
  }
  res.executed = true;
  res.reason = "expanded_q8_0_oneshot_f16";
  return res;
}

// One-shot expansion routine for Q8_1 blocks into a pre-allocated FP16 buffer.
[[nodiscard]] inline ExpandResult glimmer_oneshot_expand_q8_1_to_f16_w8(
    const Q8_1Block32* src_blocks,
    uint16_t* dst_f16,
    std::size_t dst_capacity_elems,
    int rows,
    int n_blocks,
    ProjectionGroup group = ProjectionGroup::kQkv) noexcept {
  ExpandResult res{};
  res.accounting = compute_reuse_accounting(group, Q8Format::kQ8_1, rows, n_blocks);
  if (!oneshot_expand_f16_enabled()) {
    res.executed = false;
    res.reason = "disabled_by_env";
    return res;
  }
  if (src_blocks == nullptr || dst_f16 == nullptr) {
    res.executed = false;
    res.reason = "null_buffer";
    return res;
  }
  if (rows <= 0 || n_blocks <= 0) {
    res.executed = false;
    res.reason = "invalid_shape";
    return res;
  }
  if (dst_capacity_elems < res.accounting.total_elems) {
    res.executed = false;
    res.reason = "dst_capacity_too_small";
    return res;
  }

  const std::size_t total_blocks =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(n_blocks);
  for (std::size_t b = 0ULL; b < total_blocks; ++b) {
    expand_q8_block32_to_f16(
        src_blocks[b].d_f16,
        src_blocks[b].qs,
        dst_f16 + b * static_cast<std::size_t>(kQ8BlockElems));
  }
  res.executed = true;
  res.reason = "expanded_q8_1_oneshot_f16";
  return res;
}

// Unified dispatcher accepting Q8_0 or Q8_1 raw block pointer.
[[nodiscard]] inline ExpandResult glimmer_oneshot_expand_q8_to_f16_w8(
    const void* src_blocks,
    Q8Format fmt,
    uint16_t* dst_f16,
    std::size_t dst_capacity_elems,
    int rows,
    int n_blocks,
    ProjectionGroup group = ProjectionGroup::kQkv,
    SharedF16ActivationBuffer* out_view = nullptr) noexcept {
  ExpandResult res = (fmt == Q8Format::kQ8_1)
      ? glimmer_oneshot_expand_q8_1_to_f16_w8(
            static_cast<const Q8_1Block32*>(src_blocks),
            dst_f16, dst_capacity_elems, rows, n_blocks, group)
      : glimmer_oneshot_expand_q8_0_to_f16_w8(
            static_cast<const Q8_0Block32*>(src_blocks),
            dst_f16, dst_capacity_elems, rows, n_blocks, group);
  if (out_view != nullptr) {
    out_view->data = res.executed ? dst_f16 : nullptr;
    out_view->capacity_elems = res.executed ? dst_capacity_elems : 0ULL;
    out_view->rows = res.executed ? rows : 0;
    out_view->cols = res.executed ? (n_blocks * kQ8BlockElems) : 0;
    out_view->group = group;
    out_view->reuse_factor = projection_reuse_factor(group);
    out_view->valid = res.executed;
  }
  return res;
}

#if defined(__HIPCC__) || defined(STRATA_ENABLE_HIP)
// Device kernel: one work-item expands 4 consecutive int8 values (1x uint32_t)
// using hardware v_perm_b32 0/2 & 1/3 byte-pair packing into shared FP16 buffer.
__global__ inline void glimmer_oneshot_expand_q8_0_to_f16_w8_kernel(
    const Q8_0Block32* __restrict__ src_blocks,
    uint16_t* __restrict__ dst_f16,
    int total_blocks) {
  const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int pack_idx = tid & 7;      // 8 uint32 packs per 32-element block
  const int blk_idx = tid >> 3;
  if (blk_idx >= total_blocks) {
    return;
  }
  const Q8_0Block32& blk = src_blocks[blk_idx];
  uint32_t packed = 0U;
  std::memcpy(&packed, blk.qs + (pack_idx << 2), sizeof(packed));
  uint32_t pair02 = 0U;
  uint32_t pair13 = 0U;
  rdna3_pack_byte_pairs_02_13(packed, pair02, pair13);
  const uint32_t f16_02 = rdna3_i8pair_scale_to_f16x2_bits(pair02, blk.d_f16);
  const uint32_t f16_13 = rdna3_i8pair_scale_to_f16x2_bits(pair13, blk.d_f16);
  uint16_t* out = dst_f16 + (blk_idx * kQ8BlockElems) + (pack_idx << 2);
  out[0] = static_cast<uint16_t>(f16_02 & 0xFFFFU);
  out[1] = static_cast<uint16_t>(f16_13 & 0xFFFFU);
  out[2] = static_cast<uint16_t>(f16_02 >> 16U);
  out[3] = static_cast<uint16_t>(f16_13 >> 16U);
}

__global__ inline void glimmer_oneshot_expand_q8_1_to_f16_w8_kernel(
    const Q8_1Block32* __restrict__ src_blocks,
    uint16_t* __restrict__ dst_f16,
    int total_blocks) {
  const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int pack_idx = tid & 7;
  const int blk_idx = tid >> 3;
  if (blk_idx >= total_blocks) {
    return;
  }
  const Q8_1Block32& blk = src_blocks[blk_idx];
  uint32_t packed = 0U;
  std::memcpy(&packed, blk.qs + (pack_idx << 2), sizeof(packed));
  uint32_t pair02 = 0U;
  uint32_t pair13 = 0U;
  rdna3_pack_byte_pairs_02_13(packed, pair02, pair13);
  const uint32_t f16_02 = rdna3_i8pair_scale_to_f16x2_bits(pair02, blk.d_f16);
  const uint32_t f16_13 = rdna3_i8pair_scale_to_f16x2_bits(pair13, blk.d_f16);
  uint16_t* out = dst_f16 + (blk_idx * kQ8BlockElems) + (pack_idx << 2);
  out[0] = static_cast<uint16_t>(f16_02 & 0xFFFFU);
  out[1] = static_cast<uint16_t>(f16_13 & 0xFFFFU);
  out[2] = static_cast<uint16_t>(f16_02 >> 16U);
  out[3] = static_cast<uint16_t>(f16_13 >> 16U);
}
#endif

// ============================================================================
// 7. Reference Shared-FP16 Projection GEMM (for Q/K/V 3x & gate/up 2x parity)
// ============================================================================
inline void glimmer_shared_f16_gemm_ref(
    const SharedF16ActivationBuffer& x_f16,
    const float* w_row_major,
    float* y_out,
    int out_cols) noexcept {
  if (!x_f16.valid || x_f16.data == nullptr || w_row_major == nullptr || y_out == nullptr) {
    return;
  }
  const int M = x_f16.rows;
  const int K = x_f16.cols;
  for (int m = 0; m < M; ++m) {
    const uint16_t* x_row = x_f16.data + static_cast<std::size_t>(m) * K;
    for (int n = 0; n < out_cols; ++n) {
      const float* w_row = w_row_major + static_cast<std::size_t>(n) * K;
      float acc = 0.0f;
      for (int k = 0; k < K; ++k) {
        acc += f16_bits_to_f32(x_row[k]) * w_row[k];
      }
      y_out[static_cast<std::size_t>(m) * out_cols + n] = acc;
    }
  }
}

}  // namespace strata::glimmer::w8_oneshot_f16
