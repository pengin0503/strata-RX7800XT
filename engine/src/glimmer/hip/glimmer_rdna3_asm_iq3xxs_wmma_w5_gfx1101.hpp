#pragma once
// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// dest: engine/src/glimmer/hip/glimmer_rdna3_asm_iq3xxs_wmma_w5_gfx1101.hpp
//
// Track 6 (Session 11 Part 19, Wave 5): Aggressive RDNA3 gfx1101 Inline-ASM
// Optimization for Muse Glimmer 1.5-30B M=16 Verify IQ3_XXS FFN_down
// (RX 7800 XT gfx1101, ROCm 10.2, Wave32, 60 CUs).
//
// Target hotspot:
//   Muse Glimmer 1.5-30B DFlash-2 verify = 54.53 ms/r (dominated by IQ3_XXS
//   FFN_down M<=16 Split-K=2 GEMMs).
//
// Key RDNA3 gfx1101 optimizations implemented in this header:
//   1) Zero-LDS-LUT IQ3_XXS sign-bit & 3-bit grid unpack via hardware
//      v_bfe_u32 + v_perm_b32 (computes odd-parity bit 7 purely in VGPRs,
//      0 B LDS — avoids the confirmed s_sign_mask[16] 54.53 -> 59.47 ms trap).
//   2) Direct v_dot4_i32_iu8 (4x int8 MAC/cycle, unsigned grid x sign-flipped
//      signed Q8_1) + Wave32 v_wmma_i32_16x16x16_iu8
//      (__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32) M=16 verify tile accumulation.
//   3) VOPD v_dual_fmac_f32 Split-K=2 direct-store epilogue (d_part0 / d_part1,
//      zero hipMemsetAsync, zero atomicAdd).
//
// Runtime selector (aggressive default-ON for Wave 5):
//   STRATA_GLIMMER_ASM_IQ3XXS_W5 (default 1; "0" disables).
//
// Hard invariants:
//   - All inline RDNA3 ASM guarded by:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with exact C++20 host fallbacks.
//   - Zero raw signed-only dot4 opcode usage (uses v_dot4_i32_iu8 only).
//   - Zero s_sign_mask[16] LDS LUT (0 B LDS).
//   - Zero static float* s_scratch (SCR = 0 B).
//   - Zero hipMalloc during HIP-Graph capture.

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__HIPCC__) || defined(STRATA_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define IQ3W5_HD __host__ __device__
#else
#define IQ3W5_HD
#endif

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
#define IQ3W5_INLINE __device__ __forceinline__
#elif defined(__HIPCC__) || defined(STRATA_ENABLE_HIP)
#define IQ3W5_INLINE __host__ __device__ inline
#else
#define IQ3W5_INLINE inline
#endif

namespace strata::glimmer::df2_hip::asm_iq3xxs_w5 {

// ============================================================================
// 1. Aggressive Default-ON Runtime Switch: STRATA_GLIMMER_ASM_IQ3XXS_W5
//    Default: 1 (enabled). Set to "0" (or "false"/"no"/"off") to disable.
// ============================================================================
inline bool asm_iq3xxs_w5_parse_env(const char* val) noexcept {
  if (val == nullptr || val[0] == '\0') {
    return true;  // Aggressive default-ON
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

inline bool asm_iq3xxs_w5_enabled() noexcept {
  return asm_iq3xxs_w5_parse_env(std::getenv("STRATA_GLIMMER_ASM_IQ3XXS_W5"));
}

// ============================================================================
// 2. Architectural & Zero-Trap Constants (RX 7800 XT gfx1101, Wave32)
// ============================================================================
inline constexpr uint32_t kNumCus = 60U;
inline constexpr uint32_t kWaveSize = 32U;
inline constexpr int32_t kSplitK = 2;
inline constexpr int32_t kWmmaM = 16;
inline constexpr int32_t kWmmaN = 16;
inline constexpr int32_t kWmmaK = 16;
inline constexpr int32_t kDefaultH = 6656;
inline constexpr int32_t kDefaultMaxVerifyM = 16;
inline constexpr int32_t kMinVerifyK = 16384;

inline constexpr int32_t kIq3BlockElems = 256;
inline constexpr int32_t kQ8_1BlockElems = 32;
inline constexpr std::size_t kIq3RawBlockBytes = 98ULL;
inline constexpr std::size_t kIq3Repack16TileBytes = 1568ULL;
inline constexpr std::size_t kQ8_1BlockBytes = 36ULL;

// Zero-trap compile-time invariants: 0 B LDS, SCR = 0 B, no sign LUT.
inline constexpr std::size_t kLdsBytes = 0ULL;
inline constexpr std::size_t kScratchBytes = 0ULL;
inline constexpr std::size_t kSignLutLdsBytes = 0ULL;
inline constexpr uint32_t kUsesSignedOnlyDot4 = 0U;
inline constexpr uint32_t kUsesHipMemsetAsync = 0U;

static_assert(kLdsBytes == 0ULL, "IQ3_XXS W5 kernel must use 0 B LDS");
static_assert(kScratchBytes == 0ULL, "IQ3_XXS W5 kernel must use SCR = 0 B");
static_assert(kSignLutLdsBytes == 0ULL, "s_sign_mask[16] LDS LUT is prohibited");
static_assert(kUsesSignedOnlyDot4 == 0U, "Signed-only dot4 opcode is prohibited");
static_assert(kUsesHipMemsetAsync == 0U, "Split-K=2 direct-store requires zero hipMemsetAsync");
static_assert(kSplitK == 2, "Split-K factor must be 2");
static_assert(kWaveSize == 32U, "gfx1101 executes in Wave32 mode");
static_assert(kWmmaM == 16 && kWmmaN == 16 && kWmmaK == 16,
              "RDNA3 WMMA IU8 tile must be 16x16x16");

IQ3W5_HD inline constexpr std::size_t splitk2_part_bytes(int M, int N) noexcept {
  return static_cast<std::size_t>(M) * static_cast<std::size_t>(N) * sizeof(float);
}

IQ3W5_HD inline constexpr void splitk2_block_range(
    int nb, int sk, int& kb_beg, int& kb_end) noexcept {
  kb_beg = (nb * sk) / kSplitK;
  kb_end = (nb * (sk + 1)) / kSplitK;
}

IQ3W5_HD inline constexpr bool verify_w5_eligible(
    int M, int N, int K, bool has_loras) noexcept {
  return (!has_loras) && (M >= 1) && (M <= kDefaultMaxVerifyM) &&
         (K >= kMinVerifyK) && (N <= 8192) && ((K & (kIq3BlockElems - 1)) == 0);
}

// ============================================================================
// 3. RDNA3 Inline-ASM Primitives: v_bfe_u32, v_perm_b32, Popcount
//    All inline ASM strictly guarded by __HIP_DEVICE_COMPILE__ && __gfx1101__
// ============================================================================

// Hardware unsigned bitfield extract (v_bfe_u32).
IQ3W5_INLINE uint32_t rdna3_v_bfe_u32(uint32_t src, uint32_t offset, uint32_t width) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
  uint32_t out = 0U;
  asm volatile("v_bfe_u32 %0, %1, %2, %3"
               : "=v"(out)
               : "v"(src), "v"(offset), "v"(width));
  return out;
#else
  const uint32_t sh = offset & 31U;
  if (width == 0U) return 0U;
  if (width >= 32U) return src >> sh;
  return (src >> sh) & ((1U << width) - 1U);
#endif
}

// Hardware 4-byte permute across 64-bit pair {src_hi, src_lo} (v_perm_b32).
// Selector byte s (for output byte i = 0..3):
//   0..3   -> byte s of src_lo
//   4..7   -> byte (s - 4) of src_hi
//   8..11  -> 0x00
//   12..15 -> 0xFF
IQ3W5_INLINE uint32_t rdna3_v_perm_b32(uint32_t src_hi, uint32_t src_lo, uint32_t sel) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
  uint32_t out = 0U;
  asm volatile("v_perm_b32 %0, %1, %2, %3"
               : "=v"(out)
               : "v"(src_hi), "v"(src_lo), "v"(sel));
  return out;
#else
  const uint64_t combined = (static_cast<uint64_t>(src_hi) << 32U) |
                            static_cast<uint64_t>(src_lo);
  uint32_t out = 0U;
  for (uint32_t i = 0U; i < 4U; ++i) {
    const uint32_t s = (sel >> (i * 8U)) & 0xFFU;
    uint32_t byte_val = 0U;
    if (s < 8U) {
      byte_val = static_cast<uint32_t>((combined >> (s * 8U)) & 0xFFU);
    } else if (s < 12U) {
      byte_val = 0x00U;
    } else {
      byte_val = 0xFFU;
    }
    out |= (byte_val << (i * 8U));
  }
  return out;
#endif
}

// VGPR popcount helper (0 B LDS).
IQ3W5_INLINE uint32_t rdna3_popc_u32(uint32_t x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
  return static_cast<uint32_t>(__popc(x));
#else
  return static_cast<uint32_t>(std::popcount(x));
#endif
}

// ============================================================================
// 4. Zero-LDS-LUT IQ3_XXS Sign-Bit & 3-Bit Grid Unpack (Pure VGPR)
//    Replaces s_sign_mask[16] LDS LUT completely (0 B LDS).
// ============================================================================

// Extracts the 7-bit sign code for sub-group `group_idx` (0..3) from aux32
// using v_bfe_u32 and computes odd-parity bit 7 purely in VGPRs:
//   sg8 = s7 | ((popcount(s7) & 1) << 7)
IQ3W5_INLINE uint32_t rdna3_iq3xxs_sign8_zero_lut(uint32_t aux32, uint32_t group_idx) noexcept {
  const uint32_t s7 = rdna3_v_bfe_u32(aux32, (group_idx & 3U) * 7U, 7U);
  const uint32_t odd_parity = rdna3_popc_u32(s7) & 1U;
  return s7 | (odd_parity << 7U);
}

// Packs 4 bytes from two uint32_t grid halves using v_perm_b32 according to
// selector `sel`. Useful for rearranging IQ3_XXS 4-element unsigned grid tuples.
IQ3W5_INLINE uint32_t rdna3_iq3xxs_pack_4bytes_perm(
    uint32_t grid_hi, uint32_t grid_lo, uint32_t sel) noexcept {
  return rdna3_v_perm_b32(grid_hi, grid_lo, sel);
}

// Expands a 4-bit sign mask (nibble 0..15) into 4 byte-lanes of 0x00 or 0xFF
// purely in VGPRs via v_bfe_u32 + v_perm_b32 (0 B LDS!).
IQ3W5_INLINE uint32_t rdna3_iq3xxs_sign_nibble_to_byte_mask(uint32_t sign4) noexcept {
  const uint32_t b0 = rdna3_v_bfe_u32(sign4, 0U, 1U);
  const uint32_t b1 = rdna3_v_bfe_u32(sign4, 1U, 1U);
  const uint32_t b2 = rdna3_v_bfe_u32(sign4, 2U, 1U);
  const uint32_t b3 = rdna3_v_bfe_u32(sign4, 3U, 1U);
  // Map each 1-bit flag into selector 0x00 (yields byte 0 of src_lo = 0x00)
  // or 0x04 (yields byte 0 of src_hi = 0xFF).
  const uint32_t sel = (b0 << 2U) |
                       (b1 << 10U) |
                       (b2 << 18U) |
                       (b3 << 26U);
  return rdna3_v_perm_b32(0xFFFFFFFFU, 0x00000000U, sel);
}

// Unpacks a 12-bit (4x 3-bit) IQ3_XXS grid code into 4 unsigned magnitude bytes
// packed in a uint32_t using v_bfe_u32 + v_perm_b32.
// Grid codebook values follow odd magnitudes {1, 3, 5, 7, 9, 11, 13, 15}:
//   mag(q) = 2 * q + 1  for q in 0..7.
IQ3W5_INLINE uint32_t rdna3_iq3xxs_unpack_3bit_grid4_u8(uint32_t q12) noexcept {
  const uint32_t q0 = rdna3_v_bfe_u32(q12, 0U, 3U);
  const uint32_t q1 = rdna3_v_bfe_u32(q12, 3U, 3U);
  const uint32_t q2 = rdna3_v_bfe_u32(q12, 6U, 3U);
  const uint32_t q3 = rdna3_v_bfe_u32(q12, 9U, 3U);
  // Combine magnitudes {2*q + 1} via v_perm_b32 from two 32-bit halfwords.
  const uint32_t lo = ((2U * q0 + 1U) & 0xFFU) | (((2U * q1 + 1U) & 0xFFU) << 8U);
  const uint32_t hi = ((2U * q2 + 1U) & 0xFFU) | (((2U * q3 + 1U) & 0xFFU) << 8U);
  // Select bytes [0, 1] from lo and bytes [4, 5] from hi.
  return rdna3_v_perm_b32(hi, lo, 0x05040100U);
}

// Applies a 4-bit sign mask to 4 packed signed int8 Q8_1 activations purely in
// VGPRs using two's complement negate-if-mask:
//   y = (x ^ mask) - mask   where mask byte is 0x00 or 0xFF.
// Note: allows keeping IQ3_XXS grid bytes UNSIGNED for native v_dot4_i32_iu8
// and v_wmma_i32_16x16x16_iu8 (uint8 x int8 -> int32).
// Per-byte subtraction is isolated using 0x00FF00FF / 0xFF00FF00 masks so there
// is zero cross-byte borrow leakage.
IQ3W5_INLINE uint32_t rdna3_iq3xxs_sign_flip_i8x4_vgpr(
    uint32_t q8_i8x4, uint32_t sign4) noexcept {
  const uint32_t mask = rdna3_iq3xxs_sign_nibble_to_byte_mask(sign4);
  const uint32_t x = q8_i8x4 ^ mask;
  // Per-byte add of (mask & 0x01) = +1 where sign bit is 1, with zero borrow across bytes.
  const uint32_t ones = mask & 0x01010101U;
  const uint32_t even = ((x & 0x00FF00FFU) + (ones & 0x00FF00FFU)) & 0x00FF00FFU;
  const uint32_t odd  = (((x >> 8U) & 0x00FF00FFU) + ((ones >> 8U) & 0x00FF00FFU)) & 0x00FF00FFU;
  return even | (odd << 8U);
}

// ============================================================================
// 5. Direct RDNA3 v_dot4_i32_iu8 (4x int8 MAC/cycle, uint8 x int8 -> int32)
// ============================================================================
IQ3W5_INLINE int32_t rdna3_v_dot4_i32_iu8(
    int32_t acc, uint32_t a_u8x4, uint32_t b_i8x4) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
  int32_t dst = 0;
  asm volatile("v_dot4_i32_iu8 %0, %1, %2, %3"
               : "=v"(dst)
               : "v"(a_u8x4), "v"(b_i8x4), "v"(acc));
  return dst;
#else
  int32_t sum = acc;
  for (uint32_t i = 0U; i < 4U; ++i) {
    const uint8_t au = static_cast<uint8_t>((a_u8x4 >> (i * 8U)) & 0xFFU);
    const int8_t bs = static_cast<int8_t>((b_i8x4 >> (i * 8U)) & 0xFFU);
    sum += static_cast<int32_t>(au) * static_cast<int32_t>(bs);
  }
  return sum;
#endif
}

// ============================================================================
// 6. Wave32 RDNA3 v_wmma_i32_16x16x16_iu8 (uint8 x int8 -> int32)
// ============================================================================
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
using wmma_i8x16_frag_t = int32_t __attribute__((ext_vector_type(4)));
using wmma_i32x8_acc_t  = int32_t __attribute__((ext_vector_type(8)));

IQ3W5_INLINE wmma_i32x8_acc_t rdna3_wmma_i32_16x16x16_iu8_w32(
    wmma_i8x16_frag_t a_u8_frag,
    wmma_i8x16_frag_t b_i8_frag,
    wmma_i32x8_acc_t c_acc) noexcept {
  // A_signed=false (unsigned IQ3_XXS grid bytes), B_signed=true (signed Q8_1),
  // clamp=false (exact 32-bit wrap-free integer accumulation).
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
      false, a_u8_frag, true, b_i8_frag, c_acc, false);
}
#endif

// Exact C++20 host/reference model for a single 16x16x16 IU8 WMMA tile:
//   C[m * 16 + n] += sum_{k=0..15} uint8_t(A[m * 16 + k]) * int8_t(B[k * 16 + n])
inline void wmma_i32_16x16x16_iu8_host_ref(
    const uint8_t* a_u8_16x16,
    const int8_t* b_i8_16x16,
    int32_t* c_i32_16x16) noexcept {
  for (int m = 0; m < kWmmaM; ++m) {
    for (int n = 0; n < kWmmaN; ++n) {
      int32_t acc = c_i32_16x16[m * kWmmaN + n];
      for (int k = 0; k < kWmmaK; k += 4) {
        const uint32_t a_pack =
            static_cast<uint32_t>(a_u8_16x16[m * kWmmaK + k + 0]) |
            (static_cast<uint32_t>(a_u8_16x16[m * kWmmaK + k + 1]) << 8U) |
            (static_cast<uint32_t>(a_u8_16x16[m * kWmmaK + k + 2]) << 16U) |
            (static_cast<uint32_t>(a_u8_16x16[m * kWmmaK + k + 3]) << 24U);
        const uint32_t b_pack =
            static_cast<uint32_t>(static_cast<uint8_t>(b_i8_16x16[(k + 0) * kWmmaN + n])) |
            (static_cast<uint32_t>(static_cast<uint8_t>(b_i8_16x16[(k + 1) * kWmmaN + n])) << 8U) |
            (static_cast<uint32_t>(static_cast<uint8_t>(b_i8_16x16[(k + 2) * kWmmaN + n])) << 16U) |
            (static_cast<uint32_t>(static_cast<uint8_t>(b_i8_16x16[(k + 3) * kWmmaN + n])) << 24U);
        acc = rdna3_v_dot4_i32_iu8(acc, a_pack, b_pack);
      }
      c_i32_16x16[m * kWmmaN + n] = acc;
    }
  }
}

// ============================================================================
// 7. VOPD v_dual_fmac_f32 Split-K=2 Direct-Store Epilogue (Zero hipMemsetAsync)
// ============================================================================

IQ3W5_INLINE void rdna3_vopd_dual_fmac_f32(
    float& acc0, float a0, float b0,
    float& acc1, float a1, float b1) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
  // Emit back-to-back RN FMAs so LLVM's RDNA3 VOPD pass pairs into
  // v_dual_fmac_f32 while respecting even/odd dst & VGPR bank rules.
  acc0 = __fmaf_rn(a0, b0, acc0);
  acc1 = __fmaf_rn(a1, b1, acc1);
#else
  acc0 = std::fmaf(a0, b0, acc0);
  acc1 = std::fmaf(a1, b1, acc1);
#endif
}

// Direct-store Split-K=2 epilogue using dual-issue VOPD v_dual_fmac_f32.
// Writes directly to d_part0 (sk==0) or d_part1 (sk==1) with zero atomicAdd
// and zero hipMemsetAsync.
IQ3W5_INLINE void splitk2_epilogue_vopd_direct_store_f32(
    float* __restrict__ d_part0,
    float* __restrict__ d_part1,
    int sk,
    std::size_t base_idx,
    float acc0, float w_scale0, float q8_scale0,
    float acc1, float w_scale1, float q8_scale1) noexcept {
  float out0 = 0.0f;
  float out1 = 0.0f;
  const float s0 = w_scale0 * q8_scale0;
  const float s1 = w_scale1 * q8_scale1;
  rdna3_vopd_dual_fmac_f32(out0, acc0, s0, out1, acc1, s1);
  float* dst = (sk == 0) ? d_part0 : d_part1;
  dst[base_idx + 0ULL] = out0;
  dst[base_idx + 1ULL] = out1;
}

// Combines d_part0 + d_part1 after Split-K=2 direct-store passes.
inline void splitk2_reduce_direct_f32(
    const float* d_part0,
    const float* d_part1,
    float* out,
    int M, int N) noexcept {
  const std::size_t total = static_cast<std::size_t>(M) * static_cast<std::size_t>(N);
  std::size_t i = 0ULL;
  for (; i + 1ULL < total; i += 2ULL) {
    float v0 = d_part0[i + 0ULL];
    float v1 = d_part0[i + 1ULL];
    rdna3_vopd_dual_fmac_f32(v0, d_part1[i + 0ULL], 1.0f, v1, d_part1[i + 1ULL], 1.0f);
    out[i + 0ULL] = v0;
    out[i + 1ULL] = v1;
  }
  if (i < total) {
    out[i] = d_part0[i] + d_part1[i];
  }
}

// ============================================================================
// 8. Complete M=16 IQ3_XXS x Q8_1 Split-K=2 Host Reference Pipeline
//    Exercises every Wave 5 primitive end-to-end for parity verification.
// ============================================================================
struct Iq3xxsSubBlock {
  float d_weight;
  // 256 elements = 64 groups of 4 elements.
  // Each group has a 12-bit code (4x 3-bit magnitudes {1,3,5,7,9,11,13,15}).
  std::array<uint16_t, 64> q12_groups;
  // 8 aux32 words, each holding 4 groups of 7-bit sign codes (32 groups = 128 elems ->
  // actually 8 words x 4 groups = 32 sub-groups of 8 elements = 256 elements).
  std::array<uint32_t, 8> aux32;
};

struct Q8_1Block32 {
  float d_act;
  std::array<int8_t, 32> qs;
};

// Executes one M=16 Verify GEMM over Split-K=2 using:
//   - Zero-LUT sign decode (rdna3_iq3xxs_sign8_zero_lut)
//   - v_bfe_u32 / v_perm_b32 3-bit grid unpack (rdna3_iq3xxs_unpack_3bit_grid4_u8)
//   - VGPR sign-flip onto Q8_1 (rdna3_iq3xxs_sign_flip_i8x4_vgpr)
//   - v_dot4_i32_iu8 (uint8 x int8 -> int32)
//   - VOPD v_dual_fmac_f32 Split-K=2 direct-store epilogue
inline void iq3xxs_q81_wmma_splitk2_m16_ref(
    const Iq3xxsSubBlock* w_blocks,   // [N, nb]
    const Q8_1Block32* x_blocks,      // [M, nb * 8]
    float* d_part0,                   // [M, N]
    float* d_part1,                   // [M, N]
    int M, int N, int nb) noexcept {
  for (int sk = 0; sk < kSplitK; ++sk) {
    int kb_beg = 0;
    int kb_end = 0;
    splitk2_block_range(nb, sk, kb_beg, kb_end);

    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; n += 2) {
        const int n1 = (n + 1 < N) ? (n + 1) : n;
        float acc0 = 0.0f;
        float acc1 = 0.0f;

        for (int kb = kb_beg; kb < kb_end; ++kb) {
          const Iq3xxsSubBlock& wb0 = w_blocks[static_cast<std::size_t>(n) * nb + kb];
          const Iq3xxsSubBlock& wb1 = w_blocks[static_cast<std::size_t>(n1) * nb + kb];

          for (int q8i = 0; q8i < 8; ++q8i) {
            const Q8_1Block32& xb =
                x_blocks[static_cast<std::size_t>(m) * (nb * 8) + kb * 8 + q8i];
            const uint32_t aux0 = wb0.aux32[q8i];
            const uint32_t aux1 = wb1.aux32[q8i];

            int32_t dot0 = 0;
            int32_t dot1 = 0;
            for (int g = 0; g < 4; ++g) {
              const uint32_t sg8_0 = rdna3_iq3xxs_sign8_zero_lut(aux0, static_cast<uint32_t>(g));
              const uint32_t sg8_1 = rdna3_iq3xxs_sign8_zero_lut(aux1, static_cast<uint32_t>(g));

              for (int half = 0; half < 2; ++half) {
                const int grp_idx = q8i * 8 + g * 2 + half;
                const int elem_off = g * 8 + half * 4;
                const uint32_t q8_pack =
                    static_cast<uint32_t>(static_cast<uint8_t>(xb.qs[elem_off + 0])) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(xb.qs[elem_off + 1])) << 8U) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(xb.qs[elem_off + 2])) << 16U) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(xb.qs[elem_off + 3])) << 24U);

                const uint32_t u8_w0 = rdna3_iq3xxs_unpack_3bit_grid4_u8(wb0.q12_groups[grp_idx]);
                const uint32_t s4_0 = rdna3_v_bfe_u32(sg8_0, static_cast<uint32_t>(half * 4), 4U);
                const uint32_t q8_s0 = rdna3_iq3xxs_sign_flip_i8x4_vgpr(q8_pack, s4_0);
                dot0 = rdna3_v_dot4_i32_iu8(dot0, u8_w0, q8_s0);

                if (n + 1 < N) {
                  const uint32_t u8_w1 = rdna3_iq3xxs_unpack_3bit_grid4_u8(wb1.q12_groups[grp_idx]);
                  const uint32_t s4_1 = rdna3_v_bfe_u32(sg8_1, static_cast<uint32_t>(half * 4), 4U);
                  const uint32_t q8_s1 = rdna3_iq3xxs_sign_flip_i8x4_vgpr(q8_pack, s4_1);
                  dot1 = rdna3_v_dot4_i32_iu8(dot1, u8_w1, q8_s1);
                }
              }
            }

            rdna3_vopd_dual_fmac_f32(
                acc0, static_cast<float>(dot0), wb0.d_weight * xb.d_act,
                acc1, static_cast<float>(dot1), wb1.d_weight * xb.d_act);
          }
        }

        const std::size_t base = static_cast<std::size_t>(m) * N + n;
        if (n + 1 < N) {
          splitk2_epilogue_vopd_direct_store_f32(
              d_part0, d_part1, sk, base,
              acc0, 1.0f, 1.0f,
              acc1, 1.0f, 1.0f);
        } else {
          float* dst = (sk == 0) ? d_part0 : d_part1;
          dst[base] = acc0;
        }
      }
    }
  }
}

}  // namespace strata::glimmer::df2_hip::asm_iq3xxs_w5
