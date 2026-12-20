#pragma once
// ============================================================================
// Meta Muse Glimmer 1.5 30B — Phase 14: x86-64 AVX-512F/BW/VNNI Q2_K / IQ3_XXS
//
// Namespace: strata::glimmer::x86_asm512_p14
//
// Wraps hand-written GAS assembly routines in glimmer_x86_64_q2k_iq3_avx512.S:
//   - glimmer_asm_q2k_q8_dot_avx512(w_q2k, x_q8_blocks, n_superblocks)
//   - glimmer_asm_iq3_grid_q8_dot_avx512(w_iq3, x_q8_blocks, mag_lut_256x4, n_superblocks)
//
// Includes packed GGML BlockQ2K (84 B / 256 weights) & BlockIQ3XXS (98 B / 256
// weights) definitions, build_iq3_mag_lut_256x4(), runtime CPUID + XCR0
// (0xE6 ZMM/opmask) check, and exact portable C++20 scalar references.
// ============================================================================

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "glimmer_q8_1_quant_fast.hpp"

#if defined(__x86_64__) && !defined(_WIN32)
#include <cpuid.h>
#endif

#if defined(__x86_64__) && !defined(_WIN32)
extern "C" {
float glimmer_asm_q2k_q8_dot_avx512(const void* w_q2k,
                                    const void* x_q8_blocks,
                                    size_t n_superblocks);
float glimmer_asm_iq3_grid_q8_dot_avx512(const void* w_iq3,
                                         const void* x_q8_blocks,
                                         const uint8_t* mag_lut_256x4,
                                         size_t n_superblocks);
}
#endif

namespace strata::glimmer::x86_asm512_p14 {

#ifndef GLIMMER_X86_ASM512_P14_COMMON_CONSTS_DEFINED
#define GLIMMER_X86_ASM512_P14_COMMON_CONSTS_DEFINED
inline constexpr size_t kSuperBlockWeights = 256U;
inline constexpr size_t kQ8BlocksPerSuperBlock = 8U;
inline constexpr size_t kQ8BlockBytes = q8_fast::kBlockBytes;  // 36U
inline constexpr size_t kQ8SuperBlockBytes =
    kQ8BlocksPerSuperBlock * kQ8BlockBytes;  // 288U
#endif
inline constexpr size_t kIq3MagLutBytes = 256U * 4U;  // 1024U

#pragma pack(push, 1)
// Exact GGML Q2_K layout: 16 + 64 + 2 + 2 = 84 bytes per 256 weights.
struct BlockQ2K {
  uint8_t scales[16];     // +0:  16 sub-blocks; low nibble = sc, high nibble = m
  uint8_t qs[64];         // +16: 2-bit unsigned quants packed 4 per byte
  uint16_t d_fp16;        // +80: superblock scale (FP16)
  uint16_t dmin_fp16;     // +82: superblock min scale (FP16)
};

// Exact GGML IQ3_XXS layout: 2 + 64 + 32 = 98 bytes per 256 weights.
// Per sub-block sub in [0..7] (32 weights):
//   - 8 grid bytes in qs[sub*8 .. sub*8+7], each indexing 4 magnitudes {1,3,5,7}
//     in mag_lut_256x4.
//   - 32-bit little-endian aux32 at signs_scales[sub*4]:
//       * bits [31:28]: 4-bit scale nib -> sc = ((aux32 >> 28) & 0xF) * 2 + 1
//       * bits [27:0]:  sign bits for weights [0..27] (1 = negative, 0 = positive)
//       * weights [28..31] mirror sign bits [3:0] (clean, branchless, bit-exact)
struct BlockIQ3XXS {
  uint16_t d_fp16;          // +0:  superblock FP16 scale
  uint8_t qs[64];           // +2:  64 grid-index bytes (8 sub-blocks x 8 bytes)
  uint8_t signs_scales[32]; // +66: 8 x uint32_t aux32 (scale + sign bits)
};
#pragma pack(pop)

static_assert(sizeof(BlockQ2K) == 84U, "BlockQ2K must be exactly 84 bytes");
static_assert(sizeof(BlockIQ3XXS) == 98U, "BlockIQ3XXS must be exactly 98 bytes");

inline constexpr size_t kQ2KBlockBytes = sizeof(BlockQ2K);        // 84U
inline constexpr size_t kIQ3XXSBlockBytes = sizeof(BlockIQ3XXS);  // 98U

// ============================================================================
// Build IQ3 256 x 4 Magnitude Lookup Table: entries in {1, 3, 5, 7}
// ============================================================================
[[nodiscard]] inline std::array<uint8_t, kIq3MagLutBytes>
build_iq3_mag_lut_256x4() noexcept {
  std::array<uint8_t, kIq3MagLutBytes> lut{};
  for (size_t i = 0U; i < 256U; ++i) {
    lut[i * 4U + 0U] = static_cast<uint8_t>(((i >> 0U) & 3U) * 2U + 1U);
    lut[i * 4U + 1U] = static_cast<uint8_t>(((i >> 2U) & 3U) * 2U + 1U);
    lut[i * 4U + 2U] = static_cast<uint8_t>(((i >> 4U) & 3U) * 2U + 1U);
    lut[i * 4U + 3U] = static_cast<uint8_t>(((i >> 6U) & 3U) * 2U + 1U);
  }
  return lut;
}

// ============================================================================
// Runtime CPUID + XCR0 Check: AVX-512F + AVX-512BW + AVX-512VL + AVX-512VNNI
// ============================================================================
#ifndef GLIMMER_X86_ASM512_P14_COMMON_DEFINED
#define GLIMMER_X86_ASM512_P14_COMMON_DEFINED
[[nodiscard]] inline bool has_avx512f_bw_vnni() noexcept {
#if defined(__x86_64__) && !defined(_WIN32)
  static const bool supported = []() noexcept -> bool {
    unsigned int eax = 0U, ebx = 0U, ecx = 0U, edx = 0U;
    if (__get_cpuid(0U, &eax, &ebx, &ecx, &edx) == 0 || eax < 7U) {
      return false;
    }
    if (__get_cpuid(1U, &eax, &ebx, &ecx, &edx) == 0) {
      return false;
    }
    // Leaf 1 ECX: FMA (12), OSXSAVE (27), AVX (28), F16C (29)
    constexpr unsigned int kLeaf1Mask =
        (1U << 12) | (1U << 27) | (1U << 28) | (1U << 29);
    if ((ecx & kLeaf1Mask) != kLeaf1Mask) {
      return false;
    }
    // XCR0: XMM (1), YMM (2), opmask (5), ZMM_Hi256 (6), Hi16_ZMM (7)
    unsigned int xcr0_lo = 0U, xcr0_hi = 0U;
    __asm__ __volatile__("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    constexpr unsigned int kXcr0ZmmMask = 0xE6U;
    if ((xcr0_lo & kXcr0ZmmMask) != kXcr0ZmmMask) {
      return false;
    }
    // Leaf 7, subleaf 0: EBX has AVX512F (16), AVX512BW (30), AVX512VL (31);
    // ECX has AVX512_VNNI (11).
    if (__get_cpuid_count(7U, 0U, &eax, &ebx, &ecx, &edx) == 0) {
      return false;
    }
    constexpr unsigned int kLeaf7EbxMask =
        (1U << 16) | (1U << 30) | (1U << 31);
    constexpr unsigned int kLeaf7EcxMask = (1U << 11);
    return ((ebx & kLeaf7EbxMask) == kLeaf7EbxMask) &&
           ((ecx & kLeaf7EcxMask) == kLeaf7EcxMask);
  }();
  return supported;
#else
  return false;
#endif
}
#endif

// ============================================================================
// Portable C++20 Helpers & Scalar Reference Kernels
// ============================================================================
[[nodiscard]] inline uint32_t read_le_u32(const uint8_t* p) noexcept {
  uint32_t v = 0U;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

[[nodiscard]] inline float q2k_q8_dot_scalar(const void* w_q2k,
                                             const void* x_q8_blocks,
                                             size_t n_superblocks) noexcept {
  if (n_superblocks == 0U) {
    return 0.0f;
  }
  const auto* wp = static_cast<const uint8_t*>(w_q2k);
  const auto* xp = static_cast<const uint8_t*>(x_q8_blocks);
  float acc = 0.0f;

  for (size_t sb = 0U; sb < n_superblocks; ++sb) {
    const uint8_t* blk = wp + sb * kQ2KBlockBytes;
    const uint8_t* scales = blk;
    const uint8_t* qs = blk + 16U;
    const float d_w = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(blk + 80U));
    const float dmin_w =
        q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(blk + 82U));

    const uint8_t* x_sb = xp + sb * kQ8SuperBlockBytes;
    float sum_d = 0.0f;
    float sum_m = 0.0f;
    size_t is = 0U;
    size_t q8_idx = 0U;

    for (size_t n128 = 0U; n128 < 256U; n128 += 128U) {
      const uint8_t* q = qs + (n128 / 4U);
      for (uint32_t shift = 0U; shift < 8U; shift += 2U) {
        const uint8_t* xblk = x_sb + q8_idx * kQ8BlockBytes;
        const float d_x =
            q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(xblk));
        int8_t xqs[32];
        std::memcpy(xqs, xblk + 4U, 32U);

        const uint8_t sm0 = scales[is++];
        const int32_t sc0 = static_cast<int32_t>(sm0 & 0x0FU);
        const int32_t m0 = static_cast<int32_t>(sm0 >> 4U);
        int32_t dot0 = 0;
        int32_t xsum0 = 0;
        for (size_t l = 0U; l < 16U; ++l) {
          const int32_t q2 = static_cast<int32_t>((q[l] >> shift) & 0x03U);
          const int32_t xv = static_cast<int32_t>(xqs[l]);
          dot0 += q2 * xv;
          xsum0 += xv;
        }

        const uint8_t sm1 = scales[is++];
        const int32_t sc1 = static_cast<int32_t>(sm1 & 0x0FU);
        const int32_t m1 = static_cast<int32_t>(sm1 >> 4U);
        int32_t dot1 = 0;
        int32_t xsum1 = 0;
        for (size_t l = 0U; l < 16U; ++l) {
          const int32_t q2 =
              static_cast<int32_t>((q[l + 16U] >> shift) & 0x03U);
          const int32_t xv = static_cast<int32_t>(xqs[l + 16U]);
          dot1 += q2 * xv;
          xsum1 += xv;
        }

        sum_d += d_x * static_cast<float>(sc0 * dot0 + sc1 * dot1);
        sum_m += d_x * static_cast<float>(m0 * xsum0 + m1 * xsum1);
        ++q8_idx;
      }
    }
    acc += d_w * sum_d - dmin_w * sum_m;
  }
  return acc;
}

[[nodiscard]] inline float iq3_grid_q8_dot_scalar(
    const void* w_iq3,
    const void* x_q8_blocks,
    const uint8_t* mag_lut_256x4,
    size_t n_superblocks) noexcept {
  if (n_superblocks == 0U) {
    return 0.0f;
  }
  const auto* wp = static_cast<const uint8_t*>(w_iq3);
  const auto* xp = static_cast<const uint8_t*>(x_q8_blocks);
  float acc = 0.0f;

  for (size_t sb = 0U; sb < n_superblocks; ++sb) {
    const uint8_t* blk = wp + sb * kIQ3XXSBlockBytes;
    const float d_w = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(blk));
    const uint8_t* qs = blk + 2U;
    const uint8_t* ss = blk + 66U;
    const uint8_t* x_sb = xp + sb * kQ8SuperBlockBytes;

    float sb_acc = 0.0f;
    for (size_t sub = 0U; sub < 8U; ++sub) {
      const uint32_t aux32 = read_le_u32(ss + sub * 4U);
      const int32_t sc =
          static_cast<int32_t>(((aux32 >> 28U) & 0x0FU) * 2U + 1U);
      const uint32_t sign_mask =
          (aux32 & 0x0FFFFFFFU) | ((aux32 & 0x0FU) << 28U);

      const uint8_t* xblk = x_sb + sub * kQ8BlockBytes;
      const float d_x =
          q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(xblk));
      int8_t xqs[32];
      std::memcpy(xqs, xblk + 4U, 32U);

      const uint8_t* gptr = qs + sub * 8U;
      int32_t dot = 0;
      for (size_t g = 0U; g < 8U; ++g) {
        const uint8_t* mag4 = mag_lut_256x4 + static_cast<size_t>(gptr[g]) * 4U;
        for (size_t k = 0U; k < 4U; ++k) {
          const size_t l = g * 4U + k;
          const int32_t m = static_cast<int32_t>(mag4[k]);
          const int32_t xv = static_cast<int32_t>(xqs[l]);
          const bool neg = ((sign_mask >> l) & 1U) != 0U;
          dot += neg ? (-m * xv) : (m * xv);
        }
      }
      sb_acc += d_x * static_cast<float>(sc * dot);
    }
    acc += d_w * sb_acc;
  }
  return acc;
}

}  // namespace strata::glimmer::x86_asm512_p14
