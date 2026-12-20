#pragma once
// ============================================================================
// Model-agnostic x86-64 AVX-512F+BW+VNNI+F16C wrapper header for GGML
// 2-bit IQ2_XXS (66 B / 256 weights) quantized dot product against Q8_1.
//
// Namespace: strata::glimmer::x86_asm512_p16
//
// Note: In /working_dir/c_dcaa0d4509f66290/repo/engine/src/glimmer, the Q8_1
// header is "glimmer_q8_1_quant_fast.hpp" (there is no
// "glimmer_phase8_fast_q8_1_quant.hpp" in that directory). It is included
// directly below and transitively via "glimmer_phase11_asm_dispatch.hpp".
// ============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "glimmer_q8_1_quant_fast.hpp"
#include "glimmer_phase11_asm_dispatch.hpp"

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#endif

#if defined(GLIMMER_HAVE_X86_64_ASM) && defined(__x86_64__) && !defined(_WIN32)
extern "C" {
float glimmer_asm_iq2xxs_q8_dot_avx512(const void* w_iq2xxs,
                                       const void* x_q8_1,
                                       const uint8_t* grid_lut_256x8,
                                       size_t n_superblocks);
}
#endif

namespace strata::glimmer::x86_asm512_p16 {

inline constexpr size_t kSuperBlockWeights = 256U;
inline constexpr size_t kSubBlocksPerSuperBlock = 8U;
inline constexpr size_t kSubBlockWeights = 32U;
inline constexpr size_t kIq2Q8BlockBytes = q8_fast::kBlockBytes;  // 36U
inline constexpr size_t kQ8SuperBlockBytes =
    kSubBlocksPerSuperBlock * kIq2Q8BlockBytes;                   // 288U
inline constexpr size_t kIq2xxsGridLutBytes = 256U * 8U;       // 2048U

#pragma pack(push, 1)
// Exact GGML IQ2_XXS layout: 2 + 64 = 66 bytes per 256 weights.
// 8 sub-blocks of 32 weights (ib in 0..7), each occupying 8 bytes at qs + ib*8:
//   - Bytes [0..3]: 4 grid indices g0,g1,g2,g3 in [0..255], each indexing
//                   8 unsigned magnitudes in {1, 3, 5, 7} -> 32 magnitudes.
//   - Bytes [4..7]: little-endian uint32_t aux32:
//                     * bits [31:28]: scale_nib -> sc = 2 * scale_nib + 1 in [1..31]
//                     * bits [27:0]:  sign bits for k in [0..27] (1 = negative)
//                     * k in [28..31]: mirror sign bits [k - 28] (bits [3:0])
struct BlockIQ2XXS {
  uint16_t d_fp16;   // +0: superblock FP16 scale
  uint8_t qs[64];    // +2: 8 sub-blocks x 8 bytes
};
#pragma pack(pop)

static_assert(sizeof(BlockIQ2XXS) == 66U, "BlockIQ2XXS must be exactly 66 bytes");

inline constexpr size_t kIQ2XXSBlockBytes = sizeof(BlockIQ2XXS);  // 66U

// ============================================================================
// Build IQ2_XXS 256 x 8 Magnitude Lookup Table (entries strictly in {1,3,5,7})
// ============================================================================
[[nodiscard]] inline std::array<uint8_t, kIq2xxsGridLutBytes>
build_iq2xxs_grid_lut_256x8() noexcept {
  std::array<uint8_t, kIq2xxsGridLutBytes> lut{};
  for (size_t i = 0U; i < 256U; ++i) {
    for (size_t j = 0U; j < 8U; ++j) {
      const uint32_t shift = static_cast<uint32_t>((j * 2U) & 6U);
      const uint32_t mix =
          (static_cast<uint32_t>(i >> shift) ^ static_cast<uint32_t>(j >> 1U)) & 3U;
      lut[i * 8U + j] = static_cast<uint8_t>(mix * 2U + 1U);  // {1, 3, 5, 7}
    }
  }
  return lut;
}

// ============================================================================
// Runtime ISA Guard: AVX-512F + AVX-512BW + AVX-512VNNI + F16C + FMA
// ============================================================================
[[nodiscard]] inline bool iq2xxs_avx512_ready() noexcept {
  const auto caps = asm_dispatch::detect_cpu_isa();
  if (!caps.has_avx512f || !caps.has_avx512_vnni || !caps.has_f16c || !caps.has_fma) {
    return false;
  }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  static const bool has_bw = []() noexcept -> bool {
    unsigned int eax = 0U, ebx = 0U, ecx = 0U, edx = 0U;
    if (__get_cpuid_count(7U, 0U, &eax, &ebx, &ecx, &edx) == 0) {
      return false;
    }
    return (ebx & (1U << 30U)) != 0U;  // AVX-512BW
  }();
  return has_bw;
#else
  return false;
#endif
}

// ============================================================================
// Align-safe Helper & Portable C++20 Scalar Reference
// ============================================================================
[[nodiscard]] inline uint32_t read_le_u32(const uint8_t* p) noexcept {
  uint32_t v = 0U;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

[[nodiscard]] inline float iq2xxs_q8_dot_scalar(const void* w_iq2xxs,
                                                const void* x_q8_1,
                                                const uint8_t* grid_lut_256x8,
                                                size_t n_superblocks) noexcept {
  if (n_superblocks == 0U) {
    return 0.0f;
  }
  const auto* wp = static_cast<const uint8_t*>(w_iq2xxs);
  const auto* xp = static_cast<const uint8_t*>(x_q8_1);
  float acc = 0.0f;

  for (size_t sb = 0U; sb < n_superblocks; ++sb) {
    const uint8_t* blk = wp + sb * kIQ2XXSBlockBytes;
    const float d_w = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(blk));
    const uint8_t* qs = blk + 2U;
    const uint8_t* x_sb = xp + sb * kQ8SuperBlockBytes;

    float sb_acc = 0.0f;
    for (size_t ib = 0U; ib < kSubBlocksPerSuperBlock; ++ib) {
      const uint8_t* sub = qs + ib * 8U;
      const uint32_t aux32 = read_le_u32(sub + 4U);
      const uint32_t scale_nib = (aux32 >> 28U) & 0xFU;
      const int32_t sc = static_cast<int32_t>(2U * scale_nib + 1U);

      const uint8_t* xblk = x_sb + ib * kIq2Q8BlockBytes;
      const float d_x = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(xblk));
      int8_t xqs[kSubBlockWeights];
      std::memcpy(xqs, xblk + 4U, kSubBlockWeights);

      int32_t isum = 0;
      for (size_t g = 0U; g < 4U; ++g) {
        const uint8_t* lut_row = grid_lut_256x8 + static_cast<size_t>(sub[g]) * 8U;
        for (size_t j = 0U; j < 8U; ++j) {
          const size_t k = g * 8U + j;
          const uint32_t bit_idx = static_cast<uint32_t>(k < 28U ? k : (k - 28U));
          const bool neg = ((aux32 >> bit_idx) & 1U) != 0U;
          const int32_t mag = static_cast<int32_t>(lut_row[j]);
          const int32_t w = neg ? -mag : mag;
          isum += w * static_cast<int32_t>(xqs[k]);
        }
      }

      sb_acc += (d_x * static_cast<float>(sc)) * static_cast<float>(isum);
    }

    acc += (d_w * 0.25f) * sb_acc;
  }

  return acc;
}

}  // namespace strata::glimmer::x86_asm512_p16
