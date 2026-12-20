#pragma once
// ============================================================================
// Meta Muse Glimmer 1.5 30B — Phase 13: x86-64 AVX-512F/BW/VNNI Q3_K / Q6_K
//
// Namespace: strata::glimmer::x86_asm512_p13
//
// Wraps hand-written GAS assembly routines in glimmer_x86_64_q3k_q6k_avx512.S:
//   - glimmer_asm_q3k_q8_dot_avx512(w_q3k, x_q8_blocks, n_superblocks)
//   - glimmer_asm_q6k_q8_dot_avx512(w_q6k, x_q8_blocks, n_superblocks)
//
// Includes packed GGML BlockQ3K (110 B / 256 weights) & BlockQ6K (210 B / 256
// weights) definitions, runtime CPUID + XCR0 (0xE6 ZMM/opmask) check, and
// exact portable C++20 scalar reference implementations.
// ============================================================================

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
float glimmer_asm_q3k_q8_dot_avx512(const void* w_q3k,
                                    const void* x_q8_blocks,
                                    size_t n_superblocks);
float glimmer_asm_q6k_q8_dot_avx512(const void* w_q6k,
                                    const void* x_q8_blocks,
                                    size_t n_superblocks);
}
#endif

namespace strata::glimmer::x86_asm512_p13 {

inline constexpr size_t kSuperBlockWeights = 256U;
inline constexpr size_t kQ8BlocksPerSuperBlock = 8U;
inline constexpr size_t kQ8BlockBytes = q8_fast::kBlockBytes;  // 36U
inline constexpr size_t kQ8SuperBlockBytes = kQ8BlocksPerSuperBlock * kQ8BlockBytes;  // 288U

#pragma pack(push, 1)
// Exact GGML Q3_K layout: 32 + 64 + 12 + 2 = 110 bytes per 256 weights.
struct BlockQ3K {
  uint8_t hmask[32];   // +0:   high bit mask (bit b selects +4 offset for block b)
  uint8_t qs[64];      // +32:  low 2-bit quants packed 4 per byte
  uint8_t scales[12];  // +96:  16 x 6-bit scales packed into 12 bytes
  uint16_t d_fp16;     // +108: superblock FP16 scale
};

// Exact GGML Q6_K layout: 128 + 64 + 16 + 2 = 210 bytes per 256 weights.
struct BlockQ6K {
  uint8_t ql[128];     // +0:   low 4 bits of each 6-bit quant
  uint8_t qh[64];      // +128: high 2 bits of each 6-bit quant
  int8_t scales[16];   // +192: 16 signed 8-bit sub-block scales
  uint16_t d_fp16;     // +208: superblock FP16 scale
};
#pragma pack(pop)

static_assert(sizeof(BlockQ3K) == 110U, "BlockQ3K must be exactly 110 bytes");
static_assert(sizeof(BlockQ6K) == 210U, "BlockQ6K must be exactly 210 bytes");

inline constexpr size_t kQ3KBlockBytes = sizeof(BlockQ3K);  // 110U
inline constexpr size_t kQ6KBlockBytes = sizeof(BlockQ6K);  // 210U

// ============================================================================
// Runtime CPUID + XCR0 Check: AVX-512F + AVX-512BW + AVX-512VNNI + F16C + ZMM
// ============================================================================
[[nodiscard]] inline bool has_avx512f_bw_vnni() noexcept {
#if defined(__x86_64__) && !defined(_WIN32)
  static const bool supported = []() noexcept -> bool {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid(0, &eax, &ebx, &ecx, &edx) == 0 || eax < 7) {
      return false;
    }
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) == 0) {
      return false;
    }
    // Leaf 1 ECX: FMA (12), OSXSAVE (27), AVX (28), F16C (29)
    constexpr unsigned int kLeaf1Mask =
        (1U << 12) | (1U << 27) | (1U << 28) | (1U << 29);
    if ((ecx & kLeaf1Mask) != kLeaf1Mask) {
      return false;
    }
    // XCR0: XMM (1), YMM (2), opmask (5), ZMM_Hi256 (6), Hi16_ZMM (7)
    unsigned int xcr0_lo = 0, xcr0_hi = 0;
    __asm__ __volatile__("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    constexpr unsigned int kXcr0ZmmMask = 0xE6U;
    if ((xcr0_lo & kXcr0ZmmMask) != kXcr0ZmmMask) {
      return false;
    }
    // Leaf 7, subleaf 0: EBX has AVX512F (16) & AVX512BW (30); ECX has AVX512_VNNI (11)
    if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) == 0) {
      return false;
    }
    constexpr unsigned int kLeaf7EbxMask = (1U << 16) | (1U << 30);
    constexpr unsigned int kLeaf7EcxMask = (1U << 11);
    return ((ebx & kLeaf7EbxMask) == kLeaf7EbxMask) &&
           ((ecx & kLeaf7EcxMask) == kLeaf7EcxMask);
  }();
  return supported;
#else
  return false;
#endif
}

// ============================================================================
// Portable C++20 Scalar Reference Kernels
// ============================================================================
[[nodiscard]] inline uint32_t read_le_u32(const uint8_t* p) noexcept {
  uint32_t v = 0U;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

[[nodiscard]] inline float q3k_q8_dot_scalar(const void* w_q3k,
                                             const void* x_q8_blocks,
                                             size_t n_superblocks) noexcept {
  if (n_superblocks == 0U) {
    return 0.0f;
  }
  const auto* wp = static_cast<const uint8_t*>(w_q3k);
  const auto* xp = static_cast<const uint8_t*>(x_q8_blocks);
  float acc = 0.0f;

  constexpr uint32_t kmask1 = 0x03030303U;
  constexpr uint32_t kmask2 = 0x0F0F0F0FU;

  for (size_t sb = 0U; sb < n_superblocks; ++sb) {
    const uint8_t* blk = wp + sb * kQ3KBlockBytes;
    const uint8_t* hmask = blk;
    const uint8_t* qs = blk + 32U;
    const uint8_t* sc_raw = blk + 96U;
    const float d_w = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(blk + 108U));

    uint32_t aux[4] = {};
    aux[0] = read_le_u32(sc_raw + 0U);
    aux[1] = read_le_u32(sc_raw + 4U);
    aux[2] = read_le_u32(sc_raw + 8U);
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4U) & kmask2) | (((tmp >> 4U) & kmask1) << 4U);
    aux[3] = ((aux[1] >> 4U) & kmask2) | (((tmp >> 6U) & kmask1) << 4U);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0U) & kmask1) << 4U);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2U) & kmask1) << 4U);

    int8_t scales[16] = {};
    for (size_t i = 0U; i < 4U; ++i) {
      scales[i * 4U + 0U] = static_cast<int8_t>(((aux[i] >> 0U) & 0xFFU));
      scales[i * 4U + 1U] = static_cast<int8_t>(((aux[i] >> 8U) & 0xFFU));
      scales[i * 4U + 2U] = static_cast<int8_t>(((aux[i] >> 16U) & 0xFFU));
      scales[i * 4U + 3U] = static_cast<int8_t>(((aux[i] >> 24U) & 0xFFU));
    }

    const uint8_t* x_sb = xp + sb * kQ8SuperBlockBytes;
    float sb_acc = 0.0f;
    size_t is = 0U;
    uint8_t m = 1U;
    size_t q8_idx = 0U;

    for (size_t n128 = 0U; n128 < 256U; n128 += 128U) {
      const uint8_t* q = qs + (n128 / 4U);
      uint32_t shift = 0U;
      for (size_t j = 0U; j < 4U; ++j) {
        const uint8_t* xblk = x_sb + q8_idx * kQ8BlockBytes;
        const float d_x = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(xblk));
        int8_t xqs[32];
        std::memcpy(xqs, xblk + 4U, 32U);

        const int32_t s0 = static_cast<int32_t>(scales[is++]) - 32;
        int32_t dot0 = 0;
        for (size_t l = 0U; l < 16U; ++l) {
          const int32_t q3_u = static_cast<int32_t>((q[l] >> shift) & 3U) |
                               ((hmask[l] & m) ? 4 : 0);
          dot0 += (q3_u - 4) * static_cast<int32_t>(xqs[l]);
        }

        const int32_t s1 = static_cast<int32_t>(scales[is++]) - 32;
        int32_t dot1 = 0;
        for (size_t l = 0U; l < 16U; ++l) {
          const int32_t q3_u = static_cast<int32_t>((q[l + 16U] >> shift) & 3U) |
                               ((hmask[l + 16U] & m) ? 4 : 0);
          dot1 += (q3_u - 4) * static_cast<int32_t>(xqs[l + 16U]);
        }

        sb_acc += d_x * static_cast<float>(s0 * dot0 + s1 * dot1);
        shift += 2U;
        m = static_cast<uint8_t>(m << 1U);
        ++q8_idx;
      }
    }
    acc += d_w * sb_acc;
  }
  return acc;
}

[[nodiscard]] inline float q6k_q8_dot_scalar(const void* w_q6k,
                                             const void* x_q8_blocks,
                                             size_t n_superblocks) noexcept {
  if (n_superblocks == 0U) {
    return 0.0f;
  }
  const auto* wp = static_cast<const uint8_t*>(w_q6k);
  const auto* xp = static_cast<const uint8_t*>(x_q8_blocks);
  float acc = 0.0f;

  for (size_t sb = 0U; sb < n_superblocks; ++sb) {
    const uint8_t* blk = wp + sb * kQ6KBlockBytes;
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128U;
    const uint8_t* sc_raw = blk + 192U;
    const float d_w = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(blk + 208U));

    const uint8_t* x_sb = xp + sb * kQ8SuperBlockBytes;
    float sb_acc = 0.0f;

    for (size_t n128 = 0U; n128 < 256U; n128 += 128U) {
      const uint8_t* ql_p = ql + (n128 / 2U);
      const uint8_t* qh_p = qh + (n128 / 4U);
      const uint8_t* sc_p = sc_raw + (n128 / 16U);
      const size_t q8_base = n128 / 32U;

      int32_t dot[8] = {};
      for (size_t l = 0U; l < 32U; ++l) {
        const size_t is = l / 16U;
        const int32_t q1 = static_cast<int32_t>((ql_p[l] & 0x0FU) | (((qh_p[l] >> 0U) & 3U) << 4U)) - 32;
        const int32_t q2 = static_cast<int32_t>((ql_p[l + 32U] & 0x0FU) | (((qh_p[l] >> 2U) & 3U) << 4U)) - 32;
        const int32_t q3 = static_cast<int32_t>((ql_p[l] >> 4U) | (((qh_p[l] >> 4U) & 3U) << 4U)) - 32;
        const int32_t q4 = static_cast<int32_t>((ql_p[l + 32U] >> 4U) | (((qh_p[l] >> 6U) & 3U) << 4U)) - 32;

        const auto x1 = static_cast<int32_t>(static_cast<int8_t>(x_sb[(q8_base + 0U) * kQ8BlockBytes + 4U + l]));
        const auto x2 = static_cast<int32_t>(static_cast<int8_t>(x_sb[(q8_base + 1U) * kQ8BlockBytes + 4U + l]));
        const auto x3 = static_cast<int32_t>(static_cast<int8_t>(x_sb[(q8_base + 2U) * kQ8BlockBytes + 4U + l]));
        const auto x4 = static_cast<int32_t>(static_cast<int8_t>(x_sb[(q8_base + 3U) * kQ8BlockBytes + 4U + l]));

        dot[0U + is] += q1 * x1;
        dot[2U + is] += q2 * x2;
        dot[4U + is] += q3 * x3;
        dot[6U + is] += q4 * x4;
      }

      for (size_t b4 = 0U; b4 < 4U; ++b4) {
        const float d_x = q8_fast::fp16_to_fp32_safe(
            q8_fast::read_le_u16(x_sb + (q8_base + b4) * kQ8BlockBytes));
        const int32_t s0 = static_cast<int32_t>(static_cast<int8_t>(sc_p[b4 * 2U + 0U]));
        const int32_t s1 = static_cast<int32_t>(static_cast<int8_t>(sc_p[b4 * 2U + 1U]));
        sb_acc += d_x * static_cast<float>(s0 * dot[b4 * 2U + 0U] + s1 * dot[b4 * 2U + 1U]);
      }
    }
    acc += d_w * sb_acc;
  }
  return acc;
}

// ============================================================================
// Runtime-Dispatched Public API (AVX-512/VNNI ASM -> C++20 scalar fallback)
// ============================================================================
[[nodiscard]] inline float q3k_q8_dot(const void* w_q3k,
                                      const void* x_q8_blocks,
                                      size_t n_superblocks) noexcept {
#if defined(__x86_64__) && !defined(_WIN32)
  if (has_avx512f_bw_vnni()) {
    return glimmer_asm_q3k_q8_dot_avx512(w_q3k, x_q8_blocks, n_superblocks);
  }
#endif
  return q3k_q8_dot_scalar(w_q3k, x_q8_blocks, n_superblocks);
}

[[nodiscard]] inline float q6k_q8_dot(const void* w_q6k,
                                      const void* x_q8_blocks,
                                      size_t n_superblocks) noexcept {
#if defined(__x86_64__) && !defined(_WIN32)
  if (has_avx512f_bw_vnni()) {
    return glimmer_asm_q6k_q8_dot_avx512(w_q6k, x_q8_blocks, n_superblocks);
  }
#endif
  return q6k_q8_dot_scalar(w_q6k, x_q8_blocks, n_superblocks);
}

}  // namespace strata::glimmer::x86_asm512_p13
