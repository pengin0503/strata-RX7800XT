#pragma once
// ============================================================================
// Meta Muse Glimmer 1.5 30B — Phase 14: x86-64 AVX-512F/BW/VNNI Q4_K / Q5_K
//
// Namespace: strata::glimmer::x86_asm512_p14
//
// Wraps hand-written GAS assembly routines in glimmer_x86_64_q4k_q5k_avx512.S:
//   - glimmer_asm_q4k_q8_dot_avx512(w_q4k, x_q8_blocks, n_superblocks)
//   - glimmer_asm_q5k_q8_dot_avx512(w_q5k, x_q8_blocks, n_superblocks)
//
// Includes packed GGML BlockQ4K (144 B / 256 weights) & BlockQ5K (176 B / 256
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
float glimmer_asm_q4k_q8_dot_avx512(const void* w_q4k,
                                    const void* x_q8_blocks,
                                    size_t n_superblocks);
float glimmer_asm_q5k_q8_dot_avx512(const void* w_q5k,
                                    const void* x_q8_blocks,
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

#pragma pack(push, 1)
// Exact GGML Q4_K layout: 2 + 2 + 12 + 128 = 144 bytes per 256 weights.
struct BlockQ4K {
  uint16_t d_fp16;     // +0:  superblock FP16 scale
  uint16_t dmin_fp16;  // +2:  superblock FP16 min scale
  uint8_t scales[12];  // +4:  8 x 6-bit (sc, m) pairs packed into 12 bytes
  uint8_t qs[128];     // +16: 256 x 4-bit unsigned quants packed 2 per byte
};

// Exact GGML Q5_K layout: 2 + 2 + 12 + 32 + 128 = 176 bytes per 256 weights.
struct BlockQ5K {
  uint16_t d_fp16;     // +0:  superblock FP16 scale
  uint16_t dmin_fp16;  // +2:  superblock FP16 min scale
  uint8_t scales[12];  // +4:  8 x 6-bit (sc, m) pairs packed into 12 bytes
  uint8_t qh[32];      // +16: high 1-bit mask for each of 256 weights
  uint8_t qs[128];     // +48: low 4-bit unsigned quants packed 2 per byte
};
#pragma pack(pop)

static_assert(sizeof(BlockQ4K) == 144U, "BlockQ4K must be exactly 144 bytes");
static_assert(sizeof(BlockQ5K) == 176U, "BlockQ5K must be exactly 176 bytes");

inline constexpr size_t kQ4KBlockBytes = sizeof(BlockQ4K);  // 144U
inline constexpr size_t kQ5KBlockBytes = sizeof(BlockQ5K);  // 176U

// ============================================================================
// Runtime CPUID + XCR0 Check: AVX-512F + AVX-512BW + AVX-512VNNI + F16C + ZMM
// ============================================================================
#ifndef GLIMMER_X86_ASM512_P14_COMMON_DEFINED
#define GLIMMER_X86_ASM512_P14_COMMON_DEFINED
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
#endif

// ============================================================================
// Standard GGML 6-bit scale/min unpack helper
// ============================================================================
inline void get_scale_min_k4(int j,
                             const uint8_t* q,
                             uint8_t& d,
                             uint8_t& m) noexcept {
  if (j < 4) {
    d = static_cast<uint8_t>(q[j] & 63U);
    m = static_cast<uint8_t>(q[j + 4] & 63U);
  } else {
    d = static_cast<uint8_t>((q[j + 4] & 0x0FU) | ((q[j - 4] >> 6U) << 4U));
    m = static_cast<uint8_t>((q[j + 4] >> 4U) | ((q[j] >> 6U) << 4U));
  }
}

// ============================================================================
// Portable C++20 Scalar Reference Kernels
// ============================================================================
[[nodiscard]] inline float q4k_q8_dot_scalar(const void* w_q4k,
                                             const void* x_q8_blocks,
                                             size_t n_superblocks) noexcept {
  if (n_superblocks == 0U || w_q4k == nullptr || x_q8_blocks == nullptr) {
    return 0.0f;
  }
  const auto* w_bytes = static_cast<const uint8_t*>(w_q4k);
  const auto* x_bytes = static_cast<const uint8_t*>(x_q8_blocks);

  float total = 0.0f;
  for (size_t sb = 0U; sb < n_superblocks; ++sb) {
    BlockQ4K blk{};
    std::memcpy(&blk, w_bytes + sb * kQ4KBlockBytes, kQ4KBlockBytes);

    const float d_w = q8_fast::fp16_to_fp32_safe(blk.d_fp16);
    const float dmin_w = q8_fast::fp16_to_fp32_safe(blk.dmin_fp16);
    const uint8_t* x_sb = x_bytes + sb * kQ8SuperBlockBytes;

    float sb_d_acc = 0.0f;
    float sb_m_acc = 0.0f;
    for (int p = 0; p < 4; ++p) {
      const uint8_t* q_pair = blk.qs + p * 32;
      for (int half = 0; half < 2; ++half) {
        const int j = 2 * p + half;
        uint8_t sc = 0U;
        uint8_t m = 0U;
        get_scale_min_k4(j, blk.scales, sc, m);

        const uint8_t* xb = x_sb + static_cast<size_t>(j) * kQ8BlockBytes;
        const float d_x = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(xb));
        const auto* xq = reinterpret_cast<const int8_t*>(xb + 4U);

        int32_t dot = 0;
        int32_t sum_x = 0;
        for (int l = 0; l < 32; ++l) {
          const int32_t q4 = (half == 0)
                                 ? static_cast<int32_t>(q_pair[l] & 0x0FU)
                                 : static_cast<int32_t>(q_pair[l] >> 4U);
          const int32_t xv = static_cast<int32_t>(xq[l]);
          dot += q4 * xv;
          sum_x += xv;
        }
        sb_d_acc += d_x * static_cast<float>(static_cast<int32_t>(sc) * dot);
        sb_m_acc += d_x * static_cast<float>(static_cast<int32_t>(m) * sum_x);
      }
    }
    total += d_w * sb_d_acc - dmin_w * sb_m_acc;
  }
  return total;
}

[[nodiscard]] inline float q5k_q8_dot_scalar(const void* w_q5k,
                                             const void* x_q8_blocks,
                                             size_t n_superblocks) noexcept {
  if (n_superblocks == 0U || w_q5k == nullptr || x_q8_blocks == nullptr) {
    return 0.0f;
  }
  const auto* w_bytes = static_cast<const uint8_t*>(w_q5k);
  const auto* x_bytes = static_cast<const uint8_t*>(x_q8_blocks);

  float total = 0.0f;
  for (size_t sb = 0U; sb < n_superblocks; ++sb) {
    BlockQ5K blk{};
    std::memcpy(&blk, w_bytes + sb * kQ5KBlockBytes, kQ5KBlockBytes);

    const float d_w = q8_fast::fp16_to_fp32_safe(blk.d_fp16);
    const float dmin_w = q8_fast::fp16_to_fp32_safe(blk.dmin_fp16);
    const uint8_t* x_sb = x_bytes + sb * kQ8SuperBlockBytes;

    float sb_d_acc = 0.0f;
    float sb_m_acc = 0.0f;
    for (int p = 0; p < 4; ++p) {
      const uint8_t* q_pair = blk.qs + p * 32;
      for (int half = 0; half < 2; ++half) {
        const int j = 2 * p + half;
        uint8_t sc = 0U;
        uint8_t m = 0U;
        get_scale_min_k4(j, blk.scales, sc, m);

        const uint8_t* xb = x_sb + static_cast<size_t>(j) * kQ8BlockBytes;
        const float d_x = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(xb));
        const auto* xq = reinterpret_cast<const int8_t*>(xb + 4U);

        const uint8_t hbit = static_cast<uint8_t>(1U << j);
        int32_t dot = 0;
        int32_t sum_x = 0;
        for (int l = 0; l < 32; ++l) {
          const int32_t q4 = (half == 0)
                                 ? static_cast<int32_t>(q_pair[l] & 0x0FU)
                                 : static_cast<int32_t>(q_pair[l] >> 4U);
          const int32_t q5 = q4 + (((blk.qh[l] & hbit) != 0U) ? 16 : 0);
          const int32_t xv = static_cast<int32_t>(xq[l]);
          dot += q5 * xv;
          sum_x += xv;
        }
        sb_d_acc += d_x * static_cast<float>(static_cast<int32_t>(sc) * dot);
        sb_m_acc += d_x * static_cast<float>(static_cast<int32_t>(m) * sum_x);
      }
    }
    total += d_w * sb_d_acc - dmin_w * sb_m_acc;
  }
  return total;
}

// ============================================================================
// Runtime-Dispatched Wrappers
// ============================================================================
[[nodiscard]] inline float q4k_q8_dot_dispatch(const void* w_q4k,
                                               const void* x_q8_blocks,
                                               size_t n_superblocks) noexcept {
#if defined(__x86_64__) && !defined(_WIN32) && defined(GLIMMER_HAVE_X86_64_ASM)
  if (has_avx512f_bw_vnni()) {
    return glimmer_asm_q4k_q8_dot_avx512(w_q4k, x_q8_blocks, n_superblocks);
  }
#endif
  return q4k_q8_dot_scalar(w_q4k, x_q8_blocks, n_superblocks);
}

[[nodiscard]] inline float q5k_q8_dot_dispatch(const void* w_q5k,
                                               const void* x_q8_blocks,
                                               size_t n_superblocks) noexcept {
#if defined(__x86_64__) && !defined(_WIN32) && defined(GLIMMER_HAVE_X86_64_ASM)
  if (has_avx512f_bw_vnni()) {
    return glimmer_asm_q5k_q8_dot_avx512(w_q5k, x_q8_blocks, n_superblocks);
  }
#endif
  return q5k_q8_dot_scalar(w_q5k, x_q8_blocks, n_superblocks);
}

}  // namespace strata::glimmer::x86_asm512_p14
