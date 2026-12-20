#pragma once
// ============================================================================
// Meta Muse Glimmer 1.5 30B — x86-64 Hand-Written AVX2 Assembly Wrapper
//
// Namespace: strata::glimmer::x86_asm
//
// Wraps the GAS assembly routines in glimmer_x86_64_q8_dot_avx2.S:
//   - glimmer_asm_q8_0_q8_1_dot_avx2(w_q8_0, x_q8_1, n_blocks)
//   - glimmer_asm_quantize_q8_1_row_avx2(src, dst_q8_1, n_blocks)
//
// Includes runtime CPUID/XGETBV check (AVX2 + FMA + F16C + OSXSAVE) and
// portable C++20 scalar reference fallbacks so it compiles cleanly without
// -mavx2 on any architecture.
// ============================================================================

#include <algorithm>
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
float glimmer_asm_q8_0_q8_1_dot_avx2(const void* w_q8_0,
                                     const void* x_q8_1,
                                     size_t n_blocks);
void glimmer_asm_quantize_q8_1_row_avx2(const float* src,
                                        void* dst_q8_1,
                                        size_t n_blocks);
}
#endif

namespace strata::glimmer::x86_asm {

// Exact 34-byte Q8_0 weight block layout (fp16 d + int8 qs[32]).
struct BlockQ8_0 {
  uint16_t d_bits;
  int8_t qs[q8_fast::kBlockSize];
};
static_assert(sizeof(BlockQ8_0) == 34U, "BlockQ8_0 must be exactly 34 bytes");

inline constexpr size_t kQ8_0BlockBytes = 34U;
inline constexpr size_t kQ8_1BlockBytes = q8_fast::kBlockBytes;  // 36U

// ============================================================================
// Runtime CPUID Check: AVX2 + FMA + F16C + OS AVX state saved by OS
// ============================================================================
[[nodiscard]] inline bool has_avx2_fma_f16c() noexcept {
#if defined(__x86_64__) && !defined(_WIN32)
  static const bool supported = []() noexcept -> bool {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid(0, &eax, &ebx, &ecx, &edx) == 0 || eax < 7) {
      return false;
    }
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) == 0) {
      return false;
    }
    // Leaf 1 ECX: FMA (bit 12), OSXSAVE (bit 27), AVX (bit 28), F16C (bit 29)
    constexpr unsigned int kLeaf1Mask = (1U << 12) | (1U << 27) | (1U << 28) | (1U << 29);
    if ((ecx & kLeaf1Mask) != kLeaf1Mask) {
      return false;
    }
    // Verify OS saves/restores YMM (XCR0 bits 1 and 2: XMM + YMM)
    unsigned int xcr0_lo = 0, xcr0_hi = 0;
    __asm__ __volatile__("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    if ((xcr0_lo & 0x6U) != 0x6U) {
      return false;
    }
    // Leaf 7, subleaf 0 EBX: AVX2 (bit 5)
    if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) == 0) {
      return false;
    }
    return (ebx & (1U << 5)) != 0;
  }();
  return supported;
#else
  return false;
#endif
}

// ============================================================================
// Portable C++20 Scalar Reference Kernels
// ============================================================================
[[nodiscard]] inline float q8_0_q8_1_dot_scalar(const void* w_q8_0,
                                                const void* x_q8_1,
                                                size_t n_blocks) noexcept {
  if (n_blocks == 0U) {
    return 0.0f;
  }
  const auto* wp = static_cast<const uint8_t*>(w_q8_0);
  const auto* xp = static_cast<const uint8_t*>(x_q8_1);
  float acc = 0.0f;

  for (size_t b = 0U; b < n_blocks; ++b) {
    const uint8_t* wblk = wp + b * kQ8_0BlockBytes;
    const uint8_t* xblk = xp + b * kQ8_1BlockBytes;

    const float dw = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(wblk));
    const float dx = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(xblk));

    int8_t wqs[q8_fast::kBlockSize];
    int8_t xqs[q8_fast::kBlockSize];
    std::memcpy(wqs, wblk + 2U, q8_fast::kBlockSize);
    std::memcpy(xqs, xblk + 4U, q8_fast::kBlockSize);

    int32_t sumi = 0;
    for (size_t j = 0U; j < q8_fast::kBlockSize; ++j) {
      sumi += static_cast<int32_t>(wqs[j]) * static_cast<int32_t>(xqs[j]);
    }
    acc += (dw * dx) * static_cast<float>(sumi);
  }
  return acc;
}

inline void quantize_q8_1_row_scalar(const float* src,
                                     void* dst_q8_1,
                                     size_t n_blocks) noexcept {
  if (n_blocks == 0U) {
    return;
  }
  auto* dst = static_cast<uint8_t*>(dst_q8_1);
  for (size_t b = 0U; b < n_blocks; ++b) {
    q8_fast::detail::quantize_block_q8_1_scalar(
        src + b * q8_fast::kBlockSize,
        dst + b * kQ8_1BlockBytes);
  }
}

// ============================================================================
// Runtime-Dispatched Public API (ASM fast path -> scalar fallback)
// ============================================================================
[[nodiscard]] inline float q8_0_q8_1_dot(const void* w_q8_0,
                                         const void* x_q8_1,
                                         size_t n_blocks) noexcept {
#if defined(__x86_64__) && !defined(_WIN32)
  if (has_avx2_fma_f16c()) {
    return glimmer_asm_q8_0_q8_1_dot_avx2(w_q8_0, x_q8_1, n_blocks);
  }
#endif
  return q8_0_q8_1_dot_scalar(w_q8_0, x_q8_1, n_blocks);
}

inline void quantize_q8_1_row(const float* src,
                              void* dst_q8_1,
                              size_t n_blocks) noexcept {
#if defined(__x86_64__) && !defined(_WIN32)
  if (has_avx2_fma_f16c()) {
    glimmer_asm_quantize_q8_1_row_avx2(src, dst_q8_1, n_blocks);
    return;
  }
#endif
  quantize_q8_1_row_scalar(src, dst_q8_1, n_blocks);
}

}  // namespace strata::glimmer::x86_asm
