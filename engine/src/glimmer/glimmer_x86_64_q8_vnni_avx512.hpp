#pragma once
// ============================================================================
// Meta Muse Glimmer 1.5 30B — x86-64 Hand-Written AVX-512F/BW/VNNI Wrapper
//
// Namespace: strata::glimmer::x86_asm512
//
// Wraps the GAS assembly routines in glimmer_x86_64_q8_vnni_avx512.S:
//   - glimmer_asm_q8_0_q8_1_dot_avx512vnni(w_q8_0, x_q8_1, n_blocks)
//   - glimmer_asm_vec_dot_f32_avx512(a, b, n)
//   - glimmer_asm_rmsnorm_f32_avx512(x, w, out, n, eps, weight_offset)
//
// Includes runtime CPUID + XCR0 (0xE6 ZMM/opmask check) feature detection and
// portable C++20 scalar reference fallbacks so callers compile cleanly without
// -mavx512f/-mavx512vnni flags on any architecture.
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
float glimmer_asm_q8_0_q8_1_dot_avx512vnni(const void* w_q8_0,
                                           const void* x_q8_1,
                                           size_t n_blocks);
float glimmer_asm_vec_dot_f32_avx512(const float* a,
                                     const float* b,
                                     size_t n);
void glimmer_asm_rmsnorm_f32_avx512(const float* x,
                                    const float* w,
                                    float* out,
                                    size_t n,
                                    float eps,
                                    float weight_offset);
}
#endif

namespace strata::glimmer::x86_asm512 {

// Exact 34-byte Q8_0 weight block layout (fp16 d @ +0, int8 qs[32] @ +2).
struct BlockQ8_0 {
  uint16_t d_bits;
  int8_t qs[q8_fast::kBlockSize];
};
static_assert(sizeof(BlockQ8_0) == 34U, "BlockQ8_0 must be exactly 34 bytes");

inline constexpr size_t kQ8_0BlockBytes = 34U;
inline constexpr size_t kQ8_1BlockBytes = q8_fast::kBlockBytes;  // 36U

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
    // Verify OS saves XMM (1), YMM (2), opmask (5), ZMM_Hi256 (6), Hi16_ZMM (7)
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

[[nodiscard]] inline float vec_dot_f32_scalar(const float* a,
                                              const float* b,
                                              size_t n) noexcept {
  float acc = 0.0f;
  for (size_t i = 0U; i < n; ++i) {
    acc += a[i] * b[i];
  }
  return acc;
}

inline void rmsnorm_f32_scalar(const float* x,
                               const float* w,
                               float* out,
                               size_t n,
                               float eps,
                               float weight_offset) noexcept {
  if (n == 0U) {
    return;
  }
  float sum_sq = 0.0f;
  for (size_t i = 0U; i < n; ++i) {
    sum_sq += x[i] * x[i];
  }
  const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(n) + eps);
  for (size_t i = 0U; i < n; ++i) {
    out[i] = x[i] * inv_rms * (w[i] + weight_offset);
  }
}

// ============================================================================
// Runtime-Dispatched Public API (AVX-512/VNNI ASM -> C++20 scalar fallback)
// ============================================================================
[[nodiscard]] inline float q8_0_q8_1_dot(const void* w_q8_0,
                                         const void* x_q8_1,
                                         size_t n_blocks) noexcept {
#if defined(__x86_64__) && !defined(_WIN32)
  if (has_avx512f_bw_vnni()) {
    return glimmer_asm_q8_0_q8_1_dot_avx512vnni(w_q8_0, x_q8_1, n_blocks);
  }
#endif
  return q8_0_q8_1_dot_scalar(w_q8_0, x_q8_1, n_blocks);
}

[[nodiscard]] inline float vec_dot_f32(const float* a,
                                       const float* b,
                                       size_t n) noexcept {
#if defined(__x86_64__) && !defined(_WIN32)
  if (has_avx512f_bw_vnni()) {
    return glimmer_asm_vec_dot_f32_avx512(a, b, n);
  }
#endif
  return vec_dot_f32_scalar(a, b, n);
}

inline void rmsnorm_f32(const float* x,
                        const float* w,
                        float* out,
                        size_t n,
                        float eps,
                        float weight_offset) noexcept {
#if defined(__x86_64__) && !defined(_WIN32)
  if (has_avx512f_bw_vnni()) {
    glimmer_asm_rmsnorm_f32_avx512(x, w, out, n, eps, weight_offset);
    return;
  }
#endif
  rmsnorm_f32_scalar(x, w, out, n, eps, weight_offset);
}

}  // namespace strata::glimmer::x86_asm512
