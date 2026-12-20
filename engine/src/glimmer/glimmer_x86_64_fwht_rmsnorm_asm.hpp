#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__x86_64__) && !defined(_WIN32)
#include <cpuid.h>

extern "C" {
void glimmer_asm_fwht128_inplace_avx2(float* x);
void glimmer_asm_rmsnorm_f32_avx2(
    const float* x,
    const float* w,
    float* out,
    size_t n,
    float eps,
    float weight_offset);
}
#endif

namespace strata::glimmer::x86_asm {

inline constexpr float kInvSqrt128 = 0.08838834764831845f;

inline bool cpu_has_avx2_fma() noexcept {
#if defined(__x86_64__) && !defined(_WIN32)
  unsigned int max_leaf = 0;
  unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
  if (__get_cpuid(0, &max_leaf, &ebx, &ecx, &edx) == 0 || max_leaf < 7) {
    return false;
  }
  if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) == 0) {
    return false;
  }
  const bool has_fma = (ecx & (1U << 12U)) != 0U;
  const bool has_osxsave = (ecx & (1U << 27U)) != 0U;
  const bool has_avx = (ecx & (1U << 28U)) != 0U;
  if (!has_fma || !has_osxsave || !has_avx) {
    return false;
  }
  unsigned int xcr0_lo = 0, xcr0_hi = 0;
  __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0U));
  const bool os_avx = (xcr0_lo & 0x6U) == 0x6U;
  if (!os_avx) {
    return false;
  }
  if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) == 0) {
    return false;
  }
  return (ebx & (1U << 5U)) != 0U;  // AVX2
#else
  return false;
#endif
}

inline void fwht128_inplace_scalar(float* x) noexcept {
  for (size_t h = 1; h < 128; h <<= 1U) {
    for (size_t i = 0; i < 128; i += (h << 1U)) {
      for (size_t j = i; j < i + h; ++j) {
        const float a = x[j];
        const float b = x[j + h];
        x[j] = a + b;
        x[j + h] = a - b;
      }
    }
  }
  for (size_t i = 0; i < 128; ++i) {
    x[i] *= kInvSqrt128;
  }
}

inline void rmsnorm_f32_scalar(
    const float* x,
    const float* w,
    float* out,
    size_t n,
    float eps,
    float weight_offset) noexcept {
  if (n == 0) {
    return;
  }
  float sum_sq = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    sum_sq += x[i] * x[i];
  }
  const float mean_sq = sum_sq / static_cast<float>(n);
  const float inv_rms = 1.0f / std::sqrt(mean_sq + eps);
  for (size_t i = 0; i < n; ++i) {
    out[i] = x[i] * inv_rms * (w[i] + weight_offset);
  }
}

inline void fwht128_inplace(float* x) noexcept {
#if defined(__x86_64__) && !defined(_WIN32)
  static const bool kUseAvx2 = cpu_has_avx2_fma();
  if (kUseAvx2) {
    glimmer_asm_fwht128_inplace_avx2(x);
    return;
  }
#endif
  fwht128_inplace_scalar(x);
}

inline void rmsnorm_f32(
    const float* x,
    const float* w,
    float* out,
    size_t n,
    float eps,
    float weight_offset) noexcept {
#if defined(__x86_64__) && !defined(_WIN32)
  static const bool kUseAvx2 = cpu_has_avx2_fma();
  if (kUseAvx2) {
    glimmer_asm_rmsnorm_f32_avx2(x, w, out, n, eps, weight_offset);
    return;
  }
#endif
  rmsnorm_f32_scalar(x, w, out, n, eps, weight_offset);
}

}  // namespace strata::glimmer::x86_asm
