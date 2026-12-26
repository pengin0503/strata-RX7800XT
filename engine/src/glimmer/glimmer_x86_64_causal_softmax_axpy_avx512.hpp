#pragma once
// ============================================================================
// Phase 16: Model-Agnostic x86-64 AVX-512F Fused Causal-Mask Attention Softmax,
// AXPY, and Elementwise Mul-Add Kernels
//
// Namespace: strata::glimmer::x86_asm512_p16
// ============================================================================

#include "glimmer_phase11_asm_dispatch.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

#if defined(GLIMMER_HAVE_X86_64_ASM)
extern "C" {
void glimmer_asm_causal_mask_softmax_f32_avx512(float* scores, size_t seq_len,
                                                size_t valid_len, float scale);
void glimmer_asm_axpy_f32_avx512(float* y, const float* x, float alpha, size_t n);
void glimmer_asm_elemwise_mul_add_f32_avx512(const float* a, const float* b,
                                             const float* c, float* out, size_t n);
}
#endif

namespace strata::glimmer::x86_asm512_p16 {

// ============================================================================
// Portable C++20 Scalar Reference Implementations
// ============================================================================
inline void causal_mask_softmax_f32_scalar(float* scores, size_t seq_len,
                                           size_t valid_len, float scale) noexcept {
  if (seq_len == 0U) {
    return;
  }
  const size_t vlen = std::min(valid_len, seq_len);
  if (vlen == 0U) {
    for (size_t j = 0U; j < seq_len; ++j) {
      scores[j] = 0.0f;
    }
    return;
  }

  float max_val = -std::numeric_limits<float>::infinity();
  for (size_t j = 0U; j < vlen; ++j) {
    const float v = scores[j] * scale;
    scores[j] = v;
    if (std::isfinite(v) && v > max_val) {
      max_val = v;
    }
  }
  if (!std::isfinite(max_val)) {
    std::fill_n(scores, seq_len, 0.0f);
    return;
  }

  float sum = 0.0f;
  for (size_t j = 0U; j < vlen; ++j) {
    const float e = std::isfinite(scores[j]) ? std::exp(scores[j] - max_val) : 0.0f;
    scores[j] = std::isfinite(e) ? e : 0.0f;
    sum += scores[j];
  }

  const float inv_sum = (sum > 0.0f && std::isfinite(sum)) ? (1.0f / sum) : 0.0f;
  for (size_t j = 0U; j < vlen; ++j) {
    scores[j] *= inv_sum;
  }
  for (size_t j = vlen; j < seq_len; ++j) {
    scores[j] = 0.0f;
  }
}

inline void axpy_f32_scalar(float* y, const float* x, float alpha, size_t n) noexcept {
  for (size_t i = 0U; i < n; ++i) {
    y[i] += alpha * x[i];
  }
}

inline void elemwise_mul_add_f32_scalar(const float* a, const float* b,
                                        const float* c, float* out, size_t n) noexcept {
  for (size_t i = 0U; i < n; ++i) {
    out[i] = a[i] * b[i] + c[i];
  }
}

}  // namespace strata::glimmer::x86_asm512_p16
