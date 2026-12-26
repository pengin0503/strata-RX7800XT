#pragma once
// ============================================================================
// Model-agnostic x86-64 AVX-512F Min-P & Log-Sum-Exp Kernels (Phase 17)
//
// Namespace: strata::glimmer::x86_asm512_p17
// Provides:
//   - extern "C" prototypes for AVX-512F GAS assembly hot-paths
//   - Portable C++20 scalar reference implementations
//
// Note on glimmer_asm_logits_lse_f32_avx512:
//   Returns sum_exp = sum_i exp(logits[i] - max_logit) and writes max_logit
//   to *out_max (if non-null) so callers can compute logsumexp as
//   max_logit + std::log(sum_exp) without a libm call inside the .S kernel.
// ============================================================================

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::glimmer::x86_asm512_p17 {

#if defined(GLIMMER_HAVE_X86_64_ASM)
extern "C" {
size_t glimmer_asm_minp_filter_f32_avx512(const float* logits,
                                          size_t vocab_size,
                                          float max_logit,
                                          float log_min_p,
                                          uint32_t* out_indices,
                                          float* out_values);

float glimmer_asm_logits_lse_f32_avx512(const float* logits,
                                        size_t vocab_size,
                                        float* out_max);
}
#endif

// ============================================================================
// Portable C++20 Scalar Reference Implementations
// ============================================================================

inline size_t minp_filter_f32_scalar(const float* logits,
                                     size_t vocab_size,
                                     float max_logit,
                                     float log_min_p,
                                     uint32_t* out_indices,
                                     float* out_values) noexcept {
  if (!logits || vocab_size == 0U || !out_indices || !out_values) {
    return 0U;
  }
  const float threshold = max_logit + log_min_p;
  size_t count = 0U;
  for (size_t i = 0U; i < vocab_size; ++i) {
    const float v = logits[i];
    if (v >= threshold) {
      out_indices[count] = static_cast<uint32_t>(i);
      out_values[count] = v;
      ++count;
    }
  }
  return count;
}

inline float logits_lse_f32_scalar(const float* logits,
                                   size_t vocab_size,
                                   float* out_max) noexcept {
  if (!logits || vocab_size == 0U) {
    if (out_max) {
      *out_max = -std::numeric_limits<float>::infinity();
    }
    return 0.0f;
  }
  float m = -std::numeric_limits<float>::infinity();
  for (size_t i = 0U; i < vocab_size; ++i) {
    if (std::isfinite(logits[i]) && logits[i] > m) {
      m = logits[i];
    }
  }
  if (!std::isfinite(m)) {
    if (out_max) *out_max = -std::numeric_limits<float>::infinity();
    return 0.0f;
  }
  if (out_max) {
    *out_max = m;
  }
  double sum_exp = 0.0;
  for (size_t i = 0U; i < vocab_size; ++i) {
    if (std::isfinite(logits[i])) {
      sum_exp += std::exp(static_cast<double>(logits[i] - m));
    }
  }
  return std::isfinite(sum_exp) ? static_cast<float>(sum_exp) : 0.0f;
}

}  // namespace strata::glimmer::x86_asm512_p17
