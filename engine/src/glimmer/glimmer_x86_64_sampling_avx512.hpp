#pragma once
// ============================================================================
// Model-agnostic x86-64 AVX-512F Sampling Kernels (Phase 15)
//
// Namespace: strata::glimmer::x86_asm512_p15
// Provides:
//   - extern "C" prototypes for AVX-512F GAS assembly hot-paths
//   - Portable C++20 scalar reference implementations
// ============================================================================

#include "glimmer_phase11_asm_dispatch.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::glimmer::x86_asm512_p15 {

#if defined(GLIMMER_HAVE_X86_64_ASM)
extern "C" {
void glimmer_asm_logits_temp_scale_avx512(float* logits, size_t vocab_size, float inv_temp);

size_t glimmer_asm_logits_threshold_filter_avx512(const float* logits,
                                                  size_t vocab_size,
                                                  float threshold,
                                                  uint32_t* out_indices,
                                                  float* out_values);

void glimmer_asm_apply_rep_penalty_avx512(float* logits,
                                          const uint32_t* token_ids,
                                          size_t n_tokens,
                                          float penalty,
                                          float inv_penalty);
}
#endif

// ============================================================================
// Portable C++20 Scalar Reference Implementations
// ============================================================================

inline void logits_temp_scale_scalar(float* logits,
                                     size_t vocab_size,
                                     float inv_temp) noexcept {
  for (size_t i = 0U; i < vocab_size; ++i) {
    logits[i] *= inv_temp;
  }
}

inline size_t logits_threshold_filter_scalar(const float* logits,
                                             size_t vocab_size,
                                             float threshold,
                                             uint32_t* out_indices,
                                             float* out_values) noexcept {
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

inline void apply_rep_penalty_scalar(float* logits,
                                     const uint32_t* token_ids,
                                     size_t n_tokens,
                                     float penalty,
                                     float inv_penalty) noexcept {
  for (size_t i = 0U; i < n_tokens; ++i) {
    const uint32_t tid = token_ids[i];
    const float v = logits[tid];
    logits[tid] = (v > 0.0f) ? (v * inv_penalty) : (v * penalty);
  }
}

}  // namespace strata::glimmer::x86_asm512_p15
