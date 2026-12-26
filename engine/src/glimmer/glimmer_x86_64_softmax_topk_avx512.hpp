#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

extern "C" {
void glimmer_asm_softmax_inplace_avx512(float* logits, size_t n);
void glimmer_asm_top1_top2_margin_avx512(const float* logits, size_t n,
                                         int32_t* out_idx1, float* out_val1,
                                         float* out_val2);
void glimmer_asm_bf16_to_f32_avx512(const uint16_t* src_bf16, float* dst_f32,
                                    size_t n);
void glimmer_asm_f32_to_bf16_avx512(const float* src_f32, uint16_t* dst_bf16,
                                    size_t n);
}

namespace strata::glimmer::x86_asm512_p13 {

inline void softmax_inplace_scalar_ref(float* logits, size_t n) {
  if (n == 0) {
    return;
  }
  float max_val = -std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < n; ++i) {
    if (std::isfinite(logits[i]) && logits[i] > max_val) {
      max_val = logits[i];
    }
  }
  if (!std::isfinite(max_val)) {
    const float unif = 1.0f / static_cast<float>(n);
    std::fill_n(logits, n, unif);
    return;
  }
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(logits[i])) {
      logits[i] = 0.0f;
      continue;
    }
    const float d = std::clamp(logits[i] - max_val, -86.0f, 0.0f);
    const float e = std::exp(d);
    logits[i] = std::isfinite(e) ? e : 0.0f;
    sum += static_cast<double>(logits[i]);
  }
  if (!(sum > 0.0) || !std::isfinite(sum)) {
    const float unif = 1.0f / static_cast<float>(n);
    std::fill_n(logits, n, unif);
    return;
  }
  const float inv_sum = static_cast<float>(1.0 / sum);
  for (size_t i = 0; i < n; ++i) {
    logits[i] *= inv_sum;
  }
}

inline void top1_top2_margin_scalar_ref(const float* logits, size_t n,
                                        int32_t* out_idx1, float* out_val1,
                                        float* out_val2) {
  if (n == 0) {
    if (out_idx1) *out_idx1 = -1;
    if (out_val1) *out_val1 = -std::numeric_limits<float>::infinity();
    if (out_val2) *out_val2 = -std::numeric_limits<float>::infinity();
    return;
  }
  float val1 = -std::numeric_limits<float>::infinity();
  float val2 = -std::numeric_limits<float>::infinity();
  int32_t idx1 = -1;
  for (size_t i = 0; i < n; ++i) {
    const float v = logits[i];
    if (v > val1) {
      val2 = val1;
      val1 = v;
      idx1 = static_cast<int32_t>(i);
    } else if (v > val2) {
      val2 = v;
    }
  }
  if (out_idx1) *out_idx1 = idx1;
  if (out_val1) *out_val1 = val1;
  if (out_val2) *out_val2 = val2;
}

inline void bf16_to_f32_scalar_ref(const uint16_t* src_bf16, float* dst_f32,
                                   size_t n) {
  for (size_t i = 0; i < n; ++i) {
    const uint32_t bits = static_cast<uint32_t>(src_bf16[i]) << 16;
    dst_f32[i] = std::bit_cast<float>(bits);
  }
}

inline void f32_to_bf16_scalar_ref(const float* src_f32, uint16_t* dst_bf16,
                                   size_t n) {
  for (size_t i = 0; i < n; ++i) {
    const uint32_t bits = std::bit_cast<uint32_t>(src_f32[i]);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
      const uint16_t upper = static_cast<uint16_t>(bits >> 16);
      dst_bf16[i] = ((bits & 0x007FFFFFu) != 0u) ? static_cast<uint16_t>(upper | 0x0040u) : upper;
      continue;
    }
    const uint32_t bias = 0x7FFFu + ((bits >> 16) & 1u);
    dst_bf16[i] = static_cast<uint16_t>((bits + bias) >> 16);
  }
}

inline void softmax_inplace(float* logits, size_t n) {
  glimmer_asm_softmax_inplace_avx512(logits, n);
}

inline void top1_top2_margin(const float* logits, size_t n, int32_t* out_idx1,
                             float* out_val1, float* out_val2) {
  glimmer_asm_top1_top2_margin_avx512(logits, n, out_idx1, out_val1, out_val2);
}

inline void bf16_to_f32(const uint16_t* src_bf16, float* dst_f32, size_t n) {
  glimmer_asm_bf16_to_f32_avx512(src_bf16, dst_f32, n);
}

inline void f32_to_bf16(const float* src_f32, uint16_t* dst_bf16, size_t n) {
  glimmer_asm_f32_to_bf16_avx512(src_f32, dst_bf16, n);
}

}  // namespace strata::glimmer::x86_asm512_p13
