#pragma once

#include "glimmer_phase11_asm_dispatch.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__x86_64__) && !defined(_WIN32)
extern "C" {
void glimmer_asm_layernorm_f32_avx512(
    const float* x,
    const float* weight,
    const float* bias,
    float* y,
    std::size_t n,
    float eps);

void glimmer_asm_gelu_tanh_f32_avx512(
    const float* x,
    float* y,
    std::size_t n);

void glimmer_asm_geglu_mul_f32_avx512(
    const float* gate,
    const float* up,
    float* out,
    std::size_t n);
}
#endif

namespace strata::glimmer::x86_asm512_p15 {

inline constexpr float kSqrt2OverPi = 0.7978845608028654f;
inline constexpr float kGeluTanhCoeff = 0.044715f;

inline void layernorm_f32_scalar(
    const float* x,
    const float* weight,
    const float* bias,
    float* y,
    std::size_t n,
    float eps) noexcept {
  if (n == 0) {
    return;
  }
  float sum = 0.0f;
  for (std::size_t i = 0; i < n; ++i) {
    sum += x[i];
  }
  const float mu = sum / static_cast<float>(n);

  float var_sum = 0.0f;
  for (std::size_t i = 0; i < n; ++i) {
    const float d = x[i] - mu;
    var_sum += d * d;
  }
  const float var = var_sum / static_cast<float>(n);
  const float inv_std = 1.0f / std::sqrt(var + eps);

  if (bias != nullptr) {
    for (std::size_t i = 0; i < n; ++i) {
      y[i] = (x[i] - mu) * inv_std * weight[i] + bias[i];
    }
  } else {
    for (std::size_t i = 0; i < n; ++i) {
      y[i] = (x[i] - mu) * inv_std * weight[i];
    }
  }
}

inline void gelu_tanh_f32_scalar(
    const float* x,
    float* y,
    std::size_t n) noexcept {
  for (std::size_t i = 0; i < n; ++i) {
    const float v = x[i];
    const float inner = kSqrt2OverPi * (v + kGeluTanhCoeff * v * v * v);
    y[i] = 0.5f * v * (1.0f + std::tanh(inner));
  }
}

inline void geglu_mul_f32_scalar(
    const float* gate,
    const float* up,
    float* out,
    std::size_t n) noexcept {
  for (std::size_t i = 0; i < n; ++i) {
    const float v = gate[i];
    const float inner = kSqrt2OverPi * (v + kGeluTanhCoeff * v * v * v);
    const float g = 0.5f * v * (1.0f + std::tanh(inner));
    out[i] = g * up[i];
  }
}

inline void layernorm_f32(
    const float* x,
    const float* weight,
    const float* bias,
    float* y,
    std::size_t n,
    float eps) noexcept {
#if defined(__x86_64__) && !defined(_WIN32) && defined(GLIMMER_HAVE_X86_64_ASM)
  static const bool kUseAvx512 =
      strata::glimmer::asm_dispatch::detect_cpu_isa().avx512_ready();
  if (kUseAvx512) {
    glimmer_asm_layernorm_f32_avx512(x, weight, bias, y, n, eps);
    return;
  }
#endif
  layernorm_f32_scalar(x, weight, bias, y, n, eps);
}

inline void gelu_tanh_f32(
    const float* x,
    float* y,
    std::size_t n) noexcept {
#if defined(__x86_64__) && !defined(_WIN32) && defined(GLIMMER_HAVE_X86_64_ASM)
  static const bool kUseAvx512 =
      strata::glimmer::asm_dispatch::detect_cpu_isa().avx512_ready();
  if (kUseAvx512) {
    glimmer_asm_gelu_tanh_f32_avx512(x, y, n);
    return;
  }
#endif
  gelu_tanh_f32_scalar(x, y, n);
}

inline void geglu_mul_f32(
    const float* gate,
    const float* up,
    float* out,
    std::size_t n) noexcept {
#if defined(__x86_64__) && !defined(_WIN32) && defined(GLIMMER_HAVE_X86_64_ASM)
  static const bool kUseAvx512 =
      strata::glimmer::asm_dispatch::detect_cpu_isa().avx512_ready();
  if (kUseAvx512) {
    glimmer_asm_geglu_mul_f32_avx512(gate, up, out, n);
    return;
  }
#endif
  geglu_mul_f32_scalar(gate, up, out, n);
}

}  // namespace strata::glimmer::x86_asm512_p15
