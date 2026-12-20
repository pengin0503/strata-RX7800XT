#pragma once
// ============================================================================
// Phase 16: Model-Agnostic x86-64 AVX-512F + F16C FP16/BF16 Mixed-Precision
// Dot Products & FP16 Embedding Row Gather
// Namespace: strata::glimmer::x86_asm512_p16
// ============================================================================

#if __has_include("glimmer_phase8_fast_q8_1_quant.hpp")
#include "glimmer_phase8_fast_q8_1_quant.hpp"
#else
#include "glimmer_q8_1_quant_fast.hpp"
#endif
#include "glimmer_phase11_asm_dispatch.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::glimmer::x86_asm512_p16 {

#if defined(GLIMMER_HAVE_X86_64_ASM)
extern "C" {
float glimmer_asm_f16_f32_dot_avx512(const uint16_t* a_f16, const float* b_f32, size_t n);
float glimmer_asm_bf16_f32_dot_avx512(const uint16_t* a_bf16, const float* b_f32, size_t n);
void glimmer_asm_embed_gather_f16_to_f32_avx512(
    const uint16_t* table_f16, uint32_t token_id, float* out_f32, size_t hidden_dim);
}
#endif

// IEEE-754 binary16 -> binary32 exact conversion matching hardware vcvtph2ps.
[[nodiscard]] inline float f16_to_f32_exact(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16U;
  const uint32_t exp = static_cast<uint32_t>((h >> 10U) & 0x1FU);
  const uint32_t mant = static_cast<uint32_t>(h & 0x03FFU);

  uint32_t f32_bits = 0U;
  if (exp == 0U) {
    if (mant == 0U) {
      f32_bits = sign;  // Preserve +0.0 / -0.0
    } else {
      // Subnormal binary16 -> normalized binary32
      uint32_t m = mant;
      uint32_t e = 113U;
      while ((m & 0x0400U) == 0U) {
        m <<= 1U;
        --e;
      }
      m &= 0x03FFU;
      f32_bits = sign | (e << 23U) | (m << 13U);
    }
  } else if (exp == 0x1FU) {
    // Inf or NaN (preserve quiet bit & payload; vcvtph2ps sets quiet bit on SNaN)
    f32_bits = sign | 0x7F800000U | (mant << 13U);
    if (mant != 0U) {
      f32_bits |= 0x00400000U;
    }
  } else {
    f32_bits = sign | ((exp + 112U) << 23U) | (mant << 13U);
  }

  float out = 0.0f;
  std::memcpy(&out, &f32_bits, sizeof(out));
  return out;
}

// IEEE-754 bfloat16 -> binary32 exact conversion (shift left 16).
[[nodiscard]] inline float bf16_to_f32_exact(uint16_t b) noexcept {
  const uint32_t f32_bits = static_cast<uint32_t>(b) << 16U;
  float out = 0.0f;
  std::memcpy(&out, &f32_bits, sizeof(out));
  return out;
}

[[nodiscard]] inline bool avx512f_f16c_ready() noexcept {
  const auto caps = strata::glimmer::asm_dispatch::detect_cpu_isa();
  return caps.has_avx512f && caps.has_f16c;
}

// Portable C++20 scalar reference: FP16 x FP32 dot product.
[[nodiscard]] inline float f16_f32_dot_scalar(
    const uint16_t* a_f16, const float* b_f32, size_t n) noexcept {
  double acc = 0.0;
  for (size_t i = 0U; i < n; ++i) {
    acc += static_cast<double>(f16_to_f32_exact(a_f16[i])) * static_cast<double>(b_f32[i]);
  }
  return static_cast<float>(acc);
}

// Portable C++20 scalar reference: BF16 x FP32 dot product.
[[nodiscard]] inline float bf16_f32_dot_scalar(
    const uint16_t* a_bf16, const float* b_f32, size_t n) noexcept {
  double acc = 0.0;
  for (size_t i = 0U; i < n; ++i) {
    acc += static_cast<double>(bf16_to_f32_exact(a_bf16[i])) * static_cast<double>(b_f32[i]);
  }
  return static_cast<float>(acc);
}

// Portable C++20 scalar reference: FP16 embedding row gather -> FP32.
inline void embed_gather_f16_to_f32_scalar(
    const uint16_t* table_f16, uint32_t token_id,
    float* out_f32, size_t hidden_dim) noexcept {
  const uint16_t* row = table_f16 + static_cast<size_t>(token_id) * hidden_dim;
  for (size_t i = 0U; i < hidden_dim; ++i) {
    out_f32[i] = f16_to_f32_exact(row[i]);
  }
}

}  // namespace strata::glimmer::x86_asm512_p16
