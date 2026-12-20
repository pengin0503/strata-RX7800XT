#pragma once
// ============================================================================
// Meta Muse Glimmer 1.5 30B — x86-64 Hand-Written AVX2+F16C+FMA Q4_0 & FP16 Wrapper
//
// Namespace: strata::glimmer::x86_asm
//
// Wraps the GAS assembly routines in glimmer_x86_64_q4_f16_avx2.S:
//   - glimmer_asm_q4_0_q8_1_dot_avx2(w_q4_0, x_q8_1, n_blocks)
//   - glimmer_asm_f16_to_f32_avx2(src_f16, dst_f32, n)
//   - glimmer_asm_f32_to_f16_avx2(src_f32, dst_f16, n)
//
// Includes BlockQ4_0 layout definition, runtime CPUID/XGETBV check, and
// portable IEEE-754 bit-exact C++20 scalar fallbacks.
// ============================================================================

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "glimmer_q8_1_quant_fast.hpp"
#include "glimmer_x86_64_q8_dot_asm.hpp"

#if defined(__x86_64__) && !defined(_WIN32)
extern "C" {
float glimmer_asm_q4_0_q8_1_dot_avx2(const void* w_q4_0,
                                     const void* x_q8_1,
                                     size_t n_blocks);
void glimmer_asm_f16_to_f32_avx2(const uint16_t* src_f16,
                                 float* dst_f32,
                                 size_t n);
void glimmer_asm_f32_to_f16_avx2(const float* src_f32,
                                 uint16_t* dst_f16,
                                 size_t n);
}
#endif

namespace strata::glimmer::x86_asm {

// Exact 18-byte Q4_0 weight block layout (fp16 d + 16 packed nibble bytes).
// Low nibble of qs[j]  -> element j      (0..15), value = nibble - 8
// High nibble of qs[j] -> element j + 16 (16..31), value = nibble - 8
struct BlockQ4_0 {
  uint16_t d_fp16;
  uint8_t qs[16];
};
static_assert(sizeof(BlockQ4_0) == 18U, "BlockQ4_0 must be exactly 18 bytes");

inline constexpr size_t kQ4_0BlockBytes = 18U;

// ============================================================================
// Portable IEEE-754 Binary16 <-> Binary32 Scalar Helpers (Bit-Exact with F16C)
// ============================================================================
[[nodiscard]] inline float f16_bits_to_f32_ieee(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16U;
  const uint32_t exp = static_cast<uint32_t>((h >> 10U) & 0x1FU);
  const uint32_t mant = static_cast<uint32_t>(h & 0x03FFU);

  uint32_t f32_bits = 0U;
  if (exp == 0U) {
    if (mant == 0U) {
      // Preserve signed zero (+0.0f / -0.0f)
      f32_bits = sign;
    } else {
      // Subnormal binary16 -> normal binary32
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
    // Inf or NaN (vcvtph2ps sets quiet NaN bit 22 for NaN inputs)
    if (mant == 0U) {
      f32_bits = sign | 0x7F800000U;
    } else {
      f32_bits = sign | 0x7FC00000U | (mant << 13U);
    }
  } else {
    // Normal binary16 -> normal binary32
    f32_bits = sign | ((exp + 112U) << 23U) | (mant << 13U);
  }

  float out = 0.0f;
  std::memcpy(&out, &f32_bits, sizeof(out));
  return out;
}

[[nodiscard]] inline uint16_t f32_to_f16_bits_rne_ieee(float f) noexcept {
  uint32_t bits = 0U;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint16_t sign = static_cast<uint16_t>((bits >> 16U) & 0x8000U);
  const int32_t exp = static_cast<int32_t>((bits >> 23U) & 0xFFU);
  uint32_t mant = bits & 0x007FFFFFU;

  if (exp == 0xFF) {
    // Inf or NaN (vcvtps2ph produces quiet NaN with bit 9 set)
    if (mant == 0U) {
      return static_cast<uint16_t>(sign | 0x7C00U);
    }
    return static_cast<uint16_t>(sign | 0x7E00U | static_cast<uint16_t>(mant >> 13U));
  }

  const int32_t unb_exp = exp - 127;
  if (unb_exp > 15) {
    // Overflow in RNE -> +/-Inf
    return static_cast<uint16_t>(sign | 0x7C00U);
  }
  if (unb_exp < -25) {
    // Underflow to signed zero
    return sign;
  }
  if (unb_exp < -14) {
    // Subnormal binary16 path with RNE rounding
    mant |= 0x00800000U;
    const uint32_t shift = static_cast<uint32_t>(-14 - unb_exp + 13);
    const uint32_t rem_mask = (1U << shift) - 1U;
    const uint32_t half = 1U << (shift - 1U);
    const uint32_t rem = mant & rem_mask;
    uint32_t sub = mant >> shift;
    if (rem > half || (rem == half && (sub & 1U) != 0U)) {
      ++sub;
    }
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(sub));
  }

  // Normal binary16 path with RNE rounding
  const uint32_t rem = mant & 0x1FFFU;
  uint32_t hmant = mant >> 13U;
  if (rem > 0x1000U || (rem == 0x1000U && (hmant & 1U) != 0U)) {
    ++hmant;
  }
  int32_t hexp = unb_exp + 15;
  if (hmant >= 0x0400U) {
    hmant = 0U;
    ++hexp;
  }
  if (hexp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00U);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint16_t>(hexp) << 10U) |
                               static_cast<uint16_t>(hmant));
}

// ============================================================================
// Portable C++20 Scalar Reference Kernels
// ============================================================================
[[nodiscard]] inline float q4_0_q8_1_dot_scalar(const void* w_q4_0,
                                                const void* x_q8_1,
                                                size_t n_blocks) noexcept {
  if (n_blocks == 0U) {
    return 0.0f;
  }
  const auto* wp = static_cast<const uint8_t*>(w_q4_0);
  const auto* xp = static_cast<const uint8_t*>(x_q8_1);
  float acc = 0.0f;

  for (size_t b = 0U; b < n_blocks; ++b) {
    const uint8_t* wblk = wp + b * kQ4_0BlockBytes;
    const uint8_t* xblk = xp + b * kQ8_1BlockBytes;

    const float dw = f16_bits_to_f32_ieee(q8_fast::read_le_u16(wblk));
    const float dx = f16_bits_to_f32_ieee(q8_fast::read_le_u16(xblk));

    int8_t xqs[q8_fast::kBlockSize];
    std::memcpy(xqs, xblk + 4U, q8_fast::kBlockSize);

    int32_t sumi = 0;
    for (size_t j = 0U; j < 16U; ++j) {
      const uint8_t packed = wblk[2U + j];
      const int32_t w_lo = static_cast<int32_t>(packed & 0x0FU) - 8;
      const int32_t w_hi = static_cast<int32_t>(packed >> 4U) - 8;
      sumi += w_lo * static_cast<int32_t>(xqs[j]);
      sumi += w_hi * static_cast<int32_t>(xqs[j + 16U]);
    }
    acc += (dw * dx) * static_cast<float>(sumi);
  }
  return acc;
}

inline void f16_to_f32_scalar(const uint16_t* src_f16,
                              float* dst_f32,
                              size_t n) noexcept {
  for (size_t i = 0U; i < n; ++i) {
    dst_f32[i] = f16_bits_to_f32_ieee(src_f16[i]);
  }
}

inline void f32_to_f16_scalar(const float* src_f32,
                              uint16_t* dst_f16,
                              size_t n) noexcept {
  for (size_t i = 0U; i < n; ++i) {
    dst_f16[i] = f32_to_f16_bits_rne_ieee(src_f32[i]);
  }
}

// ============================================================================
// Runtime-Dispatched Public API (ASM fast path -> scalar fallback)
// ============================================================================
[[nodiscard]] inline float q4_0_q8_1_dot(const void* w_q4_0,
                                         const void* x_q8_1,
                                         size_t n_blocks) noexcept {
#if defined(__x86_64__) && !defined(_WIN32)
  if (has_avx2_fma_f16c()) {
    return glimmer_asm_q4_0_q8_1_dot_avx2(w_q4_0, x_q8_1, n_blocks);
  }
#endif
  return q4_0_q8_1_dot_scalar(w_q4_0, x_q8_1, n_blocks);
}

inline void f16_to_f32(const uint16_t* src_f16,
                       float* dst_f32,
                       size_t n) noexcept {
#if defined(__x86_64__) && !defined(_WIN32)
  if (has_avx2_fma_f16c()) {
    glimmer_asm_f16_to_f32_avx2(src_f16, dst_f32, n);
    return;
  }
#endif
  f16_to_f32_scalar(src_f16, dst_f32, n);
}

inline void f32_to_f16(const float* src_f32,
                       uint16_t* dst_f16,
                       size_t n) noexcept {
#if defined(__x86_64__) && !defined(_WIN32)
  if (has_avx2_fma_f16c()) {
    glimmer_asm_f32_to_f16_avx2(src_f32, dst_f16, n);
    return;
  }
#endif
  f32_to_f16_scalar(src_f32, dst_f16, n);
}

}  // namespace strata::glimmer::x86_asm
