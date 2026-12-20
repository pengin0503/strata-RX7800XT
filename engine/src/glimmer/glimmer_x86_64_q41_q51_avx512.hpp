#pragma once
// ============================================================================
// Model-agnostic x86-64 AVX-512F+BW+VNNI+F16C wrapper header for GGML
// Q4_1 (20 B / 32 weights) and Q5_1 (24 B / 32 weights) dot products against
// Q8_1 (36 B / 32 weights) activations.
//
// Namespace: strata::glimmer::x86_asm512_p16
//
// Note: In /working_dir/c_dcaa0d4509f66290/repo/engine/src/glimmer, the Q8_1
// header is "glimmer_q8_1_quant_fast.hpp" (included directly and also
// transitively via "glimmer_phase11_asm_dispatch.hpp").
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "glimmer_q8_1_quant_fast.hpp"
#include "glimmer_phase11_asm_dispatch.hpp"

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#endif

#if defined(GLIMMER_HAVE_X86_64_ASM) && defined(__x86_64__) && !defined(_WIN32)
extern "C" {
float glimmer_asm_q4_1_q8_dot_avx512(const void* w_q4_1,
                                     const void* x_q8_1,
                                     size_t n_blocks);
float glimmer_asm_q5_1_q8_dot_avx512(const void* w_q5_1,
                                     const void* x_q8_1,
                                     size_t n_blocks);
}
#endif

namespace strata::glimmer::x86_asm512_p16 {

inline constexpr size_t kQ8BlockBytes = q8_fast::kBlockBytes;  // 36U

#pragma pack(push, 1)
// Exact GGML Q4_1 layout: 2 + 2 + 16 = 20 bytes per 32 weights.
struct BlockQ4_1 {
  uint16_t d_fp16;  // +0: block FP16 scale
  uint16_t m_fp16;  // +2: block FP16 min/offset
  uint8_t qs[16];   // +4: low nibbles = weights 0..15, high nibbles = weights 16..31
};

// Exact GGML Q5_1 layout: 2 + 2 + 4 + 16 = 24 bytes per 32 weights.
struct BlockQ5_1 {
  uint16_t d_fp16;  // +0: block FP16 scale
  uint16_t m_fp16;  // +2: block FP16 min/offset
  uint8_t qh[4];    // +4: 32 high bits (1 per weight)
  uint8_t qs[16];   // +8: low nibbles = weights 0..15, high nibbles = weights 16..31
};
#pragma pack(pop)

static_assert(sizeof(BlockQ4_1) == 20U, "BlockQ4_1 must be exactly 20 bytes");
static_assert(sizeof(BlockQ5_1) == 24U, "BlockQ5_1 must be exactly 24 bytes");

inline constexpr size_t kQ4_1BlockBytes = sizeof(BlockQ4_1);  // 20U
inline constexpr size_t kQ5_1BlockBytes = sizeof(BlockQ5_1);  // 24U

// ============================================================================
// Runtime ISA guard reusing asm_dispatch::detect_cpu_isa() + AVX-512BW check.
// ============================================================================
[[nodiscard]] inline bool avx512f_bw_vnni_f16c_ready() noexcept {
  const auto caps = asm_dispatch::detect_cpu_isa();
  if (!caps.has_avx512f || !caps.has_avx512_vnni || !caps.has_f16c || !caps.has_fma) {
    return false;
  }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  static const bool has_bw = []() noexcept -> bool {
    unsigned int eax = 0U, ebx = 0U, ecx = 0U, edx = 0U;
    if (__get_cpuid_count(7U, 0U, &eax, &ebx, &ecx, &edx) == 0) {
      return false;
    }
    return (ebx & (1U << 30U)) != 0U;  // AVX-512BW
  }();
  return has_bw;
#else
  return false;
#endif
}

// ============================================================================
// Portable C++20 Scalar Reference Implementations
// ============================================================================
[[nodiscard]] inline float q4_1_q8_dot_scalar(const void* w_q4_1,
                                              const void* x_q8_1,
                                              size_t n_blocks) noexcept {
  const auto* w_bytes = static_cast<const uint8_t*>(w_q4_1);
  const auto* x_bytes = static_cast<const uint8_t*>(x_q8_1);

  float total = 0.0f;
  for (size_t b = 0U; b < n_blocks; ++b) {
    const uint8_t* wb = w_bytes + b * kQ4_1BlockBytes;
    const uint8_t* xb = x_bytes + b * kQ8BlockBytes;

    const float d_w = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(wb));
    const float m_w = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(wb + 2U));
    const uint8_t* qs = wb + 4U;

    const float d_x = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(xb));
    const float s_x = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(xb + 2U));
    const auto* x_qs = reinterpret_cast<const int8_t*>(xb + 4U);

    int32_t sumi = 0;
    for (size_t j = 0U; j < 16U; ++j) {
      const int32_t q_lo = static_cast<int32_t>(qs[j] & 0x0FU);
      const int32_t q_hi = static_cast<int32_t>((qs[j] >> 4U) & 0x0FU);
      sumi += q_lo * static_cast<int32_t>(x_qs[j]);
      sumi += q_hi * static_cast<int32_t>(x_qs[j + 16U]);
    }
    total += d_w * d_x * static_cast<float>(sumi) + m_w * s_x;
  }
  return total;
}

[[nodiscard]] inline float q5_1_q8_dot_scalar(const void* w_q5_1,
                                              const void* x_q8_1,
                                              size_t n_blocks) noexcept {
  const auto* w_bytes = static_cast<const uint8_t*>(w_q5_1);
  const auto* x_bytes = static_cast<const uint8_t*>(x_q8_1);

  float total = 0.0f;
  for (size_t b = 0U; b < n_blocks; ++b) {
    const uint8_t* wb = w_bytes + b * kQ5_1BlockBytes;
    const uint8_t* xb = x_bytes + b * kQ8BlockBytes;

    const float d_w = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(wb));
    const float m_w = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(wb + 2U));
    uint32_t qh_u32 = 0U;
    std::memcpy(&qh_u32, wb + 4U, sizeof(qh_u32));
    const uint8_t* qs = wb + 8U;

    const float d_x = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(xb));
    const float s_x = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(xb + 2U));
    const auto* x_qs = reinterpret_cast<const int8_t*>(xb + 4U);

    int32_t sumi = 0;
    for (size_t j = 0U; j < 16U; ++j) {
      const uint32_t h_lo = ((qh_u32 >> j) & 1U) << 4U;
      const uint32_t h_hi = ((qh_u32 >> (j + 16U)) & 1U) << 4U;
      const int32_t q_lo = static_cast<int32_t>((qs[j] & 0x0FU) | h_lo);
      const int32_t q_hi = static_cast<int32_t>(((qs[j] >> 4U) & 0x0FU) | h_hi);
      sumi += q_lo * static_cast<int32_t>(x_qs[j]);
      sumi += q_hi * static_cast<int32_t>(x_qs[j + 16U]);
    }
    total += d_w * d_x * static_cast<float>(sumi) + m_w * s_x;
  }
  return total;
}

}  // namespace strata::glimmer::x86_asm512_p16
