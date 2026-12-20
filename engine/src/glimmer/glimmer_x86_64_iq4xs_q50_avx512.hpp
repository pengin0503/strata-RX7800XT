#pragma once
// ============================================================================
// Model-agnostic x86-64 AVX-512F+BW+VNNI+F16C wrapper header for GGML
// IQ4_XS (136 B / 256 weights) and Q5_0 (22 B / 32 weights) dot products.
//
// Namespace: strata::glimmer::x86_asm512_p15
//
// Note: In /working_dir/c_dcaa0d4509f66290/repo/engine/src/glimmer, the Q8_1
// header is "glimmer_q8_1_quant_fast.hpp" (included directly and also
// transitively via "glimmer_phase11_asm_dispatch.hpp").
// Does NOT define a duplicate has_avx512f_bw_vnni().
// ============================================================================

#include <array>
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
float glimmer_asm_iq4xs_q8_dot_avx512(const void* w_iq4xs,
                                      const void* x_q8_1,
                                      size_t n_superblocks);
float glimmer_asm_q5_0_q8_dot_avx512(const void* w_q5_0,
                                     const void* x_q8_1,
                                     size_t n_blocks);
}
#endif

namespace strata::glimmer::x86_asm512_p15 {

inline constexpr size_t kQ8BlockBytes = q8_fast::kBlockBytes;  // 36U
inline constexpr size_t kQ8BlocksPerSuperBlock = 8U;
inline constexpr size_t kQ8SuperBlockBytes =
    kQ8BlocksPerSuperBlock * kQ8BlockBytes;  // 288U

// Standard GGML 16-entry signed non-linear lookup table for IQ4_NL / IQ4_XS.
inline constexpr std::array<int8_t, 16> kValuesIq4Nl = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

#pragma pack(push, 1)
// Exact GGML IQ4_XS layout: 2 + 2 + 4 + 128 = 136 bytes per 256 weights.
struct BlockIQ4XS {
  uint16_t d_fp16;        // +0: superblock FP16 scale
  uint16_t scales_h;      // +2: 8 x 2-bit high scale bits
  uint8_t scales_l[4];    // +4: 8 x 4-bit low scale nibbles
  uint8_t qs[128];        // +8: 8 sub-blocks x 16 bytes (lo nibbles 0..15, hi nibbles 16..31)
};

// Exact GGML Q5_0 layout: 2 + 4 + 16 = 22 bytes per 32 weights.
struct BlockQ5_0 {
  uint16_t d_fp16;        // +0: block FP16 scale
  uint8_t qh[4];          // +2: 32 high bits (1 per weight)
  uint8_t qs[16];         // +6: 32 x 4-bit low nibbles
};
#pragma pack(pop)

static_assert(sizeof(BlockIQ4XS) == 136U, "BlockIQ4XS must be exactly 136 bytes");
static_assert(sizeof(BlockQ5_0) == 22U, "BlockQ5_0 must be exactly 22 bytes");

inline constexpr size_t kIQ4XSBlockBytes = sizeof(BlockIQ4XS);  // 136U
inline constexpr size_t kQ5_0BlockBytes = sizeof(BlockQ5_0);    // 22U

// ============================================================================
// Runtime ISA guard reusing asm_dispatch::detect_cpu_isa() + AVX-512BW check
// (no duplicate has_avx512f_bw_vnni()).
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
[[nodiscard]] inline float iq4xs_q8_dot_scalar(const void* w_iq4xs,
                                               const void* x_q8_1,
                                               size_t n_superblocks) noexcept {
  const auto* w_bytes = static_cast<const uint8_t*>(w_iq4xs);
  const auto* x_bytes = static_cast<const uint8_t*>(x_q8_1);

  float total = 0.0f;
  for (size_t sb = 0U; sb < n_superblocks; ++sb) {
    const uint8_t* wb = w_bytes + sb * kIQ4XSBlockBytes;
    const uint8_t* xb = x_bytes + sb * kQ8SuperBlockBytes;

    const float d_w = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(wb));
    const uint16_t scales_h = q8_fast::read_le_u16(wb + 2U);
    const uint8_t* scales_l = wb + 4U;
    const uint8_t* qs = wb + 8U;

    float sb_acc = 0.0f;
    for (size_t ib = 0U; ib < 8U; ++ib) {
      const uint32_t sl =
          (static_cast<uint32_t>(scales_l[ib / 2U]) >> (4U * (ib & 1U))) & 0x0FU;
      const uint32_t sh =
          ((static_cast<uint32_t>(scales_h) >> (2U * ib)) & 0x03U) << 4U;
      const int32_t ls = static_cast<int32_t>(sl | sh);
      const float dl_scale = static_cast<float>(ls - 32);

      const uint8_t* x_sub = xb + ib * kQ8BlockBytes;
      const float d_x = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(x_sub));
      const uint8_t* x_qs = x_sub + 4U;
      const uint8_t* q_sub = qs + ib * 16U;

      int32_t sumi = 0;
      for (size_t j = 0U; j < 16U; ++j) {
        const uint8_t byte = q_sub[j];
        const int32_t w_lo = static_cast<int32_t>(kValuesIq4Nl[byte & 0x0FU]);
        const int32_t w_hi = static_cast<int32_t>(kValuesIq4Nl[byte >> 4U]);
        const int32_t x_lo = static_cast<int32_t>(static_cast<int8_t>(x_qs[j]));
        const int32_t x_hi = static_cast<int32_t>(static_cast<int8_t>(x_qs[j + 16U]));
        sumi += w_lo * x_lo + w_hi * x_hi;
      }

      sb_acc += (dl_scale * d_x) * static_cast<float>(sumi);
    }

    total += d_w * sb_acc;
  }

  return total;
}

[[nodiscard]] inline float q5_0_q8_dot_scalar(const void* w_q5_0,
                                              const void* x_q8_1,
                                              size_t n_blocks) noexcept {
  const auto* w_bytes = static_cast<const uint8_t*>(w_q5_0);
  const auto* x_bytes = static_cast<const uint8_t*>(x_q8_1);

  float total = 0.0f;
  for (size_t b = 0U; b < n_blocks; ++b) {
    const uint8_t* wb = w_bytes + b * kQ5_0BlockBytes;
    const uint8_t* xb = x_bytes + b * kQ8BlockBytes;

    const float d_w = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(wb));
    uint32_t qh_u32 = 0U;
    std::memcpy(&qh_u32, wb + 2U, sizeof(qh_u32));
    const uint8_t* qs = wb + 6U;

    const float d_x = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(xb));
    const uint8_t* x_qs = xb + 4U;

    int32_t sumi = 0;
    for (size_t j = 0U; j < 16U; ++j) {
      const uint32_t xh_0 = ((qh_u32 >> j) & 1U) << 4U;
      const uint32_t xh_1 = ((qh_u32 >> (j + 16U)) & 1U) << 4U;
      const int32_t w_lo = static_cast<int32_t>((qs[j] & 0x0FU) | xh_0) - 16;
      const int32_t w_hi = static_cast<int32_t>((qs[j] >> 4U) | xh_1) - 16;
      const int32_t x_lo = static_cast<int32_t>(static_cast<int8_t>(x_qs[j]));
      const int32_t x_hi = static_cast<int32_t>(static_cast<int8_t>(x_qs[j + 16U]));
      sumi += w_lo * x_lo + w_hi * x_hi;
    }

    total += (d_w * d_x) * static_cast<float>(sumi);
  }

  return total;
}

// ============================================================================
// Runtime-Dispatched Wrappers
// ============================================================================
[[nodiscard]] inline float iq4xs_q8_dot(const void* w_iq4xs,
                                        const void* x_q8_1,
                                        size_t n_superblocks) noexcept {
#if defined(GLIMMER_HAVE_X86_64_ASM) && defined(__x86_64__) && !defined(_WIN32)
  if (avx512f_bw_vnni_f16c_ready()) {
    return glimmer_asm_iq4xs_q8_dot_avx512(w_iq4xs, x_q8_1, n_superblocks);
  }
#endif
  return iq4xs_q8_dot_scalar(w_iq4xs, x_q8_1, n_superblocks);
}

[[nodiscard]] inline float q5_0_q8_dot(const void* w_q5_0,
                                       const void* x_q8_1,
                                       size_t n_blocks) noexcept {
#if defined(GLIMMER_HAVE_X86_64_ASM) && defined(__x86_64__) && !defined(_WIN32)
  if (avx512f_bw_vnni_f16c_ready()) {
    return glimmer_asm_q5_0_q8_dot_avx512(w_q5_0, x_q8_1, n_blocks);
  }
#endif
  return q5_0_q8_dot_scalar(w_q5_0, x_q8_1, n_blocks);
}

}  // namespace strata::glimmer::x86_asm512_p15
