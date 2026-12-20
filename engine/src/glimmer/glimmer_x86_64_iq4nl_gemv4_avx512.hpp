#pragma once
// ============================================================================
// Meta Muse Glimmer 1.5 30B — Phase 17 x86-64 AVX-512F/BW/VNNI Kernels
//
// Namespace: strata::glimmer::x86_asm512_p17
// Provides:
//   - Packed BlockIQ4NL (18 bytes / 32 weights) & BlockQ4K_P17 (144 bytes / 256 weights)
//   - extern "C" System V AMD64 AVX-512 assembly entry points
//   - Portable C++20 scalar reference implementations:
//       * iq4nl_q8_dot_scalar
//       * q4k_gemv_4row_scalar
// ============================================================================

#include "glimmer_q8_1_quant_fast.hpp"
#include "glimmer_phase11_asm_dispatch.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::glimmer::x86_asm512_p17 {

inline constexpr size_t kP17Iq4BlockElems = 32U;
inline constexpr size_t kP17Iq4BlockBytes = 18U;   // fp16 d (2) + uint8_t qs[16]
inline constexpr size_t kP17Iq4Q8Bytes = 36U;     // fp16 d (2) + fp16 s (2) + int8_t qs[32]
inline constexpr size_t kP17Q4kSuperElems = 256U;
inline constexpr size_t kP17Q4kSuperBytes = 144U;  // fp16 d (2) + fp16 dmin (2) + scales[12] + qs[128]
inline constexpr size_t kP17Q4kSubBlocks = 8U;

inline constexpr int8_t kIq4nlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

#pragma pack(push, 1)
struct BlockIQ4NL {
  uint16_t d_fp16;
  uint8_t qs[16];
};

struct BlockQ4K_P17 {
  uint16_t d_fp16;
  uint16_t dmin_fp16;
  uint8_t scales[12];
  uint8_t qs[128];
};
#pragma pack(pop)

static_assert(sizeof(BlockIQ4NL) == 18U, "BlockIQ4NL must be exactly 18 bytes");
static_assert(sizeof(BlockQ4K_P17) == 144U, "BlockQ4K_P17 must be exactly 144 bytes");

#if defined(GLIMMER_HAVE_X86_64_ASM) && defined(__x86_64__) && !defined(_WIN32)
extern "C" {
float glimmer_asm_iq4nl_q8_dot_avx512(const void* w_iq4nl,
                                      const void* x_q8_1,
                                      size_t n_blocks);

void glimmer_asm_q4k_gemv_4row_avx512(const void* w_q4k_4rows,
                                      const void* x_q8_1,
                                      float* y_out4,
                                      size_t n_superblocks,
                                      size_t row_stride_bytes);
}
#endif

// Portable C++20 scalar reference for IQ4_NL x Q8_1 dot product.
inline float iq4nl_q8_dot_scalar(const void* w_iq4nl,
                                 const void* x_q8_1,
                                 size_t n_blocks) noexcept {
  const auto* w_bytes = static_cast<const uint8_t*>(w_iq4nl);
  const auto* x_bytes = static_cast<const uint8_t*>(x_q8_1);
  double acc = 0.0;

  for (size_t b = 0U; b < n_blocks; ++b) {
    const uint8_t* wb = w_bytes + b * kP17Iq4BlockBytes;
    const uint8_t* xb = x_bytes + b * kP17Iq4Q8Bytes;

    const float dw = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(wb));
    const float dx = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(xb));

    int32_t sumi = 0;
    for (size_t j = 0U; j < 16U; ++j) {
      const uint8_t packed = wb[2U + j];
      const int32_t w_lo = static_cast<int32_t>(kIq4nlValues[packed & 0x0FU]);
      const int32_t w_hi = static_cast<int32_t>(kIq4nlValues[packed >> 4U]);
      const int32_t x_lo = static_cast<int32_t>(static_cast<int8_t>(xb[4U + j]));
      const int32_t x_hi = static_cast<int32_t>(static_cast<int8_t>(xb[4U + 16U + j]));
      sumi += w_lo * x_lo + w_hi * x_hi;
    }

    acc += static_cast<double>(dw) * static_cast<double>(dx) * static_cast<double>(sumi);
  }

  return static_cast<float>(acc);
}

namespace detail {
inline void get_scale_min_k4_p17(size_t j,
                                 const uint8_t* q,
                                 uint8_t& sc,
                                 uint8_t& m) noexcept {
  if (j < 4U) {
    sc = static_cast<uint8_t>(q[j] & 63U);
    m = static_cast<uint8_t>(q[j + 4U] & 63U);
  } else {
    sc = static_cast<uint8_t>((q[j + 4U] & 0x0FU) | ((q[j - 4U] >> 6U) << 4U));
    m = static_cast<uint8_t>((q[j + 4U] >> 4U) | ((q[j] >> 6U) << 4U));
  }
}
}  // namespace detail

// Portable C++20 scalar reference for 4-row Q4_K x Q8_1 GEMV.
inline void q4k_gemv_4row_scalar(const void* w_q4k_4rows,
                                 const void* x_q8_1,
                                 float* y_out4,
                                 size_t n_superblocks,
                                 size_t row_stride_bytes) noexcept {
  const auto* w_base = static_cast<const uint8_t*>(w_q4k_4rows);
  const auto* x_base = static_cast<const uint8_t*>(x_q8_1);

  double acc[4] = {0.0, 0.0, 0.0, 0.0};

  for (size_t s = 0U; s < n_superblocks; ++s) {
    const uint8_t* x_sb = x_base + s * kP17Q4kSubBlocks * kP17Iq4Q8Bytes;

    // Preload Q8_1 scales and exact integer sums for this superblock.
    float dx[kP17Q4kSubBlocks];
    int32_t sum_qx[kP17Q4kSubBlocks];
    for (size_t j = 0U; j < kP17Q4kSubBlocks; ++j) {
      const uint8_t* xb = x_sb + j * kP17Iq4Q8Bytes;
      dx[j] = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(xb));
      int32_t sx = 0;
      for (size_t l = 0U; l < 32U; ++l) {
        sx += static_cast<int32_t>(static_cast<int8_t>(xb[4U + l]));
      }
      sum_qx[j] = sx;
    }

    for (size_t r = 0U; r < 4U; ++r) {
      const uint8_t* wb = w_base + r * row_stride_bytes + s * kP17Q4kSuperBytes;
      const float d = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(wb));
      const float dmin = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(wb + 2U));
      const uint8_t* scales = wb + 4U;
      const uint8_t* qs = wb + 16U;

      double sum_pos = 0.0;
      double sum_neg = 0.0;

      for (size_t k = 0U; k < 4U; ++k) {
        const size_t j0 = 2U * k;
        const size_t j1 = 2U * k + 1U;
        uint8_t sc0 = 0U, m0 = 0U;
        uint8_t sc1 = 0U, m1 = 0U;
        detail::get_scale_min_k4_p17(j0, scales, sc0, m0);
        detail::get_scale_min_k4_p17(j1, scales, sc1, m1);

        const uint8_t* q_grp = qs + k * 32U;
        const uint8_t* x0 = x_sb + j0 * kP17Iq4Q8Bytes + 4U;
        const uint8_t* x1 = x_sb + j1 * kP17Iq4Q8Bytes + 4U;

        int32_t dot0 = 0;
        int32_t dot1 = 0;
        for (size_t l = 0U; l < 32U; ++l) {
          const uint8_t qb = q_grp[l];
          dot0 += static_cast<int32_t>(qb & 0x0FU) * static_cast<int32_t>(static_cast<int8_t>(x0[l]));
          dot1 += static_cast<int32_t>(qb >> 4U) * static_cast<int32_t>(static_cast<int8_t>(x1[l]));
        }

        sum_pos += static_cast<double>(sc0) * static_cast<double>(dx[j0]) * static_cast<double>(dot0);
        sum_pos += static_cast<double>(sc1) * static_cast<double>(dx[j1]) * static_cast<double>(dot1);
        sum_neg += static_cast<double>(m0) * static_cast<double>(dx[j0]) * static_cast<double>(sum_qx[j0]);
        sum_neg += static_cast<double>(m1) * static_cast<double>(dx[j1]) * static_cast<double>(sum_qx[j1]);
      }

      acc[r] += static_cast<double>(d) * sum_pos - static_cast<double>(dmin) * sum_neg;
    }
  }

  for (size_t r = 0U; r < 4U; ++r) {
    y_out4[r] = static_cast<float>(acc[r]);
  }
}

}  // namespace strata::glimmer::x86_asm512_p17
