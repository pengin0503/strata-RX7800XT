#pragma once
// ============================================================================
// Model-Agnostic Generic AVX-512 ASM Kernel Table & Phase 16 Master Dispatcher
//
// Namespace: strata::glimmer::asm_dispatch_p16
//
// IMPORTANT — Model-Agnostic Design:
//   Every kernel declared and implemented in this header is strictly
//   MODEL-AGNOSTIC: it accepts arbitrary dimensions, strides, sequence lengths,
//   and block/superblock counts with zero hardcoded model geometry. Kernels are
//   directly reusable across Llama, Qwen, Gemma, Mistral, and Muse Glimmer.
//
// Reuses:
//   - glimmer_phase11_asm_dispatch.hpp (CpuIsaCapabilities, detect_cpu_isa())
//   - glimmer_phase12_avx512_dispatch.hpp (SimdTier, resolve_simd_tier())
//
// Provides:
//   - Exact ABI-compatible struct layouts:
//       * BlockQ4_1   (20 B)
//       * BlockQ5_1   (24 B)
//       * BlockQ8_1   (36 B)
//       * BlockIQ2XXS (66 B)
//   - extern "C" hooks (guarded by GLIMMER_HAVE_X86_64_ASM) for all 9
//     Phase 16 model-agnostic AVX-512 assembly kernels:
//       1. glimmer_asm_q4_1_q8_dot_avx512
//       2. glimmer_asm_q5_1_q8_dot_avx512
//       3. glimmer_asm_f16_f32_dot_avx512
//       4. glimmer_asm_bf16_f32_dot_avx512
//       5. glimmer_asm_embed_gather_f16_to_f32_avx512
//       6. glimmer_asm_causal_mask_softmax_f32_avx512
//       7. glimmer_asm_axpy_f32_avx512
//       8. glimmer_asm_elemwise_mul_add_f32_avx512
//       9. glimmer_asm_iq2xxs_q8_dot_avx512
//   - Complete portable C++20 scalar fallback implementations for all 9 kernels
//   - Phase16GenericKernelRegistry
//   - make_scalar_registry_p16() / make_dispatch_registry_p16(bool allow_asm = true)
//   - run_phase16_asm_benchmark(const Phase16GenericKernelRegistry&, uint32_t iterations = 200U)
//   - format_phase16_asm_report(const Phase16BenchReport&)
//
// Warning-clean under:
//   g++ -std=c++20 -O2 -Wall -Wextra -Wconversion -Werror
// ============================================================================

#include "glimmer_phase11_asm_dispatch.hpp"
#include "glimmer_phase12_avx512_dispatch.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace strata::glimmer::asm_dispatch_p16 {

using asm_dispatch::CpuIsaCapabilities;
using asm_dispatch::detect_cpu_isa;
using asm_dispatch512::SimdTier;
using asm_dispatch512::resolve_simd_tier;

// Generic block layout constants (model-agnostic GGML formats).
inline constexpr size_t kSuperBlockElems = 256U;
inline constexpr size_t kQ8_1BlockElems = 32U;
inline constexpr size_t kQ8_1BlockBytes = 36U;      // fp16 d (2) + fp16 s (2) + int8_t qs[32]
inline constexpr size_t kQ8_1PerSuperBlock = 8U;

inline constexpr size_t kQ4_1BlockElems = 32U;
inline constexpr size_t kQ4_1BlockBytes = 20U;      // fp16 d (2) + fp16 m (2) + uint8_t qs[16]
inline constexpr size_t kQ5_1BlockElems = 32U;
inline constexpr size_t kQ5_1BlockBytes = 24U;      // fp16 d (2) + fp16 m (2) + uint8_t qh[4] + uint8_t qs[16]
inline constexpr size_t kIQ2XXSBlockBytes = 66U;    // fp16 d (2) + uint16_t qs[32]
inline constexpr size_t kIQ2XXSGridLutBytes = 2048U; // 256 * 8 bytes

inline constexpr size_t kKernelCount = 9U;

// Exact packed ABI structs matching the 4 Phase 16 .S files bit-for-bit.
struct BlockQ4_1 {
  uint16_t d_fp16;
  uint16_t m_fp16;
  uint8_t qs[16];
};
static_assert(sizeof(BlockQ4_1) == kQ4_1BlockBytes, "BlockQ4_1 must be 20 bytes");
static_assert(offsetof(BlockQ4_1, d_fp16) == 0U);
static_assert(offsetof(BlockQ4_1, m_fp16) == 2U);
static_assert(offsetof(BlockQ4_1, qs) == 4U);

struct BlockQ5_1 {
  uint16_t d_fp16;
  uint16_t m_fp16;
  uint8_t qh[4];
  uint8_t qs[16];
};
static_assert(sizeof(BlockQ5_1) == kQ5_1BlockBytes, "BlockQ5_1 must be 24 bytes");
static_assert(offsetof(BlockQ5_1, d_fp16) == 0U);
static_assert(offsetof(BlockQ5_1, m_fp16) == 2U);
static_assert(offsetof(BlockQ5_1, qh) == 4U);
static_assert(offsetof(BlockQ5_1, qs) == 8U);

struct BlockQ8_1 {
  uint16_t d_fp16;
  uint16_t s_fp16;
  int8_t qs[32];
};
static_assert(sizeof(BlockQ8_1) == kQ8_1BlockBytes, "BlockQ8_1 must be 36 bytes");
static_assert(offsetof(BlockQ8_1, d_fp16) == 0U);
static_assert(offsetof(BlockQ8_1, s_fp16) == 2U);
static_assert(offsetof(BlockQ8_1, qs) == 4U);

struct BlockIQ2XXS {
  uint16_t d_fp16;
  uint16_t qs[32];
};
static_assert(sizeof(BlockIQ2XXS) == kIQ2XXSBlockBytes, "BlockIQ2XXS must be 66 bytes");
static_assert(offsetof(BlockIQ2XXS, d_fp16) == 0U);
static_assert(offsetof(BlockIQ2XXS, qs) == 2U);

// ============================================================================
// 1. Optional extern "C" Phase 16 Model-Agnostic AVX-512 Assembly Entry Points
// ============================================================================
#if defined(GLIMMER_HAVE_X86_64_ASM)
extern "C" {
float glimmer_asm_q4_1_q8_dot_avx512(const void* w_q4_1,
                                     const void* x_q8_1,
                                     size_t n_blocks);
float glimmer_asm_q5_1_q8_dot_avx512(const void* w_q5_1,
                                     const void* x_q8_1,
                                     size_t n_blocks);
float glimmer_asm_f16_f32_dot_avx512(const uint16_t* a_f16,
                                     const float* b_f32,
                                     size_t n);
float glimmer_asm_bf16_f32_dot_avx512(const uint16_t* a_bf16,
                                      const float* b_f32,
                                      size_t n);
void glimmer_asm_embed_gather_f16_to_f32_avx512(const uint16_t* table_f16,
                                                uint32_t token_id,
                                                float* out_f32,
                                                size_t hidden_dim);
void glimmer_asm_causal_mask_softmax_f32_avx512(float* scores,
                                                size_t seq_len,
                                                size_t valid_len,
                                                float scale);
void glimmer_asm_axpy_f32_avx512(float* y,
                                 const float* x,
                                 float alpha,
                                 size_t n);
void glimmer_asm_elemwise_mul_add_f32_avx512(const float* a,
                                             const float* b,
                                             const float* c,
                                             float* out,
                                             size_t n);
float glimmer_asm_iq2xxs_q8_dot_avx512(const void* w_iq2xxs,
                                       const void* x_q8_1,
                                       const uint8_t* grid_lut_256x8,
                                       size_t n_superblocks);
}  // extern "C"
#endif

// ============================================================================
// 2. Helper Utilities
// ============================================================================
namespace detail {

inline volatile double g_bench_p16_sink = 0.0;

[[nodiscard]] inline uint16_t read_u16_le(const uint8_t* p) noexcept {
  uint16_t v = 0U;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

[[nodiscard]] inline uint32_t read_u32_le(const uint8_t* p) noexcept {
  uint32_t v = 0U;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

[[nodiscard]] inline float bf16_to_fp32_safe(uint16_t h) noexcept {
  const uint32_t bits = static_cast<uint32_t>(h) << 16U;
  float v = 0.0f;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

[[nodiscard]] inline uint16_t fp32_to_bf16_rne(float x) noexcept {
  uint32_t bits = 0U;
  std::memcpy(&bits, &x, sizeof(bits));
  if ((bits & 0x7F800000U) == 0x7F800000U) {
    const uint16_t upper = static_cast<uint16_t>(bits >> 16U);
    return ((bits & 0x007FFFFFU) != 0U) ? static_cast<uint16_t>(upper | 0x0040U) : upper;
  }
  const uint32_t rounding_bias = 0x7FFFU + ((bits >> 16U) & 1U);
  return static_cast<uint16_t>((bits + rounding_bias) >> 16U);
}

// Parity-encoded 7-bit -> 8-bit sign byte matching GGML ksigns_iq2xs.
[[nodiscard]] constexpr uint8_t iq2xxs_sign_byte(uint32_t idx7) noexcept {
  const uint8_t low7 = static_cast<uint8_t>(idx7 & 0x7FU);
  const int ones = std::popcount(low7);
  return ((ones & 1) != 0) ? static_cast<uint8_t>(low7 | 0x80U) : low7;
}

inline double elapsed_us_per_iter(
    std::chrono::steady_clock::time_point t0,
    std::chrono::steady_clock::time_point t1,
    uint32_t iterations) noexcept {
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
  const double us = static_cast<double>(ns) / 1000.0;
  const double denom = static_cast<double>(std::max<uint32_t>(1U, iterations));
  return std::max(1e-6, us / denom);
}

inline float max_abs_diff_f32(const float* a, const float* b, size_t n) noexcept {
  float m = 0.0f;
  for (size_t i = 0U; i < n; ++i) {
    const float d = std::fabs(a[i] - b[i]);
    if (d > m) {
      m = d;
    }
  }
  return m;
}

}  // namespace detail

// ============================================================================
// 3. Portable C++20 Scalar Reference Implementations (All 9 Phase 16 Kernels)
// ============================================================================

inline float scalar_q4_1_q8_dot(const void* w_q4_1,
                                const void* x_q8_1,
                                size_t n_blocks) noexcept {
  if (w_q4_1 == nullptr || x_q8_1 == nullptr || n_blocks == 0U) {
    return 0.0f;
  }
  const auto* w_bytes = static_cast<const uint8_t*>(w_q4_1);
  const auto* x_bytes = static_cast<const uint8_t*>(x_q8_1);

  float acc = 0.0f;
  for (size_t b = 0U; b < n_blocks; ++b) {
    const uint8_t* wb = w_bytes + b * kQ4_1BlockBytes;
    const uint8_t* xb = x_bytes + b * kQ8_1BlockBytes;

    const float d0 = q8_fast::fp16_to_fp32_safe(detail::read_u16_le(wb));
    const float m0 = q8_fast::fp16_to_fp32_safe(detail::read_u16_le(wb + 2U));
    const uint8_t* qs = wb + 4U;

    const float d1 = q8_fast::fp16_to_fp32_safe(detail::read_u16_le(xb));
    const float s1 = q8_fast::fp16_to_fp32_safe(detail::read_u16_le(xb + 2U));
    const auto* xq = reinterpret_cast<const int8_t*>(xb + 4U);

    int32_t sumi = 0;
    for (size_t j = 0U; j < 16U; ++j) {
      const int32_t q0 = static_cast<int32_t>(qs[j] & 0x0FU);
      const int32_t q1 = static_cast<int32_t>(qs[j] >> 4U);
      sumi += q0 * static_cast<int32_t>(xq[j]);
      sumi += q1 * static_cast<int32_t>(xq[j + 16U]);
    }
    acc += d0 * d1 * static_cast<float>(sumi) + m0 * s1;
  }
  return acc;
}

inline float scalar_q5_1_q8_dot(const void* w_q5_1,
                                const void* x_q8_1,
                                size_t n_blocks) noexcept {
  if (w_q5_1 == nullptr || x_q8_1 == nullptr || n_blocks == 0U) {
    return 0.0f;
  }
  const auto* w_bytes = static_cast<const uint8_t*>(w_q5_1);
  const auto* x_bytes = static_cast<const uint8_t*>(x_q8_1);

  float acc = 0.0f;
  for (size_t b = 0U; b < n_blocks; ++b) {
    const uint8_t* wb = w_bytes + b * kQ5_1BlockBytes;
    const uint8_t* xb = x_bytes + b * kQ8_1BlockBytes;

    const float d0 = q8_fast::fp16_to_fp32_safe(detail::read_u16_le(wb));
    const float m0 = q8_fast::fp16_to_fp32_safe(detail::read_u16_le(wb + 2U));
    const uint32_t qh = detail::read_u32_le(wb + 4U);
    const uint8_t* qs = wb + 8U;

    const float d1 = q8_fast::fp16_to_fp32_safe(detail::read_u16_le(xb));
    const float s1 = q8_fast::fp16_to_fp32_safe(detail::read_u16_le(xb + 2U));
    const auto* xq = reinterpret_cast<const int8_t*>(xb + 4U);

    int32_t sumi = 0;
    for (size_t j = 0U; j < 16U; ++j) {
      const uint32_t xh_0 = ((qh >> j) & 1U) << 4U;
      const uint32_t xh_1 = ((qh >> (j + 16U)) & 1U) << 4U;
      const int32_t q0 = static_cast<int32_t>((static_cast<uint32_t>(qs[j]) & 0x0FU) | xh_0);
      const int32_t q1 = static_cast<int32_t>((static_cast<uint32_t>(qs[j]) >> 4U) | xh_1);
      sumi += q0 * static_cast<int32_t>(xq[j]);
      sumi += q1 * static_cast<int32_t>(xq[j + 16U]);
    }
    acc += d0 * d1 * static_cast<float>(sumi) + m0 * s1;
  }
  return acc;
}

inline float scalar_f16_f32_dot(const uint16_t* a_f16,
                                const float* b_f32,
                                size_t n) noexcept {
  if (a_f16 == nullptr || b_f32 == nullptr || n == 0U) {
    return 0.0f;
  }
  float acc = 0.0f;
  for (size_t i = 0U; i < n; ++i) {
    acc += q8_fast::fp16_to_fp32_safe(a_f16[i]) * b_f32[i];
  }
  return acc;
}

inline float scalar_bf16_f32_dot(const uint16_t* a_bf16,
                                 const float* b_f32,
                                 size_t n) noexcept {
  if (a_bf16 == nullptr || b_f32 == nullptr || n == 0U) {
    return 0.0f;
  }
  float acc = 0.0f;
  for (size_t i = 0U; i < n; ++i) {
    acc += detail::bf16_to_fp32_safe(a_bf16[i]) * b_f32[i];
  }
  return acc;
}

inline void scalar_embed_gather_f16_to_f32(const uint16_t* table_f16,
                                           uint32_t token_id,
                                           float* out_f32,
                                           size_t hidden_dim) noexcept {
  if (table_f16 == nullptr || out_f32 == nullptr || hidden_dim == 0U) {
    return;
  }
  const uint16_t* row = table_f16 + static_cast<size_t>(token_id) * hidden_dim;
  for (size_t i = 0U; i < hidden_dim; ++i) {
    out_f32[i] = q8_fast::fp16_to_fp32_safe(row[i]);
  }
}

inline void scalar_causal_mask_softmax_f32(float* scores,
                                           size_t seq_len,
                                           size_t valid_len,
                                           float scale) noexcept {
  if (scores == nullptr || seq_len == 0U) {
    return;
  }
  const size_t valid = std::min(valid_len, seq_len);
  if (valid == 0U) {
    std::fill_n(scores, seq_len, 0.0f);
    return;
  }

  float max_val = -std::numeric_limits<float>::infinity();
  for (size_t i = 0U; i < valid; ++i) {
    const float v = scores[i] * scale;
    scores[i] = v;
    if (std::isfinite(v) && v > max_val) {
      max_val = v;
    }
  }
  if (!std::isfinite(max_val)) {
    std::fill_n(scores, seq_len, 0.0f);
    return;
  }

  float sum = 0.0f;
  for (size_t i = 0U; i < valid; ++i) {
    const float e = std::isfinite(scores[i]) ? std::exp(scores[i] - max_val) : 0.0f;
    scores[i] = std::isfinite(e) ? e : 0.0f;
    sum += scores[i];
  }

  const float inv_sum = (sum > 0.0f && std::isfinite(sum)) ? (1.0f / sum) : 0.0f;
  for (size_t i = 0U; i < valid; ++i) {
    scores[i] *= inv_sum;
  }
  for (size_t i = valid; i < seq_len; ++i) {
    scores[i] = 0.0f;
  }
}

inline void scalar_axpy_f32(float* y,
                            const float* x,
                            float alpha,
                            size_t n) noexcept {
  if (y == nullptr || x == nullptr || n == 0U) {
    return;
  }
  for (size_t i = 0U; i < n; ++i) {
    y[i] += alpha * x[i];
  }
}

inline void scalar_elemwise_mul_add_f32(const float* a,
                                        const float* b,
                                        const float* c,
                                        float* out,
                                        size_t n) noexcept {
  if (a == nullptr || b == nullptr || c == nullptr || out == nullptr || n == 0U) {
    return;
  }
  for (size_t i = 0U; i < n; ++i) {
    out[i] = a[i] * b[i] + c[i];
  }
}

inline float scalar_iq2xxs_q8_dot(const void* w_iq2xxs,
                                  const void* x_q8_1,
                                  const uint8_t* grid_lut_256x8,
                                  size_t n_superblocks) noexcept {
  if (w_iq2xxs == nullptr || x_q8_1 == nullptr || grid_lut_256x8 == nullptr ||
      n_superblocks == 0U) {
    return 0.0f;
  }
  const auto* w_bytes = static_cast<const uint8_t*>(w_iq2xxs);
  const auto* x_bytes = static_cast<const uint8_t*>(x_q8_1);

  float acc = 0.0f;
  for (size_t sb = 0U; sb < n_superblocks; ++sb) {
    const uint8_t* blk = w_bytes + sb * kIQ2XXSBlockBytes;
    const float d = q8_fast::fp16_to_fp32_safe(detail::read_u16_le(blk));
    const uint8_t* qs = blk + 2U;
    const uint8_t* x_sb = x_bytes + sb * kQ8_1PerSuperBlock * kQ8_1BlockBytes;

    float sb_acc = 0.0f;
    for (size_t ib = 0U; ib < kQ8_1PerSuperBlock; ++ib) {
      const uint8_t* sub = qs + ib * 8U;
      const uint32_t aux32 = detail::read_u32_le(sub + 4U);
      const int32_t sc = static_cast<int32_t>(2U * ((aux32 >> 28U) & 0xFU) + 1U);

      const uint8_t* xb = x_sb + ib * kQ8_1BlockBytes;
      const float d8 = q8_fast::fp16_to_fp32_safe(detail::read_u16_le(xb));
      const auto* xq = reinterpret_cast<const int8_t*>(xb + 4U);

      int32_t sumi = 0;
      for (size_t g = 0U; g < 4U; ++g) {
        const uint8_t* grid = grid_lut_256x8 + static_cast<size_t>(sub[g]) * 8U;
        for (size_t j = 0U; j < 8U; ++j) {
          const size_t k = g * 8U + j;
          const uint32_t bit_idx = static_cast<uint32_t>(k < 28U ? k : (k - 28U));
          const bool neg = ((aux32 >> bit_idx) & 1U) != 0U;
          const int32_t mag = static_cast<int32_t>(grid[j]);
          sumi += (neg ? -mag : mag) * static_cast<int32_t>(xq[k]);
        }
      }
      sb_acc += (d8 * static_cast<float>(sc)) * static_cast<float>(sumi);
    }
    acc += (d * 0.25f) * sb_acc;
  }
  return acc;
}

// ============================================================================
// 4. Phase 16 Generic Kernel Registry & Master Runtime Dispatcher
// ============================================================================
struct Phase16GenericKernelRegistry {
  float (*q4_1_q8_dot)(const void*, const void*, size_t) = nullptr;
  float (*q5_1_q8_dot)(const void*, const void*, size_t) = nullptr;
  float (*f16_f32_dot)(const uint16_t*, const float*, size_t) = nullptr;
  float (*bf16_f32_dot)(const uint16_t*, const float*, size_t) = nullptr;
  void (*embed_gather_f16_to_f32)(const uint16_t*, uint32_t, float*, size_t) = nullptr;
  void (*causal_mask_softmax_f32)(float*, size_t, size_t, float) = nullptr;
  void (*axpy_f32)(float*, const float*, float, size_t) = nullptr;
  void (*elemwise_mul_add_f32)(const float*, const float*, const float*, float*, size_t) = nullptr;
  float (*iq2xxs_q8_dot)(const void*, const void*, const uint8_t*, size_t) = nullptr;

  SimdTier tier = SimdTier::kScalarCpp20;
  bool using_asm = false;
  CpuIsaCapabilities caps{};
  const char* backend_name = "scalar_cpp20";
};

[[nodiscard]] inline Phase16GenericKernelRegistry make_scalar_registry_p16(
    const CpuIsaCapabilities& caps = detect_cpu_isa()) noexcept {
  Phase16GenericKernelRegistry reg{};
  reg.q4_1_q8_dot = &scalar_q4_1_q8_dot;
  reg.q5_1_q8_dot = &scalar_q5_1_q8_dot;
  reg.f16_f32_dot = &scalar_f16_f32_dot;
  reg.bf16_f32_dot = &scalar_bf16_f32_dot;
  reg.embed_gather_f16_to_f32 = &scalar_embed_gather_f16_to_f32;
  reg.causal_mask_softmax_f32 = &scalar_causal_mask_softmax_f32;
  reg.axpy_f32 = &scalar_axpy_f32;
  reg.elemwise_mul_add_f32 = &scalar_elemwise_mul_add_f32;
  reg.iq2xxs_q8_dot = &scalar_iq2xxs_q8_dot;
  reg.tier = SimdTier::kScalarCpp20;
  reg.using_asm = false;
  reg.caps = caps;
  reg.backend_name = asm_dispatch512::backend_cstr(SimdTier::kScalarCpp20);
  return reg;
}

[[nodiscard]] inline Phase16GenericKernelRegistry make_dispatch_registry_p16(
    bool allow_asm = true,
    const CpuIsaCapabilities& caps = detect_cpu_isa()) noexcept {
  Phase16GenericKernelRegistry reg = make_scalar_registry_p16(caps);
  const SimdTier resolved = resolve_simd_tier(allow_asm, caps);
#if defined(GLIMMER_HAVE_X86_64_ASM)
  if (resolved == SimdTier::kX86Avx512VnniBw) {
    reg.q4_1_q8_dot = &glimmer_asm_q4_1_q8_dot_avx512;
    reg.q5_1_q8_dot = &glimmer_asm_q5_1_q8_dot_avx512;
    reg.f16_f32_dot = &glimmer_asm_f16_f32_dot_avx512;
    reg.bf16_f32_dot = &glimmer_asm_bf16_f32_dot_avx512;
    reg.embed_gather_f16_to_f32 = &glimmer_asm_embed_gather_f16_to_f32_avx512;
    reg.causal_mask_softmax_f32 = &glimmer_asm_causal_mask_softmax_f32_avx512;
    reg.axpy_f32 = &glimmer_asm_axpy_f32_avx512;
    reg.elemwise_mul_add_f32 = &glimmer_asm_elemwise_mul_add_f32_avx512;
    reg.iq2xxs_q8_dot = &glimmer_asm_iq2xxs_q8_dot_avx512;
    reg.tier = SimdTier::kX86Avx512VnniBw;
    reg.using_asm = true;
    reg.backend_name = "x86_64_avx512_p16_generic_asm";
  } else if (resolved == SimdTier::kX86Avx2FmaF16c) {
    // No Phase 16 AVX2-specific assembly routines linked; retain scalar fallbacks.
    reg.tier = SimdTier::kX86Avx2FmaF16c;
    reg.using_asm = false;
    reg.backend_name = "scalar_cpp20_avx2_fallback";
  }
#else
  (void)resolved;
#endif
  return reg;
}

// ============================================================================
// 5. Phase 16 Benchmark Harness & Report Formatter
// ============================================================================
struct Phase16BenchRow {
  std::string name;
  double cpp_us = 0.0;
  double reg_us = 0.0;
  double speedup = 0.0;
  float max_abs_err = 0.0f;
  float tol = 0.0f;
  bool passed = false;
};

struct Phase16BenchReport {
  SimdTier tier = SimdTier::kScalarCpp20;
  std::string backend_name;
  CpuIsaCapabilities caps{};
  uint32_t iterations = 0U;
  std::vector<Phase16BenchRow> rows;

  [[nodiscard]] bool all_passed() const noexcept {
    if (rows.empty()) {
      return false;
    }
    for (const auto& r : rows) {
      if (!r.passed) {
        return false;
      }
    }
    return true;
  }
};

namespace detail {
inline Phase16BenchRow make_p16_row(const char* name,
                                    double cpp_us,
                                    double reg_us,
                                    float max_err,
                                    float tol) {
  Phase16BenchRow row{};
  row.name = name;
  row.cpp_us = cpp_us;
  row.reg_us = reg_us;
  row.speedup = (reg_us > 0.0) ? (cpp_us / reg_us) : 0.0;
  row.max_abs_err = max_err;
  row.tol = tol;
  row.passed = std::isfinite(cpp_us) && std::isfinite(reg_us) &&
               (cpp_us > 0.0) && (reg_us > 0.0) &&
               std::isfinite(max_err) && (max_err <= tol);
  return row;
}
}  // namespace detail

[[nodiscard]] inline Phase16BenchReport run_phase16_asm_benchmark(
    const Phase16GenericKernelRegistry& registry,
    uint32_t iterations = 200U) {
  const uint32_t iters = std::max<uint32_t>(1U, iterations);
  const Phase16GenericKernelRegistry ref = make_scalar_registry_p16(registry.caps);

  Phase16BenchReport report{};
  report.tier = registry.tier;
  report.backend_name = registry.backend_name ? registry.backend_name : "unknown";
  report.caps = registry.caps;
  report.iterations = iters;
  report.rows.reserve(kKernelCount);

  // Generic deterministic fixtures (non-model-specific dimensions).
  constexpr size_t kSuperBlocks = 16U;                             // 4096 elems
  constexpr size_t kQ8Blocks = kSuperBlocks * kQ8_1PerSuperBlock;  // 128 blocks
  constexpr size_t kVecLen = kSuperBlocks * kSuperBlockElems;      // 4096 elems
  constexpr size_t kVocabRows = 32U;
  constexpr size_t kHiddenDim = 256U;
  constexpr uint32_t kGatherToken = 13U;
  constexpr size_t kSeqLen = 512U;
  constexpr size_t kValidLen = 333U;

  std::vector<float> src_a(kVecLen);
  std::vector<float> src_b(kVecLen);
  std::vector<float> src_c(kVecLen);
  std::vector<uint16_t> src_a_f16(kVecLen);
  std::vector<uint16_t> src_a_bf16(kVecLen);
  for (size_t i = 0U; i < kVecLen; ++i) {
    const float fi = static_cast<float>(i);
    src_a[i] = std::sin(fi * 0.017f) * 2.1f + std::cos(fi * 0.013f) * 0.7f;
    src_b[i] = std::cos(fi * 0.019f) * 1.8f - std::sin(fi * 0.007f) * 0.5f;
    src_c[i] = std::sin(fi * 0.029f) * 0.6f + 0.1f;
    src_a_f16[i] = q8_fast::fp32_to_fp16_rne_safe(src_a[i]);
    src_a_bf16[i] = detail::fp32_to_bf16_rne(src_a[i]);
  }

  std::vector<uint8_t> x_q8_1(kQ8Blocks * kQ8_1BlockBytes, 0U);
  asm_dispatch::scalar_quantize_q8_1_row(src_a.data(), x_q8_1.data(), kQ8Blocks);

  // Q4_1 fixture.
  std::vector<uint8_t> w_q4_1(kQ8Blocks * kQ4_1BlockBytes, 0U);
  for (size_t b = 0U; b < kQ8Blocks; ++b) {
    uint8_t* p = w_q4_1.data() + b * kQ4_1BlockBytes;
    const uint16_t d_h = q8_fast::fp32_to_fp16_rne_safe(0.03125f + 0.002f * static_cast<float>(b % 7U));
    const uint16_t m_h = q8_fast::fp32_to_fp16_rne_safe(-0.25f + 0.03f * static_cast<float>(b % 5U));
    q8_fast::write_le_u16(p, d_h);
    q8_fast::write_le_u16(p + 2U, m_h);
    for (size_t i = 0U; i < 16U; ++i) {
      p[4U + i] = static_cast<uint8_t>((b * 37U + i * 53U + 11U) & 0xFFU);
    }
  }

  // Q5_1 fixture.
  std::vector<uint8_t> w_q5_1(kQ8Blocks * kQ5_1BlockBytes, 0U);
  for (size_t b = 0U; b < kQ8Blocks; ++b) {
    uint8_t* p = w_q5_1.data() + b * kQ5_1BlockBytes;
    const uint16_t d_h = q8_fast::fp32_to_fp16_rne_safe(0.03125f + 0.0015f * static_cast<float>(b % 6U));
    const uint16_t m_h = q8_fast::fp32_to_fp16_rne_safe(-0.5f + 0.05f * static_cast<float>(b % 5U));
    q8_fast::write_le_u16(p, d_h);
    q8_fast::write_le_u16(p + 2U, m_h);
    for (size_t i = 0U; i < 4U; ++i) {
      p[4U + i] = static_cast<uint8_t>((b * 17U + i * 41U + 3U) & 0xFFU);
    }
    for (size_t i = 0U; i < 16U; ++i) {
      p[8U + i] = static_cast<uint8_t>((b * 31U + i * 67U + 5U) & 0xFFU);
    }
  }

  // Embedding table fixture.
  std::vector<uint16_t> embed_table(kVocabRows * kHiddenDim, 0U);
  for (size_t i = 0U; i < embed_table.size(); ++i) {
    embed_table[i] = q8_fast::fp32_to_fp16_rne_safe(std::sin(static_cast<float>(i) * 0.011f) * 1.5f);
  }

  // IQ2_XXS fixture and deterministic 256x8 grid LUT.
  std::array<uint8_t, kIQ2XXSGridLutBytes> grid_lut{};
  for (size_t i = 0U; i < grid_lut.size(); ++i) {
    grid_lut[i] = static_cast<uint8_t>((i * 13U + 5U) & 0x0FU);
  }
  std::vector<uint8_t> w_iq2xxs(kSuperBlocks * kIQ2XXSBlockBytes, 0U);
  for (size_t sb = 0U; sb < kSuperBlocks; ++sb) {
    uint8_t* p = w_iq2xxs.data() + sb * kIQ2XXSBlockBytes;
    const uint16_t d_h = q8_fast::fp32_to_fp16_rne_safe(0.015625f + 0.001f * static_cast<float>(sb % 5U));
    q8_fast::write_le_u16(p, d_h);
    for (size_t i = 0U; i < 64U; ++i) {
      p[2U + i] = static_cast<uint8_t>((sb * 47U + i * 59U + 13U) & 0xFFU);
    }
  }

  // 1. q4_1_q8_dot
  {
    const float r0 = ref.q4_1_q8_dot(w_q4_1.data(), x_q8_1.data(), kQ8Blocks);
    const float r1 = registry.q4_1_q8_dot(w_q4_1.data(), x_q8_1.data(), kQ8Blocks);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(ref.q4_1_q8_dot(w_q4_1.data(), x_q8_1.data(), kQ8Blocks));
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(registry.q4_1_q8_dot(w_q4_1.data(), x_q8_1.data(), kQ8Blocks));
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p16_sink = sink;
    report.rows.push_back(detail::make_p16_row(
        "q4_1_q8_dot",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        std::fabs(r0 - r1), 1e-1f));
  }

  // 2. q5_1_q8_dot
  {
    const float r0 = ref.q5_1_q8_dot(w_q5_1.data(), x_q8_1.data(), kQ8Blocks);
    const float r1 = registry.q5_1_q8_dot(w_q5_1.data(), x_q8_1.data(), kQ8Blocks);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(ref.q5_1_q8_dot(w_q5_1.data(), x_q8_1.data(), kQ8Blocks));
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(registry.q5_1_q8_dot(w_q5_1.data(), x_q8_1.data(), kQ8Blocks));
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p16_sink = sink;
    report.rows.push_back(detail::make_p16_row(
        "q5_1_q8_dot",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        std::fabs(r0 - r1), 1e-1f));
  }

  // 3. f16_f32_dot
  {
    const float r0 = ref.f16_f32_dot(src_a_f16.data(), src_b.data(), kVecLen);
    const float r1 = registry.f16_f32_dot(src_a_f16.data(), src_b.data(), kVecLen);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(ref.f16_f32_dot(src_a_f16.data(), src_b.data(), kVecLen));
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(registry.f16_f32_dot(src_a_f16.data(), src_b.data(), kVecLen));
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p16_sink = sink;
    report.rows.push_back(detail::make_p16_row(
        "f16_f32_dot",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        std::fabs(r0 - r1), 1e-2f));
  }

  // 4. bf16_f32_dot
  {
    const float r0 = ref.bf16_f32_dot(src_a_bf16.data(), src_b.data(), kVecLen);
    const float r1 = registry.bf16_f32_dot(src_a_bf16.data(), src_b.data(), kVecLen);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(ref.bf16_f32_dot(src_a_bf16.data(), src_b.data(), kVecLen));
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(registry.bf16_f32_dot(src_a_bf16.data(), src_b.data(), kVecLen));
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p16_sink = sink;
    report.rows.push_back(detail::make_p16_row(
        "bf16_f32_dot",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        std::fabs(r0 - r1), 1e-2f));
  }

  // 5. embed_gather_f16_to_f32
  {
    std::vector<float> o_ref(kHiddenDim, 0.0f);
    std::vector<float> o_reg(kHiddenDim, 0.0f);
    ref.embed_gather_f16_to_f32(embed_table.data(), kGatherToken, o_ref.data(), kHiddenDim);
    registry.embed_gather_f16_to_f32(embed_table.data(), kGatherToken, o_reg.data(), kHiddenDim);
    const float err = detail::max_abs_diff_f32(o_ref.data(), o_reg.data(), kHiddenDim);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      ref.embed_gather_f16_to_f32(embed_table.data(), it % kVocabRows, o_ref.data(), kHiddenDim);
      sink += static_cast<double>(o_ref[it % kHiddenDim]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      registry.embed_gather_f16_to_f32(embed_table.data(), it % kVocabRows, o_reg.data(), kHiddenDim);
      sink += static_cast<double>(o_reg[it % kHiddenDim]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p16_sink = sink;
    report.rows.push_back(detail::make_p16_row(
        "embed_gather_f16_to_f32",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-6f));
  }

  // 6. causal_mask_softmax_f32
  {
    std::vector<float> s_base(src_a.begin(), src_a.begin() + static_cast<ptrdiff_t>(kSeqLen));
    std::vector<float> s_ref = s_base;
    std::vector<float> s_reg = s_base;
    constexpr float kScale = 0.125f;
    ref.causal_mask_softmax_f32(s_ref.data(), kSeqLen, kValidLen, kScale);
    registry.causal_mask_softmax_f32(s_reg.data(), kSeqLen, kValidLen, kScale);
    const float err = detail::max_abs_diff_f32(s_ref.data(), s_reg.data(), kSeqLen);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      std::copy_n(s_base.data(), kSeqLen, s_ref.data());
      ref.causal_mask_softmax_f32(s_ref.data(), kSeqLen, kValidLen, kScale);
      sink += static_cast<double>(s_ref[it % kSeqLen]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      std::copy_n(s_base.data(), kSeqLen, s_reg.data());
      registry.causal_mask_softmax_f32(s_reg.data(), kSeqLen, kValidLen, kScale);
      sink += static_cast<double>(s_reg[it % kSeqLen]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p16_sink = sink;
    report.rows.push_back(detail::make_p16_row(
        "causal_mask_softmax_f32",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-5f));
  }

  // 7. axpy_f32
  {
    std::vector<float> y_ref = src_b;
    std::vector<float> y_reg = src_b;
    constexpr float kAlpha = 0.75f;
    ref.axpy_f32(y_ref.data(), src_a.data(), kAlpha, kVecLen);
    registry.axpy_f32(y_reg.data(), src_a.data(), kAlpha, kVecLen);
    const float err = detail::max_abs_diff_f32(y_ref.data(), y_reg.data(), kVecLen);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      std::copy_n(src_b.data(), kVecLen, y_ref.data());
      ref.axpy_f32(y_ref.data(), src_a.data(), kAlpha, kVecLen);
      sink += static_cast<double>(y_ref[it % kVecLen]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      std::copy_n(src_b.data(), kVecLen, y_reg.data());
      registry.axpy_f32(y_reg.data(), src_a.data(), kAlpha, kVecLen);
      sink += static_cast<double>(y_reg[it % kVecLen]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p16_sink = sink;
    report.rows.push_back(detail::make_p16_row(
        "axpy_f32",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-5f));
  }

  // 8. elemwise_mul_add_f32
  {
    std::vector<float> o_ref(kVecLen, 0.0f);
    std::vector<float> o_reg(kVecLen, 0.0f);
    ref.elemwise_mul_add_f32(src_a.data(), src_b.data(), src_c.data(), o_ref.data(), kVecLen);
    registry.elemwise_mul_add_f32(src_a.data(), src_b.data(), src_c.data(), o_reg.data(), kVecLen);
    const float err = detail::max_abs_diff_f32(o_ref.data(), o_reg.data(), kVecLen);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      ref.elemwise_mul_add_f32(src_a.data(), src_b.data(), src_c.data(), o_ref.data(), kVecLen);
      sink += static_cast<double>(o_ref[it % kVecLen]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      registry.elemwise_mul_add_f32(src_a.data(), src_b.data(), src_c.data(), o_reg.data(), kVecLen);
      sink += static_cast<double>(o_reg[it % kVecLen]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p16_sink = sink;
    report.rows.push_back(detail::make_p16_row(
        "elemwise_mul_add_f32",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-5f));
  }

  // 9. iq2xxs_q8_dot
  {
    const float r0 = ref.iq2xxs_q8_dot(w_iq2xxs.data(), x_q8_1.data(), grid_lut.data(), kSuperBlocks);
    const float r1 = registry.iq2xxs_q8_dot(w_iq2xxs.data(), x_q8_1.data(), grid_lut.data(), kSuperBlocks);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(ref.iq2xxs_q8_dot(w_iq2xxs.data(), x_q8_1.data(), grid_lut.data(), kSuperBlocks));
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(registry.iq2xxs_q8_dot(w_iq2xxs.data(), x_q8_1.data(), grid_lut.data(), kSuperBlocks));
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p16_sink = sink;
    report.rows.push_back(detail::make_p16_row(
        "iq2xxs_q8_dot",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        std::fabs(r0 - r1), 1e-1f));
  }

  return report;
}

[[nodiscard]] inline Phase16BenchReport run_phase16_asm_benchmark(
    uint32_t iterations = 200U) {
  return run_phase16_asm_benchmark(make_dispatch_registry_p16(), iterations);
}

[[nodiscard]] inline std::string format_phase16_asm_report(
    const Phase16BenchReport& report) {
  std::ostringstream os;
  os << "=== Phase 16 Model-Agnostic Generic ASM Dispatch Benchmark ===\n";
  os << "Tier: " << asm_dispatch512::to_string(report.tier)
     << " | Backend: " << report.backend_name
     << " | Iterations: " << report.iterations << "\n";
  os << "ISA: AVX2=" << (report.caps.has_avx2 ? 1 : 0)
     << " FMA=" << (report.caps.has_fma ? 1 : 0)
     << " F16C=" << (report.caps.has_f16c ? 1 : 0)
     << " AVX-VNNI=" << (report.caps.has_avx_vnni ? 1 : 0)
     << " AVX512F=" << (report.caps.has_avx512f ? 1 : 0)
     << " AVX512-VNNI=" << (report.caps.has_avx512_vnni ? 1 : 0) << "\n";
  os << std::left << std::setw(28) << "Kernel"
     << std::right << std::setw(12) << "C++20 (us)"
     << std::setw(12) << "Reg (us)"
     << std::setw(10) << "Speedup"
     << std::setw(14) << "MaxAbsErr"
     << std::setw(8) << "Status" << "\n";
  os << std::string(84, '-') << "\n";

  for (const auto& row : report.rows) {
    os << std::left << std::setw(28) << row.name
       << std::right << std::fixed << std::setprecision(4)
       << std::setw(12) << row.cpp_us
       << std::setw(12) << row.reg_us
       << std::setprecision(2) << std::setw(9) << row.speedup << "x"
       << std::scientific << std::setprecision(2) << std::setw(14) << row.max_abs_err
       << std::setw(8) << (row.passed ? "PASS" : "FAIL") << "\n";
  }
  return os.str();
}

}  // namespace strata::glimmer::asm_dispatch_p16
