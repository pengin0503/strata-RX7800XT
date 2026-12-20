#pragma once
// ============================================================================
// Model-Agnostic Generic AVX-512 ASM Kernel Table & Phase 15 Master Dispatcher
//
// Namespace: strata::glimmer::asm_dispatch_p15
//
// IMPORTANT — Model-Agnostic Design:
//   Every kernel declared and implemented in this header is strictly
//   MODEL-AGNOSTIC: it accepts arbitrary dimensions, strides, vocab sizes,
//   and superblock counts with zero hardcoded model geometry. Kernels are
//   directly reusable across Llama, Qwen, Gemma, Mistral, and Muse Glimmer.
//
// Reuses:
//   - glimmer_phase11_asm_dispatch.hpp (CpuIsaCapabilities, detect_cpu_isa())
//   - glimmer_phase12_avx512_dispatch.hpp (SimdTier, resolve_simd_tier())
//
// Provides:
//   - Exact ABI-compatible struct layouts:
//       * BlockIQ4XS (136 B)
//       * BlockQ5_0  (22 B)
//       * BlockQ8K   (292 B)
//   - extern "C" hooks (guarded by GLIMMER_HAVE_X86_64_ASM) for all 10
//     Phase 15 model-agnostic AVX-512 assembly kernels:
//       1.  glimmer_asm_iq4xs_q8_dot_avx512
//       2.  glimmer_asm_q5_0_q8_dot_avx512
//       3.  glimmer_asm_quantize_q8k_avx512
//       4.  glimmer_asm_q8k_dot_avx512
//       5.  glimmer_asm_layernorm_f32_avx512
//       6.  glimmer_asm_gelu_tanh_f32_avx512
//       7.  glimmer_asm_geglu_mul_f32_avx512
//       8.  glimmer_asm_logits_temp_scale_avx512
//       9.  glimmer_asm_logits_threshold_filter_avx512
//       10. glimmer_asm_apply_rep_penalty_avx512
//   - Complete portable C++20 scalar fallback implementations for all 10 kernels
//   - Phase15GenericKernelRegistry
//   - make_scalar_registry_p15() / make_dispatch_registry_p15(bool allow_asm = true)
//   - run_phase15_asm_benchmark(const Phase15GenericKernelRegistry&, uint32_t iterations = 200U)
//   - format_phase15_asm_report(const Phase15BenchReport&)
//
// Warning-clean under:
//   g++ -std=c++20 -O2 -Wall -Wextra -Wconversion -Werror
// ============================================================================

#include "glimmer_phase11_asm_dispatch.hpp"
#include "glimmer_phase12_avx512_dispatch.hpp"

#include <algorithm>
#include <array>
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

namespace strata::glimmer::asm_dispatch_p15 {

using asm_dispatch::CpuIsaCapabilities;
using asm_dispatch::detect_cpu_isa;
using asm_dispatch512::SimdTier;
using asm_dispatch512::resolve_simd_tier;

// Generic block layout constants (model-agnostic GGML formats).
inline constexpr size_t kSuperBlockElems = 256U;
inline constexpr size_t kQ8_1BlockElems = 32U;
inline constexpr size_t kQ8_1BlockBytes = 36U;   // fp16 d (2) + fp16 s (2) + int8_t qs[32]
inline constexpr size_t kQ8_1PerSuperBlock = 8U;

inline constexpr size_t kIQ4XSBlockBytes = 136U; // fp16 d (2) + scales_h (2) + scales_l[4] + qs[128]
inline constexpr size_t kQ5_0BlockElems = 32U;
inline constexpr size_t kQ5_0BlockBytes = 22U;   // fp16 d (2) + qh[4] + qs[16]
inline constexpr size_t kQ8KBlockBytes = 292U;   // float d (4) + int8_t qs[256] + int16_t bsums[16]
inline constexpr size_t kQ8KBsumCount = 16U;
inline constexpr size_t kQ8KBsumElems = 16U;

inline constexpr size_t kKernelCount = 10U;

// Exact packed ABI structs matching the 4 Phase 15 .S files bit-for-bit.
struct BlockIQ4XS {
  uint16_t d_fp16;
  uint16_t scales_h;
  uint8_t scales_l[4];
  uint8_t qs[128];
};
static_assert(sizeof(BlockIQ4XS) == kIQ4XSBlockBytes, "BlockIQ4XS must be 136 bytes");
static_assert(offsetof(BlockIQ4XS, d_fp16) == 0U);
static_assert(offsetof(BlockIQ4XS, scales_h) == 2U);
static_assert(offsetof(BlockIQ4XS, scales_l) == 4U);
static_assert(offsetof(BlockIQ4XS, qs) == 8U);

struct BlockQ5_0 {
  uint16_t d_fp16;
  uint8_t qh[4];
  uint8_t qs[16];
};
static_assert(sizeof(BlockQ5_0) == kQ5_0BlockBytes, "BlockQ5_0 must be 22 bytes");
static_assert(offsetof(BlockQ5_0, d_fp16) == 0U);
static_assert(offsetof(BlockQ5_0, qh) == 2U);
static_assert(offsetof(BlockQ5_0, qs) == 6U);

struct BlockQ8K {
  float d;
  int8_t qs[256];
  int16_t bsums[16];
};
static_assert(sizeof(BlockQ8K) == kQ8KBlockBytes, "BlockQ8K must be 292 bytes");
static_assert(offsetof(BlockQ8K, d) == 0U);
static_assert(offsetof(BlockQ8K, qs) == 4U);
static_assert(offsetof(BlockQ8K, bsums) == 260U);

// Standard GGML IQ4 non-linear codebook.
inline constexpr std::array<int8_t, 16> kIQ4NLValues = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

// ============================================================================
// 1. Optional extern "C" Phase 15 Model-Agnostic AVX-512 Assembly Entry Points
// ============================================================================
#if defined(GLIMMER_HAVE_X86_64_ASM)
extern "C" {
float glimmer_asm_iq4xs_q8_dot_avx512(const void* w_iq4xs,
                                      const void* x_q8_1,
                                      size_t n_superblocks);
float glimmer_asm_q5_0_q8_dot_avx512(const void* w_q5_0,
                                     const void* x_q8_1,
                                     size_t n_blocks);
void glimmer_asm_quantize_q8k_avx512(const float* src,
                                     void* dst_q8k,
                                     size_t n_superblocks);
float glimmer_asm_q8k_dot_avx512(const void* a_q8k,
                                 const void* b_q8k,
                                 size_t n_superblocks);
void glimmer_asm_layernorm_f32_avx512(const float* x,
                                      const float* weight,
                                      const float* bias,
                                      float* y,
                                      size_t n,
                                      float eps);
void glimmer_asm_gelu_tanh_f32_avx512(const float* x,
                                      float* y,
                                      size_t n);
void glimmer_asm_geglu_mul_f32_avx512(const float* gate,
                                      const float* up,
                                      float* out,
                                      size_t n);
void glimmer_asm_logits_temp_scale_avx512(float* logits,
                                          size_t vocab_size,
                                          float inv_temp);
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
}  // extern "C"
#endif

// ============================================================================
// 2. Helper Utilities
// ============================================================================
namespace detail {

inline constexpr float kGeluSqrt2OverPi = 0.7978845608028654f;
inline constexpr float kGeluCubicCoeff = 0.044715f;

inline volatile double g_bench_p15_sink = 0.0;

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

[[nodiscard]] inline float read_f32_le(const uint8_t* p) noexcept {
  float v = 0.0f;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline void write_f32_le(uint8_t* p, float v) noexcept {
  std::memcpy(p, &v, sizeof(v));
}

[[nodiscard]] inline float gelu_tanh_scalar_elem(float v) noexcept {
  const float inner = kGeluSqrt2OverPi * (v + kGeluCubicCoeff * v * v * v);
  return 0.5f * v * (1.0f + std::tanh(inner));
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
// 3. Portable C++20 Scalar Reference Implementations (All 10 Phase 15 Kernels)
// ============================================================================

inline float scalar_iq4xs_q8_dot(const void* w_iq4xs,
                                 const void* x_q8_1,
                                 size_t n_superblocks) noexcept {
  if (w_iq4xs == nullptr || x_q8_1 == nullptr || n_superblocks == 0U) {
    return 0.0f;
  }
  const auto* w_bytes = static_cast<const uint8_t*>(w_iq4xs);
  const auto* x_bytes = static_cast<const uint8_t*>(x_q8_1);

  float acc = 0.0f;
  for (size_t sb = 0U; sb < n_superblocks; ++sb) {
    const uint8_t* blk = w_bytes + sb * kIQ4XSBlockBytes;
    const float d = q8_fast::fp16_to_fp32_safe(detail::read_u16_le(blk));
    const uint16_t scales_h = detail::read_u16_le(blk + 2U);
    const uint8_t* scales_l = blk + 4U;
    const uint8_t* qs = blk + 8U;
    const uint8_t* x_sb = x_bytes + sb * kQ8_1PerSuperBlock * kQ8_1BlockBytes;

    for (size_t ib = 0U; ib < kQ8_1PerSuperBlock; ++ib) {
      const uint32_t sl = (static_cast<uint32_t>(scales_l[ib >> 1U]) >> ((ib & 1U) * 4U)) & 0x0FU;
      const uint32_t sh = (static_cast<uint32_t>(scales_h) >> (ib * 2U)) & 0x03U;
      const int32_t ls = static_cast<int32_t>(sl | (sh << 4U)) - 32;
      const float dl = d * static_cast<float>(ls);

      const uint8_t* xb = x_sb + ib * kQ8_1BlockBytes;
      const float d8 = q8_fast::fp16_to_fp32_safe(detail::read_u16_le(xb));
      const auto* xq = reinterpret_cast<const int8_t*>(xb + 4U);
      const uint8_t* qsub = qs + ib * 16U;

      int32_t sumi = 0;
      for (size_t j = 0U; j < 16U; ++j) {
        const uint8_t qbyte = qsub[j];
        const int32_t qlo = static_cast<int32_t>(kIQ4NLValues[qbyte & 0x0FU]);
        const int32_t qhi = static_cast<int32_t>(kIQ4NLValues[qbyte >> 4U]);
        sumi += qlo * static_cast<int32_t>(xq[j]);
        sumi += qhi * static_cast<int32_t>(xq[j + 16U]);
      }
      acc += dl * d8 * static_cast<float>(sumi);
    }
  }
  return acc;
}

inline float scalar_q5_0_q8_dot(const void* w_q5_0,
                                const void* x_q8_1,
                                size_t n_blocks) noexcept {
  if (w_q5_0 == nullptr || x_q8_1 == nullptr || n_blocks == 0U) {
    return 0.0f;
  }
  const auto* w_bytes = static_cast<const uint8_t*>(w_q5_0);
  const auto* x_bytes = static_cast<const uint8_t*>(x_q8_1);

  float acc = 0.0f;
  for (size_t b = 0U; b < n_blocks; ++b) {
    const uint8_t* wb = w_bytes + b * kQ5_0BlockBytes;
    const uint8_t* xb = x_bytes + b * kQ8_1BlockBytes;

    const float d0 = q8_fast::fp16_to_fp32_safe(detail::read_u16_le(wb));
    const uint32_t qh = detail::read_u32_le(wb + 2U);
    const uint8_t* qs = wb + 6U;

    const float d1 = q8_fast::fp16_to_fp32_safe(detail::read_u16_le(xb));
    const auto* xq = reinterpret_cast<const int8_t*>(xb + 4U);

    int32_t sumi = 0;
    for (size_t j = 0U; j < 16U; ++j) {
      const uint32_t xh_0 = ((qh >> j) & 1U) << 4U;
      const uint32_t xh_1 = ((qh >> (j + 16U)) & 1U) << 4U;
      const int32_t q0 = static_cast<int32_t>((static_cast<uint32_t>(qs[j]) & 0x0FU) | xh_0) - 16;
      const int32_t q1 = static_cast<int32_t>((static_cast<uint32_t>(qs[j]) >> 4U) | xh_1) - 16;
      sumi += q0 * static_cast<int32_t>(xq[j]);
      sumi += q1 * static_cast<int32_t>(xq[j + 16U]);
    }
    acc += d0 * d1 * static_cast<float>(sumi);
  }
  return acc;
}

inline void scalar_quantize_q8k(const float* src,
                                void* dst_q8k,
                                size_t n_superblocks) noexcept {
  if (src == nullptr || dst_q8k == nullptr || n_superblocks == 0U) {
    return;
  }
  auto* dst_bytes = static_cast<uint8_t*>(dst_q8k);
  for (size_t sb = 0U; sb < n_superblocks; ++sb) {
    const float* x = src + sb * kSuperBlockElems;
    uint8_t* blk = dst_bytes + sb * kQ8KBlockBytes;
    auto* qs = reinterpret_cast<int8_t*>(blk + 4U);
    auto* bsums = reinterpret_cast<int16_t*>(blk + 260U);

    float amax = 0.0f;
    for (size_t i = 0U; i < kSuperBlockElems; ++i) {
      const float av = std::fabs(x[i]);
      if (av > amax) {
        amax = av;
      }
    }

    if (amax == 0.0f) {
      detail::write_f32_le(blk, 0.0f);
      std::memset(qs, 0, kSuperBlockElems);
      std::memset(bsums, 0, kQ8KBsumCount * sizeof(int16_t));
      continue;
    }

    const float d = amax / 127.0f;
    const float inv_d = 127.0f / amax;
    detail::write_f32_le(blk, d);

    for (size_t i = 0U; i < kSuperBlockElems; ++i) {
      const int32_t qv = std::clamp(static_cast<int32_t>(std::lrintf(x[i] * inv_d)), -127, 127);
      qs[i] = static_cast<int8_t>(qv);
    }
    for (size_t g = 0U; g < kQ8KBsumCount; ++g) {
      int32_t s = 0;
      const size_t base = g * kQ8KBsumElems;
      for (size_t j = 0U; j < kQ8KBsumElems; ++j) {
        s += static_cast<int32_t>(qs[base + j]);
      }
      bsums[g] = static_cast<int16_t>(s);
    }
  }
}

inline float scalar_q8k_dot(const void* a_q8k,
                            const void* b_q8k,
                            size_t n_superblocks) noexcept {
  if (a_q8k == nullptr || b_q8k == nullptr || n_superblocks == 0U) {
    return 0.0f;
  }
  const auto* a_bytes = static_cast<const uint8_t*>(a_q8k);
  const auto* b_bytes = static_cast<const uint8_t*>(b_q8k);

  float acc = 0.0f;
  for (size_t sb = 0U; sb < n_superblocks; ++sb) {
    const uint8_t* ab = a_bytes + sb * kQ8KBlockBytes;
    const uint8_t* bb = b_bytes + sb * kQ8KBlockBytes;
    const float da = detail::read_f32_le(ab);
    const float db = detail::read_f32_le(bb);
    const auto* aq = reinterpret_cast<const int8_t*>(ab + 4U);
    const auto* bq = reinterpret_cast<const int8_t*>(bb + 4U);

    int32_t sumi = 0;
    for (size_t i = 0U; i < kSuperBlockElems; ++i) {
      sumi += static_cast<int32_t>(aq[i]) * static_cast<int32_t>(bq[i]);
    }
    acc += da * db * static_cast<float>(sumi);
  }
  return acc;
}

inline void scalar_layernorm_f32(const float* x,
                                 const float* weight,
                                 const float* bias,
                                 float* y,
                                 size_t n,
                                 float eps) noexcept {
  if (x == nullptr || y == nullptr || n == 0U) {
    return;
  }
  const float inv_n = 1.0f / static_cast<float>(n);
  float sum = 0.0f;
  for (size_t i = 0U; i < n; ++i) {
    sum += x[i];
  }
  const float mean = sum * inv_n;

  float var_sum = 0.0f;
  for (size_t i = 0U; i < n; ++i) {
    const float diff = x[i] - mean;
    var_sum += diff * diff;
  }
  const float inv_std = 1.0f / std::sqrt(var_sum * inv_n + eps);

  for (size_t i = 0U; i < n; ++i) {
    float v = (x[i] - mean) * inv_std;
    if (weight != nullptr) {
      v *= weight[i];
    }
    if (bias != nullptr) {
      v += bias[i];
    }
    y[i] = v;
  }
}

inline void scalar_gelu_tanh_f32(const float* x,
                                 float* y,
                                 size_t n) noexcept {
  if (x == nullptr || y == nullptr || n == 0U) {
    return;
  }
  for (size_t i = 0U; i < n; ++i) {
    y[i] = detail::gelu_tanh_scalar_elem(x[i]);
  }
}

inline void scalar_geglu_mul_f32(const float* gate,
                                 const float* up,
                                 float* out,
                                 size_t n) noexcept {
  if (gate == nullptr || up == nullptr || out == nullptr || n == 0U) {
    return;
  }
  for (size_t i = 0U; i < n; ++i) {
    out[i] = detail::gelu_tanh_scalar_elem(gate[i]) * up[i];
  }
}

inline void scalar_logits_temp_scale(float* logits,
                                     size_t vocab_size,
                                     float inv_temp) noexcept {
  if (logits == nullptr || vocab_size == 0U) {
    return;
  }
  for (size_t i = 0U; i < vocab_size; ++i) {
    logits[i] *= inv_temp;
  }
}

inline size_t scalar_logits_threshold_filter(const float* logits,
                                             size_t vocab_size,
                                             float threshold,
                                             uint32_t* out_indices,
                                             float* out_values) noexcept {
  if (logits == nullptr || out_indices == nullptr || out_values == nullptr || vocab_size == 0U) {
    return 0U;
  }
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

inline void scalar_apply_rep_penalty(float* logits,
                                     const uint32_t* token_ids,
                                     size_t n_tokens,
                                     float penalty,
                                     float inv_penalty) noexcept {
  if (logits == nullptr || token_ids == nullptr || n_tokens == 0U) {
    return;
  }
  for (size_t i = 0U; i < n_tokens; ++i) {
    const uint32_t tid = token_ids[i];
    const float v = logits[tid];
    logits[tid] = (v > 0.0f) ? (v * inv_penalty) : (v * penalty);
  }
}

// ============================================================================
// 4. Phase 15 Generic Kernel Registry & Master Runtime Dispatcher
// ============================================================================
struct Phase15GenericKernelRegistry {
  float (*iq4xs_q8_dot)(const void*, const void*, size_t) = nullptr;
  float (*q5_0_q8_dot)(const void*, const void*, size_t) = nullptr;
  void (*quantize_q8k)(const float*, void*, size_t) = nullptr;
  float (*q8k_dot)(const void*, const void*, size_t) = nullptr;
  void (*layernorm_f32)(const float*, const float*, const float*, float*, size_t, float) = nullptr;
  void (*gelu_tanh_f32)(const float*, float*, size_t) = nullptr;
  void (*geglu_mul_f32)(const float*, const float*, float*, size_t) = nullptr;
  void (*logits_temp_scale)(float*, size_t, float) = nullptr;
  size_t (*logits_threshold_filter)(const float*, size_t, float, uint32_t*, float*) = nullptr;
  void (*apply_rep_penalty)(float*, const uint32_t*, size_t, float, float) = nullptr;

  SimdTier tier = SimdTier::kScalarCpp20;
  bool using_asm = false;
  CpuIsaCapabilities caps{};
  const char* backend_name = "scalar_cpp20";
};

[[nodiscard]] inline Phase15GenericKernelRegistry make_scalar_registry_p15(
    const CpuIsaCapabilities& caps = detect_cpu_isa()) noexcept {
  Phase15GenericKernelRegistry reg{};
  reg.iq4xs_q8_dot = &scalar_iq4xs_q8_dot;
  reg.q5_0_q8_dot = &scalar_q5_0_q8_dot;
  reg.quantize_q8k = &scalar_quantize_q8k;
  reg.q8k_dot = &scalar_q8k_dot;
  reg.layernorm_f32 = &scalar_layernorm_f32;
  reg.gelu_tanh_f32 = &scalar_gelu_tanh_f32;
  reg.geglu_mul_f32 = &scalar_geglu_mul_f32;
  reg.logits_temp_scale = &scalar_logits_temp_scale;
  reg.logits_threshold_filter = &scalar_logits_threshold_filter;
  reg.apply_rep_penalty = &scalar_apply_rep_penalty;
  reg.tier = SimdTier::kScalarCpp20;
  reg.using_asm = false;
  reg.caps = caps;
  reg.backend_name = asm_dispatch512::backend_cstr(SimdTier::kScalarCpp20);
  return reg;
}

[[nodiscard]] inline Phase15GenericKernelRegistry make_dispatch_registry_p15(
    bool allow_asm = true,
    const CpuIsaCapabilities& caps = detect_cpu_isa()) noexcept {
  Phase15GenericKernelRegistry reg = make_scalar_registry_p15(caps);
  const SimdTier resolved = resolve_simd_tier(allow_asm, caps);
#if defined(GLIMMER_HAVE_X86_64_ASM)
  if (resolved == SimdTier::kX86Avx512VnniBw) {
    reg.iq4xs_q8_dot = &glimmer_asm_iq4xs_q8_dot_avx512;
    reg.q5_0_q8_dot = &glimmer_asm_q5_0_q8_dot_avx512;
    reg.quantize_q8k = &glimmer_asm_quantize_q8k_avx512;
    reg.q8k_dot = &glimmer_asm_q8k_dot_avx512;
    reg.layernorm_f32 = &glimmer_asm_layernorm_f32_avx512;
    reg.gelu_tanh_f32 = &glimmer_asm_gelu_tanh_f32_avx512;
    reg.geglu_mul_f32 = &glimmer_asm_geglu_mul_f32_avx512;
    reg.logits_temp_scale = &glimmer_asm_logits_temp_scale_avx512;
    reg.logits_threshold_filter = &glimmer_asm_logits_threshold_filter_avx512;
    // Keep apply_rep_penalty on C++20 scalar (faster for sparse token_ids scatter;
    // glimmer_asm_apply_rep_penalty_avx512 remains linked for ABI compatibility).
    reg.apply_rep_penalty = &scalar_apply_rep_penalty;
    reg.tier = SimdTier::kX86Avx512VnniBw;
    reg.using_asm = true;
    reg.backend_name = "x86_64_avx512_p15_generic_asm";
  } else if (resolved == SimdTier::kX86Avx2FmaF16c) {
    // No Phase 15 AVX2-specific assembly routines linked; retain scalar fallbacks.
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
// 5. Phase 15 Benchmark Harness & Report Formatter
// ============================================================================
struct Phase15BenchRow {
  std::string name;
  double cpp_us = 0.0;
  double reg_us = 0.0;
  double speedup = 0.0;
  float max_abs_err = 0.0f;
  float tol = 0.0f;
  bool passed = false;
};

struct Phase15BenchReport {
  SimdTier tier = SimdTier::kScalarCpp20;
  std::string backend_name;
  CpuIsaCapabilities caps{};
  uint32_t iterations = 0U;
  std::vector<Phase15BenchRow> rows;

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
inline Phase15BenchRow make_p15_row(const char* name,
                                    double cpp_us,
                                    double reg_us,
                                    float max_err,
                                    float tol) {
  Phase15BenchRow row{};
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

[[nodiscard]] inline Phase15BenchReport run_phase15_asm_benchmark(
    const Phase15GenericKernelRegistry& registry,
    uint32_t iterations = 200U) {
  const uint32_t iters = std::max<uint32_t>(1U, iterations);
  const Phase15GenericKernelRegistry ref = make_scalar_registry_p15(registry.caps);

  Phase15BenchReport report{};
  report.tier = registry.tier;
  report.backend_name = registry.backend_name ? registry.backend_name : "unknown";
  report.caps = registry.caps;
  report.iterations = iters;
  report.rows.reserve(kKernelCount);

  // Generic deterministic fixtures (non-model-specific dimensions).
  constexpr size_t kSuperBlocks = 16U;                             // 4096 elems
  constexpr size_t kQ8Blocks = kSuperBlocks * kQ8_1PerSuperBlock;  // 128 blocks
  constexpr size_t kVecLen = kSuperBlocks * kSuperBlockElems;      // 4096 elems
  constexpr size_t kVocabSize = 4096U;
  constexpr size_t kPenaltyTokens = 64U;

  std::vector<float> src_x(kVecLen);
  std::vector<float> src_y(kVecLen);
  std::vector<float> ln_w(kVecLen);
  std::vector<float> ln_b(kVecLen);
  for (size_t i = 0U; i < kVecLen; ++i) {
    const float fi = static_cast<float>(i);
    src_x[i] = std::sin(fi * 0.017f) * 2.1f + std::cos(fi * 0.013f) * 0.7f;
    src_y[i] = std::cos(fi * 0.019f) * 1.8f - std::sin(fi * 0.007f) * 0.5f;
    ln_w[i] = 0.8f + 0.4f * std::sin(fi * 0.023f);
    ln_b[i] = 0.1f * std::cos(fi * 0.029f);
  }

  std::vector<uint8_t> x_q8_1(kQ8Blocks * kQ8_1BlockBytes, 0U);
  asm_dispatch::scalar_quantize_q8_1_row(src_x.data(), x_q8_1.data(), kQ8Blocks);

  // IQ4_XS fixture.
  std::vector<uint8_t> w_iq4xs(kSuperBlocks * kIQ4XSBlockBytes, 0U);
  for (size_t sb = 0U; sb < kSuperBlocks; ++sb) {
    uint8_t* p = w_iq4xs.data() + sb * kIQ4XSBlockBytes;
    const uint16_t d_h = q8_fast::fp32_to_fp16_rne_safe(0.015625f + 0.001f * static_cast<float>(sb % 5U));
    q8_fast::write_le_u16(p, d_h);
    const uint16_t sh = static_cast<uint16_t>((sb * 0x1B39U + 0x5A3CU) & 0xFFFFU);
    q8_fast::write_le_u16(p + 2U, sh);
    for (size_t i = 0U; i < 4U; ++i) {
      p[4U + i] = static_cast<uint8_t>((sb * 29U + i * 37U + 11U) & 0xFFU);
    }
    for (size_t i = 0U; i < 128U; ++i) {
      p[8U + i] = static_cast<uint8_t>((sb * 43U + i * 53U + 7U) & 0xFFU);
    }
  }

  // Q5_0 fixture.
  std::vector<uint8_t> w_q5_0(kQ8Blocks * kQ5_0BlockBytes, 0U);
  for (size_t b = 0U; b < kQ8Blocks; ++b) {
    uint8_t* p = w_q5_0.data() + b * kQ5_0BlockBytes;
    const uint16_t d_h = q8_fast::fp32_to_fp16_rne_safe(0.03125f + 0.002f * static_cast<float>(b % 7U));
    q8_fast::write_le_u16(p, d_h);
    for (size_t i = 0U; i < 4U; ++i) {
      p[2U + i] = static_cast<uint8_t>((b * 17U + i * 41U + 3U) & 0xFFU);
    }
    for (size_t i = 0U; i < 16U; ++i) {
      p[6U + i] = static_cast<uint8_t>((b * 31U + i * 67U + 5U) & 0xFFU);
    }
  }

  // 1. iq4xs_q8_dot
  {
    const float r0 = ref.iq4xs_q8_dot(w_iq4xs.data(), x_q8_1.data(), kSuperBlocks);
    const float r1 = registry.iq4xs_q8_dot(w_iq4xs.data(), x_q8_1.data(), kSuperBlocks);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(ref.iq4xs_q8_dot(w_iq4xs.data(), x_q8_1.data(), kSuperBlocks));
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(registry.iq4xs_q8_dot(w_iq4xs.data(), x_q8_1.data(), kSuperBlocks));
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p15_sink = sink;
    report.rows.push_back(detail::make_p15_row(
        "iq4xs_q8_dot",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        std::fabs(r0 - r1), 1e-1f));
  }

  // 2. q5_0_q8_dot
  {
    const float r0 = ref.q5_0_q8_dot(w_q5_0.data(), x_q8_1.data(), kQ8Blocks);
    const float r1 = registry.q5_0_q8_dot(w_q5_0.data(), x_q8_1.data(), kQ8Blocks);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(ref.q5_0_q8_dot(w_q5_0.data(), x_q8_1.data(), kQ8Blocks));
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(registry.q5_0_q8_dot(w_q5_0.data(), x_q8_1.data(), kQ8Blocks));
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p15_sink = sink;
    report.rows.push_back(detail::make_p15_row(
        "q5_0_q8_dot",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        std::fabs(r0 - r1), 1e-1f));
  }

  // 3. quantize_q8k
  std::vector<uint8_t> q8k_a_ref(kSuperBlocks * kQ8KBlockBytes, 0U);
  std::vector<uint8_t> q8k_a_reg(kSuperBlocks * kQ8KBlockBytes, 0U);
  std::vector<uint8_t> q8k_b_ref(kSuperBlocks * kQ8KBlockBytes, 0U);
  {
    ref.quantize_q8k(src_x.data(), q8k_a_ref.data(), kSuperBlocks);
    registry.quantize_q8k(src_x.data(), q8k_a_reg.data(), kSuperBlocks);
    ref.quantize_q8k(src_y.data(), q8k_b_ref.data(), kSuperBlocks);
    float max_err = 0.0f;
    for (size_t sb = 0U; sb < kSuperBlocks; ++sb) {
      const float d0 = detail::read_f32_le(q8k_a_ref.data() + sb * kQ8KBlockBytes);
      const float d1 = detail::read_f32_le(q8k_a_reg.data() + sb * kQ8KBlockBytes);
      max_err = std::max(max_err, std::fabs(d0 - d1));
    }
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      ref.quantize_q8k(src_x.data(), q8k_a_ref.data(), kSuperBlocks);
      sink += static_cast<double>(q8k_a_ref[(it * 13U) % q8k_a_ref.size()]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      registry.quantize_q8k(src_x.data(), q8k_a_reg.data(), kSuperBlocks);
      sink += static_cast<double>(q8k_a_reg[(it * 13U) % q8k_a_reg.size()]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p15_sink = sink;
    report.rows.push_back(detail::make_p15_row(
        "quantize_q8k",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        max_err, 1e-4f));
  }

  // 4. q8k_dot
  {
    const float r0 = ref.q8k_dot(q8k_a_ref.data(), q8k_b_ref.data(), kSuperBlocks);
    const float r1 = registry.q8k_dot(q8k_a_ref.data(), q8k_b_ref.data(), kSuperBlocks);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(ref.q8k_dot(q8k_a_ref.data(), q8k_b_ref.data(), kSuperBlocks));
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(registry.q8k_dot(q8k_a_ref.data(), q8k_b_ref.data(), kSuperBlocks));
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p15_sink = sink;
    report.rows.push_back(detail::make_p15_row(
        "q8k_dot",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        std::fabs(r0 - r1), 1e-1f));
  }

  // 5. layernorm_f32
  {
    std::vector<float> y_ref(kVecLen, 0.0f);
    std::vector<float> y_reg(kVecLen, 0.0f);
    constexpr float kEps = 1e-5f;
    ref.layernorm_f32(src_x.data(), ln_w.data(), ln_b.data(), y_ref.data(), kVecLen, kEps);
    registry.layernorm_f32(src_x.data(), ln_w.data(), ln_b.data(), y_reg.data(), kVecLen, kEps);
    const float err = detail::max_abs_diff_f32(y_ref.data(), y_reg.data(), kVecLen);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      ref.layernorm_f32(src_x.data(), ln_w.data(), ln_b.data(), y_ref.data(), kVecLen, kEps);
      sink += static_cast<double>(y_ref[it % kVecLen]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      registry.layernorm_f32(src_x.data(), ln_w.data(), ln_b.data(), y_reg.data(), kVecLen, kEps);
      sink += static_cast<double>(y_reg[it % kVecLen]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p15_sink = sink;
    report.rows.push_back(detail::make_p15_row(
        "layernorm_f32",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-4f));
  }

  // 6. gelu_tanh_f32
  {
    std::vector<float> y_ref(kVecLen, 0.0f);
    std::vector<float> y_reg(kVecLen, 0.0f);
    ref.gelu_tanh_f32(src_x.data(), y_ref.data(), kVecLen);
    registry.gelu_tanh_f32(src_x.data(), y_reg.data(), kVecLen);
    const float err = detail::max_abs_diff_f32(y_ref.data(), y_reg.data(), kVecLen);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      ref.gelu_tanh_f32(src_x.data(), y_ref.data(), kVecLen);
      sink += static_cast<double>(y_ref[it % kVecLen]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      registry.gelu_tanh_f32(src_x.data(), y_reg.data(), kVecLen);
      sink += static_cast<double>(y_reg[it % kVecLen]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p15_sink = sink;
    report.rows.push_back(detail::make_p15_row(
        "gelu_tanh_f32",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-3f));
  }

  // 7. geglu_mul_f32
  {
    std::vector<float> y_ref(kVecLen, 0.0f);
    std::vector<float> y_reg(kVecLen, 0.0f);
    ref.geglu_mul_f32(src_x.data(), src_y.data(), y_ref.data(), kVecLen);
    registry.geglu_mul_f32(src_x.data(), src_y.data(), y_reg.data(), kVecLen);
    const float err = detail::max_abs_diff_f32(y_ref.data(), y_reg.data(), kVecLen);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      ref.geglu_mul_f32(src_x.data(), src_y.data(), y_ref.data(), kVecLen);
      sink += static_cast<double>(y_ref[it % kVecLen]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      registry.geglu_mul_f32(src_x.data(), src_y.data(), y_reg.data(), kVecLen);
      sink += static_cast<double>(y_reg[it % kVecLen]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p15_sink = sink;
    report.rows.push_back(detail::make_p15_row(
        "geglu_mul_f32",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-3f));
  }

  // 8. logits_temp_scale
  {
    std::vector<float> l_ref(src_x.begin(), src_x.begin() + static_cast<ptrdiff_t>(kVocabSize));
    std::vector<float> l_reg = l_ref;
    constexpr float kInvTemp = 1.0f / 0.8f;
    ref.logits_temp_scale(l_ref.data(), kVocabSize, kInvTemp);
    registry.logits_temp_scale(l_reg.data(), kVocabSize, kInvTemp);
    const float err = detail::max_abs_diff_f32(l_ref.data(), l_reg.data(), kVocabSize);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      std::copy_n(src_x.data(), kVocabSize, l_ref.data());
      ref.logits_temp_scale(l_ref.data(), kVocabSize, kInvTemp);
      sink += static_cast<double>(l_ref[it % kVocabSize]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      std::copy_n(src_x.data(), kVocabSize, l_reg.data());
      registry.logits_temp_scale(l_reg.data(), kVocabSize, kInvTemp);
      sink += static_cast<double>(l_reg[it % kVocabSize]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p15_sink = sink;
    report.rows.push_back(detail::make_p15_row(
        "logits_temp_scale",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-5f));
  }

  // 9. logits_threshold_filter
  {
    std::vector<uint32_t> idx_ref(kVocabSize, 0U);
    std::vector<uint32_t> idx_reg(kVocabSize, 0U);
    std::vector<float> val_ref(kVocabSize, 0.0f);
    std::vector<float> val_reg(kVocabSize, 0.0f);
    constexpr float kThreshold = 1.25f;
    const size_t c0 = ref.logits_threshold_filter(
        src_x.data(), kVocabSize, kThreshold, idx_ref.data(), val_ref.data());
    const size_t c1 = registry.logits_threshold_filter(
        src_x.data(), kVocabSize, kThreshold, idx_reg.data(), val_reg.data());
    float err = (c0 == c1) ? 0.0f : static_cast<float>(c0 > c1 ? c0 - c1 : c1 - c0);
    if (c0 == c1 && c0 > 0U) {
      err = std::max(err, detail::max_abs_diff_f32(val_ref.data(), val_reg.data(), c0));
      for (size_t i = 0U; i < c0; ++i) {
        if (idx_ref[i] != idx_reg[i]) {
          err = std::max(err, 1.0f);
          break;
        }
      }
    }
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      const size_t cnt = ref.logits_threshold_filter(
          src_x.data(), kVocabSize, kThreshold, idx_ref.data(), val_ref.data());
      sink += static_cast<double>(cnt);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      const size_t cnt = registry.logits_threshold_filter(
          src_x.data(), kVocabSize, kThreshold, idx_reg.data(), val_reg.data());
      sink += static_cast<double>(cnt);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p15_sink = sink;
    report.rows.push_back(detail::make_p15_row(
        "logits_threshold_filter",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-6f));
  }

  // 10. apply_rep_penalty
  {
    std::vector<uint32_t> token_ids(kPenaltyTokens, 0U);
    for (size_t i = 0U; i < kPenaltyTokens; ++i) {
      token_ids[i] = static_cast<uint32_t>((i * 53U + 17U) % kVocabSize);
    }
    std::vector<float> l_ref(src_x.begin(), src_x.begin() + static_cast<ptrdiff_t>(kVocabSize));
    std::vector<float> l_reg = l_ref;
    constexpr float kPenalty = 1.15f;
    constexpr float kInvPenalty = 1.0f / kPenalty;
    ref.apply_rep_penalty(l_ref.data(), token_ids.data(), kPenaltyTokens, kPenalty, kInvPenalty);
    registry.apply_rep_penalty(l_reg.data(), token_ids.data(), kPenaltyTokens, kPenalty, kInvPenalty);
    const float err = detail::max_abs_diff_f32(l_ref.data(), l_reg.data(), kVocabSize);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      std::copy_n(src_x.data(), kVocabSize, l_ref.data());
      ref.apply_rep_penalty(l_ref.data(), token_ids.data(), kPenaltyTokens, kPenalty, kInvPenalty);
      sink += static_cast<double>(l_ref[token_ids[it % kPenaltyTokens]]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      std::copy_n(src_x.data(), kVocabSize, l_reg.data());
      registry.apply_rep_penalty(l_reg.data(), token_ids.data(), kPenaltyTokens, kPenalty, kInvPenalty);
      sink += static_cast<double>(l_reg[token_ids[it % kPenaltyTokens]]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p15_sink = sink;
    report.rows.push_back(detail::make_p15_row(
        "apply_rep_penalty",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-5f));
  }

  return report;
}

[[nodiscard]] inline Phase15BenchReport run_phase15_asm_benchmark(
    uint32_t iterations = 200U) {
  return run_phase15_asm_benchmark(make_dispatch_registry_p15(), iterations);
}

[[nodiscard]] inline std::string format_phase15_asm_report(
    const Phase15BenchReport& report) {
  std::ostringstream os;
  os << "=== Phase 15 Model-Agnostic Generic ASM Dispatch Benchmark ===\n";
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

}  // namespace strata::glimmer::asm_dispatch_p15
