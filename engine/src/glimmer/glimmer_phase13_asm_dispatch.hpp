#pragma once
// ============================================================================
// Meta Muse Glimmer 1.5 30B — Phase 13 Master AVX-512 Assembly
// Auto-Dispatcher & Live ASM-vs-C++20 Benchmark Harness
//
// Namespace: strata::glimmer::asm_dispatch_p13
//
// Reuses:
//   - glimmer_phase11_asm_dispatch.hpp (CpuIsaCapabilities, detect_cpu_isa())
//   - glimmer_phase12_avx512_dispatch.hpp (SimdTier, resolve_simd_tier())
//
// Provides:
//   - extern "C" hooks (guarded by GLIMMER_HAVE_X86_64_ASM) for all 11
//     Phase 13 AVX-512 kernels:
//       1.  q3k_q8_dot_avx512          (110B BlockQ3_K x 8x36B BlockQ8_1)
//       2.  q6k_q8_dot_avx512          (210B BlockQ6_K x 8x36B BlockQ8_1)
//       3.  fwht128_inplace_avx512
//       4.  rope_neox_f32_avx512
//       5.  add_residual_rmsnorm_f32_avx512
//       6.  attn_score_d128_avx512
//       7.  attn_weighted_v_d128_avx512
//       8.  kv_quant_q8_d128_avx512
//       9.  softmax_inplace_avx512
//       10. bf16_to_f32_avx512
//       11. f32_to_bf16_avx512
//   - Complete portable C++20 scalar fallback implementations for all 11 kernels
//   - Phase13KernelRegistry & make_dispatch_registry_p13(bool allow_asm = true)
//   - run_phase13_asm_benchmark(uint32_t iterations = 200U)
//   - format_phase13_asm_report(const Phase13BenchReport&)
//
// Warning-clean under:
//   g++ -std=c++20 -O2 -Wall -Wextra -Wconversion -Werror
// ============================================================================

#include "glimmer_phase11_asm_dispatch.hpp"
#include "glimmer_phase12_avx512_dispatch.hpp"

#include <algorithm>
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

namespace strata::glimmer::asm_dispatch_p13 {

using asm_dispatch::CpuIsaCapabilities;
using asm_dispatch::detect_cpu_isa;
using asm_dispatch512::SimdTier;
using asm_dispatch512::resolve_simd_tier;

inline constexpr size_t kQ3KBlockElems = 256U;
inline constexpr size_t kQ3KBlockBytes = 110U;  // hmask[32] + qs[64] + scales[12] + fp16 d (2)
inline constexpr size_t kQ6KBlockElems = 256U;
inline constexpr size_t kQ6KBlockBytes = 210U;  // ql[128] + qh[64] + scales[16] + fp16 d (2)
inline constexpr size_t kQ8_1BlockElems = 32U;
inline constexpr size_t kQ8_1BlockBytes = 36U;  // fp16 d (2) + fp16 s (2) + int8_t qs[32]
inline constexpr size_t kQ8_1PerSuperBlock = 8U;
inline constexpr size_t kHeadDim = 128U;
inline constexpr size_t kKernelCount = 11U;

// ============================================================================
// 1. Optional extern "C" Phase 13 x86-64 AVX-512 Assembly Entry Points
// ============================================================================
#if defined(GLIMMER_HAVE_X86_64_ASM)
extern "C" {
float glimmer_asm_q3k_q8_dot_avx512(const void* w_q3k,
                                    const void* x_q8_1,
                                    size_t n_blocks);
float glimmer_asm_q6k_q8_dot_avx512(const void* w_q6k,
                                    const void* x_q8_1,
                                    size_t n_blocks);
void glimmer_asm_fwht128_inplace_avx512(float* x);
void glimmer_asm_rope_neox_f32_avx512(float* qk,
                                      const float* cos_tbl,
                                      const float* sin_tbl,
                                      size_t half_dim);
void glimmer_asm_add_residual_rmsnorm_f32_avx512(float* residual_inout,
                                                 const float* delta,
                                                 const float* weight,
                                                 float* norm_out,
                                                 size_t n,
                                                 float eps,
                                                 float weight_offset);
void glimmer_asm_attn_score_d128_avx512(const float* q,
                                        const float* k_cache,
                                        float* scores_out,
                                        size_t seq_len,
                                        float scale);
void glimmer_asm_attn_weighted_v_d128_avx512(const float* probs,
                                             const float* v_cache,
                                             float* out,
                                             size_t seq_len);
void glimmer_asm_kv_quant_q8_d128_avx512(const float* src,
                                         int8_t* q_out,
                                         float* scale_out);
void glimmer_asm_softmax_inplace_avx512(float* x, size_t n);
void glimmer_asm_bf16_to_f32_avx512(const uint16_t* src,
                                    float* dst,
                                    size_t n);
void glimmer_asm_f32_to_bf16_avx512(const float* src,
                                    uint16_t* dst,
                                    size_t n);
}
#endif

// ============================================================================
// 2. Helper Utilities
// ============================================================================
namespace detail {

inline uint32_t read_le_u32_unaligned(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8U) |
         (static_cast<uint32_t>(p[2]) << 16U) |
         (static_cast<uint32_t>(p[3]) << 24U);
}

inline float bf16_to_f32_bits(uint16_t b) noexcept {
  const uint32_t bits = static_cast<uint32_t>(b) << 16U;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

inline uint16_t f32_to_bf16_rne_bits(float v) noexcept {
  uint32_t bits = 0U;
  std::memcpy(&bits, &v, sizeof(bits));
  if ((bits & 0x7F800000U) == 0x7F800000U) {
    // Preserve Inf/NaN; force quiet NaN payload if non-zero mantissa.
    if ((bits & 0x007FFFFFU) != 0U) {
      return static_cast<uint16_t>((bits >> 16U) | 0x0040U);
    }
    return static_cast<uint16_t>(bits >> 16U);
  }
  const uint32_t lsb = (bits >> 16U) & 1U;
  const uint32_t rounding_bias = 0x00007FFFU + lsb;
  return static_cast<uint16_t>((bits + rounding_bias) >> 16U);
}

inline volatile double g_bench_p13_sink = 0.0;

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
// 3. Portable C++20 Scalar Reference Implementations (All 11 Phase 13 Kernels)
// ============================================================================

// 1. Q3_K (110B / 256 elems) x 8x Q8_1 (36B / 32 elems) dot product
inline float scalar_q3k_q8_dot(const void* w_q3k,
                               const void* x_q8_1,
                               size_t n_blocks) noexcept {
  if (w_q3k == nullptr || x_q8_1 == nullptr || n_blocks == 0U) {
    return 0.0f;
  }
  const auto* w_bytes = static_cast<const uint8_t*>(w_q3k);
  const auto* x_bytes = static_cast<const uint8_t*>(x_q8_1);
  double acc = 0.0;

  constexpr uint32_t kMask1 = 0x03030303U;
  constexpr uint32_t kMask2 = 0x0F0F0F0FU;

  for (size_t b = 0U; b < n_blocks; ++b) {
    const uint8_t* blk = w_bytes + b * kQ3KBlockBytes;
    const uint8_t* hmask = blk;
    const uint8_t* qs = blk + 32U;
    const uint8_t* sc_raw = blk + 96U;
    const float d_all = q8_fast::sanitize_f32(
        q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(blk + 108U)));

    const uint32_t aux0 = detail::read_le_u32_unaligned(sc_raw + 0U);
    const uint32_t aux1 = detail::read_le_u32_unaligned(sc_raw + 4U);
    const uint32_t aux2 = detail::read_le_u32_unaligned(sc_raw + 8U);
    const uint32_t swords[4] = {
        (aux0 & kMask2) | (((aux2 >> 0U) & kMask1) << 4U),
        (aux1 & kMask2) | (((aux2 >> 2U) & kMask1) << 4U),
        ((aux0 >> 4U) & kMask2) | (((aux2 >> 4U) & kMask1) << 4U),
        ((aux1 >> 4U) & kMask2) | (((aux2 >> 6U) & kMask1) << 4U),
    };

    double block_sum = 0.0;
    for (size_t q8_sub = 0U; q8_sub < kQ8_1PerSuperBlock; ++q8_sub) {
      const uint8_t* xb = x_bytes + (b * kQ8_1PerSuperBlock + q8_sub) * kQ8_1BlockBytes;
      const float dx = q8_fast::sanitize_f32(
          q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(xb)));

      int32_t sub_sumi = 0;
      for (size_t j = 0U; j < kQ8_1BlockElems; ++j) {
        const size_t e = q8_sub * kQ8_1BlockElems + j;
        const size_t is = e >> 4U;  // 0..15
        const int32_t scale_i =
            static_cast<int32_t>((swords[is >> 2U] >> ((is & 3U) * 8U)) & 0xFFU) - 32;

        const size_t half128 = e >> 7U;
        const size_t within128 = e & 127U;
        const uint32_t shift_q = static_cast<uint32_t>((within128 >> 5U) * 2U);
        const size_t q_off = half128 * 32U + (within128 & 31U);
        const uint8_t hm_bit = static_cast<uint8_t>(1U << (half128 * 4U + (within128 >> 5U)));

        const int32_t low2 = static_cast<int32_t>((qs[q_off] >> shift_q) & 3U);
        const int32_t high = ((hmask[q_off & 31U] & hm_bit) != 0U) ? 0 : 4;
        const int32_t w = low2 - high;
        const int32_t qx = static_cast<int32_t>(static_cast<int8_t>(xb[4U + j]));
        sub_sumi += scale_i * w * qx;
      }
      block_sum += static_cast<double>(dx) * static_cast<double>(sub_sumi);
    }
    acc += static_cast<double>(d_all) * block_sum;
  }
  return static_cast<float>(acc);
}

// 2. Q6_K (210B / 256 elems) x 8x Q8_1 (36B / 32 elems) dot product
inline float scalar_q6k_q8_dot(const void* w_q6k,
                               const void* x_q8_1,
                               size_t n_blocks) noexcept {
  if (w_q6k == nullptr || x_q8_1 == nullptr || n_blocks == 0U) {
    return 0.0f;
  }
  const auto* w_bytes = static_cast<const uint8_t*>(w_q6k);
  const auto* x_bytes = static_cast<const uint8_t*>(x_q8_1);
  double acc = 0.0;

  for (size_t b = 0U; b < n_blocks; ++b) {
    const uint8_t* blk = w_bytes + b * kQ6KBlockBytes;
    const uint8_t* ql_base = blk;
    const uint8_t* qh_base = blk + 128U;
    const auto* sc_base = reinterpret_cast<const int8_t*>(blk + 192U);
    const float d_all = q8_fast::sanitize_f32(
        q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(blk + 208U)));

    double block_sum = 0.0;
    for (size_t h = 0U; h < 2U; ++h) {
      const uint8_t* ql = ql_base + h * 64U;
      const uint8_t* qh = qh_base + h * 32U;
      const int8_t* sc = sc_base + h * 8U;
      const size_t x_base_sub = b * kQ8_1PerSuperBlock + h * 4U;

      float dx[4] = {};
      const uint8_t* xq[4] = {};
      for (size_t s = 0U; s < 4U; ++s) {
        const uint8_t* xb = x_bytes + (x_base_sub + s) * kQ8_1BlockBytes;
        dx[s] = q8_fast::sanitize_f32(
            q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(xb)));
        xq[s] = xb + 4U;
      }

      int32_t sumi[4] = {0, 0, 0, 0};
      for (size_t l = 0U; l < 32U; ++l) {
        const size_t is = l >> 4U;  // 0 or 1
        const int32_t q1 = static_cast<int32_t>(
            (ql[l] & 0x0FU) | (((qh[l] >> 0U) & 0x03U) << 4U)) - 32;
        const int32_t q2 = static_cast<int32_t>(
            (ql[l + 32U] & 0x0FU) | (((qh[l] >> 2U) & 0x03U) << 4U)) - 32;
        const int32_t q3 = static_cast<int32_t>(
            (ql[l] >> 4U) | (((qh[l] >> 4U) & 0x03U) << 4U)) - 32;
        const int32_t q4 = static_cast<int32_t>(
            (ql[l + 32U] >> 4U) | (((qh[l] >> 6U) & 0x03U) << 4U)) - 32;

        sumi[0] += static_cast<int32_t>(sc[is + 0U]) * q1 *
                   static_cast<int32_t>(static_cast<int8_t>(xq[0][l]));
        sumi[1] += static_cast<int32_t>(sc[is + 2U]) * q2 *
                   static_cast<int32_t>(static_cast<int8_t>(xq[1][l]));
        sumi[2] += static_cast<int32_t>(sc[is + 4U]) * q3 *
                   static_cast<int32_t>(static_cast<int8_t>(xq[2][l]));
        sumi[3] += static_cast<int32_t>(sc[is + 6U]) * q4 *
                   static_cast<int32_t>(static_cast<int8_t>(xq[3][l]));
      }
      for (size_t s = 0U; s < 4U; ++s) {
        block_sum += static_cast<double>(dx[s]) * static_cast<double>(sumi[s]);
      }
    }
    acc += static_cast<double>(d_all) * block_sum;
  }
  return static_cast<float>(acc);
}

// 3. In-place 128-point Fast Walsh-Hadamard Transform (scaled by 1/sqrt(128))
inline void scalar_fwht128_inplace_p13(float* x) noexcept {
  if (x == nullptr) {
    return;
  }
  asm_dispatch::scalar_fwht128_inplace(x);
}

// 4. NeoX-style RoPE apply
inline void scalar_rope_neox_f32(float* qk,
                                 const float* cos_tbl,
                                 const float* sin_tbl,
                                 size_t half_dim) noexcept {
  if (qk == nullptr || cos_tbl == nullptr || sin_tbl == nullptr || half_dim == 0U) {
    return;
  }
  asm_dispatch::scalar_rope_apply_f32(qk, cos_tbl, sin_tbl, half_dim);
}

// 5. Fused residual add + RMSNorm
inline void scalar_add_residual_rmsnorm_f32(float* residual_inout,
                                            const float* delta,
                                            const float* weight,
                                            float* norm_out,
                                            size_t n,
                                            float eps,
                                            float weight_offset) noexcept {
  if (residual_inout == nullptr || delta == nullptr || weight == nullptr ||
      norm_out == nullptr || n == 0U) {
    return;
  }
  double sum_sq = 0.0;
  for (size_t i = 0U; i < n; ++i) {
    const float r = residual_inout[i] + delta[i];
    residual_inout[i] = r;
    const double rd = static_cast<double>(r);
    sum_sq += rd * rd;
  }
  const float inv_rms = static_cast<float>(
      1.0 / std::sqrt(sum_sq / static_cast<double>(n) + static_cast<double>(eps)));
  for (size_t i = 0U; i < n; ++i) {
    norm_out[i] = residual_inout[i] * inv_rms * (weight[i] + weight_offset);
  }
}

// 6. Attention score Q * K^T * scale (head_dim = 128)
inline void scalar_attn_score_d128(const float* q,
                                   const float* k_cache,
                                   float* scores_out,
                                   size_t seq_len,
                                   float scale) noexcept {
  if (q == nullptr || k_cache == nullptr || scores_out == nullptr || seq_len == 0U) {
    return;
  }
  for (size_t t = 0U; t < seq_len; ++t) {
    const float* kt = k_cache + t * kHeadDim;
    double dot = 0.0;
    for (size_t d = 0U; d < kHeadDim; ++d) {
      dot += static_cast<double>(q[d]) * static_cast<double>(kt[d]);
    }
    scores_out[t] = static_cast<float>(dot * static_cast<double>(scale));
  }
}

// 7. Attention weighted value sum P * V (head_dim = 128)
inline void scalar_attn_weighted_v_d128(const float* probs,
                                        const float* v_cache,
                                        float* out,
                                        size_t seq_len) noexcept {
  if (probs == nullptr || v_cache == nullptr || out == nullptr) {
    return;
  }
  double acc[kHeadDim] = {};
  for (size_t t = 0U; t < seq_len; ++t) {
    const double p = static_cast<double>(probs[t]);
    const float* vt = v_cache + t * kHeadDim;
    for (size_t d = 0U; d < kHeadDim; ++d) {
      acc[d] += p * static_cast<double>(vt[d]);
    }
  }
  for (size_t d = 0U; d < kHeadDim; ++d) {
    out[d] = static_cast<float>(acc[d]);
  }
}

// 8. Symmetric per-head INT8 KV quantization (head_dim = 128)
inline void scalar_kv_quant_q8_d128(const float* src,
                                    int8_t* q_out,
                                    float* scale_out) noexcept {
  if (src == nullptr || q_out == nullptr || scale_out == nullptr) {
    return;
  }
  float amax = 0.0f;
  for (size_t d = 0U; d < kHeadDim; ++d) {
    const float v = std::isfinite(src[d]) ? std::fabs(src[d]) : 0.0f;
    if (v > amax) {
      amax = v;
    }
  }
  const float scale = amax / 127.0f;
  const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
  *scale_out = scale;
  for (size_t d = 0U; d < kHeadDim; ++d) {
    const float v = std::isfinite(src[d]) ? src[d] : 0.0f;
    const int32_t qi = static_cast<int32_t>(std::lrintf(v * inv_scale));
    q_out[d] = static_cast<int8_t>(std::clamp(qi, -127, 127));
  }
}

// 9. Numerically stable in-place softmax
inline void scalar_softmax_inplace(float* x, size_t n) noexcept {
  if (x == nullptr || n == 0U) {
    return;
  }
  float max_v = -std::numeric_limits<float>::infinity();
  for (size_t i = 0U; i < n; ++i) {
    if (std::isfinite(x[i]) && x[i] > max_v) {
      max_v = x[i];
    }
  }
  if (!std::isfinite(max_v)) {
    std::fill_n(x, n, 0.0f);
    return;
  }
  double sum = 0.0;
  for (size_t i = 0U; i < n; ++i) {
    const float e = std::isfinite(x[i]) ? std::exp(x[i] - max_v) : 0.0f;
    x[i] = std::isfinite(e) ? e : 0.0f;
    sum += static_cast<double>(x[i]);
  }
  const double inv_sum = (sum > 0.0 && std::isfinite(sum)) ? (1.0 / sum) : 0.0;
  for (size_t i = 0U; i < n; ++i) {
    x[i] = static_cast<float>(static_cast<double>(x[i]) * inv_sum);
  }
}

// 10. BF16 -> FP32 conversion
inline void scalar_bf16_to_f32(const uint16_t* src,
                               float* dst,
                               size_t n) noexcept {
  if (src == nullptr || dst == nullptr) {
    return;
  }
  for (size_t i = 0U; i < n; ++i) {
    dst[i] = detail::bf16_to_f32_bits(src[i]);
  }
}

// 11. FP32 -> BF16 conversion (RNE)
inline void scalar_f32_to_bf16(const float* src,
                               uint16_t* dst,
                               size_t n) noexcept {
  if (src == nullptr || dst == nullptr) {
    return;
  }
  for (size_t i = 0U; i < n; ++i) {
    dst[i] = detail::f32_to_bf16_rne_bits(src[i]);
  }
}

// ============================================================================
// 4. Phase 13 Kernel Registry & Auto-Dispatcher
// ============================================================================
struct Phase13KernelRegistry {
  float (*q3k_q8_dot)(const void*, const void*, size_t) = nullptr;
  float (*q6k_q8_dot)(const void*, const void*, size_t) = nullptr;
  void (*fwht128_inplace)(float*) = nullptr;
  void (*rope_neox_f32)(float*, const float*, const float*, size_t) = nullptr;
  void (*add_residual_rmsnorm_f32)(float*, const float*, const float*, float*,
                                   size_t, float, float) = nullptr;
  void (*attn_score_d128)(const float*, const float*, float*, size_t, float) = nullptr;
  void (*attn_weighted_v_d128)(const float*, const float*, float*, size_t) = nullptr;
  void (*kv_quant_q8_d128)(const float*, int8_t*, float*) = nullptr;
  void (*softmax_inplace)(float*, size_t) = nullptr;
  void (*bf16_to_f32)(const uint16_t*, float*, size_t) = nullptr;
  void (*f32_to_bf16)(const float*, uint16_t*, size_t) = nullptr;

  SimdTier tier = SimdTier::kScalarCpp20;
  bool using_asm = false;
  CpuIsaCapabilities caps{};
  const char* backend_name = "scalar_cpp20";
};

[[nodiscard]] inline Phase13KernelRegistry make_scalar_registry_p13(
    const CpuIsaCapabilities& caps = detect_cpu_isa()) noexcept {
  Phase13KernelRegistry reg{};
  reg.q3k_q8_dot = &scalar_q3k_q8_dot;
  reg.q6k_q8_dot = &scalar_q6k_q8_dot;
  reg.fwht128_inplace = &scalar_fwht128_inplace_p13;
  reg.rope_neox_f32 = &scalar_rope_neox_f32;
  reg.add_residual_rmsnorm_f32 = &scalar_add_residual_rmsnorm_f32;
  reg.attn_score_d128 = &scalar_attn_score_d128;
  reg.attn_weighted_v_d128 = &scalar_attn_weighted_v_d128;
  reg.kv_quant_q8_d128 = &scalar_kv_quant_q8_d128;
  reg.softmax_inplace = &scalar_softmax_inplace;
  reg.bf16_to_f32 = &scalar_bf16_to_f32;
  reg.f32_to_bf16 = &scalar_f32_to_bf16;
  reg.tier = SimdTier::kScalarCpp20;
  reg.using_asm = false;
  reg.caps = caps;
  reg.backend_name = asm_dispatch512::backend_cstr(SimdTier::kScalarCpp20);
  return reg;
}

[[nodiscard]] inline Phase13KernelRegistry make_dispatch_registry_p13(
    bool allow_asm = true,
    const CpuIsaCapabilities& caps = detect_cpu_isa()) noexcept {
  Phase13KernelRegistry reg = make_scalar_registry_p13(caps);
  const SimdTier resolved = resolve_simd_tier(allow_asm, caps);
#if defined(GLIMMER_HAVE_X86_64_ASM)
  if (resolved == SimdTier::kX86Avx512VnniBw) {
    reg.q3k_q8_dot = &glimmer_asm_q3k_q8_dot_avx512;
    reg.q6k_q8_dot = &glimmer_asm_q6k_q8_dot_avx512;
    reg.fwht128_inplace = &glimmer_asm_fwht128_inplace_avx512;
    reg.rope_neox_f32 = &glimmer_asm_rope_neox_f32_avx512;
    reg.add_residual_rmsnorm_f32 = &glimmer_asm_add_residual_rmsnorm_f32_avx512;
    reg.attn_score_d128 = &glimmer_asm_attn_score_d128_avx512;
    reg.attn_weighted_v_d128 = &glimmer_asm_attn_weighted_v_d128_avx512;
    reg.kv_quant_q8_d128 = &glimmer_asm_kv_quant_q8_d128_avx512;
    reg.softmax_inplace = &glimmer_asm_softmax_inplace_avx512;
    reg.bf16_to_f32 = &glimmer_asm_bf16_to_f32_avx512;
    reg.f32_to_bf16 = &glimmer_asm_f32_to_bf16_avx512;
    reg.tier = SimdTier::kX86Avx512VnniBw;
    reg.using_asm = true;
    reg.backend_name = "x86_64_avx512_p13_asm";
  } else if (resolved == SimdTier::kX86Avx2FmaF16c) {
    reg.fwht128_inplace = &asm_dispatch::glimmer_asm_fwht128_inplace_avx2;
    reg.rope_neox_f32 = &asm_dispatch::glimmer_asm_rope_apply_f32_avx2;
    reg.tier = SimdTier::kX86Avx2FmaF16c;
    reg.using_asm = true;
    reg.backend_name = "x86_64_avx2_p13_hybrid";
  }
#else
  (void)resolved;
#endif
  return reg;
}

// ============================================================================
// 5. Phase 13 Benchmark Harness & Report Formatter
// ============================================================================
struct Phase13BenchRow {
  std::string name;
  double cpp_us = 0.0;
  double reg_us = 0.0;
  double speedup = 0.0;
  float max_abs_err = 0.0f;
  float tol = 0.0f;
  bool passed = false;
};

struct Phase13BenchReport {
  SimdTier tier = SimdTier::kScalarCpp20;
  std::string backend_name;
  CpuIsaCapabilities caps{};
  uint32_t iterations = 0U;
  std::vector<Phase13BenchRow> rows;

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
inline Phase13BenchRow make_p13_row(const char* name,
                                    double cpp_us,
                                    double reg_us,
                                    float max_err,
                                    float tol) {
  Phase13BenchRow row{};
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

[[nodiscard]] inline Phase13BenchReport run_phase13_asm_benchmark(
    const Phase13KernelRegistry& registry,
    uint32_t iterations = 200U) {
  const uint32_t iters = std::max<uint32_t>(1U, iterations);
  const Phase13KernelRegistry ref = make_scalar_registry_p13(registry.caps);

  Phase13BenchReport report{};
  report.tier = registry.tier;
  report.backend_name = registry.backend_name ? registry.backend_name : "unknown";
  report.caps = registry.caps;
  report.iterations = iters;
  report.rows.reserve(kKernelCount);

  // Deterministic input fixtures sized to representative Glimmer shapes.
  constexpr size_t kSuperBlocks = 26U;  // 26 * 256 = 6656 (Glimmer hidden_size)
  constexpr size_t kQ8Blocks = kSuperBlocks * kQ8_1PerSuperBlock;  // 208
  constexpr size_t kNElems = kSuperBlocks * kQ3KBlockElems;         // 6656
  constexpr size_t kHalfDim = kHeadDim / 2U;                        // 64
  constexpr size_t kSeqLen = 256U;

  std::vector<float> src_x(kNElems);
  std::vector<float> src_w(kNElems);
  std::vector<float> src_delta(kNElems);
  for (size_t i = 0U; i < kNElems; ++i) {
    const float fi = static_cast<float>(i);
    src_x[i] = std::sin(fi * 0.013f) * 2.5f + std::cos(fi * 0.007f) * 0.5f;
    src_w[i] = std::cos(fi * 0.017f) * 1.25f;
    src_delta[i] = std::sin(fi * 0.023f) * 0.35f;
  }

  // Deterministic Q8_1 activations
  std::vector<uint8_t> x_q8_1(kQ8Blocks * kQ8_1BlockBytes, 0U);
  asm_dispatch::scalar_quantize_q8_1_row(src_x.data(), x_q8_1.data(), kQ8Blocks);

  // Deterministic Q3_K weights (110 B per super-block)
  std::vector<uint8_t> w_q3k(kSuperBlocks * kQ3KBlockBytes, 0U);
  for (size_t b = 0U; b < kSuperBlocks; ++b) {
    uint8_t* blk = w_q3k.data() + b * kQ3KBlockBytes;
    for (size_t i = 0U; i < 32U; ++i) {
      blk[i] = static_cast<uint8_t>((b * 37U + i * 19U + 0x5AU) & 0xFFU);
    }
    for (size_t i = 0U; i < 64U; ++i) {
      blk[32U + i] = static_cast<uint8_t>((b * 53U + i * 29U + 0xA5U) & 0xFFU);
    }
    for (size_t i = 0U; i < 12U; ++i) {
      blk[96U + i] = static_cast<uint8_t>((b * 17U + i * 13U + 0x33U) & 0xFFU);
    }
    const float d = 0.015f + 0.001f * static_cast<float>(b % 7U);
    q8_fast::write_le_u16(blk + 108U, q8_fast::fp32_to_fp16_rne_safe(d));
  }

  // Deterministic Q6_K weights (210 B per super-block)
  std::vector<uint8_t> w_q6k(kSuperBlocks * kQ6KBlockBytes, 0U);
  for (size_t b = 0U; b < kSuperBlocks; ++b) {
    uint8_t* blk = w_q6k.data() + b * kQ6KBlockBytes;
    for (size_t i = 0U; i < 128U; ++i) {
      blk[i] = static_cast<uint8_t>((b * 41U + i * 23U + 0x3CU) & 0xFFU);
    }
    for (size_t i = 0U; i < 64U; ++i) {
      blk[128U + i] = static_cast<uint8_t>((b * 19U + i * 31U + 0xC3U) & 0xFFU);
    }
    for (size_t i = 0U; i < 16U; ++i) {
      const int8_t sc = static_cast<int8_t>(static_cast<int>((b * 7U + i * 5U) % 31U) - 15);
      blk[192U + i] = static_cast<uint8_t>(sc);
    }
    const float d = 0.012f + 0.001f * static_cast<float>(b % 5U);
    q8_fast::write_le_u16(blk + 208U, q8_fast::fp32_to_fp16_rne_safe(d));
  }

  // 1. q3k_q8_dot
  {
    const float r0 = ref.q3k_q8_dot(w_q3k.data(), x_q8_1.data(), kSuperBlocks);
    const float r1 = registry.q3k_q8_dot(w_q3k.data(), x_q8_1.data(), kSuperBlocks);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(ref.q3k_q8_dot(w_q3k.data(), x_q8_1.data(), kSuperBlocks));
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(registry.q3k_q8_dot(w_q3k.data(), x_q8_1.data(), kSuperBlocks));
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p13_sink = sink;
    report.rows.push_back(detail::make_p13_row(
        "q3k_q8_dot",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        std::fabs(r0 - r1), 1e-1f));
  }

  // 2. q6k_q8_dot
  {
    const float r0 = ref.q6k_q8_dot(w_q6k.data(), x_q8_1.data(), kSuperBlocks);
    const float r1 = registry.q6k_q8_dot(w_q6k.data(), x_q8_1.data(), kSuperBlocks);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(ref.q6k_q8_dot(w_q6k.data(), x_q8_1.data(), kSuperBlocks));
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(registry.q6k_q8_dot(w_q6k.data(), x_q8_1.data(), kSuperBlocks));
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p13_sink = sink;
    report.rows.push_back(detail::make_p13_row(
        "q6k_q8_dot",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        std::fabs(r0 - r1), 1e-1f));
  }

  // 3. fwht128_inplace
  {
    std::vector<float> buf_ref(src_x.begin(), src_x.begin() + static_cast<std::ptrdiff_t>(kHeadDim));
    std::vector<float> buf_reg = buf_ref;
    ref.fwht128_inplace(buf_ref.data());
    registry.fwht128_inplace(buf_reg.data());
    const float err = detail::max_abs_diff_f32(buf_ref.data(), buf_reg.data(), kHeadDim);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      std::memcpy(buf_ref.data(), src_x.data(), kHeadDim * sizeof(float));
      ref.fwht128_inplace(buf_ref.data());
      sink += static_cast<double>(buf_ref[it & 127U]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      std::memcpy(buf_reg.data(), src_x.data(), kHeadDim * sizeof(float));
      registry.fwht128_inplace(buf_reg.data());
      sink += static_cast<double>(buf_reg[it & 127U]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p13_sink = sink;
    report.rows.push_back(detail::make_p13_row(
        "fwht128_inplace",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-4f));
  }

  // 4. rope_neox_f32
  {
    std::vector<float> cos_tbl(kHalfDim);
    std::vector<float> sin_tbl(kHalfDim);
    for (size_t i = 0U; i < kHalfDim; ++i) {
      const float angle = static_cast<float>(i) * 0.05f;
      cos_tbl[i] = std::cos(angle);
      sin_tbl[i] = std::sin(angle);
    }
    std::vector<float> qk_ref(src_x.begin(), src_x.begin() + static_cast<std::ptrdiff_t>(kHeadDim));
    std::vector<float> qk_reg = qk_ref;
    ref.rope_neox_f32(qk_ref.data(), cos_tbl.data(), sin_tbl.data(), kHalfDim);
    registry.rope_neox_f32(qk_reg.data(), cos_tbl.data(), sin_tbl.data(), kHalfDim);
    const float err = detail::max_abs_diff_f32(qk_ref.data(), qk_reg.data(), kHeadDim);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      std::memcpy(qk_ref.data(), src_x.data(), kHeadDim * sizeof(float));
      ref.rope_neox_f32(qk_ref.data(), cos_tbl.data(), sin_tbl.data(), kHalfDim);
      sink += static_cast<double>(qk_ref[it & 127U]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      std::memcpy(qk_reg.data(), src_x.data(), kHeadDim * sizeof(float));
      registry.rope_neox_f32(qk_reg.data(), cos_tbl.data(), sin_tbl.data(), kHalfDim);
      sink += static_cast<double>(qk_reg[it & 127U]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p13_sink = sink;
    report.rows.push_back(detail::make_p13_row(
        "rope_neox_f32",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-4f));
  }

  // 5. add_residual_rmsnorm_f32
  {
    std::vector<float> res_ref = src_x;
    std::vector<float> res_reg = src_x;
    std::vector<float> norm_ref(kNElems, 0.0f);
    std::vector<float> norm_reg(kNElems, 0.0f);
    ref.add_residual_rmsnorm_f32(
        res_ref.data(), src_delta.data(), src_w.data(), norm_ref.data(), kNElems, 1e-5f, 1.0f);
    registry.add_residual_rmsnorm_f32(
        res_reg.data(), src_delta.data(), src_w.data(), norm_reg.data(), kNElems, 1e-5f, 1.0f);
    const float err = std::max(
        detail::max_abs_diff_f32(res_ref.data(), res_reg.data(), kNElems),
        detail::max_abs_diff_f32(norm_ref.data(), norm_reg.data(), kNElems));
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      std::memcpy(res_ref.data(), src_x.data(), kNElems * sizeof(float));
      ref.add_residual_rmsnorm_f32(
          res_ref.data(), src_delta.data(), src_w.data(), norm_ref.data(), kNElems, 1e-5f, 1.0f);
      sink += static_cast<double>(norm_ref[it % kNElems]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      std::memcpy(res_reg.data(), src_x.data(), kNElems * sizeof(float));
      registry.add_residual_rmsnorm_f32(
          res_reg.data(), src_delta.data(), src_w.data(), norm_reg.data(), kNElems, 1e-5f, 1.0f);
      sink += static_cast<double>(norm_reg[it % kNElems]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p13_sink = sink;
    report.rows.push_back(detail::make_p13_row(
        "add_residual_rmsnorm_f32",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-4f));
  }

  // Shared attention fixtures (kSeqLen x 128)
  std::vector<float> q_vec(src_x.begin(), src_x.begin() + static_cast<std::ptrdiff_t>(kHeadDim));
  std::vector<float> k_cache(kSeqLen * kHeadDim);
  std::vector<float> v_cache(kSeqLen * kHeadDim);
  for (size_t i = 0U; i < k_cache.size(); ++i) {
    k_cache[i] = src_x[i % kNElems] * 0.5f;
    v_cache[i] = src_w[i % kNElems] * 0.5f;
  }
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

  // 6. attn_score_d128
  std::vector<float> scores_ref(kSeqLen, 0.0f);
  std::vector<float> scores_reg(kSeqLen, 0.0f);
  {
    ref.attn_score_d128(q_vec.data(), k_cache.data(), scores_ref.data(), kSeqLen, attn_scale);
    registry.attn_score_d128(q_vec.data(), k_cache.data(), scores_reg.data(), kSeqLen, attn_scale);
    const float err = detail::max_abs_diff_f32(scores_ref.data(), scores_reg.data(), kSeqLen);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      ref.attn_score_d128(q_vec.data(), k_cache.data(), scores_ref.data(), kSeqLen, attn_scale);
      sink += static_cast<double>(scores_ref[it % kSeqLen]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      registry.attn_score_d128(q_vec.data(), k_cache.data(), scores_reg.data(), kSeqLen, attn_scale);
      sink += static_cast<double>(scores_reg[it % kSeqLen]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p13_sink = sink;
    report.rows.push_back(detail::make_p13_row(
        "attn_score_d128",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-4f));
  }

  // Normalized probs for attn_weighted_v_d128
  std::vector<float> probs = scores_ref;
  scalar_softmax_inplace(probs.data(), kSeqLen);

  // 7. attn_weighted_v_d128
  {
    std::vector<float> out_ref(kHeadDim, 0.0f);
    std::vector<float> out_reg(kHeadDim, 0.0f);
    ref.attn_weighted_v_d128(probs.data(), v_cache.data(), out_ref.data(), kSeqLen);
    registry.attn_weighted_v_d128(probs.data(), v_cache.data(), out_reg.data(), kSeqLen);
    const float err = detail::max_abs_diff_f32(out_ref.data(), out_reg.data(), kHeadDim);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      ref.attn_weighted_v_d128(probs.data(), v_cache.data(), out_ref.data(), kSeqLen);
      sink += static_cast<double>(out_ref[it & 127U]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      registry.attn_weighted_v_d128(probs.data(), v_cache.data(), out_reg.data(), kSeqLen);
      sink += static_cast<double>(out_reg[it & 127U]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p13_sink = sink;
    report.rows.push_back(detail::make_p13_row(
        "attn_weighted_v_d128",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-4f));
  }

  // 8. kv_quant_q8_d128
  {
    std::vector<int8_t> q_ref(kHeadDim, 0);
    std::vector<int8_t> q_reg(kHeadDim, 0);
    float s_ref = 0.0f;
    float s_reg = 0.0f;
    ref.kv_quant_q8_d128(q_vec.data(), q_ref.data(), &s_ref);
    registry.kv_quant_q8_d128(q_vec.data(), q_reg.data(), &s_reg);
    float err = std::fabs(s_ref - s_reg);
    for (size_t d = 0U; d < kHeadDim; ++d) {
      const float vr = static_cast<float>(q_ref[d]) * s_ref;
      const float va = static_cast<float>(q_reg[d]) * s_reg;
      err = std::max(err, std::fabs(vr - va));
    }
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      ref.kv_quant_q8_d128(q_vec.data(), q_ref.data(), &s_ref);
      sink += static_cast<double>(q_ref[it & 127U]) + static_cast<double>(s_ref);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      registry.kv_quant_q8_d128(q_vec.data(), q_reg.data(), &s_reg);
      sink += static_cast<double>(q_reg[it & 127U]) + static_cast<double>(s_reg);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p13_sink = sink;
    report.rows.push_back(detail::make_p13_row(
        "kv_quant_q8_d128",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-2f));
  }

  // 9. softmax_inplace
  {
    std::vector<float> sm_ref = scores_ref;
    std::vector<float> sm_reg = scores_ref;
    ref.softmax_inplace(sm_ref.data(), kSeqLen);
    registry.softmax_inplace(sm_reg.data(), kSeqLen);
    const float err = detail::max_abs_diff_f32(sm_ref.data(), sm_reg.data(), kSeqLen);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      std::memcpy(sm_ref.data(), scores_ref.data(), kSeqLen * sizeof(float));
      ref.softmax_inplace(sm_ref.data(), kSeqLen);
      sink += static_cast<double>(sm_ref[it % kSeqLen]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      std::memcpy(sm_reg.data(), scores_ref.data(), kSeqLen * sizeof(float));
      registry.softmax_inplace(sm_reg.data(), kSeqLen);
      sink += static_cast<double>(sm_reg[it % kSeqLen]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p13_sink = sink;
    report.rows.push_back(detail::make_p13_row(
        "softmax_inplace",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-5f));
  }

  // Shared BF16 buffer
  std::vector<uint16_t> bf16_buf(kNElems, 0U);
  ref.f32_to_bf16(src_x.data(), bf16_buf.data(), kNElems);

  // 10. bf16_to_f32
  {
    std::vector<float> out_ref(kNElems, 0.0f);
    std::vector<float> out_reg(kNElems, 0.0f);
    ref.bf16_to_f32(bf16_buf.data(), out_ref.data(), kNElems);
    registry.bf16_to_f32(bf16_buf.data(), out_reg.data(), kNElems);
    const float err = detail::max_abs_diff_f32(out_ref.data(), out_reg.data(), kNElems);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      ref.bf16_to_f32(bf16_buf.data(), out_ref.data(), kNElems);
      sink += static_cast<double>(out_ref[it % kNElems]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      registry.bf16_to_f32(bf16_buf.data(), out_reg.data(), kNElems);
      sink += static_cast<double>(out_reg[it % kNElems]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p13_sink = sink;
    report.rows.push_back(detail::make_p13_row(
        "bf16_to_f32",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 0.0f));
  }

  // 11. f32_to_bf16
  {
    std::vector<uint16_t> out_ref(kNElems, 0U);
    std::vector<uint16_t> out_reg(kNElems, 0U);
    ref.f32_to_bf16(src_x.data(), out_ref.data(), kNElems);
    registry.f32_to_bf16(src_x.data(), out_reg.data(), kNElems);
    float err = 0.0f;
    for (size_t i = 0U; i < kNElems; ++i) {
      if (out_ref[i] != out_reg[i]) {
        const float d = std::fabs(
            detail::bf16_to_f32_bits(out_ref[i]) -
            detail::bf16_to_f32_bits(out_reg[i]));
        err = std::max(err, d);
      }
    }
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      ref.f32_to_bf16(src_x.data(), out_ref.data(), kNElems);
      sink += static_cast<double>(out_ref[it % kNElems]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      registry.f32_to_bf16(src_x.data(), out_reg.data(), kNElems);
      sink += static_cast<double>(out_reg[it % kNElems]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p13_sink = sink;
    report.rows.push_back(detail::make_p13_row(
        "f32_to_bf16",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-2f));
  }

  return report;
}

[[nodiscard]] inline Phase13BenchReport run_phase13_asm_benchmark(
    uint32_t iterations = 200U) {
  return run_phase13_asm_benchmark(make_dispatch_registry_p13(), iterations);
}

[[nodiscard]] inline std::string format_phase13_asm_report(
    const Phase13BenchReport& report) {
  std::ostringstream os;
  os << "=== Phase 13 Master AVX-512 Assembly Auto-Dispatch Benchmark ===\n";
  os << "Tier: " << asm_dispatch512::to_string(report.tier)
     << " | Backend: " << report.backend_name
     << " | Iterations: " << report.iterations << "\n";
  os << "ISA: AVX2=" << (report.caps.has_avx2 ? 1 : 0)
     << " FMA=" << (report.caps.has_fma ? 1 : 0)
     << " F16C=" << (report.caps.has_f16c ? 1 : 0)
     << " AVX-VNNI=" << (report.caps.has_avx_vnni ? 1 : 0)
     << " AVX512F=" << (report.caps.has_avx512f ? 1 : 0)
     << " AVX512-VNNI=" << (report.caps.has_avx512_vnni ? 1 : 0) << "\n";
  os << std::left << std::setw(26) << "Kernel"
     << std::right << std::setw(12) << "C++20 (us)"
     << std::setw(12) << "Reg (us)"
     << std::setw(10) << "Speedup"
     << std::setw(14) << "MaxAbsErr"
     << std::setw(8) << "Status" << "\n";
  os << std::string(82, '-') << "\n";

  for (const auto& row : report.rows) {
    os << std::left << std::setw(26) << row.name
       << std::right << std::fixed << std::setprecision(4)
       << std::setw(12) << row.cpp_us
       << std::setw(12) << row.reg_us
       << std::setprecision(2) << std::setw(9) << row.speedup << "x"
       << std::scientific << std::setprecision(2) << std::setw(14) << row.max_abs_err
       << std::setw(8) << (row.passed ? "PASS" : "FAIL") << "\n";
  }
  return os.str();
}

}  // namespace strata::glimmer::asm_dispatch_p13
