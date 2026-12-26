#pragma once
// ============================================================================
// Model-Agnostic Generic AVX-512 ASM Kernel Table & Phase 17 Master Dispatcher
//
// Namespace: strata::glimmer::asm_dispatch_p17
//
// IMPORTANT — Model-Agnostic Design:
//   Every kernel declared and implemented in this header is strictly
//   MODEL-AGNOSTIC: it accepts arbitrary dimensions, strides, sequence lengths,
//   head counts, and block/superblock counts with zero hardcoded model geometry.
//   Kernels are directly reusable across Llama, Qwen, Gemma, Mistral, and Muse
//   Glimmer.
//
// Reuses:
//   - glimmer_phase11_asm_dispatch.hpp (CpuIsaCapabilities, detect_cpu_isa())
//   - glimmer_phase12_avx512_dispatch.hpp (SimdTier, resolve_simd_tier())
//
// Provides:
//   - Exact ABI-compatible struct layouts:
//       * BlockIQ4NL (18 B)
//       * BlockQ4K   (144 B)
//       * BlockQ8_1  (36 B)
//   - extern "C" hooks (guarded by GLIMMER_HAVE_X86_64_ASM) for all 9
//     Phase 17 model-agnostic AVX-512 assembly kernels:
//       1. glimmer_asm_qknorm_heads_f32_avx512
//       2. glimmer_asm_gated_attn_sigmoid_mul_f32_avx512
//       3. glimmer_asm_swa_ring_kv_copy_f16_avx512
//       4. glimmer_asm_iq4nl_q8_dot_avx512
//       5. glimmer_asm_q4k_gemv_4row_avx512
//       6. glimmer_asm_minp_filter_f32_avx512
//       7. glimmer_asm_logits_lse_f32_avx512
//       8. glimmer_asm_gqa4_scores_d128_avx512
//       9. glimmer_asm_gqa4_weighted_v_d128_avx512
//   - Complete portable C++20 scalar fallback implementations for all 9 kernels
//   - Phase17GenericKernelRegistry
//   - make_scalar_registry_p17() / make_dispatch_registry_p17(bool allow_asm = true)
//   - run_phase17_asm_benchmark(const Phase17GenericKernelRegistry&, uint32_t iterations = 200U)
//   - format_phase17_asm_report(const Phase17BenchReport&)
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

namespace strata::glimmer::asm_dispatch_p17 {

using asm_dispatch::CpuIsaCapabilities;
using asm_dispatch::detect_cpu_isa;
using asm_dispatch512::SimdTier;
using asm_dispatch512::resolve_simd_tier;

// Generic block layout constants (model-agnostic GGML formats).
inline constexpr size_t kSuperBlockElems = 256U;
inline constexpr size_t kQ8_1BlockElems = 32U;
inline constexpr size_t kQ8_1BlockBytes = 36U;      // fp16 d (2) + fp16 s (2) + int8_t qs[32]
inline constexpr size_t kQ8_1PerSuperBlock = 8U;
inline constexpr size_t kQ8_1SuperBlockBytes = kQ8_1PerSuperBlock * kQ8_1BlockBytes;  // 288U

inline constexpr size_t kIQ4NLBlockElems = 32U;
inline constexpr size_t kIQ4NLBlockBytes = 18U;     // fp16 d (2) + uint8_t qs[16]
inline constexpr size_t kQ4KBlockBytes = 144U;      // fp16 d (2) + fp16 dmin (2) + scales[12] + qs[128]
inline constexpr size_t kGqa4GroupSize = 4U;
inline constexpr size_t kGqa4HeadDim = 128U;

inline constexpr size_t kKernelCount = 9U;

// Standard GGML IQ4_NL non-linear lookup table (16 entries).
inline constexpr std::array<int8_t, 16U> kvalues_iq4nl = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

// Exact packed ABI structs matching GGML / AVX-512 kernel layouts bit-for-bit.
struct BlockIQ4NL {
  uint16_t d_fp16;
  uint8_t qs[16];
};
static_assert(sizeof(BlockIQ4NL) == kIQ4NLBlockBytes, "BlockIQ4NL must be 18 bytes");
static_assert(offsetof(BlockIQ4NL, d_fp16) == 0U);
static_assert(offsetof(BlockIQ4NL, qs) == 2U);

struct BlockQ4K {
  uint16_t d_fp16;
  uint16_t dmin_fp16;
  uint8_t scales[12];
  uint8_t qs[128];
};
static_assert(sizeof(BlockQ4K) == kQ4KBlockBytes, "BlockQ4K must be 144 bytes");
static_assert(offsetof(BlockQ4K, d_fp16) == 0U);
static_assert(offsetof(BlockQ4K, dmin_fp16) == 2U);
static_assert(offsetof(BlockQ4K, scales) == 4U);
static_assert(offsetof(BlockQ4K, qs) == 16U);

struct BlockQ8_1 {
  uint16_t d_fp16;
  uint16_t s_fp16;
  int8_t qs[32];
};
static_assert(sizeof(BlockQ8_1) == kQ8_1BlockBytes, "BlockQ8_1 must be 36 bytes");
static_assert(offsetof(BlockQ8_1, d_fp16) == 0U);
static_assert(offsetof(BlockQ8_1, s_fp16) == 2U);
static_assert(offsetof(BlockQ8_1, qs) == 4U);

// ============================================================================
// 1. Optional extern "C" Phase 17 Model-Agnostic AVX-512 Assembly Entry Points
// ============================================================================
#if defined(GLIMMER_HAVE_X86_64_ASM)
extern "C" {
void glimmer_asm_qknorm_heads_f32_avx512(float* qk,
                                         const float* weight,
                                         size_t n_heads,
                                         size_t head_dim,
                                         float eps);
void glimmer_asm_gated_attn_sigmoid_mul_f32_avx512(const float* attn,
                                                   const float* gate,
                                                   float* out,
                                                   size_t n);
void glimmer_asm_swa_ring_kv_copy_f16_avx512(const uint16_t* src_kv,
                                             uint16_t* ring_buf,
                                             size_t slot_idx,
                                             size_t kv_dim);
float glimmer_asm_iq4nl_q8_dot_avx512(const void* w_iq4nl,
                                      const void* x_q8_1,
                                      size_t n_blocks);
void glimmer_asm_q4k_gemv_4row_avx512(const void* w_q4k_4rows,
                                      const void* x_q8_1,
                                      float* y_out4,
                                      size_t n_superblocks,
                                      size_t row_stride_bytes);
size_t glimmer_asm_minp_filter_f32_avx512(const float* logits,
                                          size_t vocab_size,
                                          float max_logit,
                                          float log_min_p,
                                          uint32_t* out_indices,
                                          float* out_values);
float glimmer_asm_logits_lse_f32_avx512(const float* logits,
                                        size_t vocab_size,
                                        float* out_max);
void glimmer_asm_gqa4_scores_d128_avx512(const float* q4,
                                         const float* k_cache,
                                         float* scores4,
                                         size_t seq_len,
                                         float scale);
void glimmer_asm_gqa4_weighted_v_d128_avx512(const float* probs4,
                                             const float* v_cache,
                                             float* out4,
                                             size_t seq_len);
}  // extern "C"
#endif

// ============================================================================
// 2. Helper Utilities
// ============================================================================
namespace detail {

inline volatile double g_bench_p17_sink = 0.0;

[[nodiscard]] inline uint16_t read_u16_le(const uint8_t* p) noexcept {
  uint16_t v = 0U;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

// Standard GGML 6-bit scale/min unpack helper for Q4_K.
inline void get_scale_min_k4(int j,
                             const uint8_t* q,
                             uint8_t& d,
                             uint8_t& m) noexcept {
  if (j < 4) {
    d = static_cast<uint8_t>(q[j] & 63U);
    m = static_cast<uint8_t>(q[j + 4] & 63U);
  } else {
    d = static_cast<uint8_t>((q[j + 4] & 0x0FU) | ((q[j - 4] >> 6U) << 4U));
    m = static_cast<uint8_t>((q[j + 4] >> 4U) | ((q[j] >> 6U) << 4U));
  }
}

[[nodiscard]] inline float q4k_q8_dot_single_row(const uint8_t* w_bytes,
                                                 const uint8_t* x_bytes,
                                                 size_t n_superblocks) noexcept {
  float total = 0.0f;
  for (size_t sb = 0U; sb < n_superblocks; ++sb) {
    BlockQ4K blk{};
    std::memcpy(&blk, w_bytes + sb * kQ4KBlockBytes, kQ4KBlockBytes);

    const float d_w = q8_fast::fp16_to_fp32_safe(blk.d_fp16);
    const float dmin_w = q8_fast::fp16_to_fp32_safe(blk.dmin_fp16);
    const uint8_t* x_sb = x_bytes + sb * kQ8_1SuperBlockBytes;

    float sb_d_acc = 0.0f;
    float sb_m_acc = 0.0f;
    for (int p = 0; p < 4; ++p) {
      const uint8_t* q_pair = blk.qs + p * 32;
      for (int half = 0; half < 2; ++half) {
        const int j = 2 * p + half;
        uint8_t sc = 0U;
        uint8_t m = 0U;
        get_scale_min_k4(j, blk.scales, sc, m);

        const uint8_t* xb = x_sb + static_cast<size_t>(j) * kQ8_1BlockBytes;
        const float d_x = q8_fast::fp16_to_fp32_safe(read_u16_le(xb));
        const auto* xq = reinterpret_cast<const int8_t*>(xb + 4U);

        int32_t dot = 0;
        int32_t sum_x = 0;
        for (int l = 0; l < 32; ++l) {
          const int32_t q4 = (half == 0)
                                 ? static_cast<int32_t>(q_pair[l] & 0x0FU)
                                 : static_cast<int32_t>(q_pair[l] >> 4U);
          const int32_t xv = static_cast<int32_t>(xq[l]);
          dot += q4 * xv;
          sum_x += xv;
        }
        sb_d_acc += d_x * static_cast<float>(static_cast<int32_t>(sc) * dot);
        sb_m_acc += d_x * static_cast<float>(static_cast<int32_t>(m) * sum_x);
      }
    }
    total += d_w * sb_d_acc - dmin_w * sb_m_acc;
  }
  return total;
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
// 3. Portable C++20 Scalar Reference Implementations (All 9 Phase 17 Kernels)
// ============================================================================

inline void scalar_qknorm_heads_f32(float* qk,
                                    const float* weight,
                                    size_t n_heads,
                                    size_t head_dim,
                                    float eps) noexcept {
  if (qk == nullptr || weight == nullptr || n_heads == 0U || head_dim == 0U) {
    return;
  }
  const double inv_dim = 1.0 / static_cast<double>(head_dim);
  for (size_t h = 0U; h < n_heads; ++h) {
    float* row = qk + h * head_dim;
    double sum_sq = 0.0;
    for (size_t d = 0U; d < head_dim; ++d) {
      const double v = static_cast<double>(row[d]);
      sum_sq += v * v;
    }
    const float inv_rms =
        static_cast<float>(1.0 / std::sqrt(sum_sq * inv_dim + static_cast<double>(eps)));
    for (size_t d = 0U; d < head_dim; ++d) {
      row[d] = (row[d] * inv_rms) * weight[d];
    }
  }
}

inline void scalar_gated_attn_sigmoid_mul_f32(const float* attn,
                                              const float* gate,
                                              float* out,
                                              size_t n) noexcept {
  if (attn == nullptr || gate == nullptr || out == nullptr || n == 0U) {
    return;
  }
  for (size_t i = 0U; i < n; ++i) {
    const float sig = 1.0f / (1.0f + std::exp(-gate[i]));
    out[i] = attn[i] * sig;
  }
}

inline void scalar_swa_ring_kv_copy_f16(const uint16_t* src_kv,
                                        uint16_t* ring_buf,
                                        size_t slot_idx,
                                        size_t kv_dim) noexcept {
  if (src_kv == nullptr || ring_buf == nullptr || kv_dim == 0U) {
    return;
  }
  uint16_t* dst = ring_buf + slot_idx * kv_dim;
  std::memcpy(dst, src_kv, kv_dim * sizeof(uint16_t));
}

inline float scalar_iq4nl_q8_dot(const void* w_iq4nl,
                                 const void* x_q8_1,
                                 size_t n_blocks) noexcept {
  if (w_iq4nl == nullptr || x_q8_1 == nullptr || n_blocks == 0U) {
    return 0.0f;
  }
  const auto* w_bytes = static_cast<const uint8_t*>(w_iq4nl);
  const auto* x_bytes = static_cast<const uint8_t*>(x_q8_1);

  float acc = 0.0f;
  for (size_t b = 0U; b < n_blocks; ++b) {
    const uint8_t* wb = w_bytes + b * kIQ4NLBlockBytes;
    const uint8_t* xb = x_bytes + b * kQ8_1BlockBytes;

    const float d0 = q8_fast::fp16_to_fp32_safe(detail::read_u16_le(wb));
    const uint8_t* qs = wb + 2U;

    const float d1 = q8_fast::fp16_to_fp32_safe(detail::read_u16_le(xb));
    const auto* xq = reinterpret_cast<const int8_t*>(xb + 4U);

    int32_t sumi = 0;
    for (size_t j = 0U; j < 16U; ++j) {
      const uint8_t packed = qs[j];
      const int32_t q0 = static_cast<int32_t>(kvalues_iq4nl[packed & 0x0FU]);
      const int32_t q1 = static_cast<int32_t>(kvalues_iq4nl[packed >> 4U]);
      sumi += q0 * static_cast<int32_t>(xq[j]);
      sumi += q1 * static_cast<int32_t>(xq[j + 16U]);
    }
    acc += d0 * d1 * static_cast<float>(sumi);
  }
  return acc;
}

inline void scalar_q4k_gemv_4row(const void* w_q4k_4rows,
                                 const void* x_q8_1,
                                 float* y_out4,
                                 size_t n_superblocks,
                                 size_t row_stride_bytes) noexcept {
  if (y_out4 == nullptr) {
    return;
  }
  if (w_q4k_4rows == nullptr || x_q8_1 == nullptr || n_superblocks == 0U) {
    y_out4[0] = 0.0f;
    y_out4[1] = 0.0f;
    y_out4[2] = 0.0f;
    y_out4[3] = 0.0f;
    return;
  }
  const auto* w_base = static_cast<const uint8_t*>(w_q4k_4rows);
  const auto* x_base = static_cast<const uint8_t*>(x_q8_1);
  for (size_t r = 0U; r < 4U; ++r) {
    const uint8_t* w_row = w_base + r * row_stride_bytes;
    y_out4[r] = detail::q4k_q8_dot_single_row(w_row, x_base, n_superblocks);
  }
}

inline size_t scalar_minp_filter_f32(const float* logits,
                                     size_t vocab_size,
                                     float max_logit,
                                     float log_min_p,
                                     uint32_t* out_indices,
                                     float* out_values) noexcept {
  if (logits == nullptr || vocab_size == 0U) {
    return 0U;
  }
  const float threshold = max_logit + log_min_p;
  size_t count = 0U;
  for (size_t i = 0U; i < vocab_size; ++i) {
    const float v = logits[i];
    if (v >= threshold) {
      if (out_indices != nullptr) {
        out_indices[count] = static_cast<uint32_t>(i);
      }
      if (out_values != nullptr) {
        out_values[count] = v;
      }
      ++count;
    }
  }
  return count;
}

inline float scalar_logits_lse_f32(const float* logits,
                                   size_t vocab_size,
                                   float* out_max) noexcept {
  if (logits == nullptr || vocab_size == 0U) {
    if (out_max != nullptr) {
      *out_max = -std::numeric_limits<float>::infinity();
    }
    return 0.0f;
  }
  float max_logit = -std::numeric_limits<float>::infinity();
  for (size_t i = 0U; i < vocab_size; ++i) {
    if (std::isfinite(logits[i]) && logits[i] > max_logit) {
      max_logit = logits[i];
    }
  }
  if (!std::isfinite(max_logit)) {
    if (out_max != nullptr) *out_max = -std::numeric_limits<float>::infinity();
    return 0.0f;
  }
  if (out_max != nullptr) {
    *out_max = max_logit;
  }
  double sum_exp = 0.0;
  for (size_t i = 0U; i < vocab_size; ++i) {
    if (std::isfinite(logits[i])) {
      sum_exp += static_cast<double>(std::exp(logits[i] - max_logit));
    }
  }
  return std::isfinite(sum_exp) ? static_cast<float>(sum_exp) : 0.0f;
}

inline void scalar_gqa4_scores_d128(const float* q4,
                                    const float* k_cache,
                                    float* scores4,
                                    size_t seq_len,
                                    float scale) noexcept {
  if (q4 == nullptr || k_cache == nullptr || scores4 == nullptr || seq_len == 0U) {
    return;
  }
  for (size_t h = 0U; h < kGqa4GroupSize; ++h) {
    const float* q = q4 + h * kGqa4HeadDim;
    float* s_row = scores4 + h * seq_len;
    for (size_t t = 0U; t < seq_len; ++t) {
      const float* k = k_cache + t * kGqa4HeadDim;
      double acc = 0.0;
      for (size_t d = 0U; d < kGqa4HeadDim; ++d) {
        acc += static_cast<double>(q[d]) * static_cast<double>(k[d]);
      }
      s_row[t] = static_cast<float>(acc) * scale;
    }
  }
}

inline void scalar_gqa4_weighted_v_d128(const float* probs4,
                                        const float* v_cache,
                                        float* out4,
                                        size_t seq_len) noexcept {
  if (probs4 == nullptr || v_cache == nullptr || out4 == nullptr) {
    return;
  }
  for (size_t h = 0U; h < kGqa4GroupSize; ++h) {
    const float* p_row = probs4 + h * seq_len;
    float* out = out4 + h * kGqa4HeadDim;
    std::fill_n(out, kGqa4HeadDim, 0.0f);
    for (size_t t = 0U; t < seq_len; ++t) {
      const float p = p_row[t];
      const float* v = v_cache + t * kGqa4HeadDim;
      for (size_t d = 0U; d < kGqa4HeadDim; ++d) {
        out[d] += p * v[d];
      }
    }
  }
}

// ============================================================================
// 4. Phase 17 Generic Kernel Registry & Master Runtime Dispatcher
// ============================================================================
struct Phase17GenericKernelRegistry {
  void (*qknorm_heads_f32)(float*, const float*, size_t, size_t, float) = nullptr;
  void (*gated_attn_sigmoid_mul_f32)(const float*, const float*, float*, size_t) = nullptr;
  void (*swa_ring_kv_copy_f16)(const uint16_t*, uint16_t*, size_t, size_t) = nullptr;
  float (*iq4nl_q8_dot)(const void*, const void*, size_t) = nullptr;
  void (*q4k_gemv_4row)(const void*, const void*, float*, size_t, size_t) = nullptr;
  size_t (*minp_filter_f32)(const float*, size_t, float, float, uint32_t*, float*) = nullptr;
  float (*logits_lse_f32)(const float*, size_t, float*) = nullptr;
  void (*gqa4_scores_d128)(const float*, const float*, float*, size_t, float) = nullptr;
  void (*gqa4_weighted_v_d128)(const float*, const float*, float*, size_t) = nullptr;

  SimdTier tier = SimdTier::kScalarCpp20;
  bool using_asm = false;
  CpuIsaCapabilities caps{};
  const char* backend_name = "scalar_cpp20";
};

[[nodiscard]] inline Phase17GenericKernelRegistry make_scalar_registry_p17(
    const CpuIsaCapabilities& caps = detect_cpu_isa()) noexcept {
  Phase17GenericKernelRegistry reg{};
  reg.qknorm_heads_f32 = &scalar_qknorm_heads_f32;
  reg.gated_attn_sigmoid_mul_f32 = &scalar_gated_attn_sigmoid_mul_f32;
  reg.swa_ring_kv_copy_f16 = &scalar_swa_ring_kv_copy_f16;
  reg.iq4nl_q8_dot = &scalar_iq4nl_q8_dot;
  reg.q4k_gemv_4row = &scalar_q4k_gemv_4row;
  reg.minp_filter_f32 = &scalar_minp_filter_f32;
  reg.logits_lse_f32 = &scalar_logits_lse_f32;
  reg.gqa4_scores_d128 = &scalar_gqa4_scores_d128;
  reg.gqa4_weighted_v_d128 = &scalar_gqa4_weighted_v_d128;
  reg.tier = SimdTier::kScalarCpp20;
  reg.using_asm = false;
  reg.caps = caps;
  reg.backend_name = asm_dispatch512::backend_cstr(SimdTier::kScalarCpp20);
  return reg;
}

[[nodiscard]] inline Phase17GenericKernelRegistry make_dispatch_registry_p17(
    bool allow_asm = true,
    const CpuIsaCapabilities& caps = detect_cpu_isa()) noexcept {
  Phase17GenericKernelRegistry reg = make_scalar_registry_p17(caps);
  const SimdTier resolved = resolve_simd_tier(allow_asm, caps);
#if defined(GLIMMER_HAVE_X86_64_ASM)
  if (resolved == SimdTier::kX86Avx512VnniBw) {
    reg.qknorm_heads_f32 = &glimmer_asm_qknorm_heads_f32_avx512;
    reg.gated_attn_sigmoid_mul_f32 = &glimmer_asm_gated_attn_sigmoid_mul_f32_avx512;
    reg.swa_ring_kv_copy_f16 = &glimmer_asm_swa_ring_kv_copy_f16_avx512;
    reg.iq4nl_q8_dot = &glimmer_asm_iq4nl_q8_dot_avx512;
    reg.q4k_gemv_4row = &glimmer_asm_q4k_gemv_4row_avx512;
    reg.minp_filter_f32 = &glimmer_asm_minp_filter_f32_avx512;
    reg.logits_lse_f32 = &glimmer_asm_logits_lse_f32_avx512;
    reg.gqa4_scores_d128 = &glimmer_asm_gqa4_scores_d128_avx512;
    reg.gqa4_weighted_v_d128 = &glimmer_asm_gqa4_weighted_v_d128_avx512;
    reg.tier = SimdTier::kX86Avx512VnniBw;
    reg.using_asm = true;
    reg.backend_name = "x86_64_avx512_p17_generic_asm";
  } else if (resolved == SimdTier::kX86Avx2FmaF16c) {
    // No Phase 17 AVX2-specific assembly routines linked; retain scalar fallbacks.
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
// 5. Phase 17 Benchmark Harness & Report Formatter
// ============================================================================
struct Phase17BenchRow {
  std::string name;
  double cpp_us = 0.0;
  double reg_us = 0.0;
  double speedup = 0.0;
  float max_abs_err = 0.0f;
  float tol = 0.0f;
  bool passed = false;
};

struct Phase17BenchReport {
  SimdTier tier = SimdTier::kScalarCpp20;
  std::string backend_name;
  CpuIsaCapabilities caps{};
  uint32_t iterations = 0U;
  std::vector<Phase17BenchRow> rows;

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
inline Phase17BenchRow make_p17_row(const char* name,
                                    double cpp_us,
                                    double reg_us,
                                    float max_err,
                                    float tol) {
  Phase17BenchRow row{};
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

[[nodiscard]] inline Phase17BenchReport run_phase17_asm_benchmark(
    const Phase17GenericKernelRegistry& registry,
    uint32_t iterations = 200U) {
  const uint32_t iters = std::max<uint32_t>(1U, iterations);
  const Phase17GenericKernelRegistry ref = make_scalar_registry_p17(registry.caps);

  Phase17BenchReport report{};
  report.tier = registry.tier;
  report.backend_name = registry.backend_name ? registry.backend_name : "unknown";
  report.caps = registry.caps;
  report.iterations = iters;
  report.rows.reserve(kKernelCount);

  // Generic deterministic fixtures (non-model-specific dimensions).
  constexpr size_t kSuperBlocks = 8U;                              // 2048 elems
  constexpr size_t kQ8Blocks = kSuperBlocks * kQ8_1PerSuperBlock;  // 64 blocks
  constexpr size_t kVecLen = kSuperBlocks * kSuperBlockElems;      // 2048 elems
  constexpr size_t kHeads = 8U;
  constexpr size_t kHeadDim = 128U;
  constexpr size_t kKvDim = 256U;
  constexpr size_t kRingSlots = 16U;
  constexpr size_t kSlotIdx = 5U;
  constexpr size_t kVocabSize = 4096U;
  constexpr size_t kSeqLen = 128U;
  constexpr size_t kRowStrideBytes = kSuperBlocks * kQ4KBlockBytes;

  std::vector<float> src_a(kVecLen);
  std::vector<float> src_b(kVecLen);
  for (size_t i = 0U; i < kVecLen; ++i) {
    const float fi = static_cast<float>(i);
    src_a[i] = std::sin(fi * 0.017f) * 2.1f + std::cos(fi * 0.013f) * 0.7f;
    src_b[i] = std::cos(fi * 0.019f) * 1.8f - std::sin(fi * 0.007f) * 0.5f;
  }

  std::vector<uint8_t> x_q8_1(kQ8Blocks * kQ8_1BlockBytes, 0U);
  asm_dispatch::scalar_quantize_q8_1_row(src_a.data(), x_q8_1.data(), kQ8Blocks);

  // IQ4_NL fixture.
  std::vector<uint8_t> w_iq4nl(kQ8Blocks * kIQ4NLBlockBytes, 0U);
  for (size_t b = 0U; b < kQ8Blocks; ++b) {
    uint8_t* p = w_iq4nl.data() + b * kIQ4NLBlockBytes;
    const uint16_t d_h = q8_fast::fp32_to_fp16_rne_safe(
        0.015625f + 0.001f * static_cast<float>(b % 7U));
    q8_fast::write_le_u16(p, d_h);
    for (size_t i = 0U; i < 16U; ++i) {
      p[2U + i] = static_cast<uint8_t>((b * 37U + i * 53U + 11U) & 0xFFU);
    }
  }

  // Q4_K 4-row fixture.
  std::vector<uint8_t> w_q4k_4(4U * kRowStrideBytes, 0U);
  for (size_t r = 0U; r < 4U; ++r) {
    for (size_t sb = 0U; sb < kSuperBlocks; ++sb) {
      uint8_t* p = w_q4k_4.data() + r * kRowStrideBytes + sb * kQ4KBlockBytes;
      const uint16_t d_h = q8_fast::fp32_to_fp16_rne_safe(
          0.02f + 0.002f * static_cast<float>((r + sb) % 5U));
      const uint16_t dmin_h = q8_fast::fp32_to_fp16_rne_safe(
          0.01f + 0.001f * static_cast<float>((r * 3U + sb) % 4U));
      q8_fast::write_le_u16(p, d_h);
      q8_fast::write_le_u16(p + 2U, dmin_h);
      for (size_t i = 0U; i < 12U; ++i) {
        p[4U + i] = static_cast<uint8_t>((r * 19U + sb * 29U + i * 43U + 7U) & 0xFFU);
      }
      for (size_t i = 0U; i < 128U; ++i) {
        p[16U + i] = static_cast<uint8_t>((r * 61U + sb * 17U + i * 31U + 5U) & 0xFFU);
      }
    }
  }

  // SWA KV ring fixture.
  std::vector<uint16_t> src_kv(kKvDim, 0U);
  for (size_t i = 0U; i < kKvDim; ++i) {
    src_kv[i] = q8_fast::fp32_to_fp16_rne_safe(std::sin(static_cast<float>(i) * 0.03f));
  }

  // Logits fixture.
  std::vector<float> logits(kVocabSize, 0.0f);
  float max_logit = -std::numeric_limits<float>::infinity();
  for (size_t i = 0U; i < kVocabSize; ++i) {
    const float v = std::sin(static_cast<float>(i) * 0.011f) * 6.0f +
                    std::cos(static_cast<float>(i) * 0.003f) * 3.0f;
    logits[i] = v;
    if (v > max_logit) {
      max_logit = v;
    }
  }

  // GQA-4 fixtures.
  std::vector<float> q4(kGqa4GroupSize * kGqa4HeadDim, 0.0f);
  std::vector<float> k_cache(kSeqLen * kGqa4HeadDim, 0.0f);
  std::vector<float> v_cache(kSeqLen * kGqa4HeadDim, 0.0f);
  for (size_t i = 0U; i < q4.size(); ++i) {
    q4[i] = std::sin(static_cast<float>(i) * 0.021f) * 0.9f;
  }
  for (size_t i = 0U; i < k_cache.size(); ++i) {
    k_cache[i] = std::cos(static_cast<float>(i) * 0.013f) * 0.8f;
    v_cache[i] = std::sin(static_cast<float>(i) * 0.017f) * 0.7f;
  }

  // 1. qknorm_heads_f32
  {
    std::vector<float> qk_base(src_a.begin(), src_a.begin() + static_cast<std::ptrdiff_t>(kHeads * kHeadDim));
    std::vector<float> w(kHeadDim, 1.0f);
    for (size_t i = 0U; i < kHeadDim; ++i) {
      w[i] = 0.8f + 0.4f * std::sin(static_cast<float>(i) * 0.05f);
    }
    std::vector<float> qk_ref = qk_base;
    std::vector<float> qk_reg = qk_base;
    ref.qknorm_heads_f32(qk_ref.data(), w.data(), kHeads, kHeadDim, 1e-5f);
    registry.qknorm_heads_f32(qk_reg.data(), w.data(), kHeads, kHeadDim, 1e-5f);
    const float err = detail::max_abs_diff_f32(qk_ref.data(), qk_reg.data(), qk_base.size());
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      std::copy_n(qk_base.data(), qk_base.size(), qk_ref.data());
      ref.qknorm_heads_f32(qk_ref.data(), w.data(), kHeads, kHeadDim, 1e-5f);
      sink += static_cast<double>(qk_ref[it % qk_ref.size()]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      std::copy_n(qk_base.data(), qk_base.size(), qk_reg.data());
      registry.qknorm_heads_f32(qk_reg.data(), w.data(), kHeads, kHeadDim, 1e-5f);
      sink += static_cast<double>(qk_reg[it % qk_reg.size()]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p17_sink = sink;
    report.rows.push_back(detail::make_p17_row(
        "qknorm_heads_f32",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-5f));
  }

  // 2. gated_attn_sigmoid_mul_f32
  {
    std::vector<float> o_ref(kVecLen, 0.0f);
    std::vector<float> o_reg(kVecLen, 0.0f);
    ref.gated_attn_sigmoid_mul_f32(src_a.data(), src_b.data(), o_ref.data(), kVecLen);
    registry.gated_attn_sigmoid_mul_f32(src_a.data(), src_b.data(), o_reg.data(), kVecLen);
    const float err = detail::max_abs_diff_f32(o_ref.data(), o_reg.data(), kVecLen);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      ref.gated_attn_sigmoid_mul_f32(src_a.data(), src_b.data(), o_ref.data(), kVecLen);
      sink += static_cast<double>(o_ref[it % kVecLen]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      registry.gated_attn_sigmoid_mul_f32(src_a.data(), src_b.data(), o_reg.data(), kVecLen);
      sink += static_cast<double>(o_reg[it % kVecLen]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p17_sink = sink;
    report.rows.push_back(detail::make_p17_row(
        "gated_attn_sigmoid_mul_f32",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-5f));
  }

  // 3. swa_ring_kv_copy_f16
  {
    std::vector<uint16_t> ring_ref(kRingSlots * kKvDim, 0U);
    std::vector<uint16_t> ring_reg(kRingSlots * kKvDim, 0U);
    ref.swa_ring_kv_copy_f16(src_kv.data(), ring_ref.data(), kSlotIdx, kKvDim);
    registry.swa_ring_kv_copy_f16(src_kv.data(), ring_reg.data(), kSlotIdx, kKvDim);
    float err = 0.0f;
    for (size_t i = 0U; i < ring_ref.size(); ++i) {
      if (ring_ref[i] != ring_reg[i]) {
        err = 1.0f;
        break;
      }
    }
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      ref.swa_ring_kv_copy_f16(src_kv.data(), ring_ref.data(), it % kRingSlots, kKvDim);
      sink += static_cast<double>(ring_ref[it % ring_ref.size()]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      registry.swa_ring_kv_copy_f16(src_kv.data(), ring_reg.data(), it % kRingSlots, kKvDim);
      sink += static_cast<double>(ring_reg[it % ring_reg.size()]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p17_sink = sink;
    report.rows.push_back(detail::make_p17_row(
        "swa_ring_kv_copy_f16",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 0.0f));
  }

  // 4. iq4nl_q8_dot
  {
    const float r0 = ref.iq4nl_q8_dot(w_iq4nl.data(), x_q8_1.data(), kQ8Blocks);
    const float r1 = registry.iq4nl_q8_dot(w_iq4nl.data(), x_q8_1.data(), kQ8Blocks);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(ref.iq4nl_q8_dot(w_iq4nl.data(), x_q8_1.data(), kQ8Blocks));
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(registry.iq4nl_q8_dot(w_iq4nl.data(), x_q8_1.data(), kQ8Blocks));
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p17_sink = sink;
    report.rows.push_back(detail::make_p17_row(
        "iq4nl_q8_dot",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        std::fabs(r0 - r1), 1e-1f));
  }

  // 5. q4k_gemv_4row
  {
    std::array<float, 4U> y_ref{};
    std::array<float, 4U> y_reg{};
    ref.q4k_gemv_4row(w_q4k_4.data(), x_q8_1.data(), y_ref.data(), kSuperBlocks, kRowStrideBytes);
    registry.q4k_gemv_4row(w_q4k_4.data(), x_q8_1.data(), y_reg.data(), kSuperBlocks, kRowStrideBytes);
    const float err = detail::max_abs_diff_f32(y_ref.data(), y_reg.data(), 4U);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      ref.q4k_gemv_4row(w_q4k_4.data(), x_q8_1.data(), y_ref.data(), kSuperBlocks, kRowStrideBytes);
      sink += static_cast<double>(y_ref[it & 3U]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      registry.q4k_gemv_4row(w_q4k_4.data(), x_q8_1.data(), y_reg.data(), kSuperBlocks, kRowStrideBytes);
      sink += static_cast<double>(y_reg[it & 3U]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p17_sink = sink;
    report.rows.push_back(detail::make_p17_row(
        "q4k_gemv_4row",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-1f));
  }

  // 6. minp_filter_f32
  {
    std::vector<uint32_t> idx_ref(kVocabSize, 0U);
    std::vector<uint32_t> idx_reg(kVocabSize, 0U);
    std::vector<float> val_ref(kVocabSize, 0.0f);
    std::vector<float> val_reg(kVocabSize, 0.0f);
    constexpr float kLogMinP = -1.6094379124341003f;  // log(0.2)
    const size_t n_ref = ref.minp_filter_f32(
        logits.data(), kVocabSize, max_logit, kLogMinP, idx_ref.data(), val_ref.data());
    const size_t n_reg = registry.minp_filter_f32(
        logits.data(), kVocabSize, max_logit, kLogMinP, idx_reg.data(), val_reg.data());
    float err = (n_ref == n_reg) ? 0.0f : 1.0f;
    if (err == 0.0f) {
      for (size_t i = 0U; i < n_ref; ++i) {
        if (idx_ref[i] != idx_reg[i]) {
          err = 1.0f;
          break;
        }
        err = std::max(err, std::fabs(val_ref[i] - val_reg[i]));
      }
    }
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(ref.minp_filter_f32(
          logits.data(), kVocabSize, max_logit, kLogMinP, idx_ref.data(), val_ref.data()));
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(registry.minp_filter_f32(
          logits.data(), kVocabSize, max_logit, kLogMinP, idx_reg.data(), val_reg.data()));
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p17_sink = sink;
    report.rows.push_back(detail::make_p17_row(
        "minp_filter_f32",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-6f));
  }

  // 7. logits_lse_f32
  {
    float m_ref = 0.0f;
    float m_reg = 0.0f;
    const float s_ref = ref.logits_lse_f32(logits.data(), kVocabSize, &m_ref);
    const float s_reg = registry.logits_lse_f32(logits.data(), kVocabSize, &m_reg);
    const float err = std::max(std::fabs(m_ref - m_reg), std::fabs(s_ref - s_reg));
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(ref.logits_lse_f32(logits.data(), kVocabSize, &m_ref));
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(registry.logits_lse_f32(logits.data(), kVocabSize, &m_reg));
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p17_sink = sink;
    report.rows.push_back(detail::make_p17_row(
        "logits_lse_f32",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-3f));
  }

  // 8. gqa4_scores_d128
  std::vector<float> scores_ref(kGqa4GroupSize * kSeqLen, 0.0f);
  std::vector<float> scores_reg(kGqa4GroupSize * kSeqLen, 0.0f);
  {
    constexpr float kScale = 0.08838834764831845f;  // 1 / sqrt(128)
    ref.gqa4_scores_d128(q4.data(), k_cache.data(), scores_ref.data(), kSeqLen, kScale);
    registry.gqa4_scores_d128(q4.data(), k_cache.data(), scores_reg.data(), kSeqLen, kScale);
    const float err = detail::max_abs_diff_f32(scores_ref.data(), scores_reg.data(), scores_ref.size());
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      ref.gqa4_scores_d128(q4.data(), k_cache.data(), scores_ref.data(), kSeqLen, kScale);
      sink += static_cast<double>(scores_ref[it % scores_ref.size()]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      registry.gqa4_scores_d128(q4.data(), k_cache.data(), scores_reg.data(), kSeqLen, kScale);
      sink += static_cast<double>(scores_reg[it % scores_reg.size()]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p17_sink = sink;
    report.rows.push_back(detail::make_p17_row(
        "gqa4_scores_d128",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-4f));
  }

  // 9. gqa4_weighted_v_d128
  {
    std::vector<float> probs(kGqa4GroupSize * kSeqLen, 0.0f);
    for (size_t h = 0U; h < kGqa4GroupSize; ++h) {
      float m = 0.0f;
      const float* sr = scores_ref.data() + h * kSeqLen;
      const float lse = scalar_logits_lse_f32(sr, kSeqLen, &m);
      const float inv = (lse > 0.0f) ? (1.0f / lse) : 0.0f;
      for (size_t t = 0U; t < kSeqLen; ++t) {
        probs[h * kSeqLen + t] = std::exp(sr[t] - m) * inv;
      }
    }
    std::vector<float> o_ref(kGqa4GroupSize * kGqa4HeadDim, 0.0f);
    std::vector<float> o_reg(kGqa4GroupSize * kGqa4HeadDim, 0.0f);
    ref.gqa4_weighted_v_d128(probs.data(), v_cache.data(), o_ref.data(), kSeqLen);
    registry.gqa4_weighted_v_d128(probs.data(), v_cache.data(), o_reg.data(), kSeqLen);
    const float err = detail::max_abs_diff_f32(o_ref.data(), o_reg.data(), o_ref.size());
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      ref.gqa4_weighted_v_d128(probs.data(), v_cache.data(), o_ref.data(), kSeqLen);
      sink += static_cast<double>(o_ref[it % o_ref.size()]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      registry.gqa4_weighted_v_d128(probs.data(), v_cache.data(), o_reg.data(), kSeqLen);
      sink += static_cast<double>(o_reg[it % o_reg.size()]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p17_sink = sink;
    report.rows.push_back(detail::make_p17_row(
        "gqa4_weighted_v_d128",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-4f));
  }

  return report;
}

[[nodiscard]] inline Phase17BenchReport run_phase17_asm_benchmark(
    uint32_t iterations = 200U) {
  return run_phase17_asm_benchmark(make_dispatch_registry_p17(), iterations);
}

[[nodiscard]] inline std::string format_phase17_asm_report(
    const Phase17BenchReport& report) {
  std::ostringstream os;
  os << "=== Phase 17 Model-Agnostic Generic ASM Dispatch Benchmark ===\n";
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

}  // namespace strata::glimmer::asm_dispatch_p17
