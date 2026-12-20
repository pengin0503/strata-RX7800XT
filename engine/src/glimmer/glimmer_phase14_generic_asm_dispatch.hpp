#pragma once
// ============================================================================
// Model-Agnostic Generic AVX-512 ASM Kernel Table & Phase 14 Master Dispatcher
//
// Namespace: strata::glimmer::asm_dispatch_p14
//
// IMPORTANT — Model-Agnostic Design:
//   Every kernel declared and implemented in this header is strictly
//   MODEL-AGNOSTIC: it accepts arbitrary dimensions, strides, and superblock
//   counts with zero hardcoded model geometry (no fixed hidden_size, head
//   count, vocab_size, or intermediate_size). Kernels are directly reusable
//   across Llama, Qwen, Gemma, Mistral, and Muse Glimmer architectures.
//
// Reuses:
//   - glimmer_phase11_asm_dispatch.hpp (CpuIsaCapabilities, detect_cpu_isa())
//   - glimmer_phase12_avx512_dispatch.hpp (SimdTier, resolve_simd_tier())
//
// Provides:
//   - extern "C" hooks (guarded by GLIMMER_HAVE_X86_64_ASM) for all 9 new
//     Phase 14 model-agnostic AVX-512 assembly kernels:
//       1. glimmer_asm_q4k_q8_dot_avx512
//       2. glimmer_asm_q5k_q8_dot_avx512
//       3. glimmer_asm_q2k_q8_dot_avx512
//       4. glimmer_asm_iq3_grid_q8_dot_avx512
//       5. glimmer_asm_sgemm_6x16_avx512
//       6. glimmer_asm_gemv_f32_4row_avx512
//       7. glimmer_asm_turboquant_2bit_pack_d128_avx512
//       8. glimmer_asm_turboquant_2bit_dot_d128_avx512
//       9. glimmer_asm_kv_dequant_q8_dot_d128_avx512
//   - Complete portable C++20 scalar fallback implementations for all 9 kernels
//   - Phase14GenericKernelRegistry & make_dispatch_registry_p14(bool allow_asm = true)
//   - run_phase14_asm_benchmark(uint32_t iterations = 200U)
//   - format_phase14_asm_report(const Phase14BenchReport&)
//
// Warning-clean under:
//   g++ -std=c++20 -O2 -Wall -Wextra -Wconversion -Werror
// ============================================================================

#include "glimmer_phase11_asm_dispatch.hpp"
#include "glimmer_phase12_avx512_dispatch.hpp"
#include "glimmer_x86_64_q4k_q5k_avx512.hpp"
#include "glimmer_x86_64_q2k_iq3_avx512.hpp"
#include "glimmer_x86_64_gemm_microkernel_avx512.hpp"
#include "glimmer_x86_64_turboquant_kv_avx512.hpp"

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

namespace strata::glimmer::asm_dispatch_p14 {

using asm_dispatch::CpuIsaCapabilities;
using asm_dispatch::detect_cpu_isa;
using asm_dispatch512::SimdTier;
using asm_dispatch512::resolve_simd_tier;

// Generic block layout constants (model-agnostic GGML / KV formats).
inline constexpr size_t kSuperBlockElems = 256U;
inline constexpr size_t kQ8_1BlockElems = 32U;
inline constexpr size_t kQ8_1BlockBytes = 36U;  // fp16 d (2) + fp16 s (2) + int8_t qs[32]
inline constexpr size_t kQ8_1PerSuperBlock = 8U;

inline constexpr size_t kQ4KBlockBytes = 144U;  // fp16 d (2) + fp16 dmin (2) + scales[12] + qs[128]
inline constexpr size_t kQ5KBlockBytes = 176U;  // fp16 d (2) + fp16 dmin (2) + scales[12] + qh[32] + qs[128]
inline constexpr size_t kQ2KBlockBytes = 84U;   // scales[16] + qs[64] + fp16 d (2) + fp16 dmin (2)
inline constexpr size_t kIQ3GridBlockBytes = x86_asm512_p14::kIQ3XXSBlockBytes;  // 98B: fp16 d (2) + qs[64] + scales_and_signs[32]
inline constexpr size_t kIQ3GridLutBytes = 1024U;   // 256 entries x 4 bytes

inline constexpr size_t kSgemmMr = 6U;
inline constexpr size_t kSgemmNr = 16U;
inline constexpr size_t kGemvRows = 4U;
inline constexpr size_t kKvHeadDim128 = 128U;
inline constexpr size_t kTurboQuant2BitBytesD128 = 32U;  // 128 * 2 bits / 8
inline constexpr size_t kKernelCount = 9U;

// ============================================================================
// 1. Optional extern "C" Phase 14 Model-Agnostic AVX-512 Assembly Entry Points
// ============================================================================
// extern "C" Phase 14 ASM declarations provided by included glimmer_x86_64_*_avx512.hpp headers.

// ============================================================================
// 2. Helper Utilities
// ============================================================================
namespace detail {

inline void get_scale_min_k4(size_t j,
                             const uint8_t* scales,
                             uint8_t& d_out,
                             uint8_t& m_out) noexcept {
  if (j < 4U) {
    d_out = static_cast<uint8_t>(scales[j] & 63U);
    m_out = static_cast<uint8_t>(scales[j + 4U] & 63U);
  } else {
    d_out = static_cast<uint8_t>((scales[j + 4U] & 0x0FU) | ((scales[j - 4U] >> 6U) << 4U));
    m_out = static_cast<uint8_t>((scales[j + 4U] >> 4U) | ((scales[j] >> 6U) << 4U));
  }
}

inline volatile double g_bench_p14_sink = 0.0;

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

inline std::array<uint8_t, kIQ3GridLutBytes> make_default_iq3_grid_lut() noexcept {
  std::array<uint8_t, kIQ3GridLutBytes> lut{};
  // Deterministic 4-tuple unsigned odd-integer codebook in {1, 3, 5, 7}.
  for (size_t idx = 0U; idx < 256U; ++idx) {
    lut[idx * 4U + 0U] = static_cast<uint8_t>(1U + 2U * ((idx >> 0U) & 3U));
    lut[idx * 4U + 1U] = static_cast<uint8_t>(1U + 2U * ((idx >> 2U) & 3U));
    lut[idx * 4U + 2U] = static_cast<uint8_t>(1U + 2U * ((idx >> 4U) & 3U));
    lut[idx * 4U + 3U] = static_cast<uint8_t>(1U + 2U * ((idx >> 6U) & 3U));
  }
  return lut;
}

}  // namespace detail

// ============================================================================
// 3. Portable C++20 Scalar Reference Implementations (All 9 Phase 14 Kernels)
//    Delegated directly to x86_asm512_p14::* so scalar & ASM share exact ABI.
// ============================================================================

inline float scalar_q4k_q8_dot(const void* w_q4k,
                               const void* x_q8_1,
                               size_t n_blocks) noexcept {
  return x86_asm512_p14::q4k_q8_dot_scalar(w_q4k, x_q8_1, n_blocks);
}

inline float scalar_q5k_q8_dot(const void* w_q5k,
                               const void* x_q8_1,
                               size_t n_blocks) noexcept {
  return x86_asm512_p14::q5k_q8_dot_scalar(w_q5k, x_q8_1, n_blocks);
}

inline float scalar_q2k_q8_dot(const void* w_q2k,
                               const void* x_q8_1,
                               size_t n_blocks) noexcept {
  return x86_asm512_p14::q2k_q8_dot_scalar(w_q2k, x_q8_1, n_blocks);
}

inline float scalar_iq3_grid_q8_dot(const void* w_iq3,
                                    const void* x_q8_1,
                                    const uint8_t* grid_lut,
                                    size_t n_blocks) noexcept {
  return x86_asm512_p14::iq3_grid_q8_dot_scalar(w_iq3, x_q8_1, grid_lut, n_blocks);
}

inline void scalar_sgemm_6x16(const float* a,
                              size_t lda,
                              const float* b,
                              size_t ldb,
                              float* c,
                              size_t ldc,
                              size_t k) noexcept {
  if (a == nullptr || b == nullptr || c == nullptr || k == 0U) {
    return;
  }
  x86_asm512_p14::sgemm_6x16_scalar_ref(a, lda, b, ldb, c, ldc, k);
}

inline void scalar_gemv_f32_4row(const float* w,
                                 const float* x,
                                 float* y,
                                 size_t m_rows,
                                 size_t k_cols) noexcept {
  if (w == nullptr || x == nullptr || y == nullptr || m_rows == 0U || k_cols == 0U) {
    return;
  }
  x86_asm512_p14::gemv_f32_scalar_ref(w, x, y, m_rows, k_cols);
}

inline void scalar_turboquant_2bit_pack_d128(const float* src,
                                             uint8_t* dst_packed,
                                             float* scale_out) noexcept {
  if (src == nullptr || dst_packed == nullptr || scale_out == nullptr) {
    return;
  }
  x86_asm512_p14::turboquant_2bit_pack_d128_scalar(src, dst_packed, scale_out);
}

inline float scalar_turboquant_2bit_dot_d128(const float* q,
                                             const uint8_t* k_packed,
                                             float k_scale) noexcept {
  if (q == nullptr || k_packed == nullptr) {
    return 0.0f;
  }
  return x86_asm512_p14::turboquant_2bit_dot_d128_scalar(q, k_packed, k_scale);
}

inline float scalar_kv_dequant_q8_dot_d128(const float* q,
                                           const int8_t* k_q8,
                                           float k_scale) noexcept {
  if (q == nullptr || k_q8 == nullptr) {
    return 0.0f;
  }
  return x86_asm512_p14::kv_dequant_q8_dot_d128_scalar(q, k_q8, k_scale);
}

// ============================================================================
// 4. Phase 14 Generic Kernel Registry & Master Runtime Dispatcher
// ============================================================================
struct Phase14GenericKernelRegistry {
  float (*q4k_q8_dot)(const void*, const void*, size_t) = nullptr;
  float (*q5k_q8_dot)(const void*, const void*, size_t) = nullptr;
  float (*q2k_q8_dot)(const void*, const void*, size_t) = nullptr;
  float (*iq3_grid_q8_dot)(const void*, const void*, const uint8_t*, size_t) = nullptr;
  void (*sgemm_6x16)(const float*, size_t, const float*, size_t, float*, size_t, size_t) = nullptr;
  void (*gemv_f32_4row)(const float*, const float*, float*, size_t, size_t) = nullptr;
  void (*turboquant_2bit_pack_d128)(const float*, uint8_t*, float*) = nullptr;
  float (*turboquant_2bit_dot_d128)(const float*, const uint8_t*, float) = nullptr;
  float (*kv_dequant_q8_dot_d128)(const float*, const int8_t*, float) = nullptr;

  SimdTier tier = SimdTier::kScalarCpp20;
  bool using_asm = false;
  CpuIsaCapabilities caps{};
  const char* backend_name = "scalar_cpp20";
};

[[nodiscard]] inline Phase14GenericKernelRegistry make_scalar_registry_p14(
    const CpuIsaCapabilities& caps = detect_cpu_isa()) noexcept {
  Phase14GenericKernelRegistry reg{};
  reg.q4k_q8_dot = &scalar_q4k_q8_dot;
  reg.q5k_q8_dot = &scalar_q5k_q8_dot;
  reg.q2k_q8_dot = &scalar_q2k_q8_dot;
  reg.iq3_grid_q8_dot = &scalar_iq3_grid_q8_dot;
  reg.sgemm_6x16 = &scalar_sgemm_6x16;
  reg.gemv_f32_4row = &scalar_gemv_f32_4row;
  reg.turboquant_2bit_pack_d128 = &scalar_turboquant_2bit_pack_d128;
  reg.turboquant_2bit_dot_d128 = &scalar_turboquant_2bit_dot_d128;
  reg.kv_dequant_q8_dot_d128 = &scalar_kv_dequant_q8_dot_d128;
  reg.tier = SimdTier::kScalarCpp20;
  reg.using_asm = false;
  reg.caps = caps;
  reg.backend_name = asm_dispatch512::backend_cstr(SimdTier::kScalarCpp20);
  return reg;
}

[[nodiscard]] inline Phase14GenericKernelRegistry make_dispatch_registry_p14(
    bool allow_asm = true,
    const CpuIsaCapabilities& caps = detect_cpu_isa()) noexcept {
  Phase14GenericKernelRegistry reg = make_scalar_registry_p14(caps);
  const SimdTier resolved = resolve_simd_tier(allow_asm, caps);
#if defined(GLIMMER_HAVE_X86_64_ASM)
  if (resolved == SimdTier::kX86Avx512VnniBw) {
    reg.q4k_q8_dot = &glimmer_asm_q4k_q8_dot_avx512;
    reg.q5k_q8_dot = &glimmer_asm_q5k_q8_dot_avx512;
    reg.q2k_q8_dot = &glimmer_asm_q2k_q8_dot_avx512;
    reg.iq3_grid_q8_dot = &glimmer_asm_iq3_grid_q8_dot_avx512;
    reg.sgemm_6x16 = &glimmer_asm_sgemm_6x16_avx512;
    reg.gemv_f32_4row = &glimmer_asm_gemv_f32_4row_avx512;
    reg.turboquant_2bit_pack_d128 = &glimmer_asm_turboquant_2bit_pack_d128_avx512;
    reg.turboquant_2bit_dot_d128 = &glimmer_asm_turboquant_2bit_dot_d128_avx512;
    reg.kv_dequant_q8_dot_d128 = &glimmer_asm_kv_dequant_q8_dot_d128_avx512;
    reg.tier = SimdTier::kX86Avx512VnniBw;
    reg.using_asm = true;
    reg.backend_name = "x86_64_avx512_p14_generic_asm";
  } else if (resolved == SimdTier::kX86Avx2FmaF16c) {
    // No Phase 14 AVX2-specific assembly routines linked; retain scalar fallbacks.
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
// 5. Phase 14 Benchmark Harness & Report Formatter
// ============================================================================
struct Phase14BenchRow {
  std::string name;
  double cpp_us = 0.0;
  double reg_us = 0.0;
  double speedup = 0.0;
  float max_abs_err = 0.0f;
  float tol = 0.0f;
  bool passed = false;
};

struct Phase14BenchReport {
  SimdTier tier = SimdTier::kScalarCpp20;
  std::string backend_name;
  CpuIsaCapabilities caps{};
  uint32_t iterations = 0U;
  std::vector<Phase14BenchRow> rows;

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
inline Phase14BenchRow make_p14_row(const char* name,
                                    double cpp_us,
                                    double reg_us,
                                    float max_err,
                                    float tol) {
  Phase14BenchRow row{};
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

[[nodiscard]] inline Phase14BenchReport run_phase14_asm_benchmark(
    const Phase14GenericKernelRegistry& registry,
    uint32_t iterations = 200U) {
  const uint32_t iters = std::max<uint32_t>(1U, iterations);
  const Phase14GenericKernelRegistry ref = make_scalar_registry_p14(registry.caps);

  Phase14BenchReport report{};
  report.tier = registry.tier;
  report.backend_name = registry.backend_name ? registry.backend_name : "unknown";
  report.caps = registry.caps;
  report.iterations = iters;
  report.rows.reserve(kKernelCount);

  // Generic deterministic fixtures (non-model-specific dimensions).
  constexpr size_t kSuperBlocks = 16U;                             // 4096 elems
  constexpr size_t kQ8Blocks = kSuperBlocks * kQ8_1PerSuperBlock;  // 128
  constexpr size_t kVecLen = kSuperBlocks * kSuperBlockElems;      // 4096
  constexpr size_t kGemmK = 256U;
  constexpr size_t kGemvCols = 1024U;

  std::vector<float> src_x(kVecLen);
  for (size_t i = 0U; i < kVecLen; ++i) {
    const float fi = static_cast<float>(i);
    src_x[i] = std::sin(fi * 0.019f) * 2.2f + std::cos(fi * 0.011f) * 0.6f;
  }

  std::vector<uint8_t> x_q8_1(kQ8Blocks * kQ8_1BlockBytes, 0U);
  asm_dispatch::scalar_quantize_q8_1_row(src_x.data(), x_q8_1.data(), kQ8Blocks);

  // Deterministic K-quant & IQ3 fixtures.
  std::vector<uint8_t> w_q4k(kSuperBlocks * kQ4KBlockBytes, 0U);
  std::vector<uint8_t> w_q5k(kSuperBlocks * kQ5KBlockBytes, 0U);
  std::vector<uint8_t> w_q2k(kSuperBlocks * kQ2KBlockBytes, 0U);
  std::vector<uint8_t> w_iq3(kSuperBlocks * kIQ3GridBlockBytes, 0U);
  const auto grid_lut = x86_asm512_p14::build_iq3_mag_lut_256x4();

  for (size_t b = 0U; b < kSuperBlocks; ++b) {
    const uint16_t d_h = q8_fast::fp32_to_fp16_rne_safe(0.03125f + 0.002f * static_cast<float>(b % 5U));
    const uint16_t dmin_h = q8_fast::fp32_to_fp16_rne_safe(0.015625f);

    // Q4_K
    uint8_t* p4 = w_q4k.data() + b * kQ4KBlockBytes;
    q8_fast::write_le_u16(p4, d_h);
    q8_fast::write_le_u16(p4 + 2U, dmin_h);
    for (size_t i = 0U; i < 12U; ++i) {
      p4[4U + i] = static_cast<uint8_t>((b * 17U + i * 29U + 13U) & 0x3FU);
    }
    for (size_t i = 0U; i < 128U; ++i) {
      p4[16U + i] = static_cast<uint8_t>((b * 37U + i * 53U + 7U) & 0xFFU);
    }

    // Q5_K
    uint8_t* p5 = w_q5k.data() + b * kQ5KBlockBytes;
    q8_fast::write_le_u16(p5, d_h);
    q8_fast::write_le_u16(p5 + 2U, dmin_h);
    for (size_t i = 0U; i < 12U; ++i) {
      p5[4U + i] = static_cast<uint8_t>((b * 19U + i * 23U + 5U) & 0x3FU);
    }
    for (size_t i = 0U; i < 32U; ++i) {
      p5[16U + i] = static_cast<uint8_t>((b * 11U + i * 41U) & 0xFFU);
    }
    for (size_t i = 0U; i < 128U; ++i) {
      p5[48U + i] = static_cast<uint8_t>((b * 31U + i * 59U + 3U) & 0xFFU);
    }

    // Q2_K
    uint8_t* p2 = w_q2k.data() + b * kQ2KBlockBytes;
    for (size_t i = 0U; i < 16U; ++i) {
      p2[i] = static_cast<uint8_t>(((b * 7U + i * 13U + 3U) & 0x0FU) |
                                   (((b * 5U + i * 11U + 1U) & 0x0FU) << 4U));
    }
    for (size_t i = 0U; i < 64U; ++i) {
      p2[16U + i] = static_cast<uint8_t>((b * 43U + i * 67U + 9U) & 0xFFU);
    }
    q8_fast::write_le_u16(p2 + 80U, d_h);
    q8_fast::write_le_u16(p2 + 82U, dmin_h);

    // IQ3_XXS Grid (98B: fp16 d [0..1] + qs[64] [2..65] + scales_and_signs[32] [66..97])
    uint8_t* pi = w_iq3.data() + b * kIQ3GridBlockBytes;
    q8_fast::write_le_u16(pi, d_h);
    for (size_t i = 0U; i < 64U; ++i) {
      pi[2U + i] = static_cast<uint8_t>((b * 29U + i * 71U + 17U) & 0xFFU);
    }
    for (size_t i = 0U; i < 32U; ++i) {
      pi[66U + i] = static_cast<uint8_t>((b * 13U + i * 97U + 5U) & 0xFFU);
    }
  }

  // 1. q4k_q8_dot
  {
    const float r0 = ref.q4k_q8_dot(w_q4k.data(), x_q8_1.data(), kSuperBlocks);
    const float r1 = registry.q4k_q8_dot(w_q4k.data(), x_q8_1.data(), kSuperBlocks);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(ref.q4k_q8_dot(w_q4k.data(), x_q8_1.data(), kSuperBlocks));
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(registry.q4k_q8_dot(w_q4k.data(), x_q8_1.data(), kSuperBlocks));
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p14_sink = sink;
    report.rows.push_back(detail::make_p14_row(
        "q4k_q8_dot",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        std::fabs(r0 - r1), 1e-1f));
  }

  // 2. q5k_q8_dot
  {
    const float r0 = ref.q5k_q8_dot(w_q5k.data(), x_q8_1.data(), kSuperBlocks);
    const float r1 = registry.q5k_q8_dot(w_q5k.data(), x_q8_1.data(), kSuperBlocks);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(ref.q5k_q8_dot(w_q5k.data(), x_q8_1.data(), kSuperBlocks));
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(registry.q5k_q8_dot(w_q5k.data(), x_q8_1.data(), kSuperBlocks));
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p14_sink = sink;
    report.rows.push_back(detail::make_p14_row(
        "q5k_q8_dot",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        std::fabs(r0 - r1), 1e-1f));
  }

  // 3. q2k_q8_dot
  {
    const float r0 = ref.q2k_q8_dot(w_q2k.data(), x_q8_1.data(), kSuperBlocks);
    const float r1 = registry.q2k_q8_dot(w_q2k.data(), x_q8_1.data(), kSuperBlocks);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(ref.q2k_q8_dot(w_q2k.data(), x_q8_1.data(), kSuperBlocks));
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(registry.q2k_q8_dot(w_q2k.data(), x_q8_1.data(), kSuperBlocks));
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p14_sink = sink;
    report.rows.push_back(detail::make_p14_row(
        "q2k_q8_dot",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        std::fabs(r0 - r1), 1e-1f));
  }

  // 4. iq3_grid_q8_dot
  {
    const float r0 = ref.iq3_grid_q8_dot(w_iq3.data(), x_q8_1.data(), grid_lut.data(), kSuperBlocks);
    const float r1 = registry.iq3_grid_q8_dot(w_iq3.data(), x_q8_1.data(), grid_lut.data(), kSuperBlocks);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(
          ref.iq3_grid_q8_dot(w_iq3.data(), x_q8_1.data(), grid_lut.data(), kSuperBlocks));
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(
          registry.iq3_grid_q8_dot(w_iq3.data(), x_q8_1.data(), grid_lut.data(), kSuperBlocks));
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p14_sink = sink;
    report.rows.push_back(detail::make_p14_row(
        "iq3_grid_q8_dot",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        std::fabs(r0 - r1), 1e-1f));
  }

  // 5. sgemm_6x16
  {
    std::vector<float> mat_a(kSgemmMr * kGemmK);
    std::vector<float> mat_b(kGemmK * kSgemmNr);
    for (size_t i = 0U; i < mat_a.size(); ++i) {
      mat_a[i] = std::sin(static_cast<float>(i) * 0.031f);
    }
    for (size_t i = 0U; i < mat_b.size(); ++i) {
      mat_b[i] = std::cos(static_cast<float>(i) * 0.027f);
    }
    std::vector<float> c_ref(kSgemmMr * kSgemmNr, 0.0f);
    std::vector<float> c_reg(kSgemmMr * kSgemmNr, 0.0f);
    ref.sgemm_6x16(mat_a.data(), kGemmK, mat_b.data(), kSgemmNr, c_ref.data(), kSgemmNr, kGemmK);
    registry.sgemm_6x16(mat_a.data(), kGemmK, mat_b.data(), kSgemmNr, c_reg.data(), kSgemmNr, kGemmK);
    const float err = detail::max_abs_diff_f32(c_ref.data(), c_reg.data(), c_ref.size());
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      std::fill(c_ref.begin(), c_ref.end(), 0.0f);
      ref.sgemm_6x16(mat_a.data(), kGemmK, mat_b.data(), kSgemmNr, c_ref.data(), kSgemmNr, kGemmK);
      sink += static_cast<double>(c_ref[it % c_ref.size()]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      std::fill(c_reg.begin(), c_reg.end(), 0.0f);
      registry.sgemm_6x16(mat_a.data(), kGemmK, mat_b.data(), kSgemmNr, c_reg.data(), kSgemmNr, kGemmK);
      sink += static_cast<double>(c_reg[it % c_reg.size()]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p14_sink = sink;
    report.rows.push_back(detail::make_p14_row(
        "sgemm_6x16",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-3f));
  }

  // 6. gemv_f32_4row
  {
    std::vector<float> w_4row(kGemvRows * kGemvCols);
    for (size_t i = 0U; i < w_4row.size(); ++i) {
      w_4row[i] = std::cos(static_cast<float>(i) * 0.017f) * 0.5f;
    }
    std::array<float, kGemvRows> y_ref{};
    std::array<float, kGemvRows> y_reg{};
    ref.gemv_f32_4row(w_4row.data(), src_x.data(), y_ref.data(), kGemvRows, kGemvCols);
    registry.gemv_f32_4row(w_4row.data(), src_x.data(), y_reg.data(), kGemvRows, kGemvCols);
    const float err = detail::max_abs_diff_f32(y_ref.data(), y_reg.data(), kGemvRows);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      ref.gemv_f32_4row(w_4row.data(), src_x.data(), y_ref.data(), kGemvRows, kGemvCols);
      sink += static_cast<double>(y_ref[it % kGemvRows]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      registry.gemv_f32_4row(w_4row.data(), src_x.data(), y_reg.data(), kGemvRows, kGemvCols);
      sink += static_cast<double>(y_reg[it % kGemvRows]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p14_sink = sink;
    report.rows.push_back(detail::make_p14_row(
        "gemv_f32_4row",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-3f));
  }

  // 7. turboquant_2bit_pack_d128
  std::array<uint8_t, kTurboQuant2BitBytesD128> packed_ref{};
  std::array<uint8_t, kTurboQuant2BitBytesD128> packed_reg{};
  float scale_ref = 0.0f;
  float scale_reg = 0.0f;
  {
    ref.turboquant_2bit_pack_d128(src_x.data(), packed_ref.data(), &scale_ref);
    registry.turboquant_2bit_pack_d128(src_x.data(), packed_reg.data(), &scale_reg);
    float err = std::fabs(scale_ref - scale_reg);
    for (size_t i = 0U; i < kTurboQuant2BitBytesD128; ++i) {
      const int diff = std::abs(static_cast<int>(packed_ref[i]) - static_cast<int>(packed_reg[i]));
      err = std::max(err, static_cast<float>(diff));
    }
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      ref.turboquant_2bit_pack_d128(src_x.data(), packed_ref.data(), &scale_ref);
      sink += static_cast<double>(scale_ref) + static_cast<double>(packed_ref[it & 31U]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      registry.turboquant_2bit_pack_d128(src_x.data(), packed_reg.data(), &scale_reg);
      sink += static_cast<double>(scale_reg) + static_cast<double>(packed_reg[it & 31U]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p14_sink = sink;
    report.rows.push_back(detail::make_p14_row(
        "turboquant_2bit_pack_d128",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-5f));
  }

  // 8. turboquant_2bit_dot_d128
  {
    const float r0 = ref.turboquant_2bit_dot_d128(src_x.data() + 128U, packed_ref.data(), scale_ref);
    const float r1 = registry.turboquant_2bit_dot_d128(src_x.data() + 128U, packed_ref.data(), scale_ref);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(
          ref.turboquant_2bit_dot_d128(src_x.data() + 128U, packed_ref.data(), scale_ref));
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(
          registry.turboquant_2bit_dot_d128(src_x.data() + 128U, packed_ref.data(), scale_ref));
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p14_sink = sink;
    report.rows.push_back(detail::make_p14_row(
        "turboquant_2bit_dot_d128",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        std::fabs(r0 - r1), 1e-3f));
  }

  // 9. kv_dequant_q8_dot_d128
  {
    std::array<int8_t, kKvHeadDim128> k_q8{};
    float k_scale = 0.02f;
    for (size_t i = 0U; i < kKvHeadDim128; ++i) {
      const int32_t qv = std::clamp(static_cast<int32_t>(std::lrintf(src_x[i] * 50.0f)), -127, 127);
      k_q8[i] = static_cast<int8_t>(qv);
    }
    const float r0 = ref.kv_dequant_q8_dot_d128(src_x.data() + 128U, k_q8.data(), k_scale);
    const float r1 = registry.kv_dequant_q8_dot_d128(src_x.data() + 128U, k_q8.data(), k_scale);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(
          ref.kv_dequant_q8_dot_d128(src_x.data() + 128U, k_q8.data(), k_scale));
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (uint32_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(
          registry.kv_dequant_q8_dot_d128(src_x.data() + 128U, k_q8.data(), k_scale));
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_p14_sink = sink;
    report.rows.push_back(detail::make_p14_row(
        "kv_dequant_q8_dot_d128",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        std::fabs(r0 - r1), 1e-3f));
  }

  return report;
}

[[nodiscard]] inline Phase14BenchReport run_phase14_asm_benchmark(
    uint32_t iterations = 200U) {
  return run_phase14_asm_benchmark(make_dispatch_registry_p14(), iterations);
}

[[nodiscard]] inline std::string format_phase14_asm_report(
    const Phase14BenchReport& report) {
  std::ostringstream os;
  os << "=== Phase 14 Model-Agnostic Generic ASM Dispatch Benchmark ===\n";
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

}  // namespace strata::glimmer::asm_dispatch_p14
