#pragma once
// ============================================================================
// Meta Muse Glimmer 1.5 30B — Phase 12: 3-Tier Runtime SIMD Auto-Dispatcher
// (C++20 Scalar -> x86-64 AVX2/FMA/F16C -> x86-64 AVX-512 VNNI/BW)
// & Benchmark Harness
//
// Namespace: strata::glimmer::asm_dispatch512
//
// Provides:
//   - SimdTier enum (kScalarCpp20, kX86Avx2FmaF16c, kX86Avx512VnniBw)
//   - Phase12KernelRegistry covering all 6 Phase 12 AVX-512 kernels +
//     3 Phase 12 AVX2 kernels (q4_0_q8_1_dot, f16_to_f32, f32_to_f16)
//   - Portable C++20 scalar reference implementations for all 9 kernels
//   - resolve_simd_tier() / make_scalar_registry512() / make_dispatch_registry512()
//     guarded by GLIMMER_HAVE_X86_64_ASM and caps.avx512_ready() && caps.has_avx512_vnni
//   - run_phase12_3tier_asm_benchmark(iterations = 200)
//   - format_phase12_3tier_report(report)
//
// Warning-clean under:
//   g++ -std=c++20 -O2 -Wall -Wextra -Wconversion -Werror
// ============================================================================

#include "glimmer_phase11_asm_dispatch.hpp"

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

namespace strata::glimmer::asm_dispatch512 {

inline constexpr size_t kQ4BlockElems = asm_dispatch::kQ8BlockElems;  // 32
inline constexpr size_t kQ4_0BlockBytes = 18U;  // fp16 d (2) + packed uint8_t qs[16]
inline constexpr size_t kQ8_0BlockBytes = asm_dispatch::kQ8_0BlockBytes;  // 34
inline constexpr size_t kQ8_1BlockBytes = asm_dispatch::kQ8_1BlockBytes;  // 36

// ============================================================================
// 1. 3-Tier SIMD Dispatch Enumeration
// ============================================================================
enum class SimdTier : uint8_t {
  kScalarCpp20 = 0,
  kX86Avx2FmaF16c = 1,
  kX86Avx512VnniBw = 2,
};

[[nodiscard]] constexpr std::string_view to_string(SimdTier tier) noexcept {
  switch (tier) {
    case SimdTier::kScalarCpp20:     return "scalar_cpp20";
    case SimdTier::kX86Avx2FmaF16c:  return "x86_64_avx2_fma_f16c_asm";
    case SimdTier::kX86Avx512VnniBw: return "x86_64_avx512_vnni_bw_asm";
  }
  return "unknown";
}

[[nodiscard]] constexpr const char* backend_cstr(SimdTier tier) noexcept {
  switch (tier) {
    case SimdTier::kScalarCpp20:     return "scalar_cpp20";
    case SimdTier::kX86Avx2FmaF16c:  return "x86_64_avx2_fma_f16c_asm";
    case SimdTier::kX86Avx512VnniBw: return "x86_64_avx512_vnni_bw_asm";
  }
  return "unknown";
}

// ============================================================================
// 2. Optional extern "C" Phase 12 x86-64 AVX-512 & AVX2 Entry Points
// ============================================================================
#if defined(GLIMMER_HAVE_X86_64_ASM)
extern "C" {
// 6 new Phase 12 AVX-512 VNNI/BW kernels
float glimmer_asm_q8_0_q8_1_dot_avx512vnni(const void* w_q8_0,
                                           const void* x_q8_1,
                                           size_t n_blocks);
float glimmer_asm_vec_dot_f32_avx512(const float* a, const float* b, size_t n);
void glimmer_asm_rmsnorm_f32_avx512(const float* x, const float* w, float* out,
                                    size_t n, float eps, float weight_offset);
void glimmer_asm_apply_grammar_bitmask_avx512(float* logits,
                                              const uint64_t* bitmask,
                                              size_t vocab_size);
int32_t glimmer_asm_argmax_f32_avx512(const float* x, size_t n);
void glimmer_asm_silu_mul_f32_avx512(const float* gate, const float* up,
                                     float* out, size_t n);

// 3 Phase 12 AVX2 kernels
float glimmer_asm_q4_0_q8_1_dot_avx2(const void* w_q4_0,
                                     const void* x_q8_1,
                                     size_t n_blocks);
void glimmer_asm_f16_to_f32_avx2(const uint16_t* src, float* dst, size_t n);
void glimmer_asm_f32_to_f16_avx2(const float* src, uint16_t* dst, size_t n);
}
#endif

// ============================================================================
// 3. Portable C++20 Scalar Reference Implementations (All 9 Phase 12 Kernels)
// ============================================================================
inline float scalar_q8_0_q8_1_dot_512(const void* w_q8_0,
                                      const void* x_q8_1,
                                      size_t n_blocks) noexcept {
  return asm_dispatch::scalar_q8_0_q8_1_dot(w_q8_0, x_q8_1, n_blocks);
}

inline float scalar_vec_dot_f32_512(const float* a,
                                    const float* b,
                                    size_t n) noexcept {
  return asm_dispatch::scalar_vec_dot_f32(a, b, n);
}

inline void scalar_rmsnorm_f32_512(const float* x,
                                   const float* w,
                                   float* out,
                                   size_t n,
                                   float eps,
                                   float weight_offset) noexcept {
  asm_dispatch::scalar_rmsnorm_f32(x, w, out, n, eps, weight_offset);
}

inline void scalar_apply_grammar_bitmask_512(float* logits,
                                             const uint64_t* bitmask,
                                             size_t vocab_size) noexcept {
  if (logits == nullptr || bitmask == nullptr || vocab_size == 0U) {
    return;
  }
  const float neg_inf = -std::numeric_limits<float>::infinity();
  for (size_t i = 0U; i < vocab_size; ++i) {
    const uint64_t word = bitmask[i >> 6U];
    const uint64_t mask = (uint64_t{1U} << (i & 63U));
    if ((word & mask) == 0ULL) {
      logits[i] = neg_inf;
    }
  }
}

inline int32_t scalar_argmax_f32_512(const float* x, size_t n) noexcept {
  if (x == nullptr || n == 0U) {
    return -1;
  }
  int32_t best_idx = 0;
  float best_val = x[0];
  for (size_t i = 1U; i < n; ++i) {
    if (x[i] > best_val) {
      best_val = x[i];
      best_idx = static_cast<int32_t>(i);
    }
  }
  return best_idx;
}

inline void scalar_silu_mul_f32_512(const float* gate,
                                    const float* up,
                                    float* out,
                                    size_t n) noexcept {
  if (gate == nullptr || up == nullptr || out == nullptr) {
    return;
  }
  for (size_t i = 0U; i < n; ++i) {
    const float g = gate[i];
    const float sigmoid = 1.0f / (1.0f + std::exp(-g));
    out[i] = (g * sigmoid) * up[i];
  }
}

inline float scalar_q4_0_q8_1_dot(const void* w_q4_0,
                                  const void* x_q8_1,
                                  size_t n_blocks) noexcept {
  if (w_q4_0 == nullptr || x_q8_1 == nullptr || n_blocks == 0U) {
    return 0.0f;
  }
  const auto* w_bytes = static_cast<const uint8_t*>(w_q4_0);
  const auto* x_bytes = static_cast<const uint8_t*>(x_q8_1);
  double acc = 0.0;

  for (size_t b = 0U; b < n_blocks; ++b) {
    const uint8_t* wb = w_bytes + b * kQ4_0BlockBytes;
    const uint8_t* xb = x_bytes + b * kQ8_1BlockBytes;

    const float dw = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(wb));
    const float dx = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(xb));

    int32_t sumi = 0;
    for (size_t j = 0U; j < 16U; ++j) {
      const uint8_t packed = wb[2U + j];
      const int32_t q0 = static_cast<int32_t>(packed & 0x0FU) - 8;
      const int32_t q1 = static_cast<int32_t>(packed >> 4U) - 8;
      const int32_t x0 = static_cast<int32_t>(static_cast<int8_t>(xb[4U + j]));
      const int32_t x1 = static_cast<int32_t>(static_cast<int8_t>(xb[4U + j + 16U]));
      sumi += q0 * x0 + q1 * x1;
    }
    acc += static_cast<double>(dw) * static_cast<double>(dx) * static_cast<double>(sumi);
  }
  return static_cast<float>(acc);
}

inline void scalar_f16_to_f32(const uint16_t* src,
                              float* dst,
                              size_t n) noexcept {
  if (src == nullptr || dst == nullptr) {
    return;
  }
  for (size_t i = 0U; i < n; ++i) {
    dst[i] = q8_fast::fp16_to_fp32_safe(src[i]);
  }
}

inline void scalar_f32_to_f16(const float* src,
                              uint16_t* dst,
                              size_t n) noexcept {
  if (src == nullptr || dst == nullptr) {
    return;
  }
  for (size_t i = 0U; i < n; ++i) {
    dst[i] = q8_fast::fp32_to_fp16_rne_safe(src[i]);
  }
}

// ============================================================================
// 4. Phase 12 Kernel Registry & 3-Tier Runtime Auto-Dispatcher
// ============================================================================
struct Phase12KernelRegistry {
  // 6 Phase 12 AVX-512 VNNI/BW kernels
  float (*q8_0_q8_1_dot_512)(const void*, const void*, size_t) = nullptr;
  float (*vec_dot_f32_512)(const float*, const float*, size_t) = nullptr;
  void (*rmsnorm_f32_512)(const float*, const float*, float*, size_t, float, float) = nullptr;
  void (*apply_grammar_bitmask_512)(float*, const uint64_t*, size_t) = nullptr;
  int32_t (*argmax_f32_512)(const float*, size_t) = nullptr;
  void (*silu_mul_f32_512)(const float*, const float*, float*, size_t) = nullptr;

  // 3 Phase 12 AVX2 kernels
  float (*q4_0_q8_1_dot)(const void*, const void*, size_t) = nullptr;
  void (*f16_to_f32)(const uint16_t*, float*, size_t) = nullptr;
  void (*f32_to_f16)(const float*, uint16_t*, size_t) = nullptr;

  SimdTier tier = SimdTier::kScalarCpp20;
  bool using_asm = false;
  asm_dispatch::CpuIsaCapabilities caps{};
  const char* backend_name = "scalar_cpp20";
};

[[nodiscard]] constexpr SimdTier resolve_simd_tier(
    bool allow_asm,
    const asm_dispatch::CpuIsaCapabilities& caps) noexcept {
  if (!allow_asm) {
    return SimdTier::kScalarCpp20;
  }
  if (caps.avx512_ready() && caps.has_avx512_vnni) {
    return SimdTier::kX86Avx512VnniBw;
  }
  if (caps.avx2_fma_f16c_ready()) {
    return SimdTier::kX86Avx2FmaF16c;
  }
  return SimdTier::kScalarCpp20;
}

[[nodiscard]] inline Phase12KernelRegistry make_scalar_registry512(
    const asm_dispatch::CpuIsaCapabilities& caps = asm_dispatch::detect_cpu_isa()) noexcept {
  Phase12KernelRegistry reg{};
  reg.q8_0_q8_1_dot_512 = &scalar_q8_0_q8_1_dot_512;
  reg.vec_dot_f32_512 = &scalar_vec_dot_f32_512;
  reg.rmsnorm_f32_512 = &scalar_rmsnorm_f32_512;
  reg.apply_grammar_bitmask_512 = &scalar_apply_grammar_bitmask_512;
  reg.argmax_f32_512 = &scalar_argmax_f32_512;
  reg.silu_mul_f32_512 = &scalar_silu_mul_f32_512;
  reg.q4_0_q8_1_dot = &scalar_q4_0_q8_1_dot;
  reg.f16_to_f32 = &scalar_f16_to_f32;
  reg.f32_to_f16 = &scalar_f32_to_f16;
  reg.tier = SimdTier::kScalarCpp20;
  reg.using_asm = false;
  reg.caps = caps;
  reg.backend_name = backend_cstr(SimdTier::kScalarCpp20);
  return reg;
}

[[nodiscard]] inline Phase12KernelRegistry make_dispatch_registry512(
    bool allow_asm = true,
    const asm_dispatch::CpuIsaCapabilities& caps = asm_dispatch::detect_cpu_isa()) noexcept {
  Phase12KernelRegistry reg = make_scalar_registry512(caps);
#if defined(GLIMMER_HAVE_X86_64_ASM)
  if (allow_asm) {
    if (caps.avx512_ready() && caps.has_avx512_vnni) {
      reg.q8_0_q8_1_dot_512 = &glimmer_asm_q8_0_q8_1_dot_avx512vnni;
      reg.vec_dot_f32_512 = &glimmer_asm_vec_dot_f32_avx512;
      reg.rmsnorm_f32_512 = &glimmer_asm_rmsnorm_f32_avx512;
      reg.apply_grammar_bitmask_512 = &glimmer_asm_apply_grammar_bitmask_avx512;
      reg.argmax_f32_512 = &glimmer_asm_argmax_f32_avx512;
      reg.silu_mul_f32_512 = &glimmer_asm_silu_mul_f32_avx512;
      reg.q4_0_q8_1_dot = &glimmer_asm_q4_0_q8_1_dot_avx2;
      reg.f16_to_f32 = &glimmer_asm_f16_to_f32_avx2;
      reg.f32_to_f16 = &glimmer_asm_f32_to_f16_avx2;
      reg.tier = SimdTier::kX86Avx512VnniBw;
      reg.using_asm = true;
      reg.backend_name = backend_cstr(SimdTier::kX86Avx512VnniBw);
    } else if (caps.avx2_fma_f16c_ready()) {
      reg.q8_0_q8_1_dot_512 = &asm_dispatch::glimmer_asm_q8_0_q8_1_dot_avx2;
      reg.vec_dot_f32_512 = &asm_dispatch::glimmer_asm_vec_dot_f32_avx2;
      reg.rmsnorm_f32_512 = &asm_dispatch::glimmer_asm_rmsnorm_f32_avx2;
      reg.q4_0_q8_1_dot = &glimmer_asm_q4_0_q8_1_dot_avx2;
      reg.f16_to_f32 = &glimmer_asm_f16_to_f32_avx2;
      reg.f32_to_f16 = &glimmer_asm_f32_to_f16_avx2;
      reg.tier = SimdTier::kX86Avx2FmaF16c;
      reg.using_asm = true;
      reg.backend_name = backend_cstr(SimdTier::kX86Avx2FmaF16c);
    }
  }
#else
  (void)allow_asm;
#endif
  return reg;
}

// ============================================================================
// 5. 3-Tier Benchmark Harness & Report Formatter
// ============================================================================
struct Phase12BenchRow {
  std::string name;
  double cpp_us = 0.0;
  double reg_us = 0.0;
  double speedup = 0.0;
  float max_abs_err = 0.0f;
  bool passed = false;
};

struct Phase12BenchReport {
  SimdTier tier = SimdTier::kScalarCpp20;
  std::string backend_name;
  asm_dispatch::CpuIsaCapabilities caps{};
  size_t iterations = 0U;
  std::vector<Phase12BenchRow> rows;
};

namespace detail {
inline volatile double g_bench512_sink = 0.0;

inline Phase12BenchRow make_row(const char* name,
                                double cpp_us,
                                double reg_us,
                                float max_err,
                                float tol) {
  Phase12BenchRow row{};
  row.name = name;
  row.cpp_us = cpp_us;
  row.reg_us = reg_us;
  row.speedup = (reg_us > 0.0) ? (cpp_us / reg_us) : 0.0;
  row.max_abs_err = max_err;
  row.passed = std::isfinite(cpp_us) && std::isfinite(reg_us) &&
               (cpp_us > 0.0) && (reg_us > 0.0) &&
               std::isfinite(max_err) && (max_err <= tol);
  return row;
}
}  // namespace detail

[[nodiscard]] inline Phase12BenchReport run_phase12_3tier_asm_benchmark(
    const Phase12KernelRegistry& registry,
    size_t iterations = 200U) {
  const size_t iters = std::max<size_t>(1U, iterations);
  const Phase12KernelRegistry ref = make_scalar_registry512(registry.caps);

  Phase12BenchReport report{};
  report.tier = registry.tier;
  report.backend_name = registry.backend_name ? registry.backend_name : "unknown";
  report.caps = registry.caps;
  report.iterations = iters;
  report.rows.reserve(9U);

  constexpr size_t kNBlocks = 208U;  // hidden_size = 6656
  constexpr size_t kNElems = kNBlocks * kQ4BlockElems;
  constexpr size_t kVocabBench = 8192U;

  std::vector<float> src_x(kNElems);
  std::vector<float> src_w(kNElems);
  for (size_t i = 0U; i < kNElems; ++i) {
    const float fi = static_cast<float>(i);
    src_x[i] = std::sin(fi * 0.013f) * 2.5f + std::cos(fi * 0.007f) * 0.5f;
    src_w[i] = std::cos(fi * 0.017f) * 1.25f;
  }

  // Build Q8_0 weights, Q4_0 weights, Q8_1 activations
  std::vector<uint8_t> w_q8_0(kNBlocks * kQ8_0BlockBytes, 0U);
  std::vector<uint8_t> w_q4_0(kNBlocks * kQ4_0BlockBytes, 0U);
  for (size_t b = 0U; b < kNBlocks; ++b) {
    uint8_t* wb8 = w_q8_0.data() + b * kQ8_0BlockBytes;
    uint8_t* wb4 = w_q4_0.data() + b * kQ4_0BlockBytes;
    float amax = 0.0f;
    for (size_t i = 0U; i < kQ4BlockElems; ++i) {
      amax = std::max(amax, std::fabs(src_w[b * kQ4BlockElems + i]));
    }
    const float d8 = amax / 127.0f;
    const float id8 = (d8 > 0.0f) ? (1.0f / d8) : 0.0f;
    q8_fast::write_le_u16(wb8, q8_fast::fp32_to_fp16_rne_safe(d8));
    for (size_t i = 0U; i < kQ4BlockElems; ++i) {
      const int32_t q = std::clamp(
          static_cast<int32_t>(std::lrintf(src_w[b * kQ4BlockElems + i] * id8)),
          -127, 127);
      wb8[2U + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
    }

    const float d4 = amax / 7.0f;
    const float id4 = (d4 > 0.0f) ? (1.0f / d4) : 0.0f;
    q8_fast::write_le_u16(wb4, q8_fast::fp32_to_fp16_rne_safe(d4));
    for (size_t j = 0U; j < 16U; ++j) {
      const int32_t q0 = std::clamp(
          static_cast<int32_t>(std::lrintf(src_w[b * kQ4BlockElems + j] * id4)) + 8,
          0, 15);
      const int32_t q1 = std::clamp(
          static_cast<int32_t>(std::lrintf(src_w[b * kQ4BlockElems + j + 16U] * id4)) + 8,
          0, 15);
      wb4[2U + j] = static_cast<uint8_t>(q0 | (q1 << 4));
    }
  }

  std::vector<uint8_t> x_q8_1(kNBlocks * kQ8_1BlockBytes, 0U);
  asm_dispatch::scalar_quantize_q8_1_row(src_x.data(), x_q8_1.data(), kNBlocks);

  // 1. q8_0_q8_1_dot_512
  {
    const float r0 = ref.q8_0_q8_1_dot_512(w_q8_0.data(), x_q8_1.data(), kNBlocks);
    const float r1 = registry.q8_0_q8_1_dot_512(w_q8_0.data(), x_q8_1.data(), kNBlocks);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(ref.q8_0_q8_1_dot_512(w_q8_0.data(), x_q8_1.data(), kNBlocks));
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(registry.q8_0_q8_1_dot_512(w_q8_0.data(), x_q8_1.data(), kNBlocks));
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench512_sink = sink;
    report.rows.push_back(detail::make_row(
        "q8_0_q8_1_dot_512",
        asm_dispatch::detail::elapsed_us_per_iter(t0, t1, iters),
        asm_dispatch::detail::elapsed_us_per_iter(t1, t2, iters),
        std::fabs(r0 - r1), 1e-1f));
  }

  // 2. vec_dot_f32_512
  {
    const float r0 = ref.vec_dot_f32_512(src_x.data(), src_w.data(), kNElems);
    const float r1 = registry.vec_dot_f32_512(src_x.data(), src_w.data(), kNElems);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(ref.vec_dot_f32_512(src_x.data(), src_w.data(), kNElems));
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(registry.vec_dot_f32_512(src_x.data(), src_w.data(), kNElems));
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench512_sink = sink;
    report.rows.push_back(detail::make_row(
        "vec_dot_f32_512",
        asm_dispatch::detail::elapsed_us_per_iter(t0, t1, iters),
        asm_dispatch::detail::elapsed_us_per_iter(t1, t2, iters),
        std::fabs(r0 - r1), 1e-2f));
  }

  // 3. rmsnorm_f32_512
  {
    std::vector<float> out_ref(kNElems, 0.0f);
    std::vector<float> out_reg(kNElems, 0.0f);
    ref.rmsnorm_f32_512(src_x.data(), src_w.data(), out_ref.data(), kNElems, 1e-5f, 1.0f);
    registry.rmsnorm_f32_512(src_x.data(), src_w.data(), out_reg.data(), kNElems, 1e-5f, 1.0f);
    const float err = asm_dispatch::detail::max_abs_diff_f32(out_ref.data(), out_reg.data(), kNElems);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t it = 0U; it < iters; ++it) {
      ref.rmsnorm_f32_512(src_x.data(), src_w.data(), out_ref.data(), kNElems, 1e-5f, 1.0f);
      sink += static_cast<double>(out_ref[it % kNElems]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0U; it < iters; ++it) {
      registry.rmsnorm_f32_512(src_x.data(), src_w.data(), out_reg.data(), kNElems, 1e-5f, 1.0f);
      sink += static_cast<double>(out_reg[it % kNElems]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench512_sink = sink;
    report.rows.push_back(detail::make_row(
        "rmsnorm_f32_512",
        asm_dispatch::detail::elapsed_us_per_iter(t0, t1, iters),
        asm_dispatch::detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-4f));
  }

  // 4. apply_grammar_bitmask_512
  {
    std::vector<float> base_logits(kVocabBench, 0.0f);
    std::vector<uint64_t> bitmask((kVocabBench + 63U) / 64U, 0ULL);
    for (size_t i = 0U; i < kVocabBench; ++i) {
      base_logits[i] = src_x[i % kNElems];
    }
    for (size_t w = 0U; w < bitmask.size(); ++w) {
      bitmask[w] = 0x55AA55AA55AA55AAULL ^ (static_cast<uint64_t>(w) * 0x9E3779B97F4A7C15ULL);
    }
    std::vector<float> l_ref = base_logits;
    std::vector<float> l_reg = base_logits;
    ref.apply_grammar_bitmask_512(l_ref.data(), bitmask.data(), kVocabBench);
    registry.apply_grammar_bitmask_512(l_reg.data(), bitmask.data(), kVocabBench);
    float err = 0.0f;
    for (size_t i = 0U; i < kVocabBench; ++i) {
      if (l_ref[i] != l_reg[i]) {
        const float d = std::fabs(l_ref[i] - l_reg[i]);
        err = std::isfinite(d) ? std::max(err, d) : std::numeric_limits<float>::infinity();
      }
    }
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t it = 0U; it < iters; ++it) {
      std::memcpy(l_ref.data(), base_logits.data(), kVocabBench * sizeof(float));
      ref.apply_grammar_bitmask_512(l_ref.data(), bitmask.data(), kVocabBench);
      sink += static_cast<double>(std::isfinite(l_ref[it % kVocabBench]) ? l_ref[it % kVocabBench] : 0.0f);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0U; it < iters; ++it) {
      std::memcpy(l_reg.data(), base_logits.data(), kVocabBench * sizeof(float));
      registry.apply_grammar_bitmask_512(l_reg.data(), bitmask.data(), kVocabBench);
      sink += static_cast<double>(std::isfinite(l_reg[it % kVocabBench]) ? l_reg[it % kVocabBench] : 0.0f);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench512_sink = sink;
    report.rows.push_back(detail::make_row(
        "apply_grammar_bitmask_512",
        asm_dispatch::detail::elapsed_us_per_iter(t0, t1, iters),
        asm_dispatch::detail::elapsed_us_per_iter(t1, t2, iters),
        err, 0.0f));
  }

  // 5. argmax_f32_512
  {
    const int32_t i0 = ref.argmax_f32_512(src_x.data(), kNElems);
    const int32_t i1 = registry.argmax_f32_512(src_x.data(), kNElems);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(ref.argmax_f32_512(src_x.data(), kNElems));
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(registry.argmax_f32_512(src_x.data(), kNElems));
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench512_sink = sink;
    report.rows.push_back(detail::make_row(
        "argmax_f32_512",
        asm_dispatch::detail::elapsed_us_per_iter(t0, t1, iters),
        asm_dispatch::detail::elapsed_us_per_iter(t1, t2, iters),
        static_cast<float>(std::abs(i0 - i1)), 0.0f));
  }

  // 6. silu_mul_f32_512
  {
    std::vector<float> out_ref(kNElems, 0.0f);
    std::vector<float> out_reg(kNElems, 0.0f);
    ref.silu_mul_f32_512(src_x.data(), src_w.data(), out_ref.data(), kNElems);
    registry.silu_mul_f32_512(src_x.data(), src_w.data(), out_reg.data(), kNElems);
    const float err = asm_dispatch::detail::max_abs_diff_f32(out_ref.data(), out_reg.data(), kNElems);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t it = 0U; it < iters; ++it) {
      ref.silu_mul_f32_512(src_x.data(), src_w.data(), out_ref.data(), kNElems);
      sink += static_cast<double>(out_ref[it % kNElems]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0U; it < iters; ++it) {
      registry.silu_mul_f32_512(src_x.data(), src_w.data(), out_reg.data(), kNElems);
      sink += static_cast<double>(out_reg[it % kNElems]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench512_sink = sink;
    report.rows.push_back(detail::make_row(
        "silu_mul_f32_512",
        asm_dispatch::detail::elapsed_us_per_iter(t0, t1, iters),
        asm_dispatch::detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-4f));
  }

  // 7. q4_0_q8_1_dot
  {
    const float r0 = ref.q4_0_q8_1_dot(w_q4_0.data(), x_q8_1.data(), kNBlocks);
    const float r1 = registry.q4_0_q8_1_dot(w_q4_0.data(), x_q8_1.data(), kNBlocks);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(ref.q4_0_q8_1_dot(w_q4_0.data(), x_q8_1.data(), kNBlocks));
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(registry.q4_0_q8_1_dot(w_q4_0.data(), x_q8_1.data(), kNBlocks));
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench512_sink = sink;
    report.rows.push_back(detail::make_row(
        "q4_0_q8_1_dot",
        asm_dispatch::detail::elapsed_us_per_iter(t0, t1, iters),
        asm_dispatch::detail::elapsed_us_per_iter(t1, t2, iters),
        std::fabs(r0 - r1), 1e-1f));
  }

  // 8. f16_to_f32
  std::vector<uint16_t> fp16_buf(kNElems, 0U);
  ref.f32_to_f16(src_x.data(), fp16_buf.data(), kNElems);
  {
    std::vector<float> out_ref(kNElems, 0.0f);
    std::vector<float> out_reg(kNElems, 0.0f);
    ref.f16_to_f32(fp16_buf.data(), out_ref.data(), kNElems);
    registry.f16_to_f32(fp16_buf.data(), out_reg.data(), kNElems);
    const float err = asm_dispatch::detail::max_abs_diff_f32(out_ref.data(), out_reg.data(), kNElems);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t it = 0U; it < iters; ++it) {
      ref.f16_to_f32(fp16_buf.data(), out_ref.data(), kNElems);
      sink += static_cast<double>(out_ref[it % kNElems]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0U; it < iters; ++it) {
      registry.f16_to_f32(fp16_buf.data(), out_reg.data(), kNElems);
      sink += static_cast<double>(out_reg[it % kNElems]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench512_sink = sink;
    report.rows.push_back(detail::make_row(
        "f16_to_f32",
        asm_dispatch::detail::elapsed_us_per_iter(t0, t1, iters),
        asm_dispatch::detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-6f));
  }

  // 9. f32_to_f16
  {
    std::vector<uint16_t> out_ref(kNElems, 0U);
    std::vector<uint16_t> out_reg(kNElems, 0U);
    ref.f32_to_f16(src_x.data(), out_ref.data(), kNElems);
    registry.f32_to_f16(src_x.data(), out_reg.data(), kNElems);
    float err = 0.0f;
    for (size_t i = 0U; i < kNElems; ++i) {
      if (out_ref[i] != out_reg[i]) {
        const float d = std::fabs(
            q8_fast::fp16_to_fp32_safe(out_ref[i]) -
            q8_fast::fp16_to_fp32_safe(out_reg[i]));
        err = std::max(err, d);
      }
    }
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t it = 0U; it < iters; ++it) {
      ref.f32_to_f16(src_x.data(), out_ref.data(), kNElems);
      sink += static_cast<double>(out_ref[it % kNElems]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0U; it < iters; ++it) {
      registry.f32_to_f16(src_x.data(), out_reg.data(), kNElems);
      sink += static_cast<double>(out_reg[it % kNElems]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench512_sink = sink;
    report.rows.push_back(detail::make_row(
        "f32_to_f16",
        asm_dispatch::detail::elapsed_us_per_iter(t0, t1, iters),
        asm_dispatch::detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-3f));
  }

  return report;
}

[[nodiscard]] inline Phase12BenchReport run_phase12_3tier_asm_benchmark(
    size_t iterations = 200U) {
  return run_phase12_3tier_asm_benchmark(make_dispatch_registry512(), iterations);
}

[[nodiscard]] inline std::string format_phase12_3tier_report(
    const Phase12BenchReport& report) {
  std::ostringstream os;
  os << "=== Phase 12 3-Tier SIMD Auto-Dispatch Benchmark ===\n";
  os << "Tier: " << to_string(report.tier)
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

}  // namespace strata::glimmer::asm_dispatch512
