#pragma once
// ============================================================================
// Meta Muse Glimmer 1.5 30B — Phase 11 x86-64 Assembly Runtime Auto-Dispatcher
// & Live ASM-vs-C++20 Benchmark Harness
//
// Namespace: strata::glimmer::asm_dispatch
// Provides:
//   - CpuIsaCapabilities + OS-safe CPUID / XGETBV (XCR0) detection
//   - AsmKernelRegistry function-pointer table matching Phase 11 x86-64 .S ABI
//   - Portable C++20 scalar reference implementations for all 7 kernels
//   - make_dispatch_registry() with GLIMMER_HAVE_X86_64_ASM gating
//   - AsmBenchRow / AsmBenchReport / run_phase11_asm_vs_cpp_benchmark()
//   - format_phase11_asm_bench_report()
// ============================================================================

#include "glimmer_q8_1_quant_fast.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#endif

namespace strata::glimmer::asm_dispatch {

inline constexpr size_t kQ8BlockElems = 32U;
inline constexpr size_t kQ8_0BlockBytes = 34U;  // fp16 d (2) + int8_t qs[32]
inline constexpr size_t kQ8_1BlockBytes = 36U;  // fp16 d (2) + fp16 s (2) + int8_t qs[32]
inline constexpr size_t kFfnAbsmaxBlockElems = 256U;
inline constexpr float kFwht128Scale = 0.08838834764831845f;  // 1 / sqrt(128)

// ============================================================================
// CPU ISA Capability Detection (CPUID + XGETBV XCR0 OS-Save Guard)
// ============================================================================
struct CpuIsaCapabilities {
  bool has_avx2 = false;
  bool has_fma = false;
  bool has_f16c = false;
  bool has_avx_vnni = false;
  bool has_avx512f = false;
  bool has_avx512_vnni = false;

  [[nodiscard]] constexpr bool avx2_fma_f16c_ready() const noexcept {
    return has_avx2 && has_fma && has_f16c;
  }

  [[nodiscard]] constexpr bool avx512_ready() const noexcept {
    return has_avx512f;
  }
};

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
inline uint64_t read_xcr0_safe() noexcept {
  uint32_t eax = 0U;
  uint32_t edx = 0U;
  __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0U));
  return (static_cast<uint64_t>(edx) << 32U) | static_cast<uint64_t>(eax);
}

[[nodiscard]] inline CpuIsaCapabilities detect_cpu_isa() noexcept {
  CpuIsaCapabilities caps{};

  unsigned int max_leaf = __get_cpuid_max(0U, nullptr);
  if (max_leaf < 1U) {
    return caps;
  }

  unsigned int eax = 0U;
  unsigned int ebx = 0U;
  unsigned int ecx = 0U;
  unsigned int edx = 0U;
  if (__get_cpuid(1U, &eax, &ebx, &ecx, &edx) == 0) {
    return caps;
  }

  // Verify OSXSAVE (ECX bit 27) and AVX (ECX bit 28) before calling xgetbv.
  const bool osxsave = ((ecx & (1U << 27U)) != 0U);
  const bool avx_hw = ((ecx & (1U << 28U)) != 0U);
  const bool fma_hw = ((ecx & (1U << 12U)) != 0U);
  const bool f16c_hw = ((ecx & (1U << 29U)) != 0U);

  if (!osxsave || !avx_hw) {
    return caps;
  }

  const uint64_t xcr0 = read_xcr0_safe();
  // OS must save XMM (bit 1) and YMM (bit 2) state for AVX/AVX2/FMA/F16C.
  const bool os_ymm_enabled = ((xcr0 & 0x06ULL) == 0x06ULL);
  if (!os_ymm_enabled) {
    return caps;
  }

  // OS must additionally save opmask (bit 5), ZMM_Hi256 (bit 6), Hi16_ZMM (bit 7).
  const bool os_zmm_enabled = ((xcr0 & 0xE6ULL) == 0xE6ULL);

  caps.has_fma = fma_hw;
  caps.has_f16c = f16c_hw;

  if (max_leaf >= 7U) {
    unsigned int l7_eax = 0U;
    unsigned int l7_ebx = 0U;
    unsigned int l7_ecx = 0U;
    unsigned int l7_edx = 0U;
    if (__get_cpuid_count(7U, 0U, &l7_eax, &l7_ebx, &l7_ecx, &l7_edx) != 0) {
      caps.has_avx2 = ((l7_ebx & (1U << 5U)) != 0U);
      if (os_zmm_enabled) {
        caps.has_avx512f = ((l7_ebx & (1U << 16U)) != 0U);
        caps.has_avx512_vnni = ((l7_ecx & (1U << 11U)) != 0U);
      }
    }

    // CPUID.(EAX=07H, ECX=01H): EAX bit 4 = AVX-VNNI
    unsigned int l7s1_eax = 0U;
    unsigned int l7s1_ebx = 0U;
    unsigned int l7s1_ecx = 0U;
    unsigned int l7s1_edx = 0U;
    if (__get_cpuid_count(7U, 1U, &l7s1_eax, &l7s1_ebx, &l7s1_ecx, &l7s1_edx) != 0) {
      caps.has_avx_vnni = ((l7s1_eax & (1U << 4U)) != 0U);
    }
  }

  return caps;
}
#else
[[nodiscard]] inline CpuIsaCapabilities detect_cpu_isa() noexcept {
  return CpuIsaCapabilities{};
}
#endif

// ============================================================================
// Optional extern "C" Phase 11 x86-64 AVX2 Assembly Entry Points
// ============================================================================
#if defined(GLIMMER_HAVE_X86_64_ASM)
extern "C" {
float glimmer_asm_q8_0_q8_1_dot_avx2(const void* w_q8_0, const void* x_q8_1, size_t n_blocks);
void glimmer_asm_quantize_q8_1_row_avx2(const float* src, void* dst_q8_1, size_t n_blocks);
void glimmer_asm_fwht128_inplace_avx2(float* x);
void glimmer_asm_rmsnorm_f32_avx2(const float* x, const float* w, float* out, size_t n,
                                  float eps, float weight_offset);
float glimmer_asm_vec_dot_f32_avx2(const float* a, const float* b, size_t n);
void glimmer_asm_rope_apply_f32_avx2(float* qk, const float* cos_tbl, const float* sin_tbl,
                                     size_t half_dim);
void glimmer_asm_ffn_block_absmax_avx2(const float* gate, float* block_max_out, size_t num_blocks);
}
#endif

// ============================================================================
// Portable C++20 Scalar Reference Implementations (All 7 Phase 11 Kernels)
// ============================================================================
inline float scalar_q8_0_q8_1_dot(const void* w_q8_0, const void* x_q8_1,
                                  size_t n_blocks) noexcept {
  const auto* w_bytes = static_cast<const uint8_t*>(w_q8_0);
  const auto* x_bytes = static_cast<const uint8_t*>(x_q8_1);
  double acc = 0.0;

  for (size_t b = 0; b < n_blocks; ++b) {
    const uint8_t* wb = w_bytes + b * kQ8_0BlockBytes;
    const uint8_t* xb = x_bytes + b * kQ8_1BlockBytes;

    const float dw = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(wb));
    const float dx = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(xb));

    int32_t sumi = 0;
    for (size_t i = 0; i < kQ8BlockElems; ++i) {
      const int8_t qw = static_cast<int8_t>(wb[2U + i]);
      const int8_t qx = static_cast<int8_t>(xb[4U + i]);
      sumi += static_cast<int32_t>(qw) * static_cast<int32_t>(qx);
    }
    acc += static_cast<double>(dw) * static_cast<double>(dx) * static_cast<double>(sumi);
  }
  return static_cast<float>(acc);
}

inline void scalar_quantize_q8_1_row(const float* src, void* dst_q8_1,
                                     size_t n_blocks) noexcept {
  auto* dst_bytes = static_cast<uint8_t*>(dst_q8_1);

  for (size_t b = 0; b < n_blocks; ++b) {
    const float* x = src + b * kQ8BlockElems;
    uint8_t* out = dst_bytes + b * kQ8_1BlockBytes;

    float amax = 0.0f;
    for (size_t i = 0; i < kQ8BlockElems; ++i) {
      const float v = q8_fast::sanitize_f32(x[i]);
      amax = std::max(amax, std::fabs(v));
    }

    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;

    int32_t sum_q = 0;
    for (size_t i = 0; i < kQ8BlockElems; ++i) {
      const float v = q8_fast::sanitize_f32(x[i]);
      const int32_t qi = static_cast<int32_t>(std::lrintf(v * id));
      const int8_t qc = static_cast<int8_t>(std::clamp(qi, -127, 127));
      out[4U + i] = static_cast<uint8_t>(qc);
      sum_q += static_cast<int32_t>(qc);
    }

    const uint16_t d_h = q8_fast::fp32_to_fp16_rne_safe(d);
    const float d_quant = q8_fast::fp16_to_fp32_safe(d_h);
    const uint16_t s_h = q8_fast::fp32_to_fp16_rne_safe(d_quant * static_cast<float>(sum_q));
    q8_fast::write_le_u16(out, d_h);
    q8_fast::write_le_u16(out + 2U, s_h);
  }
}

inline void scalar_fwht128_inplace(float* x) noexcept {
  for (size_t h = 1U; h < 128U; h <<= 1U) {
    const size_t step = h << 1U;
    for (size_t i = 0U; i < 128U; i += step) {
      for (size_t j = 0U; j < h; ++j) {
        const float u = x[i + j];
        const float v = x[i + j + h];
        x[i + j] = u + v;
        x[i + j + h] = u - v;
      }
    }
  }
  for (size_t i = 0U; i < 128U; ++i) {
    x[i] *= kFwht128Scale;
  }
}

inline void scalar_rmsnorm_f32(const float* x, const float* w, float* out, size_t n,
                               float eps, float weight_offset) noexcept {
  if (n == 0U) {
    return;
  }
  double sum_sq = 0.0;
  for (size_t i = 0U; i < n; ++i) {
    const double v = static_cast<double>(x[i]);
    sum_sq += v * v;
  }
  const float inv_rms =
      static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(n) + static_cast<double>(eps)));
  for (size_t i = 0U; i < n; ++i) {
    out[i] = x[i] * inv_rms * (w[i] + weight_offset);
  }
}

inline float scalar_vec_dot_f32(const float* a, const float* b, size_t n) noexcept {
  double acc = 0.0;
  for (size_t i = 0U; i < n; ++i) {
    acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  }
  return static_cast<float>(acc);
}

inline void scalar_rope_apply_f32(float* qk, const float* cos_tbl, const float* sin_tbl,
                                  size_t half_dim) noexcept {
  for (size_t i = 0U; i < half_dim; ++i) {
    const float q0 = qk[i];
    const float q1 = qk[i + half_dim];
    const float c = cos_tbl[i];
    const float s = sin_tbl[i];
    qk[i] = q0 * c - q1 * s;
    qk[i + half_dim] = q0 * s + q1 * c;
  }
}

inline void scalar_ffn_block_absmax(const float* gate, float* block_max_out,
                                    size_t num_blocks) noexcept {
  for (size_t b = 0U; b < num_blocks; ++b) {
    const float* src = gate + b * kFfnAbsmaxBlockElems;
    float amax = 0.0f;
    for (size_t i = 0U; i < kFfnAbsmaxBlockElems; ++i) {
      const float av = std::fabs(src[i]);
      if (av > amax) {
        amax = av;
      }
    }
    block_max_out[b] = amax;
  }
}

// ============================================================================
// Function-Pointer Registry & Runtime Auto-Dispatcher
// ============================================================================
struct AsmKernelRegistry {
  float (*q8_0_q8_1_dot)(const void* w_q8_0, const void* x_q8_1, size_t n_blocks) = nullptr;
  void (*quantize_q8_1_row)(const float* src, void* dst_q8_1, size_t n_blocks) = nullptr;
  void (*fwht128_inplace)(float* x) = nullptr;
  void (*rmsnorm_f32)(const float* x, const float* w, float* out, size_t n,
                      float eps, float weight_offset) = nullptr;
  float (*vec_dot_f32)(const float* a, const float* b, size_t n) = nullptr;
  void (*rope_apply_f32)(float* qk, const float* cos_tbl, const float* sin_tbl,
                         size_t half_dim) = nullptr;
  void (*ffn_block_absmax)(const float* gate, float* block_max_out, size_t num_blocks) = nullptr;

  bool using_asm = false;
  CpuIsaCapabilities caps{};
  const char* backend_name = "scalar_cpp20";
};

[[nodiscard]] inline AsmKernelRegistry make_scalar_registry(
    const CpuIsaCapabilities& caps = detect_cpu_isa()) noexcept {
  AsmKernelRegistry reg{};
  reg.q8_0_q8_1_dot = &scalar_q8_0_q8_1_dot;
  reg.quantize_q8_1_row = &scalar_quantize_q8_1_row;
  reg.fwht128_inplace = &scalar_fwht128_inplace;
  reg.rmsnorm_f32 = &scalar_rmsnorm_f32;
  reg.vec_dot_f32 = &scalar_vec_dot_f32;
  reg.rope_apply_f32 = &scalar_rope_apply_f32;
  reg.ffn_block_absmax = &scalar_ffn_block_absmax;
  reg.using_asm = false;
  reg.caps = caps;
  reg.backend_name = "scalar_cpp20";
  return reg;
}

[[nodiscard]] inline AsmKernelRegistry make_dispatch_registry(
    bool allow_asm = true,
    const CpuIsaCapabilities& caps = detect_cpu_isa()) noexcept {
  AsmKernelRegistry reg = make_scalar_registry(caps);
#if defined(GLIMMER_HAVE_X86_64_ASM)
  if (allow_asm && caps.avx2_fma_f16c_ready()) {
    reg.q8_0_q8_1_dot = &glimmer_asm_q8_0_q8_1_dot_avx2;
    reg.quantize_q8_1_row = &glimmer_asm_quantize_q8_1_row_avx2;
    reg.fwht128_inplace = &glimmer_asm_fwht128_inplace_avx2;
    reg.rmsnorm_f32 = &glimmer_asm_rmsnorm_f32_avx2;
    reg.vec_dot_f32 = &glimmer_asm_vec_dot_f32_avx2;
    reg.rope_apply_f32 = &glimmer_asm_rope_apply_f32_avx2;
    reg.ffn_block_absmax = &glimmer_asm_ffn_block_absmax_avx2;
    reg.using_asm = true;
    reg.backend_name = "x86_64_avx2_fma_f16c_asm";
  }
#else
  (void)allow_asm;
#endif
  return reg;
}

// ============================================================================
// Live ASM-vs-C++20 Benchmark Harness & Report Formatter
// ============================================================================
struct AsmBenchRow {
  std::string name;
  double cpp_us = 0.0;
  double asm_us = 0.0;
  double speedup = 0.0;
  float max_abs_err = 0.0f;
  bool passed = false;
};

struct AsmBenchReport {
  std::string backend_name;
  CpuIsaCapabilities caps{};
  size_t iterations = 0U;
  std::vector<AsmBenchRow> rows;
};

namespace detail {
inline volatile double g_bench_sink = 0.0;

inline double elapsed_us_per_iter(
    std::chrono::steady_clock::time_point t0,
    std::chrono::steady_clock::time_point t1,
    size_t iterations) noexcept {
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
  const double us = static_cast<double>(ns) / 1000.0;
  const double denom = static_cast<double>(std::max<size_t>(1U, iterations));
  return std::max(1e-6, us / denom);
}

inline float max_abs_diff_f32(const float* a, const float* b, size_t n) noexcept {
  float m = 0.0f;
  for (size_t i = 0U; i < n; ++i) {
    m = std::max(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

inline float max_abs_diff_bytes(const uint8_t* a, const uint8_t* b, size_t n) noexcept {
  float m = 0.0f;
  for (size_t i = 0U; i < n; ++i) {
    const int diff = std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i]));
    m = std::max(m, static_cast<float>(diff));
  }
  return m;
}

inline AsmBenchRow finalize_row(const char* name, double cpp_us, double asm_us,
                                float max_err, float tol) {
  AsmBenchRow row{};
  row.name = name;
  row.cpp_us = cpp_us;
  row.asm_us = asm_us;
  row.speedup = (asm_us > 0.0) ? (cpp_us / asm_us) : 0.0;
  row.max_abs_err = max_err;
  row.passed = std::isfinite(cpp_us) && std::isfinite(asm_us) &&
               (cpp_us > 0.0) && (asm_us > 0.0) &&
               std::isfinite(max_err) && (max_err <= tol);
  return row;
}
}  // namespace detail

[[nodiscard]] inline AsmBenchReport run_phase11_asm_vs_cpp_benchmark(
    const AsmKernelRegistry& registry,
    size_t iterations = 200U) {
  const size_t iters = std::max<size_t>(1U, iterations);
  const AsmKernelRegistry ref = make_scalar_registry(registry.caps);

  AsmBenchReport report{};
  report.backend_name = registry.backend_name ? registry.backend_name : "unknown";
  report.caps = registry.caps;
  report.iterations = iters;
  report.rows.reserve(7U);

  // Deterministic input fixtures sized to representative Glimmer shapes.
  constexpr size_t kNBlocks = 208U;  // hidden_size = 6656
  constexpr size_t kNElems = kNBlocks * kQ8BlockElems;
  constexpr size_t kHalfDim = 64U;   // head_dim = 128

  std::vector<float> src_x(kNElems);
  std::vector<float> src_w(kNElems);
  for (size_t i = 0U; i < kNElems; ++i) {
    const float fi = static_cast<float>(i);
    src_x[i] = std::sin(fi * 0.013f) * 2.5f + std::cos(fi * 0.007f) * 0.5f;
    src_w[i] = std::cos(fi * 0.017f) * 1.25f;
  }

  // Build Q8_0 weights & Q8_1 activations.
  std::vector<uint8_t> w_q8_0(kNBlocks * kQ8_0BlockBytes, 0U);
  for (size_t b = 0U; b < kNBlocks; ++b) {
    uint8_t* wb = w_q8_0.data() + b * kQ8_0BlockBytes;
    float amax = 0.0f;
    for (size_t i = 0U; i < kQ8BlockElems; ++i) {
      amax = std::max(amax, std::fabs(src_w[b * kQ8BlockElems + i]));
    }
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    q8_fast::write_le_u16(wb, q8_fast::fp32_to_fp16_rne_safe(d));
    for (size_t i = 0U; i < kQ8BlockElems; ++i) {
      const int32_t q = std::clamp(
          static_cast<int32_t>(std::lrintf(src_w[b * kQ8BlockElems + i] * id)), -127, 127);
      wb[2U + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
    }
  }

  std::vector<uint8_t> x_q8_1_ref(kNBlocks * kQ8_1BlockBytes, 0U);
  std::vector<uint8_t> x_q8_1_reg(kNBlocks * kQ8_1BlockBytes, 0U);
  ref.quantize_q8_1_row(src_x.data(), x_q8_1_ref.data(), kNBlocks);

  // 1. q8_0_q8_1_dot
  {
    const float r0 = ref.q8_0_q8_1_dot(w_q8_0.data(), x_q8_1_ref.data(), kNBlocks);
    const float r1 = registry.q8_0_q8_1_dot(w_q8_0.data(), x_q8_1_ref.data(), kNBlocks);
    const auto t0 = std::chrono::steady_clock::now();
    double sink = 0.0;
    for (size_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(ref.q8_0_q8_1_dot(w_q8_0.data(), x_q8_1_ref.data(), kNBlocks));
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(registry.q8_0_q8_1_dot(w_q8_0.data(), x_q8_1_ref.data(), kNBlocks));
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_sink = sink;
    report.rows.push_back(detail::finalize_row(
        "q8_0_q8_1_dot",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        std::fabs(r0 - r1), 1e-1f));
  }

  // 2. quantize_q8_1_row
  {
    ref.quantize_q8_1_row(src_x.data(), x_q8_1_ref.data(), kNBlocks);
    registry.quantize_q8_1_row(src_x.data(), x_q8_1_reg.data(), kNBlocks);
    float err = 0.0f;
    for (size_t b = 0U; b < kNBlocks; ++b) {
      const uint8_t* br = x_q8_1_ref.data() + b * kQ8_1BlockBytes;
      const uint8_t* ba = x_q8_1_reg.data() + b * kQ8_1BlockBytes;
      const float dr = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(br));
      const float da = q8_fast::fp16_to_fp32_safe(q8_fast::read_le_u16(ba));
      for (size_t i = 0U; i < kQ8BlockElems; ++i) {
        const float vr = dr * static_cast<float>(static_cast<int8_t>(br[4U + i]));
        const float va = da * static_cast<float>(static_cast<int8_t>(ba[4U + i]));
        const float d = std::fabs(vr - va);
        if (d > err) err = d;
      }
    }
    const auto t0 = std::chrono::steady_clock::now();
    double sink = 0.0;
    for (size_t it = 0U; it < iters; ++it) {
      ref.quantize_q8_1_row(src_x.data(), x_q8_1_ref.data(), kNBlocks);
      sink += static_cast<double>(x_q8_1_ref[it % x_q8_1_ref.size()]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0U; it < iters; ++it) {
      registry.quantize_q8_1_row(src_x.data(), x_q8_1_reg.data(), kNBlocks);
      sink += static_cast<double>(x_q8_1_reg[it % x_q8_1_reg.size()]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_sink = sink;
    report.rows.push_back(detail::finalize_row(
        "quantize_q8_1_row",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1.0f));
  }

  // 3. fwht128_inplace
  {
    std::vector<float> buf_ref(src_x.begin(), src_x.begin() + 128);
    std::vector<float> buf_reg = buf_ref;
    ref.fwht128_inplace(buf_ref.data());
    registry.fwht128_inplace(buf_reg.data());
    const float err = detail::max_abs_diff_f32(buf_ref.data(), buf_reg.data(), 128U);
    const auto t0 = std::chrono::steady_clock::now();
    double sink = 0.0;
    for (size_t it = 0U; it < iters; ++it) {
      std::memcpy(buf_ref.data(), src_x.data(), 128U * sizeof(float));
      ref.fwht128_inplace(buf_ref.data());
      sink += static_cast<double>(buf_ref[it & 127U]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0U; it < iters; ++it) {
      std::memcpy(buf_reg.data(), src_x.data(), 128U * sizeof(float));
      registry.fwht128_inplace(buf_reg.data());
      sink += static_cast<double>(buf_reg[it & 127U]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_sink = sink;
    report.rows.push_back(detail::finalize_row(
        "fwht128_inplace",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-4f));
  }

  // 4. rmsnorm_f32
  {
    std::vector<float> out_ref(kNElems, 0.0f);
    std::vector<float> out_reg(kNElems, 0.0f);
    ref.rmsnorm_f32(src_x.data(), src_w.data(), out_ref.data(), kNElems, 1e-5f, 1.0f);
    registry.rmsnorm_f32(src_x.data(), src_w.data(), out_reg.data(), kNElems, 1e-5f, 1.0f);
    const float err = detail::max_abs_diff_f32(out_ref.data(), out_reg.data(), kNElems);
    const auto t0 = std::chrono::steady_clock::now();
    double sink = 0.0;
    for (size_t it = 0U; it < iters; ++it) {
      ref.rmsnorm_f32(src_x.data(), src_w.data(), out_ref.data(), kNElems, 1e-5f, 1.0f);
      sink += static_cast<double>(out_ref[it % kNElems]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0U; it < iters; ++it) {
      registry.rmsnorm_f32(src_x.data(), src_w.data(), out_reg.data(), kNElems, 1e-5f, 1.0f);
      sink += static_cast<double>(out_reg[it % kNElems]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_sink = sink;
    report.rows.push_back(detail::finalize_row(
        "rmsnorm_f32",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-4f));
  }

  // 5. vec_dot_f32
  {
    const float r0 = ref.vec_dot_f32(src_x.data(), src_w.data(), kNElems);
    const float r1 = registry.vec_dot_f32(src_x.data(), src_w.data(), kNElems);
    const auto t0 = std::chrono::steady_clock::now();
    double sink = 0.0;
    for (size_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(ref.vec_dot_f32(src_x.data(), src_w.data(), kNElems));
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0U; it < iters; ++it) {
      sink += static_cast<double>(registry.vec_dot_f32(src_x.data(), src_w.data(), kNElems));
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_sink = sink;
    report.rows.push_back(detail::finalize_row(
        "vec_dot_f32",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        std::fabs(r0 - r1), 1e-2f));
  }

  // 6. rope_apply_f32
  {
    std::vector<float> cos_tbl(kHalfDim);
    std::vector<float> sin_tbl(kHalfDim);
    for (size_t i = 0U; i < kHalfDim; ++i) {
      const float angle = static_cast<float>(i) * 0.05f;
      cos_tbl[i] = std::cos(angle);
      sin_tbl[i] = std::sin(angle);
    }
    std::vector<float> qk_ref(src_x.begin(), src_x.begin() + static_cast<std::ptrdiff_t>(kHalfDim * 2U));
    std::vector<float> qk_reg = qk_ref;
    ref.rope_apply_f32(qk_ref.data(), cos_tbl.data(), sin_tbl.data(), kHalfDim);
    registry.rope_apply_f32(qk_reg.data(), cos_tbl.data(), sin_tbl.data(), kHalfDim);
    const float err = detail::max_abs_diff_f32(qk_ref.data(), qk_reg.data(), kHalfDim * 2U);
    const auto t0 = std::chrono::steady_clock::now();
    double sink = 0.0;
    for (size_t it = 0U; it < iters; ++it) {
      std::memcpy(qk_ref.data(), src_x.data(), (kHalfDim * 2U) * sizeof(float));
      ref.rope_apply_f32(qk_ref.data(), cos_tbl.data(), sin_tbl.data(), kHalfDim);
      sink += static_cast<double>(qk_ref[it % (kHalfDim * 2U)]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0U; it < iters; ++it) {
      std::memcpy(qk_reg.data(), src_x.data(), (kHalfDim * 2U) * sizeof(float));
      registry.rope_apply_f32(qk_reg.data(), cos_tbl.data(), sin_tbl.data(), kHalfDim);
      sink += static_cast<double>(qk_reg[it % (kHalfDim * 2U)]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_sink = sink;
    report.rows.push_back(detail::finalize_row(
        "rope_apply_f32",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-4f));
  }

  // 7. ffn_block_absmax (78 blocks x 256 floats = 19968 Glimmer intermediate dim)
  {
    constexpr size_t kFfnBlocks = 78U;
    std::vector<float> src_ffn(kFfnBlocks * kFfnAbsmaxBlockElems);
    for (size_t i = 0U; i < src_ffn.size(); ++i) {
      src_ffn[i] = src_x[i % kNElems];
    }
    std::vector<float> max_ref(kFfnBlocks, 0.0f);
    std::vector<float> max_reg(kFfnBlocks, 0.0f);
    ref.ffn_block_absmax(src_ffn.data(), max_ref.data(), kFfnBlocks);
    registry.ffn_block_absmax(src_ffn.data(), max_reg.data(), kFfnBlocks);
    const float err = detail::max_abs_diff_f32(max_ref.data(), max_reg.data(), kFfnBlocks);
    const auto t0 = std::chrono::steady_clock::now();
    double sink = 0.0;
    for (size_t it = 0U; it < iters; ++it) {
      ref.ffn_block_absmax(src_ffn.data(), max_ref.data(), kFfnBlocks);
      sink += static_cast<double>(max_ref[it % kFfnBlocks]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0U; it < iters; ++it) {
      registry.ffn_block_absmax(src_ffn.data(), max_reg.data(), kFfnBlocks);
      sink += static_cast<double>(max_reg[it % kFfnBlocks]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    detail::g_bench_sink = sink;
    report.rows.push_back(detail::finalize_row(
        "ffn_block_absmax",
        detail::elapsed_us_per_iter(t0, t1, iters),
        detail::elapsed_us_per_iter(t1, t2, iters),
        err, 1e-6f));
  }

  return report;
}

[[nodiscard]] inline std::string format_phase11_asm_bench_report(
    const AsmBenchReport& report) {
  std::ostringstream os;
  os << "=== Phase 11 ASM-vs-C++20 Dispatch Benchmark ===\n";
  os << "Backend: " << report.backend_name
     << " | Iterations: " << report.iterations << "\n";
  os << "ISA: AVX2=" << (report.caps.has_avx2 ? 1 : 0)
     << " FMA=" << (report.caps.has_fma ? 1 : 0)
     << " F16C=" << (report.caps.has_f16c ? 1 : 0)
     << " AVX-VNNI=" << (report.caps.has_avx_vnni ? 1 : 0)
     << " AVX512F=" << (report.caps.has_avx512f ? 1 : 0)
     << " AVX512-VNNI=" << (report.caps.has_avx512_vnni ? 1 : 0) << "\n";
  os << std::left << std::setw(22) << "Kernel"
     << std::right << std::setw(12) << "C++20 (us)"
     << std::setw(12) << "Reg (us)"
     << std::setw(10) << "Speedup"
     << std::setw(14) << "MaxAbsErr"
     << std::setw(8) << "Status" << "\n";
  os << std::string(78, '-') << "\n";

  for (const auto& row : report.rows) {
    os << std::left << std::setw(22) << row.name
       << std::right << std::fixed << std::setprecision(4)
       << std::setw(12) << row.cpp_us
       << std::setw(12) << row.asm_us
       << std::setprecision(2) << std::setw(9) << row.speedup << "x"
       << std::scientific << std::setprecision(2) << std::setw(14) << row.max_abs_err
       << std::setw(8) << (row.passed ? "PASS" : "FAIL") << "\n";
  }
  return os.str();
}

}  // namespace strata::glimmer::asm_dispatch
