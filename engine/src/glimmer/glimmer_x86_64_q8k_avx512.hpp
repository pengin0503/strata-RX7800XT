#pragma once
// ============================================================================
// GGML Q8_K Superblock Quantization & Dot Product — x86-64 AVX-512F+BW+VNNI
// Namespace: strata::glimmer::x86_asm512_p15
// Includes glimmer_phase11_asm_dispatch.hpp without redefining its helpers.
// ============================================================================

#include "glimmer_phase11_asm_dispatch.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#endif

namespace strata::glimmer::x86_asm512_p15 {

inline constexpr size_t kQ8KBlockElems = 256U;
inline constexpr size_t kQ8KNumGroups = 16U;
inline constexpr size_t kQ8KGroupElems = 16U;

struct BlockQ8K {
  float d;
  int8_t qs[kQ8KBlockElems];
  int16_t bsums[kQ8KNumGroups];
};

static_assert(sizeof(BlockQ8K) == 292U, "BlockQ8K must be exactly 292 bytes");
static_assert(offsetof(BlockQ8K, d) == 0U, "BlockQ8K::d offset must be 0");
static_assert(offsetof(BlockQ8K, qs) == 4U, "BlockQ8K::qs offset must be 4");
static_assert(offsetof(BlockQ8K, bsums) == 260U, "BlockQ8K::bsums offset must be 260");

#if defined(GLIMMER_HAVE_X86_64_ASM)
extern "C" {
void glimmer_asm_quantize_q8k_avx512(const float* src, void* dst_q8k, size_t n_superblocks);
float glimmer_asm_q8k_dot_avx512(const void* a_q8k, const void* b_q8k, size_t n_superblocks);
}
#endif

[[nodiscard]] inline bool q8k_avx512_f_bw_vnni_ready() noexcept {
  static const bool ready = []() noexcept -> bool {
    const auto caps = strata::glimmer::asm_dispatch::detect_cpu_isa();
    if (!caps.has_avx512f || !caps.has_avx512_vnni) {
      return false;
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    unsigned int l7_eax = 0U;
    unsigned int l7_ebx = 0U;
    unsigned int l7_ecx = 0U;
    unsigned int l7_edx = 0U;
    if (__get_cpuid_count(7U, 0U, &l7_eax, &l7_ebx, &l7_ecx, &l7_edx) == 0) {
      return false;
    }
    const bool has_avx512bw = ((l7_ebx & (1U << 30U)) != 0U);
    return has_avx512bw;
#else
    return false;
#endif
  }();
  return ready;
}

inline void quantize_q8k_scalar(const float* src, void* dst_q8k,
                                size_t n_superblocks) noexcept {
  auto* dst = static_cast<BlockQ8K*>(dst_q8k);
  for (size_t b = 0U; b < n_superblocks; ++b) {
    const float* x = src + b * kQ8KBlockElems;
    BlockQ8K& blk = dst[b];

    float max_abs = 0.0f;
    for (size_t i = 0U; i < kQ8KBlockElems; ++i) {
      const float av = std::fabs(x[i]);
      if (av > max_abs) {
        max_abs = av;
      }
    }

    if (max_abs == 0.0f) {
      blk.d = 0.0f;
      std::memset(blk.qs, 0, sizeof(blk.qs));
      std::memset(blk.bsums, 0, sizeof(blk.bsums));
      continue;
    }

    const float d = max_abs / 127.0f;
    const float iscale = 127.0f / max_abs;
    blk.d = d;

    for (size_t g = 0U; g < kQ8KNumGroups; ++g) {
      int32_t gsum = 0;
      const size_t base = g * kQ8KGroupElems;
      for (size_t k = 0U; k < kQ8KGroupElems; ++k) {
        const float scaled = x[base + k] * iscale;
        const int32_t qi = static_cast<int32_t>(std::rint(scaled));
        const int8_t qc = static_cast<int8_t>(std::clamp(qi, -127, 127));
        blk.qs[base + k] = qc;
        gsum += static_cast<int32_t>(qc);
      }
      blk.bsums[g] = static_cast<int16_t>(gsum);
    }
  }
}

inline float q8k_dot_scalar(const void* a_q8k, const void* b_q8k,
                            size_t n_superblocks) noexcept {
  const auto* a = static_cast<const BlockQ8K*>(a_q8k);
  const auto* b = static_cast<const BlockQ8K*>(b_q8k);
  double acc = 0.0;

  for (size_t s = 0U; s < n_superblocks; ++s) {
    int32_t sumi = 0;
    for (size_t i = 0U; i < kQ8KBlockElems; ++i) {
      sumi += static_cast<int32_t>(a[s].qs[i]) * static_cast<int32_t>(b[s].qs[i]);
    }
    acc += static_cast<double>(a[s].d) * static_cast<double>(b[s].d) *
           static_cast<double>(sumi);
  }
  return static_cast<float>(acc);
}

inline void quantize_q8k(const float* src, void* dst_q8k,
                         size_t n_superblocks) noexcept {
#if defined(GLIMMER_HAVE_X86_64_ASM)
  if (q8k_avx512_f_bw_vnni_ready()) {
    glimmer_asm_quantize_q8k_avx512(src, dst_q8k, n_superblocks);
    return;
  }
#endif
  quantize_q8k_scalar(src, dst_q8k, n_superblocks);
}

inline float q8k_dot(const void* a_q8k, const void* b_q8k,
                     size_t n_superblocks) noexcept {
#if defined(GLIMMER_HAVE_X86_64_ASM)
  if (q8k_avx512_f_bw_vnni_ready()) {
    return glimmer_asm_q8k_dot_avx512(a_q8k, b_q8k, n_superblocks);
  }
#endif
  return q8k_dot_scalar(a_q8k, b_q8k, n_superblocks);
}

}  // namespace strata::glimmer::x86_asm512_p15
