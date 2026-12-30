#pragma once
// Linux x86_64 0-VRAM CPU Vision (mmproj) execution primitives adapted from upstream v0.2.38 (a722845c).
// Keeps 16 GiB RX 7800 XT VRAM completely free for LLM weights & KV cache while running mmproj in 32 GiB DDR5 RAM.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#if defined(__x86_64__) && (defined(__AVX2__) || defined(__FMA__))
#include <immintrin.h>
#endif

namespace strata::glimmer::vision_cpu_linux {

inline constexpr float kPerceptionEmbNormEps = 1e-6f;

/// Runtime/compile-time AVX2+FMA FP32 dot product for CPU mmproj linear projections (0 VRAM).
inline float dot_row_f32(const float* a, const float* b, int n) noexcept {
  int i = 0;
  float sum = 0.0f;
#if defined(__x86_64__) && defined(__AVX512F__)
  __m512 acc512 = _mm512_setzero_ps();
  for (; i + 16 <= n; i += 16) {
    __m512 va = _mm512_loadu_ps(a + i);
    __m512 vb = _mm512_loadu_ps(b + i);
    acc512 = _mm512_fmadd_ps(va, vb, acc512);
  }
  sum = _mm512_reduce_add_ps(acc512);
#elif defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
  __m256 acc = _mm256_setzero_ps();
  for (; i + 8 <= n; i += 8) {
    __m256 va = _mm256_loadu_ps(a + i);
    __m256 vb = _mm256_loadu_ps(b + i);
    acc = _mm256_fmadd_ps(va, vb, acc);
  }
  __m128 lo = _mm256_castps256_ps128(acc);
  __m128 hi = _mm256_extractf128_ps(acc, 1);
  __m128 s4 = _mm_add_ps(lo, hi);
  __m128 shuf = _mm_movehdup_ps(s4);
  __m128 s2 = _mm_add_ps(s4, shuf);
  shuf = _mm_movehl_ps(shuf, s2);
  sum = _mm_cvtss_f32(_mm_add_ss(s2, shuf));
#endif
  for (; i < n; ++i) sum += a[i] * b[i];
  return sum;
}

/// Weightless RMSNorm used by Muse-Glimmer Perception Encoder projector (upstream a722845c).
inline void rms_norm_inplace_no_weight(float* x, int n, float eps = kPerceptionEmbNormEps) noexcept {
  if (!x || n <= 0) return;
  double ss = 0.0;
  for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  const float safe_eps = (std::isfinite(eps) && eps > 1e-12f) ? eps : 1e-12f;
  const float denom = static_cast<float>(ss / static_cast<double>(n)) + safe_eps;
  if (!std::isfinite(denom) || denom <= 0.0f) {
    for (int i = 0; i < n; ++i) x[i] = 0.0f;
    return;
  }
  const float inv = 1.0f / std::sqrt(denom);
  for (int i = 0; i < n; ++i) x[i] *= inv;
}

/// 2x2 spatial token merge: [H, W, C] -> [H/2, W/2, 4*C] in row-major order.
inline bool spatial_merge_2x2(const float* src, int h, int w, int c, std::vector<float>& dst) {
  if (!src || h <= 0 || w <= 0 || c <= 0 || (h % 2) != 0 || (w % 2) != 0) return false;
  const size_t oh = static_cast<size_t>(h / 2);
  const size_t ow = static_cast<size_t>(w / 2);
  const size_t ch = static_cast<size_t>(c);
  if (ch > std::numeric_limits<size_t>::max() / 4U) return false;
  const size_t out_ch = ch * 4U;
  if (oh > std::numeric_limits<size_t>::max() / ow) return false;
  const size_t spatial = oh * ow;
  if (spatial > std::numeric_limits<size_t>::max() / out_ch) return false;
  dst.resize(spatial * out_ch);
  const size_t ws = static_cast<size_t>(w);
  for (size_t y = 0; y < oh; ++y) {
    for (size_t x = 0; x < ow; ++x) {
      float* out = dst.data() + (y * ow + x) * out_ch;
      const size_t ys[4] = {2U * y, 2U * y, 2U * y + 1U, 2U * y + 1U};
      const size_t xs[4] = {2U * x, 2U * x + 1U, 2U * x, 2U * x + 1U};
      for (size_t q = 0; q < 4U; ++q) {
        const float* in = src + (ys[q] * ws + xs[q]) * ch;
        for (size_t k = 0; k < ch; ++k) out[q * ch + k] = in[k];
      }
    }
  }
  return true;
}

}  // namespace strata::glimmer::vision_cpu_linux
