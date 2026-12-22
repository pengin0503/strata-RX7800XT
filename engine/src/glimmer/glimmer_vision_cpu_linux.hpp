#pragma once
// Linux x86_64 0-VRAM CPU Vision (mmproj) execution primitives adapted from upstream v0.2.38 (a722845c).
// Keeps 16 GiB RX 7800 XT VRAM completely free for LLM weights & KV cache while running mmproj in 32 GiB DDR5 RAM.

#include <cmath>
#include <cstddef>
#include <cstdint>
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
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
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
  const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
  for (int i = 0; i < n; ++i) x[i] *= inv;
}

/// 2x2 spatial token merge: [H, W, C] -> [H/2, W/2, 4*C] in row-major order.
inline bool spatial_merge_2x2(const float* src, int h, int w, int c, std::vector<float>& dst) {
  if (!src || h <= 0 || w <= 0 || c <= 0 || (h % 2) != 0 || (w % 2) != 0) return false;
  const int oh = h / 2;
  const int ow = w / 2;
  dst.resize(static_cast<size_t>(oh) * static_cast<size_t>(ow) * static_cast<size_t>(4 * c));
  for (int y = 0; y < oh; ++y) {
    for (int x = 0; x < ow; ++x) {
      float* out = dst.data() + (static_cast<size_t>(y) * ow + x) * (4 * c);
      const int ys[4] = {2 * y, 2 * y, 2 * y + 1, 2 * y + 1};
      const int xs[4] = {2 * x, 2 * x + 1, 2 * x, 2 * x + 1};
      for (int q = 0; q < 4; ++q) {
        const float* in = src + (static_cast<size_t>(ys[q]) * w + xs[q]) * c;
        for (int k = 0; k < c; ++k) out[q * c + k] = in[k];
      }
    }
  }
  return true;
}

}  // namespace strata::glimmer::vision_cpu_linux
