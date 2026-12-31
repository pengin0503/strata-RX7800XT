#include "glimmer_cpu_backend.hpp"
#if __has_include("strata/core/external_wave2_adapt.hpp")
#include "strata/core/external_wave2_adapt.hpp"
#define STRATA_GLIMMER_CPU_HAS_EXT_WAVE2 1
#else
#define STRATA_GLIMMER_CPU_HAS_EXT_WAVE2 0
#endif
#include "rdna3_vgpr_audit.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include "../common/device_math.cuh"
#include <limits>
#include <string>
#if (defined(__AVX2__) && defined(__FMA__)) || defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace strata::glimmer::cpu {

namespace {

#if defined(__AVX512F__) && defined(__AVX512DQ__)
[[nodiscard]] inline __m512 sanitize_finite_ps_512(__m512 v) noexcept {
  const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
  const __mmask16 finite_mask = _mm512_cmpneq_epi32_mask(
      _mm512_and_si512(_mm512_castps_si512(v), exp_mask), exp_mask);
  return _mm512_maskz_mov_ps(finite_mask, v);
}

[[nodiscard]] inline __m512 fast_exp_avx512(__m512 x) noexcept {
  const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
  const __m512 ln2_hi = _mm512_set1_ps(0.693145751953125f);
  const __m512 ln2_lo = _mm512_set1_ps(1.428606765330187045e-6f);
  x = _mm512_max_ps(_mm512_set1_ps(-87.33654475f), _mm512_min_ps(_mm512_set1_ps(88.72283905f), x));
  const __m512 z = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m512 r = _mm512_fnmadd_ps(z, ln2_hi, x);
  r = _mm512_fnmadd_ps(z, ln2_lo, r);
  __m512 p = _mm512_set1_ps(1.0f / 720.0f);
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 120.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
  const __m512i n = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(z), _mm512_set1_epi32(127)), 23);
  return _mm512_mul_ps(p, _mm512_castsi512_ps(n));
}
#endif

#if defined(__AVX2__) && defined(__FMA__)
[[nodiscard]] inline __m256 sanitize_finite_ps(__m256 v) noexcept {
  const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
  const __m256i vi = _mm256_castps_si256(v);
  const __m256i is_inf_or_nan = _mm256_cmpeq_epi32(_mm256_and_si256(vi, exp_mask), exp_mask);
  return _mm256_andnot_ps(_mm256_castsi256_ps(is_inf_or_nan), v);
}

[[nodiscard]] inline float hsum256_ps(__m256 v) noexcept {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

[[nodiscard]] inline double hsum256_pd(__m256d v) noexcept {
  __m128d s = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
  s = _mm_add_sd(s, _mm_unpackhi_pd(s, s));
  return _mm_cvtsd_f64(s);
}

[[nodiscard]] inline __m256 fast_exp_avx2(__m256 x) noexcept {
  const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
  const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
  const __m256 ln2_lo = _mm256_set1_ps(1.428606765330187045e-6f);
  x = _mm256_max_ps(_mm256_set1_ps(-87.33654475f), _mm256_min_ps(_mm256_set1_ps(88.72283905f), x));
  const __m256 z = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(z, ln2_hi, x);
  r = _mm256_fnmadd_ps(z, ln2_lo, r);
  __m256 p = _mm256_set1_ps(1.0f / 720.0f);
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
  const __m256i n = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(z), _mm256_set1_epi32(127)), 23);
  return _mm256_mul_ps(p, _mm256_castsi256_ps(n));
}
#endif

[[nodiscard]] inline float safe_exp_diff(float a, float b) noexcept {
  if (!std::isfinite(a) || !std::isfinite(b)) return 0.0f;
  const float d = a - b;
  if (d <= -88.0f) return 0.0f;
  if (d >= 0.0f) return 1.0f;
  return std::exp(d);
}

// Wave s11p68: delegate to canonical strata::src_common::safe_{sigmoid,silu}_80_fast.
[[nodiscard]] inline float safe_sigmoid(float x) noexcept {
  if (std::isnan(x)) return 0.5f;
  if (x >= 80.0f) return 1.0f;
  if (x <= -80.0f) return 0.0f;
  return ::strata::src_common::safe_sigmoid_80_fast(x);
}

[[nodiscard]] inline float safe_silu(float g) noexcept {
  if (std::isnan(g)) return 0.0f;
  if (g < -80.0f) return 0.0f;
  if (g > 80.0f) return g;
  return ::strata::src_common::safe_silu_80_fast(g);
}

}  // namespace

void centered_rmsnorm(std::span<const float> x,
                      std::span<const float> w,
                      std::span<float> y,
                      float eps,
                      float weight_shift) noexcept {
  const size_t n = x.size();
  if (n == 0 || w.size() != n || y.size() != n || !std::isfinite(eps) || eps < 0.0f) return;
  const double safe_eps = (eps > 0.0f) ? static_cast<double>(eps) : 1e-12;
  const float* xp = x.data();
  const float* wp = w.data();
  float* yp = y.data();
  size_t i = 0;
  double sum_sq = 0.0;
#if defined(__AVX2__) && defined(__FMA__)
  __m256d acc0 = _mm256_setzero_pd(), acc1 = _mm256_setzero_pd();
  for (; i + 8U <= n; i += 8U) {
    const __m256 vx = sanitize_finite_ps(_mm256_loadu_ps(xp + i));
    const __m256d lo = _mm256_cvtps_pd(_mm256_castps256_ps128(vx));
    const __m256d hi = _mm256_cvtps_pd(_mm256_extractf128_ps(vx, 1));
    acc0 = _mm256_fmadd_pd(lo, lo, acc0);
    acc1 = _mm256_fmadd_pd(hi, hi, acc1);
  }
  sum_sq = hsum256_pd(_mm256_add_pd(acc0, acc1));
#endif
  for (; i < n; ++i) {
    const double v = std::isfinite(xp[i]) ? static_cast<double>(xp[i]) : 0.0;
    sum_sq += v * v;
  }
  const double denom = sum_sq / static_cast<double>(n) + safe_eps;
  const float inv_rms = (std::isfinite(denom) && denom > 0.0)
                            ? static_cast<float>(1.0 / std::sqrt(denom))
                            : 0.0f;
  i = 0;
#if defined(__AVX2__) && defined(__FMA__)
  const __m256 v_inv = _mm256_set1_ps(inv_rms);
  const __m256 v_shift = _mm256_set1_ps(weight_shift);
  for (; i + 8U <= n; i += 8U) {
    const __m256 vx = sanitize_finite_ps(_mm256_loadu_ps(xp + i));
    const __m256 vw = sanitize_finite_ps(_mm256_loadu_ps(wp + i));
    _mm256_storeu_ps(yp + i, _mm256_mul_ps(_mm256_mul_ps(vx, v_inv), _mm256_add_ps(v_shift, vw)));
  }
#endif
  for (; i < n; ++i) {
    const float xv = std::isfinite(xp[i]) ? xp[i] : 0.0f;
    const float wv = std::isfinite(wp[i]) ? wp[i] : 0.0f;
    yp[i] = xv * inv_rms * (weight_shift + wv);
  }
}

void qk_norm_and_rope_head(std::span<float> head_vec,
                           uint32_t abs_pos,
                           bool is_query,
                           bool apply_rope,
                           float rope_theta,
                           float eps,
                           float qk_scale_factor) noexcept {
  const size_t d = head_vec.size();
  if (d == 0 || (d % 2U) != 0 || !std::isfinite(eps) || eps < 0.0f) return;
  const double safe_eps = (eps > 0.0f) ? static_cast<double>(eps) : 1e-12;
  float* hv = head_vec.data();

  // 1. Weightless RMSNorm (fused with optional query scale; RoPE is linear orthogonal)
  size_t i = 0;
  double sum_sq = 0.0;
#if defined(__AVX2__) && defined(__FMA__)
  __m256d acc0 = _mm256_setzero_pd(), acc1 = _mm256_setzero_pd();
  for (; i + 8U <= d; i += 8U) {
    const __m256 vx = sanitize_finite_ps(_mm256_loadu_ps(hv + i));
    const __m256d lo = _mm256_cvtps_pd(_mm256_castps256_ps128(vx));
    const __m256d hi = _mm256_cvtps_pd(_mm256_extractf128_ps(vx, 1));
    acc0 = _mm256_fmadd_pd(lo, lo, acc0);
    acc1 = _mm256_fmadd_pd(hi, hi, acc1);
  }
  sum_sq = hsum256_pd(_mm256_add_pd(acc0, acc1));
#endif
  for (; i < d; ++i) {
    const double v = std::isfinite(hv[i]) ? static_cast<double>(hv[i]) : 0.0;
    sum_sq += v * v;
  }
  const double denom = sum_sq / static_cast<double>(d) + safe_eps;
  float scale = (std::isfinite(denom) && denom > 0.0)
                    ? static_cast<float>(1.0 / std::sqrt(denom))
                    : 0.0f;
  if (is_query) {
    scale *= (qk_scale_factor / std::sqrt(static_cast<float>(d)));
  }

  // 2. Split-half NeoX RoPE with thread_local inv_freq + cos/sin cache across heads
  if (apply_rope && std::isfinite(rope_theta) && rope_theta > 0.0f) {
    const size_t half = d / 2U;
    struct RopeCache {
      size_t d = 0;
      float theta = 0.0f;
      uint32_t abs_pos = std::numeric_limits<uint32_t>::max();
      bool has_pos = false;
      std::vector<double> inv_freq;
      std::vector<float> cos_tab;
      std::vector<float> sin_tab;
    };
    // Alternating global and sliding-window RoPE bases previously evicted
    // one another every layer. Two entries retain each geometry/position;
    // numerical pow/cos/sin inputs and evaluation order stay unchanged.
    struct RopeCaches {std::array<RopeCache,2> entry;size_t recent=0;};
    thread_local RopeCaches caches;
    size_t selected=caches.recent;
    auto matches=[&](size_t i){return caches.entry[i].d==d&&caches.entry[i].theta==rope_theta;};
    if(!matches(selected))selected^=1U;
    caches.recent=selected;
    auto& cache=caches.entry[selected];
    if (cache.d != d || cache.theta != rope_theta) {
      cache.d = d;
      cache.theta = rope_theta;
      cache.has_pos = false;
      cache.inv_freq.resize(half);
      cache.cos_tab.resize(half);
      cache.sin_tab.resize(half);
      const double inv_d = -2.0 / static_cast<double>(d);
      for (size_t k = 0; k < half; ++k) {
        cache.inv_freq[k] = std::pow(static_cast<double>(rope_theta), inv_d * static_cast<double>(k));
      }
    }
    if (!cache.has_pos || cache.abs_pos != abs_pos) {
      cache.abs_pos = abs_pos;
      cache.has_pos = true;
      const double pos_d = static_cast<double>(abs_pos);
      for (size_t k = 0; k < half; ++k) {
        const double angle = pos_d * cache.inv_freq[k];
        cache.cos_tab[k] = static_cast<float>(std::cos(angle));
        cache.sin_tab[k] = static_cast<float>(std::sin(angle));
      }
    }
    size_t k = 0;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 v_scale = _mm256_set1_ps(scale);
    for (; k + 8U <= half; k += 8U) {
      const __m256 x0 = _mm256_mul_ps(sanitize_finite_ps(_mm256_loadu_ps(hv + k)), v_scale);
      const __m256 x1 = _mm256_mul_ps(sanitize_finite_ps(_mm256_loadu_ps(hv + k + half)), v_scale);
      const __m256 c = _mm256_loadu_ps(cache.cos_tab.data() + k);
      const __m256 s = _mm256_loadu_ps(cache.sin_tab.data() + k);
      _mm256_storeu_ps(hv + k, _mm256_fnmadd_ps(x1, s, _mm256_mul_ps(x0, c)));
      _mm256_storeu_ps(hv + k + half, _mm256_fmadd_ps(x1, c, _mm256_mul_ps(x0, s)));
    }
#endif
    for (; k < half; ++k) {
      const float x0 = (std::isfinite(hv[k]) ? hv[k] : 0.0f) * scale;
      const float x1 = (std::isfinite(hv[k + half]) ? hv[k + half] : 0.0f) * scale;
      hv[k] = x0 * cache.cos_tab[k] - x1 * cache.sin_tab[k];
      hv[k + half] = x0 * cache.sin_tab[k] + x1 * cache.cos_tab[k];
    }
  } else {
    size_t k = 0;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 v_scale = _mm256_set1_ps(scale);
    for (; k + 8U <= d; k += 8U) {
      _mm256_storeu_ps(hv + k, _mm256_mul_ps(sanitize_finite_ps(_mm256_loadu_ps(hv + k)), v_scale));
    }
#endif
    for (; k < d; ++k) {
      hv[k] = (std::isfinite(hv[k]) ? hv[k] : 0.0f) * scale;
    }
  }
}

void gated_gqa_decode_f32(std::span<const float> q_scaled,
                          std::span<const float> k_cache,
                          std::span<const float> v_cache,
                          std::span<const float> gate_act,
                          std::span<float> out,
                          uint32_t seq_len,
                          uint32_t num_q_heads,
                          uint32_t num_kv_heads,
                          uint32_t head_dim,
                          uint32_t swa_window_or_zero) noexcept {
  if (seq_len == 0 || num_q_heads == 0 || num_kv_heads == 0 || head_dim == 0) return;
  if ((num_q_heads % num_kv_heads) != 0) return;

  const size_t q_req = static_cast<size_t>(num_q_heads) * static_cast<size_t>(head_dim);
  const size_t kv_req = static_cast<size_t>(seq_len) * static_cast<size_t>(num_kv_heads) *
                        static_cast<size_t>(head_dim);
  if (q_scaled.size() < q_req || gate_act.size() < q_req || out.size() < q_req ||
      k_cache.size() < kv_req || v_cache.size() < kv_req) {
    return;
  }

  const uint32_t gqa_group = num_q_heads / num_kv_heads;
  const uint32_t start_pos =
      (swa_window_or_zero > 0 && seq_len > swa_window_or_zero)
          ? (seq_len - swa_window_or_zero)
          : 0U;

  alignas(64) float stack_acc[256];
  std::vector<float> heap_acc;
  float* acc = stack_acc;
  if (head_dim > 256U) {
    heap_acc.resize(head_dim);
    acc = heap_acc.data();
  }

  for (uint32_t qh = 0; qh < num_q_heads; ++qh) {
    const uint32_t kvh = qh / gqa_group;
    const float* q_ptr = q_scaled.data() + static_cast<size_t>(qh) * head_dim;

    float m_run = -std::numeric_limits<float>::infinity();
    float l_run = 0.0f;
    std::fill(acc, acc + head_dim, 0.0f);

    for (uint32_t t = start_pos; t < seq_len; ++t) {
      const size_t kv_off =
          (static_cast<size_t>(t) * num_kv_heads + kvh) * head_dim;
      const float* k_ptr = k_cache.data() + kv_off;
      const float* v_ptr = v_cache.data() + kv_off;

      float dot = 0.0f;
      uint32_t d = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
      __m512 d0 = _mm512_setzero_ps(), d1 = _mm512_setzero_ps();
      for (; d + 32U <= head_dim; d += 32U) {
        d0 = _mm512_fmadd_ps(_mm512_loadu_ps(q_ptr + d), _mm512_loadu_ps(k_ptr + d), d0);
        d1 = _mm512_fmadd_ps(_mm512_loadu_ps(q_ptr + d + 16U), _mm512_loadu_ps(k_ptr + d + 16U), d1);
      }
      for (; d + 16U <= head_dim; d += 16U) {
        d0 = _mm512_fmadd_ps(_mm512_loadu_ps(q_ptr + d), _mm512_loadu_ps(k_ptr + d), d0);
      }
      dot = _mm512_reduce_add_ps(_mm512_add_ps(d0, d1));
#elif defined(__AVX2__) && defined(__FMA__)
      __m256 d0 = _mm256_setzero_ps(), d1 = _mm256_setzero_ps();
      for (; d + 16U <= head_dim; d += 16U) {
        d0 = _mm256_fmadd_ps(_mm256_loadu_ps(q_ptr + d), _mm256_loadu_ps(k_ptr + d), d0);
        d1 = _mm256_fmadd_ps(_mm256_loadu_ps(q_ptr + d + 8U), _mm256_loadu_ps(k_ptr + d + 8U), d1);
      }
      for (; d + 8U <= head_dim; d += 8U) {
        d0 = _mm256_fmadd_ps(_mm256_loadu_ps(q_ptr + d), _mm256_loadu_ps(k_ptr + d), d0);
      }
      dot = hsum256_ps(_mm256_add_ps(d0, d1));
#endif
      for (; d < head_dim; ++d) {
        dot += q_ptr[d] * k_ptr[d];
      }
      if (!std::isfinite(dot)) {
        continue;
      }

      if (!std::isfinite(m_run) || dot > m_run) {
        const float alpha = std::isfinite(m_run) ? safe_exp_diff(m_run, dot) : 0.0f;
        l_run = l_run * alpha + 1.0f;
        m_run = dot;
        uint32_t dv = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        const __m512 v_alpha = _mm512_set1_ps(alpha);
        for (; dv + 16U <= head_dim; dv += 16U) {
          const __m512 vv = sanitize_finite_ps_512(_mm512_loadu_ps(v_ptr + dv));
          _mm512_storeu_ps(acc + dv, _mm512_fmadd_ps(_mm512_loadu_ps(acc + dv), v_alpha, vv));
        }
#elif defined(__AVX2__) && defined(__FMA__)
        const __m256 v_alpha = _mm256_set1_ps(alpha);
        for (; dv + 8U <= head_dim; dv += 8U) {
          const __m256 vv = sanitize_finite_ps(_mm256_loadu_ps(v_ptr + dv));
          _mm256_storeu_ps(acc + dv, _mm256_fmadd_ps(_mm256_loadu_ps(acc + dv), v_alpha, vv));
        }
#endif
        for (; dv < head_dim; ++dv) {
          const float vv = std::isfinite(v_ptr[dv]) ? v_ptr[dv] : 0.0f;
          acc[dv] = acc[dv] * alpha + vv;
        }
      } else {
        const float beta = safe_exp_diff(dot, m_run);
        l_run += beta;
        uint32_t dv = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        const __m512 v_beta = _mm512_set1_ps(beta);
        for (; dv + 16U <= head_dim; dv += 16U) {
          const __m512 vv = sanitize_finite_ps_512(_mm512_loadu_ps(v_ptr + dv));
          _mm512_storeu_ps(acc + dv, _mm512_fmadd_ps(v_beta, vv, _mm512_loadu_ps(acc + dv)));
        }
#elif defined(__AVX2__) && defined(__FMA__)
        const __m256 v_beta = _mm256_set1_ps(beta);
        for (; dv + 8U <= head_dim; dv += 8U) {
          const __m256 vv = sanitize_finite_ps(_mm256_loadu_ps(v_ptr + dv));
          _mm256_storeu_ps(acc + dv, _mm256_fmadd_ps(v_beta, vv, _mm256_loadu_ps(acc + dv)));
        }
#endif
        for (; dv < head_dim; ++dv) {
          const float vv = std::isfinite(v_ptr[dv]) ? v_ptr[dv] : 0.0f;
          acc[dv] += beta * vv;
        }
      }
    }

    const float inv_l = (l_run > 0.0f && std::isfinite(l_run)) ? (1.0f / l_run) : 0.0f;
    const float* g_ptr = gate_act.data() + static_cast<size_t>(qh) * head_dim;
    float* out_ptr = out.data() + static_cast<size_t>(qh) * head_dim;
    uint32_t d = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    const __m512 v_inv_l = _mm512_set1_ps(inv_l);
    const __m512 v_one = _mm512_set1_ps(1.0f), v_zero = _mm512_setzero_ps();
    const __m512 v_half = _mm512_set1_ps(0.5f);
    const __m512 v_pos80 = _mm512_set1_ps(80.0f), v_neg80 = _mm512_set1_ps(-80.0f);
    for (; d + 16U <= head_dim; d += 16U) {
      const __m512 gx = _mm512_loadu_ps(g_ptr + d);
      const __mmask16 nan_mask = _mm512_cmp_ps_mask(gx, gx, _CMP_UNORD_Q);
      __m512 sig = _mm512_div_ps(v_one, _mm512_add_ps(v_one, fast_exp_avx512(_mm512_sub_ps(v_zero, gx))));
      sig = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(gx, v_pos80, _CMP_GE_OQ), sig, v_one);
      sig = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(gx, v_neg80, _CMP_LE_OQ), sig, v_zero);
      sig = _mm512_mask_blend_ps(nan_mask, sig, v_half);
      _mm512_storeu_ps(out_ptr + d, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(acc + d), v_inv_l), sig));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256 v_inv_l = _mm256_set1_ps(inv_l);
    const __m256 v_one = _mm256_set1_ps(1.0f), v_zero = _mm256_setzero_ps();
    const __m256 v_half = _mm256_set1_ps(0.5f);
    const __m256 v_pos80 = _mm256_set1_ps(80.0f), v_neg80 = _mm256_set1_ps(-80.0f);
    for (; d + 8U <= head_dim; d += 8U) {
      const __m256 gx = _mm256_loadu_ps(g_ptr + d);
      const __m256 nan_mask = _mm256_cmp_ps(gx, gx, _CMP_UNORD_Q);
      __m256 sig = _mm256_div_ps(v_one, _mm256_add_ps(v_one, fast_exp_avx2(_mm256_sub_ps(v_zero, gx))));
      sig = _mm256_blendv_ps(sig, v_one, _mm256_cmp_ps(gx, v_pos80, _CMP_GE_OQ));
      sig = _mm256_blendv_ps(sig, v_zero, _mm256_cmp_ps(gx, v_neg80, _CMP_LE_OQ));
      sig = _mm256_blendv_ps(sig, v_half, nan_mask);
      _mm256_storeu_ps(out_ptr + d, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(acc + d), v_inv_l), sig));
    }
#endif
    for (; d < head_dim; ++d) {
      const float g = safe_sigmoid(g_ptr[d]); // elementwise sigmoid(gate_proj)
      out_ptr[d] = (acc[d] * inv_l) * g;
    }
  }
}

void swiglu_f32(std::span<const float> gate,
                std::span<const float> up,
                std::span<float> out) noexcept {
  const size_t n = gate.size();
  if (up.size() != n || out.size() != n) return;
  const float* gp = gate.data();
  const float* up_p = up.data();
  float* op = out.data();
  size_t i = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
  const __m512 v_one = _mm512_set1_ps(1.0f), v_zero = _mm512_setzero_ps();
  const __m512 v_pos80 = _mm512_set1_ps(80.0f), v_neg80 = _mm512_set1_ps(-80.0f);
  for (; i + 16U <= n; i += 16U) {
    const __m512 g = _mm512_loadu_ps(gp + i);
    const __m512 u = sanitize_finite_ps_512(_mm512_loadu_ps(up_p + i));
    const __mmask16 nan_mask = _mm512_cmp_ps_mask(g, g, _CMP_UNORD_Q);
    __m512 silu = _mm512_div_ps(g, _mm512_add_ps(v_one, fast_exp_avx512(_mm512_sub_ps(v_zero, g))));
    silu = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(g, v_pos80, _CMP_GT_OQ), silu, g);
    silu = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(g, v_neg80, _CMP_LT_OQ), silu, v_zero);
    silu = _mm512_mask_blend_ps(nan_mask, silu, v_zero);
    _mm512_storeu_ps(op + i, sanitize_finite_ps_512(_mm512_mul_ps(silu, u)));
  }
#elif defined(__AVX2__) && defined(__FMA__)
  const __m256 v_one = _mm256_set1_ps(1.0f), v_zero = _mm256_setzero_ps();
  const __m256 v_pos80 = _mm256_set1_ps(80.0f), v_neg80 = _mm256_set1_ps(-80.0f);
  for (; i + 8U <= n; i += 8U) {
    const __m256 g = _mm256_loadu_ps(gp + i);
    const __m256 u = sanitize_finite_ps(_mm256_loadu_ps(up_p + i));
    const __m256 nan_mask = _mm256_cmp_ps(g, g, _CMP_UNORD_Q);
    __m256 silu = _mm256_div_ps(g, _mm256_add_ps(v_one, fast_exp_avx2(_mm256_sub_ps(v_zero, g))));
    silu = _mm256_blendv_ps(silu, g, _mm256_cmp_ps(g, v_pos80, _CMP_GT_OQ));
    silu = _mm256_blendv_ps(silu, v_zero, _mm256_cmp_ps(g, v_neg80, _CMP_LT_OQ));
    silu = _mm256_blendv_ps(silu, v_zero, nan_mask);
    _mm256_storeu_ps(op + i, sanitize_finite_ps(_mm256_mul_ps(silu, u)));
  }
#endif
  for (; i < n; ++i) {
    const float u_safe = std::isfinite(up_p[i]) ? up_p[i] : 0.0f;
    const float prod = safe_silu(gp[i]) * u_safe;
    op[i] = std::isfinite(prod) ? prod : 0.0f;
  }
}

void apply_final_logit_softcap(std::span<float> logits,
                               float output_multiplier,
                               float softcap) noexcept {
  if (!std::isfinite(softcap) || softcap <= 0.0f || !std::isfinite(output_multiplier)) return;
  const float inv_cap = 1.0f / softcap;
  for (float& v : logits) {
    if (std::isnan(v)) {
      v = 0.0f;
      continue;
    }
    v = softcap * std::tanh((v * output_multiplier) * inv_cap);
  }
}

CpuZen5Schedule plan_zen5_matmul_schedule(size_t in_dim) noexcept {
  CpuZen5Schedule s{};
#if STRATA_GLIMMER_CPU_HAS_EXT_WAVE2
  const uint32_t row_bytes = static_cast<uint32_t>(std::min<size_t>(in_dim * sizeof(float), 0xFFFFFFFFU));
  s.l2_row_tile = strata::core::ext_wave2::compute_zen5_l2_row_tile(row_bytes, row_bytes);
  s.nta_prefetch_lines = strata::core::ext_wave2::Zen5Avx512Profile::kDdr5NtaMinLines;
  s.has_vpdpbssd = strata::core::ext_wave2::Zen5Avx512Profile::kHasVpdpbssd;
#else
  (void)in_dim;
#endif
  return s;
}

void matmul_f32(std::span<const float> w_row_major,
                std::span<const float> x,
                std::span<float> y,
                size_t out_dim,
                size_t in_dim) noexcept {
  if (out_dim == 0U || in_dim == 0U || x.size() < in_dim || y.size() < out_dim ||
      out_dim > (std::numeric_limits<size_t>::max() / in_dim) ||
      w_row_major.size() < out_dim * in_dim) {
    return;
  }
  const CpuZen5Schedule sched = plan_zen5_matmul_schedule(in_dim);
  const size_t tile = std::max<size_t>(1U, sched.l2_row_tile);
  for (size_t o0 = 0; o0 < out_dim; o0 += tile) {
    const size_t o_end = std::min(out_dim, o0 + tile);
    for (size_t o = o0; o < o_end; ++o) {
      const float* row = w_row_major.data() + o * in_dim;
      double acc = 0.0;
      size_t k = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
      __m512d a0 = _mm512_setzero_pd();
      __m512d a1 = _mm512_setzero_pd();
      const float* xp = x.data();
      for (; k + 16U <= in_dim; k += 16U) {
        const __m512 wv = sanitize_finite_ps_512(_mm512_loadu_ps(row + k));
        const __m512 xv = sanitize_finite_ps_512(_mm512_loadu_ps(xp + k));
        a0 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(wv)),
                             _mm512_cvtps_pd(_mm512_castps512_ps256(xv)), a0);
        a1 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm512_extractf32x8_ps(wv, 1)),
                             _mm512_cvtps_pd(_mm512_extractf32x8_ps(xv, 1)), a1);
      }
      acc = _mm512_reduce_add_pd(_mm512_add_pd(a0, a1));
#endif
      for (; k < in_dim; ++k) {
        const float wk = std::isfinite(row[k]) ? row[k] : 0.0f;
        const float xk = std::isfinite(x[k]) ? x[k] : 0.0f;
        acc += static_cast<double>(wk) * static_cast<double>(xk);
      }
      y[o] = std::isfinite(acc) ? static_cast<float>(acc) : 0.0f;
    }
  }
}

void add_inplace_f32(std::span<float> dst, std::span<const float> src) noexcept {
  const size_t n = std::min(dst.size(), src.size());
  size_t i = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
  float* dp = dst.data();
  const float* sp = src.data();
  for (; i + 16U <= n; i += 16U) {
    const __m512 a = sanitize_finite_ps_512(_mm512_loadu_ps(dp + i));
    const __m512 b = sanitize_finite_ps_512(_mm512_loadu_ps(sp + i));
    _mm512_storeu_ps(dp + i, _mm512_add_ps(a, b));
  }
#endif
  for (; i < n; ++i) {
    const float a = std::isfinite(dst[i]) ? dst[i] : 0.0f;
    const float b = std::isfinite(src[i]) ? src[i] : 0.0f;
    dst[i] = a + b;
  }
}

void softmax_f32(std::span<const float> logits, std::span<float> probs) noexcept {
  const size_t n = std::min(logits.size(), probs.size());
  if (n == 0U) return;
  float mx = -std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < n; ++i) {
    if (std::isfinite(logits[i])) mx = std::max(mx, logits[i]);
  }
  if (!std::isfinite(mx)) {
    const float unif = 1.0f / static_cast<float>(n);
    for (size_t i = 0; i < n; ++i) probs[i] = unif;
    return;
  }
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const float p = std::isfinite(logits[i]) ? safe_exp_diff(logits[i], mx) : 0.0f;
    probs[i] = p;
    sum += static_cast<double>(p);
  }
  if (sum > 0.0 && std::isfinite(sum)) {
    const double inv = 1.0 / sum;
    for (size_t i = 0; i < n; ++i) {
      probs[i] = static_cast<float>(static_cast<double>(probs[i]) * inv);
    }
  } else {
    const float unif = 1.0f / static_cast<float>(n);
    for (size_t i = 0; i < n; ++i) probs[i] = unif;
  }
}

int32_t sample_top_k_top_p(std::span<const float> logits,
                           float temperature,
                           uint32_t top_k,
                           float top_p,
                           uint64_t& rng_state) noexcept {
  if (logits.empty()) return 0;
  if (!std::isfinite(temperature) || temperature <= 1e-6f) {
    size_t best = 0U;
    float best_v = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < logits.size(); ++i) {
      const float v = std::isfinite(logits[i]) ? logits[i] : -std::numeric_limits<float>::infinity();
      if (v > best_v) {
        best_v = v;
        best = i;
      }
    }
    return static_cast<int32_t>(best);
  }

  struct SamplerScratch {
    std::vector<float> scaled;
    std::vector<float> probs;
    std::vector<uint32_t> idx;
  };
  thread_local SamplerScratch sc;
  const size_t n = logits.size();
  if (sc.scaled.size() < n) sc.scaled.resize(n);
  if (sc.probs.size() < n) sc.probs.resize(n);
  if (sc.idx.size() < n) sc.idx.resize(n);

  const float inv_t = 1.0f / temperature;
  for (size_t i = 0; i < n; ++i) {
    sc.scaled[i] = std::isfinite(logits[i]) ? (logits[i] * inv_t) : -1e9f;
  }
  softmax_f32(std::span<const float>(sc.scaled.data(), n), std::span<float>(sc.probs.data(), n));

  const float* pp = sc.probs.data();
  for (size_t i = 0; i < n; ++i) sc.idx[i] = static_cast<uint32_t>(i);
  const size_t k = (top_k > 0U && top_k < n) ? static_cast<size_t>(top_k) : n;
  auto cmp_desc = [pp](uint32_t a, uint32_t b) { return pp[a] > pp[b]; };
  if (k < n) {
    std::nth_element(sc.idx.begin(), sc.idx.begin() + static_cast<std::ptrdiff_t>(k),
                     sc.idx.begin() + static_cast<std::ptrdiff_t>(n), cmp_desc);
  }
  std::sort(sc.idx.begin(), sc.idx.begin() + static_cast<std::ptrdiff_t>(k), cmp_desc);

  const float clamped_p = std::isfinite(top_p) ? std::clamp(top_p, 0.01f, 1.0f) : 1.0f;
  double cum = 0.0;
  size_t cut = 0U;
  for (; cut < k; ++cut) {
    cum += static_cast<double>(pp[sc.idx[cut]]);
    if (cum >= static_cast<double>(clamped_p)) {
      ++cut;
      break;
    }
  }
  if (cut == 0U) cut = 1U;
  if (cut > k) cut = k;

  rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
  const double u =
      static_cast<double>((rng_state >> 11U) & 0x1FFFFFFFFFFFFFULL) / static_cast<double>(1ULL << 53U);
  const double target = u * cum;
  double acc = 0.0;
  for (size_t i = 0; i < cut; ++i) {
    acc += static_cast<double>(pp[sc.idx[i]]);
    if (acc >= target) return static_cast<int32_t>(sc.idx[i]);
  }
  return static_cast<int32_t>(sc.idx[cut - 1U]);
}

bool run_cpu_backend_self_test(std::string* err) {
  // 1. Centered RMSNorm (+1.0 shift) check
  std::vector<float> x = {3.0f, 4.0f};
  std::vector<float> w = {0.0f, 0.0f};
  std::vector<float> y(2, 0.0f);
  centered_rmsnorm(x, w, y, GlimmerConfig::kPreNormEps, GlimmerConfig::kBlockNormWeightShift);
  const float expected_rms = std::sqrt((9.0f + 16.0f) / 2.0f + GlimmerConfig::kPreNormEps);
  if (std::fabs(y[0] - (3.0f / expected_rms)) > 1e-4f ||
      std::fabs(y[1] - (4.0f / expected_rms)) > 1e-4f) {
    if (err) *err = "centered_rmsnorm self-test mismatch";
    return false;
  }

  // 2. Final logit softcap bounds check (strictly within (-20, +20))
  std::vector<float> logits = {-1e6f, 0.0f, 1e6f};
  apply_final_logit_softcap(logits);
  if (std::fabs(logits[0] + 20.0f) > 1e-4f || std::fabs(logits[1]) > 1e-6f ||
      std::fabs(logits[2] - 20.0f) > 1e-4f) {
    if (err) *err = "final_logit_softcap self-test mismatch";
    return false;
  }

  // 3. Gated 16:1 GQA decode check (gate=0 -> sigmoid(0)=0.5)
  constexpr uint32_t kQh = 16;
  constexpr uint32_t kKvh = 1;
  constexpr uint32_t kD = 32;
  std::vector<float> q(kQh * kD, 0.1f);
  std::vector<float> k(2 * kKvh * kD, 0.1f);
  std::vector<float> v(2 * kKvh * kD, 2.0f);
  std::vector<float> gate(kQh * kD, 0.0f);
  std::vector<float> out(kQh * kD, 0.0f);
  gated_gqa_decode_f32(q, k, v, gate, out, 2, kQh, kKvh, kD, 2048);
  if (std::fabs(out[0] - 1.0f) > 1e-4f) {
    if (err) *err = "gated_gqa_decode_f32 self-test mismatch";
    return false;
  }

  // 4. Adversarial numerical stability: silu(-Inf) == 0.0f (not NaN)
  std::vector<float> g_ext = {-std::numeric_limits<float>::infinity(), 0.0f, 100.0f};
  std::vector<float> u_ext = {1.0f, 1.0f, 1.0f};
  std::vector<float> s_out(3, 0.0f);
  swiglu_f32(g_ext, u_ext, s_out);
  if (!std::isfinite(s_out[0]) || s_out[0] != 0.0f || std::fabs(s_out[2] - 100.0f) > 1e-4f) {
    if (err) *err = "swiglu_f32 extreme-value stability check failed";
    return false;
  }

  // 5. RDNA3 (gfx1101, Wave32, granule=16) VGPR budget / SCR=0 contract probe
  constexpr auto vgpr_probe = roofline::rdna_vgpr_audit("gfx1101", 64);
  if (roofline::rdna_vgpr_granule("gfx1101") != 16 || vgpr_probe.waves_per_simd != 16) {
    if (err) *err = "rdna3_vgpr_audit gfx1101 contract probe failed";
    return false;
  }
  return true;
}

}  // namespace strata::glimmer::cpu
