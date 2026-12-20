#include "glimmer_cpu_backend.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

namespace strata::glimmer::cpu {

namespace {

[[nodiscard]] inline float safe_exp_diff(float a, float b) noexcept {
  if (!std::isfinite(a) || !std::isfinite(b)) return 0.0f;
  const float d = a - b;
  if (d <= -88.0f) return 0.0f;
  if (d >= 0.0f) return 1.0f;
  return std::exp(d);
}

[[nodiscard]] inline float safe_sigmoid(float x) noexcept {
  if (std::isnan(x)) return 0.5f;
  if (x >= 80.0f) return 1.0f;
  if (x <= -80.0f) return 0.0f;
  return 1.0f / (1.0f + std::exp(-x));
}

[[nodiscard]] inline float safe_silu(float g) noexcept {
  if (std::isnan(g)) return 0.0f;
  if (g < -80.0f) return 0.0f;
  if (g > 80.0f) return g;
  return g / (1.0f + std::exp(-g));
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
  double sum_sq = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double v = std::isfinite(x[i]) ? static_cast<double>(x[i]) : 0.0;
    sum_sq += v * v;
  }
  const double denom = sum_sq / static_cast<double>(n) + safe_eps;
  const float inv_rms = (std::isfinite(denom) && denom > 0.0)
                            ? static_cast<float>(1.0 / std::sqrt(denom))
                            : 0.0f;
  for (size_t i = 0; i < n; ++i) {
    const float xv = std::isfinite(x[i]) ? x[i] : 0.0f;
    const float wv = std::isfinite(w[i]) ? w[i] : 0.0f;
    y[i] = xv * inv_rms * (weight_shift + wv);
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

  // 1. Weightless RMSNorm
  double sum_sq = 0.0;
  for (size_t i = 0; i < d; ++i) {
    const double v = std::isfinite(head_vec[i]) ? static_cast<double>(head_vec[i]) : 0.0;
    sum_sq += v * v;
  }
  const double denom = sum_sq / static_cast<double>(d) + safe_eps;
  const float inv_rms = (std::isfinite(denom) && denom > 0.0)
                            ? static_cast<float>(1.0 / std::sqrt(denom))
                            : 0.0f;
  for (size_t i = 0; i < d; ++i) {
    const float hv = std::isfinite(head_vec[i]) ? head_vec[i] : 0.0f;
    head_vec[i] = hv * inv_rms;
  }

  // 2. Split-half NeoX RoPE (Local SWA layers only; skipped on Global NoPE layers)
  if (apply_rope && std::isfinite(rope_theta) && rope_theta > 0.0f) {
    const size_t half = d / 2U;
    for (size_t i = 0; i < half; ++i) {
      const double exponent = -2.0 * static_cast<double>(i) / static_cast<double>(d);
      const double freq = std::pow(static_cast<double>(rope_theta), exponent);
      const double angle = static_cast<double>(abs_pos) * freq;
      const float c = static_cast<float>(std::cos(angle));
      const float s = static_cast<float>(std::sin(angle));
      const float x0 = head_vec[i];
      const float x1 = head_vec[i + half];
      head_vec[i] = x0 * c - x1 * s;
      head_vec[i + half] = x0 * s + x1 * c;
    }
  }

  // 3. Apply qk_scale_factor / sqrt(head_dim) to Query
  if (is_query) {
    const float eff_scale = qk_scale_factor / std::sqrt(static_cast<float>(d));
    for (size_t i = 0; i < d; ++i) {
      head_vec[i] *= eff_scale;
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

  std::vector<float> acc(head_dim, 0.0f);

  for (uint32_t qh = 0; qh < num_q_heads; ++qh) {
    const uint32_t kvh = qh / gqa_group;
    const float* q_ptr = q_scaled.data() + static_cast<size_t>(qh) * head_dim;

    float m_run = -std::numeric_limits<float>::infinity();
    float l_run = 0.0f;
    std::fill(acc.begin(), acc.end(), 0.0f);

    for (uint32_t t = start_pos; t < seq_len; ++t) {
      const size_t kv_off =
          (static_cast<size_t>(t) * num_kv_heads + kvh) * head_dim;
      const float* k_ptr = k_cache.data() + kv_off;
      const float* v_ptr = v_cache.data() + kv_off;

      float dot = 0.0f;
      for (uint32_t d = 0; d < head_dim; ++d) {
        dot += q_ptr[d] * k_ptr[d];
      }
      if (!std::isfinite(dot)) {
        continue;
      }

      const float m_new = std::isfinite(m_run) ? std::max(m_run, dot) : dot;
      const float alpha = safe_exp_diff(m_run, m_new);
      const float beta = safe_exp_diff(dot, m_new);
      l_run = l_run * alpha + beta;
      m_run = m_new;

      for (uint32_t d = 0; d < head_dim; ++d) {
        const float vv = std::isfinite(v_ptr[d]) ? v_ptr[d] : 0.0f;
        acc[d] = acc[d] * alpha + beta * vv;
      }
    }

    const float inv_l = (l_run > 0.0f && std::isfinite(l_run)) ? (1.0f / l_run) : 0.0f;
    const float* g_ptr = gate_act.data() + static_cast<size_t>(qh) * head_dim;
    float* out_ptr = out.data() + static_cast<size_t>(qh) * head_dim;
    for (uint32_t d = 0; d < head_dim; ++d) {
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
  for (size_t i = 0; i < n; ++i) {
    out[i] = safe_silu(gate[i]) * up[i];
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

void matmul_f32(std::span<const float> w_row_major,
                std::span<const float> x,
                std::span<float> y,
                size_t out_dim,
                size_t in_dim) noexcept {
  if (out_dim == 0U || in_dim == 0U || x.size() < in_dim || y.size() < out_dim ||
      w_row_major.size() < out_dim * in_dim) {
    return;
  }
  for (size_t o = 0; o < out_dim; ++o) {
    const float* row = w_row_major.data() + o * in_dim;
    double acc = 0.0;
    for (size_t k = 0; k < in_dim; ++k) {
      const float wk = std::isfinite(row[k]) ? row[k] : 0.0f;
      const float xk = std::isfinite(x[k]) ? x[k] : 0.0f;
      acc += static_cast<double>(wk) * static_cast<double>(xk);
    }
    y[o] = std::isfinite(acc) ? static_cast<float>(acc) : 0.0f;
  }
}

void add_inplace_f32(std::span<float> dst, std::span<const float> src) noexcept {
  const size_t n = std::min(dst.size(), src.size());
  for (size_t i = 0; i < n; ++i) {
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
  if (!std::isfinite(temperature) || temperature <= 0.0f) {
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

  std::vector<float> scaled(logits.size(), 0.0f);
  const float inv_t = 1.0f / temperature;
  for (size_t i = 0; i < logits.size(); ++i) {
    scaled[i] = std::isfinite(logits[i]) ? (logits[i] * inv_t) : -1e9f;
  }
  std::vector<float> probs(logits.size(), 0.0f);
  softmax_f32(scaled, probs);

  std::vector<size_t> idx(logits.size());
  for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
  const size_t k = (top_k > 0U && top_k < idx.size()) ? static_cast<size_t>(top_k) : idx.size();
  std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k), idx.end(),
                    [&](size_t a, size_t b) { return probs[a] > probs[b]; });
  idx.resize(k);

  const float clamped_p = std::isfinite(top_p) ? std::clamp(top_p, 0.01f, 1.0f) : 1.0f;
  double cum = 0.0;
  size_t cut = 0U;
  for (; cut < idx.size(); ++cut) {
    cum += static_cast<double>(probs[idx[cut]]);
    if (cum >= static_cast<double>(clamped_p)) {
      ++cut;
      break;
    }
  }
  if (cut == 0U) cut = 1U;
  if (cut > idx.size()) cut = idx.size();

  rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
  const double u =
      static_cast<double>((rng_state >> 11U) & 0x1FFFFFFFFFFFFFULL) / static_cast<double>(1ULL << 53U);
  const double target = u * cum;
  double acc = 0.0;
  for (size_t i = 0; i < cut; ++i) {
    acc += static_cast<double>(probs[idx[i]]);
    if (acc >= target) return static_cast<int32_t>(idx[i]);
  }
  return static_cast<int32_t>(idx[cut - 1U]);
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
  return true;
}

}  // namespace strata::glimmer::cpu
