// C++20 host verification suite for NemoChonk-Nano-95B-A7B-Preview GDP Linear-Attention Mixer:
//   - Architectural constants (32 GDP layers, dim=3072, qk_heads=24, v_heads=24, qk_dim=128,
//     v_dim=64, conv_kernel=4, Householder-3)
//   - Depthwise causal conv4 recurrence parity
//   - NaN/Inf-safe softplus decay stability across extreme inputs (-100, 0, +100, +/-Inf, NaN)
//   - Householder-3 orthogonality, Frobenius norm preservation, involution, spectral stability,
//     and degenerate zero-key safety
//   - Mamba-2 RMSNorm + SiLU output gate accuracy and extreme-value safety

#include "nemochonk_config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

using strata::nemochonk::kDim;
using strata::nemochonk::kGdpConvKernel;
using strata::nemochonk::kGdpHouseholderOrder;
using strata::nemochonk::kGdpNumQkHeads;
using strata::nemochonk::kGdpNumVHeads;
using strata::nemochonk::kGdpQkDim;
using strata::nemochonk::kGdpStateBytesPerLayer;
using strata::nemochonk::kGdpVDim;
using strata::nemochonk::kNumGdpLayers;

constexpr float kSoftplusInfClamp = 104.0f;
constexpr float kKeyNormEps = 1.0e-12f;

int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_failures;
  }
}

float sanitize_finite(float x) {
  return std::isfinite(x) ? x : 0.0f;
}

float safe_softplus_f32(float x) {
  if (std::isnan(x)) {
    return 0.0f;
  }
  if (!std::isfinite(x)) {
    return (x > 0.0f) ? kSoftplusInfClamp : 0.0f;
  }
  const float ax = std::fabs(x);
  return std::log1p(std::exp(-ax)) + std::fmax(x, 0.0f);
}

float safe_softplus_decay_f32(float raw_decay, float decay_scale = 1.0f) {
  const float sp = safe_softplus_f32(raw_decay);
  const float scale = std::isfinite(decay_scale) ? std::fmax(decay_scale, 0.0f) : 1.0f;
  const float g = std::fmin(sp * scale, kSoftplusInfClamp);
  return std::exp(-g);
}

float safe_silu_f32(float z) {
  if (std::isnan(z)) {
    return 0.0f;
  }
  if (!std::isfinite(z)) {
    return (z > 0.0f) ? kSoftplusInfClamp : 0.0f;
  }
  if (z >= 0.0f) {
    return z / (1.0f + std::exp(-z));
  }
  const float ez = std::exp(z);
  return z * (ez / (1.0f + ez));
}

void host_gdp_conv4_step(const std::vector<float>& x_in,
                         std::vector<float>& conv_state,
                         const std::vector<float>& weight,
                         const std::vector<float>* bias,
                         std::vector<float>& y_out,
                         uint32_t channels,
                         bool apply_silu) {
  for (uint32_t c = 0; c < channels; ++c) {
    const size_t base = static_cast<size_t>(c) * kGdpConvKernel;
    const float s1 = sanitize_finite(conv_state[base + 1U]);
    const float s2 = sanitize_finite(conv_state[base + 2U]);
    const float s3 = sanitize_finite(conv_state[base + 3U]);
    const float x0 = sanitize_finite(x_in[c]);

    conv_state[base + 0U] = s1;
    conv_state[base + 1U] = s2;
    conv_state[base + 2U] = s3;
    conv_state[base + 3U] = x0;

    float acc = (bias != nullptr) ? sanitize_finite((*bias)[c]) : 0.0f;
    acc = std::fma(sanitize_finite(weight[base + 0U]), s1, acc);
    acc = std::fma(sanitize_finite(weight[base + 1U]), s2, acc);
    acc = std::fma(sanitize_finite(weight[base + 2U]), s3, acc);
    acc = std::fma(sanitize_finite(weight[base + 3U]), x0, acc);
    y_out[c] = apply_silu ? safe_silu_f32(acc) : acc;
  }
}

void host_gdp_householder3_step(std::vector<float>& state,         // [num_heads, v_dim, qk_dim]
                                const std::vector<float>& q,       // [num_heads, qk_dim]
                                const std::vector<float>& k_h3,    // [num_heads, 3, qk_dim]
                                const std::vector<float>* v_h3,    // [num_heads, 3, v_dim] or nullptr
                                const std::vector<float>& beta_h3, // [num_heads, 3]
                                const std::vector<float>& decay_raw,
                                const std::vector<float>* decay_scale,
                                const std::vector<float>* z_gate,
                                const std::vector<float>* rms_weight,
                                std::vector<float>& out,
                                uint32_t num_heads,
                                float rms_eps = 1.0e-6f) {
  for (uint32_t h = 0; h < num_heads; ++h) {
    const size_t q_base = static_cast<size_t>(h) * kGdpQkDim;
    const size_t k_base = static_cast<size_t>(h) * kGdpHouseholderOrder * kGdpQkDim;
    const size_t v_base = static_cast<size_t>(h) * kGdpHouseholderOrder * kGdpVDim;
    const size_t b_base = static_cast<size_t>(h) * kGdpHouseholderOrder;
    const size_t s_base = static_cast<size_t>(h) * kGdpVDim * kGdpQkDim;
    const size_t o_base = static_cast<size_t>(h) * kGdpVDim;

    const float scale_d = (decay_scale != nullptr) ? (*decay_scale)[h] : 1.0f;
    const float alpha = safe_softplus_decay_f32(decay_raw[h], scale_d);

    // Apply softplus decay
    for (size_t i = 0; i < static_cast<size_t>(kGdpVDim) * kGdpQkDim; ++i) {
      state[s_base + i] = sanitize_finite(state[s_base + i]) * alpha;
    }

    // Apply 3 sequential Householder reflections / delta updates
    for (uint32_t r = 0; r < kGdpHouseholderOrder; ++r) {
      std::array<float, kGdpQkDim> k_hat{};
      float norm_sq = 0.0f;
      for (uint32_t i = 0; i < kGdpQkDim; ++i) {
        const float val = sanitize_finite(k_h3[k_base + static_cast<size_t>(r) * kGdpQkDim + i]);
        k_hat[i] = val;
        norm_sq = std::fma(val, val, norm_sq);
      }
      const bool valid_key = (norm_sq > kKeyNormEps) && std::isfinite(norm_sq);
      const float raw_beta = sanitize_finite(beta_h3[b_base + r]);
      const float beta_r = valid_key ? std::fmin(std::fmax(raw_beta, 0.0f), 2.0f) : 0.0f;
      if (beta_r <= 0.0f) {
        continue;
      }
      const float inv_norm = 1.0f / std::sqrt(norm_sq);
      for (uint32_t i = 0; i < kGdpQkDim; ++i) {
        k_hat[i] *= inv_norm;
      }

      for (uint32_t c = 0; c < kGdpVDim; ++c) {
        const size_t row_off = s_base + static_cast<size_t>(c) * kGdpQkDim;
        float p_c = 0.0f;
        for (uint32_t i = 0; i < kGdpQkDim; ++i) {
          p_c = std::fma(k_hat[i], state[row_off + i], p_c);
        }
        const float v_rc = (v_h3 != nullptr)
                               ? sanitize_finite((*v_h3)[v_base + static_cast<size_t>(r) * kGdpVDim + c])
                               : 0.0f;
        const float delta = beta_r * (v_rc - p_c);
        for (uint32_t i = 0; i < kGdpQkDim; ++i) {
          state[row_off + i] = std::fma(k_hat[i], delta, state[row_off + i]);
        }
      }
    }

    // Query readout o = S^T q
    std::array<float, kGdpVDim> o_raw{};
    float sum_sq = 0.0f;
    for (uint32_t c = 0; c < kGdpVDim; ++c) {
      const size_t row_off = s_base + static_cast<size_t>(c) * kGdpQkDim;
      float acc = 0.0f;
      for (uint32_t i = 0; i < kGdpQkDim; ++i) {
        acc = std::fma(sanitize_finite(q[q_base + i]), state[row_off + i], acc);
      }
      o_raw[c] = acc;
      sum_sq = std::fma(acc, acc, sum_sq);
    }

    // Mamba-2 RMSNorm + SiLU output gate
    const float safe_eps = (std::isfinite(rms_eps) && rms_eps > 0.0f) ? rms_eps : 1.0e-6f;
    const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(kGdpVDim) + safe_eps);
    for (uint32_t c = 0; c < kGdpVDim; ++c) {
      const float w = (rms_weight != nullptr) ? sanitize_finite((*rms_weight)[c]) : 1.0f;
      const float g = (z_gate != nullptr) ? safe_silu_f32((*z_gate)[o_base + c]) : 1.0f;
      out[o_base + c] = (o_raw[c] * inv_rms * w) * g;
    }
  }
}

double frobenius_norm(const std::vector<float>& mat, size_t offset, size_t count) {
  double sum = 0.0;
  for (size_t i = 0; i < count; ++i) {
    const double v = static_cast<double>(mat[offset + i]);
    sum += v * v;
  }
  return std::sqrt(sum);
}

// Deterministic pseudo-random generator in [-1, 1]
float det_val(uint32_t seed) {
  uint32_t x = seed * 747796405U + 2891336453U;
  x = ((x >> ((x >> 28U) + 4U)) ^ x) * 277803737U;
  x = (x >> 22U) ^ x;
  return (static_cast<float>(x & 0xFFFFU) / 32767.5f) - 1.0f;
}

void test_config_constants() {
  check(kNumGdpLayers == 32U, "kNumGdpLayers == 32");
  check(kDim == 3072U, "kDim == 3072");
  check(kGdpNumQkHeads == 24U, "kGdpNumQkHeads == 24");
  check(kGdpNumVHeads == 24U, "kGdpNumVHeads == 24");
  check(kGdpQkDim == 128U, "kGdpQkDim == 128");
  check(kGdpVDim == 64U, "kGdpVDim == 64");
  check(kGdpConvKernel == 4U, "kGdpConvKernel == 4");
  check(kGdpHouseholderOrder == 3U, "kGdpHouseholderOrder == 3");
  check(kGdpStateBytesPerLayer == 811008ULL, "kGdpStateBytesPerLayer == 811008");
  std::printf("[PASS] test_config_constants\n");
}

void test_conv4_recurrence() {
  constexpr uint32_t kSteps = 6U;
  const uint32_t C = kDim; // Full 3072 channels
  std::vector<float> state(static_cast<size_t>(C) * kGdpConvKernel, 0.0f);
  std::vector<float> weight(static_cast<size_t>(C) * kGdpConvKernel, 0.0f);
  std::vector<float> bias(C, 0.0f);
  std::vector<std::vector<float>> seq_x(kSteps, std::vector<float>(C, 0.0f));

  for (uint32_t c = 0; c < C; ++c) {
    bias[c] = 0.05f * det_val(c + 11U);
    for (uint32_t j = 0; j < kGdpConvKernel; ++j) {
      weight[static_cast<size_t>(c) * kGdpConvKernel + j] = 0.25f * det_val(c * 7U + j + 1U);
    }
    for (uint32_t t = 0; t < kSteps; ++t) {
      seq_x[t][c] = det_val(t * 4099U + c + 17U);
    }
  }

  std::vector<float> y_out(C, 0.0f);
  float max_err = 0.0f;
  for (uint32_t t = 0; t < kSteps; ++t) {
    host_gdp_conv4_step(seq_x[t], state, weight, &bias, y_out, C, /*apply_silu=*/false);
    for (uint32_t c = 0; c < C; ++c) {
      float ref = bias[c];
      for (uint32_t j = 0; j < kGdpConvKernel; ++j) {
        // j=3 -> t, j=2 -> t-1, j=1 -> t-2, j=0 -> t-3
        const int32_t src_t = static_cast<int32_t>(t) - static_cast<int32_t>(kGdpConvKernel - 1U - j);
        const float x_val = (src_t >= 0) ? seq_x[static_cast<size_t>(src_t)][c] : 0.0f;
        ref += weight[static_cast<size_t>(c) * kGdpConvKernel + j] * x_val;
      }
      max_err = std::fmax(max_err, std::fabs(y_out[c] - ref));
    }
  }
  check(max_err < 1.0e-5f, "conv4 causal recurrence matches 1D convolution reference across 3072 channels");

  // Verify SiLU conv4 path and NaN input sanitization
  std::vector<float> nan_in(C, std::numeric_limits<float>::quiet_NaN());
  host_gdp_conv4_step(nan_in, state, weight, &bias, y_out, C, /*apply_silu=*/true);
  bool all_finite = true;
  for (float v : y_out) {
    if (!std::isfinite(v)) {
      all_finite = false;
      break;
    }
  }
  check(all_finite, "conv4 + SiLU produces strictly finite outputs even on NaN input");
  std::printf("[PASS] test_conv4_recurrence (max_err=%.2e)\n", static_cast<double>(max_err));
}

void test_softplus_decay_stability() {
  const float sp_neg100 = safe_softplus_f32(-100.0f);
  const float sp_zero = safe_softplus_f32(0.0f);
  const float sp_pos100 = safe_softplus_f32(100.0f);
  const float sp_pos1000 = safe_softplus_f32(1000.0f);
  const float sp_neg1000 = safe_softplus_f32(-1000.0f);
  const float sp_pinf = safe_softplus_f32(std::numeric_limits<float>::infinity());
  const float sp_ninf = safe_softplus_f32(-std::numeric_limits<float>::infinity());
  const float sp_nan = safe_softplus_f32(std::numeric_limits<float>::quiet_NaN());

  check(std::isfinite(sp_neg100) && std::fabs(sp_neg100) < 1.0e-7f, "softplus(-100) == 0");
  check(std::isfinite(sp_zero) && std::fabs(sp_zero - std::log(2.0f)) < 1.0e-6f, "softplus(0) == ln(2)");
  check(std::isfinite(sp_pos100) && std::fabs(sp_pos100 - 100.0f) < 1.0e-5f, "softplus(+100) == 100");
  check(std::isfinite(sp_pos1000) && std::fabs(sp_pos1000 - 1000.0f) < 1.0e-4f, "softplus(+1000) == 1000");
  check(std::isfinite(sp_neg1000) && sp_neg1000 == 0.0f, "softplus(-1000) == 0");
  check(std::isfinite(sp_pinf) && sp_pinf > 0.0f, "softplus(+Inf) is finite positive");
  check(std::isfinite(sp_ninf) && sp_ninf == 0.0f, "softplus(-Inf) == 0");
  check(std::isfinite(sp_nan) && sp_nan == 0.0f, "softplus(NaN) == 0");

  const float d_neg100 = safe_softplus_decay_f32(-100.0f);
  const float d_zero = safe_softplus_decay_f32(0.0f);
  const float d_pos100 = safe_softplus_decay_f32(100.0f);
  const float d_pinf = safe_softplus_decay_f32(std::numeric_limits<float>::infinity());
  const float d_ninf = safe_softplus_decay_f32(-std::numeric_limits<float>::infinity());
  const float d_nan = safe_softplus_decay_f32(std::numeric_limits<float>::quiet_NaN());

  check(std::fabs(d_neg100 - 1.0f) < 1.0e-6f, "decay(-100) == 1.0");
  check(std::fabs(d_zero - 0.5f) < 1.0e-6f, "decay(0) == 0.5");
  check(std::isfinite(d_pos100) && d_pos100 >= 0.0f && d_pos100 < 1.0e-30f, "decay(+100) == 0");
  check(std::isfinite(d_pinf) && d_pinf == 0.0f, "decay(+Inf) == 0");
  check(std::isfinite(d_ninf) && d_ninf == 1.0f, "decay(-Inf) == 1");
  check(std::isfinite(d_nan) && d_nan == 1.0f, "decay(NaN) == 1");
  std::printf("[PASS] test_softplus_decay_stability (d[-100]=%.6f, d[0]=%.6f, d[+100]=%.2e)\n",
              static_cast<double>(d_neg100), static_cast<double>(d_zero), static_cast<double>(d_pos100));
}

void test_householder3_orthogonality_and_norm() {
  // 1. Explicitly construct H = H_2 * H_1 * H_0 (128x128) and verify H^T H == I and H H^T == I
  std::array<std::array<double, kGdpQkDim>, kGdpHouseholderOrder> u{};
  std::vector<float> k_h3(kGdpHouseholderOrder * kGdpQkDim, 0.0f);
  for (uint32_t r = 0; r < kGdpHouseholderOrder; ++r) {
    double nsq = 0.0;
    for (uint32_t i = 0; i < kGdpQkDim; ++i) {
      const float raw = det_val(r * 1009U + i + 3U);
      k_h3[static_cast<size_t>(r) * kGdpQkDim + i] = raw;
      u[r][i] = static_cast<double>(raw);
      nsq += u[r][i] * u[r][i];
    }
    const double inv = 1.0 / std::sqrt(nsq);
    for (uint32_t i = 0; i < kGdpQkDim; ++i) {
      u[r][i] *= inv;
    }
  }

  // Start with H = I
  std::vector<double> H(static_cast<size_t>(kGdpQkDim) * kGdpQkDim, 0.0);
  for (uint32_t i = 0; i < kGdpQkDim; ++i) {
    H[static_cast<size_t>(i) * kGdpQkDim + i] = 1.0;
  }
  // Left-multiply H <- (I - 2 u_r u_r^T) H for r = 0, 1, 2
  for (uint32_t r = 0; r < kGdpHouseholderOrder; ++r) {
    for (uint32_t col = 0; col < kGdpQkDim; ++col) {
      double dot = 0.0;
      for (uint32_t row = 0; row < kGdpQkDim; ++row) {
        dot += u[r][row] * H[static_cast<size_t>(row) * kGdpQkDim + col];
      }
      for (uint32_t row = 0; row < kGdpQkDim; ++row) {
        H[static_cast<size_t>(row) * kGdpQkDim + col] -= 2.0 * u[r][row] * dot;
      }
    }
  }

  double ortho_err_sq = 0.0;
  for (uint32_t i = 0; i < kGdpQkDim; ++i) {
    for (uint32_t j = 0; j < kGdpQkDim; ++j) {
      double dot = 0.0;
      for (uint32_t k = 0; k < kGdpQkDim; ++k) {
        dot += H[static_cast<size_t>(k) * kGdpQkDim + i] * H[static_cast<size_t>(k) * kGdpQkDim + j];
      }
      const double target = (i == j) ? 1.0 : 0.0;
      const double diff = dot - target;
      ortho_err_sq += diff * diff;
    }
  }
  const double ortho_err = std::sqrt(ortho_err_sq);
  check(ortho_err < 1.0e-12, "Explicit Householder-3 composite H = H2*H1*H0 satisfies ||H^T H - I||_F < 1e-12");

  // 2. Verify host_gdp_householder3_step with alpha=1 (decay_raw=-100), beta=2, v=nullptr
  //    preserves Frobenius norm and matches H * S_old element-by-element.
  std::vector<float> state(static_cast<size_t>(kGdpVDim) * kGdpQkDim, 0.0f);
  for (size_t i = 0; i < state.size(); ++i) {
    state[i] = det_val(static_cast<uint32_t>(i) + 5003U);
  }
  const std::vector<float> state_orig = state;
  const double norm_before = frobenius_norm(state_orig, 0U, state_orig.size());

  std::vector<float> q(kGdpQkDim, 0.0f);
  for (uint32_t i = 0; i < kGdpQkDim; ++i) {
    q[i] = det_val(i + 9001U);
  }
  std::vector<float> beta_h3 = {2.0f, 2.0f, 2.0f};
  std::vector<float> decay_raw = {-100.0f}; // alpha = exp(-softplus(-100)) = 1.0
  std::vector<float> out(kGdpVDim, 0.0f);

  host_gdp_householder3_step(state, q, k_h3, nullptr, beta_h3, decay_raw, nullptr, nullptr, nullptr, out, 1U);

  const double norm_after = frobenius_norm(state, 0U, state.size());
  const double rel_norm_err = std::fabs(norm_after - norm_before) / norm_before;
  check(rel_norm_err < 1.0e-6, "Householder-3 (beta=2, alpha=1, v=0) preserves state Frobenius norm");

  double max_elem_err = 0.0;
  for (uint32_t c = 0; c < kGdpVDim; ++c) {
    for (uint32_t row = 0; row < kGdpQkDim; ++row) {
      double ref = 0.0;
      for (uint32_t col = 0; col < kGdpQkDim; ++col) {
        ref += H[static_cast<size_t>(row) * kGdpQkDim + col] *
               static_cast<double>(state_orig[static_cast<size_t>(c) * kGdpQkDim + col]);
      }
      const double got = static_cast<double>(state[static_cast<size_t>(c) * kGdpQkDim + row]);
      max_elem_err = std::max(max_elem_err, std::fabs(got - ref));
    }
  }
  check(max_elem_err < 1.0e-5, "Householder-3 state update matches dense H2*H1*H0*S_old");

  // 3. Reversing the 3 reflections (H0 * H1 * H2) recovers state_orig exactly!
  std::vector<float> k_h3_rev(kGdpHouseholderOrder * kGdpQkDim, 0.0f);
  for (uint32_t r = 0; r < kGdpHouseholderOrder; ++r) {
    const uint32_t src_r = kGdpHouseholderOrder - 1U - r;
    for (uint32_t i = 0; i < kGdpQkDim; ++i) {
      k_h3_rev[static_cast<size_t>(r) * kGdpQkDim + i] = k_h3[static_cast<size_t>(src_r) * kGdpQkDim + i];
    }
  }
  host_gdp_householder3_step(state, q, k_h3_rev, nullptr, beta_h3, decay_raw, nullptr, nullptr, nullptr, out, 1U);
  double roundtrip_err = 0.0;
  for (size_t i = 0; i < state.size(); ++i) {
    roundtrip_err = std::max(roundtrip_err, std::fabs(static_cast<double>(state[i]) - static_cast<double>(state_orig[i])));
  }
  check(roundtrip_err < 1.0e-5, "Reversed Householder-3 reflection recovers original state (H^-1 = H^T)");

  // 4. Degenerate zero-norm key safety: state must remain finite and unchanged
  std::vector<float> k_zero(kGdpHouseholderOrder * kGdpQkDim, 0.0f);
  const std::vector<float> state_before_zero = state;
  host_gdp_householder3_step(state, q, k_zero, nullptr, beta_h3, decay_raw, nullptr, nullptr, nullptr, out, 1U);
  double zero_key_err = 0.0;
  for (size_t i = 0; i < state.size(); ++i) {
    check(std::isfinite(state[i]), "Zero-key state element is finite");
    zero_key_err = std::max(zero_key_err, std::fabs(static_cast<double>(state[i]) - static_cast<double>(state_before_zero[i])));
  }
  check(zero_key_err == 0.0, "Zero-norm keys act as identity reflection without NaN/Inf");

  // 5. Multi-step spectral stability across 100 steps with all 24 heads & non-zero v
  const uint32_t H_cnt = kGdpNumVHeads;
  std::vector<float> full_state(static_cast<size_t>(H_cnt) * kGdpVDim * kGdpQkDim, 0.0f);
  std::vector<float> full_q(static_cast<size_t>(H_cnt) * kGdpQkDim, 0.0f);
  std::vector<float> full_k(static_cast<size_t>(H_cnt) * kGdpHouseholderOrder * kGdpQkDim, 0.0f);
  std::vector<float> full_v(static_cast<size_t>(H_cnt) * kGdpHouseholderOrder * kGdpVDim, 0.0f);
  std::vector<float> full_beta(static_cast<size_t>(H_cnt) * kGdpHouseholderOrder, 1.5f);
  std::vector<float> full_decay(H_cnt, -2.0f); // softplus(-2) ~ 0.127 -> alpha ~ 0.881
  std::vector<float> full_z(static_cast<size_t>(H_cnt) * kGdpVDim, 0.5f);
  std::vector<float> full_out(static_cast<size_t>(H_cnt) * kGdpVDim, 0.0f);

  for (uint32_t step = 0; step < 100U; ++step) {
    for (size_t i = 0; i < full_q.size(); ++i) full_q[i] = det_val(step * 131U + static_cast<uint32_t>(i));
    for (size_t i = 0; i < full_k.size(); ++i) full_k[i] = det_val(step * 257U + static_cast<uint32_t>(i) + 1U);
    for (size_t i = 0; i < full_v.size(); ++i) full_v[i] = 0.5f * det_val(step * 521U + static_cast<uint32_t>(i) + 3U);
    host_gdp_householder3_step(full_state, full_q, full_k, &full_v, full_beta, full_decay,
                               nullptr, &full_z, nullptr, full_out, H_cnt);
  }
  const double full_norm = frobenius_norm(full_state, 0U, full_state.size());
  check(std::isfinite(full_norm) && full_norm < 1.0e4, "24-head 100-step Householder-3 recurrence remains spectrally bounded");
  std::printf("[PASS] test_householder3_orthogonality_and_norm (ortho_err=%.2e, rel_norm_err=%.2e, max_elem_err=%.2e)\n",
              ortho_err, rel_norm_err, max_elem_err);
}

void test_mamba2_silu_output_gate() {
  // 1. Direct SiLU accuracy and extreme-value safety
  check(std::fabs(safe_silu_f32(0.0f)) < 1.0e-7f, "silu(0) == 0");
  const float s_pos = safe_silu_f32(2.0f);
  const float s_pos_ref = 2.0f / (1.0f + std::exp(-2.0f));
  check(std::fabs(s_pos - s_pos_ref) < 1.0e-6f, "silu(+2) matches exact formula");
  const float s_neg = safe_silu_f32(-2.0f);
  const float s_neg_ref = -2.0f / (1.0f + std::exp(2.0f));
  check(std::fabs(s_neg - s_neg_ref) < 1.0e-6f, "silu(-2) matches exact formula");
  check(std::isfinite(safe_silu_f32(-100.0f)) && std::fabs(safe_silu_f32(-100.0f)) < 1.0e-30f, "silu(-100) == 0");
  check(std::isfinite(safe_silu_f32(100.0f)) && std::fabs(safe_silu_f32(100.0f) - 100.0f) < 1.0e-5f, "silu(+100) == 100");
  check(std::isfinite(safe_silu_f32(-std::numeric_limits<float>::infinity())) &&
            safe_silu_f32(-std::numeric_limits<float>::infinity()) == 0.0f,
        "silu(-Inf) == 0 (no -Inf * 0 NaN)");
  check(std::isfinite(safe_silu_f32(std::numeric_limits<float>::infinity())), "silu(+Inf) is finite");
  check(std::isfinite(safe_silu_f32(std::numeric_limits<float>::quiet_NaN())) &&
            safe_silu_f32(std::numeric_limits<float>::quiet_NaN()) == 0.0f,
        "silu(NaN) == 0");

  // 2. End-to-end RMSNorm + SiLU gate inside GDP step
  // Construct state with identity-like readout so o_raw[c] = c + 1
  std::vector<float> state(static_cast<size_t>(kGdpVDim) * kGdpQkDim, 0.0f);
  for (uint32_t c = 0; c < kGdpVDim; ++c) {
    state[static_cast<size_t>(c) * kGdpQkDim + 0U] = static_cast<float>(c + 1U);
  }
  std::vector<float> q(kGdpQkDim, 0.0f);
  q[0] = 1.0f;
  std::vector<float> k_zero(kGdpHouseholderOrder * kGdpQkDim, 0.0f);
  std::vector<float> beta_zero = {0.0f, 0.0f, 0.0f};
  std::vector<float> decay_raw = {-100.0f}; // alpha = 1.0
  std::vector<float> z_gate(kGdpVDim, 0.0f);
  std::vector<float> rms_weight(kGdpVDim, 0.0f);
  for (uint32_t c = 0; c < kGdpVDim; ++c) {
    z_gate[c] = (static_cast<float>(c) - 32.0f) * 0.25f;
    rms_weight[c] = 1.0f + 0.01f * static_cast<float>(c);
  }
  std::vector<float> out(kGdpVDim, 0.0f);
  constexpr float kEps = 1.0e-6f;

  host_gdp_householder3_step(state, q, k_zero, nullptr, beta_zero, decay_raw,
                             nullptr, &z_gate, &rms_weight, out, 1U, kEps);

  double sum_sq = 0.0;
  for (uint32_t c = 0; c < kGdpVDim; ++c) {
    const double o = static_cast<double>(c + 1U);
    sum_sq += o * o;
  }
  const double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(kGdpVDim) + static_cast<double>(kEps));
  double max_gate_err = 0.0;
  for (uint32_t c = 0; c < kGdpVDim; ++c) {
    const double z = static_cast<double>(z_gate[c]);
    const double silu_z = z / (1.0 + std::exp(-z));
    const double ref = (static_cast<double>(c + 1U) * inv_rms * static_cast<double>(rms_weight[c])) * silu_z;
    max_gate_err = std::max(max_gate_err, std::fabs(static_cast<double>(out[c]) - ref));
  }
  check(max_gate_err < 1.0e-5, "Mamba-2 RMSNorm + SiLU output gate matches double-precision reference");
  std::printf("[PASS] test_mamba2_silu_output_gate (max_gate_err=%.2e)\n", max_gate_err);
}

} // namespace

int main() {
  test_config_constants();
  test_conv4_recurrence();
  test_softplus_decay_stability();
  test_householder3_orthogonality_and_norm();
  test_mamba2_silu_output_gate();

  if (g_failures != 0) {
    std::fprintf(stderr, "FAILED with %d assertion(s).\n", g_failures);
    return 1;
  }
  std::printf("ALL NemoChonk GDP Householder-3 host tests PASSED (5/5 suites).\n");
  return 0;
}
