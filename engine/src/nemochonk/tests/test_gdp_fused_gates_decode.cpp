// Standalone C++20 unit tests for NemoChonk-Nano-95B-A7B Phase 7:
//   - Mistral5#21: Fused GDP Gates (`gdp_gates_fused` / `fused_gdp_gates_host`)
//   - Mistral5#15: Register-Resident Fused Recurrent GDP Householder-3 Decode
//                  (`fused_recurrent_gdp_decode` / `fused_recurrent_gdp_decode_host`)
//   - MTP per-token snapshot & rollback (`gdp_mtp_rollback_state_host`, Delta-KLD = 0.0)
//   - NULL_BLOCK_ID = 0 and PAD_SLOT_ID = -1 no-op safety
//   - KernelLaunchStats telemetry (19 -> 1 at spec_len=1, 20 -> 1 at spec_len=4)

#include "nemochonk_gdp_fused_gates_decode_gfx1101.hip"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using namespace strata::nemochonk::hip;

int g_checks_run = 0;
int g_failures = 0;
double g_max_abs_fp32_vs_fp64 = 0.0;

void check(bool cond, const char* msg) {
  ++g_checks_run;
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_failures;
  }
}

float det_val(uint32_t seed) {
  uint32_t x = seed * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  x = (x >> 22u) ^ x;
  return (static_cast<float>(x & 0xffffu) / 32767.5f) - 1.0f;
}

double max_abs_diff_f32_f64(const std::vector<float>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) {
    return 1.0e9;
  }
  double m = 0.0;
  for (size_t i = 0u; i < a.size(); ++i) {
    const double d = std::fabs(static_cast<double>(a[i]) - b[i]);
    if (d > m) {
      m = d;
    }
  }
  return m;
}

double max_abs_diff_f32(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) {
    return 1.0e9;
  }
  double m = 0.0;
  for (size_t i = 0u; i < a.size(); ++i) {
    const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    if (d > m) {
      m = d;
    }
  }
  return m;
}

// ---------------------------------------------------------------------------
// Naive FP64 Multi-Step Reference for GDP Householder-3 Recurrent Decode
// ---------------------------------------------------------------------------
void naive_fp64_gdp_decode_reference(
    std::vector<double>& state_pool_f64,
    const std::vector<int32_t>& state_slot_ids,
    const std::vector<float>& q_in,
    const std::vector<float>& k_h3_in,
    const std::vector<float>& v_h3_in,
    const std::vector<float>& w_decay_beta,
    const std::vector<float>& a_log,
    const std::vector<float>& dt_bias,
    std::vector<double>& out_f64,
    const GdpFusedDecodeParams& params) {
  const int64_t row_stride =
      gdp_resolve_w_row_stride(params.w_row_stride, params.num_heads, kGdpFusedHouseholderOrder);
  const int64_t beta_off = gdp_resolve_beta_col_offset(
      params.beta_col_offset, params.alpha_col_offset, params.alpha_head_stride, params.num_heads);
  const double eff_q_scale =
      (params.q_scale > 0.0f) ? static_cast<double>(params.q_scale)
                              : (1.0 / std::sqrt(static_cast<double>(kGdpFusedQkDim)));

  for (int32_t b = 0; b < params.batch_size; ++b) {
    const int32_t slot_id = state_slot_ids[static_cast<size_t>(b)];
    if (!gdp_is_valid_slot(slot_id, params.num_state_slots)) {
      for (int32_t t = 0; t < params.spec_len; ++t) {
        for (int32_t h = 0; h < params.num_heads; ++h) {
          const int64_t out_base =
              ((static_cast<int64_t>(b) * static_cast<int64_t>(params.spec_len) + static_cast<int64_t>(t)) *
                   static_cast<int64_t>(params.num_heads) +
               static_cast<int64_t>(h)) *
              static_cast<int64_t>(kGdpFusedVDim);
          for (int32_t v = 0; v < kGdpFusedVDim; ++v) {
            out_f64[static_cast<size_t>(out_base + static_cast<int64_t>(v))] = 0.0;
          }
        }
      }
      continue;
    }

    for (int32_t h = 0; h < params.num_heads; ++h) {
      const int64_t state_base = gdp_state_slot_offset_i64(slot_id, h, params.num_heads);
      const double a_val = static_cast<double>(a_log[static_cast<size_t>(h)]);
      const double dt_val = dt_bias.empty() ? 0.0 : static_cast<double>(dt_bias[static_cast<size_t>(h)]);

      for (int32_t t = 0; t < params.spec_len; ++t) {
        const int64_t tok_idx =
            static_cast<int64_t>(b) * static_cast<int64_t>(params.spec_len) + static_cast<int64_t>(t);
        const int64_t th = tok_idx * static_cast<int64_t>(params.num_heads) + static_cast<int64_t>(h);
        const int64_t q_base = th * static_cast<int64_t>(kGdpFusedQkDim);
        const int64_t k_base = th * static_cast<int64_t>(kGdpFusedHouseholderOrder * kGdpFusedQkDim);
        const int64_t v_base = th * static_cast<int64_t>(kGdpFusedHouseholderOrder * kGdpFusedVDim);
        const int64_t out_base = th * static_cast<int64_t>(kGdpFusedVDim);
        const int64_t w_row_base = tok_idx * row_stride;

        // 1. FP64 log_decay & decay
        const double alpha_logit = static_cast<double>(
            w_decay_beta[static_cast<size_t>(w_row_base + params.alpha_col_offset +
                                             static_cast<int64_t>(h) * params.alpha_head_stride)]);
        const double x = alpha_logit + dt_val;
        const double sp = (x > 20.0) ? x : ((x < -80.0) ? 0.0 : std::log1p(std::exp(x)));
        double log_decay = -std::exp(a_val) * sp;
        if (params.has_decay_lower_bound && log_decay < static_cast<double>(params.decay_lower_bound)) {
          log_decay = static_cast<double>(params.decay_lower_bound);
        }
        const double decay = std::exp(log_decay);

        // Decay state
        const int64_t state_elems =
            static_cast<int64_t>(kGdpFusedVDim) * static_cast<int64_t>(kGdpFusedQkDim);
        for (int64_t i = 0; i < state_elems; ++i) {
          state_pool_f64[static_cast<size_t>(state_base + i)] *= decay;
        }

        // 2. Householder-3 updates in FP64
        for (int32_t r = 0; r < kGdpFusedHouseholderOrder; ++r) {
          double k_hat[kGdpFusedQkDim];
          double norm_sq = 0.0;
          for (int32_t k = 0; k < kGdpFusedQkDim; ++k) {
            const double val = static_cast<double>(
                k_h3_in[static_cast<size_t>(k_base + static_cast<int64_t>(r) * static_cast<int64_t>(kGdpFusedQkDim) +
                                            static_cast<int64_t>(k))]);
            k_hat[k] = val;
            norm_sq += val * val;
          }
          bool valid_key = true;
          if (params.l2_norm_keys) {
            valid_key = (norm_sq > static_cast<double>(kGdpFusedKeyNormEps));
            const double inv_norm = valid_key ? (1.0 / std::sqrt(norm_sq)) : 0.0;
            for (int32_t k = 0; k < kGdpFusedQkDim; ++k) {
              k_hat[k] *= inv_norm;
            }
          }
          const int64_t beta_in_idx =
              w_row_base + beta_off +
              (static_cast<int64_t>(h) * static_cast<int64_t>(kGdpFusedHouseholderOrder) +
               static_cast<int64_t>(r)) *
                  params.beta_head_stride;
          const double beta_logit = static_cast<double>(w_decay_beta[static_cast<size_t>(beta_in_idx)]);
          const double beta_r =
              valid_key ? (static_cast<double>(params.beta_scale) / (1.0 + std::exp(-beta_logit))) : 0.0;

          if (beta_r > 0.0) {
            for (int32_t v = 0; v < kGdpFusedVDim; ++v) {
              const int64_t row_off = state_base + static_cast<int64_t>(v) * static_cast<int64_t>(kGdpFusedQkDim);
              double proj = 0.0;
              for (int32_t k = 0; k < kGdpFusedQkDim; ++k) {
                proj += k_hat[k] * state_pool_f64[static_cast<size_t>(row_off + static_cast<int64_t>(k))];
              }
              const double v_val = static_cast<double>(
                  v_h3_in[static_cast<size_t>(v_base + static_cast<int64_t>(r) * static_cast<int64_t>(kGdpFusedVDim) +
                                              static_cast<int64_t>(v))]);
              const double delta = beta_r * (v_val - proj);
              for (int32_t k = 0; k < kGdpFusedQkDim; ++k) {
                state_pool_f64[static_cast<size_t>(row_off + static_cast<int64_t>(k))] += k_hat[k] * delta;
              }
            }
          }
        }

        // 3. Query readout in FP64
        double q_hat[kGdpFusedQkDim];
        double q_norm_sq = 0.0;
        for (int32_t k = 0; k < kGdpFusedQkDim; ++k) {
          const double val = static_cast<double>(q_in[static_cast<size_t>(q_base + static_cast<int64_t>(k))]);
          q_hat[k] = val;
          q_norm_sq += val * val;
        }
        if (params.l2_norm_queries) {
          const double inv_q =
              (q_norm_sq > static_cast<double>(kGdpFusedKeyNormEps)) ? (1.0 / std::sqrt(q_norm_sq)) : 0.0;
          for (int32_t k = 0; k < kGdpFusedQkDim; ++k) {
            q_hat[k] *= inv_q;
          }
        }
        for (int32_t v = 0; v < kGdpFusedVDim; ++v) {
          const int64_t row_off = state_base + static_cast<int64_t>(v) * static_cast<int64_t>(kGdpFusedQkDim);
          double acc = 0.0;
          for (int32_t k = 0; k < kGdpFusedQkDim; ++k) {
            acc += q_hat[k] * state_pool_f64[static_cast<size_t>(row_off + static_cast<int64_t>(k))];
          }
          out_f64[static_cast<size_t>(out_base + static_cast<int64_t>(v))] = eff_q_scale * acc;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Test 1: Softplus Linear Crossover (x > 20.0f) & decay_lower_bound Clamp
// ---------------------------------------------------------------------------
void test_softplus_crossover_and_gates_fused() {
  // Exact linear crossover above 20.0f (no overflow/NaN at x = 25.0f, 80.0f, 500.0f)
  const float sp_25 = gdp_stable_softplus_f32(25.0f);
  const float sp_80 = gdp_stable_softplus_f32(80.0f);
  const float sp_500 = gdp_stable_softplus_f32(500.0f);
  check(std::isfinite(sp_25) && sp_25 == 25.0f, "softplus(25.0f) == 25.0f without overflow/NaN");
  check(std::isfinite(sp_80) && sp_80 == 80.0f, "softplus(80.0f) == 80.0f without overflow/NaN");
  check(std::isfinite(sp_500) && sp_500 == 500.0f, "softplus(500.0f) == 500.0f without overflow/NaN");

  // Continuity at x = 20.0f and accuracy below 20.0f
  const float sp_20 = gdp_stable_softplus_f32(20.0f);
  check(std::isfinite(sp_20) && std::fabs(sp_20 - 20.0f) < 1.0e-5f, "softplus(20.0f) continuous at crossover");
  const float sp_0 = gdp_stable_softplus_f32(0.0f);
  check(std::fabs(sp_0 - std::log(2.0f)) < 1.0e-6f, "softplus(0.0f) == ln(2)");
  const float sp_neg100 = gdp_stable_softplus_f32(-100.0f);
  check(sp_neg100 == 0.0f, "softplus(-100.0f) underflows cleanly to 0.0f");
  const float sp_nan = gdp_stable_softplus_f32(std::numeric_limits<float>::quiet_NaN());
  check(sp_nan == 0.0f, "softplus(NaN) sanitized to 0.0f");

  // Strided w_decay_beta projection + decay_lower_bound clamp test
  const int32_t num_tokens = 4;
  const int32_t num_heads = 24;
  const int64_t extra_prefix = 8; // Simulate leading columns in a fused QKV/gate projection
  const int64_t row_stride = extra_prefix + num_heads * 2 + 16;

  std::vector<float> w_decay_beta(static_cast<size_t>(num_tokens) * static_cast<size_t>(row_stride), 0.0f);
  std::vector<float> a_log(static_cast<size_t>(num_heads));
  std::vector<float> dt_bias(static_cast<size_t>(num_heads));

  for (int32_t h = 0; h < num_heads; ++h) {
    a_log[static_cast<size_t>(h)] = -0.5f + 0.3f * det_val(100u + static_cast<uint32_t>(h));
    dt_bias[static_cast<size_t>(h)] = 0.25f * det_val(200u + static_cast<uint32_t>(h));
  }
  for (int32_t t = 0; t < num_tokens; ++t) {
    const int64_t rbase = static_cast<int64_t>(t) * row_stride;
    for (int32_t h = 0; h < num_heads; ++h) {
      float alpha_val = 2.0f * det_val(300u + static_cast<uint32_t>(t * num_heads + h));
      if (t == 1 && h == 0) alpha_val = 25.0f; // Triggers x > 20.0f crossover
      if (t == 2 && h == 1) alpha_val = 80.0f; // Triggers x > 20.0f crossover & lower-bound clamp
      w_decay_beta[static_cast<size_t>(rbase + extra_prefix + h)] = alpha_val;
      w_decay_beta[static_cast<size_t>(rbase + extra_prefix + num_heads + h)] =
          3.0f * det_val(500u + static_cast<uint32_t>(t * num_heads + h));
    }
  }

  GdpGatesFusedParams gparams{};
  gparams.num_tokens = num_tokens;
  gparams.num_heads = num_heads;
  gparams.num_beta_per_head = 1;
  gparams.w_row_stride = row_stride;
  gparams.alpha_col_offset = extra_prefix;
  gparams.alpha_head_stride = 1;
  gparams.beta_col_offset = extra_prefix + num_heads;
  gparams.beta_head_stride = 1;
  gparams.has_decay_lower_bound = true;
  gparams.decay_lower_bound = -12.0f;

  std::vector<float> log_decay_out(static_cast<size_t>(num_tokens * num_heads), 0.0f);
  std::vector<float> beta_out(static_cast<size_t>(num_tokens * num_heads), 0.0f);
  KernelLaunchStats gstats{};
  const bool ok = fused_gdp_gates_host(
      w_decay_beta.data(), a_log.data(), dt_bias.data(), log_decay_out.data(), beta_out.data(), gparams, &gstats);
  check(ok, "fused_gdp_gates_host returns true on valid strided inputs");
  check(gstats.launches_per_layer == 1u, "gdp_gates_fused launches_per_layer == 1");

  double max_gate_err = 0.0;
  bool clamp_triggered = false;
  for (int32_t t = 0; t < num_tokens; ++t) {
    const int64_t rbase = static_cast<int64_t>(t) * row_stride;
    for (int32_t h = 0; h < num_heads; ++h) {
      const size_t idx = static_cast<size_t>(t * num_heads + h);
      const double a_logit = static_cast<double>(w_decay_beta[static_cast<size_t>(rbase + extra_prefix + h)]);
      const double b_logit =
          static_cast<double>(w_decay_beta[static_cast<size_t>(rbase + extra_prefix + num_heads + h)]);
      const double x = a_logit + static_cast<double>(dt_bias[static_cast<size_t>(h)]);
      const double sp = (x > 20.0) ? x : std::log1p(std::exp(x));
      double ref_ld = -std::exp(static_cast<double>(a_log[static_cast<size_t>(h)])) * sp;
      if (ref_ld < -12.0) {
        ref_ld = -12.0;
        clamp_triggered = true;
      }
      const double ref_beta = 1.0 / (1.0 + std::exp(-b_logit));
      check(std::isfinite(log_decay_out[idx]), "fused log_decay is finite");
      check(log_decay_out[idx] >= -12.0f, "fused log_decay respects decay_lower_bound clamp");
      check(beta_out[idx] > 0.0f && beta_out[idx] < 1.0f, "fused beta in (0, 1)");
      const double err_ld = std::fabs(static_cast<double>(log_decay_out[idx]) - ref_ld);
      const double err_b = std::fabs(static_cast<double>(beta_out[idx]) - ref_beta);
      if (err_ld > max_gate_err) max_gate_err = err_ld;
      if (err_b > max_gate_err) max_gate_err = err_b;
    }
  }
  check(clamp_triggered, "decay_lower_bound clamp was exercised on extreme alpha_logit=80.0f");
  check(max_gate_err < 1.0e-5, "fused_gdp_gates_host matches FP64 reference within 1e-5");
}

// ---------------------------------------------------------------------------
// Test 2: FP32 fused_recurrent_gdp_decode_host vs Naive FP64 Reference (spec_len=1..4)
// ---------------------------------------------------------------------------
void test_fused_decode_vs_fp64_reference() {
  const int32_t batch_size = 2;
  const int32_t num_heads = 4; // Representative subset for fast thorough sweeps
  const int32_t num_state_slots = 4;
  const size_t slot_elems =
      static_cast<size_t>(num_heads) * static_cast<size_t>(kGdpFusedVDim) * static_cast<size_t>(kGdpFusedQkDim);

  for (int32_t spec_len = 1; spec_len <= kGdpFusedMaxSpecLen; ++spec_len) {
    const int32_t total_tokens = batch_size * spec_len;
    const int64_t row_stride = static_cast<int64_t>(num_heads) * 4 + 6; // Strided projection

    std::vector<float> state_f32(static_cast<size_t>(num_state_slots) * slot_elems, 0.0f);
    std::vector<double> state_f64(state_f32.size(), 0.0);
    for (size_t i = 0u; i < state_f32.size(); ++i) {
      const float val = 0.25f * det_val(1000u + static_cast<uint32_t>(spec_len * 100000) + static_cast<uint32_t>(i));
      state_f32[i] = val;
      state_f64[i] = static_cast<double>(val);
    }

    std::vector<int32_t> state_slot_ids = {1, 3};
    std::vector<float> q_in(
        static_cast<size_t>(total_tokens) * static_cast<size_t>(num_heads) * static_cast<size_t>(kGdpFusedQkDim));
    std::vector<float> k_h3_in(static_cast<size_t>(total_tokens) * static_cast<size_t>(num_heads) *
                               static_cast<size_t>(kGdpFusedHouseholderOrder * kGdpFusedQkDim));
    std::vector<float> v_h3_in(static_cast<size_t>(total_tokens) * static_cast<size_t>(num_heads) *
                               static_cast<size_t>(kGdpFusedHouseholderOrder * kGdpFusedVDim));
    std::vector<float> w_decay_beta(static_cast<size_t>(total_tokens) * static_cast<size_t>(row_stride), 0.0f);
    std::vector<float> a_log(static_cast<size_t>(num_heads));
    std::vector<float> dt_bias(static_cast<size_t>(num_heads));

    for (size_t i = 0u; i < q_in.size(); ++i) {
      q_in[i] = 0.5f * det_val(2000u + static_cast<uint32_t>(i));
    }
    for (size_t i = 0u; i < k_h3_in.size(); ++i) {
      k_h3_in[i] = 0.6f * det_val(50000u + static_cast<uint32_t>(i));
    }
    for (size_t i = 0u; i < v_h3_in.size(); ++i) {
      v_h3_in[i] = 0.5f * det_val(90000u + static_cast<uint32_t>(i));
    }
    for (size_t i = 0u; i < w_decay_beta.size(); ++i) {
      w_decay_beta[i] = 1.5f * det_val(130000u + static_cast<uint32_t>(i));
    }
    for (int32_t h = 0; h < num_heads; ++h) {
      a_log[static_cast<size_t>(h)] = -1.2f + 0.2f * det_val(170000u + static_cast<uint32_t>(h));
      dt_bias[static_cast<size_t>(h)] = -0.3f + 0.4f * det_val(180000u + static_cast<uint32_t>(h));
    }

    GdpFusedDecodeParams dparams{};
    dparams.batch_size = batch_size;
    dparams.spec_len = spec_len;
    dparams.num_heads = num_heads;
    dparams.num_state_slots = num_state_slots;
    dparams.w_row_stride = row_stride;
    dparams.alpha_col_offset = 2;
    dparams.alpha_head_stride = 1;
    dparams.beta_col_offset = 2 + num_heads;
    dparams.beta_head_stride = 1;
    dparams.has_decay_lower_bound = true;
    dparams.decay_lower_bound = -10.0f;
    dparams.l2_norm_keys = true;
    dparams.l2_norm_queries = false;

    std::vector<float> out_f32(
        static_cast<size_t>(total_tokens) * static_cast<size_t>(num_heads) * static_cast<size_t>(kGdpFusedVDim), 0.0f);
    std::vector<double> out_f64(out_f32.size(), 0.0);

    KernelLaunchStats stats{};
    const bool ok = fused_recurrent_gdp_decode_host(
        state_f32.data(), state_slot_ids.data(), q_in.data(), k_h3_in.data(), v_h3_in.data(),
        w_decay_beta.data(), a_log.data(), dt_bias.data(), out_f32.data(), dparams, nullptr, nullptr, &stats);
    check(ok, "fused_recurrent_gdp_decode_host succeeds");
    check(stats.launches_per_layer == 1u, "fused_recurrent_gdp_decode_host reports launches_per_layer == 1");

    naive_fp64_gdp_decode_reference(
        state_f64, state_slot_ids, q_in, k_h3_in, v_h3_in, w_decay_beta, a_log, dt_bias, out_f64, dparams);

    const double out_err = max_abs_diff_f32_f64(out_f32, out_f64);
    const double state_err = max_abs_diff_f32_f64(state_f32, state_f64);
    const double step_max = (out_err > state_err) ? out_err : state_err;
    if (step_max > g_max_abs_fp32_vs_fp64) {
      g_max_abs_fp32_vs_fp64 = step_max;
    }
    check(out_err < 1.0e-4, "FP32 fused decode output vs FP64 reference max_abs < 1e-4");
    check(state_err < 1.0e-4, "FP32 fused decode final state vs FP64 reference max_abs < 1e-4");
  }
}

// ---------------------------------------------------------------------------
// Test 3: NULL_BLOCK_ID = 0 and PAD_SLOT_ID = -1 No-Op Safety
// ---------------------------------------------------------------------------
void test_null_block_and_pad_slot_safety() {
  const int32_t batch_size = 3; // slot 0 (NULL_BLOCK_ID), slot -1 (PAD_SLOT_ID), slot 2 (valid)
  const int32_t spec_len = 2;
  const int32_t num_heads = 2;
  const int32_t num_state_slots = 3;
  const size_t slot_elems =
      static_cast<size_t>(num_heads) * static_cast<size_t>(kGdpFusedVDim) * static_cast<size_t>(kGdpFusedQkDim);

  // Fill slot 0 (NULL_BLOCK_ID) with recognizable canary pattern
  constexpr float kNullCanary = 42.125f;
  std::vector<float> state_pool(static_cast<size_t>(num_state_slots) * slot_elems, 0.1f);
  for (size_t i = 0u; i < slot_elems; ++i) {
    state_pool[i] = kNullCanary;
  }
  const std::vector<float> valid_slot2_before(
      state_pool.begin() + static_cast<std::ptrdiff_t>(2u * slot_elems),
      state_pool.begin() + static_cast<std::ptrdiff_t>(3u * slot_elems));

  std::vector<int32_t> state_slot_ids = {NULL_BLOCK_ID, PAD_SLOT_ID, 2};
  const int32_t total_tokens = batch_size * spec_len;
  std::vector<float> q_in(
      static_cast<size_t>(total_tokens) * static_cast<size_t>(num_heads) * static_cast<size_t>(kGdpFusedQkDim), 0.3f);
  std::vector<float> k_h3_in(static_cast<size_t>(total_tokens) * static_cast<size_t>(num_heads) *
                                 static_cast<size_t>(kGdpFusedHouseholderOrder * kGdpFusedQkDim),
                             0.2f);
  std::vector<float> v_h3_in(static_cast<size_t>(total_tokens) * static_cast<size_t>(num_heads) *
                                 static_cast<size_t>(kGdpFusedHouseholderOrder * kGdpFusedVDim),
                             0.7f);
  std::vector<float> w_decay_beta(static_cast<size_t>(total_tokens) * static_cast<size_t>(num_heads * 4), 0.5f);
  std::vector<float> a_log(static_cast<size_t>(num_heads), -0.5f);
  std::vector<float> dt_bias(static_cast<size_t>(num_heads), 0.1f);
  std::vector<float> out(
      static_cast<size_t>(total_tokens) * static_cast<size_t>(num_heads) * static_cast<size_t>(kGdpFusedVDim), 99.0f);

  GdpFusedDecodeParams dparams{};
  dparams.batch_size = batch_size;
  dparams.spec_len = spec_len;
  dparams.num_heads = num_heads;
  dparams.num_state_slots = num_state_slots;

  const bool ok = fused_recurrent_gdp_decode_host(
      state_pool.data(), state_slot_ids.data(), q_in.data(), k_h3_in.data(), v_h3_in.data(),
      w_decay_beta.data(), a_log.data(), dt_bias.data(), out.data(), dparams);
  check(ok, "fused_recurrent_gdp_decode_host succeeds with mixed NULL/PAD/valid slots");

  // 1. Verify NULL_BLOCK_ID = 0 canary untouched
  bool null_untouched = true;
  for (size_t i = 0u; i < slot_elems; ++i) {
    if (state_pool[i] != kNullCanary) {
      null_untouched = false;
      break;
    }
  }
  check(null_untouched, "NULL_BLOCK_ID = 0 state slot is strictly untouched (no-op)");

  // 2. Verify outputs for batch 0 (NULL_BLOCK_ID) and batch 1 (PAD_SLOT_ID) are zeroed
  const size_t batch_out_elems =
      static_cast<size_t>(spec_len) * static_cast<size_t>(num_heads) * static_cast<size_t>(kGdpFusedVDim);
  bool null_pad_zeroed = true;
  for (size_t i = 0u; i < 2u * batch_out_elems; ++i) {
    if (out[i] != 0.0f) {
      null_pad_zeroed = false;
      break;
    }
  }
  check(null_pad_zeroed, "NULL_BLOCK_ID and PAD_SLOT_ID batch outputs are deterministically zeroed");

  // 3. Verify valid slot 2 was updated and produced non-zero output
  const std::vector<float> valid_slot2_after(
      state_pool.begin() + static_cast<std::ptrdiff_t>(2u * slot_elems),
      state_pool.begin() + static_cast<std::ptrdiff_t>(3u * slot_elems));
  check(max_abs_diff_f32(valid_slot2_before, valid_slot2_after) > 1.0e-3,
        "Valid slot 2 in mixed batch updated normally");

  // 4. Verify rollback also treats NULL_BLOCK_ID and PAD_SLOT_ID as no-ops
  std::vector<float> dummy_snap(static_cast<size_t>(num_state_slots) * 5u * slot_elems, -7.0f);
  std::vector<int32_t> snap_ids = {NULL_BLOCK_ID, PAD_SLOT_ID, PAD_SLOT_ID};
  std::vector<int32_t> rb_steps = {0, 0, 0};
  const bool rb_ok = gdp_mtp_rollback_state_host(
      state_pool.data(), dummy_snap.data(), state_slot_ids.data(), snap_ids.data(), rb_steps.data(),
      batch_size, num_heads, num_state_slots, num_state_slots, 5);
  check(rb_ok, "gdp_mtp_rollback_state_host succeeds with NULL/PAD slots");
  bool null_still_untouched = true;
  for (size_t i = 0u; i < slot_elems; ++i) {
    if (state_pool[i] != kNullCanary) {
      null_still_untouched = false;
      break;
    }
  }
  check(null_still_untouched, "Rollback leaves NULL_BLOCK_ID = 0 canary strictly untouched");
}

// ---------------------------------------------------------------------------
// Test 4: spec_len = 1..4 with MTP Snapshot Rollback (Delta-KLD = 0.0)
// ---------------------------------------------------------------------------
void test_mtp_snapshot_rollback_exact() {
  const int32_t batch_size = 1;
  const int32_t num_heads = 2;
  const int32_t num_state_slots = 2;
  const int32_t num_snapshot_slots = 2;
  const int32_t stride_steps = kGdpFusedMaxSpecLen + 1; // 5
  const size_t slot_elems =
      static_cast<size_t>(num_heads) * static_cast<size_t>(kGdpFusedVDim) * static_cast<size_t>(kGdpFusedQkDim);

  std::vector<float> init_state(static_cast<size_t>(num_state_slots) * slot_elems, 0.0f);
  for (size_t i = slot_elems; i < init_state.size(); ++i) {
    init_state[i] = 0.4f * det_val(210000u + static_cast<uint32_t>(i));
  }

  // Generate 4 speculative tokens of inputs
  const int32_t max_spec = kGdpFusedMaxSpecLen;
  std::vector<float> q_all(
      static_cast<size_t>(max_spec) * static_cast<size_t>(num_heads) * static_cast<size_t>(kGdpFusedQkDim));
  std::vector<float> k_all(static_cast<size_t>(max_spec) * static_cast<size_t>(num_heads) *
                           static_cast<size_t>(kGdpFusedHouseholderOrder * kGdpFusedQkDim));
  std::vector<float> v_all(static_cast<size_t>(max_spec) * static_cast<size_t>(num_heads) *
                           static_cast<size_t>(kGdpFusedHouseholderOrder * kGdpFusedVDim));
  std::vector<float> w_all(static_cast<size_t>(max_spec) * static_cast<size_t>(num_heads * 4));
  std::vector<float> a_log(static_cast<size_t>(num_heads), -0.8f);
  std::vector<float> dt_bias(static_cast<size_t>(num_heads), 0.2f);

  for (size_t i = 0u; i < q_all.size(); ++i) q_all[i] = 0.5f * det_val(220000u + static_cast<uint32_t>(i));
  for (size_t i = 0u; i < k_all.size(); ++i) k_all[i] = 0.5f * det_val(250000u + static_cast<uint32_t>(i));
  for (size_t i = 0u; i < v_all.size(); ++i) v_all[i] = 0.5f * det_val(280000u + static_cast<uint32_t>(i));
  for (size_t i = 0u; i < w_all.size(); ++i) w_all[i] = 1.2f * det_val(310000u + static_cast<uint32_t>(i));

  std::vector<int32_t> state_slot_ids = {1};
  std::vector<int32_t> snap_slot_ids = {1};

  for (int32_t spec_len = 1; spec_len <= max_spec; ++spec_len) {
    std::vector<float> state_spec = init_state;
    std::vector<float> snapshot_pool(
        static_cast<size_t>(num_snapshot_slots) * static_cast<size_t>(stride_steps) * slot_elems, 0.0f);
    std::vector<float> out_spec(
        static_cast<size_t>(spec_len) * static_cast<size_t>(num_heads) * static_cast<size_t>(kGdpFusedVDim), 0.0f);

    GdpFusedDecodeParams dparams{};
    dparams.batch_size = batch_size;
    dparams.spec_len = spec_len;
    dparams.num_heads = num_heads;
    dparams.num_state_slots = num_state_slots;
    dparams.num_snapshot_slots = num_snapshot_slots;
    dparams.snapshot_stride_steps = stride_steps;

    const bool ok = fused_recurrent_gdp_decode_host(
        state_spec.data(), state_slot_ids.data(), q_all.data(), k_all.data(), v_all.data(),
        w_all.data(), a_log.data(), dt_bias.data(), out_spec.data(), dparams,
        snapshot_pool.data(), snap_slot_ids.data());
    check(ok, "MTP speculative decode with snapshot capture succeeds");

    // Verify state actually changed after speculation
    check(max_abs_diff_f32(state_spec, init_state) > 1.0e-3,
          "Speculative decode mutates state prior to rollback");

    // Rollback to step 0 (pre-speculation state) -> exact bit-for-bit restoration (Delta-KLD = 0.0)
    std::vector<int32_t> rb_step0 = {0};
    const bool rb0_ok = gdp_mtp_rollback_state_host(
        state_spec.data(), snapshot_pool.data(), state_slot_ids.data(), snap_slot_ids.data(),
        rb_step0.data(), batch_size, num_heads, num_state_slots, num_snapshot_slots, stride_steps);
    check(rb0_ok, "MTP rollback to step 0 succeeds");
    check(max_abs_diff_f32(state_spec, init_state) == 0.0,
          "MTP rollback to step 0 restores exact pre-speculation state (Delta-KLD = 0.0)");

    // For spec_len > 1, also verify rolling back to intermediate accepted step k < spec_len
    // matches running a fresh k-token decode bit-for-bit.
    if (spec_len > 1) {
      const int32_t accepted_k = spec_len - 1;
      std::vector<int32_t> rb_step_k = {accepted_k};
      const bool rbk_ok = gdp_mtp_rollback_state_host(
          state_spec.data(), snapshot_pool.data(), state_slot_ids.data(), snap_slot_ids.data(),
          rb_step_k.data(), batch_size, num_heads, num_state_slots, num_snapshot_slots, stride_steps);
      check(rbk_ok, "MTP rollback to intermediate accepted step succeeds");

      std::vector<float> state_fresh_k = init_state;
      std::vector<float> out_fresh_k(
          static_cast<size_t>(accepted_k) * static_cast<size_t>(num_heads) * static_cast<size_t>(kGdpFusedVDim), 0.0f);
      GdpFusedDecodeParams kparams = dparams;
      kparams.spec_len = accepted_k;
      const bool k_ok = fused_recurrent_gdp_decode_host(
          state_fresh_k.data(), state_slot_ids.data(), q_all.data(), k_all.data(), v_all.data(),
          w_all.data(), a_log.data(), dt_bias.data(), out_fresh_k.data(), kparams);
      check(k_ok, "Fresh k-step decode reference succeeds");
      check(max_abs_diff_f32(state_spec, state_fresh_k) == 0.0,
            "MTP rollback to intermediate step matches fresh k-step decode bit-for-bit (Delta-KLD = 0.0)");
    }
  }
}

// ---------------------------------------------------------------------------
// Test 5: KernelLaunchStats Telemetry (19 -> 1 for spec_len=1, 20 -> 1 for spec_len=4)
// ---------------------------------------------------------------------------
void test_launch_reduction_telemetry() {
  const KernelLaunchStats s1 = compute_gdp_decode_launch_stats(1);
  check(s1.baseline_launches_per_layer == 19u, "spec_len=1 baseline_launches_per_layer == 19");
  check(s1.fused_launches_per_layer == 1u && s1.launches_per_layer == 1u, "spec_len=1 launches_per_layer == 1");
  check(s1.launches_saved_per_layer == 18u, "spec_len=1 saves 18 launches per GDP layer");
  check(s1.num_gdp_layers == 32u, "NemoChonk-Nano has 32 GDP layers");
  check(s1.total_baseline_launches == 608u && s1.total_fused_launches == 32u && s1.total_launches_saved == 576u,
        "spec_len=1 reduces total GDP decode launches from 608 -> 32");
  check(s1.gates_fused && s1.state_register_resident, "spec_len=1 telemetry marks gates_fused and register-resident");

  const KernelLaunchStats s4 = compute_gdp_decode_launch_stats(4);
  check(s4.baseline_launches_per_layer == 20u, "spec_len=4 baseline_launches_per_layer == 20");
  check(s4.fused_launches_per_layer == 1u && s4.launches_per_layer == 1u, "spec_len=4 launches_per_layer == 1");
  check(s4.launches_saved_per_layer == 19u, "spec_len=4 saves 19 launches per GDP layer");
  check(s4.total_baseline_launches == 640u && s4.total_fused_launches == 32u && s4.total_launches_saved == 608u,
        "spec_len=4 reduces total GDP decode launches from 640 -> 32");

  const KernelLaunchStats sg = compute_gdp_gates_launch_stats();
  check(sg.baseline_launches_per_layer == 8u && sg.launches_per_layer == 1u,
        "gdp_gates_fused reduces 8 -> 1 launches per GDP layer");
  check(sg.total_baseline_launches == 256u && sg.total_fused_launches == 32u,
        "gdp_gates_fused reduces 256 -> 32 total launches across 32 GDP layers");
}

} // namespace

int main() {
  test_softplus_crossover_and_gates_fused();
  test_fused_decode_vs_fp64_reference();
  test_null_block_and_pad_slot_safety();
  test_mtp_snapshot_rollback_exact();
  test_launch_reduction_telemetry();

  if (g_failures == 0) {
    std::printf("[PASS] test_gdp_fused_gates_decode: %d/%d checks passed | max_abs(FP32 vs FP64) = %.8f\n",
                g_checks_run, g_checks_run, g_max_abs_fp32_vs_fp64);
    return 0;
  }
  std::fprintf(stderr, "[FAIL] test_gdp_fused_gates_decode: %d/%d checks failed | max_abs = %.8f\n",
               g_failures, g_checks_run, g_max_abs_fp32_vs_fp64);
  return 1;
}
