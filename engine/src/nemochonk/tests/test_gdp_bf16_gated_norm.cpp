// C++20 host verification test for:
//   - ggml-org/llama.cpp#34787: BF16 GDP decode fusions (gdp_conv_state_bf16_fused,
//     gdp_prologue_bf16_fused, and F32 rollback/replay guard)
//   - ggml-org/llama.cpp#34808: Bit-exact Wave32 RMS_NORM_GATE (SiLU & Sigmoid),
//     in-place strided CONT_UNARY_MUL, and strict alias-safety rules

#include "nemochonk_gdp_bf16_gated_norm_gfx1101.hip"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using namespace strata::nemochonk::hip;

int g_failures = 0;

void check(bool cond, const char* msg) {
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

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) {
    return 1.0e9f;
  }
  float m = 0.0f;
  for (size_t i = 0u; i < a.size(); ++i) {
    const float d = std::fabs(a[i] - b[i]);
    if (d > m) {
      m = d;
    }
  }
  return m;
}

// ---------------------------------------------------------------------------
// Test 1: BF16 RNE Conversion Edge Cases
// ---------------------------------------------------------------------------
void test_bf16_rne_conversion() {
  // Exact 1.0f -> 0x3f80
  check(f32_to_bf16_rne(1.0f) == 0x3f80u, "bf16(1.0f) == 0x3f80");
  check(bf16_to_f32(0x3f80u) == 1.0f, "f32(0x3f80) == 1.0f");

  // Exact tie to even: 0x3f808000 -> even LSB (0) rounds down to 0x3f80
  check(f32_to_bf16_rne(bits_u32_to_float(0x3f808000u)) == 0x3f80u,
        "bf16 RNE tie-to-even rounds down when LSB==0");
  // Exact tie to even: 0x3f818000 -> odd LSB (1) rounds up to 0x3f82
  check(f32_to_bf16_rne(bits_u32_to_float(0x3f818000u)) == 0x3f82u,
        "bf16 RNE tie-to-even rounds up when LSB==1");

  // NaN stays quiet NaN
  const bf16_t qnan = f32_to_bf16_rne(bits_u32_to_float(0x7f800001u));
  check((qnan & 0x7fffu) > 0x7f80u, "bf16 preserves NaN as quiet NaN");
}

// ---------------------------------------------------------------------------
// Test 2: #34787 gdp_conv_state_bf16_fused vs Unfused BF16 Ops + Rollback Guard
// ---------------------------------------------------------------------------
void test_gdp_conv_state_bf16_fused() {
  const uint32_t batch = 2u;
  const uint32_t channels = 64u;
  const size_t total = static_cast<size_t>(batch) * static_cast<size_t>(channels);

  std::vector<bf16_t> state_fused(total * kBf16ConvStateLen);
  std::vector<bf16_t> state_unfused(total * kBf16ConvStateLen);
  for (size_t i = 0u; i < state_fused.size(); ++i) {
    const bf16_t b = f32_to_bf16_rne(0.75f * det_val(100u + static_cast<uint32_t>(i)));
    state_fused[i] = b;
    state_unfused[i] = b;
  }

  std::vector<float> weight(static_cast<size_t>(channels) * kBf16ConvKernel);
  std::vector<float> bias(channels);
  for (size_t i = 0u; i < weight.size(); ++i) {
    weight[i] = 0.4f * det_val(2000u + static_cast<uint32_t>(i));
  }
  for (size_t c = 0u; c < channels; ++c) {
    bias[c] = 0.1f * det_val(3000u + static_cast<uint32_t>(c));
  }

  // Run 5 consecutive single-token decode steps (both with SiLU and without SiLU).
  for (uint32_t step = 0u; step < 5u; ++step) {
    const bool apply_silu = (step != 2u);
    const float* bias_ptr = (step == 3u) ? nullptr : bias.data();

    std::vector<float> x_in(total);
    for (size_t i = 0u; i < total; ++i) {
      x_in[i] = 1.25f * det_val(4000u + step * 500u + static_cast<uint32_t>(i));
    }

    std::vector<float> y_fused(total, 0.0f);
    const bool ok = gdp_conv_state_bf16_fused(
        x_in.data(),
        state_fused.data(),
        weight.data(),
        bias_ptr,
        y_fused.data(),
        batch,
        channels,
        apply_silu,
        /*rollback_replay_active=*/false,
        /*n_tokens=*/1u);
    check(ok, "gdp_conv_state_bf16_fused succeeds on single-token decode without rollback");

    // Unfused reference:
    //   1) cast x -> bf16
    //   2) concat(conv_state_bf16[3], x_bf16) -> window_bf16[4]
    //   3) store window_bf16[1..3] -> conv_state_bf16[3]
    //   4) SSM_CONV(bf16_to_f32(window_bf16), weight, bias)
    //   5) optional SiLU
    std::vector<bf16_t> window_bf16(total * kBf16ConvKernel);
    for (size_t idx = 0u; idx < total; ++idx) {
      const size_t sb = idx * kBf16ConvStateLen;
      const size_t wb = idx * kBf16ConvKernel;
      window_bf16[wb + 0u] = state_unfused[sb + 0u];
      window_bf16[wb + 1u] = state_unfused[sb + 1u];
      window_bf16[wb + 2u] = state_unfused[sb + 2u];
      window_bf16[wb + 3u] = f32_to_bf16_rne(x_in[idx]);

      state_unfused[sb + 0u] = window_bf16[wb + 1u];
      state_unfused[sb + 1u] = window_bf16[wb + 2u];
      state_unfused[sb + 2u] = window_bf16[wb + 3u];
    }

    std::vector<float> y_unfused(total, 0.0f);
    for (size_t idx = 0u; idx < total; ++idx) {
      const size_t c = idx % static_cast<size_t>(channels);
      const size_t wb = idx * kBf16ConvKernel;
      const size_t kb = c * kBf16ConvKernel;
      float acc = (bias_ptr != nullptr) ? bias_ptr[c] : 0.0f;
      for (size_t k = 0u; k < kBf16ConvKernel; ++k) {
        acc = std::fma(weight[kb + k], bf16_to_f32(window_bf16[wb + k]), acc);
      }
      y_unfused[idx] = apply_silu ? safe_silu_f32(acc) : acc;
    }

    check(state_fused == state_unfused, "gdp_conv_state_bf16_fused state matches unfused bit-exact");
    check(max_abs_diff(y_fused, y_unfused) == 0.0f,
          "gdp_conv_state_bf16_fused output matches unfused bit-exact (max_abs_diff == 0.0f)");
  }

  // Confirm F32 rollback/replay guard.
  check(select_gdp_conv_state_precision(/*rollback_replay_active=*/true, 1u) ==
            ConvStatePrecision::F32_RollbackSafe,
        "Rollback/replay must select F32_RollbackSafe");
  check(select_gdp_conv_state_precision(/*rollback_replay_active=*/false, 4u) ==
            ConvStatePrecision::F32_RollbackSafe,
        "Multi-token batch (n_tokens > 1) must select F32_RollbackSafe");
  check(select_gdp_conv_state_precision(/*rollback_replay_active=*/false, 1u) ==
            ConvStatePrecision::BF16_DecodeFused,
        "Single-token decode without rollback selects BF16_DecodeFused");

  const std::vector<bf16_t> state_snapshot = state_fused;
  std::vector<float> x_guard(total, 0.5f);
  std::vector<float> y_guard(total, -99.0f);
  const bool rejected_rollback = gdp_conv_state_bf16_fused(
      x_guard.data(),
      state_fused.data(),
      weight.data(),
      bias.data(),
      y_guard.data(),
      batch,
      channels,
      true,
      /*rollback_replay_active=*/true,
      /*n_tokens=*/1u);
  check(!rejected_rollback, "gdp_conv_state_bf16_fused rejects rollback_replay_active == true");
  check(state_fused == state_snapshot, "Rejected rollback call does not mutate BF16 conv state");

  // Verify F32 rollback path executes and retains full F32 state precision.
  std::vector<float> state_f32(total * kBf16ConvStateLen, 0.1234567f);
  std::vector<float> y_f32(total, 0.0f);
  const bool ok_f32 = gdp_conv_state_f32_rollback(
      x_guard.data(), state_f32.data(), weight.data(), bias.data(), y_f32.data(), batch, channels, true);
  check(ok_f32, "gdp_conv_state_f32_rollback succeeds");
  check(state_f32[0] == 0.1234567f, "F32 rollback path preserves unrounded F32 tap precision");
}

// ---------------------------------------------------------------------------
// Test 3: #34787 gdp_prologue_bf16_fused vs Unfused BF16 Ops
// ---------------------------------------------------------------------------
void test_gdp_prologue_bf16_fused() {
  const uint32_t batch = 2u;
  const uint32_t num_heads = strata::nemochonk::kGdpNumQkHeads; // 24
  const uint32_t qk_dim = strata::nemochonk::kGdpQkDim;         // 128
  const size_t total_heads = static_cast<size_t>(batch) * static_cast<size_t>(num_heads);
  const size_t total_qk = total_heads * static_cast<size_t>(qk_dim);

  std::vector<float> q_in(total_qk);
  std::vector<float> k_in(total_qk);
  std::vector<float> alpha_in(total_heads);
  std::vector<float> dt_bias(num_heads);
  std::vector<float> a_log(num_heads);
  std::vector<float> beta_raw(total_heads);

  for (size_t i = 0u; i < total_qk; ++i) {
    q_in[i] = 1.5f * det_val(10000u + static_cast<uint32_t>(i));
    k_in[i] = 1.5f * det_val(20000u + static_cast<uint32_t>(i));
  }
  for (size_t bh = 0u; bh < total_heads; ++bh) {
    alpha_in[bh] = 2.0f * det_val(30000u + static_cast<uint32_t>(bh));
    beta_raw[bh] = 3.0f * det_val(31000u + static_cast<uint32_t>(bh));
  }
  for (size_t h = 0u; h < num_heads; ++h) {
    dt_bias[h] = 0.5f * det_val(32000u + static_cast<uint32_t>(h));
    a_log[h] = 0.25f * det_val(33000u + static_cast<uint32_t>(h));
  }

  const float q_scale = 1.0f / std::sqrt(static_cast<float>(qk_dim));
  const float k_scale = 1.0f;
  const float eps = 1.0e-6f;
  const float decay_min = -20.0f;

  std::vector<bf16_t> q_fused(total_qk, 0u);
  std::vector<bf16_t> k_fused(total_qk, 0u);
  std::vector<float> gate_fused(total_heads, 0.0f);
  std::vector<float> beta_fused(total_heads, 0.0f);

  const bool ok = gdp_prologue_bf16_fused(
      q_in.data(),
      k_in.data(),
      alpha_in.data(),
      dt_bias.data(),
      a_log.data(),
      beta_raw.data(),
      q_fused.data(),
      k_fused.data(),
      gate_fused.data(),
      beta_fused.data(),
      batch,
      num_heads,
      qk_dim,
      q_scale,
      k_scale,
      eps,
      decay_min);
  check(ok, "gdp_prologue_bf16_fused succeeds");

  // Unfused reference (Wave32-order reduction + separate L2-norm, scale, BF16 cast, gate, beta).
  std::vector<bf16_t> q_unfused(total_qk, 0u);
  std::vector<bf16_t> k_unfused(total_qk, 0u);
  std::vector<float> gate_unfused(total_heads, 0.0f);
  std::vector<float> beta_unfused(total_heads, 0.0f);

  // Also compare against naive sequential sum unfused reference.
  std::vector<float> q_seq_f32(total_qk, 0.0f);
  std::vector<float> k_seq_f32(total_qk, 0.0f);
  std::vector<float> q_fused_f32(total_qk, 0.0f);
  std::vector<float> k_fused_f32(total_qk, 0.0f);

  for (size_t bh = 0u; bh < total_heads; ++bh) {
    const size_t base = bh * static_cast<size_t>(qk_dim);

    float q_lanes[kBf16Wave32Size];
    float k_lanes[kBf16Wave32Size];
    for (uint32_t lane = 0u; lane < kBf16Wave32Size; ++lane) {
      float qa = 0.0f;
      float ka = 0.0f;
      for (uint32_t i = lane; i < qk_dim; i += kBf16Wave32Size) {
        qa = std::fma(q_in[base + i], q_in[base + i], qa);
        ka = std::fma(k_in[base + i], k_in[base + i], ka);
      }
      q_lanes[lane] = qa;
      k_lanes[lane] = ka;
    }
    const float q_inv = 1.0f / std::sqrt(host_wave32_dpp_reduce_sum_f32(q_lanes) + eps);
    const float k_inv = 1.0f / std::sqrt(host_wave32_dpp_reduce_sum_f32(k_lanes) + eps);

    float q_seq_sq = 0.0f;
    float k_seq_sq = 0.0f;
    for (uint32_t i = 0u; i < qk_dim; ++i) {
      q_seq_sq += q_in[base + i] * q_in[base + i];
      k_seq_sq += k_in[base + i] * k_in[base + i];
    }
    const float q_inv_seq = 1.0f / std::sqrt(q_seq_sq + eps);
    const float k_inv_seq = 1.0f / std::sqrt(k_seq_sq + eps);

    for (uint32_t i = 0u; i < qk_dim; ++i) {
      q_unfused[base + i] = f32_to_bf16_rne((q_in[base + i] * q_inv) * q_scale);
      k_unfused[base + i] = f32_to_bf16_rne((k_in[base + i] * k_inv) * k_scale);

      q_seq_f32[base + i] = bf16_to_f32(f32_to_bf16_rne((q_in[base + i] * q_inv_seq) * q_scale));
      k_seq_f32[base + i] = bf16_to_f32(f32_to_bf16_rne((k_in[base + i] * k_inv_seq) * k_scale));
      q_fused_f32[base + i] = bf16_to_f32(q_fused[base + i]);
      k_fused_f32[base + i] = bf16_to_f32(k_fused[base + i]);
    }

    const size_t h = bh % static_cast<size_t>(num_heads);
    const float sp = safe_softplus_f32(alpha_in[bh] + dt_bias[h]);
    const float neg_a = -std::exp(a_log[h]);
    gate_unfused[bh] = std::fmax(std::fmin(sp * neg_a, 0.0f), decay_min);
    beta_unfused[bh] = safe_sigmoid_f32(beta_raw[bh]);
  }

  check(q_fused == q_unfused, "gdp_prologue_bf16_fused q_bf16 matches unfused bit-exact");
  check(k_fused == k_unfused, "gdp_prologue_bf16_fused k_bf16 matches unfused bit-exact");
  check(max_abs_diff(gate_fused, gate_unfused) == 0.0f,
        "gdp_prologue_bf16_fused gate matches unfused bit-exact");
  check(max_abs_diff(beta_fused, beta_unfused) == 0.0f,
        "gdp_prologue_bf16_fused beta matches unfused bit-exact");
  check(max_abs_diff(q_fused_f32, q_seq_f32) < 1.0e-3f,
        "gdp_prologue_bf16_fused q_bf16 matches sequential sum within BF16 precision");
  check(max_abs_diff(k_fused_f32, k_seq_f32) < 1.0e-2f,
        "gdp_prologue_bf16_fused k_bf16 matches sequential sum within BF16 precision");
}

// ---------------------------------------------------------------------------
// Test 4: #34808 rms_norm_gated_w32_fused (SiLU & Sigmoid) vs Unfused Ops
// ---------------------------------------------------------------------------
void test_rms_norm_gated_w32_fused() {
  const uint32_t dims[3] = {strata::nemochonk::kGdpVDim, strata::nemochonk::kGdpQkDim, 77u};
  const GateUnaryOp ops[2] = {GateUnaryOp::SiLU, GateUnaryOp::Sigmoid};
  const uint32_t num_rows = 11u;
  const float eps = 1.0e-6f;

  for (uint32_t dim : dims) {
    for (GateUnaryOp op : ops) {
      const size_t total = static_cast<size_t>(num_rows) * static_cast<size_t>(dim);
      std::vector<float> x(total);
      std::vector<float> w(dim);
      std::vector<float> gate(total);
      for (size_t i = 0u; i < total; ++i) {
        x[i] = 1.8f * det_val(40000u + dim * 17u + static_cast<uint32_t>(i));
        gate[i] = 2.4f * det_val(50000u + dim * 19u + static_cast<uint32_t>(i));
      }
      for (size_t i = 0u; i < dim; ++i) {
        w[i] = 0.5f + det_val(60000u + static_cast<uint32_t>(i));
      }

      std::vector<float> out_fused(total, 0.0f);
      const bool ok = rms_norm_gated_w32_fused(
          x.data(), w.data(), gate.data(), out_fused.data(), num_rows, dim, eps, op);
      check(ok, "rms_norm_gated_w32_fused succeeds");

      // Unfused Wave32-order reference (3 separate passes: RMS_NORM -> MUL(w) -> MUL(UNARY(gate)))
      std::vector<float> tmp_norm(total, 0.0f);
      std::vector<float> tmp_scaled(total, 0.0f);
      std::vector<float> out_unfused_w32(total, 0.0f);
      std::vector<float> out_unfused_seq(total, 0.0f);

      for (uint32_t r = 0u; r < num_rows; ++r) {
        const size_t base = static_cast<size_t>(r) * static_cast<size_t>(dim);
        float lanes[kBf16Wave32Size];
        for (uint32_t lane = 0u; lane < kBf16Wave32Size; ++lane) {
          float acc = 0.0f;
          for (uint32_t i = lane; i < dim; i += kBf16Wave32Size) {
            acc = std::fma(x[base + i], x[base + i], acc);
          }
          lanes[lane] = acc;
        }
        const float inv_rms_w32 =
            1.0f / std::sqrt(host_wave32_dpp_reduce_sum_f32(lanes) / static_cast<float>(dim) + eps);

        float seq_sq = 0.0f;
        for (uint32_t i = 0u; i < dim; ++i) {
          seq_sq += x[base + i] * x[base + i];
        }
        const float inv_rms_seq =
            1.0f / std::sqrt(seq_sq / static_cast<float>(dim) + eps);

        for (uint32_t i = 0u; i < dim; ++i) {
          tmp_norm[base + i] = x[base + i] * inv_rms_w32;
          tmp_scaled[base + i] = tmp_norm[base + i] * w[i];
          const float g = (op == GateUnaryOp::Sigmoid) ? safe_sigmoid_f32(gate[base + i])
                                                       : safe_silu_f32(gate[base + i]);
          out_unfused_w32[base + i] = tmp_scaled[base + i] * g;
          out_unfused_seq[base + i] = ((x[base + i] * inv_rms_seq) * w[i]) * g;
        }
      }

      check(max_abs_diff(out_fused, out_unfused_w32) == 0.0f,
            "rms_norm_gated_w32_fused matches Wave32 unfused bit-exact (max_abs_diff == 0.0f)");
      check(max_abs_diff(out_fused, out_unfused_seq) < 1.0e-6f,
            "rms_norm_gated_w32_fused matches sequential unfused (< 1e-6f)");

      // In-place exact-alias test (out == x): allowed by #34808 exact-alias rule.
      std::vector<float> x_inplace = x;
      const bool ok_inplace = rms_norm_gated_w32_fused(
          x_inplace.data(), w.data(), gate.data(), x_inplace.data(), num_rows, dim, eps, op);
      check(ok_inplace, "rms_norm_gated_w32_fused allows exact-alias in-place out == x");
      check(max_abs_diff(x_inplace, out_fused) == 0.0f,
            "rms_norm_gated_w32_fused in-place exact-alias is bit-exact");
    }
  }

  // Partial overlap rejection test on rms_norm_gated_w32_fused.
  std::vector<float> buf(256u, 1.0f);
  std::vector<float> gate_buf(128u, 0.5f);
  const bool rejected_partial = rms_norm_gated_w32_fused(
      buf.data(), nullptr, gate_buf.data(), buf.data() + 16u, 2u, 64u, eps, GateUnaryOp::SiLU);
  check(!rejected_partial, "rms_norm_gated_w32_fused rejects partially overlapping out & x_in");
}

// ---------------------------------------------------------------------------
// Test 5: #34808 cont_unary_mul_strided_w32 vs Unfused CONT -> UNARY -> MUL
// ---------------------------------------------------------------------------
void test_cont_unary_mul_strided_w32() {
  // Backing tensor has shape [32, 6, 4, 2] contiguous; we take a transposed & offset view
  // of shape [16, 4, 3, 2] where dim0 and dim1 are non-contiguous / transposed.
  const size_t backing_elems = 32u * 6u * 4u * 2u;
  std::vector<float> gate_backing(backing_elems);
  for (size_t i = 0u; i < backing_elems; ++i) {
    gate_backing[i] = 2.0f * det_val(70000u + static_cast<uint32_t>(i));
  }

  StridedView4D view{};
  view.ne[0] = 16u;
  view.ne[1] = 4u;
  view.ne[2] = 3u;
  view.ne[3] = 2u;
  // Non-contiguous strided layout (dim0 stride=2, dim1 stride=32, dim2 stride=192, dim3 stride=768)
  view.stride[0] = 2ull;
  view.stride[1] = 32ull;
  view.stride[2] = 192ull;
  view.stride[3] = 768ull;
  view.offset = 1ull;

  check(!is_contiguous_view_4d(view), "Test gate view is strictly non-contiguous");

  const size_t total = static_cast<size_t>(view.ne[0]) * view.ne[1] * view.ne[2] * view.ne[3];
  std::vector<float> mul_in(total);
  for (size_t i = 0u; i < total; ++i) {
    mul_in[i] = 1.5f * det_val(80000u + static_cast<uint32_t>(i));
  }

  const GateUnaryOp ops[2] = {GateUnaryOp::SiLU, GateUnaryOp::Sigmoid};
  for (GateUnaryOp op : ops) {
    std::vector<float> out_fused(total, 0.0f);
    const bool ok = cont_unary_mul_strided_w32(
        mul_in.data(),
        gate_backing.data(),
        gate_backing.size() * sizeof(float),
        view,
        out_fused.data(),
        op);
    check(ok, "cont_unary_mul_strided_w32 succeeds on disjoint strided view");

    // Unfused reference:
    //   1) CONT(view) -> contiguous temp buffer
    //   2) UNARY(temp)
    //   3) MUL(mul_in, unary_out)
    std::vector<float> cont_tmp(total, 0.0f);
    for (uint64_t i3 = 0ull; i3 < view.ne[3]; ++i3) {
      for (uint64_t i2 = 0ull; i2 < view.ne[2]; ++i2) {
        for (uint64_t i1 = 0ull; i1 < view.ne[1]; ++i1) {
          for (uint64_t i0 = 0ull; i0 < view.ne[0]; ++i0) {
            const uint64_t idx =
                i0 + view.ne[0] * (i1 + view.ne[1] * (i2 + view.ne[2] * i3));
            const uint64_t off = view.offset + i0 * view.stride[0] + i1 * view.stride[1] +
                                 i2 * view.stride[2] + i3 * view.stride[3];
            cont_tmp[idx] = gate_backing[off];
          }
        }
      }
    }

    std::vector<float> out_unfused(total, 0.0f);
    for (size_t i = 0u; i < total; ++i) {
      const float g = (op == GateUnaryOp::Sigmoid) ? safe_sigmoid_f32(cont_tmp[i])
                                                   : safe_silu_f32(cont_tmp[i]);
      out_unfused[i] = mul_in[i] * g;
    }

    check(max_abs_diff(out_fused, out_unfused) == 0.0f,
          "cont_unary_mul_strided_w32 matches unfused CONT->UNARY->MUL bit-exact");

    // In-place on mul_in (exact alias out == mul_in, disjoint from gate_backing) -> allowed!
    std::vector<float> mul_inplace = mul_in;
    const bool ok_inplace = cont_unary_mul_strided_w32(
        mul_inplace.data(),
        gate_backing.data(),
        gate_backing.size() * sizeof(float),
        view,
        mul_inplace.data(),
        op);
    check(ok_inplace, "cont_unary_mul_strided_w32 allows exact alias out == mul_in");
    check(max_abs_diff(mul_inplace, out_fused) == 0.0f,
          "cont_unary_mul_strided_w32 in-place mul_in is bit-exact");
  }

  // Alias hazard: out aliases non-contiguous gate_backing -> MUST reject!
  const bool rejected_strided_alias = cont_unary_mul_strided_w32(
      mul_in.data(),
      gate_backing.data(),
      gate_backing.size() * sizeof(float),
      view,
      gate_backing.data(),
      GateUnaryOp::SiLU);
  check(!rejected_strided_alias,
        "cont_unary_mul_strided_w32 rejects output overlapping non-contiguous gate view");
}

// ---------------------------------------------------------------------------
// Test 6: #34808 can_fuse_alias_safe Disjoint / Exact-Alias / Partial-Overlap
// ---------------------------------------------------------------------------
void test_can_fuse_alias_safe() {
  alignas(64) uint8_t arena[256] = {};

  // Disjoint (out before in, with gap)
  check(can_fuse_alias_safe(arena + 0, 64u, arena + 128, 64u),
        "Disjoint (out < in, gap) must be allowed");
  // Disjoint (out after in, with gap)
  check(can_fuse_alias_safe(arena + 128, 64u, arena + 0, 64u),
        "Disjoint (out > in, gap) must be allowed");
  // Adjacent non-overlapping (out_end == in_begin)
  check(can_fuse_alias_safe(arena + 0, 64u, arena + 64, 64u),
        "Adjacent non-overlapping (out_end == in_begin) must be allowed");
  // Adjacent non-overlapping (in_end == out_begin)
  check(can_fuse_alias_safe(arena + 64, 64u, arena + 0, 64u),
        "Adjacent non-overlapping (in_end == out_begin) must be allowed");

  // Exact alias (identical pointer and byte span) -> allowed
  check(can_fuse_alias_safe(arena + 32, 64u, arena + 32, 64u),
        "Exact alias (same base & same bytes) must be allowed");

  // Partial overlap: shifted right by 1 byte
  check(!can_fuse_alias_safe(arena + 32, 64u, arena + 33, 64u),
        "Partial overlap (shifted +1B) must be rejected");
  // Partial overlap: shifted left by 1 byte
  check(!can_fuse_alias_safe(arena + 33, 64u, arena + 32, 64u),
        "Partial overlap (shifted -1B) must be rejected");
  // Partial overlap: 1-byte tail overlap
  check(!can_fuse_alias_safe(arena + 0, 65u, arena + 64, 64u),
        "Partial overlap (1-byte boundary overlap) must be rejected");
  // Partial overlap: same start, different length (out shorter)
  check(!can_fuse_alias_safe(arena + 32, 32u, arena + 32, 64u),
        "Partial overlap (same start, out shorter) must be rejected");
  // Partial overlap: same start, different length (out longer)
  check(!can_fuse_alias_safe(arena + 32, 96u, arena + 32, 64u),
        "Partial overlap (same start, out longer) must be rejected");
  // Partial overlap: strict subset
  check(!can_fuse_alias_safe(arena + 48, 32u, arena + 32, 64u),
        "Partial overlap (out strictly inside in) must be rejected");
  // Partial overlap: strict superset
  check(!can_fuse_alias_safe(arena + 16, 128u, arena + 32, 64u),
        "Partial overlap (in strictly inside out) must be rejected");
  // Partial overlap: same end, different start
  check(!can_fuse_alias_safe(arena + 48, 48u, arena + 32, 64u),
        "Partial overlap (same end, different start) must be rejected");

  // Nullptr & zero-byte edge cases
  check(!can_fuse_alias_safe(nullptr, 64u, arena, 64u),
        "Null out_ptr with non-zero bytes must be rejected");
  check(!can_fuse_alias_safe(arena, 64u, nullptr, 64u),
        "Null in_ptr with non-zero bytes must be rejected");
  check(can_fuse_alias_safe(nullptr, 0u, arena, 64u),
        "Zero-byte out span cannot overlap");
}

// ---------------------------------------------------------------------------
// Test 7: Phase 10 RDNA3 v_rsq_f32 & Packed BF16/FP32 Gated RMSNorm vs FP64
// ---------------------------------------------------------------------------
void test_rdna3_rsq_and_packed_gated_scaling_vs_fp64() {
  // 1. rdna3_rsq_f32 accuracy sweep vs FP64 1.0 / sqrt(var) across [1e-4, 1e6].
  double max_rsq_abs_err = 0.0;
  double max_rsq_rel_err = 0.0;
  for (int e = -4; e <= 6; ++e) {
    const double base = std::pow(10.0, static_cast<double>(e));
    for (int k = 1; k <= 9; ++k) {
      const float var = static_cast<float>(base * static_cast<double>(k));
      const float got = rdna3_rsq_f32(var);
      const double ref = 1.0 / std::sqrt(static_cast<double>(var));
      const double abs_err = std::fabs(static_cast<double>(got) - ref);
      const double rel_err = abs_err / ref;
      if (abs_err > max_rsq_abs_err) {
        max_rsq_abs_err = abs_err;
      }
      if (rel_err > max_rsq_rel_err) {
        max_rsq_rel_err = rel_err;
      }
    }
  }
  check(max_rsq_abs_err < 1.0e-5, "rdna3_rsq_f32 max_abs vs FP64 < 1e-5f");
  check(max_rsq_rel_err < 1.0e-6, "rdna3_rsq_f32 max_rel vs FP64 < 1e-6f");

  // Non-positive and NaN/Inf guard checks on rdna3_rsq_f32.
  check(std::isfinite(rdna3_rsq_f32(0.0f)) && rdna3_rsq_f32(0.0f) > 0.0f,
        "rdna3_rsq_f32(0.0f) returns finite positive guard");
  check(std::isfinite(rdna3_rsq_f32(-3.0f)) && rdna3_rsq_f32(-3.0f) > 0.0f,
        "rdna3_rsq_f32(-3.0f) returns finite positive guard");
  check(std::isfinite(rdna3_rsq_f32(std::numeric_limits<float>::quiet_NaN())),
        "rdna3_rsq_f32(NaN) returns finite guard");
  check(std::isfinite(rdna3_rsq_f32(std::numeric_limits<float>::infinity())),
        "rdna3_rsq_f32(Inf) returns finite guard");

  // 2. Full gated RMSNorm (SiLU & Sigmoid) accuracy vs independent FP64 reference (< 1e-5f).
  const uint32_t num_rows = 8u;
  const uint32_t dim = strata::nemochonk::kGdpQkDim; // 128
  const float eps = 1.0e-6f;
  const size_t total = static_cast<size_t>(num_rows) * static_cast<size_t>(dim);

  std::vector<float> x(total);
  std::vector<float> w(dim);
  std::vector<float> gate(total);
  for (size_t i = 0u; i < total; ++i) {
    x[i] = 1.75f * det_val(90000u + static_cast<uint32_t>(i));
    gate[i] = 2.25f * det_val(95000u + static_cast<uint32_t>(i));
  }
  for (size_t i = 0u; i < dim; ++i) {
    w[i] = 0.75f + 0.5f * det_val(99000u + static_cast<uint32_t>(i));
  }

  const GateUnaryOp ops[2] = {GateUnaryOp::SiLU, GateUnaryOp::Sigmoid};
  for (GateUnaryOp op : ops) {
    std::vector<float> out_fused(total, 0.0f);
    check(rms_norm_gated_w32_fused(x.data(), w.data(), gate.data(), out_fused.data(), num_rows, dim, eps, op),
          "rms_norm_gated_w32_fused succeeds for FP64 accuracy check");

    double max_fp64_err = 0.0;
    for (uint32_t r = 0u; r < num_rows; ++r) {
      const size_t base = static_cast<size_t>(r) * static_cast<size_t>(dim);
      double sum_sq = 0.0;
      for (uint32_t i = 0u; i < dim; ++i) {
        const double vd = static_cast<double>(x[base + i]);
        sum_sq += vd * vd;
      }
      const double inv_rms_d = 1.0 / std::sqrt(sum_sq / static_cast<double>(dim) + static_cast<double>(eps));
      for (uint32_t i = 0u; i < dim; ++i) {
        const double gd = static_cast<double>(gate[base + i]);
        const double sig_d = 1.0 / (1.0 + std::exp(-gd));
        const double gate_d = (op == GateUnaryOp::Sigmoid) ? sig_d : (gd * sig_d);
        const double ref_d = static_cast<double>(x[base + i]) * inv_rms_d * static_cast<double>(w[i]) * gate_d;
        const double err = std::fabs(static_cast<double>(out_fused[base + i]) - ref_d);
        if (err > max_fp64_err) {
          max_fp64_err = err;
        }
      }
    }
    check(max_fp64_err < 1.0e-5,
          "rms_norm_gated_w32_fused matches FP64 reference < 1e-5f");
  }

  // 3. Packed BF16x2 / FP32x2 gated scaling helper bit-exactness check.
  const float inv_rms = rdna3_rsq_f32(1.25f);
  const PackedF32x2 p_f32 = packed_gated_norm_scale_f32x2(
      0.8f, -1.2f, inv_rms, 1.1f, 0.9f, 0.7f, -0.4f, GateUnaryOp::SiLU);
  const uint32_t p_bf16 = packed_gated_norm_scale_bf16x2(
      0.8f, -1.2f, inv_rms, 1.1f, 0.9f, 0.7f, -0.4f, GateUnaryOp::SiLU);
  const bf16_t lo_b16 = static_cast<bf16_t>(p_bf16 & 0xffffu);
  const bf16_t hi_b16 = static_cast<bf16_t>((p_bf16 >> 16u) & 0xffffu);
  check(lo_b16 == f32_to_bf16_rne(p_f32.lo), "packed_gated_norm_scale_bf16x2 low lane matches RNE");
  check(hi_b16 == f32_to_bf16_rne(p_f32.hi), "packed_gated_norm_scale_bf16x2 high lane matches RNE");
}

} // namespace

int main() {
  test_bf16_rne_conversion();
  test_gdp_conv_state_bf16_fused();
  test_gdp_prologue_bf16_fused();
  test_rms_norm_gated_w32_fused();
  test_cont_unary_mul_strided_w32();
  test_can_fuse_alias_safe();
  test_rdna3_rsq_and_packed_gated_scaling_vs_fp64();

  if (g_failures != 0) {
    std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("PASS: test_gdp_bf16_gated_norm (all #34787 & #34808 checks passed)\n");
  return 0;
}
