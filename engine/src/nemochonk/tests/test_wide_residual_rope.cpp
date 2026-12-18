// Standalone C++20 host verification test for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)
// RDNA 3 (gfx1101) Fused 3-Stream Wide-Residual + RMSNorm (dim=3072) & 1M-Safe NeoX RoPE.
//
// Compile & run:
//   g++ -std=c++20 -O2 -UNDEBUG -Wall -Wextra -Wconversion -Werror -Iengine/src/nemochonk engine/src/nemochonk/tests/test_wide_residual_rope.cpp -o /tmp/test_wide_residual_rope && /tmp/test_wide_residual_rope

#include "hip/nemochonk_wide_residual_rope_gfx1101.hip"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using strata::nemochonk::kDim;
using strata::nemochonk::kDsaHeadDim;
using strata::nemochonk::kDsaNumHeads;
using strata::nemochonk::kGdpNumQkHeads;
using strata::nemochonk::kGdpQkDim;
using strata::nemochonk::kMaxPositionEmbeddings;
using strata::nemochonk::kNumDsaLayers;
using strata::nemochonk::kNumGdpLayers;
using strata::nemochonk::kRopeTheta;
using strata::nemochonk::kWideResidualRetentionInit;
using strata::nemochonk::kWideResiduals;

constexpr uint32_t kWave32 = 32u;
constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kWavesPerBlock = kBlockThreads / kWave32; // 8
constexpr float kDefaultRmsEps = 1.0e-5f;

int g_failures = 0;

void check(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
  }
}

inline float sanitize_f32(float x) {
  return std::isfinite(x) ? x : 0.0f;
}

// Bit-accurate Wave32 butterfly __shfl_xor sum reduction (offsets 16, 8, 4, 2, 1).
std::array<float, kWave32> simulate_wave32_shfl_xor_sum(std::array<float, kWave32> lanes) {
  for (uint32_t offset = 16u; offset > 0u; offset >>= 1) {
    std::array<float, kWave32> next{};
    for (uint32_t lane = 0u; lane < kWave32; ++lane) {
      next[lane] = lanes[lane] + lanes[lane ^ offset];
    }
    lanes = next;
  }
  return lanes;
}

// Bit-accurate host simulation of nemochonk_wide_residual_mix_rmsnorm_f32_gfx1101.
void host_sim_wide_residual_mix_rmsnorm_f32(
    float* streams,               // [3, num_tokens, dim]
    const float* branch_delta,    // [num_tokens, dim] or nullptr
    const float* mix_matrix,      // [3, 3] or nullptr
    const float* inject_weights,  // [3] or nullptr
    const float* readout_weights, // [3] or nullptr
    const float* rms_weight,      // [dim] or nullptr
    float* norm_out,              // [num_tokens, dim]
    uint32_t num_tokens,
    uint32_t dim,
    float retention_init = kWideResidualRetentionInit,
    float eps = kDefaultRmsEps) {
  if (!streams || !norm_out || num_tokens == 0u || dim == 0u) {
    return;
  }

  const float ret = (std::isfinite(retention_init) && retention_init >= 0.0f && retention_init <= 1.0f)
                        ? retention_init
                        : kWideResidualRetentionInit;
  const float off_diag = (1.0f - ret) * 0.5f;

  float m00 = ret,      m01 = off_diag, m02 = off_diag;
  float m10 = off_diag, m11 = ret,      m12 = off_diag;
  float m20 = off_diag, m21 = off_diag, m22 = ret;
  if (mix_matrix != nullptr) {
    m00 = sanitize_f32(mix_matrix[0]);
    m01 = sanitize_f32(mix_matrix[1]);
    m02 = sanitize_f32(mix_matrix[2]);
    m10 = sanitize_f32(mix_matrix[3]);
    m11 = sanitize_f32(mix_matrix[4]);
    m12 = sanitize_f32(mix_matrix[5]);
    m20 = sanitize_f32(mix_matrix[6]);
    m21 = sanitize_f32(mix_matrix[7]);
    m22 = sanitize_f32(mix_matrix[8]);
  }

  const float inj0 = (inject_weights != nullptr) ? sanitize_f32(inject_weights[0]) : 1.0f;
  const float inj1 = (inject_weights != nullptr) ? sanitize_f32(inject_weights[1]) : 0.0f;
  const float inj2 = (inject_weights != nullptr) ? sanitize_f32(inject_weights[2]) : 0.0f;

  const float ro0 = (readout_weights != nullptr) ? sanitize_f32(readout_weights[0]) : 1.0f;
  const float ro1 = (readout_weights != nullptr) ? sanitize_f32(readout_weights[1]) : 0.0f;
  const float ro2 = (readout_weights != nullptr) ? sanitize_f32(readout_weights[2]) : 0.0f;

  const uint64_t token_stride = static_cast<uint64_t>(num_tokens) * static_cast<uint64_t>(dim);

  for (uint32_t tok = 0u; tok < num_tokens; ++tok) {
    const uint64_t tok_base = static_cast<uint64_t>(tok) * static_cast<uint64_t>(dim);
    float* s0_ptr = streams + tok_base;
    float* s1_ptr = streams + token_stride + tok_base;
    float* s2_ptr = streams + 2ULL * token_stride + tok_base;
    const float* delta_ptr = (branch_delta != nullptr) ? (branch_delta + tok_base) : nullptr;
    float* out_ptr = norm_out + tok_base;

    std::vector<float> readout_buf(dim, 0.0f);
    std::array<float, kBlockThreads> thread_sum_sq{};

    for (uint32_t tid = 0u; tid < kBlockThreads; ++tid) {
      float local_sum_sq = 0.0f;
      for (uint32_t col = tid; col < dim; col += kBlockThreads) {
        const float x0 = sanitize_f32(s0_ptr[col]);
        const float x1 = sanitize_f32(s1_ptr[col]);
        const float x2 = sanitize_f32(s2_ptr[col]);
        const float d = (delta_ptr != nullptr) ? sanitize_f32(delta_ptr[col]) : 0.0f;

        const float n0 = sanitize_f32(std::fmaf(m02, x2, std::fmaf(m01, x1, std::fmaf(m00, x0, inj0 * d))));
        const float n1 = sanitize_f32(std::fmaf(m12, x2, std::fmaf(m11, x1, std::fmaf(m10, x0, inj1 * d))));
        const float n2 = sanitize_f32(std::fmaf(m22, x2, std::fmaf(m21, x1, std::fmaf(m20, x0, inj2 * d))));

        s0_ptr[col] = n0;
        s1_ptr[col] = n1;
        s2_ptr[col] = n2;

        const float y = sanitize_f32(std::fmaf(ro2, n2, std::fmaf(ro1, n1, ro0 * n0)));
        readout_buf[col] = y;
        local_sum_sq = std::fmaf(y, y, local_sum_sq);
      }
      thread_sum_sq[tid] = local_sum_sq;
    }

    // 8 Wave32 intra-wave butterfly reductions
    std::array<float, kWavesPerBlock> smem_wave_sums{};
    for (uint32_t w = 0u; w < kWavesPerBlock; ++w) {
      std::array<float, kWave32> lanes{};
      for (uint32_t lane = 0u; lane < kWave32; ++lane) {
        lanes[lane] = thread_sum_sq[w * kWave32 + lane];
      }
      const auto reduced = simulate_wave32_shfl_xor_sum(lanes);
      smem_wave_sums[w] = reduced[0];
    }

    // Wave 0 final reduction across 8 waves (offsets 4, 2, 1)
    std::array<float, kWave32> final_lanes{};
    for (uint32_t lane = 0u; lane < kWavesPerBlock; ++lane) {
      final_lanes[lane] = smem_wave_sums[lane];
    }
    for (uint32_t offset = 4u; offset > 0u; offset >>= 1) {
      std::array<float, kWave32> next{};
      for (uint32_t lane = 0u; lane < kWave32; ++lane) {
        next[lane] = final_lanes[lane] + final_lanes[lane ^ offset];
      }
      final_lanes = next;
    }

    const float safe_eps = (std::isfinite(eps) && eps > 0.0f) ? eps : kDefaultRmsEps;
    const float mean_sq = sanitize_f32(final_lanes[0]) / static_cast<float>(dim);
    const float inv_rms = strata::nemochonk::hip_gfx1101::rdna3_rsq_f32(std::fmax(mean_sq, 0.0f) + safe_eps);

    for (uint32_t col = 0u; col < dim; ++col) {
      const float w = (rms_weight != nullptr) ? sanitize_f32(rms_weight[col]) : 1.0f;
      out_ptr[col] = sanitize_f32(readout_buf[col] * inv_rms * w);
    }
  }
}

// High-precision FP64 RMSNorm oracle for accuracy verification (<1e-5).
void fp64_rmsnorm_oracle(const float* x,
                         const float* rms_weight,
                         std::vector<double>& out,
                         uint32_t dim,
                         double eps) {
  out.resize(dim);
  double sum_sq = 0.0;
  for (uint32_t i = 0u; i < dim; ++i) {
    const double v = static_cast<double>(sanitize_f32(x[i]));
    sum_sq += v * v;
  }
  const double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(dim) + eps);
  for (uint32_t i = 0u; i < dim; ++i) {
    const double w = (rms_weight != nullptr) ? static_cast<double>(sanitize_f32(rms_weight[i])) : 1.0;
    out[i] = static_cast<double>(sanitize_f32(x[i])) * inv_rms * w;
  }
}

// Bit-accurate host simulation of nemochonk_rope_neox_1m_gfx1101.
void host_sim_rope_neox_1m(
    float* x,
    const uint32_t* positions,
    uint32_t num_tokens,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t base_pos = 0u,
    float theta = kRopeTheta) {
  if (!x || num_tokens == 0u || num_heads == 0u || head_dim == 0u || (head_dim & 1u) != 0u) {
    return;
  }
  const uint32_t half_dim = head_dim >> 1;
  const double theta_d =
      (std::isfinite(theta) && theta > 1.0f) ? static_cast<double>(theta) : static_cast<double>(kRopeTheta);

  for (uint32_t tok = 0u; tok < num_tokens; ++tok) {
    const uint32_t raw_pos = (positions != nullptr) ? positions[tok] : (base_pos + tok);
    const uint32_t clamped_pos =
        (raw_pos <= kMaxPositionEmbeddings) ? raw_pos : kMaxPositionEmbeddings;

    for (uint32_t h = 0u; h < num_heads; ++h) {
      const uint64_t head_offset =
          (static_cast<uint64_t>(tok) * static_cast<uint64_t>(num_heads) +
           static_cast<uint64_t>(h)) *
          static_cast<uint64_t>(head_dim);

      for (uint32_t pair_idx = 0u; pair_idx < half_dim; ++pair_idx) {
        const double exp_arg = static_cast<double>(2u * pair_idx) / static_cast<double>(head_dim);
        const double inv_freq = 1.0 / std::pow(theta_d, exp_arg);
        const double angle_d = static_cast<double>(clamped_pos) * inv_freq;
        const float frac_turns =
            strata::nemochonk::hip_gfx1101::rdna3_angle_f64_to_frac_turns(angle_d);
        float s = 0.0f;
        float c = 1.0f;
        strata::nemochonk::hip_gfx1101::rdna3_sincos_turns_f32(frac_turns, s, c);

        const float a = sanitize_f32(x[head_offset + pair_idx]);
        const float b = sanitize_f32(x[head_offset + pair_idx + half_dim]);

        x[head_offset + pair_idx] = sanitize_f32(std::fmaf(a, c, -b * s));
        x[head_offset + pair_idx + half_dim] = sanitize_f32(std::fmaf(a, s, b * c));
      }
    }
  }
}

double compute_l2_norm(const float* v, uint32_t n) {
  double acc = 0.0;
  for (uint32_t i = 0u; i < n; ++i) {
    const double d = static_cast<double>(v[i]);
    acc += d * d;
  }
  return std::sqrt(acc);
}

void test_architecture_constants() {
  check(kWideResiduals == 3u, "kWideResiduals == 3");
  check(std::fabs(kWideResidualRetentionInit - 0.999f) < 1e-7f, "kWideResidualRetentionInit == 0.999f");
  check(kDim == 3072u, "kDim == 3072");
  check(std::fabs(kRopeTheta - 10000.0f) < 1e-6f, "kRopeTheta == 10000.0f");
  check(kMaxPositionEmbeddings == 1048576u, "kMaxPositionEmbeddings == 1,048,576");
  check(kDsaHeadDim == 256u && kNumDsaLayers == 8u, "DSA head_dim=256, 8 layers");
  check(kGdpQkDim == 128u && kNumGdpLayers == 32u, "GDP head_dim=128, 32 layers");
}

void test_wide_residual_conservation_and_stability() {
  std::mt19937 rng(20261218u);
  std::uniform_real_distribution<float> dist(-2.5f, 2.5f);

  const uint32_t num_tokens = 2u;
  std::vector<float> streams(kWideResiduals * num_tokens * kDim, 0.0f);
  for (float& v : streams) {
    v = dist(rng);
  }

  // Record initial per-column 3-stream sums (conserved under doubly-stochastic default matrix when delta=0).
  const uint64_t stride = static_cast<uint64_t>(num_tokens) * static_cast<uint64_t>(kDim);
  std::vector<double> init_col_sum(stride, 0.0);
  for (uint64_t i = 0u; i < stride; ++i) {
    init_col_sum[i] = static_cast<double>(streams[i]) +
                      static_cast<double>(streams[stride + i]) +
                      static_cast<double>(streams[2ULL * stride + i]);
  }

  std::vector<float> norm_out(stride, 0.0f);

  // Run 72 sublayers with zero branch delta: doubly-stochastic 0.999 retention must conserve sum
  // and remain strictly bounded (no blow-up or collapse).
  for (uint32_t step = 0u; step < 72u; ++step) {
    host_sim_wide_residual_mix_rmsnorm_f32(
        streams.data(),
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        norm_out.data(),
        num_tokens,
        kDim,
        kWideResidualRetentionInit,
        kDefaultRmsEps);
  }

  double max_sum_drift = 0.0;
  double max_abs_stream = 0.0;
  for (uint64_t i = 0u; i < stride; ++i) {
    const double s0 = static_cast<double>(streams[i]);
    const double s1 = static_cast<double>(streams[stride + i]);
    const double s2 = static_cast<double>(streams[2ULL * stride + i]);
    check(std::isfinite(s0) && std::isfinite(s1) && std::isfinite(s2),
          "Wide-Residual stream value must remain finite after 72 steps");
    max_sum_drift = std::max(max_sum_drift, std::fabs((s0 + s1 + s2) - init_col_sum[i]));
    max_abs_stream = std::max({max_abs_stream, std::fabs(s0), std::fabs(s1), std::fabs(s2)});
  }

  check(max_sum_drift < 1.0e-4,
        "3-stream doubly-stochastic Wide-Residual conserves stream sum across 72 sublayers (drift=" +
            std::to_string(max_sum_drift) + ")");
  check(max_abs_stream <= 2.5001,
        "3-stream Wide-Residual remains contraction-bounded (max_abs=" +
            std::to_string(max_abs_stream) + ")");
}

void test_wide_residual_learned_mix_and_rmsnorm_accuracy() {
  std::mt19937 rng(424242u);
  std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
  std::uniform_real_distribution<float> w_dist(0.5f, 1.5f);

  const uint32_t num_tokens = 3u;
  const uint64_t stride = static_cast<uint64_t>(num_tokens) * static_cast<uint64_t>(kDim);
  std::vector<float> streams(kWideResiduals * stride);
  std::vector<float> delta(stride);
  std::vector<float> rms_weight(kDim);
  for (float& v : streams) v = dist(rng);
  for (float& v : delta) v = dist(rng) * 0.25f;
  for (float& v : rms_weight) v = w_dist(rng);

  // Learned mixing weights, injection weights, and readout weights
  const std::array<float, 9> mix_matrix = {
      0.995f, 0.003f, 0.002f,
      0.004f, 0.992f, 0.004f,
      0.001f, 0.005f, 0.994f,
  };
  const std::array<float, 3> inject_weights = {1.0f, 0.15f, -0.05f};
  const std::array<float, 3> readout_weights = {0.70f, 0.20f, 0.10f};

  std::vector<float> norm_out(stride, 0.0f);
  host_sim_wide_residual_mix_rmsnorm_f32(
      streams.data(),
      delta.data(),
      mix_matrix.data(),
      inject_weights.data(),
      readout_weights.data(),
      rms_weight.data(),
      norm_out.data(),
      num_tokens,
      kDim,
      kWideResidualRetentionInit,
      kDefaultRmsEps);

  // Compare against independent FP64 RMSNorm oracle on the updated streams' weighted readout.
  double max_err = 0.0;
  for (uint32_t tok = 0u; tok < num_tokens; ++tok) {
    const uint64_t base = static_cast<uint64_t>(tok) * static_cast<uint64_t>(kDim);
    std::vector<float> readout(kDim, 0.0f);
    for (uint32_t col = 0u; col < kDim; ++col) {
      const float n0 = streams[base + col];
      const float n1 = streams[stride + base + col];
      const float n2 = streams[2ULL * stride + base + col];
      readout[col] = readout_weights[0] * n0 + readout_weights[1] * n1 + readout_weights[2] * n2;
    }
    std::vector<double> expected;
    fp64_rmsnorm_oracle(readout.data(), rms_weight.data(), expected, kDim, static_cast<double>(kDefaultRmsEps));

    for (uint32_t col = 0u; col < kDim; ++col) {
      const double got = static_cast<double>(norm_out[base + col]);
      check(std::isfinite(got), "RMSNorm output must be finite");
      max_err = std::max(max_err, std::fabs(got - expected[col]));
    }
  }

  check(max_err < 1.0e-5,
        "Fused Wide-Residual + Wave32 RMSNorm matches FP64 oracle < 1e-5 (max_err=" +
            std::to_string(max_err) + ")");

  // NaN / Inf sanitization guard test
  std::vector<float> bad_streams(kWideResiduals * kDim, 1.0f);
  std::vector<float> bad_delta(kDim, 0.0f);
  bad_streams[0] = std::numeric_limits<float>::quiet_NaN();
  bad_streams[kDim + 17] = std::numeric_limits<float>::infinity();
  bad_delta[31] = -std::numeric_limits<float>::infinity();
  std::vector<float> safe_out(kDim, 0.0f);
  host_sim_wide_residual_mix_rmsnorm_f32(
      bad_streams.data(),
      bad_delta.data(),
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      safe_out.data(),
      1u,
      kDim,
      kWideResidualRetentionInit,
      kDefaultRmsEps);
  for (uint32_t col = 0u; col < kDim; ++col) {
    check(std::isfinite(safe_out[col]), "RMSNorm output must sanitize NaN/Inf inputs");
  }
}

void test_rope_1m_stability_and_norm_preservation(uint32_t num_heads,
                                                  uint32_t head_dim,
                                                  const std::string& label) {
  std::mt19937 rng(head_dim * 1337u + num_heads);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  const std::array<uint32_t, 4> test_positions = {0u, 32768u, 131072u, 1048575u};
  const uint32_t num_tokens = static_cast<uint32_t>(test_positions.size());
  const uint64_t elems_per_tok = static_cast<uint64_t>(num_heads) * static_cast<uint64_t>(head_dim);

  std::vector<float> base_vec(elems_per_tok);
  for (float& v : base_vec) {
    v = dist(rng);
  }

  std::vector<float> x(static_cast<uint64_t>(num_tokens) * elems_per_tok);
  for (uint32_t t = 0u; t < num_tokens; ++t) {
    std::copy(base_vec.begin(), base_vec.end(), x.begin() + static_cast<std::ptrdiff_t>(t * elems_per_tok));
  }

  host_sim_rope_neox_1m(
      x.data(),
      test_positions.data(),
      num_tokens,
      num_heads,
      head_dim,
      0u,
      kRopeTheta);

  // 1. pos=0 must be exact identity.
  double max_id_err = 0.0;
  for (uint64_t i = 0u; i < elems_per_tok; ++i) {
    max_id_err = std::max(max_id_err, std::fabs(static_cast<double>(x[i]) - static_cast<double>(base_vec[i])));
  }
  check(max_id_err < 1.0e-7, label + " RoPE at pos=0 is identity (err=" + std::to_string(max_id_err) + ")");

  // 2. Norm preservation & orthogonality across all positions up to pos=1,048,575.
  double max_rel_norm_err = 0.0;
  for (uint32_t t = 0u; t < num_tokens; ++t) {
    for (uint32_t h = 0u; h < num_heads; ++h) {
      const float* orig_h = base_vec.data() + static_cast<uint64_t>(h) * head_dim;
      const float* rot_h = x.data() + (static_cast<uint64_t>(t) * num_heads + h) * head_dim;
      for (uint32_t d = 0u; d < head_dim; ++d) {
        check(std::isfinite(rot_h[d]), label + " RoPE output finite at pos=" + std::to_string(test_positions[t]));
      }
      const double norm_before = compute_l2_norm(orig_h, head_dim);
      const double norm_after = compute_l2_norm(rot_h, head_dim);
      const double rel_err = std::fabs(norm_after - norm_before) / std::max(norm_before, 1e-12);
      max_rel_norm_err = std::max(max_rel_norm_err, rel_err);
    }
  }
  check(max_rel_norm_err < 1.0e-5,
        label + " RoPE preserves L2 norm up to pos=1,048,575 (max_rel_err=" +
            std::to_string(max_rel_norm_err) + ")");

  // 3. Relative-position invariance check at 1M scale:
  //    <R(pos_a) q, R(pos_b) k> == <R(0) q, R(pos_b - pos_a) k> for pos_a = 1,048,500, pos_b = 1,048,575 (delta = 75).
  const uint32_t pos_a = 1048500u;
  const uint32_t pos_b = 1048575u;
  const uint32_t delta_pos = pos_b - pos_a;

  std::vector<float> q_hi(head_dim), k_hi(head_dim);
  std::vector<float> q_lo(head_dim), k_lo(head_dim);
  for (uint32_t d = 0u; d < head_dim; ++d) {
    q_hi[d] = q_lo[d] = dist(rng);
    k_hi[d] = k_lo[d] = dist(rng);
  }

  host_sim_rope_neox_1m(q_hi.data(), nullptr, 1u, 1u, head_dim, pos_a, kRopeTheta);
  host_sim_rope_neox_1m(k_hi.data(), nullptr, 1u, 1u, head_dim, pos_b, kRopeTheta);
  host_sim_rope_neox_1m(k_lo.data(), nullptr, 1u, 1u, head_dim, delta_pos, kRopeTheta);

  double dot_hi = 0.0;
  double dot_lo = 0.0;
  for (uint32_t d = 0u; d < head_dim; ++d) {
    dot_hi += static_cast<double>(q_hi[d]) * static_cast<double>(k_hi[d]);
    dot_lo += static_cast<double>(q_lo[d]) * static_cast<double>(k_lo[d]);
  }
  const double rel_dot_err = std::fabs(dot_hi - dot_lo) / std::max(std::fabs(dot_lo), 1.0);
  check(rel_dot_err < 1.0e-5,
        label + " RoPE relative-position dot invariance at 1M (pos=1048500 vs 1048575, err=" +
            std::to_string(rel_dot_err) + ")");
}

void test_rdna3_turns_sincos_and_rsq_vs_fp64() {
  using strata::nemochonk::hip_gfx1101::kRdna3InvTwoPiF32;
  using strata::nemochonk::hip_gfx1101::kRdna3TwoPiF64;
  using strata::nemochonk::hip_gfx1101::rdna3_angle_f32_to_turns;
  using strata::nemochonk::hip_gfx1101::rdna3_angle_f64_to_frac_turns;
  using strata::nemochonk::hip_gfx1101::rdna3_rsq_f32;
  using strata::nemochonk::hip_gfx1101::rdna3_sincos_rad_f32;
  using strata::nemochonk::hip_gfx1101::rdna3_sincos_turns_f32;

  // 1. Verify exact turns normalization constant (1 / (2*pi)) vs FP64.
  const double expected_inv_2pi = 1.0 / kRdna3TwoPiF64;
  check(std::fabs(static_cast<double>(kRdna3InvTwoPiF32) - expected_inv_2pi) < 1.0e-7,
        "kRdna3InvTwoPiF32 matches 1/(2*pi)");

  // 2. Sweep FP32 radian angles across [-32*pi, +32*pi] using turns-normalized sin/cos vs FP64.
  double max_sin_err = 0.0;
  double max_cos_err = 0.0;
  for (int i = -1024; i <= 1024; ++i) {
    const float angle = static_cast<float>(i) * 0.0981747704f; // steps of pi/32
    float s = 0.0f;
    float c = 0.0f;
    rdna3_sincos_rad_f32(angle, s, c);

    const double ref_s = std::sin(static_cast<double>(angle));
    const double ref_c = std::cos(static_cast<double>(angle));
    max_sin_err = std::max(max_sin_err, std::fabs(static_cast<double>(s) - ref_s));
    max_cos_err = std::max(max_cos_err, std::fabs(static_cast<double>(c) - ref_c));
  }
  check(max_sin_err < 1.0e-5,
        "RDNA3 turns-normalized sin matches FP64 < 1e-5 (max_abs=" +
            std::to_string(max_sin_err) + ")");
  check(max_cos_err < 1.0e-5,
        "RDNA3 turns-normalized cos matches FP64 < 1e-5 (max_abs=" +
            std::to_string(max_cos_err) + ")");

  // Verify cardinal turn points: turns = 0.0, 0.25, 0.5, 0.75, 1.0.
  {
    float s = 0.0f, c = 0.0f;
    rdna3_sincos_turns_f32(0.25f, s, c);
    check(std::fabs(s - 1.0f) < 1.0e-6f && std::fabs(c) < 1.0e-6f,
          "rdna3_sincos_turns_f32(0.25) == (1, 0)");
    rdna3_sincos_turns_f32(0.5f, s, c);
    check(std::fabs(s) < 1.0e-6f && std::fabs(c + 1.0f) < 1.0e-6f,
          "rdna3_sincos_turns_f32(0.5) == (0, -1)");
    check(std::fabs(rdna3_angle_f32_to_turns(static_cast<float>(kRdna3TwoPiF64)) - 1.0f) < 1.0e-6f,
          "rdna3_angle_f32_to_turns(2*pi) == 1.0f");
  }

  // 3. Sweep 1M-context RoPE FP64->frac_turns sin/cos accuracy across DSA(256) frequencies vs FP64.
  double max_1m_sin_err = 0.0;
  double max_1m_cos_err = 0.0;
  const std::array<uint32_t, 5> positions = {0u, 1u, 65535u, 524288u, 1048576u};
  for (uint32_t pos : positions) {
    for (uint32_t pair_idx = 0u; pair_idx < (kDsaHeadDim >> 1); ++pair_idx) {
      const double exp_arg = static_cast<double>(2u * pair_idx) / static_cast<double>(kDsaHeadDim);
      const double inv_freq = 1.0 / std::pow(static_cast<double>(kRopeTheta), exp_arg);
      const double angle_d = static_cast<double>(pos) * inv_freq;
      const float frac_turns = rdna3_angle_f64_to_frac_turns(angle_d);
      check(frac_turns >= 0.0f && frac_turns <= 1.0f, "frac_turns in [0, 1]");

      float s = 0.0f;
      float c = 0.0f;
      rdna3_sincos_turns_f32(frac_turns, s, c);
      max_1m_sin_err = std::max(max_1m_sin_err, std::fabs(static_cast<double>(s) - std::sin(angle_d)));
      max_1m_cos_err = std::max(max_1m_cos_err, std::fabs(static_cast<double>(c) - std::cos(angle_d)));
    }
  }
  check(max_1m_sin_err < 1.0e-5,
        "1M-context frac-turns sin matches FP64 < 1e-5 (max_abs=" +
            std::to_string(max_1m_sin_err) + ")");
  check(max_1m_cos_err < 1.0e-5,
        "1M-context frac-turns cos matches FP64 < 1e-5 (max_abs=" +
            std::to_string(max_1m_cos_err) + ")");

  // 4. Verify rdna3_rsq_f32 numerical accuracy vs FP64 across [1e-4, 1e6] and guard non-positive/NaN.
  double max_rsq_abs_err = 0.0;
  double max_rsq_rel_err = 0.0;
  for (int e = -4; e <= 6; ++e) {
    const double base = std::pow(10.0, static_cast<double>(e));
    for (int k = 1; k <= 9; ++k) {
      const float x = static_cast<float>(base * static_cast<double>(k));
      const float got = rdna3_rsq_f32(x);
      const double ref = 1.0 / std::sqrt(static_cast<double>(x));
      const double abs_err = std::fabs(static_cast<double>(got) - ref);
      const double rel_err = abs_err / ref;
      max_rsq_abs_err = std::max(max_rsq_abs_err, abs_err);
      max_rsq_rel_err = std::max(max_rsq_rel_err, rel_err);
    }
  }
  check(max_rsq_abs_err < 1.0e-5,
        "rdna3_rsq_f32 matches FP64 < 1e-5 abs (max_abs=" +
            std::to_string(max_rsq_abs_err) + ")");
  check(max_rsq_rel_err < 1.0e-6,
        "rdna3_rsq_f32 matches FP64 < 1e-6 rel (max_rel=" +
            std::to_string(max_rsq_rel_err) + ")");

  // Guard non-positive / NaN / Inf inputs to rdna3_rsq_f32 and rdna3_sincos_rad_f32.
  check(std::isfinite(rdna3_rsq_f32(0.0f)) && rdna3_rsq_f32(0.0f) > 0.0f,
        "rdna3_rsq_f32(0.0f) returns finite positive guard");
  check(std::isfinite(rdna3_rsq_f32(-5.0f)) && rdna3_rsq_f32(-5.0f) > 0.0f,
        "rdna3_rsq_f32(-5.0f) returns finite positive guard");
  check(std::isfinite(rdna3_rsq_f32(std::numeric_limits<float>::quiet_NaN())),
        "rdna3_rsq_f32(NaN) returns finite guard");
  {
    float s = -1.0f, c = -1.0f;
    rdna3_sincos_rad_f32(std::numeric_limits<float>::quiet_NaN(), s, c);
    check(std::isfinite(s) && std::isfinite(c) && std::fabs(s) < 1e-6f && std::fabs(c - 1.0f) < 1e-6f,
          "rdna3_sincos_rad_f32(NaN) sanitizes to (0, 1)");
  }
}

} // namespace

int main() {
  test_architecture_constants();
  test_rdna3_turns_sincos_and_rsq_vs_fp64();
  test_wide_residual_conservation_and_stability();
  test_wide_residual_learned_mix_and_rmsnorm_accuracy();
  test_rope_1m_stability_and_norm_preservation(kDsaNumHeads, kDsaHeadDim, "DSA(head_dim=256)");
  test_rope_1m_stability_and_norm_preservation(kGdpNumQkHeads, kGdpQkDim, "GDP(head_dim=128)");

  if (g_failures > 0) {
    std::cerr << "FAILED with " << g_failures << " error(s).\n";
    return EXIT_FAILURE;
  }
  std::cout << "[PASS] test_wide_residual_rope: all Wide-Residual + RMSNorm + 1M RoPE checks passed.\n";
  return EXIT_SUCCESS;
}
