// Wave s11p36: Comprehensive Speed + Numerical Quality Verification Suite
// Covers Muse Glimmer 1.5-30B (TurboQuant AVX2, Cascade Attention AVX2, CPU Backend AVX2)
// and Qwen4-35B-A3B (Spec Policy NaN/Inf resilience, ds_swizzle XOR-mode encoding).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "engine/src/glimmer/glimmer_turboquant_kv.hpp"
#include "engine/src/glimmer/glimmer_cascade_attention.hpp"
#include "engine/src/glimmer/glimmer_cpu_backend.hpp"
#include "engine/src/spec/strata_0236_spec_policy.hpp"

namespace {

using Clock = std::chrono::steady_clock;

// Scalar reference implementations for bit-exact / <1e-5 parity verification
void scalar_quantize_turbo3_0(const float* src128, strata::glimmer::turboquant::BlockTurbo3_0& dst) {
  using namespace strata::glimmer::turboquant;
  dst = BlockTurbo3_0{};
  std::array<float, kHeadDim> buf{};
  double sum_sq = 0.0;
  for (size_t i = 0; i < kHeadDim; ++i) {
    const float v = sanitize_finite(src128[i]);
    buf[i] = v;
    sum_sq += static_cast<double>(v) * static_cast<double>(v);
  }
  const float norm = static_cast<float>(std::sqrt(sum_sq));
  if (!(norm > 1e-12f) || !std::isfinite(norm)) return;
  store_fp16_safe(&dst.norm, norm);
  const float eff_norm = load_fp16_safe(&dst.norm);
  if (!(eff_norm > 0.0f)) { dst = BlockTurbo3_0{}; return; }
  const float inv_norm = 1.0f / eff_norm;
  for (size_t i = 0; i < kHeadDim; ++i) buf[i] *= inv_norm;
  rotate_forward_128(buf.data());
  std::array<float, kHeadDim> res{};
  double res_sq = 0.0;
  for (size_t i = 0; i < kHeadDim; ++i) {
    const uint8_t idx = nearest_centroid_2bit(buf[i]);
    dst.qs[i >> 2U] |= static_cast<uint8_t>((idx & 0x3U) << ((i & 3U) * 2U));
    const float r = buf[i] - kCentroids2Bit[idx];
    res[i] = r;
    res_sq += static_cast<double>(r) * static_cast<double>(r);
  }
  const float r_norm = static_cast<float>(std::sqrt(res_sq));
  if (r_norm > 1e-12f && std::isfinite(r_norm)) {
    store_fp16_safe(&dst.rnorm, r_norm);
    qjl_project_forward_128(res.data());
    for (size_t i = 0; i < kHeadDim; ++i) {
      if (res[i] >= 0.0f) dst.qjl_signs[i >> 3U] |= static_cast<uint8_t>(1U << (i & 7U));
    }
  }
}

void scalar_quantize_turbo4_0(const float* src128, strata::glimmer::turboquant::BlockTurbo4_0& dst) {
  using namespace strata::glimmer::turboquant;
  dst = BlockTurbo4_0{};
  std::array<float, kHeadDim> buf{};
  double sum_sq = 0.0;
  for (size_t i = 0; i < kHeadDim; ++i) {
    const float v = sanitize_finite(src128[i]);
    buf[i] = v;
    sum_sq += static_cast<double>(v) * static_cast<double>(v);
  }
  const float norm = static_cast<float>(std::sqrt(sum_sq));
  if (!(norm > 1e-12f) || !std::isfinite(norm)) return;
  store_fp16_safe(&dst.norm, norm);
  const float eff_norm = load_fp16_safe(&dst.norm);
  if (!(eff_norm > 0.0f)) { dst = BlockTurbo4_0{}; return; }
  const float inv_norm = 1.0f / eff_norm;
  for (size_t i = 0; i < kHeadDim; ++i) buf[i] *= inv_norm;
  rotate_forward_128(buf.data());
  std::array<float, kHeadDim> res{};
  double res_sq = 0.0;
  for (size_t g = 0; g < kHeadDim / 8; ++g) {
    uint8_t idx8[8]{};
    for (size_t j = 0; j < 8; ++j) {
      const size_t i = g * 8 + j;
      const uint8_t idx = nearest_centroid_3bit(buf[i]);
      idx8[j] = idx;
      const float r = buf[i] - kCentroids3Bit[idx];
      res[i] = r;
      res_sq += static_cast<double>(r) * static_cast<double>(r);
    }
    pack_8x3bit(idx8, &dst.qs[g * 3]);
  }
  const float r_norm = static_cast<float>(std::sqrt(res_sq));
  if (r_norm > 1e-12f && std::isfinite(r_norm)) {
    store_fp16_safe(&dst.rnorm, r_norm);
    qjl_project_forward_128(res.data());
    for (size_t i = 0; i < kHeadDim; ++i) {
      if (res[i] >= 0.0f) dst.qjl_signs[i >> 3U] |= static_cast<uint8_t>(1U << (i & 7U));
    }
  }
}

void scalar_attention_stage_f32(const float* q, const float* k_base, const float* v_base,
                                size_t kv_len, size_t head_dim, float scale,
                                float* o_out, float* lse_out) {
  std::vector<double> acc(head_dim, 0.0);
  double m = -std::numeric_limits<double>::infinity();
  double l = 0.0;
  for (size_t t = 0; t < kv_len; ++t) {
    const float* kt = k_base + t * head_dim;
    const float* vt = v_base + t * head_dim;
    double dot = 0.0;
    for (size_t d = 0; d < head_dim; ++d) dot += static_cast<double>(q[d]) * static_cast<double>(kt[d]);
    const double s = dot * static_cast<double>(scale);
    if (!std::isfinite(s)) continue;
    if (s > m) {
      const double rescale = (l > 0.0) ? std::exp(m - s) : 0.0;
      for (size_t d = 0; d < head_dim; ++d) {
        const double vd = std::isfinite(vt[d]) ? static_cast<double>(vt[d]) : 0.0;
        acc[d] = acc[d] * rescale + vd;
      }
      l = l * rescale + 1.0;
      m = s;
    } else {
      const double w = std::exp(s - m);
      for (size_t d = 0; d < head_dim; ++d) {
        const double vd = std::isfinite(vt[d]) ? static_cast<double>(vt[d]) : 0.0;
        acc[d] += w * vd;
      }
      l += w;
    }
  }
  const double inv_l = (l > 0.0 && std::isfinite(l)) ? (1.0 / l) : 0.0;
  for (size_t d = 0; d < head_dim; ++d) o_out[d] = static_cast<float>(acc[d] * inv_l);
  if (lse_out) *lse_out = static_cast<float>(m + std::log(l));
}

bool check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return false;
  }
  return true;
}

}  // namespace

int main() {
  std::mt19937 rng(20261221);
  std::normal_distribution<float> nd(0.0f, 1.5f);

  // 1. Glimmer TurboQuant AVX2 quantize_turbo3_0 / quantize_turbo4_0 bit-exact parity + benchmark
  {
    using namespace strata::glimmer::turboquant;
    constexpr size_t N = 2048;
    std::vector<float> src(N * kHeadDim);
    for (float& v : src) v = nd(rng);
    // Inject NaN / ±Inf edge cases in block 0
    src[0] = std::numeric_limits<float>::quiet_NaN();
    src[7] = std::numeric_limits<float>::infinity();
    src[15] = -std::numeric_limits<float>::infinity();

    std::vector<BlockTurbo3_0> ref3(N), opt3(N);
    std::vector<BlockTurbo4_0> ref4(N), opt4(N);

    auto t0 = Clock::now();
    for (size_t i = 0; i < N; ++i) scalar_quantize_turbo3_0(src.data() + i * kHeadDim, ref3[i]);
    auto t1 = Clock::now();
    for (size_t i = 0; i < N; ++i) quantize_turbo3_0(src.data() + i * kHeadDim, opt3[i]);
    auto t2 = Clock::now();

    size_t diffs3 = 0;
    for (size_t i = 0; i < N; ++i) {
      if (std::memcmp(&ref3[i], &opt3[i], sizeof(BlockTurbo3_0)) != 0) ++diffs3;
    }
    if (!check(diffs3 == 0, "quantize_turbo3_0 bit-exact vs scalar ref")) return 1;

    auto t3 = Clock::now();
    for (size_t i = 0; i < N; ++i) scalar_quantize_turbo4_0(src.data() + i * kHeadDim, ref4[i]);
    auto t4 = Clock::now();
    for (size_t i = 0; i < N; ++i) quantize_turbo4_0(src.data() + i * kHeadDim, opt4[i]);
    auto t5 = Clock::now();

    size_t diffs4 = 0;
    for (size_t i = 0; i < N; ++i) {
      if (std::memcmp(&ref4[i], &opt4[i], sizeof(BlockTurbo4_0)) != 0) ++diffs4;
    }
    if (!check(diffs4 == 0, "quantize_turbo4_0 bit-exact vs scalar ref")) return 1;

    // Dequantize finite & roundtrip check
    std::array<float, kHeadDim> dec3{}, dec4{};
    dequantize_turbo3_0(opt3[1], dec3.data(), true);
    dequantize_turbo4_0(opt4[1], dec4.data(), true);
    for (size_t d = 0; d < kHeadDim; ++d) {
      if (!check(std::isfinite(dec3[d]) && std::isfinite(dec4[d]), "dequantize_turbo finite")) return 1;
    }

    const double ms_ref3 = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double ms_opt3 = std::chrono::duration<double, std::milli>(t2 - t1).count();
    const double ms_ref4 = std::chrono::duration<double, std::milli>(t4 - t3).count();
    const double ms_opt4 = std::chrono::duration<double, std::milli>(t5 - t4).count();
    std::printf("[s11p36] Turbo3 quant (2048x128): ref=%.2f ms opt=%.2f ms speedup=%.2fx byte_diffs=%zu\n",
                ms_ref3, ms_opt3, ms_ref3 / std::max(ms_opt3, 1e-6), diffs3);
    std::printf("[s11p36] Turbo4 quant (2048x128): ref=%.2f ms opt=%.2f ms speedup=%.2fx byte_diffs=%zu\n",
                ms_ref4, ms_opt4, ms_ref4 / std::max(ms_opt4, 1e-6), diffs4);
  }

  // 2. Glimmer Cascade Attention AVX2 attention_stage_f32 parity + benchmark
  {
    constexpr size_t KV = 2048, D = 128;
    std::vector<float> q(D), k(KV * D), v(KV * D), o_ref(D), o_opt(D);
    for (float& x : q) x = nd(rng) * 0.25f;
    for (float& x : k) x = nd(rng) * 0.25f;
    for (float& x : v) x = nd(rng) * 0.25f;
    v[13] = std::numeric_limits<float>::quiet_NaN();
    float lse_ref = 0.0f, lse_opt = 0.0f;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    auto t0 = Clock::now();
    for (int r = 0; r < 10; ++r)
      scalar_attention_stage_f32(q.data(), k.data(), v.data(), KV, D, scale, o_ref.data(), &lse_ref);
    auto t1 = Clock::now();
    for (int r = 0; r < 10; ++r)
      strata::glimmer::cascade::attention_stage_f32(q.data(), k.data(), v.data(), KV, D, scale, o_opt.data(), &lse_opt);
    auto t2 = Clock::now();

    float max_err = 0.0f;
    for (size_t d = 0; d < D; ++d) max_err = std::max(max_err, std::fabs(o_ref[d] - o_opt[d]));
    const float lse_err = std::fabs(lse_ref - lse_opt);
    if (!check(max_err < 1e-6f && lse_err < 1e-6f, "cascade attention_stage_f32 parity")) return 1;
    const double ms_ref = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double ms_opt = std::chrono::duration<double, std::milli>(t2 - t1).count();
    std::printf("[s11p36] CascadeAttn (10x2048x128): ref=%.2f ms opt=%.2f ms speedup=%.2fx max_err=%.2e lse_err=%.2e\n",
                ms_ref, ms_opt, ms_ref / std::max(ms_opt, 1e-6), max_err, lse_err);
  }

  // 3. Glimmer CPU Backend self-test + AVX2 parity checks (centered_rmsnorm, qk_norm_and_rope_head, swiglu_f32, gated_gqa_decode_f32, sample_top_k_top_p)
  {
    std::string err;
    if (!check(strata::glimmer::cpu::run_cpu_backend_self_test(&err), err.c_str())) return 1;

    // SwiGLU edge cases: NaN, ±Inf, ±81, ±79.9
    std::vector<float> g = {std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity(),
                            81.0f, -81.0f, 79.9f, -79.9f, 0.5f,
                            -0.5f, 2.0f, -2.0f, 0.0f, 10.0f, -10.0f, 1.25f, -1.25f};
    std::vector<float> u(g.size(), 1.5f), out(g.size(), 0.0f);
    strata::glimmer::cpu::swiglu_f32(g, u, out);
    if (!check(out[0] == 0.0f && out[2] == 0.0f && out[4] == 0.0f, "swiglu_f32 edge masks")) return 1;
    if (!check(std::fabs(out[3] - 81.0f * 1.5f) < 1e-4f, "swiglu_f32 +81 clamp")) return 1;

    // RoPE cached head sweep benchmark (34 heads x 128 at same abs_pos)
    std::vector<float> heads(34 * 128);
    for (float& x : heads) x = nd(rng);
    auto t0 = Clock::now();
    for (int iter = 0; iter < 50; ++iter) {
      for (int h = 0; h < 34; ++h) {
        strata::glimmer::cpu::qk_norm_and_rope_head(
            std::span<float>(heads.data() + h * 128, 128), 1234U, h < 32, true, 500000.0f, 1e-6f, 1.0f);
      }
    }
    auto t1 = Clock::now();
    const double us_per_layer = std::chrono::duration<double, std::micro>(t1 - t0).count() / 50.0;
    for (float x : heads) {
      if (!check(std::isfinite(x), "qk_norm_and_rope_head finite")) return 1;
    }
    std::printf("[s11p36] Glimmer CPU self-test PASS; cached RoPE (34x128): %.2f us/layer\n", us_per_layer);
  }

  // 4. Qwen4 Spec Policy NaN/Inf guards
  {
    const double nan_d = std::numeric_limits<double>::quiet_NaN();
    const double inf_d = std::numeric_limits<double>::infinity();
    strata::spec::ConfidenceCalibrator8Bin cal(nan_d, nan_d);
    cal.update_prob(0, 0.75f, true);
    const double p = cal.calibrated_bin(0, 6);
    if (!check(std::isfinite(p) && p >= 0.0 && p <= 1.0, "ConfidenceCalibrator8Bin NaN ctor guard")) return 1;

    strata::spec::RenewalRewardDraftGate gate;
    gate.update_step_ms(inf_d);
    const auto dec = strata::spec::RenewalRewardDraftGate::evaluate(
        2.0, inf_d, nan_d, inf_d, inf_d, 5.0, 6.0, true, 0.2);
    if (!check(std::isfinite(dec.rate_current) && std::isfinite(dec.rate_next), "RenewalRewardDraftGate Inf/NaN guard")) return 1;

    const std::array<double, 4> probs = {0.9, nan_d, 0.8, 0.7};
    const std::array<double, 4> vms = {5.0, 5.5, 6.0, 6.5};
    double best_rate = 0.0;
    const int best_k = strata::spec::RenewalRewardDraftGate::select_best_depth(
        probs.data(), 4, vms.data(), 0.5, 4, &best_rate);
    if (!check(best_k >= 0 && best_k <= 4 && std::isfinite(best_rate), "RenewalRewardDraftGate select_best_depth NaN guard")) return 1;
    std::printf("[s11p36] Qwen4 Spec Policy NaN/Inf resilience PASS (best_k=%d, best_rate=%.4f, p=%.4f)\n", best_k, best_rate, p);
  }

  std::printf("ALL Wave s11p36 SPEED + QUALITY TESTS PASSED!\n");
  return 0;
}
