#include "glimmer_global_sk16_w4_gfx1101.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace sk16 = strata::glimmer::df2_hip::global_sk16_w4;
namespace w3 = strata::glimmer::df2_hip::global_q8_w3;

namespace {

int g_failures = 0;

void expect_true(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_failures;
  }
}

void expect_eq_int(int got, int want, const char* label) {
  if (got != want) {
    std::fprintf(stderr, "FAIL: %s: got=%d want=%d\n", label, got, want);
    ++g_failures;
  }
}

void expect_eq_sz(std::size_t got, std::size_t want, const char* label) {
  if (got != want) {
    std::fprintf(stderr, "FAIL: %s: got=%zu want=%zu\n", label, got, want);
    ++g_failures;
  }
}

void test_env_flag_default_and_toggle() {
  unsetenv("STRATA_GLIMMER_GLOBAL_Q8_W4");
  expect_true(!sk16::is_global_q8_w4_enabled(), "env unset must default to false (0)");

  setenv("STRATA_GLIMMER_GLOBAL_Q8_W4", "", 1);
  expect_true(!sk16::is_global_q8_w4_enabled(), "env empty must default to false (0)");

  setenv("STRATA_GLIMMER_GLOBAL_Q8_W4", "0", 1);
  expect_true(!sk16::is_global_q8_w4_enabled(), "env=0 must be false");

  setenv("STRATA_GLIMMER_GLOBAL_Q8_W4", "1", 1);
  expect_true(sk16::is_global_q8_w4_enabled(), "env=1 must be true");

  unsetenv("STRATA_GLIMMER_GLOBAL_Q8_W4");
}

void test_workspace_sizing_constants() {
  expect_eq_int(sk16::kQ8SplitKMaxSplitsW4, 16, "kQ8SplitKMaxSplitsW4");
  expect_eq_int(sk16::kQ8SplitKLegacySplits, 4, "kQ8SplitKLegacySplits");
  expect_eq_int(sk16::kQ8SplitKRowsPerSplitW4, 16, "kQ8SplitKRowsPerSplitW4");
  expect_eq_int(sk16::kQ8SplitKRowStrideFloatsW4, 260, "kQ8SplitKRowStrideFloatsW4");

  expect_eq_sz(sk16::kQ8SplitKFloatsPerSplitW4, 4160ULL, "floats_per_split");
  expect_eq_sz(sk16::kQ8SplitKWsFloatsLegacy, 16640ULL, "legacy_ws_floats");
  expect_eq_sz(sk16::kQ8SplitKWsBytesLegacy, 66560ULL, "legacy_ws_bytes");
  expect_eq_sz(sk16::kQ8SplitKWsFloatsW4, 66560ULL, "w4_ws_floats");
  expect_eq_sz(sk16::kQ8SplitKWsBytesW4, 266240ULL, "w4_ws_bytes");

  expect_eq_sz(sk16::q8_splitk_ws_bytes_w4(4), 66560ULL, "q8_splitk_ws_bytes_w4(4)");
  expect_eq_sz(sk16::q8_splitk_ws_bytes_w4(8), 133120ULL, "q8_splitk_ws_bytes_w4(8)");
  expect_eq_sz(sk16::q8_splitk_ws_bytes_w4(16), 266240ULL, "q8_splitk_ws_bytes_w4(16)");

  // Parity with Part 17 Track 7 layout
  expect_eq_sz(sk16::kQ8SplitKWsFloatsLegacy, w3::q8_splitk_ws_floats(4), "parity_w3_s4_floats");
  expect_eq_sz(sk16::kQ8SplitKWsFloatsW4, w3::q8_splitk_ws_floats(16), "parity_w3_s16_floats");

  const sk16::Q8SplitKWorkspaceSpecW4 spec = sk16::get_w4_workspace_spec();
  expect_eq_int(spec.max_splits, 16, "spec.max_splits");
  expect_eq_sz(spec.floats_per_split, 4160ULL, "spec.floats_per_split");
  expect_eq_sz(spec.total_floats, 66560ULL, "spec.total_floats");
  expect_eq_sz(spec.total_bytes, 266240ULL, "spec.total_bytes");
  expect_eq_int(spec.scratch_bytes, 0, "spec.scratch_bytes");
  expect_eq_int(spec.lds_bytes, 0, "spec.lds_bytes");
  expect_eq_int(sk16::kQ8SplitKKvFp8W4, 0, "kQ8SplitKKvFp8W4");
}

void test_splitk_selection_matrix() {
  // Legacy 66,560 B (16,640 floats) clamps to SK=4
  const std::size_t legacy_ws = sk16::kQ8SplitKWsFloatsLegacy;
  expect_eq_int(sk16::select_global_q8_splitk_w4(1024, legacy_ws), 1, "legacy_1K");
  expect_eq_int(sk16::select_global_q8_splitk_w4(8192, legacy_ws), 4, "legacy_8K");
  expect_eq_int(sk16::select_global_q8_splitk_w4(32768, legacy_ws), 4, "legacy_32K_clamped");
  expect_eq_int(sk16::select_global_q8_splitk_w4(131072, legacy_ws), 4, "legacy_128K_clamped");
  expect_eq_int(sk16::select_global_q8_splitk_w4(262144, legacy_ws), 4, "legacy_256K_clamped");

  // W4 266,240 B (66,560 floats) unlocks SK=8 at >16K and SK=16 at >64K
  const std::size_t w4_ws = sk16::kQ8SplitKWsFloatsW4;
  expect_eq_int(sk16::select_global_q8_splitk_w4(1024, w4_ws), 1, "w4_1K");
  expect_eq_int(sk16::select_global_q8_splitk_w4(2048, w4_ws), 1, "w4_2K_edge");
  expect_eq_int(sk16::select_global_q8_splitk_w4(8192, w4_ws), 4, "w4_8K");
  expect_eq_int(sk16::select_global_q8_splitk_w4(16384, w4_ws), 4, "w4_16K_edge");
  expect_eq_int(sk16::select_global_q8_splitk_w4(32768, w4_ws), 8, "w4_32K");
  expect_eq_int(sk16::select_global_q8_splitk_w4(65536, w4_ws), 8, "w4_64K_edge");
  expect_eq_int(sk16::select_global_q8_splitk_w4(131072, w4_ws), 16, "w4_128K");
  expect_eq_int(sk16::select_global_q8_splitk_w4(262144, w4_ws), 16, "w4_256K");

  // Mid-tier 8-split workspace (33,280 floats) clamps SK=16 to 8
  const std::size_t ws8 = sk16::q8_splitk_ws_floats_w4(8);
  expect_eq_int(sk16::select_global_q8_splitk_w4(32768, ws8), 8, "ws8_32K");
  expect_eq_int(sk16::select_global_q8_splitk_w4(131072, ws8), 8, "ws8_128K_clamped");
  expect_eq_int(sk16::select_global_q8_splitk_w4(262144, ws8), 8, "ws8_256K_clamped");

  // Backward-safety: undersized or zero workspace falls back to SK=1
  expect_eq_int(sk16::select_global_q8_splitk_w4(262144, 0), 1, "ws0_256K");
  expect_eq_int(sk16::select_global_q8_splitk_w4(262144, legacy_ws - 1), 1, "ws_under_s4");
}

struct Fp64RefResult {
  std::vector<double> out;
  double lse = -std::numeric_limits<double>::infinity();
};

Fp64RefResult single_pass_fp64_ref(
    const std::vector<double>& logits,
    const std::vector<std::vector<double>>& values,
    int dim) {
  Fp64RefResult r;
  r.out.assign(static_cast<std::size_t>(dim), 0.0);
  if (logits.empty()) return r;

  double max_l = -std::numeric_limits<double>::infinity();
  for (double x : logits) {
    if (x > max_l) max_l = x;
  }
  double sum_e = 0.0;
  for (std::size_t i = 0; i < logits.size(); ++i) {
    const double e = std::exp(logits[i] - max_l);
    sum_e += e;
    for (int d = 0; d < dim; ++d) {
      r.out[static_cast<std::size_t>(d)] += e * values[i][static_cast<std::size_t>(d)];
    }
  }
  for (int d = 0; d < dim; ++d) {
    r.out[static_cast<std::size_t>(d)] /= sum_e;
  }
  r.lse = max_l + std::log(sum_e);
  return r;
}

void run_merge_parity_case(int splits, int total_tokens, int dim,
                           double logit_lo, double logit_hi,
                           uint32_t seed, bool use_exp2,
                           const char* case_name) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> ldist(logit_lo, logit_hi);
  std::uniform_real_distribution<double> vdist(-2.0, 2.0);

  std::vector<double> logits(static_cast<std::size_t>(total_tokens));
  std::vector<std::vector<double>> values(
      static_cast<std::size_t>(total_tokens),
      std::vector<double>(static_cast<std::size_t>(dim)));
  for (int t = 0; t < total_tokens; ++t) {
    logits[static_cast<std::size_t>(t)] = ldist(rng);
    for (int d = 0; d < dim; ++d) {
      values[static_cast<std::size_t>(t)][static_cast<std::size_t>(d)] = vdist(rng);
    }
  }

  const Fp64RefResult ref = single_pass_fp64_ref(logits, values, dim);

  // Build per-split partial online softmax states in FP32
  std::vector<float> part_m(static_cast<std::size_t>(splits), -std::numeric_limits<float>::infinity());
  std::vector<float> part_l(static_cast<std::size_t>(splits), 0.0f);
  std::vector<float> part_o(static_cast<std::size_t>(splits) * static_cast<std::size_t>(dim), 0.0f);

  const int chunk = (total_tokens + splits - 1) / splits;
  for (int s = 0; s < splits; ++s) {
    const int k_start = s * chunk;
    const int k_end = std::min(k_start + chunk, total_tokens);
    if (k_start >= k_end) continue;

    double m_max = -std::numeric_limits<double>::infinity();
    double l_sum = 0.0;
    std::vector<double> o(static_cast<std::size_t>(dim), 0.0);
    for (int t = k_start; t < k_end; ++t) {
      const double x = logits[static_cast<std::size_t>(t)];
      const double new_m = std::fmax(m_max, x);
      const double alpha = (std::isfinite(m_max)) ? std::exp(m_max - new_m) : 0.0;
      const double p = std::exp(x - new_m);
      l_sum = l_sum * alpha + p;
      for (int d = 0; d < dim; ++d) {
        o[static_cast<std::size_t>(d)] =
            o[static_cast<std::size_t>(d)] * alpha + p * values[static_cast<std::size_t>(t)][static_cast<std::size_t>(d)];
      }
      m_max = new_m;
    }
    part_m[static_cast<std::size_t>(s)] = static_cast<float>(m_max);
    part_l[static_cast<std::size_t>(s)] = static_cast<float>(l_sum);
    for (int d = 0; d < dim; ++d) {
      part_o[static_cast<std::size_t>(s) * static_cast<std::size_t>(dim) + static_cast<std::size_t>(d)] =
          static_cast<float>(o[static_cast<std::size_t>(d)]);
    }
  }

  std::vector<float> got_o(static_cast<std::size_t>(dim), 0.0f);
  float got_lse = 0.0f;
  sk16::merge_q8_splitk_lse_w4(
      part_m.data(), part_l.data(), part_o.data(),
      got_o.data(), &got_lse, splits, dim, 1ULL, static_cast<std::size_t>(dim), use_exp2);

  double max_abs_err = 0.0;
  for (int d = 0; d < dim; ++d) {
    const float y = got_o[static_cast<std::size_t>(d)];
    if (!std::isfinite(y)) {
      std::fprintf(stderr, "FAIL: %s produced non-finite output at d=%d\n", case_name, d);
      ++g_failures;
      return;
    }
    const double err = std::fabs(static_cast<double>(y) - ref.out[static_cast<std::size_t>(d)]);
    if (err > max_abs_err) max_abs_err = err;
  }

  const double lse_err = std::fabs(static_cast<double>(got_lse) - ref.lse);
  if (max_abs_err > 1e-4 || lse_err > 1e-3 || !std::isfinite(got_lse)) {
    std::fprintf(stderr,
                 "FAIL: %s (splits=%d use_exp2=%d) max_abs_err=%.3e lse_err=%.3e got_lse=%.6f ref_lse=%.6f\n",
                 case_name, splits, use_exp2 ? 1 : 0, max_abs_err, lse_err,
                 static_cast<double>(got_lse), ref.lse);
    ++g_failures;
  }
}

void test_merge_extreme_logits_and_edge_cases() {
  // Extreme logit ranges [-80, +80], plus all-negative [-80, -60] and all-positive [60, 80]
  for (bool use_exp2 : {false, true}) {
    run_merge_parity_case(4, 128, 128, -80.0, 80.0, 101u, use_exp2, "sk4_extreme_m80_p80");
    run_merge_parity_case(8, 257, 128, -80.0, 80.0, 202u, use_exp2, "sk8_extreme_m80_p80");
    run_merge_parity_case(16, 513, 128, -80.0, 80.0, 303u, use_exp2, "sk16_extreme_m80_p80");
    run_merge_parity_case(16, 200, 128, -80.0, -60.0, 404u, use_exp2, "sk16_all_neg_m80_m60");
    run_merge_parity_case(16, 200, 128, 60.0, 80.0, 505u, use_exp2, "sk16_all_pos_p60_p80");
    // Sparse splits (fewer tokens than splits -> empty splits present)
    run_merge_parity_case(16, 5, 128, -80.0, 80.0, 606u, use_exp2, "sk16_sparse_5tok");
  }

  // All-empty splits must yield zeros and -inf LSE cleanly without NaN
  {
    std::vector<float> m(16, -std::numeric_limits<float>::infinity());
    std::vector<float> l(16, 0.0f);
    std::vector<float> o(16 * 128, 123.0f);
    std::vector<float> out(128, 99.0f);
    float lse = 0.0f;
    sk16::merge_q8_splitk_lse_w4(m.data(), l.data(), o.data(), out.data(), &lse, 16, 128);
    expect_true(std::isinf(lse) && lse < 0.0f, "all_empty_lse_is_neg_inf");
    for (int d = 0; d < 128; ++d) {
      expect_true(out[static_cast<std::size_t>(d)] == 0.0f, "all_empty_out_zero");
    }
  }

  // Exact strided layout matching W3 ([splits, 32] / [splits, 32, 128])
  {
    constexpr int kS = 16;
    constexpr int kHeads = 32;
    constexpr int kDim = 128;
    constexpr int kQh = 17;
    std::vector<float> part_m(kS * kHeads, -std::numeric_limits<float>::infinity());
    std::vector<float> part_l(kS * kHeads, 0.0f);
    std::vector<float> part_o(kS * kHeads * kDim, 0.0f);

    // Put +80 peak in split 11 and -80 tail in split 3
    part_m[3 * kHeads + kQh] = -80.0f;
    part_l[3 * kHeads + kQh] = 1.0f;
    part_m[11 * kHeads + kQh] = 80.0f;
    part_l[11 * kHeads + kQh] = 2.0f;
    for (int d = 0; d < kDim; ++d) {
      part_o[(3 * kHeads + kQh) * kDim + d] = -5.0f;
      part_o[(11 * kHeads + kQh) * kDim + d] = 2.0f * 3.5f;
    }

    std::vector<float> out(kDim, 0.0f);
    float lse = 0.0f;
    sk16::merge_q8_splitk_lse_w4(
        part_m.data() + kQh,
        part_l.data() + kQh,
        part_o.data() + static_cast<std::size_t>(kQh) * kDim,
        out.data(), &lse, kS, kDim,
        static_cast<std::size_t>(kHeads),
        static_cast<std::size_t>(kHeads) * kDim,
        true);

    const double want_lse = 80.0 + std::log(2.0);
    expect_true(std::fabs(static_cast<double>(lse) - want_lse) < 1e-4, "strided_extreme_lse");
    for (int d = 0; d < kDim; ++d) {
      expect_true(std::fabs(out[static_cast<std::size_t>(d)] - 3.5f) < 1e-5f, "strided_extreme_val");
    }
  }
}

}  // namespace

int main() {
  test_env_flag_default_and_toggle();
  test_workspace_sizing_constants();
  test_splitk_selection_matrix();
  test_merge_extreme_logits_and_edge_cases();

  if (g_failures != 0) {
    std::fprintf(stderr, "FAILED with %d errors\n", g_failures);
    return 1;
  }
  std::printf("PASS: test_glimmer_global_sk16_w4 (env=0 default, ws=266,240B, SK in {1,4,8,16}, LSE [-80,+80] FP64 parity)\n");
  return 0;
}
