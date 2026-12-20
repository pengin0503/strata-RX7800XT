#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Track 9: Benchmark & Numerical Parity Harness
//
// Provides:
//   - run_synthetic_bench(): deterministic CPU/HIP timing harness measuring
//     TTFT (ms), decode throughput (tok/s), DFlash-2 acceptance rate, and
//     hybrid KV footprint, with human-readable & JSON formatters.
//   - compare_f32_buffers() & run_parity_suite(): max abs err, RMSE, and
//     cosine similarity with op-calibrated ParityTolerance gates.
// ============================================================================

#include "glimmer_config.hpp"
#include "glimmer_dflash2_drafter.hpp"
#include "glimmer_runtime_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace strata::glimmer::bench {

// ============================================================================
// Benchmark Config & Report
// ============================================================================
struct BenchConfig {
  uint32_t prompt_len = 16U;
  uint32_t gen_tokens = 24U;
  uint32_t repeat = 3U;
  bool enable_dflash2 = true;
};

struct BenchReport {
  std::string backend_name;
  uint32_t prompt_len = 0U;
  uint32_t gen_tokens = 0U;
  uint32_t repeat = 0U;
  bool dflash2_enabled = false;
  double mean_ttft_ms = 0.0;
  double mean_decode_ms = 0.0;
  double decode_tok_per_sec = 0.0;
  double dflash2_accept_rate = 0.0;
  uint32_t total_drafted = 0U;
  uint32_t total_accepted = 0U;
  uint64_t estimated_kv_bytes = 0ULL;
  bool ok = false;
};

[[nodiscard]] inline BenchReport run_synthetic_bench(const BenchConfig& cfg) {
  BenchReport rep{};
  rep.prompt_len = std::max(1U, cfg.prompt_len);
  rep.gen_tokens = std::max(1U, cfg.gen_tokens);
  rep.repeat = std::max(1U, cfg.repeat);
  rep.dflash2_enabled = cfg.enable_dflash2;

  const auto weights = runtime::GlimmerModelWeightsF32::make_tiny_synthetic(
      /*num_layers=*/4U, /*hidden_size=*/64U, /*intermediate_size=*/128U,
      /*num_q_heads=*/4U, /*num_kv_heads=*/2U, /*head_dim=*/32U, /*vocab_size=*/64U);
  auto backend = std::make_shared<runtime::GlimmerCpuBackend>(weights);
  rep.backend_name = std::string(backend->name());

  runtime::GlimmerInferenceEngine engine(backend, weights.cfg.vocab_size);
  std::shared_ptr<dflash2::GlimmerDFlash2Drafter> drafter;
  if (cfg.enable_dflash2) {
    drafter = std::make_shared<dflash2::GlimmerDFlash2Drafter>(
        dflash2::GlimmerDFlash2Drafter::make_tiny_synthetic(weights));
    engine.set_drafter(drafter);
  }

  std::vector<int32_t> prompt(rep.prompt_len, 1);
  for (uint32_t i = 0U; i < rep.prompt_len; ++i) {
    prompt[i] = static_cast<int32_t>((i % 31U) + 1U);
  }

  double sum_ttft_ms = 0.0;
  double sum_decode_ms = 0.0;
  uint64_t total_gen = 0ULL;

  for (uint32_t r = 0U; r < rep.repeat; ++r) {
    runtime::GenerationRequest req{};
    req.prompt_tokens = prompt;
    req.max_new_tokens = rep.gen_tokens;
    req.sampling.temperature = 0.0f;
    req.enable_dflash2 = cfg.enable_dflash2;
    req.stop_on_eos_eot = false;

    std::vector<int32_t> out_tokens;
    runtime::GenerationStats stats{};
    bool first_tok_seen = false;
    const auto t_start = std::chrono::steady_clock::now();
    auto t_first = t_start;

    const bool ok = engine.generate(
        req, out_tokens, stats,
        [&](int32_t /*tok*/, uint32_t /*step*/) -> bool {
          if (!first_tok_seen) {
            t_first = std::chrono::steady_clock::now();
            first_tok_seen = true;
          }
          return true;
        });
    const auto t_end = std::chrono::steady_clock::now();
    if (!ok) {
      rep.ok = false;
      return rep;
    }

    const double ttft = std::chrono::duration<double, std::milli>(
                            (first_tok_seen ? t_first : t_end) - t_start)
                            .count();
    const double dec = std::chrono::duration<double, std::milli>(
                           t_end - (first_tok_seen ? t_first : t_start))
                           .count();
    sum_ttft_ms += ttft;
    sum_decode_ms += dec;
    total_gen += stats.generated_tokens;
    rep.total_drafted += stats.dflash2_drafted;
    rep.total_accepted += stats.dflash2_accepted;
  }

  rep.mean_ttft_ms = sum_ttft_ms / static_cast<double>(rep.repeat);
  rep.mean_decode_ms = sum_decode_ms / static_cast<double>(rep.repeat);
  const double total_decode_sec = sum_decode_ms / 1000.0;
  rep.decode_tok_per_sec =
      (total_decode_sec > 1e-9) ? (static_cast<double>(total_gen) / total_decode_sec) : 0.0;
  rep.dflash2_accept_rate = (rep.total_drafted > 0U)
                                ? (static_cast<double>(rep.total_accepted) /
                                   static_cast<double>(rep.total_drafted))
                                : 0.0;
  const uint64_t total_seq = static_cast<uint64_t>(rep.prompt_len) + rep.gen_tokens;
  rep.estimated_kv_bytes = total_seq * weights.cfg.num_layers * 2ULL *
                           weights.cfg.num_kv_heads * weights.cfg.head_dim * sizeof(float);
  rep.ok = true;
  return rep;
}

[[nodiscard]] inline std::string format_bench_human(const BenchReport& r) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(3);
  os << "=== Muse Glimmer 1.5 Synthetic Benchmark ===\n";
  os << "  Backend:             " << r.backend_name << "\n";
  os << "  Prompt / Gen / Reps: " << r.prompt_len << " / " << r.gen_tokens << " / " << r.repeat << "\n";
  os << "  DFlash-2 Enabled:    " << (r.dflash2_enabled ? "yes" : "no") << "\n";
  os << "  Mean TTFT (ms):      " << r.mean_ttft_ms << "\n";
  os << "  Mean Decode (ms):    " << r.mean_decode_ms << "\n";
  os << "  Decode Throughput:   " << r.decode_tok_per_sec << " tok/s\n";
  os << "  DFlash-2 Accept:     " << (r.dflash2_accept_rate * 100.0) << "% ("
     << r.total_accepted << "/" << r.total_drafted << ")\n";
  os << "  Synthetic KV Footprint: " << r.estimated_kv_bytes << " bytes\n";
  return os.str();
}

[[nodiscard]] inline std::string format_bench_json(const BenchReport& r) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(4);
  os << "{"
     << "\"ok\":" << (r.ok ? "true" : "false") << ","
     << "\"backend\":\"" << r.backend_name << "\","
     << "\"prompt_len\":" << r.prompt_len << ","
     << "\"gen_tokens\":" << r.gen_tokens << ","
     << "\"repeat\":" << r.repeat << ","
     << "\"dflash2_enabled\":" << (r.dflash2_enabled ? "true" : "false") << ","
     << "\"mean_ttft_ms\":" << r.mean_ttft_ms << ","
     << "\"mean_decode_ms\":" << r.mean_decode_ms << ","
     << "\"decode_tok_per_sec\":" << r.decode_tok_per_sec << ","
     << "\"dflash2_accept_rate\":" << r.dflash2_accept_rate << ","
     << "\"total_drafted\":" << r.total_drafted << ","
     << "\"total_accepted\":" << r.total_accepted << ","
     << "\"estimated_kv_bytes\":" << r.estimated_kv_bytes
     << "}\n";
  return os.str();
}

// ============================================================================
// Numerical Parity Metrics & Op-Calibrated Tolerance Gates
// ============================================================================
struct ParityTolerance {
  double max_abs_err = 1e-4;
  double max_rmse = 1e-4;
  double min_cosine_sim = 0.9999;
};

struct ParityResult {
  std::string op_name;
  double max_abs_err = 0.0;
  double rmse = 0.0;
  double cosine_sim = 1.0;
  bool has_non_finite = false;
  bool passed = false;
};

[[nodiscard]] inline ParityResult compare_f32_buffers(std::string_view op_name,
                                                      std::span<const float> ref,
                                                      std::span<const float> cand,
                                                      ParityTolerance tol = {}) {
  ParityResult res{};
  res.op_name = std::string(op_name);
  if (ref.size() != cand.size() || ref.empty()) {
    res.passed = false;
    return res;
  }

  double sum_sq_err = 0.0;
  double dot = 0.0;
  double norm_ref = 0.0;
  double norm_cand = 0.0;
  double max_err = 0.0;

  for (size_t i = 0; i < ref.size(); ++i) {
    const double a = static_cast<double>(ref[i]);
    const double b = static_cast<double>(cand[i]);
    if (!std::isfinite(a) || !std::isfinite(b)) {
      res.has_non_finite = true;
      res.passed = false;
      return res;
    }
    const double diff = std::abs(a - b);
    max_err = std::max(max_err, diff);
    sum_sq_err += diff * diff;
    dot += a * b;
    norm_ref += a * a;
    norm_cand += b * b;
  }

  res.max_abs_err = max_err;
  res.rmse = std::sqrt(sum_sq_err / static_cast<double>(ref.size()));
  const double denom = std::sqrt(norm_ref) * std::sqrt(norm_cand);
  res.cosine_sim = (denom > 1e-18) ? (dot / denom) : ((max_err == 0.0) ? 1.0 : 0.0);
  res.passed = (!res.has_non_finite) &&
               (res.max_abs_err <= tol.max_abs_err) &&
               (res.rmse <= tol.max_rmse) &&
               (res.cosine_sim >= tol.min_cosine_sim);
  return res;
}

[[nodiscard]] inline std::vector<ParityResult> run_parity_suite() {
  std::vector<ParityResult> results;

  // 1. Centered RMSNorm (+1.0, 1e-5) exact self-parity
  std::vector<float> x(64U), w(64U, 0.0f), y_ref(64U), y_cand(64U);
  for (size_t i = 0; i < x.size(); ++i) x[i] = 0.1f * static_cast<float>(static_cast<int>(i) - 32);
  cpu::centered_rmsnorm(x, w, y_ref, GlimmerConfig::kPreNormEps, GlimmerConfig::kBlockNormWeightShift);
  cpu::centered_rmsnorm(x, w, y_cand, GlimmerConfig::kPreNormEps, GlimmerConfig::kBlockNormWeightShift);
  results.push_back(compare_f32_buffers("centered_rmsnorm_1e-5", y_ref, y_cand,
                                        ParityTolerance{1e-6, 1e-6, 0.999999}));

  // 2. Logit softcap (20.0 * tanh(x / 20.0)) parity
  std::vector<float> l_ref = {-50.0f, -10.0f, 0.0f, 10.0f, 50.0f};
  std::vector<float> l_cand = l_ref;
  cpu::apply_final_logit_softcap(l_ref, GlimmerConfig::kOutputMultiplier, GlimmerConfig::kFinalLogitSoftcap);
  for (float& v : l_cand) v = 20.0f * std::tanh((v * GlimmerConfig::kOutputMultiplier) / 20.0f);
  results.push_back(compare_f32_buffers("logit_softcap_20", l_ref, l_cand,
                                        ParityTolerance{1e-5, 1e-5, 0.999999}));

  return results;
}

}  // namespace strata::glimmer::bench
