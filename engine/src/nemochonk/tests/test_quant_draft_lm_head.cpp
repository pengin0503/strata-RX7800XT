// C++20 host verification suite for NemoChonk-Nano-95B-A7B Quantized Draft LM Head
// (Port of vllm-project/vllm#75378: Allow draft_lm_head_quantization with an fp32 target head):
//   1. vllm#75378 compatibility policy: allow_quantized_draft_with_fp32_target succeeds for all
//      DraftLmHeadQuantMode values (None_FP32, FP8_PerChannel, MXFP4_Block32, Q4_0_Block32)
//      with FP32 target head and explicit FP32 draft logits cache upcast.
//   2. Packing + dequant-dot projection accuracy vs FP32 reference for FP8_PerChannel,
//      MXFP4_Block32 (E2M1 + E8M0), Q4_0_Block32, and FR-Spec shortlist subsets.
//   3. Lossless speculative rejection sampling (Delta-KLD == 0.0): exact analytical marginal
//      identity + Monte Carlo empirical convergence + greedy exact-target match even under
//      quantized/perturbed draft probabilities.
//   4. RX 7800 XT VRAM & bandwidth reduction assertions for 262,144 x 3,072 lm_head
//      (3,072 MiB FP32 vs 768 MiB FP8 payload vs 408 MiB MXFP4 vs 432 MiB Q4_0) and
//      +8% to +15% modeled decode speedup.

#include "nemochonk_quant_draft_lm_head.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

using strata::nemochonk::DraftFp32LogitsCache;
using strata::nemochonk::DraftLmHeadCompatResult;
using strata::nemochonk::DraftLmHeadMemoryMetrics;
using strata::nemochonk::DraftLmHeadQuantConfig;
using strata::nemochonk::DraftLmHeadQuantMode;
using strata::nemochonk::FrSpecConfig;
using strata::nemochonk::FrSpecMallPruner;
using strata::nemochonk::HeadDtype;
using strata::nemochonk::QuantDraftSpecVerifyOutcome;
using strata::nemochonk::QuantizedDraftLmHead;
using strata::nemochonk::SamplingConfig;
using strata::nemochonk::Xoshiro256PlusPlus;
using strata::nemochonk::allow_quantized_draft_with_fp32_target;
using strata::nemochonk::argmax_logits;
using strata::nemochonk::compute_exact_speculative_marginal;
using strata::nemochonk::compute_filtered_probs;
using strata::nemochonk::compute_kl_divergence_nats;
using strata::nemochonk::draft_lm_head_quant_mode_name;
using strata::nemochonk::estimate_rx7800xt_draft_lm_head_metrics;
using strata::nemochonk::fp32_target_project;
using strata::nemochonk::kDim;
using strata::nemochonk::kRx7800XtMallBytes;
using strata::nemochonk::kVocabSize;
using strata::nemochonk::parse_draft_lm_head_quant_mode;
using strata::nemochonk::verify_quantized_draft_against_fp32_target;

int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_failures;
  }
}

float det_val(uint32_t seed) {
  uint32_t x = seed * 747796405U + 2891336453U;
  x = ((x >> ((x >> 28U) + 4U)) ^ x) * 277803737U;
  x = (x >> 22U) ^ x;
  return (static_cast<float>(x & 0xFFFFU) / 32767.5f) - 1.0f;
}

std::vector<float> make_det_vec(size_t n, float scale, uint32_t seed) {
  std::vector<float> v(n, 0.0f);
  for (size_t i = 0U; i < n; ++i) {
    v[i] = scale * det_val(seed + static_cast<uint32_t>(i) * 2654435761U);
  }
  return v;
}

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size() || a.empty()) return -1.0;
  double dot = 0.0;
  double na = 0.0;
  double nb = 0.0;
  for (size_t i = 0U; i < a.size(); ++i) {
    const double va = static_cast<double>(a[i]);
    const double vb = static_cast<double>(b[i]);
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  if (!(na > 0.0) || !(nb > 0.0)) return 0.0;
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

double relative_l2_error(const std::vector<float>& ref, const std::vector<float>& approx) {
  if (ref.size() != approx.size() || ref.empty()) return 1.0e9;
  double num = 0.0;
  double den = 0.0;
  for (size_t i = 0U; i < ref.size(); ++i) {
    const double d = static_cast<double>(ref[i]) - static_cast<double>(approx[i]);
    num += d * d;
    den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
  }
  if (!(den > 0.0)) return std::sqrt(num);
  return std::sqrt(num / den);
}

void test_vllm75378_fp32_target_compat() {
  const DraftLmHeadQuantMode modes[] = {
      DraftLmHeadQuantMode::None_FP32,
      DraftLmHeadQuantMode::FP8_PerChannel,
      DraftLmHeadQuantMode::MXFP4_Block32,
      DraftLmHeadQuantMode::Q4_0_Block32,
  };

  for (DraftLmHeadQuantMode mode : modes) {
    const DraftLmHeadCompatResult compat =
        allow_quantized_draft_with_fp32_target(mode, HeadDtype::Float32, kDim, true);
    check(compat.allowed, "vllm#75378: allow_quantized_draft_with_fp32_target must allow mode");
    check(compat.target_head_dtype == HeadDtype::Float32,
          "target_head_dtype must remain HeadDtype::Float32");
    check(compat.draft_logits_cache_dtype == HeadDtype::Float32,
          "draft_logits_cache_dtype must be explicitly HeadDtype::Float32");
    check(compat.requires_fp32_upcast == (mode != DraftLmHeadQuantMode::None_FP32),
          "requires_fp32_upcast must be true iff draft head is quantized");

    // Verify mode name round-trip
    DraftLmHeadQuantMode parsed = DraftLmHeadQuantMode::None_FP32;
    check(parse_draft_lm_head_quant_mode(draft_lm_head_quant_mode_name(mode), parsed) &&
              parsed == mode,
          "draft_lm_head_quant_mode_name must round-trip via parse_draft_lm_head_quant_mode");
  }

  // Quantized mode with FP32 target head and upcast disabled must be rejected
  const DraftLmHeadCompatResult no_upcast = allow_quantized_draft_with_fp32_target(
      DraftLmHeadQuantMode::MXFP4_Block32, HeadDtype::Float32, kDim, false);
  check(!no_upcast.allowed, "Quantized draft without FP32 upcast must be rejected");

  // Block-32 modes require hidden_size divisible by 32
  const DraftLmHeadCompatResult bad_hidden = allow_quantized_draft_with_fp32_target(
      DraftLmHeadQuantMode::Q4_0_Block32, HeadDtype::Float32, 3070U, true);
  check(!bad_hidden.allowed, "Block-32 mode must reject hidden_size not divisible by 32");

  // Config guard enforcing FP32 target head rejects non-FP32 target
  DraftLmHeadQuantConfig bad_target_cfg{};
  bad_target_cfg.mode = DraftLmHeadQuantMode::FP8_PerChannel;
  bad_target_cfg.target_head_dtype = HeadDtype::BFloat16;
  bad_target_cfg.enforce_fp32_target_head = true;
  check(!allow_quantized_draft_with_fp32_target(bad_target_cfg).allowed,
        "enforce_fp32_target_head must reject non-FP32 target head");
}

void test_quantized_packing_and_projection_accuracy() {
  constexpr uint32_t kTestVocab = 128U;
  constexpr uint32_t kTestHidden = 256U;

  std::vector<float> weights = make_det_vec(static_cast<size_t>(kTestVocab) * kTestHidden, 0.35f, 101U);
  std::vector<float> hidden = make_det_vec(kTestHidden, 0.8f, 202U);

  // Boost a distinct winning token row so argmax is unambiguous across quant modes
  constexpr uint32_t kHotWinner = 37U;
  for (uint32_t c = 0U; c < kTestHidden; ++c) {
    weights[static_cast<size_t>(kHotWinner) * kTestHidden + c] = 0.65f * hidden[c];
  }

  std::vector<float> ref_logits;
  std::string err;
  check(fp32_target_project(weights, hidden, kTestVocab, kTestHidden, ref_logits, &err),
        "fp32_target_project reference must succeed");
  check(argmax_logits(ref_logits) == kHotWinner, "FP32 reference argmax must be kHotWinner");

  struct ModeExpectation {
    DraftLmHeadQuantMode mode;
    double min_cos;
    double max_rel_l2;
  };
  const ModeExpectation cases[] = {
      {DraftLmHeadQuantMode::None_FP32, 0.9999999, 1.0e-6},
      {DraftLmHeadQuantMode::FP8_PerChannel, 0.9990, 0.05},
      {DraftLmHeadQuantMode::MXFP4_Block32, 0.9800, 0.22},
      {DraftLmHeadQuantMode::Q4_0_Block32, 0.9850, 0.18},
  };

  for (const auto& tc : cases) {
    DraftLmHeadQuantConfig cfg{};
    cfg.mode = tc.mode;
    cfg.target_head_dtype = HeadDtype::Float32;
    cfg.vocab_size = kTestVocab;
    cfg.hidden_size = kTestHidden;
    cfg.upcast_draft_logits_to_fp32 = true;
    cfg.enforce_fp32_target_head = true;

    QuantizedDraftLmHead head;
    check(head.pack_from_fp32(cfg, weights, &err), "QuantizedDraftLmHead::pack_from_fp32 failed");
    check(head.is_packed(), "QuantizedDraftLmHead must report is_packed() == true");
    check(head.output_logits_dtype() == HeadDtype::Float32,
          "QuantizedDraftLmHead must upcast output logits to HeadDtype::Float32");

    DraftFp32LogitsCache cache;
    check(cache.head_dtype() == HeadDtype::Float32, "DraftFp32LogitsCache must be FP32");
    check(head.project_and_cache(hidden, cache, {}, &err), "project_and_cache must succeed");
    check(cache.size() == 1U && cache.at(0).size() == kTestVocab,
          "Cached FP32 logits row must match vocab_size");

    const std::vector<float>& q_logits = cache.at(0);
    for (float v : q_logits) {
      check(std::isfinite(v), "Upcast FP32 draft logits must be finite");
    }

    const double cos_sim = cosine_similarity(ref_logits, q_logits);
    const double rel_l2 = relative_l2_error(ref_logits, q_logits);
    check(cos_sim >= tc.min_cos, "Quantized draft projection cosine similarity below threshold");
    check(rel_l2 <= tc.max_rel_l2, "Quantized draft projection relative L2 error above threshold");
    check(argmax_logits(q_logits) == kHotWinner,
          "Quantized draft projection must preserve unambiguous top-1 token");

    // Verify FR-Spec shortlist subset projection matches full quantized projection on hot IDs
    const std::vector<uint32_t> shortlist = {0U, 5U, kHotWinner, 99U, 127U};
    FrSpecMallPruner pruner;
    FrSpecConfig fr_cfg{};
    fr_cfg.vocab_size = kTestVocab;
    fr_cfg.bytes_per_row =
        estimate_rx7800xt_draft_lm_head_metrics(tc.mode, kTestVocab, kTestHidden).bytes_per_row;
    check(pruner.configure(fr_cfg, &err), "FrSpecMallPruner configure failed");
    check(pruner.set_hot_vocab_strict(shortlist, &err), "FrSpecMallPruner set_hot_vocab_strict failed");

    std::vector<float> short_logits;
    check(head.project_to_fp32_with_fr_spec(hidden, pruner, short_logits, &err),
          "project_to_fp32_with_fr_spec must succeed");
    check(short_logits.size() == kTestVocab, "Shortlist logits size must match vocab_size");
    for (uint32_t id = 0U; id < kTestVocab; ++id) {
      if (pruner.is_hot(id)) {
        check(short_logits[id] == q_logits[id],
              "Hot shortlist token logit must match full quantized projection exactly");
      } else {
        check(std::isinf(short_logits[id]) && short_logits[id] < 0.0f,
              "Cold token outside FR-Spec shortlist must be -inf");
      }
    }
  }

  // Also test full NemoChonk hidden_size = 3072 projection accuracy with MXFP4_Block32
  constexpr uint32_t kFullHiddenVocab = 32U;
  std::vector<float> w3072 = make_det_vec(static_cast<size_t>(kFullHiddenVocab) * kDim, 0.12f, 303U);
  std::vector<float> h3072 = make_det_vec(kDim, 0.5f, 404U);
  std::vector<float> ref3072;
  check(fp32_target_project(w3072, h3072, kFullHiddenVocab, kDim, ref3072, &err),
        "fp32_target_project at hidden=3072 failed");

  DraftLmHeadQuantConfig cfg3072{};
  cfg3072.mode = DraftLmHeadQuantMode::MXFP4_Block32;
  cfg3072.vocab_size = kFullHiddenVocab;
  cfg3072.hidden_size = kDim;
  QuantizedDraftLmHead head3072;
  check(head3072.pack_from_fp32(cfg3072, w3072, &err), "MXFP4 pack at hidden=3072 failed");
  std::vector<float> q3072;
  check(head3072.project_to_fp32(h3072, q3072, &err), "MXFP4 project at hidden=3072 failed");
  check(cosine_similarity(ref3072, q3072) >= 0.975,
        "MXFP4_Block32 at hidden=3072 must maintain high cosine similarity vs FP32");
}

void test_lossless_rejection_delta_kld_zero() {
  constexpr uint32_t kVocab = 16U;
  constexpr uint32_t kHidden = 128U;

  const std::vector<float> target_weights =
      make_det_vec(static_cast<size_t>(kVocab) * kHidden, 0.45f, 505U);
  // Deliberately perturbed draft weights to simulate aggressive quantization + draft mismatch
  std::vector<float> perturbed_draft_weights = target_weights;
  const std::vector<float> noise = make_det_vec(perturbed_draft_weights.size(), 0.25f, 606U);
  for (size_t i = 0U; i < perturbed_draft_weights.size(); ++i) {
    perturbed_draft_weights[i] += noise[i];
  }

  const std::vector<float> h0 = make_det_vec(kHidden, 0.9f, 707U);
  const std::vector<float> h1 = make_det_vec(kHidden, 0.9f, 808U);
  const std::vector<float> h2 = make_det_vec(kHidden, 0.9f, 909U);

  std::vector<float> target_logits0;
  std::string err;
  check(fp32_target_project(target_weights, h0, kVocab, kHidden, target_logits0, &err),
        "fp32_target_project for lossless rejection test failed");

  SamplingConfig sampling{};
  sampling.temperature = 1.0f;
  sampling.top_p = 1.0f;
  sampling.min_p = 0.005f;

  std::vector<float> target_probs0;
  check(compute_filtered_probs(target_logits0, sampling, target_probs0),
        "compute_filtered_probs for target must succeed");

  const DraftLmHeadQuantMode quant_modes[] = {
      DraftLmHeadQuantMode::FP8_PerChannel,
      DraftLmHeadQuantMode::MXFP4_Block32,
      DraftLmHeadQuantMode::Q4_0_Block32,
  };

  for (DraftLmHeadQuantMode mode : quant_modes) {
    DraftLmHeadQuantConfig cfg{};
    cfg.mode = mode;
    cfg.target_head_dtype = HeadDtype::Float32;
    cfg.vocab_size = kVocab;
    cfg.hidden_size = kHidden;

    QuantizedDraftLmHead draft_head;
    check(draft_head.pack_from_fp32(cfg, perturbed_draft_weights, &err),
          "Packing perturbed quantized draft head failed");

    std::vector<float> draft_logits0;
    check(draft_head.project_to_fp32(h0, draft_logits0, &err),
          "Quantized draft projection failed");

    std::vector<float> draft_probs0;
    check(compute_filtered_probs(draft_logits0, sampling, draft_probs0),
          "compute_filtered_probs for quantized draft must succeed");

    // 1. Exact analytical marginal check: Delta-KLD == 0.0 (machine precision)
    const std::vector<double> exact_emitted =
        compute_exact_speculative_marginal(target_probs0, draft_probs0);
    const double delta_kld = compute_kl_divergence_nats(target_probs0, exact_emitted);
    check(delta_kld < 1.0e-12, "Analytical Delta-KLD must be 0.0 (< 1e-12)");

    double sum_p0 = 0.0;
    for (float pv : target_probs0) sum_p0 += static_cast<double>(pv);
    double max_prob_diff = 0.0;
    for (uint32_t v = 0U; v < kVocab; ++v) {
      const double p_norm = static_cast<double>(target_probs0[v]) / sum_p0;
      const double diff = std::fabs(p_norm - exact_emitted[v]);
      if (diff > max_prob_diff) max_prob_diff = diff;
    }
    check(max_prob_diff < 1.0e-12,
          "Exact speculative marginal must match FP32 target distribution identically");

    // 2. Multi-step (K=2) end-to-end verification with FP32 draft logits cache
    Xoshiro256PlusPlus rng(123456ULL + static_cast<uint64_t>(mode));
    const std::vector<std::vector<float>> draft_h = {h0, h1};
    const std::vector<std::vector<float>> target_h = {h0, h1, h2};
    const QuantDraftSpecVerifyOutcome step_out = verify_quantized_draft_against_fp32_target(
        draft_head, target_weights, draft_h, target_h, sampling, rng);
    check(step_out.ok, "verify_quantized_draft_against_fp32_target must succeed");
    check(step_out.target_head_dtype == HeadDtype::Float32, "target_head_dtype must be FP32");
    check(step_out.draft_cache_dtype == HeadDtype::Float32, "draft_cache_dtype must be FP32");
    check(step_out.draft_logits_cache.size() == 2U, "draft_logits_cache must hold K=2 rows");
    check(step_out.verify.valid && !step_out.verify.emitted_tokens.empty(),
          "SpeculativeVerifyResult must be valid and emit >= 1 token");
  }

  // 3. Monte Carlo empirical verification with MXFP4_Block32 + heavy perturbation:
  //    Verify 1-step emitted token distribution converges to exact FP32 target distribution.
  {
    DraftLmHeadQuantConfig cfg{};
    cfg.mode = DraftLmHeadQuantMode::MXFP4_Block32;
    cfg.target_head_dtype = HeadDtype::Float32;
    cfg.vocab_size = kVocab;
    cfg.hidden_size = kHidden;
    QuantizedDraftLmHead draft_head;
    check(draft_head.pack_from_fp32(cfg, perturbed_draft_weights, &err),
          "MXFP4 pack for Monte Carlo test failed");

    std::vector<float> draft_logits0;
    check(draft_head.project_to_fp32(h0, draft_logits0, &err),
          "MXFP4 project for Monte Carlo test failed");
    std::vector<float> draft_probs0;
    check(compute_filtered_probs(draft_logits0, sampling, draft_probs0),
          "draft_probs0 failed");

    // Ensure draft distribution actually differs from target distribution (non-trivial test!)
    double draft_tvd = 0.0;
    for (uint32_t v = 0U; v < kVocab; ++v) {
      draft_tvd += 0.5 * std::fabs(static_cast<double>(target_probs0[v]) -
                                   static_cast<double>(draft_probs0[v]));
    }
    check(draft_tvd > 0.05, "Perturbed quantized draft should meaningfully differ from target");

    constexpr uint32_t kTrials = 40000U;
    std::vector<uint64_t> counts(kVocab, 0ULL);
    Xoshiro256PlusPlus rng(0xC0FFEE123456789ULL);
    const std::vector<std::vector<float>> target_pair = {target_logits0, target_logits0};
    const std::vector<std::vector<float>> draft_single = {draft_logits0};

    for (uint32_t t = 0U; t < kTrials; ++t) {
      const uint32_t d_tok = strata::nemochonk::sample_from_probs(draft_probs0, rng);
      const uint32_t d_arr[1] = {d_tok};
      const auto vres = strata::nemochonk::verify_mtp_draft_step_from_logits(
          d_arr, target_pair, draft_single, sampling, rng);
      check(vres.valid && !vres.emitted_tokens.empty(), "Monte Carlo verify step must be valid");
      ++counts[vres.emitted_tokens[0]];
    }

    double emp_tvd = 0.0;
    for (uint32_t v = 0U; v < kVocab; ++v) {
      const double emp_p = static_cast<double>(counts[v]) / static_cast<double>(kTrials);
      emp_tvd += 0.5 * std::fabs(emp_p - static_cast<double>(target_probs0[v]));
    }
    check(emp_tvd < 0.015,
          "Empirical speculative output TVD vs exact FP32 target must be < 0.015 (Delta-KLD == 0)");

    // 4. Greedy verification: even when quantized draft head argmax != target argmax,
    //    verified emitted token must equal exact FP32 target argmax.
    SamplingConfig greedy_cfg{};
    greedy_cfg.temperature = 0.0f;
    const uint32_t expected_greedy = argmax_logits(target_logits0);
    const std::vector<std::vector<float>> draft_h1 = {h0};
    const std::vector<std::vector<float>> target_h2 = {h0, h1};
    const QuantDraftSpecVerifyOutcome greedy_out = verify_quantized_draft_against_fp32_target(
        draft_head, target_weights, draft_h1, target_h2, greedy_cfg, rng);
    check(greedy_out.ok && greedy_out.verify.emitted_tokens[0] == expected_greedy,
          "Greedy speculative verify must always emit exact FP32 target argmax");
  }
}

void test_rx7800xt_memory_and_bandwidth_metrics() {
  const DraftLmHeadMemoryMetrics fp32_m =
      estimate_rx7800xt_draft_lm_head_metrics(DraftLmHeadQuantMode::None_FP32, kVocabSize, kDim);
  const DraftLmHeadMemoryMetrics fp8_m =
      estimate_rx7800xt_draft_lm_head_metrics(DraftLmHeadQuantMode::FP8_PerChannel, kVocabSize, kDim);
  const DraftLmHeadMemoryMetrics mxfp4_m =
      estimate_rx7800xt_draft_lm_head_metrics(DraftLmHeadQuantMode::MXFP4_Block32, kVocabSize, kDim);
  const DraftLmHeadMemoryMetrics q4_0_m =
      estimate_rx7800xt_draft_lm_head_metrics(DraftLmHeadQuantMode::Q4_0_Block32, kVocabSize, kDim);

  // Exact byte & MiB footprints for Mistral 5 NemoChonk-Nano-95B-A7B (262,144 x 3,072)
  check(fp32_m.total_bytes == 3221225472ULL, "Full FP32 lm_head must be 3,221,225,472 B");
  check(std::fabs(fp32_m.total_mib - 3072.0) < 1.0e-9, "Full FP32 lm_head must be 3,072 MiB");
  check(fp32_m.estimated_decode_speedup_pct == 0.0, "None_FP32 speedup must be 0%");

  check(fp8_m.weight_payload_bytes == 805306368ULL, "FP8 weight payload must be 805,306,368 B");
  check(std::fabs(fp8_m.weight_payload_mib - 768.0) < 1.0e-9,
        "FP8 weight payload must be exactly 768 MiB");
  check(std::fabs(fp8_m.scale_metadata_mib - 1.0) < 1.0e-9,
        "FP8 per-channel scales must be exactly 1 MiB");
  check(std::fabs(fp8_m.total_mib - 769.0) < 1.0e-9, "FP8 total footprint must be 769 MiB");
  check(fp8_m.bandwidth_reduction_ratio > 0.749, "FP8 must reduce lm_head bandwidth by ~75%");
  check(fp8_m.estimated_decode_speedup_pct >= 8.0 && fp8_m.estimated_decode_speedup_pct <= 15.0,
        "FP8 modeled decode speedup must be in +8% to +15% band (vllm#75378)");

  check(mxfp4_m.total_bytes == 427819008ULL, "MXFP4_Block32 lm_head must be 427,819,008 B");
  check(std::fabs(mxfp4_m.total_mib - 408.0) < 1.0e-9,
        "MXFP4_Block32 lm_head must be exactly 408 MiB");
  check(mxfp4_m.bandwidth_reduction_ratio > 0.865, "MXFP4 must reduce lm_head bandwidth by >86.5%");
  check(mxfp4_m.compression_ratio > 7.5, "MXFP4 must achieve >7.5x compression vs FP32");
  check(mxfp4_m.estimated_decode_speedup_pct >= 8.0 && mxfp4_m.estimated_decode_speedup_pct <= 15.0,
        "MXFP4 modeled decode speedup must be in +8% to +15% band (vllm#75378)");

  check(q4_0_m.total_bytes == 452984832ULL, "Q4_0_Block32 lm_head must be 452,984,832 B");
  check(std::fabs(q4_0_m.total_mib - 432.0) < 1.0e-9,
        "Q4_0_Block32 lm_head must be exactly 432 MiB");
  check(q4_0_m.bandwidth_reduction_ratio > 0.858, "Q4_0 must reduce lm_head bandwidth by >85.8%");
  check(q4_0_m.estimated_decode_speedup_pct >= 8.0 && q4_0_m.estimated_decode_speedup_pct <= 15.0,
        "Q4_0 modeled decode speedup must be in +8% to +15% band (vllm#75378)");

  // FR-Spec 32,768-token shortlist in MXFP4_Block32 fits inside RX 7800 XT 64 MiB MALL!
  const DraftLmHeadMemoryMetrics mxfp4_short = estimate_rx7800xt_draft_lm_head_metrics(
      DraftLmHeadQuantMode::MXFP4_Block32, kVocabSize, kDim, 32768U);
  check(std::fabs(mxfp4_short.total_mib - 51.0) < 1.0e-9,
        "MXFP4 32K FR-Spec shortlist must be exactly 51 MiB");
  check(mxfp4_short.total_bytes <= kRx7800XtMallBytes && mxfp4_short.fits_rx7800xt_mall_64mib,
        "MXFP4 32K FR-Spec shortlist must fit inside RX 7800 XT 64 MiB MALL");
}

} // namespace

void test_fused_kld_workspace_and_extreme_pack() {
  using namespace strata::nemochonk;
  uint32_t rng=19;
  for(size_t n:{1U,7U,97U,4096U})for(unsigned rep=0;rep<64;++rep){
    std::vector<float> p(n),q(n);
    for(size_t i=0;i<n;++i){
      rng=rng*1664525U+1013904223U;p[i]=float(rng%19U)*0.25f;
      rng=rng*1664525U+1013904223U;q[i]=float(rng%13U)*0.0625f;
      if(i%11U==0U && rep%5U==0U)q[i]=std::numeric_limits<float>::quiet_NaN();
      if(rep==0U)p[i]=0;
      if(rep==1U)q[i]=0;
    }
    const double a=compute_kl_divergence_nats(p,compute_exact_speculative_marginal(p,q));
    const double b=compute_exact_speculative_kld_nats(p,q);
    check(a==b,"fused KLD is exactly old marginal+KL");
  }
  DraftLmHeadQuantConfig cfg{};cfg.vocab_size=3;cfg.hidden_size=32;cfg.mode=DraftLmHeadQuantMode::Q4_0_Block32;
  QuantizedDraftLmHead head;
  std::vector<float> w(96,std::numeric_limits<float>::max());
  w[1]=-std::numeric_limits<float>::max();
  check(head.pack_from_fp32(cfg,w),"extreme finite Q4 pack");
  std::vector<float> hidden(32,1.0f), logits;
  std::vector<uint32_t> shortlist{0,0,2};
  check(head.project_shortlist_to_fp32(hidden,shortlist,logits),"duplicate shortlist");
  auto old=logits;shortlist.push_back(3);
  check(!head.project_shortlist_to_fp32(hidden,shortlist,logits)&&old==logits,"invalid shortlist not partially published");
  DraftFp32LogitsCache cache;
  check(head.project_and_cache(hidden,cache),"cache row");
  const float* ptr=cache.at(0).data();cache.clear();
  check(cache.empty()&&head.project_and_cache(hidden,cache)&&ptr==cache.at(0).data(),"reused cache logits storage");
  cache.release();check(cache.empty(),"explicit release");
}

int main() {
  test_vllm75378_fp32_target_compat();
  test_fused_kld_workspace_and_extreme_pack();
  test_quantized_packing_and_projection_accuracy();
  test_lossless_rejection_delta_kld_zero();
  test_rx7800xt_memory_and_bandwidth_metrics();

  if (g_failures > 0) {
    std::fprintf(stderr, "test_quant_draft_lm_head FAILED with %d failure(s).\n", g_failures);
    return 1;
  }
  std::printf("test_quant_draft_lm_head PASSED (all vllm#75378 FP32-target quantized draft lm_head checks).\n");
  return 0;
}
