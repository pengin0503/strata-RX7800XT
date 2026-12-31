#include "nemochonk_sampler.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace strata::nemochonk;

void test_xoshiro256pp_determinism_and_uniformity() {
  Xoshiro256PlusPlus rng_a(42ULL);
  Xoshiro256PlusPlus rng_b(42ULL);
  Xoshiro256PlusPlus rng_c(43ULL);

  bool any_diff_from_c = false;
  for (int i = 0; i < 1000; ++i) {
    const uint64_t va = rng_a.next_u64();
    const uint64_t vb = rng_b.next_u64();
    const uint64_t vc = rng_c.next_u64();
    assert(va == vb);
    if (va != vc) any_diff_from_c = true;
  }
  assert(any_diff_from_c);

  // Zero seed must still initialize to non-zero state.
  Xoshiro256PlusPlus rng_zero(0ULL);
  const auto& st = rng_zero.state();
  assert((st[0] | st[1] | st[2] | st[3]) != 0ULL);

  // Uniformity sanity check over 100k draws.
  double sum_d = 0.0;
  double sum_f = 0.0;
  constexpr int kDraws = 100000;
  for (int i = 0; i < kDraws; ++i) {
    const double d = rng_a.next_uniform_double();
    const float f = rng_b.next_uniform_float();
    assert(d >= 0.0 && d < 1.0);
    assert(f >= 0.0f && f < 1.0f);
    sum_d += d;
    sum_f += static_cast<double>(f);
  }
  const double mean_d = sum_d / static_cast<double>(kDraws);
  const double mean_f = sum_f / static_cast<double>(kDraws);
  assert(std::abs(mean_d - 0.5) < 0.01);
  assert(std::abs(mean_f - 0.5) < 0.01);

  // Reseed reproduces exact stream.
  rng_a.reseed(12345ULL);
  const uint64_t first = rng_a.next_u64();
  rng_a.reseed(12345ULL);
  assert(rng_a.next_u64() == first);
}

void test_softmax_nan_inf_and_filtering() {
  // 1. Shift invariance with huge logits (no overflow/underflow).
  const std::vector<float> base_logits = {1.0f, 2.0f, 3.0f, 0.5f};
  std::vector<float> shifted_logits = base_logits;
  for (float& x : shifted_logits) x += 1.0e6f;

  std::vector<float> p_base;
  std::vector<float> p_shifted;
  assert(compute_softmax_probs(base_logits, 1.0f, p_base));
  assert(compute_softmax_probs(shifted_logits, 1.0f, p_shifted));
  double sum = 0.0;
  for (size_t i = 0; i < p_base.size(); ++i) {
    assert(std::isfinite(p_shifted[i]));
    assert(std::abs(p_base[i] - p_shifted[i]) < 1e-5f);
    sum += static_cast<double>(p_shifted[i]);
  }
  assert(std::abs(sum - 1.0) < 1e-5);

  // 2. NaN and -Inf guarded.
  const float nan_v = std::numeric_limits<float>::quiet_NaN();
  const float inf_v = std::numeric_limits<float>::infinity();
  const std::vector<float> bad_logits = {nan_v, -inf_v, 2.0f, 2.0f, nan_v};
  std::vector<float> p_bad;
  assert(compute_softmax_probs(bad_logits, 1.0f, p_bad));
  assert(p_bad[0] == 0.0f && p_bad[1] == 0.0f && p_bad[4] == 0.0f);
  assert(std::abs(p_bad[2] - 0.5f) < 1e-6f);
  assert(std::abs(p_bad[3] - 0.5f) < 1e-6f);

  // 3. +Inf split uniformly across +Inf entries.
  const std::vector<float> pos_inf_logits = {1.0f, inf_v, 100.0f, inf_v};
  std::vector<float> p_pinf;
  assert(compute_softmax_probs(pos_inf_logits, 1.0f, p_pinf));
  assert(p_pinf[0] == 0.0f && p_pinf[2] == 0.0f);
  assert(std::abs(p_pinf[1] - 0.5f) < 1e-6f);
  assert(std::abs(p_pinf[3] - 0.5f) < 1e-6f);

  // 4. All-NaN falls back to uniform without NaN.
  const std::vector<float> all_nan = {nan_v, nan_v, nan_v, nan_v};
  std::vector<float> p_all_nan;
  assert(compute_softmax_probs(all_nan, 1.0f, p_all_nan));
  for (float p : p_all_nan) {
    assert(std::isfinite(p) && std::abs(p - 0.25f) < 1e-6f);
  }

  // 5. Greedy argmax when temperature <= 0.0f (ignoring NaN).
  const std::vector<float> greedy_logits = {nan_v, -5.0f, 3.25f, 1.5f, -inf_v};
  SamplingConfig greedy_cfg{};
  greedy_cfg.temperature = 0.0f;
  Xoshiro256PlusPlus rng(777ULL);
  for (int i = 0; i < 20; ++i) {
    assert(sample_token(greedy_logits, greedy_cfg, rng) == 2U);
  }
  greedy_cfg.temperature = -0.5f;
  assert(sample_token(greedy_logits, greedy_cfg, rng) == 2U);
  std::vector<float> p_greedy;
  assert(compute_filtered_probs(greedy_logits, greedy_cfg, p_greedy));
  assert(p_greedy[2] == 1.0f);
  assert(p_greedy[0] == 0.0f && p_greedy[1] == 0.0f && p_greedy[3] == 0.0f && p_greedy[4] == 0.0f);

  // 6. Mistral defaults (temperature=1.0, top_p=1.0, min_p=0.005):
  // Tail token with prob < 0.005 * max_p is pruned, others renormalized.
  SamplingConfig mistral_cfg{};
  assert(mistral_cfg.temperature == 1.0f);
  assert(mistral_cfg.top_p == 1.0f);
  assert(mistral_cfg.min_p == 0.005f);
  // exp(0) = 1.0, exp(-2) ~= 0.135 (kept: > 0.005), exp(-10) ~= 4.5e-5 (pruned: < 0.005)
  const std::vector<float> minp_logits = {0.0f, -2.0f, -10.0f};
  std::vector<float> p_minp;
  assert(compute_filtered_probs(minp_logits, mistral_cfg, p_minp));
  assert(p_minp[0] > 0.8f);
  assert(p_minp[1] > 0.1f);
  assert(p_minp[2] == 0.0f);
  assert(std::abs((p_minp[0] + p_minp[1]) - 1.0f) < 1e-6f);

  // 7. top_p nucleus truncation.
  SamplingConfig topp_cfg{};
  topp_cfg.temperature = 1.0f;
  topp_cfg.min_p = 0.0f;
  topp_cfg.top_p = 0.70f;
  // Softmax([2.0, 1.0, 0.0, -1.0]) ~= [0.6439, 0.2369, 0.0871, 0.0321]
  // Top-2 cumulative is 0.8808 >= 0.70, so tokens 2 and 3 are pruned.
  const std::vector<float> topp_logits = {2.0f, 1.0f, 0.0f, -1.0f};
  std::vector<float> p_topp;
  assert(compute_filtered_probs(topp_logits, topp_cfg, p_topp));
  assert(p_topp[0] > 0.70f && p_topp[1] > 0.20f);
  assert(p_topp[2] == 0.0f && p_topp[3] == 0.0f);
  assert(std::abs((p_topp[0] + p_topp[1]) - 1.0f) < 1e-6f);
}

void test_speculative_monte_carlo_exact_target_distribution() {
  // Exact target distribution p vs deliberately mismatched draft distribution q.
  // Includes tokens where q > p, q < p, and q == 0 while p > 0.
  const std::vector<float> p = {0.32f, 0.21f, 0.14f, 0.11f, 0.08f, 0.06f, 0.05f, 0.03f};
  const std::vector<float> q = {0.10f, 0.35f, 0.05f, 0.25f, 0.00f, 0.15f, 0.08f, 0.02f};
  const std::vector<float> p_bonus = {0.05f, 0.05f, 0.10f, 0.10f, 0.20f, 0.20f, 0.15f, 0.15f};

  // Sanity: sums to 1.0
  assert(std::abs(std::accumulate(p.begin(), p.end(), 0.0) - 1.0) < 1e-6);
  assert(std::abs(std::accumulate(q.begin(), q.end(), 0.0) - 1.0) < 1e-6);

  const std::vector<std::vector<float>> target_probs = {p, p_bonus};
  const std::vector<std::vector<float>> draft_probs = {q};

  Xoshiro256PlusPlus draft_rng(20261218ULL);
  Xoshiro256PlusPlus verify_rng(987654321ULL);

  constexpr uint64_t kTrials = 250000ULL;
  std::vector<uint64_t> counts_t0(p.size(), 0ULL);
  std::vector<uint64_t> counts_bonus(p_bonus.size(), 0ULL);
  uint64_t accepted_total = 0ULL;

  for (uint64_t t = 0; t < kTrials; ++t) {
    const uint32_t x0 = sample_from_probs(q, draft_rng);
    const std::array<uint32_t, 1> draft_toks = {x0};
    const auto res = verify_mtp_draft_step(draft_toks, target_probs, draft_probs, verify_rng);
    assert(res.valid);
    assert(!res.emitted_tokens.empty());
    ++counts_t0[res.emitted_tokens[0]];
    if (res.all_accepted) {
      assert(res.num_accepted == 1U);
      assert(res.emitted_tokens.size() == 2U);
      ++accepted_total;
      ++counts_bonus[res.emitted_tokens[1]];
    } else {
      assert(res.num_accepted == 0U);
      assert(res.emitted_tokens.size() == 1U);
      assert(res.first_rejected_index == 0);
    }
  }

  // Theoretical acceptance probability = sum_v min(p(v), q(v)).
  double expected_accept = 0.0;
  for (size_t v = 0; v < p.size(); ++v) {
    expected_accept += std::min(static_cast<double>(p[v]), static_cast<double>(q[v]));
  }
  const double empirical_accept = static_cast<double>(accepted_total) / static_cast<double>(kTrials);
  assert(std::abs(empirical_accept - expected_accept) < 0.005);

  // Verify exact match to target p: Total Variation, Chi-Square (df=7), and KL divergence.
  double tv_dist = 0.0;
  double chi2 = 0.0;
  double kl_div = 0.0;
  for (size_t v = 0; v < p.size(); ++v) {
    const double emp = static_cast<double>(counts_t0[v]) / static_cast<double>(kTrials);
    const double tgt = static_cast<double>(p[v]);
    const double expected_count = static_cast<double>(kTrials) * tgt;
    const double diff_count = static_cast<double>(counts_t0[v]) - expected_count;
    tv_dist += 0.5 * std::abs(emp - tgt);
    chi2 += (diff_count * diff_count) / expected_count;
    if (emp > 0.0) {
      kl_div += emp * std::log(emp / tgt);
    }
  }

  // Tight statistical tolerances for N=250,000, df=7 (chi2 critical at alpha=0.001 is 24.32).
  assert(tv_dist < 0.004);
  assert(chi2 < 24.32);
  assert(kl_div < 0.0002);

  // Also verify bonus token distribution matches p_bonus when accepted.
  double tv_bonus = 0.0;
  for (size_t v = 0; v < p_bonus.size(); ++v) {
    const double emp = static_cast<double>(counts_bonus[v]) / static_cast<double>(accepted_total);
    tv_bonus += 0.5 * std::abs(emp - static_cast<double>(p_bonus[v]));
  }
  assert(tv_bonus < 0.006);

  std::cout << "[PASS] Monte Carlo K=1 Delta-KLD=0.0: TV=" << tv_dist
            << " chi2=" << chi2 << " KLD=" << kl_div
            << " accept=" << empirical_accept << " (expected " << expected_accept << ")\n";
}

void test_speculative_multistep_and_greedy_exact_match() {
  // 1. Multi-step K=3 with identical draft and target (p == q): must accept 100% of drafts.
  const std::vector<float> p0 = {0.5f, 0.3f, 0.2f};
  const std::vector<float> p1 = {0.1f, 0.7f, 0.2f};
  const std::vector<float> p2 = {0.25f, 0.25f, 0.5f};
  const std::vector<float> p3 = {0.0f, 0.0f, 1.0f};
  const std::vector<std::vector<float>> t_same = {p0, p1, p2, p3};
  const std::vector<std::vector<float>> d_same = {p0, p1, p2};

  Xoshiro256PlusPlus rng(555ULL);
  for (int i = 0; i < 100; ++i) {
    const std::array<uint32_t, 3> drafts = {
        sample_from_probs(p0, rng),
        sample_from_probs(p1, rng),
        sample_from_probs(p2, rng),
    };
    const auto res = verify_mtp_draft_step(drafts, t_same, d_same, rng);
    assert(res.valid);
    assert(res.all_accepted);
    assert(res.num_accepted == 3U);
    assert(res.first_rejected_index == -1);
    assert(res.emitted_tokens.size() == 4U);
    assert(res.emitted_tokens[0] == drafts[0]);
    assert(res.emitted_tokens[1] == drafts[1]);
    assert(res.emitted_tokens[2] == drafts[2]);
    assert(res.emitted_tokens[3] == 2U); // p3 is one-hot at 2
  }

  // 2. Greedy exact match via verify_mtp_draft_step_from_logits (temperature = 0.0f).
  SamplingConfig greedy{};
  greedy.temperature = 0.0f;

  // Target argmaxes: step0 -> 1, step1 -> 3, step2 -> 0, bonus step3 -> 2
  const std::vector<std::vector<float>> target_logits = {
      {0.1f, 5.0f, 2.0f, -1.0f},
      {0.0f, 1.0f, 2.0f, 9.0f},
      {4.5f, 1.0f, 2.0f, 3.0f},
      {-2.0f, 0.0f, 8.0f, 1.0f},
  };
  const std::vector<std::vector<float>> draft_logits_all_match = {
      {0.0f, 3.0f, 1.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 4.0f},
      {7.0f, 1.0f, 0.0f, 0.0f},
  };
  {
    const std::array<uint32_t, 3> drafts = {1U, 3U, 0U};
    const auto res =
        verify_mtp_draft_step_from_logits(drafts, target_logits, draft_logits_all_match, greedy, rng);
    assert(res.valid);
    assert(res.all_accepted);
    assert(res.num_accepted == 3U);
    assert(res.emitted_tokens == (std::vector<uint32_t>{1U, 3U, 0U, 2U}));
  }

  // Draft mismatches at step 1 (drafts 2 instead of target argmax 3).
  const std::vector<std::vector<float>> draft_logits_mismatch_1 = {
      {0.0f, 3.0f, 1.0f, 0.0f},
      {0.0f, 0.0f, 6.0f, 1.0f}, // argmax 2 != target argmax 3
      {7.0f, 1.0f, 0.0f, 0.0f},
  };
  {
    const std::array<uint32_t, 3> drafts = {1U, 2U, 0U};
    const auto res = verify_mtp_draft_step_from_logits(
        drafts, target_logits, draft_logits_mismatch_1, greedy, rng);
    assert(res.valid);
    assert(!res.all_accepted);
    assert(res.num_accepted == 1U);
    assert(res.first_rejected_index == 1);
    assert(res.bonus_or_correction_token == 3U);
    assert(res.emitted_tokens == (std::vector<uint32_t>{1U, 3U}));
  }

  // K = 0 edge case: samples 1 token from target_probs[0].
  {
    const std::vector<uint32_t> empty_drafts;
    const std::vector<std::vector<float>> t0 = {{0.0f, 1.0f, 0.0f}};
    const std::vector<std::vector<float>> d0;
    const auto res = verify_mtp_draft_step(empty_drafts, t0, d0, rng);
    assert(res.valid);
    assert(res.all_accepted);
    assert(res.num_drafted == 0U && res.num_accepted == 0U);
    assert(res.emitted_tokens == (std::vector<uint32_t>{1U}));
  }

  // Dimension mismatch / out-of-range draft token rejected gracefully.
  {
    const std::array<uint32_t, 1> bad_tok = {99U};
    const std::vector<std::vector<float>> t1 = {{0.5f, 0.5f}, {0.5f, 0.5f}};
    const std::vector<std::vector<float>> d1 = {{0.5f, 0.5f}};
    const auto res = verify_mtp_draft_step(bad_tok, t1, d1, rng);
    assert(!res.valid);
  }
}

void test_repetition_loop_detector() {
  // 1. "O le le le le le le" unigram / short token loop.
  {
    RepetitionLoopDetector det;
    det.observe(10U, "O ");
    for (int i = 0; i < 6; ++i) {
      det.observe(20U, "le ");
    }
    assert(det.last_status().loop_detected);
    assert(det.last_status().token_ngram_loop);
    assert(det.last_status().detected_period == 1U);
  }

  // 2. 2-bit-style incrementing template loop: "CWE-204? CWE-205? CWE-206? CWE-207?"
  // Even when every number is a distinct token ID and pieces are split mid-token.
  {
    RepetitionLoopDetector det;
    const std::vector<std::pair<uint32_t, std::string>> stream = {
        {100U, "CWE-"}, {204U, "204? "},
        {100U, "CWE-"}, {205U, "205? "},
        {100U, "CWE-"}, {206U, "206? "},
        {100U, "CWE-"}, {207U, "207? "},
    };
    for (const auto& [tid, piece] : stream) {
      det.observe(tid, piece);
    }
    assert(det.last_status().loop_detected);
    assert(det.last_status().text_template_loop);
    assert(det.last_status().detected_period == 2U);
  }

  // 3. Multi-token phrase cycle (period 4 repeated 3 times).
  {
    RepetitionLoopDetector det;
    for (int rep = 0; rep < 3; ++rep) {
      det.observe_token(11U);
      det.observe_token(22U);
      det.observe_token(33U);
      det.observe_token(44U);
    }
    assert(det.last_status().loop_detected);
    assert(det.last_status().token_ngram_loop);
    assert(det.last_status().detected_period == 4U);
    det.reset();
    assert(!det.last_status().loop_detected);
  }

  // 4. Normal diverse reasoning text must not false-positive.
  {
    RepetitionLoopDetector det;
    const std::vector<std::string> words = {
        "First, ", "we ", "check ", "the ", "matrix ", "dimensions ", "for ", "layer ", "12. ",
        "Next, ", "we ", "verify ", "the ", "FP8 ", "scale ", "factor ", "and ", "residual ",
        "norm ", "before ", "running ", "speculative ", "decoding ", "with ", "K=2."};
    uint32_t tid = 1000U;
    for (const auto& w : words) {
      det.observe(tid++, w);
      assert(!det.last_status().loop_detected);
    }
  }
}

void test_think_budget_tracker() {
  SamplingConfig cfg{};
  cfg.max_tokens = 100U;
  cfg.effort = ReasoningEffort::High;

  ThinkBudgetTracker tracker(cfg, 0.75f, 0.90f, 10U);

  // Split "[THINK]" across two token chunks.
  auto s = tracker.observe_token(1U, "[TH");
  assert(!s.in_think);
  assert(s.alert == ThinkBudgetAlert::Ok);

  s = tracker.observe_token(2U, "INK]");
  assert(s.in_think);
  assert(s.think_tokens == 1U);
  assert(s.alert == ThinkBudgetAlert::Ok);

  // Consume up to 74 think tokens -> still Ok.
  for (uint32_t i = 0; i < 73U; ++i) {
    s = tracker.observe_token(10U + i, "step ");
  }
  assert(s.in_think);
  assert(s.think_tokens == 74U);
  assert(s.alert == ThinkBudgetAlert::Ok);

  // 75th think token -> Warning.
  s = tracker.observe_token(200U, "more ");
  assert(s.think_tokens == 75U);
  assert(s.alert == ThinkBudgetAlert::Warning);
  assert(!s.warning_message.empty());

  // Advance to 90th think token -> Critical.
  for (uint32_t i = 0; i < 15U; ++i) {
    s = tracker.observe_token(300U + i, "loop ");
  }
  assert(s.think_tokens == 90U);
  assert(s.alert == ThinkBudgetAlert::Critical);
  assert(!s.warning_message.empty());

  // Close [/THINK] split across chunks -> alert clears to Ok for visible answer.
  s = tracker.observe_token(400U, "[/TH");
  assert(s.in_think);
  s = tracker.observe_token(401U, "INK]");
  assert(!s.in_think);
  assert(s.alert == ThinkBudgetAlert::Ok);

  // Also test explicit special token ID mode.
  tracker.reset();
  tracker.set_think_token_ids(5000U, 5001U);
  s = tracker.observe_token(5000U);
  assert(s.in_think && s.think_tokens == 1U);
  s = tracker.observe_token(5001U);
  assert(!s.in_think && s.answer_tokens == 1U);
}

void test_wave32_radix_gpu_resident_parity_and_telemetry() {
  // 1. Mistral 5 defaults: temperature=1.0, top_p=1.0, min_p=0.005.
  SamplingConfig mistral_cfg{};
  assert(mistral_cfg.temperature == 1.0f);
  assert(mistral_cfg.top_p == 1.0f);
  assert(mistral_cfg.min_p == 0.005f);

  // Mix of high-probability tokens and deep tail tokens pruned by min_p=0.005.
  const std::vector<float> logits = {
      4.2f, 3.8f, 3.1f, 2.5f, 1.9f, 0.7f, -0.5f, -2.0f, -6.0f, -10.0f, -14.0f, -20.0f};

  // Exact per-draw parity with existing CPU sampler under identical seed.
  constexpr uint64_t kSeed = 20261218ULL;
  NemoChonkSampler cpu_sampler(mistral_cfg, kSeed);
  NemoChonkSampler gpu_sampler(mistral_cfg, kSeed);

  for (int i = 0; i < 500; ++i) {
    Wave32RadixSampleTelemetry telem{};
    const uint32_t tok_cpu = cpu_sampler.sample(logits);
    const uint32_t tok_gpu = gpu_sampler.sample_wave32_radix_gpu_resident(logits, &telem);
    assert(tok_gpu == tok_cpu);
    assert(telem.token_id == tok_gpu);
    assert(telem.d2h_transfer_bytes == 4U);
    assert(telem.vocab_size == static_cast<uint32_t>(logits.size()));
    assert(telem.avoided_logits_d2h_bytes ==
           static_cast<uint64_t>(logits.size()) * static_cast<uint64_t>(sizeof(float)));
    assert(telem.delta_kld_bound == 0.0);
    assert(!telem.greedy_mode);
    assert(telem.active_candidates > 0U &&
           telem.active_candidates < static_cast<uint32_t>(logits.size()));
    assert(gpu_sampler.last_gpu_resident_telemetry().d2h_transfer_bytes == 4U);
    assert(gpu_sampler.last_gpu_resident_telemetry().token_id == tok_gpu);
  }

  // 2. Statistical Delta-KLD == 0.0 check against reference filtered distribution.
  std::vector<float> ref_probs;
  assert(compute_filtered_probs(logits, mistral_cfg, ref_probs));
  Xoshiro256PlusPlus rng_stat(1337ULL);
  constexpr uint64_t kStatTrials = 50000ULL;
  std::vector<uint64_t> counts(logits.size(), 0ULL);
  for (uint64_t t = 0; t < kStatTrials; ++t) {
    Wave32RadixSampleTelemetry telem{};
    const uint32_t tok = sample_wave32_radix_gpu_resident(logits, mistral_cfg, rng_stat, &telem);
    assert(tok < logits.size());
    assert(ref_probs[tok] > 0.0f);
    assert(telem.d2h_transfer_bytes == 4U);
    ++counts[tok];
  }
  double tv = 0.0;
  double kld = 0.0;
  for (size_t i = 0; i < logits.size(); ++i) {
    const double emp = static_cast<double>(counts[i]) / static_cast<double>(kStatTrials);
    const double tgt = static_cast<double>(ref_probs[i]);
    tv += 0.5 * std::abs(emp - tgt);
    if (emp > 0.0 && tgt > 0.0) {
      kld += emp * std::log(emp / tgt);
    }
  }
  assert(tv < 0.008);
  assert(kld < 0.001);

  // 3. Greedy mode (temperature = 0.0f): exact argmax parity, 4-byte transfer, RNG untouched.
  SamplingConfig greedy_cfg = mistral_cfg;
  greedy_cfg.temperature = 0.0f;
  Xoshiro256PlusPlus rng_greedy(999ULL);
  const auto rng_before = rng_greedy.state();
  Wave32RadixSampleTelemetry greedy_telem{};
  const uint32_t tok_greedy =
      sample_wave32_radix_gpu_resident(logits, greedy_cfg, rng_greedy, &greedy_telem);
  assert(tok_greedy == 0U);
  assert(greedy_telem.greedy_mode);
  assert(greedy_telem.active_candidates == 1U);
  assert(greedy_telem.d2h_transfer_bytes == 4U);
  assert(rng_greedy.state() == rng_before);

  // 4. Full NemoChonk vocab size (262,144): 4-byte return avoids 1 MiB float32 logits D2H.
  std::vector<float> full_vocab_logits(kVocabSize, -20.0f);
  full_vocab_logits[12345U] = 6.0f;
  full_vocab_logits[67890U] = 5.5f;
  Xoshiro256PlusPlus rng_full_cpu(2026ULL);
  Xoshiro256PlusPlus rng_full_gpu(2026ULL);
  Wave32RadixSampleTelemetry full_telem{};
  const uint32_t full_cpu_tok = sample_token(full_vocab_logits, mistral_cfg, rng_full_cpu);
  const uint32_t full_gpu_tok =
      sample_wave32_radix_gpu_resident(full_vocab_logits, mistral_cfg, rng_full_gpu, &full_telem);
  assert(full_gpu_tok == full_cpu_tok);
  assert(full_telem.d2h_transfer_bytes == 4U);
  assert(full_telem.vocab_size == kVocabSize);
  assert(full_telem.avoided_logits_d2h_bytes ==
         static_cast<uint64_t>(kVocabSize) * static_cast<uint64_t>(sizeof(float)));
  assert(full_telem.active_candidates == 2U);

  // 5. Empty logits edge case.
  Wave32RadixSampleTelemetry empty_telem{};
  const uint32_t empty_tok =
      sample_wave32_radix_gpu_resident(std::span<const float>{}, mistral_cfg, rng_full_gpu, &empty_telem);
  assert(empty_tok == 0U);
  assert(empty_telem.d2h_transfer_bytes == 4U);
  assert(empty_telem.avoided_logits_d2h_bytes == 0ULL);

  std::cout << "[PASS] Wave32 Radix GPU-Resident Parity: TV=" << tv
            << " KLD=" << kld << " D2H=" << full_telem.d2h_transfer_bytes
            << "B (avoided " << full_telem.avoided_logits_d2h_bytes << "B)\n";
}


// Compare the eager probability reference against lazy logits verification,
// including exact RNG continuation and malformed unused suffix rows.
void test_lazy_verification_parity() {
  const auto inf = std::numeric_limits<float>::infinity();
  const auto nan = std::numeric_limits<float>::quiet_NaN();
  for (float temperature : {0.0f, 0.5f, 1.0f, 2.0f}) {
    for (float top_p : {0.4f, 0.95f, 1.0f}) {
      for (float min_p : {0.0f, 0.005f, 0.5f}) {
        SamplingConfig cfg{};
        cfg.temperature = temperature; cfg.top_p = top_p; cfg.min_p = min_p;
        for (bool onehot : {false, true}) {
          for (uint32_t seed = 1; seed <= 64; ++seed) {
            Xoshiro256PlusPlus generate(seed), ref(seed * 3ULL), opt(seed * 3ULL);
            std::vector<uint32_t> drafts(4);
            std::vector<std::vector<float>> target(5, std::vector<float>(61)), draft(4, std::vector<float>(61));
            std::vector<std::vector<float>> p(5), q(4);
            auto make_row = [&](auto& row) {
              for (float& x : row) x = static_cast<float>(static_cast<int>(generate.next_u64() % 17U) - 8);
              if (seed % 5U == 0U) row[0] = nan;
              if (seed % 7U == 0U) row[1] = inf;
              if (seed % 11U == 0U) row[2] = -inf;
            };
            for (size_t i=0; i<target.size(); ++i) {
              make_row(target[i]); assert(compute_filtered_probs(target[i], cfg, p[i]));
            }
            for (size_t i=0; i<draft.size(); ++i) {
              make_row(draft[i]); drafts[i] = static_cast<uint32_t>(generate.next_u64()%61U);
              if (onehot) { q[i].assign(61, 0.0f); q[i][drafts[i]]=1.0f; }
              else assert(compute_filtered_probs(draft[i], cfg, q[i]));
            }
            const auto expected = verify_mtp_draft_step(drafts, p, q, ref);
            const auto actual = verify_draft_logits_lazy(drafts, target, onehot ? nullptr : &draft, cfg, opt);
            assert(expected.valid && actual.valid && expected.emitted_tokens == actual.emitted_tokens);
            assert(expected.num_accepted == actual.num_accepted && expected.first_rejected_index == actual.first_rejected_index);
            assert(ref.state() == opt.state());
            target.back().clear();
            const auto before = opt.state();
            assert(!verify_draft_logits_lazy(drafts, target, onehot ? nullptr : &draft, cfg, opt).valid);
            assert(before == opt.state());
          }
        }
      }
    }
  }
  std::cout << "[PASS] 4608 lazy draft/SAM exact RNG parity cases\n";
}
} // namespace

int main() {
  test_xoshiro256pp_determinism_and_uniformity();
  test_lazy_verification_parity();
  test_softmax_nan_inf_and_filtering();
  test_speculative_monte_carlo_exact_target_distribution();
  test_speculative_multistep_and_greedy_exact_match();
  test_repetition_loop_detector();
  test_think_budget_tracker();
  test_wave32_radix_gpu_resident_parity_and_telemetry();
  std::cout << "ALL NEMOCHONK SAMPLER TESTS PASSED\n";
  return 0;
}
