#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/src/mix/mix_composite_drafter.hpp"

namespace {

using strata::mix::CompositeDrafterPolicy;
using strata::mix::DrafterKind;
using strata::mix::SuffixV3Drafter;
using strata::mix::TokenId;

void expect_true(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    std::exit(1);
  }
}

void expect_near(double actual, double expected, double tol, const std::string& msg) {
  if (std::isnan(actual) || std::fabs(actual - expected) > tol) {
    std::cerr << "[FAIL] " << msg << " (actual=" << actual
              << ", expected=" << expected << ", tol=" << tol << ")\n";
    std::exit(1);
  }
}

// 1. SuffixV3Drafter: Code repetition hits & longest-match + recency tie-break
void test_suffix_v3_code_repetition() {
  SuffixV3Drafter::Config cfg;
  cfg.min_match_len = 3;
  cfg.max_match_len = 16;
  cfg.max_draft_len = 3;
  SuffixV3Drafter drafter(cfg);

  // Simulated tokenized C++/Python code with repeated boilerplate:
  // First occurrence:  [10, 11, 12, 13, 20, 21, 22]
  // Second occurrence: [99, 11, 12, 13, 30, 31, 32]
  // Query suffix:      [10, 11, 12, 13] -> longest match is len 4 at first occurrence -> [20, 21, 22]
  const std::vector<TokenId> prompt_and_gen = {
      10, 11, 12, 13, 20, 21, 22,
      99, 11, 12, 13, 30, 31, 32,
      10, 11, 12, 13};
  drafter.append_tokens(prompt_and_gen);

  const auto res = drafter.propose(3);
  expect_true(res.matched, "Expected suffix-v3 match on code repetition");
  expect_true(res.match_len == 4, "Expected longest match length == 4");
  expect_true(res.draft_tokens == std::vector<TokenId>({20, 21, 22}),
              "Expected continuation [20, 21, 22] from longest match");

  // Tie-break check: equal match length (3) prefers most recent occurrence.
  drafter.reset();
  const std::vector<TokenId> tie_tokens = {
      1, 2, 3, 100, 101, 102,
      9, 1, 2, 3, 200, 201, 202,
      8, 1, 2, 3};
  drafter.append_tokens(tie_tokens);
  const auto tie_res = drafter.propose(3);
  expect_true(tie_res.matched, "Expected tie-break suffix match");
  expect_true(tie_res.match_len == 3, "Expected match_len == 3 on tie");
  expect_true(tie_res.draft_tokens == std::vector<TokenId>({200, 201, 202}),
              "Expected most recent match continuation [200, 201, 202]");

  std::cout << "[PASS] test_suffix_v3_code_repetition\n";
}

// 2. SuffixV3Drafter: JSON repetition hits and min_match_len >= 3 enforcement
void test_suffix_v3_json_repetition() {
  // Attempt to configure min_match_len = 1 -> must clamp to >= 3.
  SuffixV3Drafter::Config cfg;
  cfg.min_match_len = 1;
  cfg.max_draft_len = 3;
  SuffixV3Drafter drafter(cfg);
  expect_true(drafter.config().min_match_len >= 3,
              "min_match_len must be enforced >= 3");

  // Tokenized JSON array of records:
  // {"id": 1, "status": "ok", "ms": 12}, {"id": 2, "status":
  // Keys: 500='{"id":', 501=',', 502='"status":', 503='"ok"', 504=',', 505='"ms":'
  const std::vector<TokenId> json_tokens = {
      500, 1, 501, 502, 503, 504, 505, 12, 506,
      500, 2, 501, 502, 503, 504, 505, 15, 506,
      500, 3, 501, 502};
  drafter.append_tokens(json_tokens);

  // Suffix [500, 3, 501, 502] only matches len 2 ([501, 502]) -> must NOT hit!
  const auto no_hit = drafter.propose(3);
  expect_true(!no_hit.matched,
              "2-token JSON overlap must not trigger hit when min_match_len >= 3");

  // Now append 503 ('"ok"') -> suffix [501, 502, 503] matches len 3!
  drafter.append_token(503);
  const auto hit = drafter.propose(3);
  expect_true(hit.matched, "3-token JSON suffix must hit");
  expect_true(hit.match_len == 3, "Expected JSON match_len == 3");
  expect_true(hit.draft_tokens == std::vector<TokenId>({504, 505, 15}),
              "Expected most recent JSON continuation [504, 505, 15]");

  std::cout << "[PASS] test_suffix_v3_json_repetition\n";
}

// 3. Exact E[tau(K, alpha)] math including alpha -> 1 stability
void test_expected_accepted_tokens_math() {
  // K = 0 always yields 1.0
  expect_near(CompositeDrafterPolicy::expected_accepted_tokens(0, 0.0), 1.0, 1e-12, "K=0, a=0");
  expect_near(CompositeDrafterPolicy::expected_accepted_tokens(0, 0.7), 1.0, 1e-12, "K=0, a=0.7");
  expect_near(CompositeDrafterPolicy::expected_accepted_tokens(0, 1.0), 1.0, 1e-12, "K=0, a=1");

  // alpha = 0.0 always yields 1.0
  for (int k = 1; k <= 3; ++k) {
    expect_near(CompositeDrafterPolicy::expected_accepted_tokens(k, 0.0), 1.0, 1e-12,
                "alpha=0 yields 1.0");
  }

  // Exact polynomial values for alpha = 0.5
  expect_near(CompositeDrafterPolicy::expected_accepted_tokens(1, 0.5), 1.5, 1e-12, "K=1, a=0.5");
  expect_near(CompositeDrafterPolicy::expected_accepted_tokens(2, 0.5), 1.75, 1e-12, "K=2, a=0.5");
  expect_near(CompositeDrafterPolicy::expected_accepted_tokens(3, 0.5), 1.875, 1e-12, "K=3, a=0.5");

  // Exact values for alpha = 0.9
  expect_near(CompositeDrafterPolicy::expected_accepted_tokens(1, 0.9), 1.9, 1e-12, "K=1, a=0.9");
  expect_near(CompositeDrafterPolicy::expected_accepted_tokens(2, 0.9), 2.71, 1e-12, "K=2, a=0.9");
  expect_near(CompositeDrafterPolicy::expected_accepted_tokens(3, 0.9), 3.439, 1e-12, "K=3, a=0.9");

  // Clean alpha -> 1 limit (no NaN / 0/0 cancellation)
  for (int k = 1; k <= 3; ++k) {
    const double exact_at_1 = CompositeDrafterPolicy::expected_accepted_tokens(k, 1.0);
    expect_near(exact_at_1, static_cast<double>(k + 1), 1e-12, "alpha=1 exact limit");

    const double near_1 =
        CompositeDrafterPolicy::expected_accepted_tokens(k, 1.0 - 1e-10);
    expect_near(near_1, static_cast<double>(k + 1), 1e-8, "alpha=1-1e-10 continuity");

    const double boundary =
        CompositeDrafterPolicy::expected_accepted_tokens(k, 1.0 - 1e-7);
    double series = 1.0;
    double p = 1.0;
    for (int i = 1; i <= k; ++i) {
      p *= (1.0 - 1e-7);
      series += p;
    }
    expect_near(boundary, series, 1e-10, "alpha=1-1e-7 boundary agreement");
  }

  std::cout << "[PASS] test_expected_accepted_tokens_math\n";
}

// 4. net_speedup formula & explicit Tree-Verify rejection (30-layer GDN 61.4 MiB)
void test_net_speedup_and_tree_verify_rejection() {
  static_assert(!CompositeDrafterPolicy::kAllowTreeVerify,
                "kAllowTreeVerify must be false");
  static_assert(CompositeDrafterPolicy::kGdnLayerCount == 30,
                "GDN layer count must be 30");
  expect_near(CompositeDrafterPolicy::kGdnRecurrentStateMiB, 61.4, 1e-9,
              "GDN recurrent state must be 61.4 MiB");
  expect_true(!CompositeDrafterPolicy::allows_tree_verify(),
              "allows_tree_verify() must return false");

  // Verify net_speedup = E[tau(K, alpha)] / (c_draft + c_verify)
  const double sp = CompositeDrafterPolicy::net_speedup(3, 0.9, 0.15, 1.36);
  expect_near(sp, 3.439 / 1.51, 1e-12, "net_speedup exact ratio");

  // Explicitly enabling tree verify in config must throw.
  bool threw = false;
  try {
    CompositeDrafterPolicy::Config bad_cfg;
    bad_cfg.enable_tree_verify = true;
    CompositeDrafterPolicy policy(bad_cfg);
    (void)policy;
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  expect_true(threw, "Enabling tree verify must throw std::invalid_argument");

  std::cout << "[PASS] test_net_speedup_and_tree_verify_rejection\n";
}

// 5. Independent per-drafter EMA tracking for {SuffixV3, MTP, DFlash2}
void test_per_drafter_ema_tracking() {
  CompositeDrafterPolicy::Config cfg;
  cfg.ema_beta = 0.25;
  cfg.init_alpha_suffix_v3 = 0.80;
  cfg.init_alpha_mtp = 0.60;
  cfg.init_alpha_dflash2 = 0.70;
  CompositeDrafterPolicy policy(cfg);

  // Update MTP with 3/3 accepted -> obs = 1.0 -> 0.75 * 0.60 + 0.25 * 1.0 = 0.70
  policy.record_observation(DrafterKind::MTP, 3, 3);
  expect_near(policy.alpha_hat(DrafterKind::MTP), 0.70, 1e-12, "MTP EMA after 3/3");
  expect_near(policy.alpha_hat(DrafterKind::SuffixV3), 0.80, 1e-12, "SuffixV3 unchanged");
  expect_near(policy.alpha_hat(DrafterKind::DFlash2), 0.70, 1e-12, "DFlash2 unchanged");

  // Update DFlash2 with 0/2 accepted -> obs = 0.0 -> 0.75 * 0.70 = 0.525
  policy.record_observation(DrafterKind::DFlash2, 2, 0);
  expect_near(policy.alpha_hat(DrafterKind::DFlash2), 0.525, 1e-12, "DFlash2 EMA after 0/2");
  expect_true(policy.stats(DrafterKind::DFlash2).updates == 1, "DFlash2 update count == 1");

  // Update SuffixV3 with 2/3 accepted -> obs = 2/3
  policy.record_observation(DrafterKind::SuffixV3, 3, 2);
  const double expected_suffix = 0.75 * 0.80 + 0.25 * (2.0 / 3.0);
  expect_near(policy.alpha_hat(DrafterKind::SuffixV3), expected_suffix, 1e-12,
              "SuffixV3 EMA after 2/3");

  std::cout << "[PASS] test_per_drafter_ema_tracking\n";
}

// 6. Adaptive K degradation on low-alpha Japanese (JA) text
void test_adaptive_k_degradation_low_alpha_ja() {
  CompositeDrafterPolicy policy;

  // Start in high-alpha regime -> K = 3
  policy.set_alpha_hat(DrafterKind::MTP, 0.90);
  policy.set_alpha_hat(DrafterKind::DFlash2, 0.85);
  const auto d_high = policy.select_best(/*suffix_available_k=*/0);
  expect_true(d_high.k == 3, "High alpha should select K=3");
  expect_true(d_high.net_speedup > 2.0, "High alpha speedup should exceed 2.0x");

  // Moderate alpha (~0.65) -> degrades to K = 2
  policy.set_alpha_hat(DrafterKind::MTP, 0.65);
  policy.set_alpha_hat(DrafterKind::DFlash2, 0.60);
  const auto d_mid = policy.select_best(0);
  expect_true(d_mid.k == 2, "Moderate alpha (0.65) should degrade to K=2");
  expect_true(d_mid.drafter == DrafterKind::MTP, "MTP should win at moderate alpha");

  // Lower JA alpha (~0.45) -> degrades further to K = 1
  policy.set_alpha_hat(DrafterKind::MTP, 0.45);
  policy.set_alpha_hat(DrafterKind::DFlash2, 0.40);
  const auto d_low = policy.select_best(0);
  expect_true(d_low.k == 1, "Low JA alpha (0.45) should degrade to K=1");
  expect_true(d_low.net_speedup > 1.0, "K=1 at alpha=0.45 should still beat 1.0");

  // High-entropy JA text pushes EMA alpha_hat below break-even (~0.10) -> K = 0
  for (int step = 0; step < 15; ++step) {
    policy.record_observation(DrafterKind::MTP, 1, 0);
    policy.record_observation(DrafterKind::DFlash2, 1, 0);
  }
  const double mtp_be = policy.break_even_alpha(DrafterKind::MTP, 1);
  expect_true(policy.alpha_hat(DrafterKind::MTP) < mtp_be,
              "MTP alpha_hat should drop below K=1 break-even");

  const auto d_ja_entropy = policy.select_best(0);
  expect_true(d_ja_entropy.drafter == DrafterKind::None,
              "Below break-even JA entropy must disable speculation (None)");
  expect_true(d_ja_entropy.k == 0, "Below break-even must degrade to K=0");
  expect_near(d_ja_entropy.net_speedup, 1.0, 1e-12, "K=0 baseline speedup == 1.0");
  expect_true(!d_ja_entropy.tree_verify_allowed, "Decision must report tree_verify_allowed=false");

  std::cout << "[PASS] test_adaptive_k_degradation_low_alpha_ja\n";
}

// 7. High-alpha Code scaling across {SuffixV3, MTP, DFlash2}
void test_high_alpha_code_scaling() {
  CompositeDrafterPolicy policy;

  // Case A: High-alpha Code with DFlash2 outperforming MTP -> DFlash2 @ K=3
  policy.set_alpha_hat(DrafterKind::MTP, 0.82);
  policy.set_alpha_hat(DrafterKind::DFlash2, 0.94);
  policy.set_alpha_hat(DrafterKind::SuffixV3, 0.90);

  const auto d_dflash = policy.select_best(/*suffix_available_k=*/0);
  expect_true(d_dflash.drafter == DrafterKind::DFlash2,
              "DFlash2 should win on high-alpha Code when no suffix match exists");
  expect_true(d_dflash.k == 3, "DFlash2 should scale to K=3 on high-alpha Code");

  // Case B: SuffixV3 finds a 3-token match -> zero draft cost beats DFlash2
  const auto d_suffix = policy.select_best(/*suffix_available_k=*/3);
  expect_true(d_suffix.drafter == DrafterKind::SuffixV3,
              "SuffixV3 zero draft cost should win when 3 continuation tokens match");
  expect_true(d_suffix.k == 3, "SuffixV3 should select K=3");
  expect_near(d_suffix.draft_cost, 0.0, 1e-12, "SuffixV3 draft cost must be 0.0");
  expect_true(d_suffix.net_speedup > d_dflash.net_speedup,
              "SuffixV3 net_speedup must exceed DFlash2 net_speedup");

  std::cout << "[PASS] test_high_alpha_code_scaling\n";
}

// 8. End-to-end integration: SuffixV3Drafter + CompositeDrafterPolicy
void test_end_to_end_composite_loop() {
  SuffixV3Drafter suffix_drafter;
  CompositeDrafterPolicy policy;
  policy.set_alpha_hat(DrafterKind::SuffixV3, 0.92);
  policy.set_alpha_hat(DrafterKind::MTP, 0.85);
  policy.set_alpha_hat(DrafterKind::DFlash2, 0.80);

  // Feed repetitive code history
  const std::vector<TokenId> code_stream = {
      42, 43, 44, 45, 46, 47, 48,
      70, 71, 42, 43, 44, 45};
  suffix_drafter.append_tokens(code_stream);

  const auto match = suffix_drafter.propose(CompositeDrafterPolicy::kMaxDraftLen);
  expect_true(match.matched && match.draft_tokens.size() == 3,
              "End-to-end suffix matcher should propose 3 tokens");

  const auto decision =
      policy.select_best(static_cast<int>(match.draft_tokens.size()));
  expect_true(decision.drafter == DrafterKind::SuffixV3 && decision.k == 3,
              "Composite policy should choose SuffixV3 K=3 on repetitive code");

  std::cout << "[PASS] test_end_to_end_composite_loop\n";
}

}  // namespace

int main() {
  test_suffix_v3_code_repetition();
  test_suffix_v3_json_repetition();
  test_expected_accepted_tokens_math();
  test_net_speedup_and_tree_verify_rejection();
  test_per_drafter_ema_tracking();
  test_adaptive_k_degradation_low_alpha_ja();
  test_high_alpha_code_scaling();
  test_end_to_end_composite_loop();
  std::cout << "ALL_TESTS_PASSED (8/8)\n";
  return 0;
}
