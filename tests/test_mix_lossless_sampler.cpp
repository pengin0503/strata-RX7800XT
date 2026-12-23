#include "engine/src/mix/mix_lossless_sampler.hpp"

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using strata::mix::LosslessSampler;
using strata::mix::SamplerConfig;
using strata::mix::SpeculativeResult;
using strata::mix::TokenCandidate;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("TEST FAILED: " + msg);
    }
}

void test_repeat_window_parity() {
    std::mt19937 rng(17);
    for (int vocab : {65, 151936, 1, 64, 129}) {
        std::vector<int32_t> history(131072);
        for (auto& id : history) id = static_cast<int32_t>(rng() % (vocab + 2)) - 1;
        history.insert(history.end(), {-1, vocab, 63, 64, 63, 0, 0});
        for (int window : {1, 7, 64, 4096, 0, -1}) {
            std::vector<float> actual(vocab, -3.0f);
            actual[0] = 2.0f;
            if (vocab > 64) actual[64] = std::numeric_limits<float>::infinity();
            auto expected = actual;
            // Derive each value from the original score even on duplicate IDs.
            for (size_t i = window > 0 ? history.size() - window : 0; i < history.size(); ++i) {
                const auto id = history[i];
                if (id < 0 || id >= vocab || !std::isfinite(actual[id])) continue;
                expected[id] = actual[id] > 0 ? actual[id] / 1.2f : actual[id] * 1.2f;
            }
            LosslessSampler::apply_repeat_penalty(actual, history, 1.2f, window);
            check(actual == expected, "repeat window parity");
        }
    }
}

void test_presets() {
    const auto greedy = strata::mix::presets::exact_greedy();
    check(greedy.temperature == 0.0f, "exact_greedy T must be 0.0");

    const auto code = strata::mix::presets::code_json();
    check(std::fabs(code.temperature - 0.2f) < 1e-6f, "code_json T must be 0.2");
    check(std::fabs(code.min_p - 0.05f) < 1e-6f, "code_json min_p must be 0.05");
    check(std::fabs(code.repeat_penalty - 1.00f) < 1e-6f, "code_json repeat_penalty must be 1.00");
    check(code.top_k == 256, "code_json default top_k must be 256");

    const auto ja = strata::mix::presets::ja_chat();
    check(std::fabs(ja.temperature - 0.6f) < 1e-6f, "ja_chat T must be 0.6");
    check(std::fabs(ja.min_p - 0.05f) < 1e-6f, "ja_chat min_p must be 0.05");
    check(std::fabs(ja.repeat_penalty - 1.05f) < 1e-6f, "ja_chat repeat_penalty must be 1.05");
    check(ja.top_k == 256, "ja_chat default top_k must be 256");

    const auto think = strata::mix::presets::think_reasoning();
    check(std::fabs(think.temperature - 0.6f) < 1e-6f, "think_reasoning T must be 0.6");
    check(std::fabs(think.top_p - 0.95f) < 1e-6f, "think_reasoning top_p must be 0.95");
    check(std::fabs(think.min_p - 0.03f) < 1e-6f, "think_reasoning min_p must be 0.03");
    check(think.top_k == 256, "think_reasoning default top_k must be 256");

    std::cout << "[PASS] test_presets\n";
}

void test_exact_greedy_determinism() {
    const auto cfg = SamplerConfig::exact_greedy();
    const std::vector<float> logits = {-2.5f, 1.0f, 3.75f, 3.75f, 0.2f, -1.0f};
    const std::vector<int32_t> history = {1, 2, 3};

    for (uint64_t seed = 1; seed <= 100; ++seed) {
        std::mt19937_64 rng(seed);
        const int32_t tok = LosslessSampler::sample(logits, history, cfg, rng);
        // Tie between index 2 and 3 must deterministically pick lowest token id (2).
        check(tok == 2, "exact_greedy must deterministically pick argmax with lowest-id tie-break");
    }

    const auto cands = LosslessSampler::compute_candidates(logits, history, cfg);
    check(cands.size() == 1 && cands[0].id == 2 && std::fabs(cands[0].prob - 1.0f) < 1e-6f,
          "exact_greedy candidate list must contain single argmax with prob 1.0");

    std::cout << "[PASS] test_exact_greedy_determinism\n";
}

void test_top_k_default_and_custom() {
    std::vector<float> logits(512, 0.0f);
    for (size_t i = 0; i < logits.size(); ++i) {
        logits[i] = static_cast<float>(i) * 0.01f;
    }

    SamplerConfig cfg;
    cfg.temperature = 1.0f;
    cfg.min_p = 0.0f;
    cfg.top_p = 1.0f;
    check(cfg.top_k == 256, "default top_k must be 256");

    const auto cands = LosslessSampler::compute_candidates(logits, {}, cfg);
    check(cands.size() == 256, "default top_k must retain exactly 256 candidates");
    check(cands.front().id == 511, "highest logit token must be first");
    check(cands.back().id == 256, "256th highest logit token must be last");

    double prob_sum = 0.0;
    for (const auto& c : cands) {
        prob_sum += c.prob;
    }
    check(std::fabs(prob_sum - 1.0) < 1e-5, "top_k probabilities must sum to 1.0");

    std::cout << "[PASS] test_top_k_default_and_custom\n";
}

void test_min_p_filtering() {
    // Softmax at T=1.0 for logits [5.0, 4.0, 2.0, 0.0]:
    // exp: [148.413, 54.598, 7.389, 1.0] -> sum = 211.400
    // probs: [0.7020, 0.2583, 0.0350, 0.0047]
    // With min_p = 0.10 -> threshold = 0.07020 -> keeps only tokens 0 and 1.
    const std::vector<float> logits = {5.0f, 4.0f, 2.0f, 0.0f};
    SamplerConfig cfg;
    cfg.temperature = 1.0f;
    cfg.top_k = 256;
    cfg.top_p = 1.0f;
    cfg.min_p = 0.10f;

    const auto cands = LosslessSampler::compute_candidates(logits, {}, cfg);
    check(cands.size() == 2, "min_p=0.10 must retain exactly 2 tokens");
    check(cands[0].id == 0 && cands[1].id == 1, "min_p retained token ids mismatch");

    double prob_sum = 0.0;
    for (const auto& c : cands) {
        prob_sum += c.prob;
    }
    check(std::fabs(prob_sum - 1.0) < 1e-5, "min_p re-normalized probabilities must sum to 1.0");

    // Verify sampled tokens never include filtered tokens 2 or 3.
    std::mt19937_64 rng(42);
    for (int i = 0; i < 1000; ++i) {
        const int32_t tok = LosslessSampler::sample(logits, {}, cfg, rng);
        check(tok == 0 || tok == 1, "min_p sampled a filtered-out token");
    }

    std::cout << "[PASS] test_min_p_filtering\n";
}

void test_top_p_truncation() {
    // Logits chosen so probabilities at T=1.0 are approximately [0.50, 0.30, 0.15, 0.05].
    const std::vector<float> logits = {
        std::log(0.50f), std::log(0.30f), std::log(0.15f), std::log(0.05f)};
    SamplerConfig cfg;
    cfg.temperature = 1.0f;
    cfg.top_k = 256;
    cfg.min_p = 0.0f;
    cfg.top_p = 0.75f;  // cumsum: 0.50 -> 0.80 >= 0.75 => keep tokens 0 and 1.

    const auto cands = LosslessSampler::compute_candidates(logits, {}, cfg);
    check(cands.size() == 2, "top_p=0.75 must truncate to 2 tokens");
    check(cands[0].id == 0 && cands[1].id == 1, "top_p retained token ids mismatch");
    check(std::fabs(cands[0].prob - 0.625f) < 1e-4f, "top_p re-normalized p[0] must be 0.625");
    check(std::fabs(cands[1].prob - 0.375f) < 1e-4f, "top_p re-normalized p[1] must be 0.375");

    std::cout << "[PASS] test_top_p_truncation\n";
}

void test_repeat_penalty_and_dry_suppression() {
    // 1) Repeat penalty test (positive and negative logits, window boundary).
    std::vector<float> logits = {4.0f, -2.0f, 3.0f, 3.0f};
    const std::vector<int32_t> history = {3, 0, 1};
    LosslessSampler::apply_repeat_penalty(logits, history, 2.0f, /*repeat_last_n=*/2);
    // Last 2 tokens are {0, 1}; token 3 is outside repeat_last_n=2.
    check(std::fabs(logits[0] - 2.0f) < 1e-6f, "positive logit must be divided by repeat_penalty");
    check(std::fabs(logits[1] - (-4.0f)) < 1e-6f, "negative logit must be multiplied by repeat_penalty");
    check(std::fabs(logits[2] - 3.0f) < 1e-6f, "unseen token must not be penalized");
    check(std::fabs(logits[3] - 3.0f) < 1e-6f, "token outside repeat_last_n must not be penalized");

    // 2) DRY n-gram penalty test.
    // History ends with [10, 20, 30] which appeared earlier followed by 40 (match_len = 3),
    // and [30] appeared earlier followed by 50 (match_len = 1 < dry_allowed_length=2).
    const std::vector<int32_t> dry_history = {
        30, 50, 7, 10, 20, 30, 40, 8, 9, 10, 20, 30};
    std::vector<float> dry_logits(64, 5.0f);
    const float dry_mult = 0.8f;
    const float dry_base = 1.75f;
    const int dry_allowed = 2;

    LosslessSampler::apply_dry_penalty(
        dry_logits, dry_history, dry_mult, dry_base, dry_allowed, 256);

    // Token 40 had match_len=3 -> penalty = 0.8 * 1.75^(3 - 2) = 1.4
    const float expected_40 = 5.0f - (dry_mult * std::pow(dry_base, 1.0f));
    check(std::fabs(dry_logits[40] - expected_40) < 1e-5f,
          "DRY penalty for 3-gram continuation token 40 mismatch");
    // Token 50 had match_len=1 < dry_allowed_length=2 -> no penalty
    check(std::fabs(dry_logits[50] - 5.0f) < 1e-6f,
          "DRY must not penalize match shorter than dry_allowed_length");
    // Unrelated token 12 -> no penalty
    check(std::fabs(dry_logits[12] - 5.0f) < 1e-6f,
          "DRY must not penalize unrelated tokens");

    // Verify end-to-end sampling strongly suppresses repeated continuation token 40.
    SamplerConfig cfg;
    cfg.temperature = 0.0f;  // greedy check after DRY
    cfg.dry_multiplier = 1.0f;
    cfg.dry_base = 2.0f;
    cfg.dry_allowed_length = 2;
    std::vector<float> e2e_logits(64, 0.0f);
    e2e_logits[40] = 5.0f;  // would win without DRY, penalized by 1.0 * 2^1 = 2.0 -> 3.0
    e2e_logits[41] = 4.0f;  // wins after DRY suppresses 40
    std::mt19937_64 rng(7);
    const int32_t chosen = LosslessSampler::sample(e2e_logits, dry_history, cfg, rng);
    check(chosen == 41, "DRY suppression should cause alternative token 41 to win");

    std::cout << "[PASS] test_repeat_penalty_and_dry_suppression\n";
}

void test_speculative_all_accept_and_forced_reject() {
    std::mt19937_64 rng(12345);

    // 1) Identical p == q across K=3 steps -> all K draft tokens must be accepted,
    //    and bonus token sampled from p_{K+1} (concentrated on token 3).
    const std::vector<float> p = {0.25f, 0.25f, 0.25f, 0.25f};
    const std::vector<float> bonus_p = {0.0f, 0.0f, 0.0f, 1.0f};
    const std::vector<int32_t> draft_tokens = {0, 1, 2};
    const std::vector<std::vector<float>> draft_probs = {p, p, p};
    const std::vector<std::vector<float>> target_probs = {p, p, p, bonus_p};

    const SpeculativeResult res =
        LosslessSampler::speculative_verify_probs(draft_tokens, draft_probs, target_probs, rng);
    check(res.all_accepted, "identical p==q must accept all K draft tokens");
    check(res.num_accepted == 3, "num_accepted must be 3");
    check(res.rejected_index == -1, "rejected_index must be -1 on full accept");
    check(res.tokens.size() == 4, "all-accepted output must contain K+1 tokens");
    check(res.tokens[0] == 0 && res.tokens[1] == 1 && res.tokens[2] == 2 && res.tokens[3] == 3,
          "all-accepted tokens + bonus token mismatch");

    // 2) Forced reject at j=1 where p_1(draft_1) == 0 -> must accept token 0,
    //    reject token 1, and resample from norm(max(0, p_1 - q_1)) which only has mass on token 2.
    const std::vector<float> q1 = {0.1f, 0.9f, 0.0f, 0.0f};
    const std::vector<float> p1 = {0.1f, 0.0f, 0.9f, 0.0f};
    const std::vector<std::vector<float>> draft_probs_rej = {p, q1, p};
    const std::vector<std::vector<float>> target_probs_rej = {p, p1, p, bonus_p};

    const SpeculativeResult rej = LosslessSampler::speculative_verify_probs(
        draft_tokens, draft_probs_rej, target_probs_rej, rng);
    check(!rej.all_accepted, "forced reject must set all_accepted=false");
    check(rej.num_accepted == 1, "forced reject at j=1 must accept 1 token");
    check(rej.rejected_index == 1, "rejected_index must be 1");
    check(rej.tokens.size() == 2, "reject at j=1 must return 2 tokens (prefix + resampled)");
    check(rej.tokens[0] == 0 && rej.tokens[1] == 2, "resampled token must come from residual");

    std::cout << "[PASS] test_speculative_all_accept_and_forced_reject\n";
}

void test_monte_carlo_lossless_equivalence() {
    // Strongly mismatched target p and draft q over V=10 tokens:
    // - Token 0, 1: q >> p (frequent rejections)
    // - Token 2, 3, 4: p >> q (residual mass)
    // - Token 5: q == 0, p > 0 (zero-support draft token recovered strictly via residual)
    // - Token 6..9: mixed ratios
    const std::vector<float> p = {
        0.04f, 0.06f, 0.22f, 0.18f, 0.12f, 0.08f, 0.10f, 0.09f, 0.06f, 0.05f};
    const std::vector<float> q = {
        0.30f, 0.25f, 0.05f, 0.04f, 0.06f, 0.00f, 0.12f, 0.08f, 0.07f, 0.03f};
    const std::vector<float> bonus_p = p;

    constexpr int kTrials = 50000;
    const size_t V = p.size();
    std::vector<int> direct_counts(V, 0);
    std::vector<int> spec_counts(V, 0);

    std::mt19937_64 rng_direct(20261210ULL);
    std::mt19937_64 rng_spec(987654321ULL);

    const std::vector<std::vector<float>> draft_probs = {q};
    const std::vector<std::vector<float>> target_probs = {p, bonus_p};

    for (int t = 0; t < kTrials; ++t) {
        const int32_t d_tok = LosslessSampler::sample_categorical(p, rng_direct);
        ++direct_counts[static_cast<size_t>(d_tok)];

        const int32_t draft_x = LosslessSampler::sample_categorical(q, rng_spec);
        const SpeculativeResult res = LosslessSampler::speculative_verify_probs(
            {draft_x}, draft_probs, target_probs, rng_spec);
        // First emitted token res.tokens[0] must follow exact target distribution p.
        ++spec_counts[static_cast<size_t>(res.tokens[0])];
    }

    double tvd_direct_vs_spec = 0.0;
    double tvd_spec_vs_exact = 0.0;
    for (size_t i = 0; i < V; ++i) {
        const double p_direct = static_cast<double>(direct_counts[i]) / static_cast<double>(kTrials);
        const double p_spec = static_cast<double>(spec_counts[i]) / static_cast<double>(kTrials);
        tvd_direct_vs_spec += 0.5 * std::fabs(p_direct - p_spec);
        tvd_spec_vs_exact += 0.5 * std::fabs(p_spec - static_cast<double>(p[i]));
    }

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(5)
        << "TVD(direct, spec)=" << tvd_direct_vs_spec
        << ", TVD(spec, exact_p)=" << tvd_spec_vs_exact;

    check(tvd_direct_vs_spec < 0.015, "Monte Carlo TVD(direct, spec) exceeded 0.015: " + oss.str());
    check(tvd_spec_vs_exact < 0.015, "Monte Carlo TVD(spec, exact_p) exceeded 0.015: " + oss.str());

    std::cout << "[PASS] test_monte_carlo_lossless_equivalence (" << oss.str()
              << ", trials=" << kTrials << ")\n";
}

void test_speculative_verify_logits_pipeline() {
    const auto cfg = SamplerConfig::ja_chat();
    const std::vector<int32_t> history = {0, 1};
    const std::vector<float> draft_l0 = {2.0f, 1.5f, 0.5f, -1.0f};
    const std::vector<float> draft_l1 = {0.5f, 2.5f, 1.0f, 0.0f};
    const std::vector<float> target_l0 = {1.8f, 1.6f, 0.7f, -0.5f};
    const std::vector<float> target_l1 = {0.6f, 2.2f, 1.1f, 0.2f};
    const std::vector<float> target_l2 = {0.1f, 0.2f, 3.0f, 0.4f};

    std::mt19937_64 rng(777);
    const auto res = LosslessSampler::speculative_verify_logits(
        {0, 1},
        {draft_l0, draft_l1},
        {target_l0, target_l1, target_l2},
        history,
        cfg,
        rng);

    check(!res.tokens.empty() && res.tokens.size() <= 3,
          "speculative_verify_logits must return between 1 and K+1 tokens");
    for (int32_t tid : res.tokens) {
        check(tid >= 0 && tid < 4, "emitted token id out of vocab bounds");
    }

    std::cout << "[PASS] test_speculative_verify_logits_pipeline\n";
}

}  // namespace

int main() {
    // Zero must have defined behavior as in C++20 countr_zero; C++17 must compile.
    if (strata::mix::detail::ctz32(0u) != 32u) return 1;
    for (unsigned i = 0; i < 32u; ++i) {
        if (strata::mix::detail::ctz32(1u << i) != i ||
            strata::mix::detail::ctz32(~0u << i) != i) return 1;
    }

    try {
        test_repeat_window_parity();
        test_presets();
        test_exact_greedy_determinism();
        test_top_k_default_and_custom();
        test_min_p_filtering();
        test_top_p_truncation();
        test_repeat_penalty_and_dry_suppression();
        test_speculative_all_accept_and_forced_reject();
        test_monte_carlo_lossless_equivalence();
        test_speculative_verify_logits_pipeline();
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
    std::cout << "ALL C++ TESTS PASSED\n";
    return 0;
}
