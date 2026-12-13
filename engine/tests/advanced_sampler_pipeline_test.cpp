// engine/tests/advanced_sampler_pipeline_test.cpp
// Standalone C++20 unit tests for strata::core::AdvancedSamplerPipeline
// (DRY + Top-N-sigma + Min-P + XTC, zero-alloc scratch, NaN/Inf resilience,
//  greedy bit-exactness, deterministic PRNG, dynamic STRATA_ADV_SAMPLER toggle).

#include "strata/core/advanced_sampler_pipeline.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <set>
#include <string>
#include <vector>

namespace {

int g_tests_passed = 0;
int g_tests_failed = 0;

void check(bool cond, const char* expr, const char* file, int line) {
    if (!cond) {
        std::cerr << "[FAIL] " << file << ":" << line << " -> " << expr << "\n";
        ++g_tests_failed;
    }
}

#define CHECK(expr) check((expr), #expr, __FILE__, __LINE__)

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value != nullptr ? value : "");
#else
    if (value != nullptr) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

struct EnvGuard {
    std::string name;
    bool had_prev = false;
    std::string prev_val;

    explicit EnvGuard(const char* env_name) : name(env_name) {
        if (const char* cur = std::getenv(env_name); cur != nullptr) {
            had_prev = true;
            prev_val = cur;
        }
    }
    ~EnvGuard() {
        if (had_prev) {
            set_env_var(name.c_str(), prev_val.c_str());
        } else {
            set_env_var(name.c_str(), nullptr);
        }
    }
};

// -----------------------------------------------------------------------------
// 1. Dynamic env toggle (STRATA_ADV_SAMPLER): default OFF, never cached
// -----------------------------------------------------------------------------
void test_dynamic_env_toggle() {
    EnvGuard guard("STRATA_ADV_SAMPLER");

    set_env_var("STRATA_ADV_SAMPLER", nullptr);
    CHECK(!strata::core::advanced_sampler_enabled());

    set_env_var("STRATA_ADV_SAMPLER", "0");
    CHECK(!strata::core::advanced_sampler_enabled());

    set_env_var("STRATA_ADV_SAMPLER", "false");
    CHECK(!strata::core::advanced_sampler_enabled());

    set_env_var("STRATA_ADV_SAMPLER", "1");
    CHECK(strata::core::advanced_sampler_enabled());

    set_env_var("STRATA_ADV_SAMPLER", "TRUE");
    CHECK(strata::core::advanced_sampler_enabled());

    set_env_var("STRATA_ADV_SAMPLER", "on");
    CHECK(strata::core::advanced_sampler_enabled());

    set_env_var("STRATA_ADV_SAMPLER", "Yes");
    CHECK(strata::core::advanced_sampler_enabled());

    // Dynamically turn back OFF in the same process.
    set_env_var("STRATA_ADV_SAMPLER", "0");
    CHECK(!strata::core::advanced_sampler_enabled());

    // Verify gated pipeline bypasses DRY when OFF and applies DRY when ON.
    strata::core::AdvancedSamplerConfig cfg{};
    cfg.temperature = 0.0f;  // greedy
    cfg.dry_multiplier = 5.0f;
    cfg.dry_base = 2.0f;
    cfg.dry_allowed_length = 2;
    cfg.dry_penalty_last_n = 64;
    cfg.gate_by_env = true;

    strata::core::AdvancedSamplerPipeline pipe(cfg, 16);
    const std::vector<float> logits = {1.0f, 1.0f, 1.0f, 4.5f, 5.0f, 1.0f};
    const std::vector<int32_t> history = {1, 2, 4, 1, 2};

    strata::core::SamplingStats st{};
    set_env_var("STRATA_ADV_SAMPLER", nullptr);
    int32_t tok_off = pipe.apply_and_sample(logits, history, &st);
    CHECK(st.env_bypassed);
    CHECK(st.dry_penalized_tokens == 0);
    CHECK(tok_off == 4);  // baseline greedy untouched

    set_env_var("STRATA_ADV_SAMPLER", "1");
    int32_t tok_on = pipe.apply_and_sample(logits, history, &st);
    CHECK(!st.env_bypassed);
    CHECK(st.dry_penalized_tokens == 1);
    CHECK(tok_on == 3);  // token 4 penalized by 5.0 -> 0.0 < 4.5

    set_env_var("STRATA_ADV_SAMPLER", "0");
    int32_t tok_off_again = pipe.apply_and_sample(logits, history, &st);
    CHECK(st.env_bypassed);
    CHECK(tok_off_again == 4);

    ++g_tests_passed;
}

// -----------------------------------------------------------------------------
// 2. DRY n-gram loop suppression & exponential scaling
// -----------------------------------------------------------------------------
void test_dry_ngram_suppression_and_scaling() {
    strata::core::AdvancedSamplerConfig cfg{};
    cfg.temperature = 0.0f;
    cfg.dry_multiplier = 2.0f;
    cfg.dry_base = 2.0f;
    cfg.dry_allowed_length = 2;
    cfg.dry_penalty_last_n = 64;

    strata::core::AdvancedSamplerPipeline pipe(cfg, 16);

    // Match length 3: suffix [1, 2, 3] previously followed by 4.
    // Expected penalty on token 4: 2.0 * 2.0^(3 - 2) = 4.0.
    // Token 4 logit: 10.0 -> 6.0; Token 5 logit: 7.0 -> wins.
    const std::vector<float> logits = {0.0f, 0.0f, 0.0f, 0.0f, 10.0f, 7.0f, 0.0f};
    const std::vector<int32_t> history = {1, 2, 3, 4, 9, 1, 2, 3};

    strata::core::SamplingStats st{};
    const int32_t tok = pipe.apply_and_sample(logits, history, &st);
    CHECK(st.dry_penalized_tokens == 1);
    CHECK(tok == 5);
    CHECK(std::fabs(pipe.scratch().logits[4] - 6.0f) < 1e-4f);

    // Match length 1 (< dry_allowed_length=2): should NOT penalize.
    const std::vector<int32_t> short_hist = {9, 3, 4, 8, 3};
    const int32_t tok_short = pipe.apply_and_sample(logits, short_hist, &st);
    CHECK(st.dry_penalized_tokens == 0);
    CHECK(tok_short == 4);

    // Window truncation: match outside dry_penalty_last_n=4 is ignored.
    cfg.dry_penalty_last_n = 4;
    pipe.set_config(cfg);
    const std::vector<int32_t> old_hist = {1, 2, 4, 8, 8, 8, 1, 2};
    const int32_t tok_window = pipe.apply_and_sample(logits, old_hist, &st);
    CHECK(st.dry_penalized_tokens == 0);
    CHECK(tok_window == 4);

    ++g_tests_passed;
}

// -----------------------------------------------------------------------------
// 3. DRY sequence-breaker stop (Code / JA punctuation)
// -----------------------------------------------------------------------------
void test_dry_sequence_breakers() {
    constexpr int32_t kJaPeriod = 100;   // 「。」
    constexpr int32_t kSemicolon = 101;  // ';'

    strata::core::AdvancedSamplerConfig cfg{};
    cfg.temperature = 0.0f;
    cfg.dry_multiplier = 10.0f;
    cfg.dry_base = 2.0f;
    cfg.dry_allowed_length = 2;
    cfg.dry_penalty_last_n = 64;
    cfg.dry_sequence_breakers = {kJaPeriod, kSemicolon};

    strata::core::AdvancedSamplerPipeline pipe(cfg, 128);
    std::vector<float> logits(128, 0.0f);
    logits[4] = 8.0f;
    logits[5] = 6.0f;

    // Breaker placed immediately before matching tail token 3:
    // [..., 2, kJaPeriod, 3, 4, ..., 2, kJaPeriod, 3]
    // Suffix match must stop at kJaPeriod, yielding match_len=1 (< 2) -> NO penalty.
    const std::vector<int32_t> hist_ja = {2, kJaPeriod, 3, 4, 9, 2, kJaPeriod, 3};
    strata::core::SamplingStats st{};
    const int32_t tok_ja = pipe.apply_and_sample(logits, hist_ja, &st);
    CHECK(st.dry_penalized_tokens == 0);
    CHECK(tok_ja == 4);

    // If the most recent token itself is a sequence breaker, DRY must be a no-op.
    const std::vector<int32_t> hist_end_brk = {1, 2, kSemicolon, 4, 1, 2, kSemicolon};
    const int32_t tok_end = pipe.apply_and_sample(logits, hist_end_brk, &st);
    CHECK(st.dry_penalized_tokens == 0);
    CHECK(tok_end == 4);

    ++g_tests_passed;
}

// -----------------------------------------------------------------------------
// 4. Top-N-sigma cutoff accuracy & temperature invariance
// -----------------------------------------------------------------------------
void test_top_nsigma_accuracy_and_temp_invariance() {
    // Logits: {10, 8, 2, 0} -> mean = 5.0, variance = (25 + 9 + 9 + 25)/4 = 17.0,
    // stddev = sqrt(17.0) ~= 4.1231056.
    // With top_nsigma = 1.0: cutoff = 10.0 - 4.1231056 = 5.8768944.
    // Surviving logits: 10.0 (id 0) and 8.0 (id 1); removed: 2.0 (id 2) and 0.0 (id 3).
    const std::vector<float> logits = {10.0f, 8.0f, 2.0f, 0.0f};
    const float expected_std = std::sqrt(17.0f);
    const float expected_cutoff = 10.0f - expected_std;

    strata::core::AdvancedSamplerConfig cfg{};
    cfg.temperature = 1.0f;
    cfg.top_nsigma = 1.0f;
    cfg.seed = 42;

    strata::core::AdvancedSamplerPipeline pipe(cfg, 8);
    strata::core::SamplingStats st{};

    for (int iter = 0; iter < 50; ++iter) {
        const int32_t tok = pipe.apply_and_sample(logits, {}, &st);
        CHECK(tok == 0 || tok == 1);
        CHECK(st.top_nsigma_removed == 2);
        CHECK(std::fabs(st.top_nsigma_mean - 5.0f) < 1e-4f);
        CHECK(std::fabs(st.top_nsigma_stddev - expected_std) < 1e-4f);
        CHECK(std::fabs(st.top_nsigma_cutoff - expected_cutoff) < 1e-4f);
    }

    // Temperature invariance: cutoff & removed count must be identical at T=0.25 and T=4.0.
    for (float temp : {0.25f, 4.0f}) {
        cfg.temperature = temp;
        pipe.set_config(cfg);
        const int32_t tok = pipe.apply_and_sample(logits, {}, &st);
        CHECK(tok == 0 || tok == 1);
        CHECK(st.top_nsigma_removed == 2);
        CHECK(std::fabs(st.top_nsigma_cutoff - expected_cutoff) < 1e-4f);
    }

    ++g_tests_passed;
}

// -----------------------------------------------------------------------------
// 5. Min-P relative floor & min_keep safety
// -----------------------------------------------------------------------------
void test_min_p_floor_and_min_keep() {
    // Logits at T=1.0: exp(4)=54.6, exp(3)=20.09, exp(0)=1.0, exp(-2)=0.135
    // Relative to max_prob: tok0=1.0, tok1=0.368, tok2=0.0183, tok3=0.0025.
    // With min_p = 0.20f, only tok0 and tok1 satisfy prob >= 0.20 * max_prob.
    const std::vector<float> logits = {4.0f, 3.0f, 0.0f, -2.0f};

    strata::core::AdvancedSamplerConfig cfg{};
    cfg.temperature = 1.0f;
    cfg.min_p = 0.20f;
    cfg.min_keep = 1;
    cfg.seed = 12345;

    strata::core::AdvancedSamplerPipeline pipe(cfg, 8);
    strata::core::SamplingStats st{};
    std::set<int32_t> seen;
    for (int i = 0; i < 200; ++i) {
        const int32_t tok = pipe.apply_and_sample(logits, {}, &st);
        CHECK(st.min_p_kept == 2);
        CHECK(tok == 0 || tok == 1);
        seen.insert(tok);
    }
    CHECK(seen.count(0) == 1 && seen.count(1) == 1);

    // min_keep safety: even with min_p = 0.99f (stricter than all non-top tokens),
    // min_keep = 3 must keep top-3 candidates.
    cfg.min_p = 0.99f;
    cfg.min_keep = 3;
    pipe.set_config(cfg);
    (void)pipe.apply_and_sample(logits, {}, &st);
    CHECK(st.min_p_kept == 3);

    // min_keep = 0 must still clamp safely to >= 1.
    cfg.min_keep = 0;
    pipe.set_config(cfg);
    const int32_t tok_safe = pipe.apply_and_sample(logits, {}, &st);
    CHECK(st.min_p_kept == 1);
    CHECK(tok_safe == 0);

    ++g_tests_passed;
}

// -----------------------------------------------------------------------------
// 6. XTC cliché exclusion & fallback safety
// -----------------------------------------------------------------------------
void test_xtc_exclusion_and_fallback() {
    // Dominant cliché token 0 (~0.88), token 1 (~0.09), token 2 (~0.03).
    const std::vector<float> logits = {3.0f, 0.7f, -0.4f};

    strata::core::AdvancedSamplerConfig cfg{};
    cfg.temperature = 1.0f;
    cfg.xtc_probability = 1.0f;
    cfg.xtc_threshold = 0.50f;
    cfg.seed = 777;

    strata::core::AdvancedSamplerPipeline pipe(cfg, 8);
    strata::core::SamplingStats st{};
    for (int i = 0; i < 100; ++i) {
        const int32_t tok = pipe.apply_and_sample(logits, {}, &st);
        CHECK(st.xtc_triggered);
        CHECK(st.xtc_removed == 1);
        CHECK(tok == 1 || tok == 2);  // cliché token 0 always excluded
    }

    // Fallback safety: all candidates exceed xtc_threshold -> must keep last surviving candidate.
    const std::vector<float> two_logits = {2.0f, 1.5f};  // probs ~ 0.622, 0.378
    cfg.xtc_threshold = 0.20f;
    pipe.set_config(cfg);
    const int32_t fallback_tok = pipe.apply_and_sample(two_logits, {}, &st);
    CHECK(st.xtc_triggered);
    CHECK(st.xtc_removed == 1);
    CHECK(fallback_tok == 1);  // last surviving candidate preserved

    // Single candidate: XTC must keep it without emptying.
    const std::vector<float> single_logit = {1.0f};
    const int32_t single_tok = pipe.apply_and_sample(single_logit, {}, &st);
    CHECK(single_tok == 0);

    // xtc_probability = 0.0f -> never triggers.
    cfg.xtc_probability = 0.0f;
    pipe.set_config(cfg);
    (void)pipe.apply_and_sample(logits, {}, &st);
    CHECK(!st.xtc_triggered);
    CHECK(st.xtc_removed == 0);

    ++g_tests_passed;
}

// -----------------------------------------------------------------------------
// 7. NaN / +Inf / -Inf logit resilience
// -----------------------------------------------------------------------------
void test_nan_inf_resilience() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    const std::vector<float> dirty_logits = {qnan, pinf, ninf, 3.0f, 2.5f, qnan};

    strata::core::AdvancedSamplerConfig cfg{};
    cfg.temperature = 1.0f;
    cfg.top_nsigma = 1.5f;
    cfg.min_p = 0.05f;
    cfg.xtc_probability = 0.5f;
    cfg.xtc_threshold = 0.4f;
    cfg.seed = 999;

    strata::core::AdvancedSamplerPipeline pipe(cfg, 16);
    strata::core::SamplingStats st{};
    for (int i = 0; i < 50; ++i) {
        const int32_t tok = pipe.apply_and_sample(dirty_logits, {}, &st);
        CHECK(st.sanitized_nonfinite == 4);
        CHECK(tok == 3 || tok == 4);
    }

    // All non-finite degenerate input -> deterministic safe token 0.
    const std::vector<float> all_bad = {qnan, pinf, ninf};
    const int32_t deg_tok = pipe.apply_and_sample(all_bad, {}, &st);
    CHECK(st.sanitized_nonfinite == 3);
    CHECK(deg_tok == 0);

    // Empty input -> -1.
    const std::vector<float> empty_logits;
    CHECK(pipe.apply_and_sample(empty_logits, {}, &st) == -1);

    ++g_tests_passed;
}

// -----------------------------------------------------------------------------
// 8. Greedy bit-exactness & deterministic seeded PRNG
// -----------------------------------------------------------------------------
void test_greedy_and_determinism() {
    // Ties broken deterministically by lowest token ID.
    const std::vector<float> tie_logits = {1.0f, 5.0f, 5.0f, 2.0f};
    strata::core::AdvancedSamplerConfig greedy_cfg{};
    greedy_cfg.temperature = 0.0f;
    greedy_cfg.top_nsigma = 0.5f;
    greedy_cfg.min_p = 0.5f;
    greedy_cfg.xtc_probability = 1.0f;

    strata::core::AdvancedSamplerPipeline greedy_pipe(greedy_cfg, 8);
    strata::core::SamplingStats st{};
    CHECK(greedy_pipe.apply_and_sample(tie_logits, {}, &st) == 1);
    CHECK(st.greedy_fast_path);
    CHECK(!st.xtc_triggered);

    // Negative temperature also triggers greedy fast-path.
    greedy_cfg.temperature = -0.5f;
    greedy_pipe.set_config(greedy_cfg);
    CHECK(greedy_pipe.apply_and_sample(tie_logits, {}, &st) == 1);
    CHECK(st.greedy_fast_path);

    // Deterministic seeded stochastic sequence repeatability.
    strata::core::AdvancedSamplerConfig stoch_cfg{};
    stoch_cfg.temperature = 0.9f;
    stoch_cfg.top_nsigma = 1.5f;
    stoch_cfg.min_p = 0.05f;
    stoch_cfg.xtc_probability = 0.3f;
    stoch_cfg.xtc_threshold = 0.25f;
    stoch_cfg.seed = 0xCAFEBABE12345678ULL;

    strata::core::AdvancedSamplerPipeline pipe_a(stoch_cfg, 16);
    strata::core::AdvancedSamplerPipeline pipe_b(stoch_cfg, 16);

    const std::vector<float> logits = {2.1f, 2.0f, 1.9f, 1.8f, 1.5f, 1.0f, 0.2f, -1.0f};
    std::vector<int32_t> seq_a;
    std::vector<int32_t> seq_b;
    for (int i = 0; i < 64; ++i) {
        seq_a.push_back(pipe_a.apply_and_sample(logits));
        seq_b.push_back(pipe_b.apply_and_sample(logits));
    }
    CHECK(seq_a == seq_b);

    // Different seed produces a different sequence.
    stoch_cfg.seed = 0xDEADBEEF87654321ULL;
    strata::core::AdvancedSamplerPipeline pipe_c(stoch_cfg, 16);
    std::vector<int32_t> seq_c;
    for (int i = 0; i < 64; ++i) {
        seq_c.push_back(pipe_c.apply_and_sample(logits));
    }
    CHECK(seq_a != seq_c);

    ++g_tests_passed;
}

// -----------------------------------------------------------------------------
// 9. Zero-allocation scratch buffer reuse & full composable pipeline
// -----------------------------------------------------------------------------
void test_zero_alloc_and_full_pipeline() {
    constexpr size_t kVocab = 256;
    strata::core::AdvancedSamplerConfig cfg{};
    cfg.temperature = 0.8f;
    cfg.dry_multiplier = 0.8f;
    cfg.dry_base = 1.75f;
    cfg.dry_allowed_length = 2;
    cfg.dry_penalty_last_n = 128;
    cfg.dry_sequence_breakers = {10, 13, 46};
    cfg.top_nsigma = 1.5f;
    cfg.min_p = 0.05f;
    cfg.min_keep = 2;
    cfg.xtc_probability = 0.25f;
    cfg.xtc_threshold = 0.30f;
    cfg.seed = 20261212ULL;

    strata::core::AdvancedSamplerPipeline pipe(cfg, kVocab);

    std::vector<float> logits(kVocab, -2.0f);
    for (size_t i = 0; i < 12; ++i) {
        logits[i] = 4.0f - static_cast<float>(i) * 0.25f;
    }

    // Warm up once, then snapshot scratch capacities & data pointers.
    std::vector<int32_t> history = {1, 2, 3, 4, 1, 2, 3};
    (void)pipe.apply_and_sample(logits, history);

    const float* logits_ptr = pipe.scratch().logits.data();
    const size_t logits_cap = pipe.scratch().logits.capacity();
    const size_t cand_cap = pipe.scratch().candidates.capacity();
    const size_t dry_cap = pipe.scratch().dry_max_match.capacity();

    strata::core::SamplingStats st{};
    for (int step = 0; step < 100; ++step) {
        const int32_t tok = pipe.apply_and_sample(logits, history, &st);
        CHECK(tok >= 0 && static_cast<size_t>(tok) < kVocab);
        CHECK(pipe.scratch().logits.data() == logits_ptr);
        CHECK(pipe.scratch().logits.capacity() == logits_cap);
        CHECK(pipe.scratch().candidates.capacity() == cand_cap);
        CHECK(pipe.scratch().dry_max_match.capacity() == dry_cap);
        history.push_back(tok);
    }

    ++g_tests_passed;
}

// -----------------------------------------------------------------------------
// 10. Adversarial regressions (NaN temperature, +Inf top_nsigma/DRY, env_gated immutability)
// -----------------------------------------------------------------------------
void test_adversarial_regressions() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();

    // (a) NaN temperature must route cleanly to greedy fast-path without running Top-N-sigma.
    {
        strata::core::AdvancedSamplerConfig cfg{};
        cfg.temperature = qnan;
        cfg.top_nsigma = 1.0f;
        cfg.xtc_probability = 1.0f;
        strata::core::AdvancedSamplerPipeline pipe(cfg, 8);
        const std::vector<float> logits = {1.0f, 4.0f, 2.0f, 0.0f};
        strata::core::SamplingStats st{};
        const int32_t tok = pipe.apply_and_sample(logits, {}, &st);
        CHECK(tok == 1);
        CHECK(st.greedy_fast_path);
        CHECK(st.top_nsigma_removed == 0);
        CHECK(!st.xtc_triggered);
    }

    // (b) +Inf top_nsigma on uniform logits must NOT produce NaN cutoff (Inf * 0 == NaN).
    {
        strata::core::AdvancedSamplerConfig cfg{};
        cfg.temperature = 1.0f;
        cfg.top_nsigma = pinf;
        strata::core::AdvancedSamplerPipeline pipe(cfg, 8);
        const std::vector<float> uniform_logits = {2.0f, 2.0f, 2.0f, 2.0f};
        strata::core::SamplingStats st{};
        const int32_t tok = pipe.apply_and_sample(uniform_logits, {}, &st);
        CHECK(tok >= 0 && tok < 4);
        CHECK(!std::isnan(st.top_nsigma_cutoff));
        CHECK(st.top_nsigma_removed == 0);
    }

    // (c) +Inf dry_multiplier must be ignored safely without corrupting finite logits.
    {
        strata::core::AdvancedSamplerConfig cfg{};
        cfg.temperature = 0.0f;
        cfg.dry_multiplier = pinf;
        cfg.dry_allowed_length = 2;
        strata::core::AdvancedSamplerPipeline pipe(cfg, 8);
        const std::vector<float> logits = {0.0f, 0.0f, 0.0f, 5.0f, 1.0f};
        const std::vector<int32_t> hist = {1, 2, 3, 1, 2};
        strata::core::SamplingStats st{};
        const int32_t tok = pipe.apply_and_sample(logits, hist, &st);
        CHECK(st.dry_penalized_tokens == 0);
        CHECK(tok == 3);
    }

    // (d) apply_and_sample_env_gated must not mutate config().gate_by_env.
    {
        EnvGuard guard("STRATA_ADV_SAMPLER");
        set_env_var("STRATA_ADV_SAMPLER", nullptr);
        strata::core::AdvancedSamplerConfig cfg{};
        cfg.temperature = 0.0f;
        cfg.dry_multiplier = 5.0f;
        cfg.gate_by_env = false;
        strata::core::AdvancedSamplerPipeline pipe(cfg, 8);
        const std::vector<float> logits = {1.0f, 1.0f, 1.0f, 4.5f, 5.0f};
        const std::vector<int32_t> hist = {1, 2, 4, 1, 2};
        strata::core::SamplingStats st{};
        const int32_t tok = pipe.apply_and_sample_env_gated(logits, hist, &st);
        CHECK(st.env_bypassed);
        CHECK(tok == 4);
        CHECK(!pipe.config().gate_by_env);
    }

    ++g_tests_passed;
}

}  // namespace

int main() {
    test_dynamic_env_toggle();
    test_dry_ngram_suppression_and_scaling();
    test_dry_sequence_breakers();
    test_top_nsigma_accuracy_and_temp_invariance();
    test_min_p_floor_and_min_keep();
    test_xtc_exclusion_and_fallback();
    test_nan_inf_resilience();
    test_greedy_and_determinism();
    test_zero_alloc_and_full_pipeline();
    test_adversarial_regressions();

    if (g_tests_failed > 0) {
        std::cerr << "FAILED: " << g_tests_failed << " assertion(s) failed.\n";
        return 1;
    }
    std::cout << "ALL " << g_tests_passed << " TEST SUITES PASSED.\n";
    return 0;
}
