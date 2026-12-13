// engine/tests/speculative_cascade_router_test.cpp
//
// Standalone C++20 unit test suite for Pack 23 Lane 4 (Track B: SOTA Import):
//   3-Tier Speculative Cascade Router (N-gram/Lookahead -> MTP/EAGLE-3 -> Target).

#include "strata/core/speculative_cascade_router.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string_view>

namespace {

using namespace strata::core;

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) {
        ::unsetenv(name);
    } else {
        ::setenv(name, value, 1);
    }
#endif
}

bool approx_eq(double a, double b, double eps = 1e-6) {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= eps;
}

// ---------------------------------------------------------------------------
// Test 1: Dynamic env toggle STRATA_SPEC_CASCADE_ROUTER (default OFF, uncached)
// ---------------------------------------------------------------------------
void test_dynamic_env_toggle() {
    set_env_var(kEnvSpecCascadeRouter, nullptr);
    CHECK(!spec_cascade_router_enabled());

    set_env_var(kEnvSpecCascadeRouter, "1");
    CHECK(spec_cascade_router_enabled());

    set_env_var(kEnvSpecCascadeRouter, "0");
    CHECK(!spec_cascade_router_enabled());

    set_env_var(kEnvSpecCascadeRouter, "");
    CHECK(!spec_cascade_router_enabled());

    set_env_var(kEnvSpecCascadeRouter, "true");
    CHECK(!spec_cascade_router_enabled());

    set_env_var(kEnvSpecCascadeRouter, "yes");
    CHECK(!spec_cascade_router_enabled());

    // Re-enable dynamically to prove it is NEVER static-const cached.
    set_env_var(kEnvSpecCascadeRouter, "1");
    CHECK(spec_cascade_router_enabled());

    // Verify select_tier_if_enabled respects dynamic env state without mutating telemetry when OFF.
    SpeculativeCascadeRouter router;
    const SpecCascadeStepInput hit_input{
        .ngram_match_available = true,
        .ngram_match_len = 5u,
        .mtp_eagle_available = true,
    };

    set_env_var(kEnvSpecCascadeRouter, "0");
    const SpecCascadeDecision off_dec =
        router.select_tier_if_enabled(hit_input, SpecCascadeTier::DirectAutoregressive);
    CHECK(off_dec.tier == SpecCascadeTier::DirectAutoregressive);
    CHECK(off_dec.reason == SpecCascadeReason::RouterDisabled);
    CHECK(!off_dec.is_probe);
    CHECK(router.telemetry().total_decisions == 0u);

    set_env_var(kEnvSpecCascadeRouter, "1");
    const SpecCascadeDecision on_dec =
        router.select_tier_if_enabled(hit_input, SpecCascadeTier::DirectAutoregressive);
    CHECK(on_dec.tier == SpecCascadeTier::ZeroCostNgramLookahead);
    CHECK(on_dec.reason != SpecCascadeReason::RouterDisabled);
    CHECK(router.telemetry().total_decisions == 1u);

    set_env_var(kEnvSpecCascadeRouter, nullptr);
    CHECK(!spec_cascade_router_enabled());
}

// ---------------------------------------------------------------------------
// Test 2: Tier 0 (ZeroCostNgramLookahead) wins on repetitive code/JSON
// ---------------------------------------------------------------------------
void test_tier0_wins_on_repetitive_code_json() {
    SpecCascadeConfig cfg;
    cfg.ema_alpha = 0.30;
    cfg.min_speedup_threshold = 1.05;
    SpeculativeCascadeRouter router(cfg);

    // Seed baseline Tier 2 (DirectAutoregressive): 1.0 tok / 10,000 us (100 tok/s)
    for (int i = 0; i < 6; ++i) {
        CHECK(router.record_tier_outcome(SpecCascadeTier::DirectAutoregressive, 1.0, 10000.0));
    }
    // Seed Tier 1 (MTP/EAGLE-3): ~2.5 tok / 12,000 us (~2.08x speedup)
    for (int i = 0; i < 6; ++i) {
        CHECK(router.record_tier_outcome(SpecCascadeTier::FastMtpEagleDraft, 2.5, 12000.0));
    }
    // Seed Tier 0 (N-gram/Lookahead on repetitive JSON): ~5.5 tok / 10,400 us (~5.29x speedup)
    for (int i = 0; i < 8; ++i) {
        CHECK(router.record_tier_outcome(SpecCascadeTier::ZeroCostNgramLookahead, 5.5, 10400.0));
    }

    // Verify exact expected throughput E[accepted_tokens] / E[step_time_us].
    const auto& s0 = router.tier_stats(SpecCascadeTier::ZeroCostNgramLookahead);
    const double expected_tpu0 = s0.ema_accepted_tokens / s0.ema_step_time_us;
    CHECK(approx_eq(router.expected_throughput_tok_per_us(SpecCascadeTier::ZeroCostNgramLookahead),
                    expected_tpu0, 1e-12));
    CHECK(approx_eq(s0.expected_tokens_per_sec(), expected_tpu0 * 1.0e6, 1e-6));

    const double sp0 = router.expected_speedup(SpecCascadeTier::ZeroCostNgramLookahead);
    const double sp1 = router.expected_speedup(SpecCascadeTier::FastMtpEagleDraft);
    const double sp2 = router.expected_speedup(SpecCascadeTier::DirectAutoregressive);
    CHECK(sp0 > 4.5);
    CHECK(sp1 > 1.8 && sp1 < sp0);
    CHECK(approx_eq(sp2, 1.0, 1e-12));

    // On repetitive JSON with N-gram hits, Tier 0 must win consistently.
    const SpecCascadeStepInput json_hit{
        .ngram_match_available = true,
        .ngram_match_len = 6u,
        .mtp_eagle_available = true,
    };
    for (int step = 0; step < 10; ++step) {
        const SpecCascadeDecision d = router.select_tier(json_hit);
        CHECK(d.tier == SpecCascadeTier::ZeroCostNgramLookahead);
        CHECK(d.expected_speedup_vs_tier2 > 4.5);
        CHECK(!d.is_probe);
    }
    CHECK(router.telemetry().tier_selections[0] == 10u);
    CHECK(std::string_view(spec_cascade_tier_name(SpecCascadeTier::ZeroCostNgramLookahead)) ==
          "ZeroCostNgramLookahead");
}

// ---------------------------------------------------------------------------
// Test 3: Automatic Tier 0 -> Tier 1 fallback on N-gram/Lookahead cache miss
// ---------------------------------------------------------------------------
void test_tier0_to_tier1_fallback_on_cache_miss() {
    SpecCascadeConfig cfg;
    cfg.min_ngram_match_len = 2u;
    cfg.hysteresis_cooldown_steps = 4u;
    SpeculativeCascadeRouter router(cfg);

    // Start in Tier 0 with a strong N-gram match.
    const SpecCascadeStepInput hit{
        .ngram_match_available = true,
        .ngram_match_len = 4u,
        .mtp_eagle_available = true,
    };
    const SpecCascadeDecision d0 = router.select_tier(hit);
    CHECK(d0.tier == SpecCascadeTier::ZeroCostNgramLookahead);

    // Cache miss -> immediate fallback to Tier 1 (MTP/EAGLE-3) without waiting for cooldown.
    const SpecCascadeStepInput miss{
        .ngram_match_available = false,
        .ngram_match_len = 0u,
        .mtp_eagle_available = true,
    };
    const SpecCascadeDecision d1 = router.select_tier(miss);
    CHECK(d1.tier == SpecCascadeTier::FastMtpEagleDraft);
    CHECK(d1.reason == SpecCascadeReason::NgramMissFallbackToTier1);
    CHECK(router.telemetry().ngram_miss_fallbacks == 1u);

    // Next step has an N-gram match again -> immediately returns to Tier 0.
    const SpecCascadeDecision d2 = router.select_tier(hit);
    CHECK(d2.tier == SpecCascadeTier::ZeroCostNgramLookahead);

    // Match length below min_ngram_match_len (1 < 2) also triggers fallback to Tier 1.
    const SpecCascadeStepInput short_match{
        .ngram_match_available = true,
        .ngram_match_len = 1u,
        .mtp_eagle_available = true,
    };
    const SpecCascadeDecision d3 = router.select_tier(short_match);
    CHECK(d3.tier == SpecCascadeTier::FastMtpEagleDraft);
    CHECK(d3.reason == SpecCascadeReason::NgramMissFallbackToTier1);
    CHECK(router.telemetry().ngram_miss_fallbacks == 2u);
}

// ---------------------------------------------------------------------------
// Test 4: Hysteresis cooldown & margin prevent tier-flapping
// ---------------------------------------------------------------------------
void test_hysteresis_prevents_tier_flapping() {
    SpecCascadeConfig cfg;
    cfg.ema_alpha = 1.0;  // Direct updates for deterministic threshold testing
    cfg.hysteresis_cooldown_steps = 3u;
    cfg.hysteresis_margin = 0.10;  // Require >= 10% throughput advantage to switch
    cfg.min_speedup_threshold = 1.05;
    SpeculativeCascadeRouter router(cfg);

    // Baseline Tier 2: 1.0 tok / 10,000 us
    CHECK(router.record_tier_outcome(SpecCascadeTier::DirectAutoregressive, 1.0, 10000.0));
    // Tier 1 faster initially: 3.0 tok / 10,000 us (3.0x)
    CHECK(router.record_tier_outcome(SpecCascadeTier::FastMtpEagleDraft, 3.0, 10000.0));
    // Tier 0 slightly slower initially: 2.5 tok / 10,000 us (2.5x)
    CHECK(router.record_tier_outcome(SpecCascadeTier::ZeroCostNgramLookahead, 2.5, 10000.0));

    const SpecCascadeStepInput both_avail{
        .ngram_match_available = true,
        .ngram_match_len = 4u,
        .mtp_eagle_available = true,
    };

    // First selection chooses Tier 1 (3.0x > 2.5x) and arms cooldown = 3.
    const SpecCascadeDecision init = router.select_tier(both_avail);
    CHECK(init.tier == SpecCascadeTier::FastMtpEagleDraft);
    CHECK(init.cooldown_remaining == 3u);

    // Now make Tier 0 much faster (4.0x vs 3.0x), but cooldown is still active for 3 steps.
    CHECK(router.record_tier_outcome(SpecCascadeTier::ZeroCostNgramLookahead, 4.0, 10000.0));
    for (int i = 0; i < 3; ++i) {
        const SpecCascadeDecision held = router.select_tier(both_avail);
        CHECK(held.tier == SpecCascadeTier::FastMtpEagleDraft);
        CHECK(held.reason == SpecCascadeReason::HysteresisHold);
    }
    CHECK(router.cooldown_remaining() == 0u);
    CHECK(router.telemetry().hysteresis_holds == 3u);

    // Now reduce Tier 0 advantage to only +5% (3.15x vs 3.0x), which is < 10% hysteresis_margin.
    CHECK(router.record_tier_outcome(SpecCascadeTier::ZeroCostNgramLookahead, 3.15, 10000.0));
    const SpecCascadeDecision margin_held = router.select_tier(both_avail);
    CHECK(margin_held.tier == SpecCascadeTier::FastMtpEagleDraft);
    CHECK(margin_held.reason == SpecCascadeReason::HysteresisHold);

    // Once Tier 0 exceeds the 10% margin (3.6x vs 3.0x = +20%) with cooldown == 0, it switches!
    CHECK(router.record_tier_outcome(SpecCascadeTier::ZeroCostNgramLookahead, 3.6, 10000.0));
    const SpecCascadeDecision switched = router.select_tier(both_avail);
    CHECK(switched.tier == SpecCascadeTier::ZeroCostNgramLookahead);
    CHECK(switched.reason == SpecCascadeReason::HighestThroughput);
    CHECK(switched.cooldown_remaining == 3u);
}

// ---------------------------------------------------------------------------
// Test 5: Demotion to Tier 2 when Tier 1 acceptance collapses + probe recovery
// ---------------------------------------------------------------------------
void test_demotion_to_tier2_and_periodic_probe_recovery() {
    SpecCascadeConfig cfg;
    cfg.ema_alpha = 0.40;
    cfg.probe_recovery_alpha = 0.65;
    cfg.min_speedup_threshold = 1.05;
    cfg.min_samples_before_demote = 3u;
    cfg.probe_interval_steps = 5u;
    cfg.hysteresis_cooldown_steps = 2u;
    SpeculativeCascadeRouter router(cfg);

    // Establish Tier 2 target decode latency: 1.0 tok / 10,000 us.
    for (int i = 0; i < 5; ++i) {
        CHECK(router.record_tier_outcome(SpecCascadeTier::DirectAutoregressive, 1.0, 10000.0));
    }

    const SpecCascadeStepInput no_ngram{
        .ngram_match_available = false,
        .ngram_match_len = 0u,
        .mtp_eagle_available = true,
    };

    // High-entropy creative text: Tier 1 acceptance collapses to 1.0 tok / 13,000 us (~0.77x < 1.05x).
    for (int i = 0; i < 6; ++i) {
        CHECK(router.record_tier_outcome(SpecCascadeTier::FastMtpEagleDraft, 1.0, 13000.0));
    }

    CHECK(router.is_tier1_demoted());
    CHECK(router.expected_speedup(SpecCascadeTier::FastMtpEagleDraft) < cfg.min_speedup_threshold);
    CHECK(router.telemetry().tier2_demotions == 1u);

    // First 4 steps in Tier 2 stay in DirectAutoregressive (probe_interval_steps = 5).
    for (int step = 0; step < 4; ++step) {
        const SpecCascadeDecision d = router.select_tier(no_ngram);
        CHECK(d.tier == SpecCascadeTier::DirectAutoregressive);
        CHECK(d.reason == SpecCascadeReason::DemotedBelowBreakeven);
        CHECK(!d.is_probe);
    }

    // Step 5 triggers periodic probe of Tier 1.
    const SpecCascadeDecision probe1 = router.select_tier(no_ngram);
    CHECK(probe1.tier == SpecCascadeTier::FastMtpEagleDraft);
    CHECK(probe1.reason == SpecCascadeReason::PeriodicProbeRecovery);
    CHECK(probe1.is_probe);
    CHECK(router.is_probe_in_flight());
    CHECK(router.telemetry().probe_attempts == 1u);

    // Probe 1 still sees high-entropy text (1.0 tok / 13,000 us) -> remains demoted in Tier 2.
    CHECK(router.record_tier_outcome(SpecCascadeTier::FastMtpEagleDraft, 1.0, 13000.0));
    CHECK(!router.is_probe_in_flight());
    CHECK(router.is_tier1_demoted());
    CHECK(router.telemetry().probe_recoveries == 0u);

    // Wait another 4 Tier 2 steps, then step 5 emits Probe 2.
    for (int step = 0; step < 4; ++step) {
        const SpecCascadeDecision d = router.select_tier(no_ngram);
        CHECK(d.tier == SpecCascadeTier::DirectAutoregressive);
        CHECK(!d.is_probe);
    }
    const SpecCascadeDecision probe2 = router.select_tier(no_ngram);
    CHECK(probe2.tier == SpecCascadeTier::FastMtpEagleDraft);
    CHECK(probe2.reason == SpecCascadeReason::PeriodicProbeRecovery);
    CHECK(probe2.is_probe);
    CHECK(router.telemetry().probe_attempts == 2u);

    // Domain shifts back to structured code: Probe 2 accepts 3.5 tokens in 12,000 us (~2.92x)!
    CHECK(router.record_tier_outcome(SpecCascadeTier::FastMtpEagleDraft, 3.5, 12000.0));
    CHECK(!router.is_probe_in_flight());
    CHECK(!router.is_tier1_demoted());
    CHECK(router.expected_speedup(SpecCascadeTier::FastMtpEagleDraft) >= cfg.min_speedup_threshold);
    CHECK(router.telemetry().probe_recoveries == 1u);

    // Subsequent decode steps route to Tier 1 normally (not a probe).
    const SpecCascadeDecision recovered = router.select_tier(no_ngram);
    CHECK(recovered.tier == SpecCascadeTier::FastMtpEagleDraft);
    CHECK(!recovered.is_probe);
}

// ---------------------------------------------------------------------------
// Test 6: Full NaN / Inf / zero-latency / negative / overflow safety
// ---------------------------------------------------------------------------
void test_nan_inf_zero_latency_and_overflow_safety() {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();
    const double ninf = -std::numeric_limits<double>::infinity();

    // Poison every floating-point config field with NaN/Inf/negative values.
    SpecCascadeConfig bad_cfg;
    bad_cfg.ema_alpha = qnan;
    bad_cfg.probe_recovery_alpha = pinf;
    bad_cfg.min_speedup_threshold = ninf;
    bad_cfg.hysteresis_margin = qnan;
    bad_cfg.probe_interval_steps = 0u;
    bad_cfg.min_samples_before_demote = 0u;
    bad_cfg.prior_tier0_accepted = ninf;
    bad_cfg.prior_tier0_step_us = 0.0;
    bad_cfg.prior_tier1_accepted = qnan;
    bad_cfg.prior_tier1_step_us = -100.0;
    bad_cfg.prior_tier2_accepted = pinf;
    bad_cfg.prior_tier2_step_us = qnan;

    SpeculativeCascadeRouter router(bad_cfg);
    CHECK(std::isfinite(router.config().ema_alpha) && router.config().ema_alpha > 0.0);
    CHECK(std::isfinite(router.config().min_speedup_threshold) &&
          router.config().min_speedup_threshold >= 1.0);
    CHECK(router.config().probe_interval_steps >= 1u);
    CHECK(router.config().min_samples_before_demote >= 1u);

    const double pre_t1_acc = router.tier_stats(SpecCascadeTier::FastMtpEagleDraft).ema_accepted_tokens;
    const double pre_t1_us = router.tier_stats(SpecCascadeTier::FastMtpEagleDraft).ema_step_time_us;

    // Invalid outcomes must be rejected without mutating EMA stats.
    CHECK(!router.record_tier_outcome(SpecCascadeTier::FastMtpEagleDraft, qnan, 10000.0));
    CHECK(!router.record_tier_outcome(SpecCascadeTier::FastMtpEagleDraft, pinf, 10000.0));
    CHECK(!router.record_tier_outcome(SpecCascadeTier::FastMtpEagleDraft, ninf, 10000.0));
    CHECK(!router.record_tier_outcome(SpecCascadeTier::FastMtpEagleDraft, -1.0, 10000.0));
    CHECK(!router.record_tier_outcome(SpecCascadeTier::FastMtpEagleDraft, 2.0, 0.0));
    CHECK(!router.record_tier_outcome(SpecCascadeTier::FastMtpEagleDraft, 2.0, -50.0));
    CHECK(!router.record_tier_outcome(SpecCascadeTier::FastMtpEagleDraft, 2.0, qnan));
    CHECK(!router.record_tier_outcome(SpecCascadeTier::FastMtpEagleDraft, 2.0, pinf));
    CHECK(!router.record_tier_outcome(static_cast<SpecCascadeTier>(99u), 2.0, 10000.0));

    CHECK(router.telemetry().rejected_invalid_outcomes == 9u);
    CHECK(approx_eq(router.tier_stats(SpecCascadeTier::FastMtpEagleDraft).ema_accepted_tokens,
                    pre_t1_acc, 1e-12));
    CHECK(approx_eq(router.tier_stats(SpecCascadeTier::FastMtpEagleDraft).ema_step_time_us,
                    pre_t1_us, 1e-12));

    // Extreme finite values must clamp cleanly without overflow or Inf/NaN propagation.
    CHECK(router.record_tier_outcome(SpecCascadeTier::ZeroCostNgramLookahead, 1.0e300, 1.0e-300));
    CHECK(router.record_tier_outcome(SpecCascadeTier::DirectAutoregressive, 1.0e300, 1.0e300));

    for (std::size_t i = 0; i < kSpecCascadeTierCount; ++i) {
        const auto tier = static_cast<SpecCascadeTier>(i);
        CHECK(std::isfinite(router.expected_throughput_tok_per_us(tier)));
        CHECK(std::isfinite(router.expected_speedup(tier)));
        CHECK(std::isfinite(router.tier_stats(tier).expected_tokens_per_sec()));
    }

    const SpecCascadeDecision dec = router.select_tier(SpecCascadeStepInput{
        .ngram_match_available = true,
        .ngram_match_len = 3u,
        .mtp_eagle_available = true,
    });
    CHECK(std::isfinite(dec.expected_throughput_tok_per_us));
    CHECK(std::isfinite(dec.expected_speedup_vs_tier2));
    CHECK(std::isfinite(dec.tier0_speedup));
    CHECK(std::isfinite(dec.tier1_speedup));
    CHECK(std::isfinite(dec.tier2_speedup));
}

// ---------------------------------------------------------------------------
// Test 7: Reset and Tier 1 unavailable fallback to Tier 2
// ---------------------------------------------------------------------------
void test_reset_and_tier1_unavailable_fallback() {
    SpeculativeCascadeRouter router;
    CHECK(router.record_tier_outcome(SpecCascadeTier::ZeroCostNgramLookahead, 5.0, 10000.0));
    const SpecCascadeDecision d_miss_no_mtp = router.select_tier(SpecCascadeStepInput{
        .ngram_match_available = false,
        .ngram_match_len = 0u,
        .mtp_eagle_available = false,
    });
    CHECK(d_miss_no_mtp.tier == SpecCascadeTier::DirectAutoregressive);
    CHECK(d_miss_no_mtp.reason == SpecCascadeReason::NgramMissFallbackToTier2);
    CHECK(router.telemetry().total_decisions == 1u);

    router.reset();
    CHECK(router.telemetry().total_decisions == 0u);
    CHECK(router.tier_stats(SpecCascadeTier::ZeroCostNgramLookahead).sample_count == 0u);
    CHECK(!router.is_tier1_demoted());
    CHECK(!router.is_probe_in_flight());
    CHECK(std::string_view(spec_cascade_reason_name(SpecCascadeReason::PeriodicProbeRecovery)) ==
          "PeriodicProbeRecovery");
}

// ---------------------------------------------------------------------------
// Test 8: Adversarial regressions (Tier 2 zero-collapse, warmup deadlock, invalid enums)
// ---------------------------------------------------------------------------
void test_adversarial_regressions() {
    // 1. Tier 2 (DirectAutoregressive) must reject accepted_tokens <= 0.0 so baseline never collapses.
    {
        SpecCascadeConfig cfg;
        cfg.ema_alpha = 1.0;
        SpeculativeCascadeRouter router(cfg);
        CHECK(!router.record_tier_outcome(SpecCascadeTier::DirectAutoregressive, 0.0, 10000.0));
        CHECK(router.telemetry().rejected_invalid_outcomes == 1u);
        CHECK(router.expected_throughput_tok_per_us(SpecCascadeTier::DirectAutoregressive) > 0.0);
        CHECK(router.expected_speedup(SpecCascadeTier::FastMtpEagleDraft) > 1.0);

        // Tiny positive accepted_tokens for Tier 2 clamps to >= 1.0 (matching prior_tier2_accepted floor).
        CHECK(router.record_tier_outcome(SpecCascadeTier::DirectAutoregressive, 1e-300, 10000.0));
        CHECK(router.tier_stats(SpecCascadeTier::DirectAutoregressive).ema_accepted_tokens >= 1.0);
        CHECK(router.expected_throughput_tok_per_us(SpecCascadeTier::DirectAutoregressive) > 0.0);
    }

    // 2. Tier 1 warmup deadlock: 1 bad sample with min_samples_before_demote=3 must NOT deadlock in Tier 2.
    {
        SpecCascadeConfig cfg;
        cfg.ema_alpha = 0.50;
        cfg.min_samples_before_demote = 3u;
        cfg.probe_interval_steps = 4u;
        cfg.min_speedup_threshold = 1.05;
        SpeculativeCascadeRouter router(cfg);

        // Single severe jitter sample drops Tier 1 below threshold, but sample_count (1) < 3.
        CHECK(router.record_tier_outcome(SpecCascadeTier::FastMtpEagleDraft, 0.0, 20000.0));
        CHECK(!router.is_tier1_demoted());

        const SpecCascadeStepInput no_ngram{
            .ngram_match_available = false,
            .ngram_match_len = 0u,
            .mtp_eagle_available = true,
        };
        const SpecCascadeDecision d = router.select_tier(no_ngram);
        CHECK(d.tier == SpecCascadeTier::FastMtpEagleDraft);
    }

    // 3. Bad cold-start prior for Tier 1 (sample_count == 0, s1 < threshold) still probes periodically.
    {
        SpecCascadeConfig cfg;
        cfg.prior_tier1_accepted = 0.5;
        cfg.prior_tier1_step_us = 15000.0;
        cfg.probe_interval_steps = 3u;
        SpeculativeCascadeRouter router(cfg);

        const SpecCascadeStepInput no_ngram{
            .ngram_match_available = false,
            .ngram_match_len = 0u,
            .mtp_eagle_available = true,
        };
        CHECK(router.select_tier(no_ngram).tier == SpecCascadeTier::DirectAutoregressive);
        CHECK(router.select_tier(no_ngram).tier == SpecCascadeTier::DirectAutoregressive);
        const SpecCascadeDecision probe = router.select_tier(no_ngram);
        CHECK(probe.tier == SpecCascadeTier::FastMtpEagleDraft);
        CHECK(probe.is_probe);
        CHECK(probe.reason == SpecCascadeReason::PeriodicProbeRecovery);
    }

    // 4. Invalid SpecCascadeTier enum fails closed (0.0) and negative manual stats return 0.0.
    {
        SpeculativeCascadeRouter router;
        const auto bad_tier = static_cast<SpecCascadeTier>(99u);
        CHECK(router.expected_throughput_tok_per_us(bad_tier) == 0.0);
        CHECK(router.expected_speedup(bad_tier) == 0.0);

        SpecCascadeTierStats bad_stats{};
        bad_stats.ema_accepted_tokens = -5.0;
        bad_stats.ema_step_time_us = 10000.0;
        CHECK(bad_stats.expected_throughput_tok_per_us() == 0.0);
    }
}

}  // namespace

int main() {
    test_dynamic_env_toggle();
    test_tier0_wins_on_repetitive_code_json();
    test_tier0_to_tier1_fallback_on_cache_miss();
    test_hysteresis_prevents_tier_flapping();
    test_demotion_to_tier2_and_periodic_probe_recovery();
    test_nan_inf_zero_latency_and_overflow_safety();
    test_reset_and_tier1_unavailable_fallback();
    test_adversarial_regressions();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d / %d checks failed\n", g_failures, g_checks);
        return 1;
    }
    std::printf("PASS: speculative_cascade_router_test (%d/%d checks passed)\n",
                g_checks, g_checks);
    return 0;
}
