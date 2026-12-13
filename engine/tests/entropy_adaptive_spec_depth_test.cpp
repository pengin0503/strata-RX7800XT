// engine/tests/entropy_adaptive_spec_depth_test.cpp
//
// Standalone C++20 unit test suite for Pack 22 Lane 3 (Track B: Novel Technique #5):
// Wave32-Entropy-Spec — Adaptive Entropy-Gated Speculative Depth & Dynamic Tree Budget.

#include "strata/core/entropy_adaptive_spec_depth.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace strata::core;

int g_tests_passed = 0;
int g_tests_failed = 0;

void check(bool cond, const char* expr, const char* file, int line) {
    if (!cond) {
        std::cerr << "[FAIL] " << file << ":" << line << " assertion failed: " << expr << "\n";
        ++g_tests_failed;
    }
}

#define EXPECT_TRUE(cond) check((cond), #cond, __FILE__, __LINE__)
#define EXPECT_NEAR(a, b, tol) \
    check(std::isfinite((a)) && std::isfinite((b)) && std::fabs((a) - (b)) <= (tol), \
          #a " ~= " #b, __FILE__, __LINE__)

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value == nullptr ? "" : value);
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

struct ScopedEnvGuard {
    std::string name;
    bool had_prev = false;
    std::string prev_val;

    explicit ScopedEnvGuard(const char* env_name) : name(env_name) {
        const char* cur = std::getenv(env_name);
        if (cur != nullptr) {
            had_prev = true;
            prev_val = cur;
        }
    }

    ~ScopedEnvGuard() {
        if (had_prev) {
            set_env_var(name.c_str(), prev_val.c_str());
        } else {
            set_env_var(name.c_str(), nullptr);
        }
    }
};

struct ReferenceEntropy {
    double h = 0.0;
    double h_norm = 0.0;
    double p1 = 0.0;
    double p2 = 0.0;
    double margin = 0.0;
};

ReferenceEntropy compute_reference_entropy(const std::vector<float>& logits, double temp = 1.0) {
    ReferenceEntropy r{};
    const std::size_t n = logits.size();
    double max_v = -std::numeric_limits<double>::infinity();
    for (float x : logits) {
        const double v = static_cast<double>(x) / temp;
        if (v > max_v) {
            max_v = v;
        }
    }
    std::vector<double> probs(n, 0.0);
    double sum_e = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        probs[i] = std::exp(static_cast<double>(logits[i]) / temp - max_v);
        sum_e += probs[i];
    }
    double h = 0.0;
    double p1 = 0.0;
    double p2 = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double p = probs[i] / sum_e;
        if (p > 0.0) {
            h -= p * std::log(p);
        }
        if (p > p1) {
            p2 = p1;
            p1 = p;
        } else if (p > p2) {
            p2 = p;
        }
    }
    r.h = h;
    r.h_norm = (n > 1u) ? (h / std::log(static_cast<double>(n))) : 0.0;
    r.p1 = p1;
    r.p2 = p2;
    r.margin = p1 - p2;
    return r;
}

void assert_plan_invariants(const EntropyAdaptiveSpecPlan& p) {
    EXPECT_TRUE(p.target_depth >= kEntropySpecMinDepth && p.target_depth <= kEntropySpecMaxDepth);
    EXPECT_TRUE(p.target_beam_width >= kEntropySpecMinBeamWidth &&
                p.target_beam_width <= kEntropySpecMaxBeamWidth);
    EXPECT_TRUE(p.verify_node_budget >= 2u &&
                p.verify_node_budget <= kEntropySpecMaxVerifyNodeBudget);
    EXPECT_TRUE(std::isfinite(p.estimated_step_accept_prob));
    EXPECT_TRUE(std::isfinite(p.expected_accepted_tokens));
    EXPECT_TRUE(std::isfinite(p.expected_step_latency_us) && p.expected_step_latency_us > 0.0);
    EXPECT_TRUE(std::isfinite(p.expected_tokens_per_us) && p.expected_tokens_per_us >= 0.0);
    EXPECT_TRUE(std::isfinite(p.ema_acceptance_rate));
    EXPECT_TRUE(std::isfinite(p.metrics.shannon_entropy));
    EXPECT_TRUE(std::isfinite(p.metrics.normalized_entropy));
    EXPECT_TRUE(std::isfinite(p.metrics.top1_prob));
    EXPECT_TRUE(std::isfinite(p.metrics.top2_prob));
    EXPECT_TRUE(std::isfinite(p.metrics.top1_top2_margin));
}

void test_dynamic_env_toggle() {
    const int before_fail = g_tests_failed;
    ScopedEnvGuard guard(kEnvEntropySpecDepth);

    // Default OFF when unset.
    set_env_var(kEnvEntropySpecDepth, nullptr);
    EXPECT_TRUE(!entropy_spec_depth_enabled());

    // Exact "1" enables dynamically.
    set_env_var(kEnvEntropySpecDepth, "1");
    EXPECT_TRUE(entropy_spec_depth_enabled());

    // Toggling back OFF must take effect immediately (no static const cache).
    set_env_var(kEnvEntropySpecDepth, "0");
    EXPECT_TRUE(!entropy_spec_depth_enabled());

    // Non-"1" truthy-looking strings must remain OFF.
    set_env_var(kEnvEntropySpecDepth, "true");
    EXPECT_TRUE(!entropy_spec_depth_enabled());
    set_env_var(kEnvEntropySpecDepth, "yes");
    EXPECT_TRUE(!entropy_spec_depth_enabled());
    set_env_var(kEnvEntropySpecDepth, "2");
    EXPECT_TRUE(!entropy_spec_depth_enabled());
    set_env_var(kEnvEntropySpecDepth, "");
    EXPECT_TRUE(!entropy_spec_depth_enabled());

    // Verify plan_step_gated honors live toggle.
    EntropyAdaptiveSpecController ctrl;
    std::vector<float> peaked(256u, -12.0f);
    peaked[7] = 15.0f;

    set_env_var(kEnvEntropySpecDepth, nullptr);
    const auto fixed_plan = ctrl.plan_step_gated(peaked.data(), peaked.size());
    assert_plan_invariants(fixed_plan);
    EXPECT_TRUE(!fixed_plan.env_enabled);
    EXPECT_TRUE(fixed_plan.regime == EntropySpecRegime::EnvDisabledFixed);
    EXPECT_TRUE(fixed_plan.target_depth == ctrl.config().fixed_fallback_depth);

    set_env_var(kEnvEntropySpecDepth, "1");
    const auto adaptive_plan = ctrl.plan_step_gated(peaked.data(), peaked.size());
    assert_plan_invariants(adaptive_plan);
    EXPECT_TRUE(adaptive_plan.env_enabled);
    EXPECT_TRUE(adaptive_plan.target_depth >= 8u);

    if (g_tests_failed == before_fail) {
        ++g_tests_passed;
    }
}

void test_wave32_entropy_accuracy() {
    const int before_fail = g_tests_failed;

    // Test various vocabulary sizes including <32, ==32, non-multiple of 32, and large.
    const std::vector<std::size_t> sizes = {1u, 2u, 17u, 32u, 65u, 1024u};
    for (std::size_t n : sizes) {
        std::vector<float> logits(n, 0.0f);
        for (std::size_t i = 0; i < n; ++i) {
            logits[i] = std::sin(static_cast<float>(i) * 0.37f) * 3.5f -
                        static_cast<float>(i % 7u) * 0.4f;
        }
        const auto m = EntropyAdaptiveSpecController::compute_logit_entropy_wave32(logits);
        const auto ref = compute_reference_entropy(logits);
        EXPECT_TRUE(m.valid);
        EXPECT_TRUE(m.status == EntropySpecNumericStatus::Ok);
        EXPECT_NEAR(m.shannon_entropy, ref.h, 1e-6);
        EXPECT_NEAR(m.normalized_entropy, ref.h_norm, 1e-6);
        EXPECT_NEAR(m.top1_prob, ref.p1, 1e-6);
        EXPECT_NEAR(m.top2_prob, ref.p2, 1e-6);
        EXPECT_NEAR(m.top1_top2_margin, ref.margin, 1e-6);

        // Temperature scaling check.
        const auto m_t = EntropyAdaptiveSpecController::compute_logit_entropy_wave32(logits, 0.7);
        const auto ref_t = compute_reference_entropy(logits, 0.7);
        EXPECT_TRUE(m_t.valid);
        EXPECT_NEAR(m_t.shannon_entropy, ref_t.h, 1e-6);
        EXPECT_NEAR(m_t.top1_top2_margin, ref_t.margin, 1e-6);
    }

    if (g_tests_failed == before_fail) {
        ++g_tests_passed;
    }
}

void test_low_entropy_expands_depth() {
    const int before_fail = g_tests_failed;

    EntropyAdaptiveSpecController ctrl;
    // Peaked low-entropy logits (e.g., deterministic JSON/code boilerplate token).
    std::vector<float> low_entropy_logits(512u, -10.0f);
    low_entropy_logits[42] = 14.0f;

    const auto plan = ctrl.plan_step(low_entropy_logits);
    assert_plan_invariants(plan);
    EXPECT_TRUE(plan.metrics.valid);
    EXPECT_TRUE(plan.metrics.normalized_entropy < 0.01);
    EXPECT_TRUE(plan.metrics.top1_prob > 0.99);
    EXPECT_TRUE(plan.metrics.top1_top2_margin > 0.99);
    EXPECT_TRUE(plan.metrics.top1_index == 42);
    EXPECT_TRUE(plan.target_depth >= 8u);
    EXPECT_TRUE(plan.target_beam_width == 1u);
    EXPECT_TRUE(plan.regime == EntropySpecRegime::LowEntropyExpand);

    if (g_tests_failed == before_fail) {
        ++g_tests_passed;
    }
}

void test_high_entropy_shrinks_depth() {
    const int before_fail = g_tests_failed;

    EntropyAdaptiveSpecController ctrl;
    // Flat uniform high-entropy logits (creative/uncertain token).
    std::vector<float> flat_logits(512u, 1.25f);

    const auto plan = ctrl.plan_step(flat_logits);
    assert_plan_invariants(plan);
    EXPECT_TRUE(plan.metrics.valid);
    EXPECT_NEAR(plan.metrics.normalized_entropy, 1.0, 1e-6);
    EXPECT_NEAR(plan.metrics.top1_top2_margin, 0.0, 1e-6);
    EXPECT_TRUE(plan.target_depth <= 2u);
    EXPECT_TRUE(plan.regime == EntropySpecRegime::HighEntropyShrink);

    if (g_tests_failed == before_fail) {
        ++g_tests_passed;
    }
}

void test_bimodal_widens_beam_under_budget() {
    const int before_fail = g_tests_failed;

    EntropyAdaptiveSpecController ctrl;
    // Bimodal/trimodal distribution: 3 competitive candidates with strong top2 mass.
    std::vector<float> bimodal_logits(256u, -12.0f);
    bimodal_logits[10] = 5.0f;
    bimodal_logits[20] = 4.9f;
    bimodal_logits[30] = 4.7f;

    const auto plan = ctrl.plan_step(bimodal_logits);
    assert_plan_invariants(plan);
    EXPECT_TRUE(plan.metrics.valid);
    EXPECT_TRUE(plan.metrics.top2_prob > 0.25);
    EXPECT_TRUE(plan.target_beam_width >= 2u);
    EXPECT_TRUE(plan.verify_node_budget <= kEntropySpecMaxVerifyNodeBudget);

    if (g_tests_failed == before_fail) {
        ++g_tests_passed;
    }
}

void test_ema_acceptance_drop_throttles_depth() {
    const int before_fail = g_tests_failed;

    EntropyAdaptiveSpecController ctrl;
    std::vector<float> low_entropy_logits(256u, -10.0f);
    low_entropy_logits[5] = 12.0f;

    const auto baseline_plan = ctrl.plan_step(low_entropy_logits);
    assert_plan_invariants(baseline_plan);
    EXPECT_TRUE(baseline_plan.target_depth >= 8u);

    // Feed repeated low-acceptance verify outcomes (e.g., draft/target mismatch).
    for (int i = 0; i < 10; ++i) {
        ctrl.record_verify_outcome(8u, 0u);
    }
    EXPECT_TRUE(ctrl.ema_acceptance_rate() < 0.15);

    const auto throttled_plan = ctrl.plan_step(low_entropy_logits);
    assert_plan_invariants(throttled_plan);
    EXPECT_TRUE(throttled_plan.target_depth < baseline_plan.target_depth);
    EXPECT_TRUE(throttled_plan.target_depth <= 4u);
    EXPECT_TRUE(throttled_plan.regime == EntropySpecRegime::EmaThrottled);

    // Verify recovery when acceptance returns to high levels.
    for (int i = 0; i < 15; ++i) {
        ctrl.record_verify_outcome(8u, 8u);
    }
    EXPECT_TRUE(ctrl.ema_acceptance_rate() > 0.90);
    const auto recovered_plan = ctrl.plan_step(low_entropy_logits);
    assert_plan_invariants(recovered_plan);
    EXPECT_TRUE(recovered_plan.target_depth >= 8u);

    // Verify edge-case verify outcomes (drafted == 0 ignored, accepted > drafted clamped).
    const auto before_t = ctrl.telemetry();
    ctrl.record_verify_outcome(0u, 5u);
    EXPECT_TRUE(ctrl.telemetry().verify_steps == before_t.verify_steps);
    ctrl.record_verify_outcome(4u, 99u);
    EXPECT_TRUE(ctrl.telemetry().total_accepted == before_t.total_accepted + 4u);
    EXPECT_TRUE(ctrl.ema_acceptance_rate() <= 1.0);

    if (g_tests_failed == before_fail) {
        ++g_tests_passed;
    }
}

void test_early_stop_halts_hopeless_branches() {
    const int before_fail = g_tests_failed;

    EntropyAdaptiveSpecController ctrl;

    // Promising branch: low depth, high cumulative prob, low entropy -> continue.
    EXPECT_TRUE(!ctrl.should_halt_draft_expansion(1u, 0.85, 0.25));
    EXPECT_TRUE(ctrl.evaluate_early_stop(1u, 0.85, 0.25).reason ==
                EntropySpecHaltReason::Continue);

    // Low cumulative probability -> halt immediately.
    EXPECT_TRUE(ctrl.should_halt_draft_expansion(2u, 0.01, 0.20));
    EXPECT_TRUE(ctrl.evaluate_early_stop(2u, 0.01, 0.20).reason ==
                EntropySpecHaltReason::LowCumulativeProb);

    // High step entropy -> halt immediately.
    EXPECT_TRUE(ctrl.should_halt_draft_expansion(1u, 0.70, 4.5));
    EXPECT_TRUE(ctrl.evaluate_early_stop(1u, 0.70, 4.5).reason ==
                EntropySpecHaltReason::HighStepEntropy);

    // Combined moderate decay at depth >= 2 -> halt.
    EXPECT_TRUE(ctrl.should_halt_draft_expansion(3u, 0.12, 2.2));
    EXPECT_TRUE(ctrl.evaluate_early_stop(3u, 0.12, 2.2).reason ==
                EntropySpecHaltReason::CombinedDecay);

    // Depth cap reached -> halt.
    EXPECT_TRUE(ctrl.should_halt_draft_expansion(12u, 0.99, 0.01));
    EXPECT_TRUE(ctrl.evaluate_early_stop(12u, 0.99, 0.01).reason ==
                EntropySpecHaltReason::DepthCapReached);

    // NaN / Inf / negative inputs -> halt safely.
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_TRUE(ctrl.should_halt_draft_expansion(1u, qnan, 0.2));
    EXPECT_TRUE(ctrl.should_halt_draft_expansion(1u, 0.8, qnan));
    EXPECT_TRUE(ctrl.should_halt_draft_expansion(1u, inf, 0.2));
    EXPECT_TRUE(ctrl.should_halt_draft_expansion(1u, -0.1, 0.2));
    EXPECT_TRUE(ctrl.should_halt_draft_expansion(1u, 0.8, -1.0));

    // Severe EMA collapse at depth >= 2 -> halt.
    for (int i = 0; i < 12; ++i) {
        ctrl.record_verify_outcome(8u, 0u);
    }
    EXPECT_TRUE(ctrl.should_halt_draft_expansion(2u, 0.60, 0.50));
    EXPECT_TRUE(ctrl.evaluate_early_stop(2u, 0.60, 0.50).reason ==
                EntropySpecHaltReason::EmaCollapse);

    if (g_tests_failed == before_fail) {
        ++g_tests_passed;
    }
}

void test_nan_inf_empty_and_overflow_safety() {
    const int before_fail = g_tests_failed;

    EntropyAdaptiveSpecController ctrl;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    // 1. Empty vector / nullptr.
    {
        const auto p_null = ctrl.plan_step(static_cast<const float*>(nullptr), 0u);
        assert_plan_invariants(p_null);
        EXPECT_TRUE(!p_null.metrics.valid);
        EXPECT_TRUE(p_null.metrics.status == EntropySpecNumericStatus::EmptyInput);
        EXPECT_TRUE(p_null.target_depth == kEntropySpecMinDepth);
        EXPECT_TRUE(p_null.regime == EntropySpecRegime::NumericFallback);

        std::vector<float> empty_vec;
        const auto p_empty = ctrl.plan_step(empty_vec);
        assert_plan_invariants(p_empty);
        EXPECT_TRUE(p_empty.metrics.status == EntropySpecNumericStatus::EmptyInput);
    }

    // 2. NaN in logits (mixed and all-NaN).
    {
        std::vector<float> mixed_nan = {1.0f, 5.0f, qnan, -2.0f};
        const auto p = ctrl.plan_step(mixed_nan);
        assert_plan_invariants(p);
        EXPECT_TRUE(!p.metrics.valid);
        EXPECT_TRUE(p.metrics.status == EntropySpecNumericStatus::NaNDetected);
        EXPECT_TRUE(p.target_depth == kEntropySpecMinDepth);

        std::vector<float> all_nan(64u, qnan);
        const auto p_all = ctrl.plan_step(all_nan);
        assert_plan_invariants(p_all);
        EXPECT_TRUE(p_all.metrics.status == EntropySpecNumericStatus::NaNDetected);
    }

    // 3. All -Inf (fully masked vocabulary).
    {
        std::vector<float> all_ninf(64u, ninf);
        const auto p = ctrl.plan_step(all_ninf);
        assert_plan_invariants(p);
        EXPECT_TRUE(!p.metrics.valid);
        EXPECT_TRUE(p.metrics.status == EntropySpecNumericStatus::AllNegInfFallback);
        EXPECT_TRUE(p.target_depth == kEntropySpecMinDepth);
    }

    // 4. Single +Inf (deterministic 1-hot limit).
    {
        std::vector<float> one_pinf(64u, 0.0f);
        one_pinf[19] = pinf;
        const auto p = ctrl.plan_step(one_pinf);
        assert_plan_invariants(p);
        EXPECT_TRUE(p.metrics.valid);
        EXPECT_TRUE(p.metrics.status == EntropySpecNumericStatus::PosInfDetected);
        EXPECT_NEAR(p.metrics.shannon_entropy, 0.0, 1e-9);
        EXPECT_NEAR(p.metrics.top1_prob, 1.0, 1e-9);
        EXPECT_NEAR(p.metrics.top1_top2_margin, 1.0, 1e-9);
        EXPECT_TRUE(p.metrics.top1_index == 19);
        EXPECT_TRUE(p.target_depth >= 8u);
    }

    // 5. Multiple +Inf tie (uniform over +Inf indices).
    {
        std::vector<float> tie_pinf(64u, -5.0f);
        tie_pinf[3] = pinf;
        tie_pinf[11] = pinf;
        const auto p = ctrl.plan_step(tie_pinf);
        assert_plan_invariants(p);
        EXPECT_TRUE(p.metrics.valid);
        EXPECT_TRUE(p.metrics.status == EntropySpecNumericStatus::PosInfTieFallback);
        EXPECT_NEAR(p.metrics.shannon_entropy, std::log(2.0), 1e-9);
        EXPECT_NEAR(p.metrics.top1_prob, 0.5, 1e-9);
        EXPECT_NEAR(p.metrics.top2_prob, 0.5, 1e-9);
        EXPECT_NEAR(p.metrics.top1_top2_margin, 0.0, 1e-9);
    }

    // 6. Extreme finite logits (overflow safety for float and double).
    {
        std::vector<float> huge_f(64u, -1e38f);
        huge_f[0] = 1e38f;
        const auto pf = ctrl.plan_step(huge_f);
        assert_plan_invariants(pf);
        EXPECT_TRUE(pf.metrics.valid);
        EXPECT_NEAR(pf.metrics.shannon_entropy, 0.0, 1e-9);
        EXPECT_NEAR(pf.metrics.top1_prob, 1.0, 1e-9);

        std::vector<double> huge_d(64u, -1e308);
        huge_d[31] = 1e308;
        const auto pd = ctrl.plan_step(huge_d.data(), huge_d.size());
        assert_plan_invariants(pd);
        EXPECT_TRUE(pd.metrics.valid);
        EXPECT_NEAR(pd.metrics.shannon_entropy, 0.0, 1e-9);
        EXPECT_NEAR(pd.metrics.top1_prob, 1.0, 1e-9);
    }

    // 7. Invalid temperature (<= 0 or NaN/Inf).
    {
        std::vector<float> v = {1.0f, 2.0f, 3.0f};
        const auto p0 = ctrl.plan_step(v, 0.0);
        assert_plan_invariants(p0);
        EXPECT_TRUE(p0.metrics.status == EntropySpecNumericStatus::InvalidTemperature);
        const auto pneg = ctrl.plan_step(v, -1.0);
        assert_plan_invariants(pneg);
        EXPECT_TRUE(pneg.metrics.status == EntropySpecNumericStatus::InvalidTemperature);
        const auto pnan = ctrl.plan_step(v, std::numeric_limits<double>::quiet_NaN());
        assert_plan_invariants(pnan);
        EXPECT_TRUE(pnan.metrics.status == EntropySpecNumericStatus::InvalidTemperature);
    }

    if (g_tests_failed == before_fail) {
        ++g_tests_passed;
    }
}

void test_config_sanitization_and_reset() {
    const int before_fail = g_tests_failed;

    EntropyAdaptiveSpecConfig bad{};
    bad.min_depth = 0u;
    bad.max_depth = 999u;
    bad.min_beam_width = 0u;
    bad.max_beam_width = 99u;
    bad.max_verify_node_budget = 512u;
    bad.ema_alpha = std::numeric_limits<double>::quiet_NaN();
    bad.verify_base_latency_us = -100.0;
    bad.draft_step_latency_us = std::numeric_limits<double>::infinity();

    EntropyAdaptiveSpecController ctrl(bad);
    EXPECT_TRUE(ctrl.config().min_depth == kEntropySpecMinDepth);
    EXPECT_TRUE(ctrl.config().max_depth == kEntropySpecMaxDepth);
    EXPECT_TRUE(ctrl.config().min_beam_width == kEntropySpecMinBeamWidth);
    EXPECT_TRUE(ctrl.config().max_beam_width == kEntropySpecMaxBeamWidth);
    EXPECT_TRUE(ctrl.config().max_verify_node_budget == kEntropySpecMaxVerifyNodeBudget);
    EXPECT_TRUE(std::isfinite(ctrl.config().ema_alpha));
    EXPECT_TRUE(ctrl.config().verify_base_latency_us > 0.0);
    EXPECT_TRUE(ctrl.config().draft_step_latency_us > 0.0);

    ctrl.record_verify_outcome(8u, 1u);
    EXPECT_TRUE(ctrl.telemetry().verify_steps == 1u);
    ctrl.reset();
    EXPECT_TRUE(ctrl.telemetry().verify_steps == 0u);
    EXPECT_TRUE(ctrl.telemetry().total_drafted == 0u);
    EXPECT_NEAR(ctrl.ema_acceptance_rate(), ctrl.config().initial_ema_acceptance, 1e-12);

    if (g_tests_failed == before_fail) {
        ++g_tests_passed;
    }
}

void test_adversarial_regressions() {
    const int before_fail = g_tests_failed;

    // Regression 1: Subnormal tiny positive temperature must not produce 0 * +Inf = NaN,
    // and huge finite logits with T < 1.0 must not prematurely overflow to +Inf tie.
    {
        std::vector<double> logits_zero = {0.0, 1.0, -1.0, 0.0};
        const double tiny_t = std::numeric_limits<double>::denorm_min();
        const auto m_tiny = EntropyAdaptiveSpecController::compute_logit_entropy_wave32(
            logits_zero.data(), logits_zero.size(), tiny_t);
        EXPECT_TRUE(m_tiny.valid);
        EXPECT_TRUE(m_tiny.status == EntropySpecNumericStatus::Ok);
        EXPECT_NEAR(m_tiny.shannon_entropy, 0.0, 1e-9);
        EXPECT_NEAR(m_tiny.top1_prob, 1.0, 1e-9);
        EXPECT_TRUE(m_tiny.top1_index == 1);

        std::vector<double> huge_pair = {1e308, 1e308 - 1e300};
        const auto m_huge = EntropyAdaptiveSpecController::compute_logit_entropy_wave32(
            huge_pair.data(), huge_pair.size(), 0.5);
        EXPECT_TRUE(m_huge.valid);
        EXPECT_TRUE(m_huge.status == EntropySpecNumericStatus::Ok);
        EXPECT_NEAR(m_huge.top1_prob, 1.0, 1e-9);
        EXPECT_TRUE(m_huge.top1_index == 0);
    }

    // Regression 2: Strict verify_node_budget enforcement (no clamped-latency bypass)
    // and sanitize_config budget floor >= 1 + min_depth * min_beam_width.
    {
        EntropyAdaptiveSpecConfig tight_cfg{};
        tight_cfg.max_verify_node_budget = 10u;
        EntropyAdaptiveSpecController ctrl(tight_cfg);
        std::vector<float> bimodal(256u, -12.0f);
        bimodal[1] = 5.0f;
        bimodal[2] = 4.9f;
        const auto plan = ctrl.plan_step(bimodal);
        assert_plan_invariants(plan);
        EXPECT_TRUE(1u + plan.target_depth * plan.target_beam_width <=
                    ctrl.config().max_verify_node_budget);
        EXPECT_TRUE(plan.verify_node_budget ==
                    1u + plan.target_depth * plan.target_beam_width);

        EntropyAdaptiveSpecConfig conflicting{};
        conflicting.min_depth = 8u;
        conflicting.min_beam_width = 4u;
        conflicting.max_verify_node_budget = 10u;
        conflicting.fixed_fallback_depth = 10u;
        conflicting.fixed_fallback_beam_width = 4u;
        EntropyAdaptiveSpecController ctrl2(conflicting);
        EXPECT_TRUE(ctrl2.config().max_verify_node_budget >=
                    1u + ctrl2.config().min_depth * ctrl2.config().min_beam_width);
        EXPECT_TRUE(1u + ctrl2.config().fixed_fallback_depth *
                             ctrl2.config().fixed_fallback_beam_width <=
                    ctrl2.config().max_verify_node_budget);
    }

    // Regression 3: Hand-constructed metrics with valid=true but NaN fields trigger NumericFallback.
    {
        EntropyAdaptiveSpecController ctrl;
        DraftLogitEntropyMetrics bogus{};
        bogus.valid = true;
        bogus.top2_prob = std::numeric_limits<double>::quiet_NaN();
        const auto plan = ctrl.plan_step(bogus);
        assert_plan_invariants(plan);
        EXPECT_TRUE(plan.regime == EntropySpecRegime::NumericFallback);
        EXPECT_TRUE(plan.target_depth == ctrl.config().min_depth);
    }

    if (g_tests_failed == before_fail) {
        ++g_tests_passed;
    }
}

}  // namespace

int main() {
    test_dynamic_env_toggle();
    test_wave32_entropy_accuracy();
    test_low_entropy_expands_depth();
    test_high_entropy_shrinks_depth();
    test_bimodal_widens_beam_under_budget();
    test_ema_acceptance_drop_throttles_depth();
    test_early_stop_halts_hopeless_branches();
    test_nan_inf_empty_and_overflow_safety();
    test_config_sanitization_and_reset();
    test_adversarial_regressions();

    if (g_tests_failed != 0) {
        std::cerr << "FAILED: " << g_tests_failed << " assertion(s) failed ("
                  << g_tests_passed << " test groups passed).\n";
        return 1;
    }

    std::cout << "ALL PASS: " << g_tests_passed << " test groups passed.\n";
    return 0;
}
