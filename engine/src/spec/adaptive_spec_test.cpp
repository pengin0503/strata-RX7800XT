// src/spec/adaptive_spec_test.cpp - Unit tests for UnbiasedAdaptiveSpecController,
// SwiftDynamicSpecDepthController, AdaptiveDraftWidthController, and EntropyAdaptiveSpecController.
#include "strata/common/adaptive_spec_controller.hpp"
#include "strata/core/entropy_adaptive_spec_depth.hpp"
#include "strata/spec/sam_drafter.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace {
int g_fails = 0;
#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_fails; \
    } \
} while (0)

int sim_accept(std::mt19937& rng, int k, float p) {
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    int a = 0;
    for (int i = 0; i < k; ++i) {
        if (u(rng) < p) ++a;
        else break;
    }
    return a;
}

void set_env_var(const char* name, const char* value) {
    if (value == nullptr) {
        ::unsetenv(name);
    } else {
        ::setenv(name, value, 1);
    }
}
}  // namespace

int main() {
    using namespace strata::spec;

    // -------------------------------------------------------------------------
    // 1. Existing UnbiasedAdaptiveSpecController tests
    // -------------------------------------------------------------------------
    {
        std::mt19937 rng1(42), rng2(42);
        UnbiasedAdaptiveSpecController c2, c6;
        c2.configure(2, 2, 2);
        c6.configure(6, 6, 6);
        double sum2 = 0.0, sum6 = 0.0;
        for (int i = 0; i < 400; ++i) {
            c2.observe(2, sim_accept(rng1, 2, 0.70f));
            c6.observe(6, sim_accept(rng2, 6, 0.70f));
            if (i >= 50) {
                sum2 += c2.estimated_p();
                sum6 += c6.estimated_p();
            }
        }
        const double avg2 = sum2 / 350.0, avg6 = sum6 / 350.0;
        CHECK(std::fabs(avg2 - 0.70) < 0.04);
        CHECK(std::fabs(avg6 - 0.70) < 0.04);
        CHECK(std::fabs(avg2 - avg6) < 0.04);
    }

    {
        std::mt19937 rng(100);
        UnbiasedAdaptiveSpecController ctl;
        ctl.configure(3, 1, 6);
        for (int i = 0; i < 80; ++i) {
            const int k = ctl.current_k;
            ctl.observe(k, sim_accept(rng, k, 0.492f));
        }
        CHECK(ctl.current_k <= 2);
    }

    {
        std::mt19937 rng(200);
        UnbiasedAdaptiveSpecController ctl;
        ctl.configure(3, 1, 6);
        for (int i = 0; i < 80; ++i) {
            const int k = ctl.current_k;
            ctl.observe(k, sim_accept(rng, k, 0.78f));
        }
        CHECK(ctl.current_k >= 4);
    }

    {
        std::mt19937 rng(300);
        UnbiasedAdaptiveSpecController ctl;
        ctl.configure(3, 1, 6);
        int switches = 0;
        int prev = ctl.current_k;
        auto run_phase = [&](int steps, float p) {
            for (int i = 0; i < steps; ++i) {
                const int k = ctl.current_k;
                ctl.observe(k, sim_accept(rng, k, p));
                if (ctl.current_k != prev) { ++switches; prev = ctl.current_k; }
            }
        };
        run_phase(64, 0.45f);
        CHECK(ctl.current_k <= 2);
        run_phase(64, 0.80f);
        CHECK(ctl.current_k >= 4);
        run_phase(64, 0.45f);
        CHECK(ctl.current_k <= 2);
        CHECK(switches <= 16);
    }

    {
        UnbiasedAdaptiveSpecController ctl;
        ctl.configure(3, 1, 5);
        for (int i = 0; i < 7; ++i) {
            ctl.observe(3, 3);
            CHECK(ctl.current_k == 3);
        }
        ctl.observe(3, 3);
        CHECK(ctl.current_k == 4);
        ctl.observe(0, 0);
        ctl.observe(4, 99);
        CHECK(ctl.current_k <= 5);
        ctl.reset_for_request();
        CHECK(ctl.current_k == 3 && ctl.steps_since_switch == 0);
    }

    // -------------------------------------------------------------------------
    // 2. SwiftDynamicSpecDepthController: JA prose vs Code/32K needle convergence
    // -------------------------------------------------------------------------
    {
        using namespace strata::common;
        // JA prose: lower acceptance (~0.45), higher draft entropy (~0.55)
        std::mt19937 rng_ja(20261213);
        SwiftDynamicSpecDepthController ctl_ja;
        for (int i = 0; i < 90; ++i) {
            const int k = ctl_ja.select_k();
            const int acc = sim_accept(rng_ja, k, 0.45f);
            const double verify_us = 4800.0 + k * 280.0 + 400.0 * (1.0 + 0.15 * k);
            const double draft_us = k * 350.0;
            ctl_ja.observe_round(k, acc, verify_us, draft_us, 400.0, 0.55, 0.42);
        }
        CHECK(ctl_ja.current_k() >= 1 && ctl_ja.current_k() <= 2);
        // Latency protection: chosen K must beat fixed K=6 on JA prose tok/us.
        const double score_ja_opt =
            SwiftDynamicSpecDepthController::expected_tokens_for_k(ctl_ja.current_k(), 0.45) /
            ctl_ja.predict_round_cost_us(ctl_ja.current_k());
        const double score_ja_k6 =
            SwiftDynamicSpecDepthController::expected_tokens_for_k(6, 0.45) /
            ctl_ja.predict_round_cost_us(6);
        CHECK(score_ja_opt > score_ja_k6);

        // Code / 32K needle: higher acceptance (~0.86), low draft entropy (~0.10)
        std::mt19937 rng_code(20261214);
        SwiftDynamicSpecDepthController ctl_code;
        for (int i = 0; i < 90; ++i) {
            const int k = ctl_code.select_k();
            const int acc = sim_accept(rng_code, k, 0.86f);
            const double verify_us = 4800.0 + k * 280.0 + 400.0 * (1.0 + 0.15 * k);
            const double draft_us = k * 350.0;
            ctl_code.observe_round(k, acc, verify_us, draft_us, 400.0, 0.10, 0.88);
        }
        CHECK(ctl_code.current_k() >= 5 && ctl_code.current_k() <= 6);
        const double score_code_opt =
            SwiftDynamicSpecDepthController::expected_tokens_for_k(ctl_code.current_k(), 0.86) /
            ctl_code.predict_round_cost_us(ctl_code.current_k());
        const double score_code_k1 =
            SwiftDynamicSpecDepthController::expected_tokens_for_k(1, 0.86) /
            ctl_code.predict_round_cost_us(1);
        CHECK(score_code_opt > score_code_k1);
    }

    // -------------------------------------------------------------------------
    // 3. Phase transitions & anti-oscillation hysteresis
    // -------------------------------------------------------------------------
    {
        using namespace strata::common;
        std::mt19937 rng(777);
        SwiftDynamicSpecDepthController ctl;
        auto run_phase = [&](int steps, float p, double norm_h, double top1) {
            for (int i = 0; i < steps; ++i) {
                const int k = ctl.select_k();
                const int acc = sim_accept(rng, k, p);
                ctl.observe_round(k, acc, 4800.0 + k * 280.0 + 400.0, k * 350.0, 400.0, norm_h, top1);
            }
        };
        run_phase(70, 0.44f, 0.58, 0.40);
        CHECK(ctl.current_k() <= 2);
        run_phase(80, 0.86f, 0.10, 0.88);
        CHECK(ctl.current_k() >= 5);
        run_phase(70, 0.25f, 0.78, 0.20);
        CHECK(ctl.current_k() == 1);
        // Anti-oscillation: total switches across 3 regime shifts stays compact.
        CHECK(ctl.switch_count() <= 16u);
    }

    // -------------------------------------------------------------------------
    // 4. Partial-residency miss overhead sensitivity
    // -------------------------------------------------------------------------
    {
        using namespace strata::common;
        SwiftDynSpecConfig cfg_low_miss;
        cfg_low_miss.residency_miss_us = 100.0;
        cfg_low_miss.residency_miss_depth_scale = 0.05;
        cfg_low_miss.initial_k = 3;

        SwiftDynSpecConfig cfg_high_miss;
        cfg_high_miss.residency_miss_us = 3500.0;
        cfg_high_miss.residency_miss_depth_scale = 0.45;
        cfg_high_miss.initial_k = 3;

        SwiftDynamicSpecDepthController low_miss(cfg_low_miss);
        SwiftDynamicSpecDepthController high_miss(cfg_high_miss);

        std::mt19937 rng1(909), rng2(909);
        for (int i = 0; i < 80; ++i) {
            const int k1 = low_miss.select_k();
            low_miss.observe_round(k1, sim_accept(rng1, k1, 0.70f), 4800.0 + k1 * 280.0, k1 * 350.0, 100.0);
            const int k2 = high_miss.select_k();
            high_miss.observe_round(k2, sim_accept(rng2, k2, 0.70f), 4800.0 + k2 * 280.0 + 3500.0, k2 * 350.0, 3500.0);
        }
        CHECK(high_miss.current_k() <= low_miss.current_k());
        CHECK(high_miss.residency_miss_us() > low_miss.residency_miss_us());
    }

    // -------------------------------------------------------------------------
    // 5. Dynamic std::getenv toggles (never cached, never presence-only)
    // -------------------------------------------------------------------------
    {
        using namespace strata::common;
        set_env_var(kEnvSwiftDynSpecDepth, nullptr);
        CHECK(!is_swift_dyn_spec_depth_enabled());
        set_env_var(kEnvSwiftDynSpecDepth, "0");
        CHECK(!is_swift_dyn_spec_depth_enabled());
        set_env_var(kEnvSwiftDynSpecDepth, "false");
        CHECK(!is_swift_dyn_spec_depth_enabled());
        set_env_var(kEnvSwiftDynSpecDepth, "off");
        CHECK(!is_swift_dyn_spec_depth_enabled());
        set_env_var(kEnvSwiftDynSpecDepth, "1");
        CHECK(is_swift_dyn_spec_depth_enabled());
        set_env_var(kEnvSwiftDynSpecDepth, "true");
        CHECK(is_swift_dyn_spec_depth_enabled());
        set_env_var(kEnvSwiftDynSpecDepth, "0");
        CHECK(!is_swift_dyn_spec_depth_enabled());

        set_env_var(kEnvSwiftDynSpecMinK, "2");
        set_env_var(kEnvSwiftDynSpecMaxK, "5");
        set_env_var(kEnvSwiftDynSpecHysteresis, "0.05");
        set_env_var(kEnvSwiftDynSpecCooldown, "4");
        auto cfg = SwiftDynSpecConfig::from_env();
        CHECK(cfg.min_k == 2);
        CHECK(cfg.max_k == 5);
        CHECK(std::fabs(cfg.hysteresis_margin - 0.05) < 1e-9);
        CHECK(cfg.step_up_cooldown == 4);

        SwiftDynamicSpecDepthController ctl(cfg);
        set_env_var(kEnvSwiftDynSpecDepth, "0");
        CHECK(ctl.select_k_gated(4) == 4);
        CHECK(ctl.select_k_gated(4, 1) == 0);
        CHECK(ctl.select_k_gated(4, 3) == 2);
        set_env_var(kEnvSwiftDynSpecDepth, "1");
        CHECK(ctl.select_k_gated(4) == ctl.current_k());

        // Clean up env vars.
        set_env_var(kEnvSwiftDynSpecDepth, nullptr);
        set_env_var(kEnvSwiftDynSpecMinK, nullptr);
        set_env_var(kEnvSwiftDynSpecMaxK, nullptr);
        set_env_var(kEnvSwiftDynSpecHysteresis, nullptr);
        set_env_var(kEnvSwiftDynSpecCooldown, nullptr);
    }

    // -------------------------------------------------------------------------
    // 6. Edge-case hardening: NaN/Inf probabilities, zero-cost guards, bounds
    // -------------------------------------------------------------------------
    {
        using namespace strata::common;
        const double nan_d = std::numeric_limits<double>::quiet_NaN();
        const double inf_d = std::numeric_limits<double>::infinity();
        const float nan_f = std::numeric_limits<float>::quiet_NaN();
        const float inf_f = std::numeric_limits<float>::infinity();

        // Bad config with NaN/Inf/0/inverted bounds must sanitize safely.
        SwiftDynSpecConfig bad_cfg;
        bad_cfg.min_k = 99;
        bad_cfg.max_k = -5;
        bad_cfg.verify_base_us = 0.0;
        bad_cfg.draft_per_tok_us = -10.0;
        bad_cfg.verify_per_tok_us = nan_d;
        bad_cfg.residency_miss_us = inf_d;
        bad_cfg.min_round_cost_us = 0.0;
        bad_cfg.accept_ema_alpha = nan_d;
        SwiftDynamicSpecDepthController ctl(bad_cfg);
        CHECK(ctl.current_k() >= 1 && ctl.current_k() <= 6);
        CHECK(std::isfinite(ctl.predict_round_cost_us(3)) && ctl.predict_round_cost_us(3) >= 1.0);

        auto d = ctl.observe_round(0, 0, 0.0, 0.0, 0.0, nan_d, inf_d);
        CHECK(std::isfinite(d.predicted_tokens_per_us));
        d = ctl.observe_round(3, 999, nan_d, -100.0, inf_d, nan_d, -5.0);
        CHECK(std::isfinite(d.ewma_accept_rate) && d.ewma_accept_rate >= 0.02 && d.ewma_accept_rate <= 0.99);
        CHECK(std::isfinite(d.predicted_round_cost_us) && d.predicted_round_cost_us >= 1.0);
        CHECK(ctl.select_k(0) == 0);
        CHECK(ctl.select_k(1) == 0);

        // AdaptiveDraftWidthController NaN sanitization
        AdaptiveDraftConfig bad_adc;
        bad_adc.ema_alpha = nan_d;
        bad_adc.step_up_ratio = inf_d;
        bad_adc.step_down_ratio = nan_d;
        AdaptiveDraftWidthController adc(bad_adc);
        adc.observe(2, 3);
        CHECK(std::isfinite(adc.al_ema()));

        // logits_to_probs & verify_speculative_lossless NaN/Inf hardening
        const std::vector<float> bad_logits = {nan_f, 1.0f, -inf_f, 2.0f};
        const auto probs = logits_to_probs(bad_logits, nan_d);
        double psum = 0.0;
        for (double p : probs) {
            CHECK(std::isfinite(p) && p >= 0.0);
            psum += p;
        }
        CHECK(std::fabs(psum - 1.0) < 1e-9);

        const std::vector<float> inf_logits = {1.0f, inf_f, inf_f, 0.0f};
        const auto inf_probs = logits_to_probs(inf_logits, 1.0);
        CHECK(std::fabs(inf_probs[1] - 0.5) < 1e-9 && std::fabs(inf_probs[2] - 0.5) < 1e-9);

        SpecVerifyStep step;
        step.draft_token = 1;
        step.target_probs = {nan_d, 0.6, 0.4, inf_d};
        step.draft_probs = {0.1, nan_d, 0.9, 0.0};
        const std::vector<double> bad_draws = {nan_d, inf_d};
        const auto vr = verify_speculative_lossless({step}, {nan_d, 1.0}, false, 1.0, &bad_draws);
        CHECK(!vr.emitted_tokens.empty());
        CHECK(vr.emitted_tokens[0] >= 0 && vr.emitted_tokens[0] < 4);
    }

    // -------------------------------------------------------------------------
    // 7. EntropyAdaptiveSpecController: RX 7800 XT Swift preset + cost + hysteresis
    // -------------------------------------------------------------------------
    {
        using namespace strata::core;
        auto cfg = EntropyAdaptiveSpecConfig::for_rx7800xt_swift();
        CHECK(cfg.min_depth == 1u && cfg.max_depth == 6u);
        EntropyAdaptiveSpecController ectl(cfg);

        // Record measured verify + partial-residency miss overhead (plus NaN/zero guard).
        ectl.record_verify_outcome_with_cost(3u, 1u, 5800.0, 900.0);
        ectl.record_verify_outcome_with_cost(3u, 1u, 0.0, std::numeric_limits<double>::quiet_NaN());
        CHECK(std::isfinite(ectl.measured_verify_base_us()) && ectl.measured_verify_base_us() >= 1.0);
        CHECK(std::isfinite(ectl.measured_miss_base_us()) && ectl.measured_miss_base_us() >= 0.0);

        // Low-entropy peaked logits vs high-entropy flat logits.
        std::vector<float> peaked(64, -8.0f);
        peaked[0] = 10.0f;
        std::vector<float> flat(64, 0.0f);

        set_env_var(kEnvEntropySpecDepth, nullptr);
        set_env_var(kEnvSwiftDynSpecDepth, nullptr);
        const auto gated_off = ectl.plan_step_gated(peaked.data(), peaked.size());
        CHECK(gated_off.regime == EntropySpecRegime::EnvDisabledFixed);
        CHECK(gated_off.target_depth == cfg.fixed_fallback_depth);

        set_env_var(kEnvSwiftDynSpecDepth, "1");
        const auto gated_on = ectl.plan_step_gated(peaked.data(), peaked.size());
        CHECK(gated_on.regime != EntropySpecRegime::EnvDisabledFixed);
        CHECK(gated_on.target_depth >= 1u && gated_on.target_depth <= 6u);

        // Hysteresis smoothing: alternating peaked/flat must not thrash every single step.
        const auto m_peak = EntropyAdaptiveSpecController::compute_logit_entropy_wave32(peaked);
        const auto m_flat = EntropyAdaptiveSpecController::compute_logit_entropy_wave32(flat);
        for (int i = 0; i < 20; ++i) {
            const auto p = ectl.plan_step_hysteresis((i % 2 == 0) ? m_peak : m_flat);
            CHECK(p.target_depth >= 1u && p.target_depth <= 6u);
            CHECK(std::isfinite(p.expected_tokens_per_us) && p.expected_tokens_per_us > 0.0);
        }
        CHECK(ectl.hysteresis_switches() <= 10u);

        set_env_var(kEnvSwiftDynSpecDepth, nullptr);
    }

    // Red-team R7: finite logit overflow when scaled by tiny temperature must put mass on overflowed max.
    {
        const std::vector<float> extreme = {1e30f, 0.0f, -1e30f};
        const auto probs = strata::common::logits_to_probs(extreme, 1e-300);
        CHECK(probs.size() == 3);
        CHECK(std::abs(probs[0] - 1.0) < 1e-9);
        CHECK(probs[1] == 0.0 && probs[2] == 0.0);
    }

    if (g_fails == 0) std::printf("adaptive_spec_test: OK\n");
    return g_fails == 0 ? 0 : 1;
}
