// ============================================================================
// Standalone C++20 Test Suite for Strata RX 7800 XT Track B AdaptiveSpecEngine
// Compile:
//   g++ -std=c++20 -O2 -Wall -Wextra
//     -I/working_dir/c_8b7d42dce979610d/artifacts/r20_swarm/lane_06/engine/include
//     r20_adaptive_spec_engine_test.cpp -o r20_adaptive_spec_engine_test
// ============================================================================

#include "strata/spec/r20_adaptive_spec_engine.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>

namespace {

using namespace strata::spec::r20;

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

struct RegimeSpec {
    const char* name;
    double target_alpha;
    double easy_fraction;  // Fraction of tokens that are high-confidence
    double easy_alpha;
    double hard_alpha;
    std::uint64_t seed;
};

struct SimResult {
    double bytes_per_commit = 0.0;
    double modeled_tok_per_sec = 0.0;
    double avg_planned_t = 0.0;
    double avg_executed_t = 0.0;
    double final_ewma_alpha = 0.0;
    std::uint64_t total_commits = 0;
    std::uint64_t cutoff_skips = 0;
    bool rolled_back = false;
    RollbackReason rollback_reason = RollbackReason::None;
};

// Simulates a speculative decoding workload using the exact same PRNG token
// stream for both fixed T=3 and Track B adaptive arms.
SimResult run_regime_sim(
    const RegimeSpec& regime,
    const AdaptiveSpecConfig& cfg,
    bool force_fixed_t3,
    std::size_t num_rounds) {
    AdaptiveSpecEngine engine(cfg);
    std::mt19937_64 rng(regime.seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<double> noise(0.0, 0.04);

    double total_bytes = 0.0;
    double total_time_ms = 0.0;
    std::uint64_t total_commits = 0;
    std::uint64_t total_planned = 0;
    std::uint64_t total_executed = 0;

    for (std::size_t r = 0; r < num_rounds; ++r) {
        const int planned_t = force_fixed_t3 ? kBaselineFixedT : engine.plan_draft_horizon();
        engine.begin_round();

        int executed_steps = 0;
        int accepted = 0;
        bool rejected = false;

        for (int step = 1; step <= planned_t; ++step) {
            ++executed_steps;

            // Sample token difficulty (calibrated so overall mean acceptance == target_alpha).
            const bool is_easy = (u01(rng) < regime.easy_fraction);
            const double step_alpha = is_easy ? regime.easy_alpha : regime.hard_alpha;

            // Draft confidence signal correlates realistically with true step acceptance.
            DraftStepSignal sig{};
            sig.top1_prob = std::clamp(step_alpha + noise(rng), 0.02, 0.99);
            sig.logit_margin = std::max(0.05, 3.2 * (sig.top1_prob - 0.12));
            sig.entropy = std::max(0.0, -sig.top1_prob * std::log(std::max(sig.top1_prob, 1e-6)));

            // Target verification outcome for this step (never altered by Track B).
            if (!rejected) {
                if (u01(rng) < step_alpha) {
                    ++accepted;
                } else {
                    rejected = true;
                }
            }

            if (!force_fixed_t3 && step < planned_t) {
                const DraftCutoffDecision dec =
                    engine.should_continue_draft(step, planned_t, sig);
                if (!dec.continue_draft) {
                    break;
                }
            }
        }

        const int committed = accepted + 1;
        const double round_bytes = engine.modeled_round_bytes(executed_steps);
        const double round_ms =
            (round_bytes / (cfg.effective_bandwidth_gbps * 1e9)) * 1e3;

        total_bytes += round_bytes;
        total_time_ms += round_ms;
        total_commits += static_cast<std::uint64_t>(committed);
        total_planned += static_cast<std::uint64_t>(planned_t);
        total_executed += static_cast<std::uint64_t>(executed_steps);

        if (!force_fixed_t3) {
            RoundFeedback fb{};
            fb.planned_t = planned_t;
            fb.executed_draft_steps = executed_steps;
            fb.committed_tokens = committed;
            fb.round_duration_ms = round_ms;
            fb.realized_bytes = round_bytes;
            engine.record_round(fb);
        }
    }

    const TelemetrySnapshot snap = engine.snapshot();
    SimResult res{};
    res.bytes_per_commit = total_bytes / static_cast<double>(total_commits);
    res.modeled_tok_per_sec = static_cast<double>(total_commits) / (total_time_ms * 1e-3);
    res.avg_planned_t = static_cast<double>(total_planned) / static_cast<double>(num_rounds);
    res.avg_executed_t = static_cast<double>(total_executed) / static_cast<double>(num_rounds);
    res.final_ewma_alpha = snap.ewma_alpha;
    res.total_commits = total_commits;
    res.cutoff_skips = snap.total_cutoff_skips;
    res.rolled_back = snap.rolled_back;
    res.rollback_reason = snap.rollback_reason;
    return res;
}

void test_default_off_and_invariants() {
    // 1. Default config MUST be OFF.
    AdaptiveSpecConfig default_cfg{};
    CHECK(!default_cfg.enabled);
    CHECK(!default_cfg.allow_target_verify_mutation);
    CHECK(!default_cfg.allow_reasoning_budget_mutation);

    AdaptiveSpecEngine engine(default_cfg);
    CHECK(!engine.is_enabled());
    CHECK(!engine.is_rolled_back());
    CHECK(engine.plan_draft_horizon() == kBaselineFixedT);

    // Even after feeding extreme alpha=0.99 rounds, default-OFF stays pinned at T=3
    // and never triggers confidence cutoff.
    for (int i = 0; i < 20; ++i) {
        engine.begin_round();
        DraftStepSignal low_sig{0.05, 0.10, 2.5};
        const auto dec = engine.should_continue_draft(1, 3, low_sig);
        CHECK(dec.continue_draft);
        RoundFeedback fb{3, 3, 4, 4.0, 0.0};
        engine.record_round(fb);
        CHECK(engine.plan_draft_horizon() == kBaselineFixedT);
    }
    CHECK(engine.snapshot().total_cutoff_skips == 0);

    // 2. Attempting to mutate target verification or reasoning budgets MUST fail validation.
    AdaptiveSpecConfig bad_verify{};
    bad_verify.enabled = true;
    bad_verify.allow_target_verify_mutation = true;
    CHECK(!AdaptiveSpecEngine::validate_config(bad_verify));
    AdaptiveSpecEngine bad_verify_eng(bad_verify);
    CHECK(!bad_verify_eng.is_enabled());
    CHECK(bad_verify_eng.is_rolled_back());
    CHECK(bad_verify_eng.rollback_reason() == RollbackReason::InvalidConfig);
    CHECK(bad_verify_eng.plan_draft_horizon() == kBaselineFixedT);

    AdaptiveSpecConfig bad_budget{};
    bad_budget.enabled = true;
    bad_budget.allow_reasoning_budget_mutation = true;
    CHECK(!AdaptiveSpecEngine::validate_config(bad_budget));
    AdaptiveSpecEngine bad_budget_eng(bad_budget);
    CHECK(bad_budget_eng.is_rolled_back());
    CHECK(bad_budget_eng.plan_draft_horizon() == kBaselineFixedT);
}

void test_roofline_horizon_selection() {
    AdaptiveSpecConfig cfg{};
    cfg.enabled = true;
    AdaptiveSpecEngine engine(cfg);

    const auto low = engine.select_optimal_horizon(0.25);
    const auto mid = engine.select_optimal_horizon(0.65);
    const auto high = engine.select_optimal_horizon(0.92);

    CHECK(low.horizon_t == 1);
    CHECK(mid.horizon_t == 3 || mid.horizon_t == 4);
    CHECK(high.horizon_t == 6);

    // Verify extreme regimes strictly beat fixed T=3 in analytical bytes/commit.
    const auto low_t3 = engine.evaluate_horizon(3, 0.25);
    const auto high_t3 = engine.evaluate_horizon(3, 0.92);
    CHECK(low.bytes_per_commit < low_t3.bytes_per_commit);
    CHECK(high.bytes_per_commit < high_t3.bytes_per_commit);
}

void test_confidence_cutoff_gates() {
    AdaptiveSpecConfig cfg{};
    cfg.enabled = true;
    cfg.warmup_rounds = 0;
    cfg.enable_confidence_cutoff = true;
    cfg.min_top1_prob = 0.25;
    cfg.min_logit_margin = 0.50;
    cfg.min_cumulative_prob = 0.20;
    cfg.min_draft_steps_before_cutoff = 1;

    AdaptiveSpecEngine engine(cfg);

    // Gate A: low top1_prob
    engine.begin_round();
    auto d1 = engine.should_continue_draft(1, 4, DraftStepSignal{0.20, 2.0, 1.2});
    CHECK(!d1.continue_draft);
    CHECK(std::string(d1.reason) == "low_top1_prob");

    // Gate B: low logit_margin
    engine.begin_round();
    auto d2 = engine.should_continue_draft(1, 4, DraftStepSignal{0.60, 0.40, 0.8});
    CHECK(!d2.continue_draft);
    CHECK(std::string(d2.reason) == "low_logit_margin");

    // Gate C: cumulative probability decay across multiple steps
    engine.begin_round();
    auto d3a = engine.should_continue_draft(1, 4, DraftStepSignal{0.50, 1.5, 0.7});
    CHECK(d3a.continue_draft);
    auto d3b = engine.should_continue_draft(2, 4, DraftStepSignal{0.38, 1.2, 0.9});
    // 0.50 * 0.38 = 0.19 < 0.20 -> triggers low_cumulative_prob
    CHECK(!d3b.continue_draft);
    CHECK(std::string(d3b.reason) == "low_cumulative_prob");
    CHECK(engine.snapshot().total_cutoff_skips == (3 + 3 + 2));
}

void test_rollback_on_throughput_regression() {
    AdaptiveSpecConfig cfg{};
    cfg.enabled = true;
    cfg.warmup_rounds = 4;
    cfg.ewma_tok_decay = 0.10;
    cfg.throughput_regression_ratio = 0.90;
    cfg.regression_patience = 4;
    cfg.sticky_rollback = true;

    AdaptiveSpecEngine engine(cfg);

    // Warmup at 400 tok/s (2 commits in 5.0 ms)
    for (int i = 0; i < 4; ++i) {
        engine.record_round(RoundFeedback{3, 3, 2, 5.0, 0.0});
    }
    CHECK(!engine.is_rolled_back());

    // Inject severe realized tok/s regression: 2 commits in 10.0 ms (200 tok/s)
    for (int i = 0; i < 20; ++i) {
        engine.record_round(RoundFeedback{4, 4, 2, 10.0, 0.0});
    }
    CHECK(engine.is_rolled_back());
    CHECK(engine.rollback_reason() == RollbackReason::ThroughputRegression);
    CHECK(engine.plan_draft_horizon() == kBaselineFixedT);

    // Cutoff must also bypass while rolled back.
    engine.begin_round();
    auto dec = engine.should_continue_draft(1, 3, DraftStepSignal{0.05, 0.05, 3.0});
    CHECK(dec.continue_draft);
    CHECK(std::string(dec.reason) == "bypassed");
}

void test_rollback_on_variance_spike() {
    AdaptiveSpecConfig cfg{};
    cfg.enabled = true;
    cfg.warmup_rounds = 4;
    cfg.variance_window_rounds = 4;
    cfg.max_acceptance_stddev = 0.25;
    cfg.variance_spike_patience = 2;
    cfg.throughput_regression_ratio = 0.50;  // Isolate variance guard
    cfg.sticky_rollback = true;

    AdaptiveSpecEngine engine(cfg);

    // Warmup with steady alpha ~ 0.67
    for (int i = 0; i < 4; ++i) {
        engine.record_round(RoundFeedback{3, 3, 3, 5.0, 0.0});
    }
    CHECK(!engine.is_rolled_back());

    // Alternate extreme 4-round blocks: all rejected (alpha=0) vs all accepted (alpha=1)
    for (int block = 0; block < 8; ++block) {
        const bool high = (block % 2 == 0);
        for (int r = 0; r < 4; ++r) {
            const int t = engine.plan_draft_horizon();
            const int committed = high ? (t + 1) : 1;
            const double ms = static_cast<double>(committed) * 2.5;  // Keep tok/s constant
            engine.record_round(RoundFeedback{t, t, committed, ms, 0.0});
        }
    }
    CHECK(engine.is_rolled_back());
    CHECK(engine.rollback_reason() == RollbackReason::AcceptanceVarianceSpike);
    CHECK(engine.plan_draft_horizon() == kBaselineFixedT);
}

void test_three_workload_regimes() {
    constexpr std::size_t kRounds = 2000;

    AdaptiveSpecConfig cfg{};
    cfg.enabled = true;
    // Use calibrated defaults from AdaptiveSpecConfig.

    const std::array<RegimeSpec, 3> regimes = {{
        // Mean alpha = 0.25 (novel hard reasoning)
        {"novel_hard_reasoning (alpha=0.25)", 0.25, 0.15, 0.65, 0.17941176, 1001ULL},
        // Mean alpha = 0.65 (mixed code / JA)
        {"mixed_code_ja        (alpha=0.65)", 0.65, 0.70, 0.85, 0.18333333, 2002ULL},
        // Mean alpha = 0.92 (repetitive template)
        {"repetitive_template  (alpha=0.92)", 0.92, 0.90, 0.96, 0.56, 3003ULL},
    }};

    std::cout << "=== RX 7800 XT Track B AdaptiveSpecEngine Simulation (N=" << kRounds
              << " rounds/regime) ===\n";
    std::cout << std::fixed << std::setprecision(2);

    for (std::size_t i = 0; i < regimes.size(); ++i) {
        const auto& reg = regimes[i];
        const SimResult base = run_regime_sim(reg, cfg, /*force_fixed_t3=*/true, kRounds);
        const SimResult adap = run_regime_sim(reg, cfg, /*force_fixed_t3=*/false, kRounds);

        const double bytes_reduction_pct =
            100.0 * (base.bytes_per_commit - adap.bytes_per_commit) / base.bytes_per_commit;
        const double speedup_pct =
            100.0 * (adap.modeled_tok_per_sec - base.modeled_tok_per_sec) / base.modeled_tok_per_sec;

        std::cout << "Regime: " << reg.name << "\n"
                  << "  Fixed T=3 : " << (base.bytes_per_commit / 1e6) << " MB/tok | "
                  << base.modeled_tok_per_sec << " tok/s\n"
                  << "  Track B   : " << (adap.bytes_per_commit / 1e6) << " MB/tok | "
                  << adap.modeled_tok_per_sec << " tok/s"
                  << " | avg_T_plan=" << adap.avg_planned_t
                  << " avg_T_exec=" << adap.avg_executed_t
                  << " skips=" << adap.cutoff_skips
                  << " ewma_a=" << adap.final_ewma_alpha
                  << " rollback=" << rollback_reason_str(adap.rollback_reason) << "\n"
                  << "  Delta     : " << bytes_reduction_pct << "% bytes/tok reduction | +"
                  << speedup_pct << "% modeled tok/s\n";

        CHECK(!adap.rolled_back);

        if (i == 0) {
            // Novel hard reasoning (alpha=0.25): must beat fixed T=3 significantly.
            CHECK(adap.bytes_per_commit < base.bytes_per_commit);
            CHECK(bytes_reduction_pct > 5.0);
            CHECK(adap.avg_executed_t < 1.5);
        } else if (i == 1) {
            // Mixed code/JA (alpha=0.65): must beat or match fixed T=3 and save bytes via cutoff.
            CHECK(adap.bytes_per_commit <= base.bytes_per_commit);
            CHECK(adap.cutoff_skips > 0);
        } else if (i == 2) {
            // Repetitive template (alpha=0.92): must expand toward T=6 and beat fixed T=3 by >15%.
            CHECK(adap.bytes_per_commit < base.bytes_per_commit);
            CHECK(bytes_reduction_pct > 15.0);
            CHECK(adap.avg_planned_t > 5.5);
        }
    }
}

}  // namespace

int main() {
    test_default_off_and_invariants();
    test_roofline_horizon_selection();
    test_confidence_cutoff_gates();
    test_rollback_on_throughput_regression();
    test_rollback_on_variance_spike();
    test_three_workload_regimes();

    if (g_failures > 0) {
        std::cerr << "\n[SUMMARY] FAILED with " << g_failures << " failure(s).\n";
        return EXIT_FAILURE;
    }
    std::cout << "\n[SUMMARY] ALL TESTS PASSED (0 failures).\n";
    return EXIT_SUCCESS;
}
