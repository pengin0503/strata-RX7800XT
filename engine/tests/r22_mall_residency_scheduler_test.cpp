#include "strata/memory/r22_mall_residency_scheduler.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace strata::memory::r22;

// Hard invariant: alignas(16) on all structs.
static_assert(alignof(Gfx11CacheHint) >= 16, "Gfx11CacheHint must be alignas(16)");
static_assert(alignof(MallResidencyConfig) >= 16, "MallResidencyConfig must be alignas(16)");
static_assert(alignof(TensorResidencySpec) >= 16, "TensorResidencySpec must be alignas(16)");
static_assert(alignof(TensorResidencyAssignment) >= 16,
              "TensorResidencyAssignment must be alignas(16)");
static_assert(alignof(ThrashInvariantReport) >= 16,
              "ThrashInvariantReport must be alignas(16)");
static_assert(alignof(Gddr6TrafficModel) >= 16, "Gddr6TrafficModel must be alignas(16)");
static_assert(alignof(MallSchedulePlan) >= 16, "MallSchedulePlan must be alignas(16)");

namespace {

bool approx_eq(double a, double b, double eps = 1e-6) {
    return std::fabs(a - b) <= eps;
}

void test_default_off_opt_in() {
    ::unsetenv("STRATA_R22_MALL_RESIDENCY_PLAN");
    ::unsetenv("STRATA_R22_MALL_CAP_MIB");
    MallResidencyConfig cfg = load_config_from_env();
    assert(!cfg.enabled);
    assert(cfg.mall_cap_bytes == 56ULL * kMiB);
    assert(cfg.min_headroom_bytes == 8ULL * kMiB);

    MallResidencyScheduler sched(cfg);
    auto specs = make_rx7800xt_regime_workload(DecodeRegime::T1);
    auto plan = sched.schedule(specs);

    assert(!plan.enabled);
    assert(plan.valid_config);
    assert(plan.total_pinned_bytes == 0);
    assert(plan.headroom_bytes == 64ULL * kMiB);
    assert(approx_eq(plan.total_saved_gddr6_bytes_per_token, 0.0));
    assert(plan.invariants.all_passed);
    assert(plan.invariants.delta_kld_zero);
    for (const auto& a : plan.assignments) {
        assert(a.policy == CachePolicy::DefaultCoherent);
        assert(a.is_pinned == 0);
    }

    auto traffic = sched.evaluate_traffic_model(
        DecodeRegime::T1, kBaselineT1DramMBPerTok, plan);
    assert(approx_eq(traffic.saved_dram_mb_per_tok, 0.0));
    assert(approx_eq(traffic.scheduled_dram_mb_per_tok, kBaselineT1DramMBPerTok));
    assert(approx_eq(traffic.emp_speedup_ratio, 1.0));
}

void test_dynamic_env_toggle_and_cap_clamping() {
    ::setenv("STRATA_R22_MALL_RESIDENCY_PLAN", "1", 1);
    ::setenv("STRATA_R22_MALL_CAP_MIB", "62", 1);  // Exceeds 56 MiB safe cap -> must clamp
    MallResidencyConfig cfg1 = load_config_from_env();
    assert(cfg1.enabled);
    assert(cfg1.mall_cap_bytes == 56ULL * kMiB);

    ::setenv("STRATA_R22_MALL_CAP_MIB", "40", 1);
    MallResidencyConfig cfg2 = load_config_from_env();
    assert(cfg2.enabled);
    assert(cfg2.mall_cap_bytes == 40ULL * kMiB);

    // Toggle back OFF dynamically (proves zero static-const env caching).
    ::setenv("STRATA_R22_MALL_RESIDENCY_PLAN", "0", 1);
    MallResidencyConfig cfg3 = load_config_from_env();
    assert(!cfg3.enabled);

    ::unsetenv("STRATA_R22_MALL_RESIDENCY_PLAN");
    ::unsetenv("STRATA_R22_MALL_CAP_MIB");
}

void test_determinism_under_permutation() {
    MallResidencyConfig cfg{};
    cfg.enabled = true;
    MallResidencyScheduler sched(cfg);

    auto specs_fwd = make_rx7800xt_regime_workload(DecodeRegime::Decode32K);
    auto specs_rev = specs_fwd;
    std::reverse(specs_rev.begin(), specs_rev.end());

    auto plan_fwd = sched.schedule(specs_fwd);
    auto plan_rev = sched.schedule(specs_rev);

    assert(plan_fwd.total_pinned_bytes == plan_rev.total_pinned_bytes);
    assert(approx_eq(plan_fwd.total_saved_gddr6_bytes_per_token,
                     plan_rev.total_saved_gddr6_bytes_per_token));
    assert(plan_fwd.assignments.size() == plan_rev.assignments.size());
    for (size_t i = 0; i < plan_fwd.assignments.size(); ++i) {
        assert(plan_fwd.assignments[i].tensor_id == plan_rev.assignments[i].tensor_id);
        assert(plan_fwd.assignments[i].policy == plan_rev.assignments[i].policy);
        assert(plan_fwd.assignments[i].is_pinned == plan_rev.assignments[i].is_pinned);
        assert(plan_fwd.assignments[i].hint == plan_rev.assignments[i].hint);
    }
}

void test_exact_knapsack_beats_greedy() {
    // Classic 0/1 knapsack trap with cap = 10 MiB:
    // Item 1: 6 MiB, saves 60 MiB/tok (density 10.0)
    // Item 2: 5 MiB, saves 45 MiB/tok (density  9.0)
    // Item 3: 5 MiB, saves 45 MiB/tok (density  9.0)
    // Greedy by density picks Item 1 (60 MiB/tok).
    // Exact 0/1 DP picks Items 2 + 3 (90 MiB/tok, 10 MiB <= cap).
    MallResidencyConfig cfg{};
    cfg.enabled = true;
    cfg.strict_priority_tiers = false;
    cfg.mall_cap_bytes = 10ULL * kMiB;
    cfg.min_headroom_bytes = 8ULL * kMiB;

    std::vector<TensorResidencySpec> specs;
    specs.push_back(TensorResidencySpec{
        1, TensorCategory::PleHotCache, 1, false, 0,
        6ULL * kMiB, 60ULL * kMiB, 1.0, 0.0});
    specs.push_back(TensorResidencySpec{
        2, TensorCategory::QsaRecentKvWindow, 1, false, 0,
        5ULL * kMiB, 45ULL * kMiB, 1.0, 0.0});
    specs.push_back(TensorResidencySpec{
        3, TensorCategory::SharedActivations, 1, false, 0,
        5ULL * kMiB, 45ULL * kMiB, 1.0, 0.0});

    MallResidencyScheduler sched(cfg);
    auto plan = sched.schedule(specs);

    assert(plan.invariants.all_passed);
    assert(plan.total_pinned_bytes == 10ULL * kMiB);
    assert(approx_eq(plan.total_saved_gddr6_bytes_per_token, 90.0 * static_cast<double>(kMiB), 1.0));
    assert(plan.assignments[0].is_pinned == 0);
    assert(plan.assignments[0].policy == CachePolicy::StreamBypassMall);
    assert(plan.assignments[1].is_pinned == 1);
    assert(plan.assignments[2].is_pinned == 1);
}

void test_thrash_invariant_violation_detection() {
    MallResidencyConfig cfg{};
    cfg.enabled = true;
    cfg.mall_cap_bytes = 56ULL * kMiB;
    cfg.min_headroom_bytes = 8ULL * kMiB;

    // Case 1: Invalid config exceeding 64 MiB - 8 MiB headroom safely falls back.
    MallResidencyConfig bad_cfg = cfg;
    bad_cfg.mall_cap_bytes = 60ULL * kMiB;  // Leaves only 4 MiB < 8 MiB
    MallResidencyScheduler bad_sched(bad_cfg);
    auto bad_plan = bad_sched.schedule(make_rx7800xt_regime_workload(DecodeRegime::T1));
    assert(!bad_plan.valid_config);
    assert(bad_plan.total_pinned_bytes == 0);
    assert(!bad_plan.invariants.cap_within_total);
    assert(!bad_plan.invariants.all_passed);

    // Case 2: Corrupted assignment where a streaming tensor lacks NT=1 bypass.
    MallResidencyScheduler sched(cfg);
    auto plan = sched.schedule(make_rx7800xt_regime_workload(DecodeRegime::T1));
    assert(plan.invariants.all_passed);

    auto corrupted = plan.assignments;
    for (auto& a : corrupted) {
        if (a.category == TensorCategory::ColdRoutedMoEWeights) {
            a.policy = CachePolicy::DefaultCoherent;
            a.hint = cache_hint_for_policy(CachePolicy::DefaultCoherent);
        }
    }
    auto rep = MallResidencyScheduler::verify_thrash_avoidance_invariants(cfg, corrupted);
    assert(!rep.zero_streaming_pollution);
    assert(!rep.all_passed);

    // Case 3: Corrupted assignment exceeding 56 MiB pinned cap.
    auto overpinned = plan.assignments;
    for (auto& a : overpinned) {
        if (a.category == TensorCategory::HotMoEExperts) {
            a.is_pinned = 1;
            a.policy = CachePolicy::PinMallResident;
            a.hint = cache_hint_for_policy(CachePolicy::PinMallResident);
        }
    }
    auto rep_over = MallResidencyScheduler::verify_thrash_avoidance_invariants(cfg, overpinned);
    assert(rep_over.total_pinned_bytes == 58ULL * kMiB);
    assert(!rep_over.pinned_within_cap);
    assert(!rep_over.headroom_satisfied);
    assert(!rep_over.all_passed);
}

void test_regimes_and_print_metrics() {
    MallResidencyConfig cfg{};
    cfg.enabled = true;
    cfg.mall_cap_bytes = 56ULL * kMiB;
    cfg.min_headroom_bytes = 8ULL * kMiB;
    MallResidencyScheduler sched(cfg);

    const DecodeRegime regimes[3] = {
        DecodeRegime::T1, DecodeRegime::T3, DecodeRegime::Decode32K};

    std::cout << "=== R22 Lane 05: RX 7800 XT 64 MiB MALL Residency & Streaming-Bypass Metrics ===\n";
    std::cout << std::fixed << std::setprecision(2);

    for (DecodeRegime r : regimes) {
        auto specs = make_rx7800xt_regime_workload(r);
        auto plan = sched.schedule(specs);
        const double base_mb = baseline_dram_mb_for_regime(r);
        auto m = sched.evaluate_traffic_model(r, base_mb, plan);

        assert(plan.valid_config);
        assert(plan.invariants.all_passed);
        assert(plan.invariants.delta_kld_zero);
        assert(plan.total_pinned_bytes <= 56ULL * kMiB);
        assert(plan.headroom_bytes >= 8ULL * kMiB);
        assert(plan.invariants.pinned_count == 5);
        assert(plan.invariants.demoted_hot_count == 1);  // HotMoEExperts cleanly demoted to NT=1
        assert(plan.invariants.streaming_bypass_count == 3);
        assert(m.saved_dram_mb_per_tok > 0.0);
        assert(m.scheduled_emp_tok_s > m.baseline_emp_tok_s);

        // Verify every streaming tensor has NT=1, GLC=0, SLC=0, mall_bypass=1
        for (const auto& a : plan.assignments) {
            if (is_streaming_category(a.category)) {
                assert(a.is_pinned == 0);
                assert(a.policy == CachePolicy::StreamBypassMall);
                assert(a.hint.nt == 1 && a.hint.glc == 0 && a.hint.slc == 0 &&
                       a.hint.mall_bypass == 1);
            }
        }

        std::cout << "[" << regime_name(r) << "] "
                  << "Pinned=" << (static_cast<double>(plan.total_pinned_bytes) / kMiB) << " MiB / 56.00 MiB "
                  << "(Headroom=" << (static_cast<double>(plan.headroom_bytes) / kMiB) << " MiB) | "
                  << "Bypass=" << (static_cast<double>(plan.total_streaming_bytes) / kMiB) << " MiB | "
                  << "DRAM: " << m.baseline_dram_mb_per_tok << " -> " << m.scheduled_dram_mb_per_tok
                  << " MB/tok (-" << m.saved_dram_mb_per_tok << " MB/tok, -"
                  << m.traffic_reduction_pct << "%) | "
                  << "Raw(624GB/s): " << m.baseline_raw_tok_s << " -> " << m.scheduled_raw_tok_s
                  << " tok/s | "
                  << "Emp(540GB/s): " << m.baseline_emp_tok_s << " -> " << m.scheduled_emp_tok_s
                  << " tok/s (" << std::setprecision(4) << m.emp_speedup_ratio << "x)"
                  << std::setprecision(2) << "\n";
    }
}

}  // namespace

int main() {
    test_default_off_opt_in();
    test_dynamic_env_toggle_and_cap_clamping();
    test_determinism_under_permutation();
    test_exact_knapsack_beats_greedy();
    test_thrash_invariant_violation_detection();
    test_regimes_and_print_metrics();
    std::cout << "ALL R22 LANE 05 TESTS PASSED (Delta-KLD = 0.0, 0 thrash violations).\n";
    return 0;
}
