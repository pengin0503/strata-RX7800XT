// engine/tests/ple_mall_joint_prefetch_test.cpp
//
// Pack 23 Lane 6 (Track B: NOVEL ORIGINAL TECHNIQUE #11):
// Standalone C++20 unit test suite for PLE-MALL-Prefetch
// (Per-Layer Embedding Q5_1 + MoE Expert Joint Infinity Cache Pinning).

#include "strata/core/ple_mall_joint_prefetch.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

int g_tests_passed = 0;

void fail(const char* expr, int line) {
    std::fprintf(stderr, "FAIL at line %d: %s\n", line, expr);
    std::exit(1);
}

#define CHECK(expr)                    \
    do {                               \
        if (!(expr)) {                 \
            fail(#expr, __LINE__);     \
        }                              \
    } while (0)

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

bool approx_eq(double a, double b, double tol = 1e-6) {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= tol;
}

void test_dynamic_env_toggle() {
    using namespace strata::core;

    // Default OFF when unset or any non-"1" value.
    set_env_var(kEnvPleMallPrefetch, nullptr);
    CHECK(!ple_mall_prefetch_enabled());

    set_env_var(kEnvPleMallPrefetch, "");
    CHECK(!ple_mall_prefetch_enabled());

    set_env_var(kEnvPleMallPrefetch, "0");
    CHECK(!ple_mall_prefetch_enabled());

    set_env_var(kEnvPleMallPrefetch, "true");
    CHECK(!ple_mall_prefetch_enabled());

    set_env_var(kEnvPleMallPrefetch, "2");
    CHECK(!ple_mall_prefetch_enabled());

    // Dynamically turns ON with exact "1".
    set_env_var(kEnvPleMallPrefetch, "1");
    CHECK(ple_mall_prefetch_enabled());
    {
        PleMallJointPrefetchPlanner planner(PleMallPlannerConfig::for_rx7800xt());
        PleMallLayerRequest req;
        req.ple_row_bytes = ple_row_bytes_for_dim(256u, PleQuantFormat::Q5_1);
        req.layer_l_tokens = {10u, 20u};
        req.layer_l_compute_us = 100.0;
        const auto plan = planner.plan(req);
        CHECK(plan.env_enabled);
    }

    // Dynamically turns OFF again (proves NEVER static-const cached).
    set_env_var(kEnvPleMallPrefetch, "0");
    CHECK(!ple_mall_prefetch_enabled());
    {
        PleMallJointPrefetchPlanner planner(PleMallPlannerConfig::for_rx7800xt());
        PleMallLayerRequest req;
        req.ple_row_bytes = ple_row_bytes_for_dim(256u, PleQuantFormat::Q5_1);
        req.layer_l_tokens = {10u, 20u};
        req.layer_l_compute_us = 100.0;
        const auto plan = planner.plan(req);
        CHECK(!plan.env_enabled);
    }

    set_env_var(kEnvPleMallPrefetch, nullptr);
    CHECK(!ple_mall_prefetch_enabled());
    ++g_tests_passed;
}

void test_speculative_tree_token_deduplication() {
    using namespace strata::core;

    // Strata PLE Q5_1 row for hidden_dim=2048: 64 blocks * 24 B = 1536 B/row.
    const std::uint64_t row_bytes = ple_row_bytes_for_dim(2048u, PleQuantFormat::Q5_1);
    CHECK(row_bytes == 1536ULL);

    // Speculative draft tree with 16 nodes but only 4 unique token IDs (shared prefix & branches).
    const std::vector<std::uint32_t> draft_tree = {
        42u, 101u, 42u, 777u, 101u, 42u, 999u, 777u,
        42u, 101u, 999u, 42u, 777u, 101u, 42u, 999u
    };

    const auto dedup = PleMallJointPrefetchPlanner::deduplicate_tree_tokens(draft_tree, row_bytes);
    CHECK(dedup.raw_token_count == 16ULL);
    CHECK(dedup.unique_token_count == 4ULL);
    CHECK(dedup.duplicate_token_count == 12ULL);
    CHECK(dedup.raw_ple_bytes == 16ULL * 1536ULL);
    CHECK(dedup.dedup_ple_bytes == 4ULL * 1536ULL);
    CHECK(dedup.saved_ple_bytes == 12ULL * 1536ULL);
    CHECK(approx_eq(dedup.dedup_savings_ratio, 0.75));
    CHECK(dedup.unique_token_ids.size() == 4u);
    // Deterministic first-seen order preserved.
    CHECK(dedup.unique_token_ids[0] == 42u);
    CHECK(dedup.unique_token_ids[1] == 101u);
    CHECK(dedup.unique_token_ids[2] == 777u);
    CHECK(dedup.unique_token_ids[3] == 999u);
    ++g_tests_passed;
}

void test_rx7800xt_joint_ple_moe_52mib_budget() {
    using namespace strata::core;

    PleMallJointPrefetchPlanner planner(PleMallPlannerConfig::for_rx7800xt());
    CHECK(planner.config().safe_pin_budget_bytes == (52ULL << 20));

    PleMallLayerRequest req;
    req.layer_index = 12u;
    // Large PLE row (e.g. 4096 dim Q5_1 = 3072 B) with 64 draft tokens -> 16 unique tokens.
    req.ple_row_bytes = ple_row_bytes_for_dim(4096u, PleQuantFormat::Q5_1);
    CHECK(req.ple_row_bytes == 3072ULL);
    for (std::uint32_t i = 0; i < 64u; ++i) {
        req.layer_l_tokens.push_back(1000u + (i % 16u));
    }

    // Predicted Layer L+1 MoE experts (IQ3_XXS ~6 MiB each): 10 experts = 60 MiB total (> 52 MiB).
    // Include one duplicate expert_id to verify expert deduplication and one shared expert.
    const std::uint64_t expert_bytes = 6ULL << 20;  // 6 MiB
    req.layer_l1_experts = {
        {1u, expert_bytes, 0.15, false},
        {2u, expert_bytes, 0.85, false},
        {3u, expert_bytes, 0.92, false},
        {4u, expert_bytes, 0.10, true},   // Shared expert: prioritized first
        {5u, expert_bytes, 0.78, false},
        {6u, expert_bytes, 0.65, false},
        {7u, expert_bytes, 0.55, false},
        {8u, expert_bytes, 0.45, false},
        {9u, expert_bytes, 0.35, false},
        {10u, expert_bytes, 0.25, false},
        {3u, expert_bytes, 0.99, false},  // Duplicate expert_id=3 must be ignored
    };
    req.layer_l_compute_us = 250.0;

    const auto plan = planner.plan(req);
    CHECK(plan.arch == PleMallTargetArch::Rx7800XtGfx1101);
    CHECK(plan.fits_cache_budget);
    CHECK(plan.total_pinned_bytes <= (52ULL << 20));
    CHECK(plan.pinned_layer_l_ple_bytes == 16ULL * 3072ULL);
    CHECK(plan.pinned_layer_l1_ple_bytes == 16ULL * 3072ULL);
    CHECK(plan.spilled_layer_l_ple_bytes == 0ULL);
    CHECK(plan.spilled_layer_l1_ple_bytes == 0ULL);

    // 52 MiB - 96 KiB leaves 51.9 MiB -> exactly 8 experts (48 MiB) fit, 2 experts (12 MiB) spill to DDR5.
    CHECK(plan.pinned_expert_ids.size() == 8u);
    CHECK(plan.spilled_expert_ids.size() == 2u);
    CHECK(plan.pinned_layer_l1_moe_bytes == 48ULL << 20);
    CHECK(plan.spilled_layer_l1_moe_bytes == 12ULL << 20);
    // Shared expert 4 is pinned first, followed by highest score expert 3, then 2, 5, 6, 7, 8, 9.
    CHECK(plan.pinned_expert_ids[0] == 4u);
    CHECK(plan.pinned_expert_ids[1] == 3u);
    CHECK(plan.pinned_expert_ids[2] == 2u);
    // Lowest-score experts 10 (0.25) and 1 (0.15) spill to Host DDR5 (0-SSD PASS).
    CHECK(plan.spilled_expert_ids[0] == 10u);
    CHECK(plan.spilled_expert_ids[1] == 1u);
    CHECK(plan.total_ram_spill_bytes == 12ULL << 20);
    CHECK(plan.ssd_io_bytes == 0ULL);
    CHECK(plan.zero_ssd_pass_verified);
    CHECK(plan.cache_utilization_ratio > 0.90 && plan.cache_utilization_ratio <= 1.0);
    ++g_tests_passed;
}

void test_async_ple_prefetch_hides_behind_layer_l_compute() {
    using namespace strata::core;

    PleMallJointPrefetchPlanner planner(PleMallPlannerConfig::for_rx7800xt());

    // Case 1: Full hide — Layer L+1 PLE transfer << Layer L GDN/Attention compute window.
    PleMallLayerRequest req;
    req.layer_index = 5u;
    req.ple_row_bytes = ple_row_bytes_for_dim(2048u, PleQuantFormat::Q5_1);  // 1536 B
    // 32 unique tokens -> 49,152 B. At 24 GB/s (24,000 B/us), transfer = 2.048 us + 2.5 us launch = 4.548 us.
    for (std::uint32_t i = 0; i < 32u; ++i) {
        req.layer_l_tokens.push_back(500u + i);
    }
    req.layer_l_compute_us = 120.0;  // Typical Layer L GDN/Attention compute window

    const auto full_hide = planner.plan(req);
    CHECK(full_hide.async_ple_prefetch_scheduled);
    CHECK(approx_eq(full_hide.exposed_ple_stall_us, 0.0));
    CHECK(approx_eq(full_hide.prefetch_hidden_ratio, 1.0));
    CHECK(full_hide.ple_prefetch_transfer_us > 4.0 && full_hide.ple_prefetch_transfer_us < 5.0);
    CHECK(full_hide.prefetch_issue_offset_us > 110.0);

    // Case 2: Partial hide — tiny compute window (2.0 us < 4.548 us transfer).
    req.layer_l_compute_us = 2.0;
    const auto partial_hide = planner.plan(req);
    CHECK(partial_hide.async_ple_prefetch_scheduled);
    CHECK(partial_hide.exposed_ple_stall_us > 2.5);
    CHECK(partial_hide.prefetch_hidden_ratio > 0.0 && partial_hide.prefetch_hidden_ratio < 1.0);
    CHECK(approx_eq(partial_hide.hidden_ple_transfer_us + partial_hide.exposed_ple_stall_us,
                    partial_hide.ple_prefetch_transfer_us));
    CHECK(approx_eq(partial_hide.prefetch_issue_offset_us, 0.0));

    // Case 3: Zero compute window -> 0% hidden, 100% exposed.
    req.layer_l_compute_us = 0.0;
    const auto no_hide = planner.plan(req);
    CHECK(approx_eq(no_hide.prefetch_hidden_ratio, 0.0));
    CHECK(approx_eq(no_hide.exposed_ple_stall_us, no_hide.ple_prefetch_transfer_us));
    ++g_tests_passed;
}

void test_rtx3060_l2_fallback() {
    using namespace strata::core;

    PleMallJointPrefetchPlanner planner(PleMallPlannerConfig::for_rtx3060());
    CHECK(planner.config().arch == PleMallTargetArch::Rtx3060Sm86);
    CHECK(planner.config().safe_pin_budget_bytes == kPleMallRtx3060L2SafePinBytes);
    CHECK(planner.config().safe_pin_budget_bytes == 2516582ULL);

    PleMallLayerRequest req;
    req.layer_index = 2u;
    req.ple_row_bytes = ple_row_bytes_for_dim(2048u, PleQuantFormat::Q5_1);  // 1536 B
    for (std::uint32_t i = 0; i < 64u; ++i) {
        req.layer_l_tokens.push_back(i % 16u);  // 16 unique tokens -> 24,576 B per layer
    }
    // 1 MiB micro-expert fits in 2.4 MiB L2 alongside PLE; 6 MiB full expert spills to DDR5 RAM.
    req.layer_l1_experts = {
        {101u, 1ULL << 20, 0.90, true},
        {102u, 1ULL << 20, 0.80, false},
        {103u, 6ULL << 20, 0.95, false},
    };
    req.layer_l_compute_us = 80.0;

    const auto plan = planner.plan(req);
    CHECK(plan.arch == PleMallTargetArch::Rtx3060Sm86);
    CHECK(plan.fits_cache_budget);
    CHECK(plan.total_pinned_bytes <= kPleMallRtx3060L2SafePinBytes);
    CHECK(plan.pinned_layer_l_ple_bytes == 16ULL * 1536ULL);
    CHECK(plan.pinned_layer_l1_ple_bytes == 16ULL * 1536ULL);
    // Shared expert 101 (1 MiB) + expert 102 (1 MiB) fit; 6 MiB expert 103 spills cleanly to DDR5.
    CHECK(plan.pinned_expert_ids.size() == 2u);
    CHECK(plan.spilled_expert_ids.size() == 1u);
    CHECK(plan.spilled_expert_ids[0] == 103u);
    CHECK(approx_eq(plan.exposed_ple_stall_us, 0.0));
    CHECK(plan.ssd_io_bytes == 0ULL);
    CHECK(plan.zero_ssd_pass_verified);
    ++g_tests_passed;
}

void test_zero_ssd_pass_strict_enforcement() {
    using namespace strata::core;

    PleMallPlannerConfig cfg = PleMallPlannerConfig::for_rx7800xt();
    cfg.enforce_zero_ssd_pass = false;
    cfg.spill_tier = PleMallStorageTier::ForbiddenSsd;

    PleMallJointPrefetchPlanner planner(cfg);
    PleMallLayerRequest req;
    req.ple_row_bytes = 1536ULL;
    req.layer_l_tokens = {1u, 2u, 3u};
    req.layer_l1_experts = {{7u, 64ULL << 20, 0.9, false}};  // Oversized -> must spill to DDR5, NEVER SSD
    req.layer_l_compute_us = 50.0;
    req.request_ssd_offload = true;

    const auto plan = planner.plan(req);
    CHECK(plan.zero_ssd_pass_verified);
    CHECK(plan.ssd_io_bytes == 0ULL);
    CHECK(plan.ssd_offload_blocked);
    CHECK(plan.effective_spill_tier == PleMallStorageTier::HostDdr5Pinned);
    CHECK(plan.status == PleMallPlanStatus::SsdOffloadBlocked);
    CHECK(plan.total_ram_spill_bytes == (64ULL << 20));
    ++g_tests_passed;
}

void test_overflow_zero_dim_and_nan_safety() {
    using namespace strata::core;

    // Zero-dim PLE row & empty request.
    CHECK(ple_row_bytes_for_dim(0u, PleQuantFormat::Q5_1) == 0ULL);
    CHECK(ple_row_bytes_for_dim(33u, PleQuantFormat::Q5_1) == 48ULL);
    CHECK(ple_row_bytes_for_dim(std::numeric_limits<std::uint64_t>::max(), PleQuantFormat::Fp16) ==
          std::numeric_limits<std::uint64_t>::max());

    // Saturating uint64 arithmetic never wraps.
    const std::uint64_t umax = std::numeric_limits<std::uint64_t>::max();
    CHECK(ple_mall_sat_add(umax - 10ULL, 100ULL) == umax);
    CHECK(ple_mall_sat_mul(umax / 2ULL, 4ULL) == umax);

    // Empty / zero-dim plan.
    {
        PleMallJointPrefetchPlanner planner(PleMallPlannerConfig::for_rx7800xt());
        PleMallLayerRequest empty_req;
        const auto plan = planner.plan(empty_req);
        CHECK(plan.status == PleMallPlanStatus::ZeroDimOrEmpty);
        CHECK(plan.total_pinned_bytes == 0ULL);
        CHECK(plan.ssd_io_bytes == 0ULL);
        CHECK(approx_eq(plan.prefetch_hidden_ratio, 1.0));
        CHECK(approx_eq(plan.exposed_ple_stall_us, 0.0));
    }

    // NaN / Inf / negative config & request values are sanitized safely.
    {
        PleMallPlannerConfig bad_cfg = PleMallPlannerConfig::for_rx7800xt();
        bad_cfg.safe_pin_budget_bytes = 512ULL << 20;  // Exceeds 64 MiB MALL -> clamped to 52 MiB
        bad_cfg.pcie_effective_gbps = std::numeric_limits<double>::quiet_NaN();
        bad_cfg.async_launch_overhead_us = -5.0;
        bad_cfg.host_ddr5_budget_bytes = 0u;

        PleMallJointPrefetchPlanner planner(bad_cfg);
        CHECK(planner.config().safe_pin_budget_bytes == kPleMallRx7800XtSafePinBytes);
        CHECK(std::isfinite(planner.config().pcie_effective_gbps) && planner.config().pcie_effective_gbps > 0.0);
        CHECK(std::isfinite(planner.config().async_launch_overhead_us) &&
              planner.config().async_launch_overhead_us >= 0.0);

        PleMallLayerRequest bad_req;
        bad_req.ple_row_bytes = umax / 2ULL;  // Huge row bytes -> saturating mul, spills cleanly without UB
        bad_req.layer_l_tokens = {1u, 2u, 3u, 1u};
        bad_req.layer_l_compute_us = std::numeric_limits<double>::quiet_NaN();
        bad_req.layer_l1_experts = {
            {1u, 4ULL << 20, std::numeric_limits<double>::quiet_NaN(), false},
            {2u, 4ULL << 20, std::numeric_limits<double>::infinity(), false},
            {3u, 4ULL << 20, -10.0, false},
        };

        const auto plan = planner.plan(bad_req);
        CHECK(plan.inputs_sanitized);
        CHECK(plan.fits_cache_budget);
        CHECK(plan.total_pinned_bytes <= kPleMallRx7800XtSafePinBytes);
        CHECK(std::isfinite(plan.ple_prefetch_transfer_us));
        CHECK(std::isfinite(plan.exposed_ple_stall_us));
        CHECK(std::isfinite(plan.prefetch_hidden_ratio));
        CHECK(plan.prefetch_hidden_ratio >= 0.0 && plan.prefetch_hidden_ratio <= 1.0);
        CHECK(plan.ssd_io_bytes == 0ULL);
        CHECK(plan.zero_ssd_pass_verified);
    }

    ++g_tests_passed;
}


void test_adversarial_cap_saturation_and_transfer_overflow() {
    using namespace strata::core;

    // Regression 1: RX 7800 XT 52 MiB safe pin cap must clamp 60 MiB (<= 64 MiB total, > 52 MiB safe).
    {
        PleMallPlannerConfig cfg = PleMallPlannerConfig::for_rx7800xt();
        cfg.safe_pin_budget_bytes = 60ULL << 20;
        PleMallJointPrefetchPlanner planner(cfg);
        CHECK(planner.config().safe_pin_budget_bytes == kPleMallRx7800XtSafePinBytes);

        PleMallLayerRequest req;
        req.ple_row_bytes = 1536ULL;
        req.layer_l_tokens = {1u, 2u};
        req.layer_l1_experts = {
            {1u, 30ULL << 20, 0.9, false},
            {2u, 28ULL << 20, 0.8, false},  // 30+28=58 MiB > 52 MiB -> must spill
        };
        req.layer_l_compute_us = 100.0;
        const auto plan = planner.plan(req);
        CHECK(plan.inputs_sanitized);
        CHECK(plan.safe_pin_budget_bytes == kPleMallRx7800XtSafePinBytes);
        CHECK(plan.total_pinned_bytes <= kPleMallRx7800XtSafePinBytes);
        CHECK(plan.pinned_expert_ids.size() == 1u);
        CHECK(plan.spilled_expert_ids.size() == 1u);
    }

    // Regression 1b: RTX 3060 2.4 MiB safe L2 cap must clamp 2.9 MiB (<= 3 MiB total, > 2.4 MiB safe).
    {
        PleMallPlannerConfig cfg = PleMallPlannerConfig::for_rtx3060();
        cfg.safe_pin_budget_bytes = 3000000ULL;
        PleMallJointPrefetchPlanner planner(cfg);
        CHECK(planner.config().safe_pin_budget_bytes == kPleMallRtx3060L2SafePinBytes);
    }

    // Regression 2: Saturated raw/dedup PLE bytes must not collapse saved_ple_bytes or ratio to 0.
    {
        const std::uint64_t umax = std::numeric_limits<std::uint64_t>::max();
        const std::uint64_t huge_row = (umax / 2ULL) + 1ULL;
        const std::vector<std::uint32_t> tokens = {1u, 2u, 1u, 3u};  // 4 raw, 3 unique, 1 dup
        const auto dedup = PleMallJointPrefetchPlanner::deduplicate_tree_tokens(tokens, huge_row);
        CHECK(dedup.raw_ple_bytes == umax);
        CHECK(dedup.dedup_ple_bytes == umax);
        CHECK(dedup.saved_ple_bytes == huge_row);
        CHECK(approx_eq(dedup.dedup_savings_ratio, 0.25));
    }

    // Regression 3: Huge transfer time overflow to +Inf must mark sanitized and NOT report 0 us / 100% hidden.
    {
        PleMallPlannerConfig cfg = PleMallPlannerConfig::for_rx7800xt();
        cfg.pcie_effective_gbps = 1e-305;  // finite > 0, but prefetch_bytes / (gbps*1000) -> +Inf
        PleMallJointPrefetchPlanner planner(cfg);

        PleMallLayerRequest req;
        req.ple_row_bytes = 1ULL << 50;
        req.layer_l_tokens = {1u};
        req.layer_l_compute_us = 100.0;
        const auto plan = planner.plan(req);
        CHECK(plan.inputs_sanitized);
        CHECK(std::isfinite(plan.ple_prefetch_transfer_us));
        CHECK(plan.ple_prefetch_transfer_us > 1e100);
        CHECK(std::isfinite(plan.exposed_ple_stall_us));
        CHECK(plan.exposed_ple_stall_us > 1e100);
        CHECK(approx_eq(plan.prefetch_hidden_ratio, 0.0));
    }

    // Regression 3b: Huge pcie_effective_gbps where gbps * 1000.0 overflows to +Inf is sanitized in config.
    {
        PleMallPlannerConfig cfg = PleMallPlannerConfig::for_rx7800xt();
        cfg.pcie_effective_gbps = 1e307;
        PleMallJointPrefetchPlanner planner(cfg);
        CHECK(approx_eq(planner.config().pcie_effective_gbps, kPleMallRx7800XtDefaultPcieGbps));
    }

    // Regression 4: Zero-byte duplicate expert must not poison a subsequent valid entry with the same expert_id.
    {
        PleMallJointPrefetchPlanner planner(PleMallPlannerConfig::for_rx7800xt());
        PleMallLayerRequest req;
        req.ple_row_bytes = 1536ULL;
        req.layer_l_tokens = {1u, 2u, 1u};
        req.layer_l1_experts = {
            {77u, 0ULL, 0.99, false},        // invalid zero-byte duplicate
            {77u, 4ULL << 20, 0.95, false},  // valid expert_id=77 must still be admitted
        };
        req.layer_l_compute_us = 100.0;
        const auto plan = planner.plan(req);
        CHECK(plan.pinned_expert_ids.size() == 1u && plan.pinned_expert_ids[0] == 77u);
        CHECK(plan.pinned_layer_l1_moe_bytes == (4ULL << 20));
        CHECK(plan.total_pinned_bytes <= kPleMallRx7800XtSafePinBytes);
    }

    ++g_tests_passed;
}

}  // namespace

int main() {
    test_dynamic_env_toggle();
    test_speculative_tree_token_deduplication();
    test_rx7800xt_joint_ple_moe_52mib_budget();
    test_async_ple_prefetch_hides_behind_layer_l_compute();
    test_rtx3060_l2_fallback();
    test_zero_ssd_pass_strict_enforcement();
    test_overflow_zero_dim_and_nan_safety();
    test_adversarial_cap_saturation_and_transfer_overflow();

    std::printf("ALL %d PLE-MALL-Prefetch tests passed!\n", g_tests_passed);
    return 0;
}
