// engine/tests/zen5_dualstream_iq_planner_test.cpp
//
// Standalone C++20 unit tests for Pack 22 Lane 4 (Track B: Novel Technique #6):
// Zen5-DualStream-IQ: Ryzen 7 9700X AVX-512 8-Core Zero-SMT Cold-Expert
// Co-Execution & O_DIRECT Prefetch Planner.

#include "strata/core/zen5_dualstream_iq_planner.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>

namespace {

int g_tests_passed = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        std::exit(1);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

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

bool approx_eq(double a, double b, double eps = 1e-6) {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= eps;
}

void test_dynamic_env_toggle() {
    using namespace strata::core;

    // Default OFF when unset
    set_env_var(kEnvZen5DualStreamIq, nullptr);
    CHECK(!zen5_dualstream_iq_enabled());

    // Exact "1" enables dynamically
    set_env_var(kEnvZen5DualStreamIq, "1");
    CHECK(zen5_dualstream_iq_enabled());

    // Non-"1" values disable dynamically (proves NEVER static-cached)
    set_env_var(kEnvZen5DualStreamIq, "0");
    CHECK(!zen5_dualstream_iq_enabled());

    set_env_var(kEnvZen5DualStreamIq, "true");
    CHECK(!zen5_dualstream_iq_enabled());

    set_env_var(kEnvZen5DualStreamIq, "");
    CHECK(!zen5_dualstream_iq_enabled());

    // Re-enable to prove repeated dynamic toggling works
    set_env_var(kEnvZen5DualStreamIq, "1");
    CHECK(zen5_dualstream_iq_enabled());

    // Test plan_layer_if_enabled respects dynamic toggle
    Zen5DualStreamIqPlanner planner;
    Zen5LayerWorkload wl{};
    wl.requested_cold_experts = 2u;
    wl.rx7800xt_layer_time_us = 1000.0;

    set_env_var(kEnvZen5DualStreamIq, "0");
    const auto off_plan = planner.plan_layer_if_enabled(wl);
    CHECK(off_plan.valid);
    CHECK(!off_plan.feature_enabled);
    CHECK(off_plan.scheduled_cold_experts == 0u);
    CHECK(off_plan.zero_gpu_stall());
    CHECK(off_plan.is_zero_ssd_pass());

    set_env_var(kEnvZen5DualStreamIq, "1");
    const auto on_plan = planner.plan_layer_if_enabled(wl);
    CHECK(on_plan.valid);
    CHECK(on_plan.feature_enabled);
    CHECK(on_plan.scheduled_cold_experts > 0u);
    CHECK(on_plan.zero_gpu_stall());
    CHECK(on_plan.is_zero_ssd_pass());

    set_env_var(kEnvZen5DualStreamIq, nullptr);
    ++g_tests_passed;
}

void test_ryzen7_9700x_profile_and_zero_smt_partition() {
    using namespace strata::core;

    constexpr auto p = Zen5CpuProfile::ryzen7_9700x();
    CHECK(p.is_valid());
    CHECK(p.physical_cores == 8u);
    CHECK(p.logical_threads == 16u);
    CHECK(p.ccd_count == 1u);
    CHECK(!p.use_smt);
    CHECK(p.has_native_avx512);
    CHECK(p.has_avx512_vnni);
    CHECK(p.has_avx512_vbmi2);
    CHECK(p.l2_bytes_per_core == (1ULL << 20));
    CHECK(p.safe_l2_micro_tile_bytes == (512ULL << 10));
    CHECK(p.l3_bytes_total == (32ULL << 20));
    CHECK(approx_eq(p.ddr5_bandwidth_gbps, 75.0));
    CHECK(p.cache_line_bytes == 64u);
    CHECK(p.odirect_alignment_bytes == 4096u);

    // Cache-line (64B) & O_DIRECT (4096B) alignment
    CHECK(p.align_to_cache_line(0ULL) == 0ULL);
    CHECK(p.align_to_cache_line(1ULL) == 64ULL);
    CHECK(p.align_to_cache_line(64ULL) == 64ULL);
    CHECK(p.align_to_cache_line(65ULL) == 128ULL);
    CHECK(p.align_to_odirect(1ULL) == 4096ULL);
    CHECK(p.align_to_odirect(4096ULL) == 4096ULL);
    CHECK(p.align_to_odirect(4097ULL) == 8192ULL);

    // 8-physical-core Zero-SMT partition: 7 compute (0..6) + 1 IO/prefetch (7)
    Zen5DualStreamIqPlanner planner(p);
    const auto part = planner.build_thread_partition();
    CHECK(part.is_zero_smt_valid(p));
    CHECK(!part.smt_enabled);
    CHECK(part.single_ccd);
    CHECK(part.total_active_threads == 8u);
    CHECK(part.stream_a_compute_cores == 7u);
    CHECK(part.stream_b_prefetch_cores == 1u);
    CHECK(part.stream_a_core_ids.size() == 7u);
    CHECK(part.stream_b_core_ids.size() == 1u);
    for (std::uint32_t i = 0u; i < 7u; ++i) {
        CHECK(part.stream_a_core_ids[i] == i);
    }
    CHECK(part.stream_b_core_ids[0] == 7u);

    // Even if caller passes use_smt = true, planner forces Zero-SMT invariant
    Zen5CpuProfile smt_attempt = p;
    smt_attempt.use_smt = true;
    Zen5DualStreamIqPlanner enforced_planner(smt_attempt);
    CHECK(!enforced_planner.profile().use_smt);
    const auto enforced_part = enforced_planner.build_thread_partition();
    CHECK(!enforced_part.smt_enabled);
    CHECK(enforced_part.total_active_threads == 8u);

    ++g_tests_passed;
}

void test_l2_micro_tiling_across_cold_quant_formats() {
    using namespace strata::core;

    Zen5DualStreamIqPlanner planner;
    const Zen5ColdQuantFormat formats[] = {
        Zen5ColdQuantFormat::Iq3Xxs,
        Zen5ColdQuantFormat::Q4K,
        Zen5ColdQuantFormat::PleQ5_1,
    };

    for (Zen5ColdQuantFormat fmt : formats) {
        const auto tile = planner.plan_l2_micro_tiling(
            /*hidden_dim=*/4096u,
            /*intermediate_dim=*/1536u,
            /*num_projections=*/3u,
            /*batch_tokens=*/1u,
            fmt);

        CHECK(tile.valid);
        CHECK(tile.fits_in_safe_l2);
        CHECK(tile.fits_aggregate_in_l3);
        CHECK(tile.per_core_working_set_bytes <= (512ULL << 10));
        CHECK(tile.per_core_working_set_bytes > 0ULL);
        CHECK(tile.rows_per_micro_tile >= 16u);
        CHECK(tile.rows_per_micro_tile % 16u == 0u);
        CHECK(tile.micro_tiles_per_projection > 0u);
        CHECK(tile.weight_bytes_per_row % 64ULL == 0ULL);
        CHECK(tile.tile_weight_bytes % 64ULL == 0ULL);
        CHECK(tile.activation_bytes % 64ULL == 0ULL);
        CHECK(tile.output_tile_bytes % 64ULL == 0ULL);
        CHECK(tile.lut_scratch_bytes % 64ULL == 0ULL);
        CHECK(tile.expert_total_weight_bytes > 0ULL);
    }

    // Verify relative weight footprint ordering: IQ3_XXS < Q4_K < PLE Q5_1
    const auto t_iq3 = planner.plan_l2_micro_tiling(4096u, 1536u, 3u, 1u, Zen5ColdQuantFormat::Iq3Xxs);
    const auto t_q4k = planner.plan_l2_micro_tiling(4096u, 1536u, 3u, 1u, Zen5ColdQuantFormat::Q4K);
    const auto t_q51 = planner.plan_l2_micro_tiling(4096u, 1536u, 3u, 1u, Zen5ColdQuantFormat::PleQ5_1);
    CHECK(t_iq3.expert_total_weight_bytes < t_q4k.expert_total_weight_bytes);
    CHECK(t_q4k.expert_total_weight_bytes < t_q51.expert_total_weight_bytes);

    ++g_tests_passed;
}

void test_gpu_overlap_slack_cap_prevents_straggler_stalls() {
    using namespace strata::core;

    Zen5DualStreamIqPlanner planner;

    // Case 1: Generous RX 7800 XT window -> all requested cold experts fit with positive slack
    Zen5LayerWorkload generous{};
    generous.layer_index = 5u;
    generous.hidden_dim = 4096u;
    generous.intermediate_dim = 1536u;
    generous.num_projections = 3u;
    generous.batch_tokens = 1u;
    generous.requested_cold_experts = 4u;
    generous.predicted_next_layer_cold_experts = 2u;
    generous.quant_format = Zen5ColdQuantFormat::Iq3Xxs;
    generous.rx7800xt_layer_time_us = 1200.0;

    const auto p_gen = planner.plan_layer(generous);
    CHECK(p_gen.valid);
    CHECK(p_gen.scheduled_cold_experts == 4u);
    CHECK(p_gen.capped_out_experts == 0u);
    CHECK(p_gen.zero_gpu_stall());
    CHECK(p_gen.zen5_compute_time_us <= p_gen.rx7800xt_layer_time_us);
    CHECK(p_gen.gpu_overlap_slack_us >= 0.0);
    CHECK(p_gen.uncapped_gpu_stall_us == 0.0);

    // Case 2: Tight RX 7800 XT window with 8 requested cold experts ->
    // naive uncapped would stall GPU, but Zen5-DualStream-IQ caps cold experts to prevent stall!
    Zen5LayerWorkload tight = generous;
    tight.requested_cold_experts = 8u;
    tight.rx7800xt_layer_time_us = 350.0;

    const auto p_tight = planner.plan_layer(tight);
    CHECK(p_tight.valid);
    CHECK(p_tight.uncapped_gpu_stall_us > 0.0);  // Naive offload would have stalled RX 7800 XT
    CHECK(p_tight.scheduled_cold_experts > 0u);
    CHECK(p_tight.scheduled_cold_experts < tight.requested_cold_experts);
    CHECK(p_tight.capped_out_experts ==
          tight.requested_cold_experts - p_tight.scheduled_cold_experts);
    CHECK(p_tight.zero_gpu_stall());
    CHECK(p_tight.zen5_compute_time_us <= p_tight.rx7800xt_layer_time_us);
    CHECK(p_tight.gpu_overlap_slack_us >= 0.0);
    // Verify adding 1 more expert would indeed exceed the GPU window
    const double next_k_time =
        p_tight.zen5_compute_time_us + p_tight.per_expert_time_us;
    CHECK(next_k_time > p_tight.rx7800xt_layer_time_us);

    // Case 3: Ultra-tight GPU window (< sync_overhead_us) -> caps to 0 cold experts, zero stall
    Zen5LayerWorkload ultra = generous;
    ultra.requested_cold_experts = 4u;
    ultra.rx7800xt_layer_time_us = 5.0;

    const auto p_ultra = planner.plan_layer(ultra);
    CHECK(p_ultra.valid);
    CHECK(p_ultra.scheduled_cold_experts == 0u);
    CHECK(p_ultra.capped_out_experts == 4u);
    CHECK(p_ultra.zen5_compute_time_us == 0.0);
    CHECK(p_ultra.zero_gpu_stall());

    // Case 4: Slack safety factor 0.85 reserves at least 15% slack headroom
    Zen5LayerWorkload margined = generous;
    margined.requested_cold_experts = 8u;
    margined.rx7800xt_layer_time_us = 500.0;
    margined.slack_safety_factor = 0.85;

    const auto p_margin = planner.plan_layer(margined);
    CHECK(p_margin.valid);
    CHECK(p_margin.zero_gpu_stall());
    CHECK(p_margin.zen5_compute_time_us <= 500.0 * 0.85 + 1e-9);
    CHECK(p_margin.gpu_overlap_slack_us >= 500.0 * 0.15 - 1e-6);

    ++g_tests_passed;
}

void test_readonly_zero_ssd_pass_prefetch() {
    using namespace strata::core;

    Zen5DualStreamIqPlanner planner;

    // Mode A: Read-only O_DIRECT from NVMe for Layer L+1 predicted cold experts
    Zen5LayerWorkload wl_nvme{};
    wl_nvme.layer_index = 12u;
    wl_nvme.hidden_dim = 4096u;
    wl_nvme.intermediate_dim = 1536u;
    wl_nvme.requested_cold_experts = 2u;
    wl_nvme.predicted_next_layer_cold_experts = 3u;
    wl_nvme.quant_format = Zen5ColdQuantFormat::Q4K;
    wl_nvme.rx7800xt_layer_time_us = 600.0;
    wl_nvme.next_layer_in_ram = false;
    wl_nvme.next_layer_base_offset_bytes = 12345ULL;  // Unaligned input -> must be 4096B aligned

    const auto p_nvme = planner.plan_layer(wl_nvme);
    CHECK(p_nvme.valid);
    CHECK(p_nvme.is_zero_ssd_pass());
    CHECK(p_nvme.prefetch.zero_ssd_writes);
    CHECK(p_nvme.prefetch.total_write_bytes == 0ULL);
    CHECK(p_nvme.prefetch.has_dedicated_prefetch_core);
    CHECK(p_nvme.prefetch.prefetch_core_id == 7u);
    CHECK(p_nvme.prefetch.access_mode == Zen5IoAccessMode::ReadOnlyODirect);
    CHECK(p_nvme.prefetch.descriptors.size() == 3u);
    for (std::size_t i = 0; i < p_nvme.prefetch.descriptors.size(); ++i) {
        const auto& d = p_nvme.prefetch.descriptors[i];
        CHECK(d.target_layer_index == 13u);
        CHECK(d.expert_slot_index == i);
        CHECK(d.access_mode == Zen5IoAccessMode::ReadOnlyODirect);
        CHECK(d.is_read_only);
        CHECK(d.write_bytes == 0ULL);
        CHECK(d.aligned_offset_bytes % 4096ULL == 0ULL);
        CHECK(d.aligned_read_bytes % 4096ULL == 0ULL);
        CHECK(d.aligned_read_bytes > 0ULL);
    }

    // Mode B: Read-only RAM prefetch when Layer L+1 is already in DDR5
    Zen5LayerWorkload wl_ram = wl_nvme;
    wl_ram.next_layer_in_ram = true;
    const auto p_ram = planner.plan_layer(wl_ram);
    CHECK(p_ram.valid);
    CHECK(p_ram.is_zero_ssd_pass());
    CHECK(p_ram.prefetch.access_mode == Zen5IoAccessMode::ReadOnlyRamPrefetch);
    CHECK(p_ram.prefetch.total_write_bytes == 0ULL);
    for (const auto& d : p_ram.prefetch.descriptors) {
        CHECK(d.is_read_only);
        CHECK(d.write_bytes == 0ULL);
        CHECK(d.aligned_offset_bytes % 64ULL == 0ULL);
        CHECK(d.aligned_read_bytes % 64ULL == 0ULL);
    }

    ++g_tests_passed;
}

void test_nan_inf_zero_dim_and_overflow_safety() {
    using namespace strata::core;

    Zen5DualStreamIqPlanner planner;
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    const double inf_v = std::numeric_limits<double>::infinity();

    // NaN / +Inf / -Inf / negative GPU time -> safe fallback, zero stall, 0-SSD PASS
    const double bad_gpu_times[] = {nan_v, inf_v, -inf_v, -50.0};
    for (double bad_t : bad_gpu_times) {
        Zen5LayerWorkload wl{};
        wl.rx7800xt_layer_time_us = bad_t;
        const auto plan = planner.plan_layer(wl);
        CHECK(!plan.valid);
        CHECK(plan.scheduled_cold_experts == 0u);
        CHECK(plan.zen5_compute_time_us == 0.0);
        CHECK(plan.gpu_stall_us == 0.0);
        CHECK(plan.is_zero_ssd_pass());
    }

    // Zero dimensions -> safe fallback, zero crash, 0-SSD PASS
    {
        Zen5LayerWorkload z1{};
        z1.hidden_dim = 0u;
        const auto p1 = planner.plan_layer(z1);
        CHECK(!p1.valid);
        CHECK(p1.scheduled_cold_experts == 0u);
        CHECK(p1.is_zero_ssd_pass());

        Zen5LayerWorkload z2{};
        z2.intermediate_dim = 0u;
        const auto p2 = planner.plan_layer(z2);
        CHECK(!p2.valid);
        CHECK(p2.scheduled_cold_experts == 0u);
        CHECK(p2.is_zero_ssd_pass());

        Zen5LayerWorkload z3{};
        z3.num_projections = 0u;
        const auto p3 = planner.plan_layer(z3);
        CHECK(!p3.valid);
        CHECK(p3.scheduled_cold_experts == 0u);
        CHECK(p3.is_zero_ssd_pass());

        Zen5LayerWorkload z4{};
        z4.batch_tokens = 0u;
        const auto p4 = planner.plan_layer(z4);
        CHECK(!p4.valid);
        CHECK(p4.scheduled_cold_experts == 0u);
        CHECK(p4.is_zero_ssd_pass());
    }

    // Overflow safety: near-UINT64_MAX alignment & huge dimensions
    {
        constexpr auto prof = Zen5CpuProfile::ryzen7_9700x();
        const std::uint64_t near_max = std::numeric_limits<std::uint64_t>::max() - 17ULL;
        const std::uint64_t cl_aligned = prof.align_to_cache_line(near_max);
        const std::uint64_t od_aligned = prof.align_to_odirect(near_max);
        CHECK(cl_aligned % 64ULL == 0ULL);
        CHECK(od_aligned % 4096ULL == 0ULL);

        Zen5LayerWorkload huge{};
        huge.layer_index = std::numeric_limits<std::uint32_t>::max();
        huge.hidden_dim = 1000000u;
        huge.intermediate_dim = 1000000u;
        huge.num_projections = 3u;
        huge.requested_cold_experts = 100000u;
        huge.predicted_next_layer_cold_experts = 50000u;
        huge.next_layer_base_offset_bytes = near_max;
        huge.rx7800xt_layer_time_us = 500.0;
        huge.slack_safety_factor = nan_v;  // Should fall back cleanly to 1.0

        const auto p_huge = planner.plan_layer(huge);
        CHECK(p_huge.valid);
        CHECK(p_huge.zero_gpu_stall());
        CHECK(p_huge.is_zero_ssd_pass());
        CHECK(p_huge.prefetch.descriptors.size() <= 1024u);
    }

    // Sanitized NaN/negative profile bandwidths fall back cleanly
    {
        Zen5CpuProfile bad_prof = Zen5CpuProfile::ryzen7_9700x();
        bad_prof.ddr5_bandwidth_gbps = nan_v;
        bad_prof.odirect_read_bandwidth_gbps = -10.0;
        bad_prof.pcie_transfer_bandwidth_gbps = inf_v;
        bad_prof.sync_overhead_us = -5.0;
        Zen5DualStreamIqPlanner safe_planner(bad_prof);
        CHECK(safe_planner.profile().is_valid());
        CHECK(approx_eq(safe_planner.profile().ddr5_bandwidth_gbps, 75.0));
        CHECK(approx_eq(safe_planner.profile().odirect_read_bandwidth_gbps, 5.5));
        CHECK(approx_eq(safe_planner.profile().pcie_transfer_bandwidth_gbps, 22.0));
        CHECK(approx_eq(safe_planner.profile().sync_overhead_us, 12.0));
    }

    ++g_tests_passed;
}

void test_adversarial_regressions() {
    using namespace strata::core;

    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    const double inf_v = std::numeric_limits<double>::infinity();

    // Regression 4: Zen5CpuProfile::is_valid() must reject +Inf bandwidths and NaN/+Inf sync_overhead_us.
    {
        Zen5CpuProfile p = Zen5CpuProfile::ryzen7_9700x();
        p.ddr5_bandwidth_gbps = inf_v;
        CHECK(!p.is_valid());

        p = Zen5CpuProfile::ryzen7_9700x();
        p.odirect_read_bandwidth_gbps = inf_v;
        CHECK(!p.is_valid());

        p = Zen5CpuProfile::ryzen7_9700x();
        p.pcie_transfer_bandwidth_gbps = inf_v;
        CHECK(!p.is_valid());

        p = Zen5CpuProfile::ryzen7_9700x();
        p.sync_overhead_us = nan_v;
        CHECK(!p.is_valid());

        p = Zen5CpuProfile::ryzen7_9700x();
        p.sync_overhead_us = inf_v;
        CHECK(!p.is_valid());
    }

    // Regression 5: Prefetch descriptor offsets must remain 4096B O_DIRECT-aligned
    // and 64B cache-line-aligned even when cursor saturates near UINT64_MAX.
    {
        Zen5DualStreamIqPlanner planner;
        const std::uint64_t near_max = std::numeric_limits<std::uint64_t>::max() - 17ULL;

        Zen5LayerWorkload wl_od{};
        wl_od.hidden_dim = 4096u;
        wl_od.intermediate_dim = 1536u;
        wl_od.predicted_next_layer_cold_experts = 4u;
        wl_od.next_layer_in_ram = false;
        wl_od.next_layer_base_offset_bytes = near_max;
        const auto p_od = planner.plan_layer(wl_od);
        CHECK(p_od.valid);
        CHECK(p_od.is_zero_ssd_pass());
        CHECK(p_od.prefetch.descriptors.size() == 4u);
        for (const auto& d : p_od.prefetch.descriptors) {
            CHECK(d.aligned_offset_bytes % 4096ULL == 0ULL);
            CHECK(d.aligned_read_bytes % 4096ULL == 0ULL);
        }

        Zen5LayerWorkload wl_ram = wl_od;
        wl_ram.next_layer_in_ram = true;
        const auto p_ram = planner.plan_layer(wl_ram);
        CHECK(p_ram.valid);
        CHECK(p_ram.is_zero_ssd_pass());
        for (const auto& d : p_ram.prefetch.descriptors) {
            CHECK(d.aligned_offset_bytes % 64ULL == 0ULL);
            CHECK(d.aligned_read_bytes % 64ULL == 0ULL);
        }
    }

    ++g_tests_passed;
}

}  // namespace

int main() {
    test_dynamic_env_toggle();
    test_ryzen7_9700x_profile_and_zero_smt_partition();
    test_l2_micro_tiling_across_cold_quant_formats();
    test_gpu_overlap_slack_cap_prevents_straggler_stalls();
    test_readonly_zero_ssd_pass_prefetch();
    test_nan_inf_zero_dim_and_overflow_safety();
    test_adversarial_regressions();

    std::cout << "ALL PASS: zen5_dualstream_iq_planner_test (" << g_tests_passed
              << " test suites passed)\n";
    return 0;
}
