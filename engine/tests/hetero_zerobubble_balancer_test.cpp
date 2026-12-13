// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/tests/hetero_zerobubble_balancer_test.cpp
//
// Standalone C++20 unit tests for strata::core::hetero_zerobubble_balancer.hpp.

#include "strata/core/hetero_zerobubble_balancer.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {

using namespace strata::core;

int g_tests_passed = 0;
int g_tests_failed = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_tests_failed;                                                      \
            return;                                                                \
        }                                                                          \
    } while (0)

void run_test(const char* name, void (*fn)()) {
    const int before_fail = g_tests_failed;
    fn();
    if (g_tests_failed == before_fail) {
        ++g_tests_passed;
        std::printf("[PASS] %s\n", name);
    } else {
        std::printf("[FAIL] %s\n", name);
    }
}

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    if (value == nullptr) {
        _putenv_s(name, "");
    } else {
        _putenv_s(name, value);
    }
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

bool plan_all_finite(const HeteroStepPlan& p) {
    return std::isfinite(p.amd_est_us) &&
           std::isfinite(p.nvidia_est_us) &&
           std::isfinite(p.nvidia_pcie_est_us) &&
           std::isfinite(p.cpu_est_us) &&
           std::isfinite(p.amd_only_est_us) &&
           std::isfinite(p.estimated_makespan_us) &&
           std::isfinite(p.exposed_straggler_us) &&
           std::isfinite(p.exposed_pcie_bubble_us) &&
           std::isfinite(p.straggler_imbalance_ratio) &&
           std::isfinite(p.speedup_vs_amd_only);
}

void test_dynamic_env_toggle() {
    set_env_var("STRATA_HETERO_ZEROBUBBLE", nullptr);
    CHECK(!hetero_zerobubble_enabled());

    set_env_var("STRATA_HETERO_ZEROBUBBLE", "1");
    CHECK(hetero_zerobubble_enabled());

    set_env_var("STRATA_HETERO_ZEROBUBBLE", "0");
    CHECK(!hetero_zerobubble_enabled());

    set_env_var("STRATA_HETERO_ZEROBUBBLE", "true");
    CHECK(hetero_zerobubble_enabled());

    set_env_var("STRATA_HETERO_ZEROBUBBLE", "  YES \n");
    CHECK(hetero_zerobubble_enabled());

    set_env_var("STRATA_HETERO_ZEROBUBBLE", "On");
    CHECK(hetero_zerobubble_enabled());

    set_env_var("STRATA_HETERO_ZEROBUBBLE", "false");
    CHECK(!hetero_zerobubble_enabled());

    set_env_var("STRATA_HETERO_ZEROBUBBLE", "off");
    CHECK(!hetero_zerobubble_enabled());

    set_env_var("STRATA_HETERO_ZEROBUBBLE", "");
    CHECK(!hetero_zerobubble_enabled());

    set_env_var("STRATA_HETERO_ZEROBUBBLE", "definitely_not_a_bool");
    CHECK(!hetero_zerobubble_enabled());

    set_env_var("STRATA_HETERO_ZEROBUBBLE", nullptr);
    CHECK(!hetero_zerobubble_enabled());
}

void test_dual_gpu_cpu_large_workload_beats_amd_only() {
    HeteroZeroBubbleBalancer balancer(HeteroBalancerConfig::dual_gpu_zen5());

    const std::uint64_t workloads[] = {2048u, 4096u, 16384u};
    constexpr double kPcieBytesPerUnit = 4096.0;  // 4 KiB activation/partial output per unit

    for (std::uint64_t w : workloads) {
        const HeteroStepPlan p = balancer.plan_hetero_step(w, kPcieBytesPerUnit);
        CHECK(p.valid);
        CHECK(plan_all_finite(p));
        CHECK(p.amd_work_units + p.nvidia_work_units + p.cpu_work_units == w);
        CHECK(p.amd_work_units > 0u);
        CHECK(p.nvidia_work_units > 0u);
        CHECK(p.cpu_work_units > 0u);
        CHECK(p.active_tier_count == 3u);

        // Dual-GPU + CPU makespan must strictly beat AMD-only baseline.
        CHECK(p.estimated_makespan_us < p.amd_only_est_us);
        CHECK(p.speedup_vs_amd_only > 1.35);

        // Straggler imbalance across active tiers must be < 5%.
        CHECK(p.straggler_imbalance_ratio < 0.05);

        // Secondary GPU PCIe + compute should be effectively hidden inside AMD window.
        CHECK(p.exposed_pcie_bubble_us < 5.0);
        CHECK(p.nvidia_pcie_est_us > 0.0);
    }
}

void test_pcie_overhead_prevents_tiny_batch_offload_to_rtx3060() {
    HeteroZeroBubbleBalancer balancer(HeteroBalancerConfig::dual_gpu_zen5());
    constexpr double kPcieBytesPerUnit = 4096.0;

    // Tiny batches where AMD finishes faster than RTX 3060's fixed PCIe + launch latency.
    const std::uint64_t tiny_batches[] = {1u, 8u, 16u, 32u, 64u};
    for (std::uint64_t w : tiny_batches) {
        const HeteroStepPlan p = balancer.plan_hetero_step(w, kPcieBytesPerUnit);
        CHECK(p.valid);
        CHECK(plan_all_finite(p));
        CHECK(p.amd_work_units + p.nvidia_work_units + p.cpu_work_units == w);
        CHECK(p.nvidia_work_units == 0u);
        CHECK(p.nvidia_est_us == 0.0);
        CHECK(p.estimated_makespan_us <= p.amd_only_est_us + 1e-9);
    }

    // Ultra-tiny batch (e.g. 16 units): AMD completes in ~18.7 us < CPU launch (25 us),
    // so 100% stays on RX 7800 XT.
    const HeteroStepPlan ultra_tiny = balancer.plan_hetero_step(16u, kPcieBytesPerUnit);
    CHECK(ultra_tiny.valid);
    CHECK(ultra_tiny.amd_work_units == 16u);
    CHECK(ultra_tiny.nvidia_work_units == 0u);
    CHECK(ultra_tiny.cpu_work_units == 0u);
    CHECK(ultra_tiny.active_tier_count == 1u);

    // High PCIe transfer overhead per unit shrinks NVIDIA's share substantially.
    const HeteroStepPlan low_pcie = balancer.plan_hetero_step(4096u, 1024.0);
    const HeteroStepPlan high_pcie = balancer.plan_hetero_step(4096u, 262144.0);
    CHECK(low_pcie.valid && high_pcie.valid);
    CHECK(high_pcie.nvidia_work_units < low_pcie.nvidia_work_units);
}

void test_thermal_throttle_feedback_shifts_load_within_5_steps() {
    HeteroZeroBubbleBalancer balancer(HeteroBalancerConfig::dual_gpu_zen5());
    constexpr std::uint64_t kWork = 4096u;
    constexpr double kPcieBytes = 4096.0;

    const HeteroStepPlan initial_plan = balancer.plan_hetero_step(kWork, kPcieBytes);
    CHECK(initial_plan.valid);
    CHECK(initial_plan.nvidia_work_units > 500u);
    const double initial_nv_bw = balancer.effective_bw_gbs(HeteroDeviceTier::SecondaryNvidiaGpu);

    // Simulate 5 steps where RTX 3060 thermally throttles to ~120 GB/s at 87 C,
    // while RX 7800 XT (624 GB/s) and Zen 5 (75 GB/s) remain nominal.
    HeteroStepPlan current_plan = initial_plan;
    for (int step = 0; step < 5; ++step) {
        const double comp_bytes = balancer.config().compute_bytes_per_unit;
        const auto& cfg = balancer.config();

        StepTelemetry tel{};
        tel.amd.work_units = current_plan.amd_work_units;
        tel.amd.measured_time_us =
            cfg.amd.launch_overhead_us +
            (static_cast<double>(tel.amd.work_units) * comp_bytes) / (624.0 * 1000.0);
        tel.amd.temperature_c = 68.0;
        tel.amd.thermal_throttled = false;

        tel.nvidia.work_units = current_plan.nvidia_work_units;
        tel.nvidia.pcie_transfer_bytes_per_unit = kPcieBytes;
        tel.nvidia.measured_time_us =
            cfg.nvidia.launch_overhead_us + cfg.nvidia.pcie_roundtrip_latency_us +
            (static_cast<double>(tel.nvidia.work_units) * comp_bytes) / (120.0 * 1000.0) +
            (static_cast<double>(tel.nvidia.work_units) * kPcieBytes) / (cfg.nvidia.pcie_bw_gbs * 1000.0);
        tel.nvidia.temperature_c = 87.0;
        tel.nvidia.thermal_throttled = true;

        tel.cpu.work_units = current_plan.cpu_work_units;
        tel.cpu.measured_time_us =
            cfg.cpu.launch_overhead_us +
            (static_cast<double>(tel.cpu.work_units) * comp_bytes) / (75.0 * 1000.0);
        tel.cpu.temperature_c = 70.0;
        tel.cpu.thermal_throttled = false;

        balancer.record_step_telemetry(tel);
        current_plan = balancer.plan_hetero_step(kWork, kPcieBytes);
        CHECK(current_plan.valid);
        CHECK(plan_all_finite(current_plan));
        CHECK(current_plan.amd_work_units + current_plan.nvidia_work_units +
                  current_plan.cpu_work_units == kWork);
    }

    const double throttled_nv_bw = balancer.effective_bw_gbs(HeteroDeviceTier::SecondaryNvidiaGpu);
    CHECK(throttled_nv_bw < initial_nv_bw * 0.45);
    CHECK(balancer.device_state(HeteroDeviceTier::SecondaryNvidiaGpu).throttle_events == 5u);
    CHECK(current_plan.nvidia_work_units < initial_plan.nvidia_work_units / 2u);
    CHECK(current_plan.amd_work_units > initial_plan.amd_work_units);
    CHECK(current_plan.straggler_imbalance_ratio < 0.05);

    // Cool down for 10 steps and confirm recovery shifts work back toward NVIDIA.
    const std::uint64_t throttled_nv_work = current_plan.nvidia_work_units;
    for (int step = 0; step < 10; ++step) {
        const double comp_bytes = balancer.config().compute_bytes_per_unit;
        const auto& cfg = balancer.config();

        StepTelemetry tel{};
        tel.amd.work_units = current_plan.amd_work_units;
        tel.amd.measured_time_us =
            cfg.amd.launch_overhead_us +
            (static_cast<double>(tel.amd.work_units) * comp_bytes) / (624.0 * 1000.0);
        tel.amd.temperature_c = 66.0;

        tel.nvidia.work_units = current_plan.nvidia_work_units;
        tel.nvidia.pcie_transfer_bytes_per_unit = kPcieBytes;
        tel.nvidia.measured_time_us =
            cfg.nvidia.launch_overhead_us + cfg.nvidia.pcie_roundtrip_latency_us +
            (static_cast<double>(tel.nvidia.work_units) * comp_bytes) / (360.0 * 1000.0) +
            (static_cast<double>(tel.nvidia.work_units) * kPcieBytes) / (cfg.nvidia.pcie_bw_gbs * 1000.0);
        tel.nvidia.temperature_c = 64.0;
        tel.nvidia.thermal_throttled = false;

        tel.cpu.work_units = current_plan.cpu_work_units;
        tel.cpu.measured_time_us =
            cfg.cpu.launch_overhead_us +
            (static_cast<double>(tel.cpu.work_units) * comp_bytes) / (75.0 * 1000.0);
        tel.cpu.temperature_c = 68.0;

        balancer.record_step_telemetry(tel);
        current_plan = balancer.plan_hetero_step(kWork, kPcieBytes);
    }
    CHECK(current_plan.nvidia_work_units > throttled_nv_work);
}

void test_ema_congestion_feedback_without_thermal_flag() {
    HeteroZeroBubbleBalancer balancer(HeteroBalancerConfig::dual_gpu_zen5());
    constexpr std::uint64_t kWork = 4096u;
    constexpr double kPcieBytes = 4096.0;

    const HeteroStepPlan before = balancer.plan_hetero_step(kWork, kPcieBytes);
    CHECK(before.valid);

    // Simulate memory/PCIe congestion on AMD (effective BW drops to 312 GB/s) without thermal flag.
    HeteroStepPlan cur = before;
    for (int step = 0; step < 5; ++step) {
        const double comp_bytes = balancer.config().compute_bytes_per_unit;
        const auto& cfg = balancer.config();

        StepTelemetry tel{};
        tel.amd.work_units = cur.amd_work_units;
        tel.amd.measured_time_us =
            cfg.amd.launch_overhead_us +
            (static_cast<double>(tel.amd.work_units) * comp_bytes) / (312.0 * 1000.0);
        tel.amd.temperature_c = 72.0;

        tel.nvidia.work_units = cur.nvidia_work_units;
        tel.nvidia.pcie_transfer_bytes_per_unit = kPcieBytes;
        tel.nvidia.measured_time_us =
            cfg.nvidia.launch_overhead_us + cfg.nvidia.pcie_roundtrip_latency_us +
            (static_cast<double>(tel.nvidia.work_units) * comp_bytes) / (360.0 * 1000.0) +
            (static_cast<double>(tel.nvidia.work_units) * kPcieBytes) / (cfg.nvidia.pcie_bw_gbs * 1000.0);
        tel.nvidia.temperature_c = 65.0;

        balancer.record_step_telemetry(tel);
        cur = balancer.plan_hetero_step(kWork, kPcieBytes);
    }

    CHECK(cur.valid);
    CHECK(cur.amd_work_units < before.amd_work_units);
    CHECK(cur.nvidia_work_units > before.nvidia_work_units);
}

void test_single_gpu_graceful_collapse() {
    HeteroZeroBubbleBalancer balancer(HeteroBalancerConfig::single_gpu_rx7800xt_zen5());

    // Large workload: balances cleanly between RX 7800 XT and Zen 5, 0 to NVIDIA.
    const HeteroStepPlan large = balancer.plan_hetero_step(4096u, 4096.0);
    CHECK(large.valid);
    CHECK(plan_all_finite(large));
    CHECK(large.nvidia_work_units == 0u);
    CHECK(large.nvidia_est_us == 0.0);
    CHECK(large.amd_work_units > 0u);
    CHECK(large.cpu_work_units > 0u);
    CHECK(large.amd_work_units + large.cpu_work_units == 4096u);
    CHECK(large.active_tier_count == 2u);
    CHECK(large.estimated_makespan_us < large.amd_only_est_us);
    CHECK(large.straggler_imbalance_ratio < 0.05);

    // Small workload where CPU offload does not improve makespan: 100% RX 7800 XT.
    const HeteroStepPlan small = balancer.plan_hetero_step(16u, 4096.0);
    CHECK(small.valid);
    CHECK(small.nvidia_work_units == 0u);
    CHECK(small.cpu_work_units == 0u);
    CHECK(small.amd_work_units == 16u);
    CHECK(small.active_tier_count == 1u);

    // Dynamic hot-disable on an initially dual-GPU balancer.
    HeteroZeroBubbleBalancer hot(HeteroBalancerConfig::dual_gpu_zen5());
    CHECK(hot.plan_hetero_step(4096u, 4096.0).nvidia_work_units > 0u);
    hot.set_device_present(HeteroDeviceTier::SecondaryNvidiaGpu, false);
    const HeteroStepPlan after_disable = hot.plan_hetero_step(4096u, 4096.0);
    CHECK(after_disable.valid);
    CHECK(after_disable.nvidia_work_units == 0u);
    CHECK(after_disable.amd_work_units + after_disable.cpu_work_units == 4096u);
}

void test_zero_work_zero_bw_and_capacity_caps() {
    HeteroZeroBubbleBalancer balancer(HeteroBalancerConfig::dual_gpu_zen5());

    // Zero work units.
    const HeteroStepPlan zero_plan = balancer.plan_hetero_step(0u, 4096.0);
    CHECK(zero_plan.valid);
    CHECK(plan_all_finite(zero_plan));
    CHECK(zero_plan.amd_work_units == 0u);
    CHECK(zero_plan.nvidia_work_units == 0u);
    CHECK(zero_plan.cpu_work_units == 0u);
    CHECK(zero_plan.estimated_makespan_us == 0.0);

    // Zero bandwidth on all devices -> invalid plan, no crash / no NaN.
    HeteroBalancerConfig zero_bw_cfg{};
    zero_bw_cfg.amd.peak_bw_gbs = 0.0;
    zero_bw_cfg.nvidia.peak_bw_gbs = 0.0;
    zero_bw_cfg.cpu.peak_bw_gbs = 0.0;
    HeteroZeroBubbleBalancer zero_bw_bal(zero_bw_cfg);
    const HeteroStepPlan invalid_plan = zero_bw_bal.plan_hetero_step(1024u, 4096.0);
    CHECK(!invalid_plan.valid);
    CHECK(plan_all_finite(invalid_plan));
    CHECK(invalid_plan.amd_work_units == 0u);
    CHECK(invalid_plan.nvidia_work_units == 0u);
    CHECK(invalid_plan.cpu_work_units == 0u);

    // Zero PCIe bandwidth on NVIDIA with positive PCIe transfer bytes -> NVIDIA skipped cleanly.
    HeteroBalancerConfig zero_pcie_cfg = HeteroBalancerConfig::dual_gpu_zen5();
    zero_pcie_cfg.nvidia.pcie_bw_gbs = 0.0;
    HeteroZeroBubbleBalancer zero_pcie_bal(zero_pcie_cfg);
    const HeteroStepPlan p_no_pcie = zero_pcie_bal.plan_hetero_step(4096u, 4096.0);
    CHECK(p_no_pcie.valid);
    CHECK(p_no_pcie.nvidia_work_units == 0u);
    CHECK(p_no_pcie.amd_work_units + p_no_pcie.cpu_work_units == 4096u);

    // Capacity cap on AMD forces excess work cleanly onto NVIDIA + CPU.
    HeteroBalancerConfig cap_cfg = HeteroBalancerConfig::dual_gpu_zen5();
    cap_cfg.amd.max_work_units = 1000u;
    HeteroZeroBubbleBalancer cap_bal(cap_cfg);
    const HeteroStepPlan capped = cap_bal.plan_hetero_step(3000u, 4096.0);
    CHECK(capped.valid);
    CHECK(plan_all_finite(capped));
    CHECK(capped.amd_work_units <= 1000u);
    CHECK(capped.amd_work_units + capped.nvidia_work_units + capped.cpu_work_units == 3000u);
}

void test_nan_inf_negative_guards() {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();
    const double ninf = -std::numeric_limits<double>::infinity();

    HeteroZeroBubbleBalancer balancer(HeteroBalancerConfig::dual_gpu_zen5());

    // NaN and +Inf PCIe transfer bytes must disable secondary GPU offload safely without NaN.
    const HeteroStepPlan p_nan = balancer.plan_hetero_step(4096u, qnan);
    CHECK(p_nan.valid);
    CHECK(plan_all_finite(p_nan));
    CHECK(p_nan.nvidia_work_units == 0u);
    CHECK(p_nan.amd_work_units + p_nan.cpu_work_units == 4096u);

    const HeteroStepPlan p_inf = balancer.plan_hetero_step(4096u, pinf);
    CHECK(p_inf.valid);
    CHECK(plan_all_finite(p_inf));
    CHECK(p_inf.nvidia_work_units == 0u);
    CHECK(p_inf.amd_work_units + p_inf.cpu_work_units == 4096u);

    // Negative / -Inf PCIe transfer bytes clamped to 0.0.
    const HeteroStepPlan p_neg = balancer.plan_hetero_step(4096u, -1024.0);
    const HeteroStepPlan p_ninf = balancer.plan_hetero_step(4096u, ninf);
    CHECK(p_neg.valid && plan_all_finite(p_neg));
    CHECK(p_ninf.valid && plan_all_finite(p_ninf));
    CHECK(p_neg.amd_work_units + p_neg.nvidia_work_units + p_neg.cpu_work_units == 4096u);
    CHECK(p_ninf.amd_work_units + p_ninf.nvidia_work_units + p_ninf.cpu_work_units == 4096u);

    // Poisoned telemetry must not corrupt live EMA or thermal scale.
    const double bw_amd_before = balancer.effective_bw_gbs(HeteroDeviceTier::PrimaryAmdGpu);
    const double bw_nv_before = balancer.effective_bw_gbs(HeteroDeviceTier::SecondaryNvidiaGpu);
    const double bw_cpu_before = balancer.effective_bw_gbs(HeteroDeviceTier::HostZen5Cpu);

    StepTelemetry bad_tel{};
    bad_tel.amd = {1000u, qnan, 0.0, qnan, false};
    bad_tel.nvidia = {500u, pinf, qnan, ninf, false};
    bad_tel.cpu = {200u, -50.0, 0.0, -10.0, false};
    balancer.record_step_telemetry(bad_tel);

    CHECK(std::isfinite(balancer.effective_bw_gbs(HeteroDeviceTier::PrimaryAmdGpu)));
    CHECK(std::isfinite(balancer.effective_bw_gbs(HeteroDeviceTier::SecondaryNvidiaGpu)));
    CHECK(std::isfinite(balancer.effective_bw_gbs(HeteroDeviceTier::HostZen5Cpu)));
    CHECK(balancer.effective_bw_gbs(HeteroDeviceTier::PrimaryAmdGpu) == bw_amd_before);
    CHECK(balancer.effective_bw_gbs(HeteroDeviceTier::SecondaryNvidiaGpu) == bw_nv_before);
    CHECK(balancer.effective_bw_gbs(HeteroDeviceTier::HostZen5Cpu) == bw_cpu_before);

    // Poisoned config parameters are sanitized safely on construction.
    HeteroBalancerConfig bad_cfg = HeteroBalancerConfig::dual_gpu_zen5();
    bad_cfg.compute_bytes_per_unit = qnan;
    bad_cfg.ema_alpha = pinf;
    bad_cfg.thermal_derate_factor = -2.0;
    bad_cfg.amd.launch_overhead_us = ninf;
    bad_cfg.nvidia.peak_bw_gbs = qnan;
    HeteroZeroBubbleBalancer safe_bal(bad_cfg);
    const HeteroStepPlan p_safe = safe_bal.plan_hetero_step(2048u, 4096.0);
    CHECK(p_safe.valid);
    CHECK(plan_all_finite(p_safe));
    CHECK(p_safe.nvidia_work_units == 0u);  // NVIDIA had NaN peak_bw_gbs -> safely disabled.
    CHECK(p_safe.amd_work_units + p_safe.cpu_work_units == 2048u);
}

void test_discrete_optimality_and_conservation_sweep() {
    HeteroZeroBubbleBalancer balancer(HeteroBalancerConfig::dual_gpu_zen5());
    const std::uint64_t sweep[] = {1u, 2u, 3u, 5u, 10u, 50u, 100u, 500u, 1024u, 5000u, 50000u};
    constexpr double kPcieBytes = 4096.0;

    for (std::uint64_t w : sweep) {
        const HeteroStepPlan p = balancer.plan_hetero_step(w, kPcieBytes);
        CHECK(p.valid);
        CHECK(plan_all_finite(p));
        CHECK(p.amd_work_units + p.nvidia_work_units + p.cpu_work_units == w);
        CHECK(p.estimated_makespan_us <= p.amd_only_est_us + 1e-6);
    }
}


void test_adversarial_regressions() {
    // Regression 11: Huge total_work_units (UINT64_MAX and 2^60) must terminate in O(1)
    // without float->uint64 UB or hang, and strictly conserve work units.
    {
        HeteroZeroBubbleBalancer balancer(HeteroBalancerConfig::dual_gpu_zen5());
        const std::uint64_t huge_cases[] = {
            (std::uint64_t{1u} << 60),
            std::numeric_limits<std::uint64_t>::max() - 7u,
            std::numeric_limits<std::uint64_t>::max(),
        };
        for (std::uint64_t w : huge_cases) {
            const HeteroStepPlan p = balancer.plan_hetero_step(w, 4096.0);
            CHECK(p.valid);
            CHECK(plan_all_finite(p));
            CHECK(p.amd_work_units <= w);
            CHECK(p.nvidia_work_units <= w - p.amd_work_units);
            CHECK(p.cpu_work_units == w - p.amd_work_units - p.nvidia_work_units);
        }
    }

    // Regression 12: Tight exact capacity caps across all 3 tiers (no uint64 underflow).
    {
        HeteroBalancerConfig cfg = HeteroBalancerConfig::dual_gpu_zen5();
        cfg.amd.max_work_units = 1000u;
        cfg.nvidia.max_work_units = 1000u;
        cfg.cpu.max_work_units = 1000u;
        HeteroZeroBubbleBalancer bal(cfg);
        const HeteroStepPlan p = bal.plan_hetero_step(3000u, 4096.0);
        CHECK(p.valid);
        CHECK(plan_all_finite(p));
        CHECK(p.amd_work_units == 1000u);
        CHECK(p.nvidia_work_units == 1000u);
        CHECK(p.cpu_work_units == 1000u);
    }

    // Regression 13: Sub-1-GB/s device does not violate std::clamp precondition UB,
    // and out-of-range enum value does not read out of bounds.
    {
        HeteroBalancerConfig cfg = HeteroBalancerConfig::single_gpu_rx7800xt_zen5();
        cfg.cpu.peak_bw_gbs = 0.5;
        HeteroZeroBubbleBalancer bal(cfg);

        StepTelemetry tel{};
        tel.cpu.work_units = 100u;
        tel.cpu.measured_time_us = 60000.0;
        tel.cpu.temperature_c = 65.0;
        bal.record_step_telemetry(tel);

        const double cpu_bw = bal.effective_bw_gbs(HeteroDeviceTier::HostZen5Cpu);
        CHECK(std::isfinite(cpu_bw));
        CHECK(cpu_bw > 0.0 && cpu_bw <= 0.75 + 1e-9);

        const auto invalid_tier = static_cast<HeteroDeviceTier>(99u);
        CHECK(std::isfinite(bal.effective_bw_gbs(invalid_tier)));
        CHECK(std::isfinite(bal.device_state(invalid_tier).ema_bw_gbs));
    }

    // Regression 14: Interior whitespace in STRATA_HETERO_ZEROBUBBLE is rejected.
    {
        set_env_var("STRATA_HETERO_ZEROBUBBLE", "t r u e");
        CHECK(!hetero_zerobubble_enabled());
        set_env_var("STRATA_HETERO_ZEROBUBBLE", "1 1");
        CHECK(!hetero_zerobubble_enabled());
        set_env_var("STRATA_HETERO_ZEROBUBBLE", nullptr);
    }
}

}  // namespace

int main() {
    run_test("test_dynamic_env_toggle", test_dynamic_env_toggle);
    run_test("test_dual_gpu_cpu_large_workload_beats_amd_only",
             test_dual_gpu_cpu_large_workload_beats_amd_only);
    run_test("test_pcie_overhead_prevents_tiny_batch_offload_to_rtx3060",
             test_pcie_overhead_prevents_tiny_batch_offload_to_rtx3060);
    run_test("test_thermal_throttle_feedback_shifts_load_within_5_steps",
             test_thermal_throttle_feedback_shifts_load_within_5_steps);
    run_test("test_ema_congestion_feedback_without_thermal_flag",
             test_ema_congestion_feedback_without_thermal_flag);
    run_test("test_single_gpu_graceful_collapse", test_single_gpu_graceful_collapse);
    run_test("test_zero_work_zero_bw_and_capacity_caps",
             test_zero_work_zero_bw_and_capacity_caps);
    run_test("test_nan_inf_negative_guards", test_nan_inf_negative_guards);
    run_test("test_discrete_optimality_and_conservation_sweep",
             test_discrete_optimality_and_conservation_sweep);
    run_test("test_adversarial_regressions", test_adversarial_regressions);

    std::printf("\nSummary: %d passed, %d failed\n", g_tests_passed, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
