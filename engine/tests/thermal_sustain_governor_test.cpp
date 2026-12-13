// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/tests/thermal_sustain_governor_test.cpp
//
// Standalone C++20 unit tests for strata::core::thermal_sustain_governor.hpp.

#include "strata/core/thermal_sustain_governor.hpp"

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

bool action_all_finite(const ThermalSustainAction& a) {
    const double sum = a.offload.amd_share + a.offload.nvidia_share + a.offload.cpu_share;
    return std::isfinite(a.throughput_scale) &&
           std::isfinite(a.amd_state.effective_temp_c) &&
           std::isfinite(a.amd_state.thermal_headroom) &&
           std::isfinite(a.amd_state.band_progress) &&
           std::isfinite(a.amd_state.power_ratio) &&
           std::isfinite(a.nvidia_state.effective_temp_c) &&
           std::isfinite(a.nvidia_state.thermal_headroom) &&
           std::isfinite(a.nvidia_state.band_progress) &&
           std::isfinite(a.nvidia_state.power_ratio) &&
           std::isfinite(a.cpu_state.effective_temp_c) &&
           std::isfinite(a.cpu_state.thermal_headroom) &&
           std::isfinite(a.cpu_state.band_progress) &&
           std::isfinite(a.cpu_state.power_ratio) &&
           std::isfinite(a.offload.amd_share) &&
           std::isfinite(a.offload.nvidia_share) &&
           std::isfinite(a.offload.cpu_share) &&
           std::isfinite(a.offload.offload_to_nvidia_bias) &&
           std::isfinite(a.offload.offload_to_amd_bias) &&
           std::isfinite(a.offload.offload_to_cpu_bias) &&
           a.offload.amd_share >= -1e-9 &&
           a.offload.nvidia_share >= -1e-9 &&
           a.offload.cpu_share >= -1e-9 &&
           std::fabs(sum - 1.0) < 1e-6;
}

DeviceThermalTelemetry make_cool_tel(double edge, double hotspot, double vram,
                                     double power, double fan) {
    DeviceThermalTelemetry t{};
    t.edge_temp_c    = edge;
    t.hotspot_temp_c = hotspot;
    t.vram_temp_c    = vram;
    t.power_w        = power;
    t.fan_rpm_pct    = fan;
    return t;
}

void test_dynamic_env_toggle() {
    set_env_var("STRATA_THERMAL_SUSTAIN_GOV", nullptr);
    CHECK(!thermal_sustain_gov_enabled());

    set_env_var("STRATA_THERMAL_SUSTAIN_GOV", "1");
    CHECK(thermal_sustain_gov_enabled());

    set_env_var("STRATA_THERMAL_SUSTAIN_GOV", "0");
    CHECK(!thermal_sustain_gov_enabled());

    set_env_var("STRATA_THERMAL_SUSTAIN_GOV", "true");
    CHECK(thermal_sustain_gov_enabled());

    set_env_var("STRATA_THERMAL_SUSTAIN_GOV", "  YES \t");
    CHECK(thermal_sustain_gov_enabled());

    set_env_var("STRATA_THERMAL_SUSTAIN_GOV", "On");
    CHECK(thermal_sustain_gov_enabled());

    set_env_var("STRATA_THERMAL_SUSTAIN_GOV", "false");
    CHECK(!thermal_sustain_gov_enabled());

    set_env_var("STRATA_THERMAL_SUSTAIN_GOV", "off");
    CHECK(!thermal_sustain_gov_enabled());

    set_env_var("STRATA_THERMAL_SUSTAIN_GOV", "");
    CHECK(!thermal_sustain_gov_enabled());

    set_env_var("STRATA_THERMAL_SUSTAIN_GOV", "invalid_value");
    CHECK(!thermal_sustain_gov_enabled());

    // Verify evaluate_if_enabled() honors dynamic toggle without caching.
    ThermalSustainGovernor gov(make_rx7800xt_single_gpu_config());
    SystemThermalTelemetry hot_tel{};
    hot_tel.amd_gpu  = make_cool_tel(80.0, 94.0, 86.0, 250.0, 85.0);
    hot_tel.zen5_cpu = make_cool_tel(55.0, 58.0, std::numeric_limits<double>::quiet_NaN(),
                                     45.0, 40.0);

    set_env_var("STRATA_THERMAL_SUSTAIN_GOV", nullptr);
    const auto off_action = gov.evaluate_if_enabled(hot_tel);
    CHECK(!off_action.governor_active);
    CHECK(off_action.system_band == ThermalBand::Nominal);
    CHECK(off_action.prefill_chunk_tokens == 2048U);
    CHECK(off_action.spec_draft_depth == 8U);
    CHECK(off_action.inter_step_pace_us == 0U);
    CHECK(gov.stats().updates == 0ULL);

    set_env_var("STRATA_THERMAL_SUSTAIN_GOV", "1");
    const auto on_action = gov.evaluate_if_enabled(hot_tel);
    CHECK(on_action.governor_active);
    CHECK(on_action.system_band == ThermalBand::EmergencyProtect);
    CHECK(on_action.prefill_chunk_tokens <= 512U);
    CHECK(on_action.spec_draft_depth <= 2U);
    CHECK(on_action.inter_step_pace_us >= 6000U);
    CHECK(gov.stats().updates == 1ULL);

    set_env_var("STRATA_THERMAL_SUSTAIN_GOV", nullptr);
}

void test_smooth_4_state_thermal_ramp_no_cliff() {
    ThermalSustainGovernor gov(make_rx7800xt_single_gpu_config());

    bool saw_nominal   = false;
    bool saw_warm      = false;
    bool saw_hot       = false;
    bool saw_emergency = false;

    ThermalSustainAction prev{};
    bool has_prev = false;

    for (int hot_c = 55; hot_c <= 100; ++hot_c) {
        SystemThermalTelemetry tel{};
        const double h = static_cast<double>(hot_c);
        tel.amd_gpu  = make_cool_tel(h - 14.0, h, h - 4.0, 220.0, 55.0);
        tel.zen5_cpu = make_cool_tel(52.0, 55.0, std::numeric_limits<double>::quiet_NaN(),
                                     45.0, 35.0);

        const auto act = gov.update(tel);
        CHECK(action_all_finite(act));

        if (act.system_band == ThermalBand::Nominal)          saw_nominal   = true;
        if (act.system_band == ThermalBand::WarmPreThrottle)  saw_warm      = true;
        if (act.system_band == ThermalBand::HotSustainedCap)  saw_hot       = true;
        if (act.system_band == ThermalBand::EmergencyProtect) saw_emergency = true;

        if (has_prev) {
            // Monotonic band escalation and monotonic knob reduction.
            CHECK(static_cast<uint8_t>(act.system_band) >=
                  static_cast<uint8_t>(prev.system_band));
            CHECK(act.prefill_chunk_tokens <= prev.prefill_chunk_tokens);
            CHECK(act.spec_draft_depth <= prev.spec_draft_depth);
            CHECK(act.inter_step_pace_us >= prev.inter_step_pace_us);
            CHECK(act.throughput_scale <= prev.throughput_scale + 1e-9);

            // Smooth ramp invariant: no single 1 C step drops throughput > 10%
            // (eliminating the 30-40% hard-throttle clock-drop cliff).
            const double step_drop = prev.throughput_scale - act.throughput_scale;
            CHECK(step_drop <= 0.10 + 1e-9);
        }
        prev     = act;
        has_prev = true;
    }

    CHECK(saw_nominal);
    CHECK(saw_warm);
    CHECK(saw_hot);
    CHECK(saw_emergency);

    // At 100 C emergency ceiling, knobs must reach protective floor cleanly.
    CHECK(prev.prefill_chunk_tokens == 256U);
    CHECK(prev.spec_draft_depth == 1U);
    CHECK(prev.inter_step_pace_us == 15000U);
    CHECK(prev.throughput_scale >= 0.44 && prev.throughput_scale <= 0.46);
}

void test_hysteresis_anti_oscillation_on_jitter() {
    ThermalSustainGovernor gov(make_rx7800xt_single_gpu_config());

    auto step_amd = [&](double hotspot_c) {
        SystemThermalTelemetry tel{};
        tel.amd_gpu  = make_cool_tel(hotspot_c - 14.0, hotspot_c, hotspot_c - 6.0,
                                     210.0, 52.0);
        tel.zen5_cpu = make_cool_tel(50.0, 52.0, std::numeric_limits<double>::quiet_NaN(),
                                     40.0, 35.0);
        return gov.update(tel);
    };

    // Start cool -> Nominal.
    CHECK(step_amd(65.0).system_band == ThermalBand::Nominal);

    // Cross warm_hotspot_c (78 C) -> WarmPreThrottle.
    CHECK(step_amd(79.0).system_band == ThermalBand::WarmPreThrottle);
    CHECK(gov.stats().escalations == 1ULL);
    CHECK(gov.stats().recoveries == 0ULL);

    // Jitter around 78 C boundary (staying above recover_warm_hotspot_c = 72 C):
    // must NOT oscillate back to Nominal!
    const double jitter_temps[] = {76.0, 78.5, 74.0, 77.5, 72.5, 77.0, 73.0, 78.2, 72.1};
    for (double t : jitter_temps) {
        const auto act = step_amd(t);
        CHECK(act.system_band == ThermalBand::WarmPreThrottle);
    }
    CHECK(gov.stats().escalations == 1ULL);
    CHECK(gov.stats().recoveries == 0ULL);
    CHECK(gov.stats().hysteresis_holds > 0ULL);

    // Cool below recover_warm_hotspot_c (72 C) -> recovers cleanly to Nominal.
    CHECK(step_amd(71.5).system_band == ThermalBand::Nominal);
    CHECK(gov.stats().recoveries == 1ULL);

    // Test stepwise recovery + min_recovery_samples dwell from EmergencyProtect.
    auto cfg = make_rx7800xt_single_gpu_config();
    cfg.min_recovery_samples = 2U;
    cfg.stepwise_recovery    = true;
    ThermalSustainGovernor dwell_gov(cfg);

    auto step_dwell = [&](double hotspot_c) {
        SystemThermalTelemetry tel{};
        tel.amd_gpu  = make_cool_tel(hotspot_c - 14.0, hotspot_c, hotspot_c - 6.0,
                                     210.0, 52.0);
        tel.zen5_cpu = make_cool_tel(50.0, 52.0, std::numeric_limits<double>::quiet_NaN(),
                                     40.0, 35.0);
        return dwell_gov.update(tel);
    };

    CHECK(step_dwell(95.0).system_band == ThermalBand::EmergencyProtect);
    // 1st cool sample at 60 C: dwell holds at EmergencyProtect.
    CHECK(step_dwell(60.0).system_band == ThermalBand::EmergencyProtect);
    // 2nd cool sample at 60 C: steps down 1 band -> HotSustainedCap.
    CHECK(step_dwell(60.0).system_band == ThermalBand::HotSustainedCap);
    // Two more cool samples -> WarmPreThrottle.
    CHECK(step_dwell(60.0).system_band == ThermalBand::HotSustainedCap);
    CHECK(step_dwell(60.0).system_band == ThermalBand::WarmPreThrottle);
    // Two more cool samples -> Nominal.
    CHECK(step_dwell(60.0).system_band == ThermalBand::WarmPreThrottle);
    CHECK(step_dwell(60.0).system_band == ThermalBand::Nominal);
}

void test_cross_device_offload_bidirectional_and_zen5() {
    ThermalSustainGovernor gov(make_rx7800xt_rtx3060_dual_gpu_config());

    // Baseline all cool: no offload bias.
    SystemThermalTelemetry cool_all{};
    cool_all.amd_gpu    = make_cool_tel(54.0, 62.0, 60.0, 180.0, 40.0);
    cool_all.nvidia_gpu = make_cool_tel(50.0, 58.0, 58.0, 110.0, 38.0);
    cool_all.zen5_cpu   = make_cool_tel(50.0, 52.0, std::numeric_limits<double>::quiet_NaN(),
                                        40.0, 35.0);
    const auto base_act = gov.update(cool_all);
    CHECK(action_all_finite(base_act));
    CHECK(base_act.offload.offload_to_nvidia_bias == 0.0);
    CHECK(base_act.offload.offload_to_amd_bias == 0.0);
    CHECK(base_act.offload.offload_to_cpu_bias == 0.0);

    // Case 1: RX 7800 XT runs hot (89 C), RTX 3060 stays cool (56 C) -> shift to RTX 3060.
    SystemThermalTelemetry amd_hot = cool_all;
    amd_hot.amd_gpu = make_cool_tel(75.0, 89.0, 84.0, 255.0, 75.0);
    const auto act1 = gov.update(amd_hot);
    CHECK(action_all_finite(act1));
    CHECK(act1.amd_state.band == ThermalBand::HotSustainedCap);
    CHECK(act1.nvidia_state.band == ThermalBand::Nominal);
    CHECK(act1.offload.offload_to_nvidia_bias > 0.15);
    CHECK(act1.offload.offload_to_amd_bias == 0.0);
    CHECK(act1.offload.nvidia_share > base_act.offload.nvidia_share + 0.10);
    CHECK(act1.offload.amd_share < base_act.offload.amd_share - 0.10);
    CHECK(act1.offload.recommended_cold_target == ThermalDeviceRole::SecondaryNvidiaGpu);

    // Case 2: Vice-versa — RTX 3060 runs hot (85 C), RX 7800 XT stays cool (58 C)
    // -> shift cold work back to RX 7800 XT.
    gov.reset();
    SystemThermalTelemetry nv_hot = cool_all;
    nv_hot.amd_gpu    = make_cool_tel(50.0, 58.0, 56.0, 140.0, 35.0);
    nv_hot.nvidia_gpu = make_cool_tel(75.0, 85.0, 84.0, 165.0, 78.0);
    const auto act2 = gov.update(nv_hot);
    CHECK(action_all_finite(act2));
    CHECK(act2.nvidia_state.band == ThermalBand::HotSustainedCap);
    CHECK(act2.amd_state.band == ThermalBand::Nominal);
    CHECK(act2.offload.offload_to_amd_bias > 0.15);
    CHECK(act2.offload.offload_to_nvidia_bias == 0.0);
    CHECK(act2.offload.amd_share > base_act.offload.amd_share + 0.10);
    CHECK(act2.offload.nvidia_share < base_act.offload.nvidia_share - 0.10);
    CHECK(act2.offload.recommended_cold_target == ThermalDeviceRole::PrimaryAmdGpu);

    // Case 3: Both GPUs run hot while Ryzen 7 9700X stays cool (52 C)
    // -> shift cold work to Zen 5 CPU.
    gov.reset();
    SystemThermalTelemetry both_hot = cool_all;
    both_hot.amd_gpu    = make_cool_tel(77.0, 90.0, 86.0, 255.0, 78.0);
    both_hot.nvidia_gpu = make_cool_tel(76.0, 86.0, 85.0, 165.0, 78.0);
    both_hot.zen5_cpu   = make_cool_tel(50.0, 52.0, std::numeric_limits<double>::quiet_NaN(),
                                        38.0, 32.0);
    const auto act3 = gov.update(both_hot);
    CHECK(action_all_finite(act3));
    CHECK(act3.offload.offload_to_cpu_bias > 0.05);
    CHECK(act3.offload.cpu_share > base_act.offload.cpu_share + 0.05);
    CHECK(act3.offload.recommended_cold_target == ThermalDeviceRole::HostZen5Cpu);
}

void test_single_gpu_never_routes_to_absent_rtx3060() {
    ThermalSustainGovernor gov(make_rx7800xt_single_gpu_config());
    CHECK(!gov.config().nvidia_gpu.present);

    // Even if caller passes super-cool RTX 3060 telemetry while RX 7800 XT is
    // in EmergencyProtect, single-GPU mode MUST NEVER route anything to RTX 3060.
    SystemThermalTelemetry tel{};
    tel.amd_gpu    = make_cool_tel(82.0, 95.0, 90.0, 260.0, 88.0);
    tel.nvidia_gpu = make_cool_tel(32.0, 35.0, 35.0, 10.0, 0.0);
    tel.zen5_cpu   = make_cool_tel(50.0, 52.0, std::numeric_limits<double>::quiet_NaN(),
                                   40.0, 35.0);

    const auto act = gov.update(tel);
    CHECK(action_all_finite(act));
    CHECK(!act.nvidia_state.present);
    CHECK(!act.nvidia_state.sensor_valid);
    CHECK(act.offload.nvidia_share == 0.0);
    CHECK(act.offload.offload_to_nvidia_bias == 0.0);
    CHECK(act.offload.offload_to_cpu_bias > 0.10);
    CHECK(act.offload.recommended_cold_target == ThermalDeviceRole::HostZen5Cpu);
    CHECK(act.offload.recommended_cold_target != ThermalDeviceRole::SecondaryNvidiaGpu);
}

void test_nan_inf_missing_sensor_nominal_fallback() {
    ThermalSustainGovernor gov(make_rx7800xt_rtx3060_dual_gpu_config());

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();
    const double ninf = -std::numeric_limits<double>::infinity();

    // All missing / NaN / Inf / out-of-range telemetry -> safe Nominal fallback.
    SystemThermalTelemetry bad{};
    bad.amd_gpu    = make_cool_tel(qnan, pinf, ninf, -50.0, 250.0);
    bad.nvidia_gpu = make_cool_tel(-100.0, 999.0, qnan, 5000.0, -10.0);
    bad.zen5_cpu   = make_cool_tel(qnan, qnan, qnan, qnan, qnan);

    const auto act = gov.update(bad);
    CHECK(action_all_finite(act));
    CHECK(act.system_band == ThermalBand::Nominal);
    CHECK(!act.amd_state.sensor_valid);
    CHECK(!act.nvidia_state.sensor_valid);
    CHECK(!act.cpu_state.sensor_valid);
    CHECK(act.prefill_chunk_tokens == 2048U);
    CHECK(act.spec_draft_depth == 8U);
    CHECK(act.inter_step_pace_us == 0U);
    CHECK(act.throughput_scale == 1.0);
    CHECK(gov.stats().invalid_sensor_fallbacks == 3ULL);

    // Partial missing sensors: hotspot=NaN, but edge=78 C (above hot_edge_c=76)
    // must still proactively trigger HotSustainedCap.
    SystemThermalTelemetry partial{};
    partial.amd_gpu  = make_cool_tel(78.0, qnan, qnan, qnan, qnan);
    partial.zen5_cpu = make_cool_tel(52.0, qnan, qnan, qnan, qnan);
    const auto pact = gov.update(partial);
    CHECK(action_all_finite(pact));
    CHECK(pact.amd_state.sensor_valid);
    CHECK(pact.amd_state.band == ThermalBand::HotSustainedCap);
    CHECK(pact.prefill_chunk_tokens <= 1024U);
    CHECK(pact.spec_draft_depth <= 4U);
}

void test_acoustic_fan_and_power_saturation_triggers() {
    ThermalSustainGovernor gov(make_rx7800xt_single_gpu_config());

    // Cool temps, but fan spikes to 85% (above hot_fan_pct=82%) -> acoustic guard
    // enters HotSustainedCap proactively.
    SystemThermalTelemetry loud{};
    loud.amd_gpu  = make_cool_tel(60.0, 70.0, 68.0, 210.0, 85.0);
    loud.zen5_cpu = make_cool_tel(50.0, 52.0, std::numeric_limits<double>::quiet_NaN(),
                                  40.0, 35.0);
    const auto act_loud = gov.update(loud);
    CHECK(action_all_finite(act_loud));
    CHECK(act_loud.amd_state.band == ThermalBand::HotSustainedCap);

    // Fan drops to 78% (still above recover_hot_fan_pct=74%) -> hysteresis holds.
    loud.amd_gpu.fan_rpm_pct = 78.0;
    CHECK(gov.update(loud).amd_state.band == ThermalBand::HotSustainedCap);

    // Fan drops to 70% (below 74%) -> recovers stepwise to WarmPreThrottle.
    loud.amd_gpu.fan_rpm_pct = 70.0;
    CHECK(gov.update(loud).amd_state.band == ThermalBand::WarmPreThrottle);

    // Fan drops to 55% (below recover_warm_fan_pct=60%) -> recovers to Nominal.
    loud.amd_gpu.fan_rpm_pct = 55.0;
    CHECK(gov.update(loud).amd_state.band == ThermalBand::Nominal);

    // Sustained power saturation (258W / 263W = 0.981 >= warm_power_ratio=0.96)
    // triggers WarmPreThrottle even before hotspot crosses 78 C.
    SystemThermalTelemetry high_pwr = loud;
    high_pwr.amd_gpu.power_w = 258.0;
    CHECK(gov.update(high_pwr).amd_state.band == ThermalBand::WarmPreThrottle);
}

void test_degenerate_config_sanitization_and_bounds() {
    ThermalSustainConfig bad_cfg{};
    bad_cfg.amd_gpu.present                     = false;
    bad_cfg.nvidia_gpu.present                  = false;
    bad_cfg.zen5_cpu.present                    = true;
    bad_cfg.zen5_cpu.tdp_w                      = -10.0;
    bad_cfg.zen5_cpu.warm_hotspot_c             = 90.0;
    bad_cfg.zen5_cpu.hot_hotspot_c              = 80.0;  // inverted
    bad_cfg.zen5_cpu.emergency_hotspot_c        = std::numeric_limits<double>::quiet_NaN();
    bad_cfg.zen5_cpu.recover_warm_hotspot_c     = 95.0;  // inverted
    bad_cfg.baseline.prefill_chunk_tokens       = 0U;
    bad_cfg.baseline.min_prefill_chunk_tokens   = 4096U;
    bad_cfg.baseline.prefill_chunk_align        = 0U;
    bad_cfg.baseline.spec_draft_depth           = 0U;
    bad_cfg.baseline.min_spec_draft_depth       = 16U;
    bad_cfg.min_recovery_samples                = 0U;

    ThermalSustainGovernor gov(bad_cfg);
    CHECK(gov.config().zen5_cpu.tdp_w > 0.0);
    CHECK(gov.config().zen5_cpu.warm_hotspot_c < gov.config().zen5_cpu.hot_hotspot_c);
    CHECK(gov.config().zen5_cpu.hot_hotspot_c < gov.config().zen5_cpu.emergency_hotspot_c);
    CHECK(gov.config().zen5_cpu.recover_warm_hotspot_c < gov.config().zen5_cpu.warm_hotspot_c);

    SystemThermalTelemetry tel{};
    tel.zen5_cpu = make_cool_tel(60.0, 62.0, std::numeric_limits<double>::quiet_NaN(),
                                 50.0, 40.0);
    const auto act = gov.update(tel);
    CHECK(action_all_finite(act));
    CHECK(act.offload.amd_share == 0.0);
    CHECK(act.offload.nvidia_share == 0.0);
    CHECK(std::fabs(act.offload.cpu_share - 1.0) < 1e-9);
    CHECK(act.offload.recommended_cold_target == ThermalDeviceRole::HostZen5Cpu);
}


void test_adversarial_overflow_hysteresis_and_subzero_temp() {
    // 1. Extreme uint32_t baseline knobs (near UINT32_MAX) must not overflow or trigger std::clamp UB.
    auto cfg = make_rx7800xt_single_gpu_config();
    cfg.baseline.prefill_chunk_tokens     = std::numeric_limits<uint32_t>::max();
    cfg.baseline.min_prefill_chunk_tokens = 256U;
    cfg.baseline.prefill_chunk_align      = 64U;
    cfg.baseline.base_inter_step_pace_us  = std::numeric_limits<uint32_t>::max() - 100U;
    cfg.baseline.warm_inter_step_pace_us  = 0U;
    cfg.baseline.hot_inter_step_pace_us   = 0U;
    cfg.baseline.emergency_step_pace_us   = 0U;

    // 2. Low valid warm_power_ratio (0.40) must preserve recover_warm_power_ratio < warm_power_ratio.
    cfg.amd_gpu.warm_power_ratio         = 0.40;
    cfg.amd_gpu.hot_power_ratio          = 0.47;
    cfg.amd_gpu.recover_warm_power_ratio = std::numeric_limits<double>::quiet_NaN();
    cfg.amd_gpu.recover_hot_power_ratio  = std::numeric_limits<double>::quiet_NaN();

    // 3. Extreme finite warm_hotspot_c must not overflow to +Inf.
    cfg.zen5_cpu.warm_hotspot_c = 1e308;

    ThermalSustainGovernor gov(cfg);
    CHECK(gov.config().baseline.base_inter_step_pace_us <=
          gov.config().baseline.emergency_step_pace_us);
    CHECK(gov.config().amd_gpu.recover_warm_power_ratio <
          gov.config().amd_gpu.warm_power_ratio);
    CHECK(gov.config().amd_gpu.recover_hot_power_ratio <
          gov.config().amd_gpu.hot_power_ratio);
    CHECK(std::isfinite(gov.config().zen5_cpu.warm_hotspot_c));
    CHECK(std::isfinite(gov.config().zen5_cpu.hot_hotspot_c));
    CHECK(std::isfinite(gov.config().zen5_cpu.emergency_hotspot_c));

    // Nominal update with max_tok = UINT32_MAX must not wrap to min_tok (256).
    SystemThermalTelemetry cold_tel{};
    cold_tel.amd_gpu  = make_cool_tel(-5.0, 0.0, 0.0, 50.0, 20.0);
    cold_tel.zen5_cpu = make_cool_tel(30.0, 32.0, std::numeric_limits<double>::quiet_NaN(),
                                      25.0, 20.0);
    const auto cold_act = gov.update(cold_tel);
    CHECK(action_all_finite(cold_act));
    CHECK(cold_act.prefill_chunk_tokens > 1000000U);
    // Valid 0.0 C temp must report full headroom (1.0), not missing-temp 0.75.
    CHECK(std::fabs(cold_act.amd_state.thermal_headroom - 1.0) < 1e-9);

    // 4. Non-stepwise recovery must still honor intermediate hysteresis recovery thresholds.
    auto ns_cfg = make_rx7800xt_single_gpu_config();
    ns_cfg.stepwise_recovery    = false;
    ns_cfg.min_recovery_samples = 1U;
    ThermalSustainGovernor ns_gov(ns_cfg);

    SystemThermalTelemetry tel{};
    tel.zen5_cpu = make_cool_tel(50.0, 52.0, std::numeric_limits<double>::quiet_NaN(), 40.0, 30.0);
    tel.amd_gpu  = make_cool_tel(82.0, 95.0, 88.0, 220.0, 55.0);
    CHECK(ns_gov.update(tel).system_band == ThermalBand::EmergencyProtect);

    // Drop to 75 C: below recover_emergency (87) & recover_hot (80), but ABOVE recover_warm (72).
    // Must stop at WarmPreThrottle rather than jumping directly to Nominal!
    tel.amd_gpu = make_cool_tel(61.0, 75.0, 68.0, 200.0, 50.0);
    CHECK(ns_gov.update(tel).system_band == ThermalBand::WarmPreThrottle);

    // Drop to 70 C (< recover_warm=72): now recovers to Nominal.
    tel.amd_gpu = make_cool_tel(56.0, 70.0, 65.0, 180.0, 45.0);
    CHECK(ns_gov.update(tel).system_band == ThermalBand::Nominal);
}

}  // namespace

int main() {
    run_test("dynamic_env_toggle", test_dynamic_env_toggle);
    run_test("smooth_4_state_thermal_ramp_no_cliff", test_smooth_4_state_thermal_ramp_no_cliff);
    run_test("hysteresis_anti_oscillation_on_jitter", test_hysteresis_anti_oscillation_on_jitter);
    run_test("cross_device_offload_bidirectional_and_zen5", test_cross_device_offload_bidirectional_and_zen5);
    run_test("single_gpu_never_routes_to_absent_rtx3060", test_single_gpu_never_routes_to_absent_rtx3060);
    run_test("nan_inf_missing_sensor_nominal_fallback", test_nan_inf_missing_sensor_nominal_fallback);
    run_test("acoustic_fan_and_power_saturation_triggers", test_acoustic_fan_and_power_saturation_triggers);
    run_test("degenerate_config_sanitization_and_bounds", test_degenerate_config_sanitization_and_bounds);
    run_test("adversarial_overflow_hysteresis_and_subzero_temp", test_adversarial_overflow_hysteresis_and_subzero_temp);

    std::printf("\nTotal: %d passed, %d failed\n", g_tests_passed, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
