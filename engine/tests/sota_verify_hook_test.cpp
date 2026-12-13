// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/tests/sota_verify_hook_test.cpp
//
// Unit tests for engine/include/strata/core/sota_verify_hook.hpp (Pack 24 Lane 8).

#include "strata/core/sota_verify_hook.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <limits>
#include <string>
#include <vector>

#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define STRATA_TEST_HAS_ASAN 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__)
#define STRATA_TEST_HAS_ASAN 1
#endif

#if !defined(STRATA_TEST_HAS_ASAN)
namespace {
std::atomic<std::uint64_t> g_alloc_count{0};
}  // namespace

void* operator new(std::size_t sz) {
    g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    void* p = std::malloc(sz == 0 ? 1 : sz);
    if (!p) throw std::bad_alloc();
    return p;
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
#endif

namespace {

void set_env(const char* name, const char* value) {
    if (value == nullptr) {
        ::unsetenv(name);
    } else {
        ::setenv(name, value, 1);
    }
}

void clear_all_sota_verify_env() {
    set_env("STRATA_SOTA_AUTOPILOT", nullptr);
    set_env("STRATA_ENTROPY_SPEC_DEPTH", nullptr);
    set_env("STRATA_SPEC_KV_COW_ROLLBACK", nullptr);
    set_env("STRATA_THERMAL_SUSTAIN_GOV", nullptr);
    set_env("STRATA_KV_FP8", nullptr);
    set_env("STRATA_HC_Q8", nullptr);
    set_env("STRATA_ALLOW_SSD_KV_SPILL", nullptr);
    set_env("STRATA_GDN_QUANT_UNSAFE", nullptr);
    strata::core::sota_verify_reset_telemetry_once_for_test();
}

std::string read_tmpfile(std::FILE* f) {
    std::fflush(f);
    std::rewind(f);
    std::string out;
    char buf[256];
    while (std::size_t n = std::fread(buf, 1, sizeof(buf), f)) {
        out.append(buf, n);
    }
    return out;
}

void test_default_off_zero_alloc_and_noop() {
    clear_all_sota_verify_env();

    std::FILE* sink = std::tmpfile();
    assert(sink != nullptr);

#if !defined(STRATA_TEST_HAS_ASAN)
    const std::uint64_t alloc_before = g_alloc_count.load(std::memory_order_relaxed);
#endif
    assert(!strata::core::sota_verify_hook_active());
    assert(strata::core::sota_verify_invariants_ok());

    strata::core::SotaVerifyStepInput in{};
    in.window_t = 4u;
    in.pos0 = 128;
    in.baseline_depth = 5u;
    in.baseline_beam_width = 2u;
    const auto plan = strata::core::sota_verify_compute_step_plan(in);
    const bool emitted = strata::core::sota_verify_emit_telemetry_once("verify", &plan, sink);
#if !defined(STRATA_TEST_HAS_ASAN)
    const std::uint64_t alloc_after = g_alloc_count.load(std::memory_order_relaxed);
    assert(alloc_after == alloc_before);
#endif

    assert(!plan.active);
    assert(plan.invariants_ok);
    assert(plan.zero_ssd_pass_enforced);
    assert(plan.fp8_rejected);
    assert(!plan.entropy_adaptive_active);
    assert(!plan.cow_rollback_active);
    assert(!plan.thermal_governor_active);
    assert(plan.target_depth == 5u);
    assert(plan.target_beam_width == 2u);
    assert(plan.cow_kv_bytes_copied == 0ULL);
    assert(!emitted);
    assert(read_tmpfile(sink).empty());
    std::fclose(sink);
}

void test_dynamic_entropy_toggle() {
    clear_all_sota_verify_env();
    assert(!strata::core::sota_verify_hook_active());

    set_env("STRATA_ENTROPY_SPEC_DEPTH", "1");
    assert(strata::core::sota_verify_hook_active());

    // Low-entropy peaked logits vs high-entropy flat logits.
    std::vector<float> peaked(64, -8.0f);
    peaked[0] = 10.0f;
    std::vector<float> flat(64, 0.0f);

    strata::core::SotaVerifyStepInput in_low{};
    in_low.draft_logits = peaked.data();
    in_low.vocab_size = peaked.size();
    in_low.temperature = 1.0;

    strata::core::SotaVerifyStepInput in_high{};
    in_high.draft_logits = flat.data();
    in_high.vocab_size = flat.size();
    in_high.temperature = 1.0;

    const auto plan_low = strata::core::sota_verify_compute_step_plan(in_low);
    const auto plan_high = strata::core::sota_verify_compute_step_plan(in_high);

    assert(plan_low.active && plan_low.entropy_adaptive_active);
    assert(!plan_low.cow_rollback_active && !plan_low.thermal_governor_active);
    assert(plan_high.active && plan_high.entropy_adaptive_active);
    assert(plan_low.target_depth >= plan_high.target_depth);
    assert(plan_low.zero_ssd_pass_enforced && plan_low.fp8_rejected);

    // Dynamic OFF without process restart.
    set_env("STRATA_ENTROPY_SPEC_DEPTH", "0");
    assert(!strata::core::sota_verify_hook_active());
    clear_all_sota_verify_env();
}

void test_cow_rollback_bridge_and_slot_clamp() {
    clear_all_sota_verify_env();
    set_env("STRATA_SPEC_KV_COW_ROLLBACK", "1");
    assert(strata::core::sota_verify_hook_active());

    strata::core::SpecKvCowConfig cfg{};
    cfg.total_slots = 8u;
    cfg.slot_bytes = 4096u;
    cfg.max_draft_nodes = 8u;
    cfg.max_sequence_slots = 8u;
    strata::core::SpecKvCowRollbackManager mgr(cfg);
    assert(mgr.valid());
    assert(mgr.allocate_committed_slots(6u) == strata::core::SpecKvStatus::Ok);
    assert(mgr.free_slot_count() == 2u);

    strata::core::SotaVerifyStepInput in{};
    in.baseline_depth = 6u;
    in.baseline_beam_width = 1u;

    const auto plan = strata::core::sota_verify_compute_step_plan(in, nullptr, &mgr, nullptr);
    assert(plan.active);
    assert(plan.cow_rollback_active);
    assert(plan.cow_depth_clamped_for_slots);
    assert(plan.target_depth == 2u);
    assert(plan.cow_max_draft_nodes == 2u);
    assert(plan.cow_kv_bytes_copied == 0ULL);
    assert(plan.zero_ssd_pass_enforced);

    clear_all_sota_verify_env();
}

void test_thermal_governor_bridge() {
    clear_all_sota_verify_env();
    set_env("STRATA_THERMAL_SUSTAIN_GOV", "1");
    assert(strata::core::sota_verify_hook_active());

    strata::core::ThermalSustainGovernor gov(strata::core::make_rx7800xt_single_gpu_config());
    strata::core::SotaVerifyStepInput in{};
    in.baseline_depth = 8u;
    in.thermal_telemetry.amd_gpu.edge_temp_c = 86.0;
    in.thermal_telemetry.amd_gpu.hotspot_temp_c = 96.0;
    in.thermal_telemetry.amd_gpu.vram_temp_c = 95.0;
    in.thermal_telemetry.amd_gpu.power_w = 270.0;
    in.thermal_telemetry.amd_gpu.fan_rpm_pct = 95.0;

    const auto plan = strata::core::sota_verify_compute_step_plan(in, nullptr, nullptr, &gov);
    assert(plan.active);
    assert(plan.thermal_governor_active);
    assert(plan.thermal_throttle_active);
    assert(plan.thermal_band == strata::core::ThermalBand::EmergencyProtect);
    assert(plan.inter_step_pace_us > 0u);
    assert(plan.throughput_scale < 1.0);
    assert(plan.target_depth < 8u);
    assert(plan.target_depth >= strata::core::kEntropySpecMinDepth);

    clear_all_sota_verify_env();
}

void test_autopilot_and_explicit_override() {
    clear_all_sota_verify_env();
    set_env("STRATA_SOTA_AUTOPILOT", "1");
    assert(strata::core::sota_verify_hook_active());

    const auto flags_all = strata::core::sota_verify_read_effective_flags();
    assert(flags_all.autopilot);
    assert(flags_all.entropy_spec_depth);
    assert(flags_all.spec_kv_cow_rollback);
    assert(flags_all.thermal_sustain_gov);
    assert(flags_all.enabled_count() == 3u);

    // Explicit "0" overrides autopilot for a single sub-module.
    set_env("STRATA_THERMAL_SUSTAIN_GOV", "0");
    const auto flags_partial = strata::core::sota_verify_read_effective_flags();
    assert(flags_partial.autopilot);
    assert(flags_partial.entropy_spec_depth);
    assert(flags_partial.spec_kv_cow_rollback);
    assert(!flags_partial.thermal_sustain_gov);
    assert(flags_partial.enabled_count() == 2u);

    clear_all_sota_verify_env();
}

void test_hard_invariants_fail_closed() {
    clear_all_sota_verify_env();
    set_env("STRATA_SOTA_AUTOPILOT", "1");

    // 1) Env STRATA_KV_FP8=1 rejected.
    set_env("STRATA_KV_FP8", "1");
    assert(!strata::core::sota_verify_invariants_ok());
    {
        const auto plan = strata::core::sota_verify_compute_step_plan(strata::core::SotaVerifyStepInput{});
        assert(!plan.invariants_ok);
        assert(!plan.active);
        assert(plan.fp8_rejected);
        assert(plan.zero_ssd_pass_enforced);
    }
    set_env("STRATA_KV_FP8", nullptr);

    // 2) Input request_fp8_kv=true rejected.
    {
        strata::core::SotaVerifyStepInput in{};
        in.request_fp8_kv = true;
        const auto plan = strata::core::sota_verify_compute_step_plan(in);
        assert(!plan.invariants_ok);
        assert(!plan.active);
        assert(plan.fp8_rejected);
    }

    // 3) Env STRATA_ALLOW_SSD_KV_SPILL=1 rejected (0-SSD PASS).
    set_env("STRATA_ALLOW_SSD_KV_SPILL", "1");
    assert(!strata::core::sota_verify_invariants_ok());
    {
        const auto plan = strata::core::sota_verify_compute_step_plan(strata::core::SotaVerifyStepInput{});
        assert(!plan.invariants_ok);
        assert(!plan.active);
        assert(plan.zero_ssd_pass_enforced);
    }
    set_env("STRATA_ALLOW_SSD_KV_SPILL", nullptr);

    // 4) Input request_ssd_spill=true rejected.
    {
        strata::core::SotaVerifyStepInput in{};
        in.request_ssd_spill = true;
        const auto plan = strata::core::sota_verify_compute_step_plan(in);
        assert(!plan.invariants_ok);
        assert(!plan.active);
        assert(plan.zero_ssd_pass_enforced);
    }

    // 5) STRATA_HC_Q8=1 and STRATA_GDN_QUANT_UNSAFE=1 rejected.
    set_env("STRATA_HC_Q8", "1");
    assert(!strata::core::sota_verify_invariants_ok());
    set_env("STRATA_HC_Q8", nullptr);

    set_env("STRATA_GDN_QUANT_UNSAFE", "1");
    assert(!strata::core::sota_verify_invariants_ok());
    set_env("STRATA_GDN_QUANT_UNSAFE", nullptr);

    clear_all_sota_verify_env();
}

void test_telemetry_emit_once() {
    clear_all_sota_verify_env();
    set_env("STRATA_SOTA_AUTOPILOT", "1");

    std::FILE* sink = std::tmpfile();
    assert(sink != nullptr);

    strata::core::SotaVerifyStepInput in{};
    in.window_t = 4u;
    in.kv_free_slots = 64u;
    const auto plan = strata::core::sota_verify_compute_step_plan(in);

    assert(strata::core::sota_verify_emit_telemetry_once("verify", &plan, sink));
    assert(!strata::core::sota_verify_emit_telemetry_once("verify", &plan, sink));

    const std::string text = read_tmpfile(sink);
    assert(text.find("[strata-sota-verify]") != std::string::npos);
    assert(text.find("tag=verify") != std::string::npos);
    assert(text.find("0-SSD-PASS=1") != std::string::npos);
    assert(text.find("fp8=REJECTED") != std::string::npos);
    assert(text.find("cow_copied=0") != std::string::npos);

    std::fclose(sink);
    clear_all_sota_verify_env();
}


void test_adversarial_regressions_pack25() {
    clear_all_sota_verify_env();

    // Regression 1: Autopilot=1 with all 3 sub-modules explicitly "0" -> hook inactive & 0 allocs.
    set_env("STRATA_SOTA_AUTOPILOT", "1");
    set_env("STRATA_ENTROPY_SPEC_DEPTH", "0");
    set_env("STRATA_SPEC_KV_COW_ROLLBACK", "0");
    set_env("STRATA_THERMAL_SUSTAIN_GOV", "0");
    assert(!strata::core::sota_verify_hook_active());
    {
        const auto plan = strata::core::sota_verify_compute_step_plan(strata::core::SotaVerifyStepInput{});
        assert(!plan.active);
    }
    clear_all_sota_verify_env();

    // Regression 2: Valid cow_mgr with 0 free slots must clamp cow_max_draft_nodes=0 & verify_node_budget=0.
    set_env("STRATA_SPEC_KV_COW_ROLLBACK", "1");
    {
        strata::core::SpecKvCowConfig cfg{};
        cfg.total_slots = 4u;
        cfg.slot_bytes = 4096u;
        cfg.max_draft_nodes = 4u;
        cfg.max_sequence_slots = 4u;
        strata::core::SpecKvCowRollbackManager mgr(cfg);
        assert(mgr.valid());
        assert(mgr.allocate_committed_slots(4u) == strata::core::SpecKvStatus::Ok);
        assert(mgr.free_slot_count() == 0u);

        strata::core::SotaVerifyStepInput in{};
        in.baseline_depth = 6u;
        in.baseline_beam_width = 2u;
        const auto plan = strata::core::sota_verify_compute_step_plan(in, nullptr, &mgr, nullptr);
        assert(plan.active);
        assert(plan.cow_rollback_active);
        assert(plan.cow_max_draft_nodes == 0u);
        assert(plan.cow_depth_clamped_for_slots);
        assert(plan.target_depth == strata::core::kEntropySpecMinDepth);
        assert(plan.verify_node_budget == 0u);
    }
    clear_all_sota_verify_env();

    // Regression 3: Thermal throttle clamps verify_node_budget & NaN telemetry stays finite.
    set_env("STRATA_THERMAL_SUSTAIN_GOV", "1");
    {
        strata::core::SotaVerifyStepInput in{};
        in.baseline_depth = 8u;
        in.baseline_beam_width = 1u;
        in.thermal_telemetry.amd_gpu.hotspot_temp_c = 98.0;
        in.thermal_telemetry.amd_gpu.edge_temp_c = std::numeric_limits<double>::quiet_NaN();
        const auto plan = strata::core::sota_verify_compute_step_plan(in);
        assert(plan.active);
        assert(std::isfinite(plan.throughput_scale));
        assert(std::isfinite(plan.expected_accepted_tokens));
        assert(plan.verify_node_budget <= plan.target_depth * plan.target_beam_width);
    }
    clear_all_sota_verify_env();
}

}  // namespace

int main() {
    test_default_off_zero_alloc_and_noop();
    test_dynamic_entropy_toggle();
    test_cow_rollback_bridge_and_slot_clamp();
    test_thermal_governor_bridge();
    test_autopilot_and_explicit_override();
    test_hard_invariants_fail_closed();
    test_telemetry_emit_once();
    test_adversarial_regressions_pack25();
    std::printf("sota_verify_hook_test: ALL 8 TESTS PASSED\n");
    return 0;
}
