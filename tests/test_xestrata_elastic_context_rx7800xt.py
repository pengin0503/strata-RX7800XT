#!/usr/bin/env python3
"""Pytest harness compiling & running C++17 release (-O2 -Werror) and ASan/UBSan tests
for the RX 7800 XT 3-Tier Elastic Context Auto-Growth Planner ported from XeStrata."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


CPP_TEST_SOURCE = r'''
#include "strata/core/context_fit_rx7800xt.hpp"
#include "strata/core/kv_elastic_rx7800xt.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

using namespace strata::core;

namespace {

int g_checks = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

void test_dual_os_vram_ceilings() {
    const auto disp = rx7800xt_vram_ceiling(Rx7800XtOsProfile::Ubuntu2404Display);
    check(std::string(disp.name) == "ubuntu_2404_display", "display name");
    check(disp.vram_cap_mib == 15360ULL, "display cap 15360 MiB");
    check(disp.safety_margin_mib == 512ULL, "display margin 512 MiB");
    check(disp.safe_ceiling_mib == 14848ULL, "display safe ceiling 14848 MiB");
    check(disp.vram_cap_bytes() - disp.safety_margin_bytes() == disp.safe_ceiling_bytes(),
          "display byte math");
    check(disp.vmm_2mb_preferred, "display prefers 2 MiB VMM");

    const auto head = rx7800xt_vram_ceiling(Rx7800XtOsProfile::Ubuntu2404Headless);
    check(std::string(head.name) == "ubuntu_2404_headless", "headless name");
    check(head.vram_cap_mib == 15872ULL, "headless cap 15872 MiB");
    check(head.safety_margin_mib == 512ULL, "headless margin 512 MiB");
    check(head.safe_ceiling_mib == 15360ULL, "headless safe ceiling 15360 MiB");
    check(head.vram_cap_bytes() - head.safety_margin_bytes() == head.safe_ceiling_bytes(),
          "headless byte math");
    check(head.vmm_2mb_preferred, "headless prefers 2 MiB VMM");

    const auto wddm = rx7800xt_vram_ceiling(Rx7800XtOsProfile::Windows11Wddm);
    check(std::string(wddm.name) == "windows_11_wddm", "wddm name");
    check(wddm.vram_cap_mib == 14848ULL, "wddm cap 14848 MiB");
    check(wddm.safety_margin_mib == 512ULL, "wddm margin 512 MiB");
    check(wddm.safe_ceiling_mib == 14336ULL, "wddm safe ceiling 14336 MiB");
    check(wddm.vram_cap_bytes() - wddm.safety_margin_bytes() == wddm.safe_ceiling_bytes(),
          "wddm byte math");
    check(!wddm.vmm_2mb_preferred, "wddm falls back to non-VMM");

    Rx7800XtOsProfile parsed = Rx7800XtOsProfile::Windows11Wddm;
    check(parse_rx7800xt_os_profile("ubuntu_2404_display", parsed) &&
              parsed == Rx7800XtOsProfile::Ubuntu2404Display,
          "parse display");
    check(parse_rx7800xt_os_profile("ubuntu_2404_headless", parsed) &&
              parsed == Rx7800XtOsProfile::Ubuntu2404Headless,
          "parse headless");
    check(parse_rx7800xt_os_profile("windows_11_wddm", parsed) &&
              parsed == Rx7800XtOsProfile::Windows11Wddm,
          "parse wddm");
    check(!parse_rx7800xt_os_profile("unknown_os", parsed), "reject unknown os");
    check(!parse_rx7800xt_os_profile(nullptr, parsed), "reject nullptr os");
}

void test_k8v4_footprint_and_context_fit() {
    const auto model = KvFootprintModel::qwen4_35b_a3b_mix_s_k8v4();
    check(model.zero_ssd_strict, "mix-s model enforces 0-SSD");

    // 12.437 GiB = 12735.488 MiB -> 13,354,127,066 bytes
    const double base_gib = static_cast<double>(model.base_resident_bytes) /
                            static_cast<double>(kRx7800XtGiB);
    check(std::fabs(base_gib - 12.437) < 1e-6, "base resident ~12.437 GiB");

    // 7.68 MiB per 1K (1024) tokens -> 256K = 1966.08 MiB
    const double kv_1k_mib = static_cast<double>(model.kv_bytes(1024)) /
                             static_cast<double>(kRx7800XtMiB);
    check(std::fabs(kv_1k_mib - 7.68) < 1e-5, "k8v4 1K tokens = 7.68 MiB");

    const double kv_256k_mib = static_cast<double>(model.kv_bytes(262144)) /
                               static_cast<double>(kRx7800XtMiB);
    check(std::fabs(kv_256k_mib - 1966.08) < 1e-4, "k8v4 256K tokens = 1966.08 MiB");

    // Monotonicity check
    uint64_t prev = 0;
    for (int64_t cells = 1024; cells <= 524288; cells += 1024) {
        const uint64_t b = model.kv_bytes(cells);
        check(b > prev, "kv_bytes strictly increasing per 1K step");
        prev = b;
    }

    // Ubuntu 24.04 Headless (15360 MiB safe): 256K fits without clamping; 512K clamps to 341K
    const auto fit_head_256 =
        plan_context_fit_rx7800xt(Rx7800XtOsProfile::Ubuntu2404Headless, 262144, model);
    check(fit_head_256.cells == 262144, "headless fits 256K");
    check(!fit_head_256.clamped, "headless 256K not clamped");
    check(fit_head_256.oom_safe, "headless 256K oom_safe");
    check(fit_head_256.total_at_fit_bytes <= fit_head_256.safe_ceiling_bytes,
          "headless total <= safe ceiling");

    const auto fit_head_512 =
        plan_context_fit_rx7800xt(Rx7800XtOsProfile::Ubuntu2404Headless, 524288, model);
    check(fit_head_512.cells == 341 * 1024, "headless 512K clamps to 341K");
    check(fit_head_512.clamped, "headless 512K clamped");
    check(fit_head_512.oom_safe, "headless 512K oom_safe");

    // Ubuntu 24.04 Display (14848 MiB safe): 256K fits without clamping; 512K clamps to 275K
    const auto fit_disp_256 =
        plan_context_fit_rx7800xt(Rx7800XtOsProfile::Ubuntu2404Display, 262144, model);
    check(fit_disp_256.cells == 262144, "display fits 256K");
    check(!fit_disp_256.clamped, "display 256K not clamped");
    check(fit_disp_256.oom_safe, "display 256K oom_safe");

    const auto fit_disp_512 =
        plan_context_fit_rx7800xt(Rx7800XtOsProfile::Ubuntu2404Display, 524288, model);
    check(fit_disp_512.cells == 275 * 1024, "display 512K clamps to 275K");
    check(fit_disp_512.clamped, "display 512K clamped");
    check(fit_disp_512.oom_safe, "display 512K oom_safe");

    // Windows 11 WDDM (14336 MiB safe): 256K clamps OOM-safely to 208K (212,992 cells)
    const auto fit_wddm_256 =
        plan_context_fit_rx7800xt(Rx7800XtOsProfile::Windows11Wddm, 262144, model);
    check(fit_wddm_256.cells == 208 * 1024, "wddm 256K clamps to 208K");
    check(fit_wddm_256.clamped, "wddm 256K clamped");
    check(fit_wddm_256.oom_safe, "wddm 256K oom_safe");
    check(fit_wddm_256.total_at_fit_bytes <= 14336ULL * kRx7800XtMiB,
          "wddm total <= 14336 MiB safe ceiling");

    // Live observed_free_vram_bytes further restricts room (1024 MiB free - 512 MiB margin = 512 MiB -> 66K)
    const auto fit_live = plan_context_fit_rx7800xt(
        Rx7800XtOsProfile::Ubuntu2404Headless, 262144, model, 1024ULL * kRx7800XtMiB);
    check(fit_live.cells == 66 * 1024, "live free VRAM 1024 MiB clamps to 66K");
    check(fit_live.clamped, "live free VRAM clamped");
    check(fit_live.oom_safe, "live free VRAM oom_safe");
}

void test_prefill_vram_budget() {
    Rx7800XtVramBudget budget(Rx7800XtOsProfile::Windows11Wddm);
    check(budget.safe_ceiling_bytes() == 14336ULL * kRx7800XtMiB, "budget wddm safe ceiling");

    const auto model = KvFootprintModel::qwen4_35b_a3b_mix_s_k8v4();
    // Reserve 128K KV (~983 MiB)
    check(budget.set_kv_reserved_bytes(model.kv_bytes(131072)), "reserve 128K KV");
    // Reserve scratch slots within remaining ~617 MiB
    check(budget.reserve_slot(Rx7800XtBudgetSlot::GemmScratch, 256ULL * kRx7800XtMiB),
          "reserve GemmScratch 256 MiB");
    check(budget.reserve_slot(Rx7800XtBudgetSlot::SplitKWorkspace, 128ULL * kRx7800XtMiB),
          "reserve SplitK 128 MiB");
    check(budget.reserve_slot(Rx7800XtBudgetSlot::AuxScratch, 64ULL * kRx7800XtMiB),
          "reserve AuxScratch 64 MiB");
    // Oversized slot must be rejected without mutating state
    check(!budget.reserve_slot(Rx7800XtBudgetSlot::KvStageDoubleBuf, 512ULL * kRx7800XtMiB),
          "reject oversized KvStageDoubleBuf");
    check(budget.total_used_bytes() <= budget.safe_ceiling_bytes(), "budget stays within safe ceiling");

    // Reclaim optional slots (AuxScratch 64 MiB + SplitK 128 MiB = 192 MiB >= 150 MiB)
    const uint64_t freed = budget.reclaim_optional(150ULL * kRx7800XtMiB);
    check(freed == 192ULL * kRx7800XtMiB, "reclaim frees AuxScratch + SplitK");
    check(budget.scratch_reserved_bytes() == 256ULL * kRx7800XtMiB, "GemmScratch preserved");
}

void test_opt_in_default_off_and_zero_ssd() {
    // Default config MUST be opt-in OFF and 0-SSD
    ElasticContextConfig def_cfg;
    check(!def_cfg.opt_in_enabled, "default opt_in_enabled MUST be false");
    check(!def_cfg.allow_ssd_spill, "default allow_ssd_spill MUST be false");
    check(def_cfg.enforce_zero_ssd_mix_s, "default enforce_zero_ssd_mix_s MUST be true");
    check(def_cfg.initial_cells == 16384, "default initial_cells = 16K");
    check(def_cfg.max_context_cells == 262144, "default max_context_cells = 256K");

    ElasticContextPlanner disabled_planner(def_cfg);
    check(!disabled_planner.is_enabled(), "planner disabled when opt_in_enabled == false");
    check(disabled_planner.active_tier() == ElasticTier::Disabled, "tier Disabled when opt-in OFF");
    check(disabled_planner.current_cells() == 0, "0 elastic cells when disabled");
    check(disabled_planner.mapped_chunks() == 0, "0 mapped chunks when disabled");

    const auto disabled_step = disabled_planner.plan_for_request(65536);
    check(disabled_step.action == ElasticAction::DisabledOptInOff, "step action DisabledOptInOff");
    check(disabled_step.zero_ssd_preserved, "0-SSD preserved when disabled");
    check(disabled_step.delta_chunks == 0, "no chunk delta when disabled");

    // for_os_profile() without explicit opt_in also defaults to OFF
    const auto disp_off = ElasticContextConfig::for_os_profile(Rx7800XtOsProfile::Ubuntu2404Display);
    check(!disp_off.opt_in_enabled, "for_os_profile defaults opt_in_enabled=false");

    // Attempting SSD spill on mix-s must be strictly rejected
    auto bad_ssd_cfg = ElasticContextConfig::for_os_profile(Rx7800XtOsProfile::Ubuntu2404Headless, true);
    bad_ssd_cfg.allow_ssd_spill = true;
    ElasticContextPlanner bad_ssd_planner(bad_ssd_cfg);
    check(!bad_ssd_planner.is_enabled(), "SSD spill on mix-s disables planner");
    const auto bad_step = bad_ssd_planner.plan_for_request(65536);
    check(bad_step.action == ElasticAction::RejectedZeroSsd, "SSD spill rejected with RejectedZeroSsd");
    check(bad_step.zero_ssd_preserved, "0-SSD invariant preserved on rejection");
}

void test_tier1_ubuntu_display_grow_shrink_16k_to_256k() {
    auto cfg = ElasticContextConfig::for_os_profile(Rx7800XtOsProfile::Ubuntu2404Display, true);
    cfg.grow_hold_mode = KvGrowHoldMode::ForceOff;  // test immediate shrink first

    ElasticContextPlanner planner(cfg);
    check(planner.is_enabled(), "display planner enabled");
    check(planner.active_tier() == ElasticTier::Tier1Vmm2MiB, "display selects Tier 1 (2 MiB VMM)");
    check(planner.current_cells() == 16384, "starts at 16K cells");
    check(planner.ceiling_cells() == 262144, "display ceiling allows 256K");

    // Short request <= 16K is NoOp
    const auto s0 = planner.plan_for_request(4096);
    check(s0.action == ElasticAction::NoOp, "4K request at 16K is NoOp");
    check(s0.planned_cells == 16384, "stays at 16K");
    check(s0.oom_safe && s0.zero_ssd_preserved, "oom_safe & 0-SSD");

    // Grow 16K -> 32K -> 64K -> 128K -> 256K
    const int64_t steps[] = {20000, 60000, 120000, 260000};
    const int64_t expected[] = {32768, 65536, 131072, 262144};
    uint64_t prev_epoch = planner.graph_epoch();
    for (int i = 0; i < 4; ++i) {
        const auto plan = planner.plan_for_request(steps[i]);
        check(plan.action == ElasticAction::GrowInPlace, "grow step is GrowInPlace");
        check(plan.planned_cells == expected[i], "grow step quantized to 16K multiple");
        check(plan.delta_chunks > 0, "grow maps positive VMM chunks");
        check(!plan.release_before_alloc, "Tier 1 remaps in-place without release-before-alloc");
        check(plan.graph_epoch == prev_epoch + 1, "graph_epoch increments on grow");
        check(plan.oom_safe, "grow step oom_safe");
        check(plan.total_vram_bytes <= 14848ULL * kRx7800XtMiB, "total <= display safe ceiling");
        check(plan.zero_ssd_preserved, "0-SSD preserved");
        prev_epoch = plan.graph_epoch;
    }
    check(planner.high_water_cells() == 262144, "high water reached 256K");

    // Over-request 300K clamps safely at 256K ceiling
    const auto clamp_plan = planner.plan_for_request(300000);
    check(clamp_plan.action == ElasticAction::ClampedAtCeiling, "300K clamps at ceiling");
    check(clamp_plan.planned_cells == 262144, "clamped at 256K");
    check(clamp_plan.clamped && clamp_plan.oom_safe, "clamped & oom_safe");

    // Shrink 256K -> 128K -> 16K
    const auto sh1 = planner.plan_for_request(100000);
    check(sh1.action == ElasticAction::ShrinkInPlace, "shrink 256K -> 112K/128K");
    check(sh1.planned_cells == 114688, "100000 rounds up to 7 * 16K = 114688");
    check(sh1.delta_chunks < 0, "shrink unmaps chunks");
    check(planner.expert_cache_returned_chunks() > 0, "chunks returned to expert cache");

    const auto sh2 = planner.plan_for_request(2048);
    check(sh2.action == ElasticAction::ShrinkInPlace, "shrink down to 16K floor");
    check(sh2.planned_cells == 16384, "floored at initial 16K");
    check(sh2.delta_chunks < 0, "unmaps remaining chunks");
    check(sh2.oom_safe && sh2.zero_ssd_preserved, "oom_safe & 0-SSD after shrink");
}

void test_tier1_ubuntu_headless_higher_ceiling() {
    auto cfg = ElasticContextConfig::for_os_profile(Rx7800XtOsProfile::Ubuntu2404Headless, true);
    cfg.max_context_cells = 393216;  // Request 384K to verify clamping at 341K (headless safe ceiling)
    cfg.grow_hold_mode = KvGrowHoldMode::ForceOff;

    ElasticContextPlanner planner(cfg);
    check(planner.active_tier() == ElasticTier::Tier1Vmm2MiB, "headless Tier 1");
    check(planner.ceiling_cells() == 341 * 1024, "headless safe ceiling = 341K");

    const auto grow = planner.plan_for_request(393216);
    check(grow.action == ElasticAction::ClampedAtCeiling, "headless 384K clamps at 341K");
    check(grow.planned_cells == 341 * 1024, "planned = 341K");
    check(grow.clamped && grow.oom_safe, "clamped & oom_safe");
    check(grow.total_vram_bytes <= 15360ULL * kRx7800XtMiB, "total <= 15360 MiB headless safe ceiling");
}

void test_tier2_vmm_64k_pieced_and_grow_hold() {
    auto cfg = ElasticContextConfig::for_os_profile(Rx7800XtOsProfile::Ubuntu2404Display, true);
    cfg.vmm_supported = true;
    cfg.vmm_large_pages = false;
    cfg.vmm_granularity_bytes = kRx7800XtVmm64KiBGranularity;
    cfg.grow_hold_mode = KvGrowHoldMode::Auto;

    ElasticContextPlanner planner(cfg);
    check(planner.active_tier() == ElasticTier::Tier2Vmm64KiBPieced, "64 KiB VMM selects Tier 2");
    check(!planner.grow_hold_enabled(), "Auto grow-hold is OFF on 64 KiB pages");

    const auto g = planner.plan_for_request(65536);
    check(g.action == ElasticAction::GrowInPlace && g.planned_cells == 65536, "Tier 2 grows to 64K");
    check(g.delta_chunks > 100, "64 KiB chunks > 100 for 48K growth");

    // Even with parked_conversation_waiting=true, Auto grow-hold is OFF on Tier 2 -> shrinks immediately
    const auto s = planner.plan_for_request(8192, /*parked_conversation_waiting=*/true);
    check(s.action == ElasticAction::ShrinkInPlace, "Tier 2 Auto shrinks even with parked conversation");
    check(s.planned_cells == 16384, "Tier 2 shrunk back to 16K");
}

void test_tier3_windows_11_wddm_clamping_and_release_before_alloc() {
    auto cfg = ElasticContextConfig::for_os_profile(Rx7800XtOsProfile::Windows11Wddm, true);
    cfg.grow_hold_mode = KvGrowHoldMode::ForceOff;

    ElasticContextPlanner planner(cfg);
    check(planner.is_enabled(), "wddm planner enabled");
    check(planner.active_tier() == ElasticTier::Tier3NonVmmRealloc, "wddm selects Tier 3 non-VMM");
    check(planner.current_cells() == 16384, "wddm starts at 16K");
    check(planner.ceiling_cells() == 208 * 1024, "wddm safe ceiling = 208K");

    // Request 256K -> OOM-safe clamped to 208K with release_before_alloc = true (1.00x peak)
    const auto grow = planner.plan_for_request(262144);
    check(grow.action == ElasticAction::ClampedAtCeiling, "wddm 256K clamped at 208K");
    check(grow.planned_cells == 208 * 1024, "wddm planned = 208K");
    check(grow.release_before_alloc, "Tier 3 sets release_before_alloc=true for 1.00x peak");
    check(grow.clamped && grow.oom_safe, "wddm clamped & oom_safe");
    check(grow.total_vram_bytes <= 14336ULL * kRx7800XtMiB, "wddm total <= 14336 MiB safe ceiling");
    check(grow.zero_ssd_preserved, "wddm 0-SSD preserved");

    // Shrink back to 16K
    const auto sh = planner.plan_for_request(4096);
    check(sh.action == ElasticAction::ShrinkInPlace, "wddm shrinks to 16K");
    check(sh.planned_cells == 16384, "wddm at 16K");
    check(sh.release_before_alloc, "Tier 3 shrink also uses release_before_alloc");
}

void test_grow_hold_guard_policies_and_cooldown() {
    // 1. Env string parsing
    check(kv_grow_hold_from_env_str(nullptr, true) == true, "env nullptr follows large_pages=true");
    check(kv_grow_hold_from_env_str(nullptr, false) == false, "env nullptr follows large_pages=false");
    check(kv_grow_hold_from_env_str("auto", true) == true, "env auto follows true");
    check(kv_grow_hold_from_env_str("AUTO", false) == false, "env AUTO follows false");
    check(kv_grow_hold_from_env_str("1", false) == true, "env 1 overrides false");
    check(kv_grow_hold_from_env_str("0", true) == false, "env 0 overrides true");
    check(kv_grow_hold_from_env_str("true", false) == true, "env true overrides false");
    check(kv_grow_hold_from_env_str("false", true) == false, "env false overrides true");

    // 2. Tier 1 Auto grow-hold retains cells while parked conversation waits, then respects cooldown
    auto cfg = ElasticContextConfig::for_os_profile(Rx7800XtOsProfile::Ubuntu2404Display, true);
    cfg.grow_hold_mode = KvGrowHoldMode::Auto;
    cfg.grow_hold_cooldown_reqs = 2;

    ElasticContextPlanner planner(cfg);
    check(planner.grow_hold_enabled(), "Tier 1 Auto grow-hold is ON");

    const auto g = planner.plan_for_request(131072);
    check(g.action == ElasticAction::GrowInPlace && g.planned_cells == 131072, "grow to 128K");

    // Parked conversation waiting -> held indefinitely without consuming cooldown
    const auto h1 = planner.plan_for_request(8192, /*parked_conversation_waiting=*/true);
    check(h1.action == ElasticAction::HeldByGrowHold, "parked conversation holds 128K");
    check(h1.planned_cells == 131072 && h1.grow_hold_active, "still 128K, grow_hold_active");

    // Parked conversation gone -> cooldown holds for 2 requests, then 3rd shrinks
    const auto c1 = planner.plan_for_request(8192, false);
    check(c1.action == ElasticAction::HeldByGrowHold && c1.planned_cells == 131072, "cooldown 1");
    const auto c2 = planner.plan_for_request(8192, false);
    check(c2.action == ElasticAction::HeldByGrowHold && c2.planned_cells == 131072, "cooldown 2");
    const auto sh = planner.plan_for_request(8192, false);
    check(sh.action == ElasticAction::ShrinkInPlace && sh.planned_cells == 16384, "shrink after cooldown");

    // Grow again and verify force_shrink_to_initial() bypasses hold/cooldown
    const auto g2 = planner.plan_for_request(65536);
    check(g2.planned_cells == 65536, "grow to 64K");
    const auto forced = planner.force_shrink_to_initial();
    check(forced.action == ElasticAction::ShrinkInPlace && forced.planned_cells == 16384,
          "force_shrink_to_initial bypasses cooldown");
}

void test_zero_headroom_oom_safe_edge_case() {
    auto cfg = ElasticContextConfig::for_os_profile(Rx7800XtOsProfile::Windows11Wddm, true);
    // Base footprint exceeds WDDM 14336 MiB safe ceiling -> 0 headroom, no underflow
    cfg.footprint.base_resident_bytes = 14400ULL * kRx7800XtMiB;

    ElasticContextPlanner planner(cfg);
    check(planner.ceiling_cells() == 0, "zero headroom -> ceiling_cells == 0");
    check(planner.current_cells() == 0, "zero headroom -> current_cells == 0");

    const auto p = planner.plan_for_request(16384);
    check(p.action == ElasticAction::ClampedAtCeiling, "zero headroom clamps cleanly");
    check(p.planned_cells == 0, "planned_cells == 0");
    check(p.clamped, "clamped == true");
    check(!p.oom_safe, "oom_safe accurately reports base already exceeds ceiling");
}

}  // namespace

int main() {
    test_dual_os_vram_ceilings();
    test_k8v4_footprint_and_context_fit();
    test_prefill_vram_budget();
    test_opt_in_default_off_and_zero_ssd();
    test_tier1_ubuntu_display_grow_shrink_16k_to_256k();
    test_tier1_ubuntu_headless_higher_ceiling();
    test_tier2_vmm_64k_pieced_and_grow_hold();
    test_tier3_windows_11_wddm_clamping_and_release_before_alloc();
    test_grow_hold_guard_policies_and_cooldown();
    test_zero_headroom_oom_safe_edge_case();

    std::printf("ALL RX7800XT ELASTIC CONTEXT TESTS PASSED (%d checks)\n", g_checks);
    return 0;
}
'''


def _compiler_supports_sanitizers() -> bool:
    gpp = shutil.which("g++")
    if not gpp:
        return False
    with tempfile.TemporaryDirectory(prefix="strata_san_probe_") as tmpdir:
        ext = ".exe" if os.name == "nt" else ""
        src = os.path.join(tmpdir, "probe.cpp")
        binary = os.path.join(tmpdir, f"probe{ext}")
        with open(src, "w", encoding="utf-8") as f:
            f.write("int main() { return 0; }\n")
        proc = subprocess.run(
            [gpp, "-std=c++17", "-fsanitize=address,undefined", src, "-o", binary],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            return False
        run = subprocess.run([binary], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        return run.returncode == 0


class TestXeStrataElasticContextRx7800Xt(unittest.TestCase):
    gpp: str | None = None
    san_ok: bool = False
    results: dict[str, tuple[subprocess.CompletedProcess[str], subprocess.CompletedProcess[str] | None]] = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls.gpp = shutil.which("g++")
        cls.results = {}
        if not cls.gpp:
            return
        repo_root = Path(__file__).resolve().parent.parent
        context_fit_hpp = repo_root / "engine" / "include" / "strata" / "core" / "context_fit_rx7800xt.hpp"
        kv_elastic_hpp = repo_root / "engine" / "include" / "strata" / "core" / "kv_elastic_rx7800xt.hpp"
        if not context_fit_hpp.is_file() or not kv_elastic_hpp.is_file():
            return
        cls.san_ok = _compiler_supports_sanitizers()
        variants: list[tuple[str, list[str]]] = [("release_O2_Werror", ["-O2"])]
        if cls.san_ok:
            variants.append(("asan_ubsan", ["-O0", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"]))

        def _build_and_run(label: str, extra_flags: list[str]):
            with tempfile.TemporaryDirectory(prefix=f"strata_elastic_{label}_") as tmpdir:
                ext = ".exe" if os.name == "nt" else ""
                test_cpp = os.path.join(tmpdir, "test_elastic_context_rx7800xt.cpp")
                with open(test_cpp, "w", encoding="utf-8") as f:
                    f.write(CPP_TEST_SOURCE)
                binary = os.path.join(tmpdir, f"test_elastic_context_rx7800xt_{label}{ext}")
                compile_cmd = [
                    cls.gpp,
                    "-std=c++17",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    *extra_flags,
                    f"-I{repo_root / 'engine' / 'include'}",
                    test_cpp,
                    "-o",
                    binary,
                ]
                compile_proc = subprocess.run(
                    compile_cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                )
                run_proc = None
                if compile_proc.returncode == 0 and not compile_proc.stderr.strip():
                    run_proc = subprocess.run(
                        [binary],
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        check=False,
                    )
                return compile_proc, run_proc

        with ThreadPoolExecutor(max_workers=len(variants)) as pool:
            futs = {label: pool.submit(_build_and_run, label, flags) for label, flags in variants}
            for label, fut in futs.items():
                cls.results[label] = fut.result()

    def _assert_variant(self, label: str) -> None:
        if not self.gpp:
            self.skipTest("g++ not available on this host")
        repo_root = Path(__file__).resolve().parent.parent
        context_fit_hpp = repo_root / "engine" / "include" / "strata" / "core" / "context_fit_rx7800xt.hpp"
        kv_elastic_hpp = repo_root / "engine" / "include" / "strata" / "core" / "kv_elastic_rx7800xt.hpp"
        self.assertTrue(context_fit_hpp.is_file(), f"Missing header: {context_fit_hpp}")
        self.assertTrue(kv_elastic_hpp.is_file(), f"Missing header: {kv_elastic_hpp}")
        compile_proc, run_proc = self.results[label]
        self.assertEqual(
            compile_proc.returncode,
            0,
            f"[{label}] g++ compilation failed:\nSTDOUT:\n{compile_proc.stdout}\nSTDERR:\n{compile_proc.stderr}",
        )
        self.assertEqual(
            compile_proc.stderr.strip(),
            "",
            f"[{label}] Expected zero compiler warnings, got:\n{compile_proc.stderr}",
        )
        self.assertIsNotNone(run_proc)
        assert run_proc is not None
        self.assertEqual(
            run_proc.returncode,
            0,
            f"[{label}] C++ test binary failed:\nSTDOUT:\n{run_proc.stdout}\nSTDERR:\n{run_proc.stderr}",
        )
        self.assertIn("ALL RX7800XT ELASTIC CONTEXT TESTS PASSED", run_proc.stdout)
        print(f"[{label}] {run_proc.stdout.strip()}")

    def test_release_strict_werror(self) -> None:
        self._assert_variant("release_O2_Werror")

    def test_asan_ubsan(self) -> None:
        if not self.gpp:
            self.skipTest("g++ not available on this host")
        if not self.san_ok:
            self.skipTest("ASan/UBSan not supported by host g++")
        self._assert_variant("asan_ubsan")

    def test_headers_hygiene_and_zero_ssd_invariants(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        for rel in (
            "engine/include/strata/core/context_fit_rx7800xt.hpp",
            "engine/include/strata/core/kv_elastic_rx7800xt.hpp",
        ):
            text = (repo_root / rel).read_text(encoding="utf-8")
            self.assertIn("#pragma once", text)
            self.assertNotIn("STRATA_HC_Q8=1", text)
            self.assertNotIn("STRATA_KV_FP8=1", text)
            self.assertNotIn("STRATA_DRIVE_TEMP=", text)


if __name__ == "__main__":
    unittest.main()
