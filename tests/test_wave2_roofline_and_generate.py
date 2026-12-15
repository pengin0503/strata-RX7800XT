#!/usr/bin/env python3
"""Hardware-free unit tests for Wave 2 Lane 10:
  - RX 7800 XT (gfx1101) Theoretical Decode-200 Roofline Calculator
  - Program runtime defaults wiring (generate.cpp, generate_env_config.hpp, generate_adapt.hpp)
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import audit_decode200_redesign as AUDIT  # noqa: E402
import decode200_roofline_model as ROOFLINE  # noqa: E402

GENERATE_CPP = REPO_ROOT / "engine" / "src" / "program" / "generate.cpp"
GENERATE_ENV_HPP = REPO_ROOT / "engine" / "src" / "program" / "generate_env_config.hpp"
GENERATE_ADAPT_HPP = REPO_ROOT / "engine" / "src" / "program" / "generate_adapt.hpp"

REQUIRED_WAVE12_TOGGLES: tuple[str, ...] = (
    "STRATA_GFX11_DEFAULTS",
    "STRATA_GFX11_HC_SUPERFUSE",
    "STRATA_GFX11_MMVQ_SUPERFUSE",
    "STRATA_SPEC_ADAPTIVE_COST",
    "STRATA_GFX11_DEVICE_COMMIT_DAG",
    "STRATA_GFX11_QSA_FUSED_PIPE",
    "STRATA_GFX11_GDN_ZERO_COPY",
    "STRATA_GFX11_MOE_DEDUP_WAVE",
    "STRATA_GFX11_FUSED_ROUTER_GEMV",
    "STRATA_GFX11_LMHEAD_SPLIT_TOPK",
    "STRATA_MTP_ADAPTIVE_SPEC",
    "STRATA_MTP_REUSE_INTERMEDIATES",
    "STRATA_ELASTIC_VRAM_REBALANCE",
    "STRATA_GFX11_LAUNCH_COLLAPSE",
    "STRATA_GFX11_MALL_RESIDENCY",
)


class TestDecode200RooflinePhysics(unittest.TestCase):
    def test_hardware_spec_constants(self) -> None:
        hw = ROOFLINE.DEFAULT_HW
        self.assertEqual(hw.arch, "gfx1101")
        self.assertAlmostEqual(hw.gddr6_bw_gb_s, 624.0)
        self.assertAlmostEqual(hw.mall_mib, 64.0)
        self.assertAlmostEqual(hw.mall_bw_gb_s, 1600.0)
        self.assertEqual(hw.cu_count, 60)
        self.assertEqual(hw.wave_size, 32)
        self.assertEqual(hw.vram_mib, 15872)

    def test_dram_bytes_breakdown_exact_sum_and_context_scaling(self) -> None:
        kv_by_wl: dict[str, int] = {}
        for key in ROOFLINE.WORKLOAD_ORDER:
            prof = ROOFLINE.DEFAULT_WORKLOADS[key]
            base = ROOFLINE.compute_dram_bytes_breakdown(prof, post_wave12=False)
            w12 = ROOFLINE.compute_dram_bytes_breakdown(prof, post_wave12=True)

            for bd in (base, w12):
                parts_sum = (
                    bd.active_routed_experts_bytes
                    + bd.dense_projections_bytes
                    + bd.hc_bytes
                    + bd.lm_head_bytes
                    + bd.kv_bytes
                    + bd.gdn_bytes
                    + bd.ple_bytes
                )
                self.assertEqual(bd.total_bytes, parts_sum)
                self.assertGreater(bd.active_routed_experts_bytes, 0)
                self.assertGreater(bd.dense_projections_bytes, 0)
                self.assertGreater(bd.hc_bytes, 0)
                self.assertGreater(bd.lm_head_bytes, 0)
                self.assertGreater(bd.kv_bytes, 0)
                self.assertGreater(bd.gdn_bytes, 0)
                self.assertGreater(bd.ple_bytes, 0)

            self.assertLess(w12.total_bytes, base.total_bytes)
            kv_by_wl[key] = w12.kv_bytes

        self.assertLess(kv_by_wl["ja"], kv_by_wl["ctx_32k"])
        self.assertLess(kv_by_wl["ctx_32k"], kv_by_wl["ctx_128k"])

    def test_monotonicity_with_gddr6_bandwidth(self) -> None:
        prof = ROOFLINE.DEFAULT_WORKLOADS["code"]
        b = ROOFLINE.compute_dram_bytes_breakdown(prof, post_wave12=True)
        bws = (384.0, 512.0, 624.0, 768.0, 960.0)
        round_ms_list = []
        tok_s_list = []
        for bw in bws:
            hw = ROOFLINE.Rx7800XtHardwareSpec(gddr6_bw_gb_s=bw, sustained_gddr6_bw_gb_s=bw * 0.85)
            timing = ROOFLINE.compute_roofline_timing(
                b.total_bytes,
                mall_hit_rate=prof.mall_hit_rate_wave12,
                dispatches=prof.dispatches_wave12,
                hw=hw,
            )
            round_ms_list.append(timing.roofline_peak_round_ms)
            tok_s_list.append(ROOFLINE.decode_tok_s(2.2, timing.roofline_peak_round_ms))

        for i in range(len(bws) - 1):
            self.assertGreater(round_ms_list[i], round_ms_list[i + 1])
            self.assertLess(tok_s_list[i], tok_s_list[i + 1])

    def test_monotonicity_with_mall_hit_rate(self) -> None:
        prof = ROOFLINE.DEFAULT_WORKLOADS["ja"]
        b = ROOFLINE.compute_dram_bytes_breakdown(prof, post_wave12=True)
        hit_rates = (0.0, 0.15, 0.30, 0.55, 0.85, 1.0)
        eff_bws = []
        mem_times = []
        tok_s_list = []
        for hr in hit_rates:
            timing = ROOFLINE.compute_roofline_timing(
                b.total_bytes,
                mall_hit_rate=hr,
                dispatches=prof.dispatches_wave12,
                hw=ROOFLINE.DEFAULT_HW,
            )
            eff_bws.append(timing.effective_bw_gb_s)
            mem_times.append(timing.mem_time_peak_ms)
            tok_s_list.append(ROOFLINE.decode_tok_s(2.0, timing.roofline_peak_round_ms))

        for i in range(len(hit_rates) - 1):
            self.assertLess(eff_bws[i], eff_bws[i + 1])
            self.assertGreater(mem_times[i], mem_times[i + 1])
            self.assertLess(tok_s_list[i], tok_s_list[i + 1])

    def test_monotonicity_with_accepted_tok_per_round(self) -> None:
        pts = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
        for key in ROOFLINE.WORKLOAD_ORDER:
            res = ROOFLINE.evaluate_workload_roofline(
                ROOFLINE.DEFAULT_WORKLOADS[key],
                accepted_points=pts,
            )
            sweep = res["accepted_sweep"]
            self.assertEqual(len(sweep), len(pts))
            for i in range(len(sweep) - 1):
                self.assertLess(sweep[i]["baseline_tok_s"], sweep[i + 1]["baseline_tok_s"])
                self.assertLess(sweep[i]["projected_wave12_tok_s"], sweep[i + 1]["projected_wave12_tok_s"])
                self.assertLess(sweep[i]["roofline_sustained_tok_s"], sweep[i + 1]["roofline_sustained_tok_s"])
                self.assertLess(sweep[i]["roofline_peak_tok_s"], sweep[i + 1]["roofline_peak_tok_s"])
            for row in sweep:
                self.assertGreaterEqual(row["roofline_peak_tok_s"], row["roofline_sustained_tok_s"])

    def test_launch_collapse_math(self) -> None:
        lc = ROOFLINE.compute_launch_collapse(520, 190, launch_us=2.8)
        self.assertEqual(lc.dispatches_saved, 330)
        self.assertAlmostEqual(lc.reduction_pct, 100.0 * 330.0 / 520.0, places=6)
        self.assertAlmostEqual(lc.baseline_floor_ms, 520 * 2.8 / 1000.0, places=9)
        self.assertAlmostEqual(lc.collapsed_floor_ms, 190 * 2.8 / 1000.0, places=9)
        self.assertAlmostEqual(lc.saved_ms, (520 - 190) * 2.8 / 1000.0, places=9)

    def test_validation_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            ROOFLINE.compute_roofline_timing(1000, mall_hit_rate=1.2, dispatches=10)
        with self.assertRaises(ValueError):
            ROOFLINE.compute_roofline_timing(1000, mall_hit_rate=-0.1, dispatches=10)
        with self.assertRaises(ValueError):
            ROOFLINE.compute_launch_floor_ms(-1, 2.8)
        with self.assertRaises(ValueError):
            ROOFLINE.build_roofline_report(workload_keys=("nonexistent",))

    def test_cli_json_and_table_output(self) -> None:
        script = str(TOOLS_DIR / "decode200_roofline_model.py")

        proc_json = subprocess.run(
            [sys.executable, script, "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_json.returncode, 0, msg=proc_json.stderr)
        payload = json.loads(proc_json.stdout)
        self.assertEqual(payload["model_kind"], ROOFLINE.MODEL_KIND)
        self.assertIs(payload["is_measured_gpu"], False)
        self.assertAlmostEqual(payload["historical_baseline_round_ms"], 14.24)
        self.assertEqual([w["workload"] for w in payload["workloads"]], list(ROOFLINE.WORKLOAD_ORDER))
        for w in payload["workloads"]:
            pts = [row["accepted_tok_per_round"] for row in w["accepted_sweep"]]
            self.assertEqual(pts[0], 1.0)
            self.assertEqual(pts[-1], 3.5)

        proc_tbl = subprocess.run(
            [sys.executable, script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_tbl.returncode, 0, msg=proc_tbl.stderr)
        self.assertIn("ANALYTICAL_ROOFLINE_MODEL_NOT_MEASURED_GPU", proc_tbl.stdout)
        self.assertIn("624 GB/s", proc_tbl.stdout)
        self.assertIn("64 MiB", proc_tbl.stdout)
        self.assertIn("15872 MiB", proc_tbl.stdout)
        for wl in ROOFLINE.WORKLOAD_ORDER:
            self.assertIn(wl, proc_tbl.stdout)


class TestGenerateRuntimeWiringAndStaticAudit(unittest.TestCase):
    def test_static_audit_zero_violations_and_balanced_pp(self) -> None:
        for path in (GENERATE_CPP, GENERATE_ENV_HPP, GENERATE_ADAPT_HPP):
            self.assertTrue(path.is_file(), f"Missing {path}")
            raw = path.read_text(encoding="utf-8", errors="replace")
            raw_lines = raw.splitlines()
            cleaned = AUDIT._strip_strings_preserve_lines(AUDIT._strip_comments_preserve_lines(raw))

            v_static = AUDIT.check_static_const_getenv(cleaned, raw_lines, str(path))
            v_atoi = AUDIT.check_raw_atoi_getenv(cleaned, raw_lines, str(path))
            v_pp = AUDIT.check_balanced_if_endif(cleaned, raw_lines, str(path))

            self.assertEqual(v_static, [], f"static const getenv violations in {path}: {v_static}")
            self.assertEqual(v_atoi, [], f"raw atoi(getenv) violations in {path}: {v_atoi}")
            self.assertEqual(v_pp, [], f"unbalanced #if/#endif in {path}: {v_pp}")

    def test_wave1_and_wave2_toggles_wired_with_atomic_and_strtol(self) -> None:
        env_src = GENERATE_ENV_HPP.read_text(encoding="utf-8")
        self.assertIn("std::atomic<int>", env_src)
        self.assertIn("std::strtol", env_src)
        self.assertIn("format_decode200_startup_line", env_src)
        self.assertIn("format_decode200_summary_line", env_src)
        for toggle in REQUIRED_WAVE12_TOGGLES:
            self.assertIn(toggle, env_src, f"Missing toggle {toggle} in generate_env_config.hpp")

        adapt_src = GENERATE_ADAPT_HPP.read_text(encoding="utf-8")
        self.assertIn("AdaptiveSpecBridge", adapt_src)
        self.assertIn("effective_adapt_interval", adapt_src)
        self.assertIn("SpecDepthCostController", adapt_src)

        gen_src = GENERATE_CPP.read_text(encoding="utf-8")
        self.assertIn("snapshot_decode200", gen_src)
        self.assertIn("format_decode200_startup_line", gen_src)
        self.assertIn("format_decode200_summary_line", gen_src)
        self.assertIn("AdaptiveSpecBridge", gen_src)

    def test_cpp_atomic_env_parsing_and_adapt_bridge_behavior(self) -> None:
        gxx = shutil.which("g++")
        if gxx is None:
            self.skipTest("g++ not available in environment")

        harness = r"""
#include "generate_env_config.hpp"
#include "generate_adapt.hpp"

#include <cassert>
#include <cstdlib>
#include <iostream>
#include <string>

static void set_e(const char* k, const char* v) {
    if (v == nullptr) unsetenv(k);
    else setenv(k, v, 1);
}

int main() {
    namespace ec = strata::program::env_cfg;
    namespace ad = strata::program::adapt;

    ec::reset_decode200_overrides();
    set_e("STRATA_GFX11_DEFAULTS", nullptr);
    set_e("STRATA_GFX11_HC_SUPERFUSE", nullptr);
    set_e("STRATA_GFX11_MMVQ_SUPERFUSE", nullptr);
    set_e("STRATA_SPEC_ADAPTIVE_COST", nullptr);

    // 1. Default ON on gfx1101
    auto snap1 = ec::snapshot_decode200("gfx1101");
    assert(snap1.is_gfx1101);
    assert(snap1.active_wave1_lanes == 9);
    assert(snap1.active_wave2_lanes == 5);
    assert(snap1.lane_mask == 0x3fffu);

    // 2. Dynamic runtime env flip (proves no static const getenv caching)
    set_e("STRATA_GFX11_HC_SUPERFUSE", "0");
    auto snap2 = ec::snapshot_decode200("gfx1101");
    assert(!snap2.hc_superfuse);
    assert(snap2.active_wave1_lanes == 8);

    set_e("STRATA_GFX11_HC_SUPERFUSE", "1");
    auto snap3 = ec::snapshot_decode200("gfx1101");
    assert(snap3.hc_superfuse);
    assert(snap3.active_wave1_lanes == 9);

    // 3. Atomic override takes precedence over env
    ec::set_gfx11_hc_superfuse_override(0);
    assert(!ec::gfx11_hc_superfuse_on(true));
    ec::reset_decode200_overrides();
    assert(ec::gfx11_hc_superfuse_on(true));

    // 4. Master STRATA_GFX11_DEFAULTS=0 disables unset lanes
    set_e("STRATA_GFX11_HC_SUPERFUSE", nullptr);
    set_e("STRATA_GFX11_DEFAULTS", "0");
    auto snap4 = ec::snapshot_decode200("gfx1101");
    assert(!snap4.hc_superfuse);
    assert(!snap4.launch_collapse);
    set_e("STRATA_GFX11_DEFAULTS", nullptr);

    // 5. Startup & summary telemetry line formatting
    const std::string start_line = ec::format_decode200_startup_line("gfx1101", snap1);
    assert(start_line.find("strata decode200: arch=gfx1101") != std::string::npos);
    assert(start_line.find("w1=9/9") != std::string::npos);
    const std::string sum_line = ec::format_decode200_summary_line(snap1, 10, 22, 142.4, 2.20, 3, 1);
    assert(sum_line.find("accepted_tok/round=2.200") != std::string::npos);
    assert(sum_line.find("spec_adapt=on") != std::string::npos);

    // 6. AdaptiveSpecBridge + adapt interval scaling
    ad::AdaptiveSpecBridge bridge;
    bridge.configure(4, 8.0, 1.6);
    for (int i = 0; i < 6; ++i) {
        int k = bridge.observe_and_select(3, 2, 10.5, 0.85, -1.0);
        assert(k >= 1 && k <= 4);
    }
    assert(bridge.rounds() == 6);
    assert(bridge.committed_tokens() == 18);
    assert(bridge.effective_accepted_per_round() > 2.99);
    assert(ad::effective_adapt_interval(12, 3.0) == 4);
    assert(ad::effective_adapt_interval(12, 1.0) == 12);

    std::cout << "CPP_HARNESS_PASS\n";
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            src_path = Path(tmp) / "test_harness.cpp"
            bin_path = Path(tmp) / "test_harness"
            src_path.write_text(harness, encoding="utf-8")
            comp = subprocess.run(
                [
                    gxx,
                    "-std=c++20",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-I",
                    str(REPO_ROOT / "engine" / "include"),
                    "-I",
                    str(REPO_ROOT / "engine" / "src" / "program"),
                    str(src_path),
                    "-o",
                    str(bin_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(comp.returncode, 0, msg=f"Compile failed:\n{comp.stderr}")
            run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, msg=f"Run failed:\n{run.stderr}")
            self.assertIn("CPP_HARNESS_PASS", run.stdout)


if __name__ == "__main__":
    unittest.main()
