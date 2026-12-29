#!/usr/bin/env python3
"""Unit test suite for PM-BAPP (PLE-MoE Joint Bus-Aware Prefetch Pipeline)."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import ple_moe_bus_coprefetch as sim  # noqa: E402


class TestPMBAPP(unittest.TestCase):
    """Verify PM-BAPP bus stall reduction, invariants, arbiter slack gating, and CLI JSON schema."""

    def test_pm_bapp_strictly_reduces_bus_stall_across_all_contexts(self) -> None:
        """PM-BAPP strictly reduces total PCIe bus stall vs Sync and Uncoordinated Async."""
        for ctx_k in sim.SUPPORTED_CONTEXTS:
            with self.subTest(ctx_k=ctx_k):
                sync_res = sim.simulate_mode("sync", ctx_k=ctx_k)
                async_res = sim.simulate_mode("uncoordinated_async", ctx_k=ctx_k)
                pm_res = sim.simulate_mode("pm_bapp", ctx_k=ctx_k)

                self.assertLess(
                    pm_res.total_pcie_bus_stall_ms,
                    sync_res.total_pcie_bus_stall_ms,
                    f"PM-BAPP must beat sync at {ctx_k}K",
                )
                self.assertLess(
                    pm_res.total_pcie_bus_stall_ms,
                    async_res.total_pcie_bus_stall_ms,
                    f"PM-BAPP must beat uncoordinated_async at {ctx_k}K",
                )
                self.assertGreater(
                    pm_res.tokens_per_sec,
                    sync_res.tokens_per_sec,
                    f"PM-BAPP must achieve higher tok/s than sync at {ctx_k}K",
                )
                self.assertGreater(
                    pm_res.tokens_per_sec,
                    async_res.tokens_per_sec,
                    f"PM-BAPP must achieve higher tok/s than uncoordinated_async at {ctx_k}K",
                )

    def test_layer_0_2_zero_cold_misses_and_zero_ple_deadline_misses(self) -> None:
        """PM-BAPP enforces Layer 0-2 cold MoE misses == 0 and PLE deadline misses == 0."""
        for ctx_k in sim.SUPPORTED_CONTEXTS:
            with self.subTest(ctx_k=ctx_k):
                pm_res = sim.simulate_mode("pm_bapp", ctx_k=ctx_k)
                self.assertEqual(pm_res.layer_0_2_cold_moe_misses, 0)
                self.assertEqual(pm_res.ple_deadline_misses, 0)
                self.assertEqual(pm_res.ple_stall_ms, 0.0)
                self.assertTrue(pm_res.dlc_mall_bypass_enabled)

    def test_hard_invariants_enforced_for_all_modes_and_contexts(self) -> None:
        """Enforce sdmaInflight <= 2, VRAM <= 15,872 MiB, zero_ssd_ok, free_ram >= 6.50 GiB."""
        # Cap update 14,848 -> 15,872 MiB from commit 2a76d38 and docs/NEXT_ACTION.md
        # (VRAM_WDDM_CAP_MIB = 15872.0, 15.50 GiB headless ROCm 10.2 cap).
        for ctx_k in sim.SUPPORTED_CONTEXTS:
            for mode in sim.MODES:
                with self.subTest(ctx_k=ctx_k, mode=mode):
                    res = sim.simulate_mode(mode, ctx_k=ctx_k)
                    self.assertLessEqual(res.max_observed_sdma_inflight, 2)
                    self.assertTrue(res.sdma_invariant_ok)
                    self.assertLessEqual(res.vram_used_mib, 15872.0)
                    self.assertTrue(res.vram_ok)
                    self.assertGreaterEqual(res.free_ram_gib, 6.50)
                    self.assertTrue(res.free_ram_ok)
                    self.assertTrue(res.zero_ssd_ok)
                    self.assertTrue(res.all_invariants_ok)

    def test_uncoordinated_async_exhibits_hol_ple_contention(self) -> None:
        """Uncoordinated async suffers PLE deadline misses due to 2-slot SDMA HoL blocking."""
        for ctx_k in sim.SUPPORTED_CONTEXTS:
            with self.subTest(ctx_k=ctx_k):
                async_res = sim.simulate_mode("uncoordinated_async", ctx_k=ctx_k)
                self.assertGreater(async_res.ple_deadline_misses, 0)
                self.assertGreater(async_res.ple_stall_ms, 0.0)
                self.assertFalse(async_res.dlc_mall_bypass_enabled)

    def test_nonuniform_allocation_pins_layers_0_to_2_at_100_percent(self) -> None:
        """Nonuniform allocation pins all 128 experts in Layers 0-2 under the WDDM VRAM cap."""
        for ctx_k in sim.SUPPORTED_CONTEXTS:
            with self.subTest(ctx_k=ctx_k):
                profile = sim.CONTEXT_PROFILES[ctx_k]
                budget = sim.compute_layer_pin_allocation(profile, nonuniform_l0_2_pin=True)
                self.assertEqual(budget.pinned_experts_per_layer[0], sim.NUM_EXPERTS_PER_LAYER)
                self.assertEqual(budget.pinned_experts_per_layer[1], sim.NUM_EXPERTS_PER_LAYER)
                self.assertEqual(budget.pinned_experts_per_layer[2], sim.NUM_EXPERTS_PER_LAYER)
                self.assertLessEqual(budget.vram_used_mib, sim.VRAM_WDDM_CAP_MIB)
                self.assertTrue(budget.zero_ssd_ok)

    def test_dynamic_admission_defers_moe_when_ple_slack_below_0_08_ms(self) -> None:
        """Arbiter defers Slot 1 cold MoE prefetch when PLE deadline slack < 0.08 ms."""
        arbiter = sim.PriorityTwoSlotSDMAArbiter(slack_threshold_ms=0.08)
        ple_done = arbiter.submit_critical_ple(issue_time_ms=1.0, size_mib=sim.PLE_ROW_SIZE_MIB)
        # Tight PLE deadline slack (< 0.08 ms) triggers deferral until Slot 0 clears.
        moe_done = arbiter.submit_opportunistic_moe(
            issue_time_ms=1.0,
            size_mib=sim.EXPERT_SIZE_MIB,
            next_ple_deadline_ms=ple_done + 0.05,
        )
        self.assertEqual(arbiter.deferred_moe_count, 1)
        self.assertGreater(moe_done, ple_done)
        self.assertLessEqual(arbiter.max_observed_inflight, 2)

    def test_cli_json_output_schema_all_and_single_ctx(self) -> None:
        """CLI --ctx 32|256|512|all --json returns exit code 0 and valid schema."""
        script_path = TOOLS_DIR / "ple_moe_bus_coprefetch.py"

        for ctx_arg, expected_keys in (
            ("32", ["32K"]),
            ("256", ["256K"]),
            ("512", ["512K"]),
            ("all", ["32K", "256K", "512K"]),
        ):
            with self.subTest(ctx_arg=ctx_arg):
                proc = subprocess.run(
                    [sys.executable, str(script_path), "--ctx", ctx_arg, "--json"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                payload = json.loads(proc.stdout)

                for key in ("pipeline", "hardware", "model", "contexts", "all_checks_passed"):
                    self.assertIn(key, payload)
                self.assertEqual(payload["pipeline"], "PM-BAPP")
                self.assertTrue(payload["all_checks_passed"])
                self.assertEqual(sorted(payload["contexts"].keys()), sorted(expected_keys))

                for ctx_key in expected_keys:
                    entry = payload["contexts"][ctx_key]
                    self.assertTrue(entry["passed"])
                    self.assertIn("modes", entry)
                    self.assertIn("comparison", entry)
                    self.assertTrue(entry["comparison"]["pm_bapp_strictly_lower_bus_stall"])

                    pm = entry["modes"]["pm_bapp"]
                    self.assertEqual(pm["layer_0_2_cold_moe_misses"], 0)
                    self.assertEqual(pm["ple_deadline_misses"], 0)
                    self.assertLessEqual(pm["max_observed_sdma_inflight"], 2)
                    self.assertLessEqual(pm["vram_used_mib"], 15872.0)
                    self.assertGreaterEqual(pm["free_ram_gib"], 6.50)
                    self.assertTrue(pm["zero_ssd_ok"])


if __name__ == "__main__":
    unittest.main()
