#!/usr/bin/env python3
"""Unit tests for tools/ddr5_moe_prefetch_sim.py (RX 7800 XT / Qwen4-35B-A3B)."""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import ddr5_moe_prefetch_sim as sim  # noqa: E402


class TestInvariantsAndCompliance(unittest.TestCase):
    """Verify strict 0-SSD, VRAM <= 15,872 MiB, free RAM, and SDMA inflight <= 2."""

    # Cap update 14,848 -> 15,872 MiB (14.50 -> 15.50 GiB) from commit 2a76d38
    # ("Merge Wave 6 with validated KFD history"), docs/NEXT_ACTION.md and AGENTS.md:
    # STRATA_HIP_SAFE_CAP_MIB=15872 is the documented headless ROCm 10.2 cap.
    def test_vram_cap_never_exceeds_15872_mib_across_contexts_and_quants(self) -> None:
        for quant in ("IQ4_XS", "IQ3_XXS", "IQ2_S"):
            for ctx_k in (32, 256, 512):
                cfg = sim.SimulationConfig(
                    ctx_k=ctx_k,
                    model_quant=quant,
                    ple_quant="Q4",
                    kv_format="Block-GTQ 3.5b",
                    num_tokens=32,
                )
                rep = sim.simulate_prefetch(cfg)
                self.assertTrue(rep.memory.vram_ok, f"{quant}@{ctx_k}K failed vram_ok")
                self.assertLessEqual(rep.memory.total_vram_mib, 15872.0)
                self.assertGreaterEqual(rep.memory.vram_headroom_mib, 0.0)

    def test_zero_ssd_and_free_ram_compliance_at_32k_256k_512k(self) -> None:
        for ctx_k in (32, 256, 512):
            cfg = sim.SimulationConfig(
                ctx_k=ctx_k,
                model_quant="IQ4_XS",
                ple_quant="Q4",
                kv_format="Block-GTQ 3.5b",
                num_tokens=32,
            )
            rep = sim.simulate_prefetch(cfg)
            self.assertEqual(rep.memory.ssd_spill_mib, 0.0)
            self.assertTrue(rep.memory.zero_ssd_ok)
            self.assertTrue(rep.memory.ram_light_ok)
            self.assertTrue(rep.memory.ram_heavy_ok)
            self.assertGreaterEqual(rep.memory.free_ram_gib, 8.50)
            self.assertTrue(rep.feasible_light)
            self.assertTrue(rep.feasible_heavy)

    def test_zero_ssd_fails_when_free_ram_drops_below_6_5_gib(self) -> None:
        # Q8_0 PLE (20.27 GiB) + IQ4_XS cold experts (~5.5 GiB) + OS (2.45 GiB) > 25.50 GiB
        cfg = sim.SimulationConfig(
            ctx_k=512,
            model_quant="IQ4_XS",
            ple_quant="Q8_0",
            kv_format="k8v4",
            num_tokens=16,
        )
        rep = sim.simulate_prefetch(cfg)
        self.assertLess(rep.memory.free_ram_gib, 6.50)
        self.assertFalse(rep.memory.ram_light_ok)
        self.assertFalse(rep.memory.zero_ssd_ok)
        self.assertFalse(rep.feasible_light)
        self.assertGreater(len(rep.memory.violations), 0)

    def test_sdma_inflight_cap_enforced_at_most_2(self) -> None:
        for inflight in (1, 2):
            rep = sim.simulate_prefetch(
                sim.SimulationConfig(ctx_k=256, model_quant="IQ4_XS", sdma_inflight=inflight, num_tokens=32)
            )
            self.assertTrue(rep.metrics.sdma_inflight_ok)
            self.assertLessEqual(rep.metrics.max_observed_sdma_inflight, inflight)
            self.assertLessEqual(rep.metrics.max_observed_sdma_inflight, 2)

        with self.assertRaises(ValueError):
            sim.simulate_prefetch(sim.SimulationConfig(sdma_inflight=3))
        with self.assertRaises(ValueError):
            sim.simulate_prefetch(sim.SimulationConfig(sdma_inflight=0))


class TestLookaheadPrefetchAndZipfPinning(unittest.TestCase):
    """Verify lookahead strictly reduces PCIe stall and Zipf pinning behaves properly."""

    def test_lookahead_strictly_reduces_pcie_stall_vs_sync_across_contexts(self) -> None:
        for ctx_k in (32, 256, 512):
            cfg = sim.SimulationConfig(
                ctx_k=ctx_k,
                model_quant="IQ4_XS",
                ple_quant="Q4",
                kv_format="Block-GTQ 3.5b",
                router_lookahead_accuracy=0.94,
                sdma_inflight=2,
                num_tokens=64,
                seed=42,
            )
            rep = sim.simulate_prefetch(cfg)
            self.assertGreater(rep.pin_plan.cold_slots, 0)
            self.assertGreater(rep.metrics.sync_pcie_stall_ms_per_tok, 0.0)
            self.assertLess(
                rep.metrics.lookahead_pcie_stall_ms_per_tok,
                rep.metrics.sync_pcie_stall_ms_per_tok,
                f"Lookahead did not strictly reduce PCIe stall at {ctx_k}K",
            )
            self.assertGreater(rep.metrics.compute_vs_pcie_overlap_ratio, 0.0)
            self.assertLessEqual(rep.metrics.compute_vs_pcie_overlap_ratio, 1.0)
            self.assertGreater(rep.metrics.lookahead_decode_tok_s, rep.metrics.sync_decode_tok_s)
            self.assertGreater(rep.metrics.speedup_vs_sync_x, 1.0)

    def test_higher_router_accuracy_reduces_lookahead_stall(self) -> None:
        rep_low = sim.simulate_prefetch(
            sim.SimulationConfig(ctx_k=256, model_quant="IQ4_XS", router_lookahead_accuracy=0.50, num_tokens=64, seed=7)
        )
        rep_high = sim.simulate_prefetch(
            sim.SimulationConfig(ctx_k=256, model_quant="IQ4_XS", router_lookahead_accuracy=0.95, num_tokens=64, seed=7)
        )
        self.assertLess(
            rep_high.metrics.lookahead_pcie_stall_ms_per_tok,
            rep_low.metrics.lookahead_pcie_stall_ms_per_tok,
        )

    def test_nonuniform_hot_expert_pinning_prioritizes_early_layers(self) -> None:
        rep = sim.simulate_prefetch(
            sim.SimulationConfig(ctx_k=256, model_quant="IQ4_XS", num_tokens=32)
        )
        self.assertEqual(rep.pin_plan.num_layers, 40)
        self.assertEqual(rep.pin_plan.experts_per_layer, 256)
        self.assertEqual(rep.metrics.avg_active_experts_per_tok, 320.0)
        self.assertTrue(rep.pin_plan.is_nonuniform)
        early_avg = sum(rep.pin_plan.layer_slots[:3]) / 3.0
        qsa_slots = [rep.pin_plan.layer_slots[i] for i in range(40) if i % 4 == 3]
        qsa_avg = sum(qsa_slots) / len(qsa_slots)
        self.assertGreater(early_avg, qsa_avg)

    def test_sharper_zipf_skew_increases_hot_expert_hit_rate(self) -> None:
        rep_flat = sim.simulate_prefetch(
            sim.SimulationConfig(ctx_k=256, model_quant="IQ4_XS", zipf_alpha=0.20, num_tokens=64, seed=99)
        )
        rep_skew = sim.simulate_prefetch(
            sim.SimulationConfig(ctx_k=256, model_quant="IQ4_XS", zipf_alpha=1.10, num_tokens=64, seed=99)
        )
        self.assertGreater(rep_skew.metrics.empirical_hot_hit_rate, rep_flat.metrics.empirical_hot_hit_rate)


class TestCliJsonOutput(unittest.TestCase):
    """Verify CLI --json output for 32K/256K/512K sweep and single context."""

    def test_cli_json_sweep_32k_256k_512k(self) -> None:
        script = TOOLS_DIR / "ddr5_moe_prefetch_sim.py"
        proc = subprocess.run(
            [sys.executable, str(script), "--ctx", "all", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertEqual(data["model"], "Qwen4-35B-A3B")
        self.assertEqual(set(data["contexts"].keys()), {"32K", "256K", "512K"})
        for ctx_label in ("32K", "256K", "512K"):
            entry = data["contexts"][ctx_label]
            self.assertLessEqual(entry["memory"]["total_vram_mib"], 15872.0)
            self.assertTrue(entry["memory"]["zero_ssd_ok"])
            self.assertLessEqual(entry["metrics"]["max_observed_sdma_inflight"], 2)
            self.assertLess(
                entry["metrics"]["lookahead_pcie_stall_ms_per_tok"],
                entry["metrics"]["sync_pcie_stall_ms_per_tok"],
            )


if __name__ == "__main__":
    unittest.main()
