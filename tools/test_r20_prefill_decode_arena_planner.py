#!/usr/bin/env python3
"""Unit tests for R20 Lane 05 Prefill vs Decode VRAM Arena Separation Planner."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout

sys.path.insert(0, str(Path(__file__).resolve().parent))

import r20_prefill_decode_arena_planner as planner


class TestArenaConstantsAndMath(unittest.TestCase):
    def test_exact_slab_and_kv_constants(self) -> None:
        # HC 40 layers: 338,165,760 elements -> 645.00 MiB BF16, 342.65625 MiB Q8_0
        self.assertEqual(planner.HC_BF16_BYTES, 676_331_520)
        self.assertEqual(planner.HC_Q8_0_BYTES, 359_301_120)
        self.assertAlmostEqual(planner.bytes_to_mib(planner.HC_BF16_BYTES), 645.0, places=6)
        self.assertAlmostEqual(planner.bytes_to_mib(planner.HC_Q8_0_BYTES), 342.65625, places=6)

        # GDN 30 layers: 1,010,565,120 elements -> 1927.50 MiB BF16, 1023.984375 MiB Q8_0
        self.assertEqual(planner.GDN_BF16_BYTES, 2_021_130_240)
        self.assertEqual(planner.GDN_Q8_0_BYTES, 1_073_725_440)
        self.assertAlmostEqual(planner.bytes_to_mib(planner.GDN_BF16_BYTES), 1927.5, places=6)
        self.assertAlmostEqual(planner.bytes_to_mib(planner.GDN_Q8_0_BYTES), 1023.984375, places=6)

        # INT8 KV cache exact MiB at 8K, 32K, 128K, 512K (10 QSA layers x 2 heads x 544 B/tok)
        self.assertAlmostEqual(planner.compute_int8_kv_mib(8192), 85.0, places=6)
        self.assertAlmostEqual(planner.compute_int8_kv_mib(32768), 340.0, places=6)
        self.assertAlmostEqual(planner.compute_int8_kv_mib(131072), 1360.0, places=6)
        self.assertAlmostEqual(planner.compute_int8_kv_mib(524288), 5440.0, places=6)


class TestCapEnforcementAndZeroDuplication(unittest.TestCase):
    def test_full_matrix_cap_and_zero_spill_invariants(self) -> None:
        matrix = planner.build_full_matrix()
        for prof, cap_mib in (("headless", 15872.0), ("display", 15360.0)):
            self.assertIn(prof, matrix)
            for ctx_key in ("8k", "32k", "128k", "512k"):
                mode_map = matrix[prof][ctx_key]
                for mode in planner.MODES:
                    plan = mode_map[mode]
                    # Cap enforcement & 0-SSD spill
                    self.assertLessEqual(plan.total_vram_mib, cap_mib)
                    self.assertGreaterEqual(plan.headroom_mib, 0.0)
                    self.assertEqual(plan.vram_spill_mib, 0.0)
                    self.assertEqual(plan.ssd_spill_mib, 0.0)
                    # Zero duplicate BF16 accounting
                    self.assertEqual(plan.duplicate_bf16_mib, 0.0)
                    # Scoped Prefill view bounds
                    if mode == "stock_bf16":
                        self.assertEqual(plan.prefill_scoped_view_mib, 0.0)
                    else:
                        self.assertGreaterEqual(
                            plan.prefill_scoped_view_mib,
                            planner.MIN_PREFILL_SCOPED_VIEW_MIB,
                        )
                        self.assertLessEqual(
                            plan.prefill_scoped_view_mib,
                            planner.MAX_PREFILL_SCOPED_VIEW_MIB,
                        )
                    # Accounting identity: sum of arenas == total_vram_mib
                    recomputed = (
                        plan.hc_slab_mib
                        + plan.gdn_slab_mib
                        + plan.other_trunk_mib
                        + plan.duplicate_bf16_mib
                        + plan.gdn_fp32_state_mib
                        + plan.int8_kv_mib
                        + plan.lean_sparse_indexer_mib
                        + plan.hip_runtime_scratch_mib
                        + plan.prefill_scoped_view_mib
                        + plan.expert_cache_mib
                    )
                    self.assertAlmostEqual(plan.total_vram_mib, recomputed, places=6)

    def test_exact_slot_recovery_math(self) -> None:
        matrix = planner.build_full_matrix()

        # Verify exact non-expert MiB savings vs Stock BF16
        # HC Compact Q8: 645.0 - 342.65625 - 8.0 (scoped view) = 294.34375 MiB
        # HC+GDN Compact Q8: (645.0 - 342.65625) + (1927.5 - 1023.984375) - 16.0 = 1189.859375 MiB
        for prof in ("headless", "display"):
            for ctx_key in ("8k", "32k", "128k", "512k"):
                m = matrix[prof][ctx_key]
                self.assertAlmostEqual(
                    m["hc_compact_q8"].delta_non_expert_mib_vs_stock,
                    294.34375,
                    places=6,
                )
                self.assertAlmostEqual(
                    m["hc_gdn_compact_q8"].delta_non_expert_mib_vs_stock,
                    1189.859375,
                    places=6,
                )
                # Monotonicity: HC+GDN >= HC >= Stock slots
                self.assertGreaterEqual(
                    m["hc_compact_q8"].expert_cache_slots_per_layer,
                    m["stock_bf16"].expert_cache_slots_per_layer,
                )
                self.assertGreaterEqual(
                    m["hc_gdn_compact_q8"].expert_cache_slots_per_layer,
                    m["hc_compact_q8"].expert_cache_slots_per_layer,
                )

        # At 512K (unsaturated MoE cache), verify exact recovered slots per layer
        h512 = matrix["headless"]["512k"]
        self.assertEqual(h512["stock_bf16"].expert_cache_slots_per_layer, 131)
        self.assertEqual(h512["hc_compact_q8"].expert_cache_slots_per_layer, 137)
        self.assertEqual(h512["hc_compact_q8"].recovered_slots_per_layer_vs_stock, 6)
        self.assertEqual(h512["hc_gdn_compact_q8"].expert_cache_slots_per_layer, 157)
        self.assertEqual(h512["hc_gdn_compact_q8"].recovered_slots_per_layer_vs_stock, 26)
        self.assertEqual(h512["hc_gdn_compact_q8"].recovered_total_experts_vs_stock, 1040)

        d512 = matrix["display"]["512k"]
        self.assertEqual(d512["stock_bf16"].expert_cache_slots_per_layer, 119)
        self.assertEqual(d512["hc_compact_q8"].expert_cache_slots_per_layer, 126)
        self.assertEqual(d512["hc_compact_q8"].recovered_slots_per_layer_vs_stock, 7)
        self.assertEqual(d512["hc_gdn_compact_q8"].expert_cache_slots_per_layer, 146)
        self.assertEqual(d512["hc_gdn_compact_q8"].recovered_slots_per_layer_vs_stock, 27)
        self.assertEqual(d512["hc_gdn_compact_q8"].recovered_total_experts_vs_stock, 1080)

        # At 8K & 32K under HC+GDN Compact Q8, full 256/256 MoE fits in both caps
        for prof in ("headless", "display"):
            for ctx_key in ("8k", "32k"):
                p = matrix[prof][ctx_key]["hc_gdn_compact_q8"]
                self.assertTrue(p.full_moe_resident)
                self.assertEqual(p.expert_cache_slots_per_layer, 256)

        # Verify no extra slot could fit without violating cap_mib when unsaturated
        for prof in ("headless", "display"):
            for ctx_key in ("128k", "512k"):
                for mode in planner.MODES:
                    p = matrix[prof][ctx_key][mode]
                    if not p.full_moe_resident:
                        self.assertGreater(
                            p.total_vram_mib + planner.SLOT_PER_LAYER_MIB,
                            p.cap_mib,
                        )


class TestRejectionGuardsAndCLI(unittest.TestCase):
    def test_duplicate_bf16_is_strictly_rejected(self) -> None:
        with self.assertRaises(planner.ArenaInvariantError):
            planner.plan_arena_residency(
                cap_mib=planner.HEADLESS_CAP_MIB,
                ctx_tokens=32768,
                mode="hc_compact_q8",
                allow_duplicate_bf16=True,
            )

    def test_prefill_scoped_view_bounds_enforced(self) -> None:
        # Too small (< 4 MiB)
        with self.assertRaises(planner.ArenaInvariantError):
            planner.plan_arena_residency(
                cap_mib=planner.HEADLESS_CAP_MIB,
                ctx_tokens=32768,
                mode="hc_compact_q8",
                prefill_scoped_view_mib=2.0,
            )
        # Too large (> 16 MiB)
        with self.assertRaises(planner.ArenaInvariantError):
            planner.plan_arena_residency(
                cap_mib=planner.HEADLESS_CAP_MIB,
                ctx_tokens=32768,
                mode="hc_gdn_compact_q8",
                prefill_scoped_view_mib=32.0,
            )
        # Boundary values 4.0 and 16.0 succeed
        p4 = planner.plan_arena_residency(
            cap_mib=planner.HEADLESS_CAP_MIB,
            ctx_tokens=32768,
            mode="hc_compact_q8",
            prefill_scoped_view_mib=4.0,
        )
        p16 = planner.plan_arena_residency(
            cap_mib=planner.HEADLESS_CAP_MIB,
            ctx_tokens=32768,
            mode="hc_gdn_compact_q8",
            prefill_scoped_view_mib=16.0,
        )
        self.assertEqual(p4.prefill_scoped_view_mib, 4.0)
        self.assertEqual(p16.prefill_scoped_view_mib, 16.0)

    def test_overflow_and_spill_rejection(self) -> None:
        # Tight cap that cannot even hold non-expert + 512K KV
        with self.assertRaises(planner.VramOverflowError):
            planner.plan_arena_residency(
                cap_mib=8000.0,
                ctx_tokens=524288,
                mode="stock_bf16",
            )
        # Requesting 158 slots at 512K headless under hc_gdn_compact_q8 (max 157) fails
        with self.assertRaises(planner.VramOverflowError):
            planner.plan_arena_residency(
                cap_mib=planner.HEADLESS_CAP_MIB,
                ctx_tokens=524288,
                mode="hc_gdn_compact_q8",
                requested_slots_per_layer=158,
            )
        # Requesting exact max (157) succeeds
        ok = planner.plan_arena_residency(
            cap_mib=planner.HEADLESS_CAP_MIB,
            ctx_tokens=524288,
            mode="hc_gdn_compact_q8",
            requested_slots_per_layer=157,
        )
        self.assertEqual(ok.expert_cache_slots_per_layer, 157)
        self.assertLessEqual(ok.total_vram_mib, planner.HEADLESS_CAP_MIB)

    def test_cli_summary_json_and_overflow_exit_code(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = planner.main(["--summary"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("HEADLESS CAP: 15,872 MiB", out)
        self.assertIn("DISPLAY CAP: 15,360 MiB", out)
        self.assertIn("HC+GDN Compact Q8", out)

        buf_json = io.StringIO()
        with redirect_stdout(buf_json):
            rc_json = planner.main(["--summary", "--json"])
        self.assertEqual(rc_json, 0)
        parsed = json.loads(buf_json.getvalue())
        self.assertEqual(
            parsed["headless"]["512k"]["hc_gdn_compact_q8"]["expert_cache_slots_per_layer"],
            157,
        )

        err = io.StringIO()
        with redirect_stderr(err):
            rc_fail = planner.main(
                ["--cap-profile", "display", "--ctx", "512k", "--mode", "stock_bf16", "--requested-slots", "130"]
            )
        self.assertEqual(rc_fail, 2)
        self.assertIn("overflows", err.getvalue())


if __name__ == "__main__":
    unittest.main()
