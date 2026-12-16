#!/usr/bin/env python3
"""Unit tests for R22 Lane 10 Cumulative Elimination Ledger & Roofline Auditor."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import r22_cumulative_elimination_ledger as ledger


class TestR22CumulativeEliminationLedger(unittest.TestCase):
    def test_exact_30_lanes_and_integrity(self) -> None:
        self.assertEqual(len(ledger.ALL_30_LANES), 30)
        r20 = [l for l in ledger.ALL_30_LANES if l.wave == "R20"]
        r21 = [l for l in ledger.ALL_30_LANES if l.wave == "R21"]
        r22 = [l for l in ledger.ALL_30_LANES if l.wave == "R22"]
        self.assertEqual(len(r20), 10)
        self.assertEqual(len(r21), 10)
        self.assertEqual(len(r22), 10)
        self.assertEqual(ledger.validate_ledger_integrity(ledger.ALL_30_LANES), [])

    def test_reuses_earlier_ledger_without_changing_r22_notes(self) -> None:
        import r21_cumulative_elimination_ledger as earlier

        self.assertIs(ledger.audit_directory, earlier.audit_directory)
        self.assertIs(ledger.compute_roofline_snapshot, earlier.compute_roofline_snapshot)
        self.assertIs(ledger.REGIME_BASELINES, earlier.REGIME_BASELINES)
        self.assertEqual(len(ledger.R20_R21_LANES), 20)
        self.assertTrue(all(a is b for a, b in zip(
            ledger.R20_R21_LANES[:-1], earlier.ALL_20_LANES[:-1])))
        self.assertNotEqual(ledger.R20_R21_LANES[-1].notes, earlier.ALL_20_LANES[-1].notes)

    def test_r21_verified_anchors_unchanged(self) -> None:
        # T1 anchors
        t1 = ledger.compute_regime_progression(ledger.Regime.T1)
        self.assertAlmostEqual(t1["R8_BASELINE"].dram_mb_per_tok, 2540.90, places=2)
        self.assertAlmostEqual(t1["R18_BASELINE"].dram_mb_per_tok, 2223.90, places=2)
        self.assertAlmostEqual(t1["R20_TRACK_A"].dram_mb_per_tok, 1712.16, places=2)
        self.assertAlmostEqual(t1["R20_R21_TRACK_A"].dram_mb_per_tok, 1479.81, places=2)
        self.assertEqual(t1["R20_R21_TRACK_A"].launches_per_tok, 120)
        self.assertAlmostEqual(t1["R20_R21_TRACK_AB"].dram_mb_per_tok, 1295.52, places=2)

        # T3 anchors
        t3 = ledger.compute_regime_progression(ledger.Regime.T3)
        self.assertAlmostEqual(t3["R8_BASELINE"].dram_mb_per_tok, 1153.83, places=2)
        self.assertAlmostEqual(t3["R18_BASELINE"].dram_mb_per_tok, 1034.21, places=2)
        self.assertAlmostEqual(t3["R20_R21_TRACK_A"].dram_mb_per_tok, 704.83, places=2)
        self.assertEqual(t3["R20_R21_TRACK_A"].launches_per_tok, 80)
        self.assertAlmostEqual(t3["R20_R21_TRACK_AB"].dram_mb_per_tok, 557.90, places=2)
        self.assertEqual(t3["R20_R21_TRACK_AB"].launches_per_tok, 58)

        # Prefill 8K anchors
        p8k = ledger.compute_regime_progression(ledger.Regime.PREFILL_8K)
        self.assertAlmostEqual(p8k["R8_BASELINE"].dram_mb_per_tok, 72.40, places=2)
        self.assertAlmostEqual(p8k["R20_R21_TRACK_A"].dram_mb_per_tok, 29.85, places=2)
        self.assertEqual(p8k["R20_R21_TRACK_A"].launches_per_tok, 5)

        # Decode 32K anchors
        d32k = ledger.compute_regime_progression(ledger.Regime.DECODE_32K)
        self.assertAlmostEqual(d32k["R8_BASELINE"].dram_mb_per_tok, 3211.99, places=2)
        self.assertAlmostEqual(d32k["R20_R21_TRACK_A"].dram_mb_per_tok, 2150.90, places=2)
        self.assertAlmostEqual(d32k["R20_R21_TRACK_AB"].dram_mb_per_tok, 1387.27, places=2)

    def test_non_double_counting_rejects_duplicate_claim_and_over_elimination(self) -> None:
        dup_lane = replace(
            ledger.ALL_30_LANES[0],
            lane_id="R22_DUP",
            wave="R22",
            claim_key=ledger.ALL_30_LANES[0].claim_key,
        )
        errors = ledger.validate_ledger_integrity(list(ledger.ALL_30_LANES[:-1]) + [dup_lane])
        self.assertTrue(any("Double-counted claim_key" in e for e in errors))

        over_lane = replace(
            ledger.ALL_30_LANES[20],  # R22_L01
            dram_delta_mb={
                ledger.Regime.T1: 0.0,
                ledger.Regime.T3: -9999.0,
                ledger.Regime.PREFILL_8K: 0.0,
                ledger.Regime.DECODE_32K: 0.0,
            },
        )
        mutated = list(ledger.ALL_30_LANES)
        mutated[20] = over_lane
        errors_over = ledger.validate_ledger_integrity(mutated)
        self.assertTrue(any("over-eliminated" in e for e in errors_over))

    def test_monotonic_non_increasing_bytes_and_non_negative_pools_all_regimes(self) -> None:
        for regime in ledger.Regime:
            prog = ledger.compute_regime_progression(regime)
            track_a_stages = (
                "R8_BASELINE",
                "R18_BASELINE",
                "R20_TRACK_A",
                "R20_R21_TRACK_A",
                "R20_R21_R22_TRACK_A",
            )
            for prev_k, next_k in zip(track_a_stages, track_a_stages[1:]):
                self.assertGreaterEqual(
                    prog[prev_k].dram_mb_per_tok,
                    prog[next_k].dram_mb_per_tok,
                    msg=f"{regime.value}: {prev_k} must be >= {next_k}",
                )
                self.assertLessEqual(
                    prog[prev_k].raw_roofline_tok_s,
                    prog[next_k].raw_roofline_tok_s,
                    msg=f"{regime.value}: raw Roofline must be non-decreasing",
                )
                self.assertLessEqual(
                    prog[prev_k].emp_roofline_tok_s,
                    prog[next_k].emp_roofline_tok_s,
                    msg=f"{regime.value}: emp Roofline must be non-decreasing",
                )

            self.assertGreaterEqual(
                prog["R20_R21_TRACK_A"].dram_mb_per_tok,
                prog["R20_R21_TRACK_AB"].dram_mb_per_tok,
            )
            self.assertGreaterEqual(
                prog["R20_R21_R22_TRACK_A"].dram_mb_per_tok,
                prog["R20_R21_R22_TRACK_AB"].dram_mb_per_tok,
            )
            self.assertGreaterEqual(
                prog["R20_R21_TRACK_AB"].dram_mb_per_tok,
                prog["R20_R21_R22_TRACK_AB"].dram_mb_per_tok,
            )

            for stage_name, snap in prog.items():
                self.assertGreater(snap.dram_mb_per_tok, 0.0)
                self.assertGreaterEqual(snap.launches_per_tok, 1)
                for pool, val in snap.pool_residuals_mb.items():
                    self.assertGreaterEqual(
                        val, 0.0, msg=f"{regime.value} {stage_name} pool {pool} < 0"
                    )

    def test_explicit_raw_624_and_emp_540_roofline_ceilings(self) -> None:
        self.assertEqual(ledger.RAW_GDDR6_BW_GBS, 624.0)
        self.assertEqual(ledger.EMP_GDDR6_BW_GBS, 540.0)
        self.assertEqual(ledger.COMPUTE_UNITS, 60)
        self.assertEqual(ledger.MALL_SIZE_MIB, 64.0)

        for regime in (ledger.Regime.T1, ledger.Regime.T3, ledger.Regime.DECODE_32K):
            snap = ledger.compute_regime_progression(regime)["R20_R21_R22_TRACK_A"]
            self.assertEqual(snap.bottleneck, "GDDR6_BW")
            self.assertAlmostEqual(
                snap.raw_roofline_tok_s,
                round(624000.0 / snap.dram_mb_per_tok, 2),
                places=2,
            )
            self.assertAlmostEqual(
                snap.emp_roofline_tok_s,
                round(540000.0 / snap.dram_mb_per_tok, 2),
                places=2,
            )

    def test_track_a_and_track_b_isolation_with_r22_l08(self) -> None:
        for regime in ledger.Regime:
            prog = ledger.compute_regime_progression(regime)
            self.assertEqual(prog["R20_TRACK_A"].max_delta_kld, 0.0)
            self.assertEqual(prog["R20_R21_TRACK_A"].max_delta_kld, 0.0)
            self.assertEqual(prog["R20_R21_R22_TRACK_A"].max_delta_kld, 0.0)
            self.assertGreater(prog["R20_R21_R22_TRACK_AB"].max_delta_kld, 0.0)

        # R22_L08 tiered KV compression must strictly apply only on 32K Decode
        l08 = next(l for l in ledger.ALL_30_LANES if l.lane_id == "R22_L08")
        self.assertEqual(l08.track, ledger.Track.TRACK_B)
        self.assertEqual(l08.dram_delta_mb[ledger.Regime.T1], 0.0)
        self.assertEqual(l08.dram_delta_mb[ledger.Regime.T3], 0.0)
        self.assertEqual(l08.dram_delta_mb[ledger.Regime.PREFILL_8K], 0.0)
        self.assertLess(l08.dram_delta_mb[ledger.Regime.DECODE_32K], 0.0)

        # Mutating an R22 Track A lane to non-zero KLD must fail integrity
        bad_lane = replace(ledger.ALL_30_LANES[20], max_delta_kld=0.001)
        mutated = list(ledger.ALL_30_LANES)
        mutated[20] = bad_lane
        errors = ledger.validate_ledger_integrity(mutated)
        self.assertTrue(any("violates Delta-KLD == 0.0" in e for e in errors))

    def test_r22_domain_separation_and_zero_t1_leakage(self) -> None:
        # Target Head batch reuse (R22_L01) and zero-copy rollback (R22_L06) are T3-only
        l01 = next(l for l in ledger.ALL_30_LANES if l.lane_id == "R22_L01")
        l03 = next(l for l in ledger.ALL_30_LANES if l.lane_id == "R22_L03")
        l06 = next(l for l in ledger.ALL_30_LANES if l.lane_id == "R22_L06")
        l07 = next(l for l in ledger.ALL_30_LANES if l.lane_id == "R22_L07")

        self.assertEqual(l01.dram_delta_mb[ledger.Regime.T1], 0.0)
        self.assertLess(l01.dram_delta_mb[ledger.Regime.T3], 0.0)
        self.assertEqual(l03.dram_delta_mb[ledger.Regime.T1], 0.0)
        self.assertLess(l03.dram_delta_mb[ledger.Regime.T3], 0.0)
        self.assertLess(l03.dram_delta_mb[ledger.Regime.PREFILL_8K], 0.0)
        self.assertEqual(l06.dram_delta_mb[ledger.Regime.T1], 0.0)
        self.assertLess(l06.dram_delta_mb[ledger.Regime.T3], 0.0)
        self.assertTrue(all(v == 0.0 for v in l07.dram_delta_mb.values()))

    def test_directory_invariant_auditor_clean_and_violations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "clean.hpp").write_text(
                "#pragma once\n"
                "// Invariant: zero static const std::getenv and zero bound_ctrl=false hazards\n"
                "inline int safe_fn(int x) { return x + 1; }\n",
                encoding="utf-8",
            )
            clean_report = ledger.audit_directory(root)
            self.assertTrue(clean_report.passed)

            (root / "bad_header.hpp").write_text("struct MissingPragma {};\n", encoding="utf-8")
            (root / "bad_code.hip").write_text(
                'static const char* kBad = std::getenv("STRATA_FOO");\n'
                'asm volatile("v_mov_b32_dpp v0, v1 row_shr:1 bound_ctrl:0");\n',
                encoding="utf-8",
            )
            bad_report = ledger.audit_directory(root)
            self.assertFalse(bad_report.passed)
            self.assertEqual(bad_report.missing_pragma_once_count, 1)
            self.assertEqual(bad_report.forbidden_env_count, 1)
            self.assertEqual(bad_report.unchecked_dpp_count, 1)

    def test_cli_summary_and_json_exit_zero(self) -> None:
        buf_summary = io.StringIO()
        with redirect_stdout(buf_summary):
            rc_summary = ledger.main(["--summary"])
        self.assertEqual(rc_summary, 0)
        out = buf_summary.getvalue()
        self.assertIn("R20+R21+R22 Track A", out)
        self.assertIn("624.0 GB/s", out)
        self.assertIn("540.0 GB/s", out)

        buf_json = io.StringIO()
        with redirect_stdout(buf_json):
            rc_json = ledger.main(["--json"])
        self.assertEqual(rc_json, 0)
        parsed = json.loads(buf_json.getvalue())
        self.assertTrue(parsed["integrity_passed"])
        self.assertEqual(parsed["lane_count"], 30)
        self.assertEqual(parsed["hardware"]["compute_units"], 60)
        self.assertEqual(parsed["hardware"]["mall_mib"], 64.0)


if __name__ == "__main__":
    unittest.main()
