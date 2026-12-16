#!/usr/bin/env python3
"""Unit tests for R21 Lane 10 Cumulative Elimination Ledger & Roofline Auditor."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import r21_cumulative_elimination_ledger as ledger


class TestCumulativeEliminationLedger(unittest.TestCase):
    def test_audit_filters_lines_before_running_rule_patterns(self) -> None:
        with tempfile.TemporaryDirectory() as dirname:
            root = Path(dirname)
            root.joinpath("candidate.hpp").write_text(
                "#pragma once\n" + "int innocent;\n" * 2048
                + "static const int x = atoi(getenv(key));\n"
                + "// GPU_MAX_HW_QUEUES\n"
                + "int bound_ctrl = false;\n", encoding="utf-8")
            original = ledger.FORBIDDEN_ENV_PATTERNS
            from unittest.mock import Mock
            wrapped = tuple((rule, Mock(wraps=pattern)) for rule, pattern in original)
            with patch.object(ledger, "FORBIDDEN_ENV_PATTERNS", wrapped):
                report = ledger.audit_directory(root)
            self.assertEqual([(v.rule_id, v.line) for v in report.violations], [
                ("FORBIDDEN_STATIC_CONST_GETENV", 2050),
                ("FORBIDDEN_RAW_ATOI_GETENV", 2050),
                ("UNCHECKED_DPP_BOUND_CTRL_FALSE", 2052),
            ])
            self.assertLess(sum(p.search.call_count for _, p in wrapped), 20)

    def test_exact_20_lanes_and_integrity(self) -> None:
        self.assertEqual(len(ledger.ALL_20_LANES), 20)
        r20 = [l for l in ledger.ALL_20_LANES if l.wave == "R20"]
        r21 = [l for l in ledger.ALL_20_LANES if l.wave == "R21"]
        self.assertEqual(len(r20), 10)
        self.assertEqual(len(r21), 10)
        self.assertEqual(ledger.validate_ledger_integrity(ledger.ALL_20_LANES), [])

    def test_non_double_counting_rejects_duplicate_claim_and_over_elimination(self) -> None:
        dup_lane = replace(
            ledger.ALL_20_LANES[0],
            lane_id="R21_DUP",
            claim_key=ledger.ALL_20_LANES[0].claim_key,
        )
        errors = ledger.validate_ledger_integrity(list(ledger.ALL_20_LANES[:-1]) + [dup_lane])
        self.assertTrue(any("Double-counted claim_key" in e for e in errors))

        over_lane = replace(
            ledger.ALL_20_LANES[0],
            lane_id="R20_L01",
            dram_delta_mb={
                ledger.Regime.T1: -9999.0,
                ledger.Regime.T3: 0.0,
                ledger.Regime.PREFILL_8K: 0.0,
                ledger.Regime.DECODE_32K: 0.0,
            },
        )
        errors_over = ledger.validate_ledger_integrity([over_lane] + list(ledger.ALL_20_LANES[1:]))
        self.assertTrue(any("over-eliminated" in e for e in errors_over))

    def test_monotonic_gddr_reduction_t1_and_track_a_ceiling(self) -> None:
        prog = ledger.compute_regime_progression(ledger.Regime.T1)

        r8 = prog["R8_BASELINE"].dram_mb_per_tok
        r18 = prog["R18_BASELINE"].dram_mb_per_tok
        r20_a = prog["R20_TRACK_A"].dram_mb_per_tok
        r20_r21_a = prog["R20_R21_TRACK_A"].dram_mb_per_tok
        r20_r21_ab = prog["R20_R21_TRACK_AB"].dram_mb_per_tok

        self.assertAlmostEqual(r8, 2540.90, places=2)
        self.assertAlmostEqual(r18, 2223.90, places=2)
        self.assertGreater(r8, r18)
        self.assertGreater(r18, r20_a)
        self.assertGreater(r20_a, r20_r21_a)
        self.assertLess(r20_r21_a, 1650.0)
        self.assertGreater(r20_r21_a, r20_r21_ab)

        # Roofline tok/s increases monotonically across stages
        self.assertLess(
            prog["R8_BASELINE"].raw_roofline_tok_s,
            prog["R18_BASELINE"].raw_roofline_tok_s,
        )
        self.assertLess(
            prog["R18_BASELINE"].raw_roofline_tok_s,
            prog["R20_R21_TRACK_A"].raw_roofline_tok_s,
        )
        self.assertLess(
            prog["R20_R21_TRACK_A"].raw_roofline_tok_s,
            prog["R20_R21_TRACK_AB"].raw_roofline_tok_s,
        )

    def test_monotonic_reduction_all_four_regimes(self) -> None:
        for regime in ledger.Regime:
            prog = ledger.compute_regime_progression(regime)
            self.assertGreater(
                prog["R8_BASELINE"].dram_mb_per_tok,
                prog["R18_BASELINE"].dram_mb_per_tok,
                msg=f"{regime.value}: R8 must exceed R18",
            )
            self.assertGreater(
                prog["R18_BASELINE"].dram_mb_per_tok,
                prog["R20_R21_TRACK_A"].dram_mb_per_tok,
                msg=f"{regime.value}: R18 must exceed R20+R21 Track A",
            )
            self.assertGreaterEqual(
                prog["R20_R21_TRACK_A"].dram_mb_per_tok,
                prog["R20_R21_TRACK_AB"].dram_mb_per_tok,
                msg=f"{regime.value}: Track A must be >= Track A+B",
            )
            # Every residual pool must stay >= 0.0
            for stage_name, snap in prog.items():
                for pool, val in snap.pool_residuals_mb.items():
                    self.assertGreaterEqual(
                        val, 0.0, msg=f"{regime.value} {stage_name} pool {pool} < 0"
                    )

    def test_track_a_and_track_b_isolation(self) -> None:
        for regime in ledger.Regime:
            prog = ledger.compute_regime_progression(regime)
            self.assertEqual(prog["R20_TRACK_A"].max_delta_kld, 0.0)
            self.assertEqual(prog["R20_R21_TRACK_A"].max_delta_kld, 0.0)
            self.assertGreater(prog["R20_R21_TRACK_AB"].max_delta_kld, 0.0)

        # Mutating a Track A lane to have non-zero KLD must fail integrity
        bad_track_a = replace(ledger.ALL_20_LANES[0], max_delta_kld=0.001)
        errors = ledger.validate_ledger_integrity([bad_track_a] + list(ledger.ALL_20_LANES[1:]))
        self.assertTrue(any("violates Delta-KLD == 0.0" in e for e in errors))

    def test_domain_separation_launch_and_lds(self) -> None:
        hip_graph_lane = next(l for l in ledger.ALL_20_LANES if l.lane_id == "R21_L09")
        self.assertEqual(hip_graph_lane.primary_domain, ledger.ResourceDomain.LAUNCH_BOUNDARY)
        self.assertTrue(all(v == 0.0 for v in hip_graph_lane.dram_delta_mb.values()))
        self.assertLess(hip_graph_lane.launch_delta[ledger.Regime.T1], 0)

        prog_t1 = ledger.compute_regime_progression(ledger.Regime.T1)
        self.assertLess(
            prog_t1["R20_R21_TRACK_A"].launches_per_tok,
            prog_t1["R18_BASELINE"].launches_per_tok,
        )
        # LDS increases slightly for register/LDS fusion while DRAM drops
        self.assertGreater(
            prog_t1["R20_R21_TRACK_A"].lds_mb_per_tok,
            prog_t1["R18_BASELINE"].lds_mb_per_tok,
        )

    def test_directory_invariant_auditor_clean_and_violations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Clean header + clean source (comments mentioning forbidden terms must be ignored)
            (root / "clean.hpp").write_text(
                "#pragma once\n"
                "// Invariant: zero static const std::getenv and zero bound_ctrl=false hazards\n"
                "inline int safe_fn(int x) { return x + 1; }\n",
                encoding="utf-8",
            )
            (root / "clean.cpp").write_text(
                '#include "clean.hpp"\n'
                "/* Never use atoi(getenv(...)) or GPU_MAX_HW_QUEUES */\n"
                "int main() { return safe_fn(0); }\n",
                encoding="utf-8",
            )

            clean_report = ledger.audit_directory(root)
            self.assertTrue(clean_report.passed)
            self.assertEqual(clean_report.scanned_files, 2)
            self.assertEqual(clean_report.checked_headers, 1)
            self.assertEqual(clean_report.forbidden_env_count, 0)
            self.assertEqual(clean_report.unchecked_dpp_count, 0)
            self.assertEqual(clean_report.missing_pragma_once_count, 0)

            # Introduce all 3 violation categories
            (root / "bad_header.hpp").write_text(
                "struct MissingPragma {};\n",
                encoding="utf-8",
            )
            (root / "bad_code.hip").write_text(
                "#include <cstdlib>\n"
                'static const char* kBad = std::getenv("STRATA_FOO");\n'
                'int n = atoi(getenv("STRATA_BAR"));\n'
                'const char* q = "GPU_MAX_HW_QUEUES";\n'
                "int y = __builtin_amdgcn_mov_dpp(n, 0x111, 0xf, 0xf, false);\n"
                "// inline asm with bound_ctrl=false in code:\n"
                'asm volatile("v_mov_b32_dpp v0, v1 row_shr:1 bound_ctrl:0");\n',
                encoding="utf-8",
            )

            bad_report = ledger.audit_directory(root)
            self.assertFalse(bad_report.passed)
            self.assertEqual(bad_report.missing_pragma_once_count, 1)
            self.assertEqual(bad_report.forbidden_env_count, 3)
            self.assertEqual(bad_report.unchecked_dpp_count, 2)

            # CLI exit code 2 on failed audit
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = ledger.main(["--audit-dir", str(root)])
            self.assertEqual(rc, 2)

    def test_cli_summary_and_json_exit_zero(self) -> None:
        buf_summary = io.StringIO()
        with redirect_stdout(buf_summary):
            rc_summary = ledger.main(["--summary"])
        self.assertEqual(rc_summary, 0)
        self.assertIn("R20+R21 Track A", buf_summary.getvalue())
        self.assertIn("624.0 GB/s", buf_summary.getvalue())

        buf_json = io.StringIO()
        with redirect_stdout(buf_json):
            rc_json = ledger.main(["--json"])
        self.assertEqual(rc_json, 0)
        parsed = json.loads(buf_json.getvalue())
        self.assertTrue(parsed["integrity_passed"])
        self.assertEqual(parsed["lane_count"], 20)
        self.assertIn("T1", parsed["regimes"])
        self.assertIn("T3", parsed["regimes"])
        self.assertIn("PREFILL_8K", parsed["regimes"])
        self.assertIn("DECODE_32K", parsed["regimes"])


if __name__ == "__main__":
    unittest.main()
