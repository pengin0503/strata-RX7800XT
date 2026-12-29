#!/usr/bin/env python3
"""PR #19 Lane 09 (AGY Neon Benchmark, Telemetry & Quality Gate Suite) Test Suite.

Target repo path: tools/test_pr19_lane09_agy_suite.py
Python 3.11+ stdlib-only.

Verifies all Lane 09 owned components:
  1. tools/agy_kld_gate_ledger.py
  2. tools/AGY-BENCH-PR12-PR18-WIN11.ps1
  3. tools/rlhf/ja_quality_scorer.py
  4. tools/rlhf/rlhf_session_auto_tuner.py
"""

from __future__ import annotations

import contextlib
from dataclasses import asdict
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parent
RLHF_DIR = TOOLS_DIR / "rlhf"
for _p in (str(TOOLS_DIR), str(RLHF_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import agy_kld_gate_ledger as ledger  # noqa: E402
import ja_quality_scorer as ja_scorer  # noqa: E402
import rlhf_session_auto_tuner as auto_tuner  # noqa: E402


class TestAgyKldGateLedgerPR19(unittest.TestCase):
    def setUp(self) -> None:
        self.baseline = ledger.RunRecord(
            name="01_Fixed_Baseline_OFF",
            wave=0,
            pr_tag="Baseline",
            tok_per_s=42.5,
            kld=0.010000,
            peak_vram_mib=13824.0,
            switches={"STRATA_PR18_PACK": "off"},
            env={"STRATA_HIP_GRAPH": "0"},
            pr18_pack="off",
        )
        self.gold_cand = ledger.RunRecord(
            name="03_PR18_Pack_Gold",
            wave=2,
            pr_tag="PR #18 (Wave O Gold)",
            tok_per_s=52.4,
            kld=0.010850,
            peak_vram_mib=14380.0,
            switches={"STRATA_PR18_PACK": "gold"},
            env={"STRATA_HIP_GRAPH": "0"},
            pr18_pack="gold",
        )
        self.silver_cand = ledger.RunRecord(
            name="04_PR18_Pack_Silver",
            wave=3,
            pr_tag="PR #18 (Wave O Silver)",
            tok_per_s=55.8,
            kld=0.013200,
            peak_vram_mib=14560.0,
            switches={"STRATA_PR18_PACK": "silver"},
            env={"STRATA_HIP_GRAPH": "0"},
            pr18_pack="silver",
        )

    def test_fixed_baseline_kld_boundaries(self) -> None:
        self.assertEqual(ledger.classify_kld_tier(0.0), ledger.TIER_GOLD)
        self.assertEqual(ledger.classify_kld_tier(0.001), ledger.TIER_GOLD)
        self.assertEqual(ledger.classify_kld_tier(0.001001), ledger.TIER_SILVER)
        self.assertEqual(ledger.classify_kld_tier(0.005), ledger.TIER_SILVER)
        self.assertEqual(ledger.classify_kld_tier(0.005001), ledger.TIER_REJECT)

    def test_hardware_safety_invariants(self) -> None:
        ok, violations = ledger.validate_hardware_safety(15872.0, env={"STRATA_HIP_GRAPH": "0"})
        self.assertTrue(ok)
        self.assertEqual(violations, [])

        # Exceeding 15872 MiB VRAM cap
        ok_vram, v_vram = ledger.validate_hardware_safety(15873.0, env={"STRATA_HIP_GRAPH": "0"})
        self.assertFalse(ok_vram)
        self.assertTrue(any("15872" in msg for msg in v_vram))

        # Forbidden GPU_MAX_HW_QUEUES
        ok_q, v_q = ledger.validate_hardware_safety(14000.0, env={"GPU_MAX_HW_QUEUES": "1"})
        self.assertFalse(ok_q)
        self.assertTrue(any("GPU_MAX_HW_QUEUES" in msg for msg in v_q))

        # Forbidden STRATA_HIP_GRAPH=1
        ok_hg, v_hg = ledger.validate_hardware_safety(14000.0, env={"STRATA_HIP_GRAPH": "1"})
        self.assertFalse(ok_hg)
        self.assertTrue(any("STRATA_HIP_GRAPH" in msg for msg in v_hg))

        # Blocked IQ2 quantization
        ok_iq2, v_iq2 = ledger.validate_hardware_safety(
            14000.0,
            env={"STRATA_HIP_GRAPH": "0"},
            switches={"STRATA_MIXED_COLD_QUANT": "IQ2_XXS"},
        )
        self.assertFalse(ok_iq2)
        self.assertTrue(any("IQ2_BLOCKED" in msg for msg in v_iq2))

    def test_pr19_ctest_parser_and_lane_aggregation(self) -> None:
        sample_ctest = "\n".join(
            [
                "      Start  1: test_pr19_lane01_core",
                " 1/10 Test  #1: test_pr19_lane01_core ............   Passed    0.05 sec",
                " 2/10 Test  #2: test_pr19_lane02_hip .............   Passed    0.10 sec",
                " 3/10 Test  #3: test_pr19_lane03_kv ..............***Failed    0.20 sec",
                " 9/10 Test  #9: test_pr19_lane09_agy_suite .......   Passed    0.15 sec",
            ]
        )
        parsed = ledger.parse_ctest_output(sample_ctest)
        self.assertFalse(parsed["ok"])
        self.assertEqual(parsed["total"], 4)
        self.assertEqual(parsed["passed"], 3)
        self.assertEqual(parsed["failed"], 1)
        self.assertTrue(parsed["lanes"]["lane01"])
        self.assertTrue(parsed["lanes"]["lane02"])
        self.assertFalse(parsed["lanes"]["lane03"])
        self.assertTrue(parsed["lanes"]["lane09"])

    def test_pr19_audit_flat_agy_summary_and_cli_json_only(self) -> None:
        base_ev, cand_evals = ledger.evaluate_against_fixed_baseline(
            self.baseline, [self.gold_cand, self.silver_cand]
        )
        ctest_pass = {
            "exit_code": 0,
            "ok": True,
            "total": 10,
            "passed": 10,
            "failed": 0,
            "lanes": {f"lane{i:02d}": True for i in range(1, 11)},
            "build_dir": "engine/build/hip-win11-gfx1101-zen5",
        }
        summary = ledger.build_agy_summary(
            base_ev, cand_evals, ctest_results=ctest_pass, preset="PR19_Audit"
        )
        for key in (
            "ok",
            "gpu_max_hw_queues_unset",
            "hip_graphs_off",
            "vram_safe_cap_mib",
            "pr19_lanes_verified",
            "ctest_ok",
        ):
            self.assertIn(key, summary)
        self.assertTrue(summary["ok"])
        self.assertTrue(summary["gpu_max_hw_queues_unset"])
        self.assertTrue(summary["hip_graphs_off"])
        self.assertEqual(summary["vram_safe_cap_mib"], 15872)
        self.assertEqual(len(summary["pr19_lanes_verified"]), 10)
        self.assertTrue(all(summary["pr19_lanes_verified"].values()))

        # CLI --json-only single-line contract & --strict exit code 2 on failed CTest
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            b_path = tmp / "base.json"
            c_path = tmp / "cands.json"
            ct_fail_path = tmp / "ctest_fail.json"
            s_path = tmp / "agy_summary.json"
            b_path.write_text(json.dumps(asdict(self.baseline)), encoding="utf-8")
            c_path.write_text(json.dumps([asdict(self.gold_cand)]), encoding="utf-8")
            ct_fail_path.write_text(
                json.dumps(
                    {
                        "exit_code": 1,
                        "ok": False,
                        "total": 10,
                        "passed": 9,
                        "failed": 1,
                        "lanes": {f"lane{i:02d}": (i != 7) for i in range(1, 11)},
                    }
                ),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = ledger.main(
                    [
                        "--baseline",
                        str(b_path),
                        "--candidates",
                        str(c_path),
                        "--ctest-json",
                        str(ct_fail_path),
                        "--preset",
                        "PR19_Audit",
                        "--out-agy-summary",
                        str(s_path),
                        "--json-only",
                        "--strict",
                    ]
                )
            lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
            self.assertEqual(rc, 2)
            self.assertEqual(len(lines), 1)
            out_json = json.loads(lines[0])
            self.assertFalse(out_json["ok"])
            self.assertIn("PR19_LANE_FAILED:lane07", out_json["failed_checks"])
            self.assertEqual(out_json["vram_safe_cap_mib"], 15872)


class TestPowerShellRunnerContract(unittest.TestCase):
    def setUp(self) -> None:
        self.ps1_path = TOOLS_DIR / "AGY-BENCH-PR12-PR18-WIN11.ps1"
        self.ps1_text = self.ps1_path.read_text(encoding="utf-8")

    def test_presets_and_backward_compatibility(self) -> None:
        m = re.search(r"\[ValidateSet\(([^)]+)\)\]", self.ps1_text)
        self.assertIsNotNone(m, "Missing ValidateSet for -Preset")
        assert m is not None
        validate_body = m.group(1)
        for preset in ("'Quick'", "'Qwen4_27B_Dense'", "'Full'", "'PR19_Audit'"):
            self.assertIn(preset, validate_body)

    def test_required_switches_and_hardware_invariants(self) -> None:
        for token in (
            "[switch]$JsonOnly",
            "[switch]$PreflightOnly",
            "[switch]$RunCTest",
            "[switch]$Strict",
            "[switch]$DryRun",
            "Remove-Item Env:GPU_MAX_HW_QUEUES",
            "$env:STRATA_HIP_SAFE_CAP_MIB = '14848'",
            "$env:STRATA_HIP_GRAPH        = '0'",
            "$env:STRATA_SSD_KEEPALIVE    = '0'",
            "gpu_max_hw_queues_unset",
            "hip_graphs_off",
            "vram_safe_cap_mib",
            "pr19_lanes_verified",
            "--ctest-json",
        ):
            self.assertIn(token, self.ps1_text, f"Missing required token in PS1: {token}")

    def test_balanced_braces(self) -> None:
        # Strip PowerShell comments/strings loosely and verify brace balance
        opens = self.ps1_text.count("{")
        closes = self.ps1_text.count("}")
        self.assertEqual(opens, closes, f"Unbalanced braces in PS1: {{={opens}, }}={closes}")


class TestJapaneseQualityScorer(unittest.TestCase):
    def test_self_test_passes(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = ja_scorer.main(["--self-test"])
        self.assertEqual(rc, 0, buf.getvalue())

    def test_empty_and_edge_case_resilience(self) -> None:
        for bad_input in ("", "   \n\t  ", None, "\u200b\ufeff", "。。。！？"):
            res = ja_scorer.score_japanese_response(bad_input)
            self.assertEqual(res["ja_score"], 0.0)
            self.assertEqual(res["grade"], "D")
            self.assertIsInstance(res["badges"], list)
            self.assertTrue(len(res["badges"]) >= 1)

        # Very large text should complete quickly without regex blowup
        huge_ja = ("GPUのメモリ帯域を最適化する設定を確認します。推論速度は安定しています。\n" * 600)
        res_huge = ja_scorer.score_japanese_response(huge_ja)
        self.assertIn("ja_score", res_huge)

    def test_zh_leak_detection_and_japanese_botsu_compound_whitelist(self) -> None:
        # Valid Japanese with 没頭 and 日没 must NOT trigger ZH leak
        valid_jp = (
            "開発に没頭して日没までベンチマークを実行しました。\n"
            "VRAM上限は14848MiB以内に収まっており、推論速度も安定しています。"
        )
        res_valid = ja_scorer.score_japanese_response(valid_jp)
        self.assertFalse(res_valid["diagnostics"]["script_balance"]["zh_leak_detected"])
        self.assertGreaterEqual(res_valid["ja_score"], 0.85)

        # Chinese discourse phrase leak even without SC chars
        zh_phrase = (
            "您好、設定方法をご案内します。但是、HIP Graphsは無効化してください。\n"
            "因此、安定した推論が可能です。例如、Q4_K_M形式を選んでください。"
        )
        res_zh = ja_scorer.score_japanese_response(zh_phrase)
        self.assertTrue(res_zh["diagnostics"]["script_balance"]["zh_leak_detected"])
        self.assertGreaterEqual(res_zh["diagnostics"]["script_balance"]["zh_phrase_count"], 4)
        self.assertGreater(res_valid["ja_score"], res_zh["ja_score"])

    def test_cli_json_only_single_line(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = ja_scorer.main(["--score-text", "自然な日本語のテスト回答です。", "--json-only"])
        lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
        self.assertEqual(rc, 0)
        self.assertEqual(len(lines), 1)
        parsed = json.loads(lines[0])
        self.assertIn("ja_score", parsed)


class TestRlhfSessionAutoTuner(unittest.TestCase):
    def test_self_test_passes(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = auto_tuner.main(["--self-test"])
        self.assertEqual(rc, 0, buf.getvalue())

    def test_fixed_baseline_kld_promotion_guard_and_iq2_block(self) -> None:
        fb = auto_tuner.FixedBaseline("fixed-base-v0", "Qwen4-35B-A3B", "2026-12-06T00:00:00Z")
        tracker = auto_tuner.FixedBaselineKldTracker(fb, require_gold=True)

        # Gold accepted
        r1 = tracker.record_checkpoint("ckpt-gold", kld_vs_fixed_baseline=0.0009, declared_baseline_id="fixed-base-v0")
        self.assertEqual(r1.tier, "Gold")
        self.assertTrue(r1.accepted)
        self.assertEqual(tracker.active_checkpoint_id, "ckpt-gold")

        # Silver blocked when require_gold=True
        r2 = tracker.record_checkpoint("ckpt-silver", kld_vs_fixed_baseline=0.0030, declared_baseline_id="fixed-base-v0")
        self.assertEqual(r2.tier, "Silver")
        self.assertFalse(r2.accepted)
        self.assertEqual(r2.promotion_blocked_reason, "REQUIRE_GOLD_ONLY")
        self.assertEqual(tracker.active_checkpoint_id, "ckpt-gold")

        # IQ2 unconditionally blocked even at 0.0001 KLD
        r3 = tracker.record_checkpoint(
            "ckpt-iq2",
            kld_vs_fixed_baseline=0.0001,
            declared_baseline_id="fixed-base-v0",
            quant_format="IQ2_S",
        )
        self.assertEqual(r3.tier, "Reject")
        self.assertFalse(r3.accepted)
        self.assertEqual(r3.promotion_blocked_reason, "IQ2_BLOCKED")
        self.assertEqual(tracker.active_checkpoint_id, "ckpt-gold")

        # Baseline rebase raises ValueError
        with self.assertRaises(ValueError):
            tracker.record_checkpoint("ckpt-rebase", kld_vs_fixed_baseline=0.0001, declared_baseline_id="ckpt-gold")

    def test_deterministic_json_output_and_strict_exit(self) -> None:
        fb = auto_tuner.FixedBaseline("fixed-base-v0", "Qwen4-35B-A3B", "2026-12-06T00:00:00Z")
        tracker = auto_tuner.FixedBaselineKldTracker(fb)
        tracker.record_checkpoint("ckpt-1", kld_vs_fixed_baseline=0.0005, declared_baseline_id="fixed-base-v0")
        pairs = [
            auto_tuner.PreferencePair("テスト", "簡潔な回答です。", "簡潔な別の回答です。", "A"),
        ]
        d1 = auto_tuner.analyze_session(pairs, session_id="det-01", tracker=tracker, generated_at="2026-12-06T08:00:00Z")
        d2 = auto_tuner.analyze_session(pairs, session_id="det-01", tracker=tracker, generated_at="2026-12-06T08:00:00Z")
        j1 = auto_tuner.render_session_json(d1, compact=True)
        j2 = auto_tuner.render_session_json(d2, compact=True)
        self.assertEqual(j1, j2)
        self.assertNotIn("\n", j1)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sess_path = tmp / "session.json"
            out_json = tmp / "out.json"
            sess_path.write_text(
                json.dumps(
                    {
                        "session_id": "strict-check",
                        "pairs": [{"prompt": "p", "responseA": "a", "responseB": "b", "vote": "A"}],
                        "baseline": {"baseline_id": "base-v0", "model_name": "Qwen4-35B-A3B"},
                        "checkpoints": [
                            {"checkpoint_id": "bad-kld", "kld": 0.009, "baseline_id": "base-v0"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = auto_tuner.main(
                    ["--pairs-json", str(sess_path), "--out-json", str(out_json), "--json-only", "--strict"]
                )
            lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
            self.assertEqual(rc, 2)
            self.assertEqual(len(lines), 1)
            self.assertTrue(out_json.exists())
            parsed = json.loads(lines[0])
            self.assertFalse(parsed["ok"])
            self.assertEqual(parsed["promotion_guard"]["promotion_status"], "REJECTED")


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
