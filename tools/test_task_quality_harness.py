#!/usr/bin/env python3
"""Unit tests for tools/task_quality_harness.py."""
from __future__ import annotations

import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import task_quality_harness as tqh


class TestTaskQualityHarness(unittest.TestCase):
    def test_build_payload_reasoning_budget_inclusion(self) -> None:
        # Omitted (None) -> no reasoning_budget_tokens
        p_none = tqh.build_payload(
            model="qwen4-35b-a3b",
            prompt="hello",
            max_tokens=2048,
            thinking=True,
            stream=True,
            reasoning_budget=None,
            temperature=0.2,
            seed=7,
        )
        self.assertNotIn("reasoning_budget_tokens", p_none)
        self.assertEqual(p_none["temperature"], 0.2)
        self.assertEqual(p_none["seed"], 7)

        # Zero -> no reasoning_budget_tokens
        p_zero = tqh.build_payload(
            model="qwen4-35b-a3b",
            prompt="hello",
            max_tokens=2048,
            thinking=True,
            stream=False,
            reasoning_budget=0,
        )
        self.assertNotIn("reasoning_budget_tokens", p_zero)

        # Positive -> includes reasoning_budget_tokens
        p_pos = tqh.build_payload(
            model="qwen4-35b-a3b",
            prompt="hello",
            max_tokens=8192,
            thinking=True,
            stream=True,
            reasoning_budget=2048,
        )
        self.assertEqual(p_pos["reasoning_budget_tokens"], 2048)

    def test_compute_server_auto_cap(self) -> None:
        self.assertEqual(tqh.compute_server_auto_cap(2048, None), 1536)
        self.assertEqual(tqh.compute_server_auto_cap(2048, 0), 1536)
        self.assertEqual(tqh.compute_server_auto_cap(8192, None), 6144)
        self.assertIsNone(tqh.compute_server_auto_cap(8192, 2048))
        self.assertIsNone(tqh.compute_server_auto_cap(512, None))

    def test_aggregate_summary_truncation_medians_and_repeats(self) -> None:
        fixture_results = [
            {
                "id": "ja_01",
                "category": "ja",
                "score": 95.0,
                "pass": True,
                "hard_cnt": 0,
                "soft_cnt": 0,
                "think_tokens": 100,
                "answer_tokens": 50,
                "completion_tokens": 150,
                "think_truncated": False,
                "finish_reason": "stop",
                "answer_truncated": False,
                "ttft_s": 0.1,
                "wall_s": 1.0,
                "decode_tok_s_approx": 166.67,
            },
            {
                "id": "ja_01",
                "category": "ja",
                "score": 70.0,
                "pass": False,
                "hard_cnt": 0,
                "soft_cnt": 1,
                "think_tokens": 300,
                "answer_tokens": 90,
                "completion_tokens": 390,
                "think_truncated": True,
                "finish_reason": "length",
                "answer_truncated": True,
                "ttft_s": 0.2,
                "wall_s": 2.0,
                "decode_tok_s_approx": 216.67,
            },
            {
                "id": "code_01",
                "category": "code",
                "score": 100.0,
                "pass": True,
                "think_tokens": 200,
                "answer_tokens": 60,
                "completion_tokens": 260,
                "think_truncated": False,
                "finish_reason": "stop",
                "answer_truncated": False,
                "ttft_s": 0.1,
                "wall_s": 1.0,
                "decode_tok_s_approx": 288.89,
            },
            {
                "id": "reason_01",
                "category": "reason",
                "score": 100.0,
                "pass": True,
                "think_tokens": 400,
                "answer_tokens": 100,
                "completion_tokens": 500,
                "think_truncated": False,
                "finish_reason": "length",
                "answer_truncated": True,
                "ttft_s": 0.2,
                "wall_s": 1.0,
                "decode_tok_s_approx": 625.0,
            },
        ]

        summary = tqh.aggregate_summary(
            fixture_results,
            arm="test_arm",
            dataset_sha256="a" * 64,
            endpoint="http://127.0.0.1:8095/v1/chat/completions",
            model="qwen4-35b-a3b",
            max_tokens=2048,
            reasoning_budget=None,
            temperature=0.0,
            seed=42,
            repeats=2,
        )

        self.assertEqual(summary["bench_sha256"], "a" * 16)
        self.assertEqual(summary["conditions"]["server_auto_cap"], 1536)
        self.assertIsNone(summary["conditions"]["reasoning_budget"])
        self.assertEqual(summary["conditions"]["repeats"], 2)
        self.assertAlmostEqual(summary["answer_truncation_rate"], 0.5, places=4)
        self.assertAlmostEqual(summary["think_truncation_rate"], 0.25, places=4)
        self.assertEqual(summary["think_tokens_median"], 250.0)
        self.assertEqual(summary["answer_tokens_median"], 75.0)
        self.assertEqual(summary["total_wall_s"], 5.0)
        # total completion tokens = 150 + 390 + 260 + 500 = 1300; wall = 5.0 -> 260.0 tok/s
        self.assertEqual(summary["aggregate_output_tok_s"], 260.0)
        self.assertEqual(summary["item_pass_rates"]["ja_01"], 0.5)
        self.assertEqual(summary["item_pass_rates"]["code_01"], 1.0)


class TestOfflineTaskComparison(unittest.TestCase):
    """Synthetic report fixtures, no generated code or requests."""
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dataset = self.root / "suite.json"
        # The report pair will have the same net pass count. The comparison
        # must expose a Python regression despite a reasoning improvement.
        self.dataset_items = [{"id": "jp", "category": "ja", "prompt": "fixed A"},
                              {"id": "py", "category": "code", "prompt": "fixed B"},
                              {"id": "rs", "category": "reason", "prompt": "fixed C"}]
        self.dataset.write_text(json.dumps({"items": self.dataset_items}))
        self.sha = hashlib.sha256(self.dataset.read_bytes()).hexdigest()

    def report(self, arm):
        rows = []
        for rep in (1, 2):
            for item in self.dataset_items:
                iid = item["id"]
                passed = True
                if rep == 2:
                    passed = iid != ("rs" if arm == "base" else "py")
                rows.append({"id": iid, "category": item["category"], "repeat": rep,
                             "pass": passed, "score": 100 if passed else 0,
                             "think_tokens": 0, "answer_tokens": 5, "wall_s": 0.1})
        report = tqh.aggregate_summary(rows, arm=arm, endpoint="http://not-contacted.invalid",
                                       model=arm, dataset_sha256=self.sha, repeats=2)
        return report

    def compare(self, base, cand, *, quality_gate=False):
        a, b = self.root / "a.json", self.root / "b.json"
        a.write_text(json.dumps(base))
        b.write_text(json.dumps(cand))
        with patch.object(sys, "argv", ["task_quality_harness.py", "--dataset", str(self.dataset),
                                        "--compare-reports", str(a), str(b),
                                        *(["--require-quality-gate"] if quality_gate else [])]), \
                patch.object(tqh, "call_endpoint", side_effect=AssertionError("offline only")), \
                patch.object(tqh, "run_code_tests", side_effect=AssertionError("no code evaluation")), \
                redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            rc = tqh.main()
        return rc, out.getvalue(), err.getvalue()

    def test_offline_gate_never_trades_ja_or_python_regressions_for_other_gains(self):
        self.dataset_items[1]["tests"] = ["assert 1", "assert 1"]
        self.dataset_items[2]["expected"] = "23"
        self.dataset.write_text(json.dumps({"items": self.dataset_items}))
        self.sha = hashlib.sha256(self.dataset.read_bytes()).hexdigest()
        base = self.report("base")
        for row in base["items"]:
            row.update(finish_reason="stop", think_truncated=False, answer_truncated=False,
                       completion_usage_reported=True, completion_tokens=5)
            if row["category"] == "ja":
                row.update(hard_cnt=0)
            elif row["category"] == "code":
                row.update(passed_tests=2, total_tests=2)
            else:
                row.update(expected="23", extracted="23" if row["pass"] else "12")
        cand = json.loads(json.dumps(base))
        rc, out, err = self.compare(base, cand, quality_gate=True)
        self.assertEqual(rc, 0, err)
        self.assertTrue(json.loads(out)["quality_gate"]["pass"])
        cand["items"][0]["score"] = 90  # still a JA pass, but worse than the baseline
        cand["items"][1].update(passed_tests=1, score=50, **{"pass": False})
        cand["items"][5].update(extracted="23", score=100, **{"pass": True})  # reasoning improvement
        rc, out, err = self.compare(base, cand, quality_gate=True)
        self.assertEqual(rc, 2, err)
        gate = json.loads(out)["quality_gate"]
        self.assertEqual({x["check"] for x in gate["failures"]},
                         {"baseline_pass_regression", "ja_score_regression", "code_subtest_regression"})
        cand["items"][1].update(total_tests=1, **{"pass": True})
        cand["items"][0].update(answer_truncated=True)
        rc, out, err = self.compare(base, cand, quality_gate=True)
        self.assertEqual(rc, 2, err)
        failures = {x["check"] for x in json.loads(out)["quality_gate"]["failures"]}
        self.assertIn("candidate_incomplete_answer", failures)
        self.assertIn("candidate_invalid_task_evidence", failures)

    def test_paired_domains_use_item_outcomes_not_summaries_or_position(self):
        base, cand = self.report("base"), self.report("fit")
        cand["items"].reverse()
        cand["category_pass_counts"]["code"]["passed"] = 500
        rc, out, err = self.compare(base, cand)
        self.assertEqual(rc, 0, err)
        result = json.loads(out)
        self.assertEqual(result["domains"]["code"]["baseline_passed"], 2)
        self.assertEqual(result["domains"]["code"]["candidate_passed"], 1)
        self.assertEqual(result["domains"]["code"]["regressions"], [{"id": "py", "repeat": 2}])
        self.assertEqual(result["domains"]["reason"]["improvements"], [{"id": "rs", "repeat": 2}])
        self.assertEqual(result["domains"]["ja"]["pairs"], 2)

    def test_task_costs_follow_id_and_repeat_and_preserve_truncation(self):
        base, cand = self.report("base"), self.report("fit")
        base["items"][0].update(completion_tokens=12, ttft_s=0.04)
        cand["items"][0].update(completion_tokens=7, ttft_s=0.03, wall_s=0.07, finish_reason="length")
        cand["items"].reverse()
        rc, out, err = self.compare(base, cand)
        self.assertEqual(rc, 0, err)
        rows = json.loads(out)["tasks"]
        self.assertEqual(rows[0]["delta"]["completion_tokens"], -5)
        self.assertEqual(rows[0]["delta"]["wall_s"], -0.03)
        self.assertEqual(rows[0]["candidate"]["finish_reason"], "length")
        self.assertIsNone(rows[1]["delta"]["completion_tokens"])
        self.assertIsNone(rows[1]["delta"]["ttft_s"])

    def test_missing_usage_is_not_zero_token_savings(self):
        base, cand = self.report("base"), self.report("fit")
        base["items"][0].update(completion_tokens=12)
        cand["items"][0].update(completion_usage_reported=False, completion_tokens=0)
        rc, out, err = self.compare(base, cand)
        self.assertEqual(rc, 0, err)
        self.assertIsNone(json.loads(out)["tasks"][0]["delta"]["completion_tokens"])

    def test_unreported_reasoning_split_keeps_only_total(self):
        base, cand = self.report("base"), self.report("fit")
        for report in (base, cand):
            report["items"][0].update(completion_tokens=12, think_tokens=0,
                                      answer_tokens=12, reasoning_usage_reported=False)
        rc, out, err = self.compare(base, cand)
        self.assertEqual(rc, 0, err)
        diff = json.loads(out)["tasks"][0]["delta"]
        self.assertEqual(diff["completion_tokens"], 0)
        self.assertIsNone(diff["think_tokens"])
        self.assertIsNone(diff["answer_tokens"])

    def test_non_streaming_has_no_observed_first_token(self):
        base, cand = self.report("base"), self.report("fit")
        for report in (base, cand):
            report["conditions"]["stream"] = False
            report["items"][0]["ttft_s"] = 0.1
        rc, out, err = self.compare(base, cand)
        self.assertEqual(rc, 0, err)
        self.assertIsNone(json.loads(out)["tasks"][0]["baseline"]["ttft_s"])

    def test_missing_changed_or_incomplete_evidence_is_not_compared(self):
        for name in ("thinking", "stream", "seed", "budget", "missing", "duplicate", "type", "suite", "short_both"):
            with self.subTest(name=name):
                base, cand = self.report("base"), self.report("fit")
                if name == "thinking":
                    cand["conditions"]["thinking"] = False
                elif name == "stream":
                    cand["conditions"].pop("stream", None)
                elif name == "seed":
                    cand["conditions"]["seed"] = 43
                elif name == "budget":
                    cand["conditions"]["max_tokens"] += 1
                elif name == "missing":
                    cand["items"].pop()
                elif name == "duplicate":
                    cand["items"].append(dict(cand["items"][0]))
                elif name == "type":
                    cand["items"][0]["pass"] = "false"
                elif name == "suite":
                    self.dataset.write_text(self.dataset.read_text() + "\n")
                elif name == "short_both":
                    base["items"].pop()
                    cand["items"].pop()
                rc, out, err = self.compare(base, cand)
                self.assertEqual(rc, 2, err)
                self.assertFalse(out)
                self.assertIn("Cannot compare", err)
                if name == "suite":
                    self.dataset.write_text(json.dumps({"items": self.dataset_items}))


if __name__ == "__main__":
    unittest.main()
