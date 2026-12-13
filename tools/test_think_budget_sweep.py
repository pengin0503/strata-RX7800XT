#!/usr/bin/env python3
"""Unit and smoke tests for tools/think_budget_sweep.py."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import think_budget_sweep as tbs


class TestThinkBudgetSweep(unittest.TestCase):
    def test_render_sweep_md_columns_and_order(self) -> None:
        fixtures = [
            {
                "arm": "server_reserve_2048",
                "overall_pass_rate": 0.5,
                "ja_score_mean": 82.5,
                "code_pass_at_1": "3/6",
                "reason_pass_at_1": "3/6",
                "answer_truncation_rate": 0.2222,
                "think_truncation_rate": 0.1111,
                "think_tokens_median": 1400,
                "total_wall_s": 120.5,
                "aggregate_output_tok_s": 42.1,
            },
            {
                "arm": "budget2048",
                "overall_pass_rate": 0.8889,
                "ja_score_mean": 94.0,
                "code_pass_at_1": "5/6",
                "reason_pass_at_1": "6/6",
                "answer_truncation_rate": 0.0,
                "think_truncation_rate": 0.0,
                "think_tokens_median": 950,
                "total_wall_s": 98.2,
                "aggregate_output_tok_s": 51.3,
            },
        ]
        md = tbs.render_sweep_md(fixtures)
        for col in (
            "Arm",
            "Overall Pass %",
            "JA Score Mean",
            "Code Pass",
            "Reason Pass",
            "Answer Trunc %",
            "Think Trunc %",
            "Median Think Tok",
            "Total Wall (s)",
            "Aggregate Output (tok/s)",
        ):
            self.assertIn(col, md)
        self.assertIn("5.6pp", md)
        self.assertIn("repeats >= 3", md)
        idx_first = md.index("`server_reserve_2048`")
        idx_second = md.index("`budget2048`")
        self.assertLess(idx_first, idx_second)

    def test_mock_mode_end_to_end_five_arms(self) -> None:
        dataset = TOOLS_DIR / "datasets" / "strata_task_bench_v1.json"
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "sweep-out"
            rc = tbs.main(["--mock", "--repeats", "1", "--dataset", str(dataset), "--out-dir", str(out_dir)])
            self.assertEqual(rc, 0)
            sweep_json_path = out_dir / "sweep.json"
            sweep_md_path = out_dir / "sweep.md"
            self.assertTrue(sweep_json_path.exists())
            self.assertTrue(sweep_md_path.exists())

            data = json.loads(sweep_json_path.read_text(encoding="utf-8"))
            self.assertTrue(data["mock"])
            arm_names = [a["arm"] for a in data["arms"]]
            self.assertEqual(
                arm_names,
                ["server_reserve_2048", "app_default_8192", "budget768", "budget2048", "budget4096"],
            )
            md_text = sweep_md_path.read_text(encoding="utf-8")
            for name in arm_names:
                self.assertIn(f"`{name}`", md_text)


if __name__ == "__main__":
    unittest.main()
