#!/usr/bin/env python3
"""Unit tests for tools/task_quality_harness.py."""
from __future__ import annotations

import sys
import unittest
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


if __name__ == "__main__":
    unittest.main()
