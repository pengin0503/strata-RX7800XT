"""R32-T5 edge-case, bounded-memory, and determinism tests for terminal/serve/agent_harness.py."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "terminal"))
from serve import agent_harness as AH  # noqa: E402


class TestAgentHarnessHardeningR32(unittest.TestCase):
    def test_canonical_json_sanitizes_nan_and_infinity_to_strict_rfc8259(self) -> None:
        payload = {
            "b": float("nan"),
            "a": float("inf"),
            "c": float("-inf"),
            "nested": [1.5, float("nan"), {"x": float("inf")}],
            "ok": 42,
        }
        out = AH.canonical_json(payload)
        self.assertEqual(out, '{"a":null,"b":null,"c":null,"nested":[1.5,null,{"x":null}],"ok":42}')
        # Must parse cleanly with strict allow_nan=False / parse_constant rejection
        parsed = json.loads(out, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        self.assertEqual(parsed["a"], None)
        self.assertEqual(parsed["b"], None)
        self.assertEqual(parsed["c"], None)

    def test_stuck_detector_enforces_bounded_lru_caps_for_calls_and_files(self) -> None:
        det = AH.StuckDetector(
            warn_threshold=0,
            halt_threshold=-5,
            max_tracked_calls=3,
            max_tracked_files=2,
            max_hashes_per_file=3,
        )
        # Thresholds clamped safely to >= 1
        self.assertGreaterEqual(det.warn_threshold, 1)
        self.assertGreaterEqual(det.halt_threshold, det.warn_threshold)

        # Call cap LRU eviction
        det.record_tool_call("t1", {"k": 1})
        det.record_tool_call("t2", {"k": 2})
        det.record_tool_call("t3", {"k": 3})
        det.record_tool_call("t1", {"k": 1})  # refresh t1
        det.record_tool_call("t4", {"k": 4})  # evicts t2
        self.assertEqual(len(det._call_counts), 3)

        # File cap LRU eviction & per-file hash ring cap
        det.record_file_state("f1.py", "v1")
        det.record_file_state("f2.py", "v1")
        det.record_file_state("f1.py", "v2")  # refresh f1
        det.record_file_state("f3.py", "v1")  # evicts f2
        self.assertEqual(set(det._file_hashes.keys()), {"f1.py", "f3.py"})

        # Per-file hash history capped at max_hashes_per_file=3
        det.record_file_state("f1.py", "v3")
        det.record_file_state("f1.py", "v4")
        self.assertEqual(len(det._file_hashes["f1.py"]), 3)
        # v2 is still in window -> circular edit detected
        circ = det.record_file_state("f1.py", "v2")
        self.assertEqual(circ.action, AH.GuardAction.HALT)
        self.assertEqual(circ.cycle_length, 3)

    def test_sanitize_tool_schema_and_guard_tool_calls_handle_malformed_inputs(self) -> None:
        self.assertEqual(AH.sanitize_tool_schema(None), {})  # type: ignore[arg-type]
        self.assertEqual(AH.sanitize_tool_schema("bad"), {})  # type: ignore[arg-type]

        res_bad_entry = AH.guard_tool_calls(
            finish_reason="tool_calls",
            tool_calls=[None],  # type: ignore[list-item]
        )
        self.assertTrue(res_bad_entry.rejected)
        self.assertIn("Malformed", res_bad_entry.rejection_reason or "")

        res_bad_fn = AH.guard_tool_calls(
            finish_reason="tool_calls",
            tool_calls=[{"id": "1", "function": "not-a-dict"}],
        )
        self.assertTrue(res_bad_fn.rejected)
        self.assertIn("Malformed", res_bad_fn.rejection_reason or "")

    def test_compact_tool_output_guards_empty_and_non_positive_budgets(self) -> None:
        self.assertEqual(AH.compact_tool_output(""), "")
        self.assertEqual(AH.compact_tool_output(None), "")  # type: ignore[arg-type]
        big = "\n".join(f"line {i}" for i in range(200))
        c1 = AH.compact_tool_output(big, max_tokens=-10, chars_per_token=0)
        c2 = AH.compact_tool_output(big, max_tokens=-10, chars_per_token=0)
        self.assertEqual(c1, c2)
        self.assertIn("[strata-compact:", c1)

    def test_thinking_budget_controller_guards_none_negative_and_non_finite_values(self) -> None:
        ctrl = AH.ThinkingBudgetController(
            min_think_max_tokens=float("nan"),  # type: ignore[arg-type]
            soft_close_tokens=float("inf"),  # type: ignore[arg-type]
        )
        self.assertEqual(ctrl.min_think_max_tokens, AH.DEFAULT_MIN_THINK_MAX_TOKENS)

        dec = ctrl.classify(
            prompt=None,  # type: ignore[arg-type]
            is_agent_turn=False,
            retry_count=-3,
            context_tokens=-100,
            requested_max_tokens=-500,
        )
        self.assertEqual(dec.max_tokens, AH.DEFAULT_MIN_THINK_MAX_TOKENS)
        self.assertFalse(ctrl.should_force_close(-1))
        self.assertFalse(ctrl.should_force_close(float("nan")))  # type: ignore[arg-type]
        self.assertFalse(ctrl.should_force_close(float("inf")))  # type: ignore[arg-type]
        self.assertFalse(ctrl.should_force_close(1000, budget=float("nan")))  # type: ignore[arg-type]
        self.assertTrue(math.isfinite(dec.soft_close_tokens))


if __name__ == "__main__":
    unittest.main()
