"""Unit tests for terminal/serve/agent_harness.py."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "terminal"))
from serve import agent_harness as AH  # noqa: E402


class TestAgentHarness(unittest.TestCase):
    def test_finish_reason_length_rejects_all_tool_calls(self) -> None:
        res = AH.guard_tool_calls(
            finish_reason="length",
            tool_calls=[{"id": "1", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"a.py"}'}}],
        )
        self.assertTrue(res.rejected)
        self.assertEqual(res.tool_calls, [])

    def test_llama_cpp_33752_empty_param_swallowing_reparse(self) -> None:
        mangled = {
            "id": "1",
            "type": "function",
            "function": {
                "name": "search",
                "arguments": '{"query": "</parameter>\\n<parameter=limit>\\n42"}',
            },
        }
        schema = {"properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}}
        res = AH.guard_tool_calls(finish_reason="tool_calls", tool_calls=[mangled], schemas_by_name={"search": schema})
        self.assertFalse(res.rejected)
        self.assertTrue(res.reparsed_empty_params)
        self.assertEqual(res.tool_calls[0]["parsed_arguments"], {"query": "", "limit": 42})

    def test_llama_cpp_33897_strip_root_oneof(self) -> None:
        raw = {"type": "function", "function": {"name": "t", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}, "oneOf": [{"required": ["a"]}]}}}
        clean = AH.sanitize_tool_schema(raw)
        self.assertNotIn("oneOf", clean["function"]["parameters"])
        self.assertIn("oneOf", raw["function"]["parameters"])

    def test_llama_cpp_30078_recover_leaked_tool_call_from_content(self) -> None:
        content = 'Checking file.\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.py\n</parameter>\n<parameter=limit>\n100\n</parameter>\n</function>\n</tool_call>'
        schema = {"properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}}
        res = AH.guard_tool_calls(finish_reason="stop", content=content, schemas_by_name={"read_file": schema})
        self.assertFalse(res.rejected)
        self.assertTrue(res.recovered_from_content)
        self.assertEqual(res.tool_calls[0]["parsed_arguments"], {"path": "src/main.py", "limit": 100})
        self.assertEqual(res.cleaned_content, "Checking file.")

    def test_json_repair_and_canonical_sorted_keys(self) -> None:
        parsed, canon = AH.repair_json_arguments('```json\n{"b": "true", "a": "42",}\n```', schema={"properties": {"a": {"type": "integer"}, "b": {"type": "boolean"}}})
        self.assertEqual(parsed, {"a": 42, "b": True})
        self.assertEqual(canon, '{"a":42,"b":true}')

    def test_stuck_detector_and_effort_toggle(self) -> None:
        det = AH.StuckDetector()
        self.assertEqual(det.record_tool_call("grep", {"q": "x"}).action, AH.GuardAction.ALLOW)
        self.assertEqual(det.record_tool_call("grep", {"q": "x"}).action, AH.GuardAction.WARN)
        self.assertEqual(det.record_tool_call("grep", {"q": "x"}).action, AH.GuardAction.HALT)

        self.assertEqual(det.record_file_state("a.py", "v1").action, AH.GuardAction.ALLOW)
        self.assertEqual(det.record_file_state("a.py", "v2").action, AH.GuardAction.ALLOW)
        circ = det.record_file_state("a.py", "v1")
        self.assertEqual(circ.action, AH.GuardAction.HALT)
        self.assertEqual(circ.cycle_length, 2)

        self.assertEqual(det.check_reasoning_effort("high").action, AH.GuardAction.ALLOW)
        self.assertEqual(det.check_reasoning_effort("low").action, AH.GuardAction.BLOCK)

    def test_write_once_compactor_and_5regime_budget(self) -> None:
        big = "\n".join([f"ok line {i}" for i in range(200)] + ["src/foo.py:42: AssertionError: boom"] + [f"tail {i}" for i in range(100)])
        c1 = AH.compact_tool_output(big, max_tokens=200, spool_path="/tmp/x.log")
        c2 = AH.compact_tool_output(big, max_tokens=200, spool_path="/tmp/x.log")
        self.assertEqual(c1, c2)
        self.assertIn("src/foo.py:42: AssertionError: boom", c1)
        self.assertIn("/tmp/x.log", c1)

        ctrl = AH.ThinkingBudgetController()
        d_ro = ctrl.classify(prompt="next step", is_agent_turn=True, last_tool_exit_code=0, last_tool_name="read_file")
        self.assertEqual(d_ro.regime, AH.ThinkingRegime.AGENT_TOOL_ROUTINE)
        self.assertEqual(d_ro.soft_close_tokens, 320)
        self.assertEqual(d_ro.max_tokens, 32768)

        d_dbg = ctrl.classify(prompt="fix AssertionError traceback", is_agent_turn=True, last_tool_exit_code=1, last_tool_name="pytest")
        self.assertEqual(d_dbg.regime, AH.ThinkingRegime.AGENT_DEBUG_HARD)
        self.assertEqual(d_dbg.soft_close_tokens, 24576)

    def test_vllm_44676_should_force_close_guard(self) -> None:
        ctrl = AH.ThinkingBudgetController()
        self.assertFalse(ctrl.should_force_close(32767))
        self.assertTrue(ctrl.should_force_close(32768))
        ctrl.classify(prompt="next", is_agent_turn=True, last_tool_exit_code=0, last_tool_name="read_file")
        self.assertTrue(ctrl.should_force_close(320))
        self.assertFalse(ctrl.should_force_close(99999, inside_tool_call=True))
        unclosed = 'Check file\n<tool_call>{"name":"read_file","arguments":{"path":"a.py'
        self.assertFalse(ctrl.should_force_close(99999, recent_text=unclosed))
        closed = '<tool_call>{"name":"ls","arguments":{}}</tool_call>\nStill thinking'
        self.assertTrue(ctrl.should_force_close(320, recent_text=closed))

    def test_strata_1053_recover_unclosed_think_stop(self) -> None:
        res = AH.recover_unclosed_think_stop("", "step 1: inspect logs", "stop")
        self.assertEqual(res, {"should_continue": True, "close_prefix": "</think>\n", "reason": "unclosed_think_empty_stop"})
        self.assertFalse(AH.recover_unclosed_think_stop("", "reasoning", "stop", already_continued=True)["should_continue"])
        self.assertFalse(AH.recover_unclosed_think_stop("Answer", "reasoning", "stop")["should_continue"])
        self.assertFalse(AH.recover_unclosed_think_stop("", "reasoning", "length")["should_continue"])


if __name__ == "__main__":
    unittest.main()
