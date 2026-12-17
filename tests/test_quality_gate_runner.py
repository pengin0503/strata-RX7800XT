"""Hardware-free regression fixtures for the standalone Swift quality gate."""
import copy
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import quality_gate_runner as gate


def receipt(text="正"):
    raw = text.encode("utf-8").hex()
    alternatives = {f"{i:02x}": -5.0 - i / 8 for i in range(20)}
    return {
        "content": text, "finish_reason": "stop", "selected_tokens_hex": [raw], "selected_logprobs": [-1.0],
        "usage": {"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9,
                  "completion_tokens_details": {"reasoning_tokens": 0}},
        "top_logprobs": [alternatives], "zh_hangul_leaks": [], "latency_s": 0.1,
    }


class QualityGate(unittest.TestCase):
    def test_complete_comparison_needs_identical_emitted_tokens_and_real_rows(self):
        base = receipt()
        self.assertEqual(gate.evaluate_pair(base, copy.deepcopy(base)), (True, 0.0))
        self.assertEqual(gate.evaluate_pair(base, receipt("誤")), (False, None))
        for key, value in (("top_logprobs", []), ("top_logprobs", [{}]),
                           ("top_logprobs", [{"00": -1.0}]), ("finish_reason", "length"),
                           ("selected_tokens_hex", ["ff"]), ("selected_logprobs", [-100.0]),
                           ("content", ""), ("usage", {})):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                gate.evaluate_pair(base, {**base, key: value})
        bad = copy.deepcopy(base)
        bad["top_logprobs"][0]["00"] = float("nan")
        with self.assertRaises(ValueError):
            gate.evaluate_pair(base, bad)

    def test_cli_compare_does_not_pass_mixed_quality_or_reuse_old_conditions(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "baseline.json"
            base = receipt()

            def invoke(argv, responder):
                with patch.object(sys, "argv", ["quality_gate_runner.py", *argv]), \
                     patch.object(gate, "query_server", side_effect=responder), \
                     contextlib.redirect_stdout(io.StringIO()) as out:
                    return gate.main(), out.getvalue()

            self.assertEqual(invoke(["capture", "--out", str(path)], lambda *a, **k: base)[0], 0)
            self.assertEqual(invoke(["compare", "--baseline", str(path)], lambda *a, **k: base)[0], 0)

            def partial(_endpoint, _model, prompt, **kwargs):
                if prompt == gate.DEFAULT_PROMPTS[0]["prompt"]:
                    return receipt("異")
                if prompt == gate.DEFAULT_PROMPTS[2]["prompt"]:
                    return {**base, "top_logprobs": []}
                return base
            status, raw = invoke(["compare", "--baseline", str(path)], partial)
            report = json.loads(raw)
            self.assertEqual(status, 2)
            self.assertIsNone(report["prompts"]["code_py"]["mean_kld"])
            self.assertFalse(report["prompts"]["code_py"]["greedy_top1_match"])
            self.assertIn("evidence_error", report["prompts"]["ja_tech"])
            self.assertTrue(report["prompts"]["ja_daily"]["pass"])
            with self.assertRaisesRegex(ValueError, "capture a fresh baseline"):
                invoke(["compare", "--baseline", str(path), "--max-tokens", "64"],
                       lambda *a, **k: self.fail("unmatched request ran"))

    def test_needle_checks_exact_visible_answer_and_measured_prompt_length(self):
        def response(endpoint, model, prompt, *, max_tokens, logprobs):
            needle = prompt.split("verified calibration passkey is ")[1].split(".")[0]
            return {"content": needle, "finish_reason": "stop", "usage": {"prompt_tokens": 1024}, "latency_s": 0.02}
        with patch.object(gate, "query_server", side_effect=response):
            self.assertTrue(gate.run_needle("http://fake", "qwen4", 1)["pass_3_of_3"])
        for change in (lambda r: {**r, "content": "not " + r["content"]},
                       lambda r: {**r, "usage": {"prompt_tokens": 1000}},
                       lambda r: {**r, "finish_reason": "length"},
                       lambda r: {**r, "usage": {"prompt_tokens": True}}):
            with patch.object(gate, "query_server", side_effect=lambda *a, **kw: change(response(*a, **kw))):
                self.assertFalse(gate.run_needle("http://fake", "qwen4", 1)["pass_3_of_3"])

    def test_wire_receipt_distinguishes_raw_bytes_for_same_display_text(self):
        row = receipt()
        alts = [{"token": "\ufffd", "logprob": value, "bytes": list(bytes.fromhex(key))}
                for key, value in row["top_logprobs"][0].items()]
        item = {"token": "正", "logprob": -1.0, "bytes": list("正".encode()), "top_logprobs": alts}
        def call():
            data = {"choices": [{"message": {"content": "正"}, "finish_reason": "stop",
                                  "logprobs": {"content": [item]}}], "usage": row["usage"]}
            with patch.object(gate.urllib.request, "urlopen",
                              return_value=contextlib.nullcontext(io.BytesIO(json.dumps(data).encode()))):
                return gate.query_server("http://fake", "qwen4", "test")
        self.assertEqual(len(call()["top_logprobs"][0]), 20)
        alts[-1]["bytes"] = alts[0]["bytes"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            call()


if __name__ == "__main__":
    unittest.main()
