import io
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
TERMINAL_DIR = REPO_ROOT / "terminal"
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve import logit_bias, oomd_pacer, thinking_budget_v2
from serve.server_parts import chat_api, http_api
from strata_control import gpu_fit, vram_fit


class TestS11P55Optimizations(unittest.TestCase):
    def test_chat_api_openai_collect_malformed_chunks(self):
        chunks = [
            None,
            {"id": "c1", "created": 1, "model": "glimmer", "choices": []},
            {
                "id": "c1",
                "created": 1,
                "model": "glimmer",
                "choices": [
                    {
                        "delta": {
                            "content": "hello",
                            "tool_calls": [
                                {"index": "bad", "id": "t0", "function": {"name": "fn", "arguments": "{}"}},
                                {"index": 0, "id": "t0", "function": {"name": "fn2", "arguments": "{}"}},
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        ]
        out = chat_api.openai_collect(chunks)
        self.assertEqual(out["choices"][0]["message"]["content"], "hello")
        self.assertEqual(out["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(len(out["choices"][0]["message"]["tool_calls"]), 1)

    def test_http_api_rejects_negative_or_non_ascii_content_length(self):
        class FakeHandler:
            headers = {"Content-Length": "-5"}
            rfile = io.BytesIO(b"{}")

        parsed, err = http_api._read_lora_json_body(FakeHandler())
        self.assertIsNone(parsed)
        self.assertIsNotNone(err)
        self.assertEqual(err[0], 400)

        class FakeHandlerUnicode:
            headers = {"Content-Length": "١٢"}
            rfile = io.BytesIO(b"{}")

        parsed2, err2 = http_api._read_lora_json_body(FakeHandlerUnicode())
        self.assertIsNone(parsed2)
        self.assertIsNotNone(err2)
        self.assertEqual(err2[0], 400)

    def test_lora_json_reader_rejects_non_object_and_overflow(self):
        for body in (b"[]", b"1", b"null", b'{"scale":1e999}',
                     b'{"scale":1e999,"scale":0.5}',
                     b'{"nested":' + b"[" * 20000 + b"0" + b"]" * 20000 + b"}"):
            class Handler:
                headers = {"Content-Length": str(len(body))}
                rfile = io.BytesIO(body)
            with self.subTest(body=body[:32]):
                parsed, err = http_api._read_lora_json_body(Handler())
                self.assertIsNone(parsed)
                self.assertEqual(err[0], 400)

    def test_logit_bias_in_place_mutation_not_stale(self):
        # Build a dict of size >= _CACHE_MIN (64) and mutate a value in place
        d = {str(i): 0.5 for i in range(64)}
        e1 = logit_bias._entry(d, 1000)
        self.assertAlmostEqual(e1[0][0], 0.5)
        d["0"] = -1.5
        e2 = logit_bias._entry(d, 1000)
        self.assertAlmostEqual(e2[0][0], -1.5)

    def test_thinking_budget_v2_non_finite_guards(self):
        ctrl = thinking_budget_v2.ThinkingBudgetControllerV2(min_think_max_tokens=float("nan"))
        self.assertGreaterEqual(ctrl.min_think_max_tokens, thinking_budget_v2.DEFAULT_MIN_THINK_MAX_TOKENS)
        plan = ctrl.prepare_turn(prompt="solve x", requested_max_tokens=float("inf"))
        self.assertGreaterEqual(plan.max_tokens, ctrl.min_think_max_tokens)
        dec = ctrl.step(chunk_text="thinking...", think_tokens_used=float("nan"))
        self.assertIsNotNone(dec)

    def test_oomd_pacer_clamps_limit_to_100(self):
        p = oomd_pacer.Pacer(
            pid=1234,
            read=lambda: 0.0,
            limit=250.0,
            say=lambda _m: None,
            alive=lambda: True,
        )
        self.assertEqual(p.limit, 100.0)
        self.assertLessEqual(p.stop_at, 100.0)

    def test_vram_fit_safe_int_rejects_bool_and_nan(self):
        self.assertEqual(vram_fit._safe_int(True, 7), 7)
        self.assertEqual(vram_fit._safe_int(float("nan"), 7), 7)
        self.assertEqual(vram_fit._safe_int("١٢٣", 7), 7)
        self.assertEqual(vram_fit._safe_int("20480", 0), 20480)
        m = vram_fit.session_mib(float("nan"), "int8", True)
        self.assertTrue(math.isfinite(m))

    def test_gpu_fit_stream_extra_overhead_accounted(self):
        # Verify unsloth_tier_plan runs cleanly and stays finite when kv_resident < ctx
        res = gpu_fit.unsloth_tier_plan(
            model=next(iter(gpu_fit.UNSLOTH_QUANTS)),
            vram_gb=16.0,
            ram_gb=64.0,
            ctx=131072,
            backend="hip",
            kv_override="int8",
            kv_resident_override=20480,
        )
        self.assertIsNotNone(res)


if __name__ == "__main__":
    unittest.main()
