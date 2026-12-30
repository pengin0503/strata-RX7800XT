"""N10 (upstream v0.2.45): `strata bench run --engine other` measures any OpenAI-compatible
server on the client's monotonic wall clock, so Strata and another engine are compared
with the same clock rather than mixing engine-internal timings with client timings.

Offline only: no sockets, no GPU, no engine start.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from strata_cli import bench_standard  # noqa: E402
from strata_cli.bench_standard import Collector, ProfileError, record_of, run  # noqa: E402


def raw_response(*, t0: float = 1000.0, total_s: float = 2.0, ttft_s: float = 0.5,
                 input_tokens: int = 2000, output_tokens: int = 21,
                 timings: dict | None = None, text: str = 'hello'):
    return {
        "t0": int(t0 * 1e9),
        "t_end": int((t0 + total_s) * 1e9),
        "events": [[ttft_s, "reasoning"], [ttft_s, "answer"]],
        "reasoning": [], "content": [text], "tool_calls": {},
        "finish_reason": "stop", "error": None, "http_status": 200,
        "usage": {"prompt_tokens": input_tokens, "completion_tokens": output_tokens},
        "timings": timings,
        "done": True, "timed_out": False, "interrupted": False,
    }


def spec():
    return {"id": "warmup-1", "phase": "warmup", "case_id": "short", "repetition": 1,
            "seed": 1, "max_output_tokens": 64, "concurrency": 1, "round": 0,
            "messages": [{"role": "user", "content": "hi"}]}


META = {"max_shared_prefix_tokens": 100, "input_tokens": 2000}


class TestEngineOther(unittest.TestCase):
    def test_other_mode_ignores_engine_timings_and_uses_client_wall_clock(self):
        raw = raw_response(timings={"prompt_ms": 5.0, "predicted_ms": 5.0, "predicted_per_second": 9999.0,
                                    "prompt_n": 1, "cache_n": 1999, "predicted_n": 21})
        record, evidence, _extras = record_of(spec(), raw, META, engine_mode="other")
        self.assertEqual(record["tokens"]["read_tokens"], 2000)
        self.assertIsNone(record["tokens"]["cached_tokens"], "no cache inference from a foreign engine's timings")
        self.assertEqual(record["tokens"]["decode_tokens"], 21)
        self.assertEqual(record["timings"]["prompt_s"], 0.5)
        self.assertEqual(record["timings"]["decode_s"], 1.5)
        self.assertEqual(record["metrics"]["prompt_tps"], 4000.0)
        # First token is accounted for by TTFT; decode excludes it in client-clock mode.
        self.assertEqual(record["metrics"]["decode_tps"], round(20 / 1.5, 6))
        self.assertIn("client wall-clock", record["token_accounting_note"])
        self.assertIsNone(record["sources"]["engine_timings"])
        self.assertEqual(evidence["timings"], raw["timings"], "raw engine timings stay in evidence for audit")

    def test_other_mode_handles_one_token_and_missing_ttft(self):
        one = record_of(spec(), raw_response(output_tokens=1), META, engine_mode="other")[0]
        self.assertEqual(one["metrics"]["decode_tps"], round(1 / 1.5, 6))
        no_events = raw_response()
        no_events["events"] = []
        rec = record_of(spec(), no_events, META, engine_mode="other")[0]
        self.assertIsNone(rec["metrics"]["prompt_tps"])
        self.assertIsNone(rec["metrics"]["decode_tps"])

    def test_strata_mode_keeps_engine_timings_by_default(self):
        raw = raw_response(output_tokens=20, timings={"prompt_ms": 250.0, "predicted_ms": 1000.0,
                                                      "predicted_per_second": 20.0, "predicted_n": 20,
                                                      "prompt_n": 1, "cache_n": 1999})
        record, _evidence, _extras = record_of(spec(), raw, META)
        self.assertEqual(record["tokens"]["cached_tokens"], 1999)
        self.assertEqual(record["tokens"]["read_tokens"], 1)
        self.assertEqual(record["tokens"]["decode_tokens"], 20)
        self.assertEqual(record["metrics"]["prompt_tps"], 4.0)
        self.assertEqual(record["metrics"]["decode_tps"], 20.0)
        self.assertIsNotNone(record["sources"]["engine_timings"])
        self.assertIsNone(record["token_accounting_note"])

    def test_collector_alive_accepts_openai_models_endpoint_in_other_mode(self):
        class FakeTarget:
            def __init__(self, answers):
                self.answers = answers

            def get(self, path, timeout=None):
                return self.answers.get(path)

        corpus = mock.Mock(build={"requests": []})
        fake = FakeTarget({"/health": None, "/v1/models": {"data": [{"id": "other-model"}]}})
        other = Collector(fake, corpus, "other-model", lambda _m: None, 10, engine_mode="other")
        self.assertTrue(other.alive())
        self.assertFalse(Collector(FakeTarget({}), corpus, None, lambda _m: None, 10,
                                   engine_mode="other").alive())
        self.assertFalse(Collector(fake, corpus, None, lambda _m: None, 10).alive())
        self.assertTrue(Collector(FakeTarget({"/health": {"service": "strata"}}), corpus, None,
                                  lambda _m: None, 10).alive())

    def test_run_rejects_unknown_engine_mode_before_any_request(self):
        class DeadTarget:
            root = "http://127.0.0.1:1"
            loopback = True
            key = None

            def get(self, *_a, **_kw):
                raise AssertionError("no request should be sent for an invalid --engine")

        with self.assertRaises(ProfileError) as ctx:
            run(DeadTarget(), Path(tempfile.mkdtemp(prefix="strata-n10-")), engine_mode="bogus")
        self.assertEqual(ctx.exception.exit_code, 2)
        self.assertIn("--engine", str(ctx.exception))

    def test_run_accepts_external_server_and_labels_client_clock_mode(self):
        class ExternalTarget:
            root = "http://127.0.0.1:1"
            loopback = True
            key = None

            def get(self, path, timeout=None):
                return {
                    "/health": None,
                    "/v1/models": {"data": [{"id": "foreign-qwen"}]},
                    "/props": {},
                    "/v1/status": {},
                    "/metrics": {},
                }.get(path)

        with tempfile.TemporaryDirectory(prefix="strata-n10-") as td:
            out = Path(td) / "run"
            with mock.patch.object(bench_standard, "stream_chat",
                                   side_effect=lambda *_a, **_kw: raw_response(
                                       timings={"prompt_ms": 1.0, "predicted_ms": 1.0,
                                                "predicted_per_second": 500.0})):
                doc, out_dir = run(ExternalTarget(), out, engine_mode="other")
            self.assertEqual(out_dir, out)
            self.assertEqual(doc["extensions"]["engine_mode"], "other")
            self.assertTrue(doc["requests"])
            for rec in doc["requests"]:
                self.assertIn("client wall-clock", rec["token_accounting_note"])
                self.assertIsNone(rec["sources"]["engine_timings"])
                self.assertEqual(rec["metrics"]["prompt_tps"], 4000.0)
                self.assertEqual(rec["metrics"]["decode_tps"], round(20 / 1.5, 6))


if __name__ == "__main__":
    unittest.main()
