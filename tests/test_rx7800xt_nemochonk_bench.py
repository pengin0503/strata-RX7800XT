#!/usr/bin/env python3
"""Unit tests for tools/bench_nemochonk_rx7800xt.py using a local mock SSE HTTP server."""
from __future__ import annotations

import http.server
import json
import math
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import bench_nemochonk_rx7800xt as bench  # noqa: E402
import nemochonk_day0_live_runner as day0_runner  # noqa: E402


class _MockSSEServer:
    """Thread-backed local OpenAI-compatible SSE server for deterministic tests."""

    def __init__(
        self,
        handler_fn: Callable[[Dict[str, Any], int], Tuple[List[Tuple[float, Dict[str, Any]]], Optional[Callable[[], None]]]],
        *, synthetic: bool = False,
    ) -> None:
        self._handler_fn = handler_fn
        self.received_requests: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        self._call_count = 0

        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = max(0, int(self.headers.get("Content-Length", "0")))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                req = json.loads(raw.decode("utf-8"))
                with parent._lock:
                    idx = parent._call_count
                    parent._call_count += 1
                    parent.received_requests.append(req)

                events, mid_hook = parent._handler_fn(req, idx)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                if synthetic:
                    self.send_header("X-Strata-Synthetic", "true")
                self.end_headers()

                hook_called = False
                for delay_s, ev in events:
                    if delay_s > 0:
                        time.sleep(delay_s)
                    if mid_hook is not None and not hook_called:
                        mid_hook()
                        hook_called = True
                    line = f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(line)
                    self.wfile.flush()

                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address
        return f"http://{host}:{port}"

    def __enter__(self) -> "_MockSSEServer":
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5.0)


def _chunk(
    *,
    content: Optional[str] = None,
    reasoning_content: Optional[str] = None,
    tool_calls: Optional[List[Dict[str, Any]]] = None,
    finish_reason: Optional[str] = None,
    usage: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    delta: Dict[str, Any] = {}
    if content is not None:
        delta["content"] = content
    if reasoning_content is not None:
        delta["reasoning_content"] = reasoning_content
    if tool_calls is not None:
        delta["tool_calls"] = tool_calls
    ev: Dict[str, Any] = {
        "id": "chatcmpl-mock",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if usage is not None:
        ev["usage"] = usage
    return ev


class TestThinkStreamParserUnit(unittest.TestCase):
    def test_split_think_tags_arbitrary_boundaries(self) -> None:
        parser = bench.ThinkStreamParser(t_submit=10.0)
        # Split [THINK] and [/THINK] across single/multi-char chunks, plus whitespace before visible answer
        steps = [
            (10.050, "["),
            (10.060, "TH"),
            (10.070, "INK]"),
            (10.080, "step one; "),
            (10.090, "step two"),
            (10.100, "[/T"),
            (10.110, "HI"),
            (10.120, "NK]"),
            (10.130, "   \n\t "),
            (10.160, "Final "),
            (10.180, "Answer"),
        ]
        for ts, piece in steps:
            parser.feed_content(piece, ts)
        parser.finalize(10.200)

        self.assertEqual(parser.ttft_first_token_ms, 50.0)
        self.assertEqual(parser.ttft_first_visible_answer_ms, 160.0)
        self.assertTrue(parser.saw_think_open)
        self.assertTrue(parser.saw_think_close)
        self.assertEqual(parser.reasoning_text, "step one; step two")
        self.assertEqual(parser.answer_text.strip(), "Final Answer")

    def test_false_positive_bracket_prefix_is_not_swallowed(self) -> None:
        parser = bench.ThinkStreamParser(t_submit=1.0)
        parser.feed_content("[TH", 1.020)
        parser.feed_content("E answer is 42]", 1.050)
        parser.finalize(1.060)

        self.assertEqual(parser.ttft_first_token_ms, 20.0)
        self.assertEqual(parser.ttft_first_visible_answer_ms, 50.0)
        self.assertFalse(parser.saw_think_open)
        self.assertEqual(parser.answer_text, "[THE answer is 42]")


class TestCacheEvidence(unittest.TestCase):
    def test_cache_speedup_requires_reported_miss_and_matching_hits(self) -> None:
        def sample(phase, cached, ttft, prompt=2048, complete=True):
            return dict(phase=phase, stream_complete=complete, cached_tokens=cached,
                        prompt_tokens=prompt, ttft_first_token_ms=ttft,
                        ttft_first_visible_answer_ms=ttft)

        warm = sample("warm", 1024, 100)
        for cold, repeats in [
            (sample("cold", 0, 200), [sample("warm", 0, 100)]),
            (sample("cold", 1024, 200), [warm]),
            (sample("cold", None, 200), [warm]),
            (sample("cold", 0, 200), [sample("warm", 1024, 100, prompt=4096)]),
            (sample("cold", 0, 200), [sample("warm", 4096, 100)]),
            (sample("cold", 0, 200), [sample("warm", 1024, 100, complete=False)]),
        ]:
            with self.subTest(cold=cold, repeats=repeats):
                e = bench.aggregate_effort_runs("low", [cold, *repeats], [])
                self.assertIsNone(e["prefix_cache_speedup_first_token"])
                self.assertIsNone(e["prefix_cache_speedup_visible_answer"])
                self.assertEqual(e["prefix_cache_hit_runs"], 0)

        e = bench.aggregate_effort_runs(
            "low", [sample("cold", 0, 200), warm, sample("warm", 0, 10)], [])
        self.assertEqual(e["prefix_cache_speedup_first_token"], 2.0)
        self.assertEqual(e["prefix_cache_speedup_visible_answer"], 2.0)
        self.assertEqual(e["prefix_cache_hit_runs"], 1)
        self.assertEqual(e["warm_ttft_first_token_ms"]["median"], 55.0)


class TestSafeStatsAndVmstat(unittest.TestCase):
    def test_safe_stats_nan_inf_zero_div(self) -> None:
        self.assertIsNone(bench.safe_div(10.0, 0.0))
        self.assertIsNone(bench.safe_div(float("nan"), 2.0))
        self.assertIsNone(bench.safe_div(10.0, float("inf")))
        self.assertAlmostEqual(bench.safe_div(10.0, 4.0) or 0.0, 2.5)

        empty = bench.summarize_series([])
        self.assertEqual(empty["count"], 0)
        self.assertIsNone(empty["mean"])
        self.assertIsNone(empty["median"])

        mixed = bench.summarize_series([None, float("nan"), float("inf"), -float("inf"), 10.0, 30.0])
        self.assertEqual(mixed["count"], 2)
        self.assertEqual(mixed["min"], 10.0)
        self.assertEqual(mixed["max"], 30.0)
        self.assertEqual(mixed["mean"], 20.0)
        self.assertEqual(mixed["median"], 20.0)

    def test_vmstat_parser_and_swap_delta_detector(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vm = Path(td) / "vmstat"
            vm.write_text("nr_free_pages 12345\npswpin 100\npswpout 200\npgmajfault 7\n", encoding="utf-8")
            before = bench.read_vmstat_counters(vm)
            self.assertEqual(before, {"pswpin": 100, "pswpout": 200, "pgmajfault": 7})

            # Zero delta -> PASS
            delta_ok = bench.compute_vmstat_delta(before, {"pswpin": 100, "pswpout": 200, "pgmajfault": 7})
            self.assertTrue(delta_ok["available"])
            self.assertFalse(delta_ok["zero_ssd_violation"])
            self.assertEqual(delta_ok["swap_total_delta"], 0)
            self.assertEqual(delta_ok["status"], "PASS")

            # Non-zero swap delta -> VIOLATION
            vm.write_text("pswpin 102\npswpout 205\npgmajfault 9\n", encoding="utf-8")
            after = bench.read_vmstat_counters(vm)
            delta_bad = bench.compute_vmstat_delta(before, after)
            self.assertTrue(delta_bad["available"])
            self.assertTrue(delta_bad["zero_ssd_violation"])
            self.assertEqual(delta_bad["pswpin_delta"], 2)
            self.assertEqual(delta_bad["pswpout_delta"], 5)
            self.assertEqual(delta_bad["swap_total_delta"], 7)
            self.assertEqual(delta_bad["status"], "VIOLATION")

            # Missing file (non-Linux graceful fallback)
            missing = bench.read_vmstat_counters(Path(td) / "does_not_exist")
            self.assertIsNone(missing)
            delta_missing = bench.compute_vmstat_delta(missing, missing)
            self.assertFalse(delta_missing["available"])
            self.assertFalse(delta_missing["zero_ssd_violation"])
            self.assertEqual(delta_missing["status"], "unavailable")

    def test_sampling_and_effort_validation(self) -> None:
        # Recommended Mistral defaults -> 0 warnings
        self.assertEqual(bench.validate_sampling_params(1.0, 1.0, 0.005), [])

        # top_p < 1.0 -> explicit warning
        warns = bench.validate_sampling_params(1.0, 0.95, 0.005)
        self.assertTrue(any(w["code"] == "sampling_top_p_override" for w in warns))

        # Invalid sampling bounds
        with self.assertRaises(ValueError):
            bench.validate_sampling_params(1.0, 0.0, 0.005)
        with self.assertRaises(ValueError):
            bench.validate_sampling_params(float("nan"), 1.0, 0.005)

        # Effort budget check
        self.assertEqual(bench.validate_effort_budget("low", 1024), [])
        self.assertEqual(bench.validate_effort_budget("high", 4096), [])
        w_high = bench.validate_effort_budget("high", 2048)
        self.assertTrue(any(w["code"] == "effort_max_tokens_too_low" for w in w_high))
        w_max = bench.validate_effort_budget("max", 1024)
        self.assertTrue(any(w["code"] == "effort_max_tokens_too_low" for w in w_max))


class TestMockSSEServerEndToEnd(unittest.TestCase):
    def test_server_timing_counts_and_matched_prompt_file_mock(self):
        final = _chunk(finish_reason="stop", usage={"prompt_tokens": 8, "completion_tokens": 4})
        final["timings"] = {"prompt_n": 6, "prompt_ms": 2, "predicted_n": 4, "predicted_ms": 20}
        events = [(0,_chunk(content="answer")), (0,final)]
        requests = []
        def handler(req, idx):
            requests.append(req)
            return events, None
        with tempfile.TemporaryDirectory() as td, _MockSSEServer(handler) as srv:
            root=Path(td)
            prompt=root/"long.txt"
            text="長文のテスト "*8192
            prompt.write_text(text,encoding="utf-8")
            vm=root/"vm"
            vm.write_text("pswpin 0\npswpout 0\n")
            args=["--strict-live","--base-url",srv.base_url,"--runs","2",
                  "--comparison-id","paired-mock","--prompt-file",str(prompt),
                  "--vmstat-path",str(vm),"--out-json",str(root/"r.json"),"--out-md",str(root/"r.md")]
            self.assertEqual(bench.main(args),0)
            first=json.loads((root/"r.json").read_text())
            self.assertEqual(bench.main(args),0)
            second=json.loads((root/"r.json").read_text())
            self.assertEqual(len(requests),4)
            self.assertTrue(all(req["messages"][-1]["content"].endswith(text) for req in requests))
            hashes=[run["request_sha256"] for report in (first,second) for run in report["efforts"][0]["runs"]]
            self.assertEqual(len(set(hashes)),1)
            self.assertEqual(first["efforts"][0]["server_prefill_tok_s"]["median"],3000)
            self.assertEqual(first["efforts"][0]["server_decode_tok_s"]["median"],200)
            self.assertIn("unverified",first["placement_evidence"])
            # Mismatched server token count is not a claimed model-work rate.
            final["timings"]["predicted_n"]=400
            self.assertEqual(bench.main(args),0)
            invalid=json.loads((root/"r.json").read_text())
            self.assertIsNone(invalid["efforts"][0]["server_decode_tok_s"]["median"])

    def test_stop_on_invalid_cuts_short_a_mock_sweep(self):
        calls=[]
        def handler(req, idx):
            calls.append(req)
            return [(0,_chunk(content="incomplete"))], None
        with tempfile.TemporaryDirectory() as td, _MockSSEServer(handler) as srv:
            root=Path(td)
            vm=root/"vm"
            vm.write_text("pswpin 0\npswpout 0\n")
            rc=bench.main(["--strict-live","--stop-on-invalid","--base-url",srv.base_url,
                           "--runs","3","--effort","all","--vmstat-path",str(vm),
                           "--out-json",str(root/"r.json"),"--out-md",str(root/"r.md")])
            self.assertEqual(rc,3)
            self.assertEqual(len(calls),1)
            report=json.loads((root/"r.json").read_text())
            self.assertEqual(report["overall"]["complete_stream_runs"],0)
            self.assertEqual(len(report["efforts"]),1)

    def test_synthetic_header_and_event_are_not_live_throughput(self) -> None:
        good = [(0, _chunk(content="answer")),
                (0, _chunk(finish_reason="stop", usage={"prompt_tokens": 4, "completion_tokens": 2}))]
        for header,events in ((True,good),(False,[(0,dict(good[0][1],synthetic=True)),good[1]])):
            with self.subTest(header=header),_MockSSEServer(lambda _,__: (events,None),synthetic=header) as srv:
                result=bench.run_single_benchmark(base_url=srv.base_url,model="test",prompt="hello",
                         effort="low",run_index=0,strict_live=True)
                self.assertTrue(result["synthetic_response"])
                self.assertFalse(result["stream_complete"])
                self.assertIsNone(result["decode_tok_s"])
                self.assertIsNone(result["server_decode"])

    def test_strict_live_rejects_incomplete_or_errored_sse(self) -> None:
        good = [(0, _chunk(content="answer")),
                (0, _chunk(finish_reason="stop", usage={"prompt_tokens": 4, "completion_tokens": 2}))]
        wrong_model = [(delay, dict(event, model="not-the-requested-model")) for delay, event in good]
        bad_usage = good[:1] + [(0, _chunk(finish_reason="stop",
                                         usage={"prompt_tokens": 4, "completion_tokens": "NaN"}))]
        cases = (good, good[:1], good + [(0, {"error": {"message": "aborted"}})], [],
                 wrong_model, bad_usage)
        with tempfile.TemporaryDirectory() as td:
            vmstat = Path(td) / "vmstat"
            vmstat.write_text("pswpin 0\npswpout 0\n", encoding="utf-8")
            out_json = Path(td) / "out.json"
            for i, events in enumerate(cases):
                with self.subTest(events=events), _MockSSEServer(lambda _, __: (events, None)) as srv:
                    rc = bench.main(["--strict-live", "--base-url", srv.base_url, "--runs", "1",
                                     "--vmstat-path", str(vmstat), "--out-json", str(out_json),
                                     "--out-md", str(Path(td) / "out.md")])
                    run = json.loads(out_json.read_text())["efforts"][0]["runs"][0]
                    self.assertEqual(rc, 0 if i == 0 else 3)
                    self.assertEqual(run["stream_complete"], i == 0)
                    self.assertEqual(run["decode_tok_s"] is not None, i == 0)
            with _MockSSEServer(lambda _, __: (good, None)) as srv:
                rc = bench.main(["--strict-live", "--base-url", srv.base_url, "--runs", "1",
                                 "--vmstat-path", str(Path(td) / "missing"), "--out-json", str(out_json),
                                 "--out-md", str(Path(td) / "out.md")])
                self.assertEqual(rc, 3)
                data = json.loads(out_json.read_text())
                self.assertEqual(data["overall"]["swap_evidence_status"], "UNVERIFIED")

    def test_split_think_tags_via_http_sse(self) -> None:
        def handler(req: Dict[str, Any], idx: int) -> Tuple[List[Tuple[float, Dict[str, Any]]], None]:
            usage = {
                "prompt_tokens": 64,
                "completion_tokens": 24,
                "prompt_tokens_details": {"cached_tokens": 0},
            }
            events = [
                (0.01, _chunk(content="[T")),
                (0.01, _chunk(content="HINK]")),
                (0.02, _chunk(content="deliberating...")),
                (0.02, _chunk(content="[/TH")),
                (0.01, _chunk(content="INK]\n  ")),
                (0.03, _chunk(content="42 is the answer.")),
                (0.00, _chunk(finish_reason="stop", usage=usage)),
            ]
            return events, None

        with _MockSSEServer(handler) as srv:
            res = bench.run_single_benchmark(
                base_url=srv.base_url,
                model=bench.DEFAULT_MODEL,
                prompt="What is the answer?",
                effort="low",
                run_index=0,
                vmstat_path=Path("/nonexistent/vmstat"),
            )

        self.assertEqual(res["parse_mode"], "think_tags")
        self.assertTrue(res["saw_think_open"])
        self.assertTrue(res["saw_think_close"])
        self.assertIsNotNone(res["ttft_first_token_ms"])
        self.assertIsNotNone(res["ttft_first_visible_answer_ms"])
        self.assertGreater(res["ttft_first_visible_answer_ms"], res["ttft_first_token_ms"])
        self.assertEqual(res["visible_answer_chars"], len("42 is the answer."))
        self.assertEqual(res["reasoning_chars"], len("deliberating..."))
        self.assertFalse(res["budget_exhausted_inside_think"])
        self.assertEqual(srv.received_requests[0]["temperature"], 1.0)
        self.assertEqual(srv.received_requests[0]["top_p"], 1.0)
        self.assertEqual(srv.received_requests[0]["min_p"], 0.005)
        self.assertEqual(srv.received_requests[0]["reasoning_effort"], "low")

    def test_reasoning_content_and_tool_calls_modes(self) -> None:
        def handler(req: Dict[str, Any], idx: int) -> Tuple[List[Tuple[float, Dict[str, Any]]], None]:
            if idx == 0:
                events = [
                    (0.01, _chunk(reasoning_content="thinking step 1 ")),
                    (0.04, _chunk(reasoning_content="thinking step 2")),
                    (0.02, _chunk(content="   ")),
                    (0.03, _chunk(content="Visible response")),
                    (0.00, _chunk(finish_reason="stop", usage={"prompt_tokens": 32, "completion_tokens": 16})),
                ]
            else:
                events = [
                    (0.01, _chunk(reasoning_content="need tool")),
                    (0.04, _chunk(tool_calls=[{"index": 0, "id": "call_1", "function": {"name": "lookup", "arguments": "{}"}}])),
                    (0.00, _chunk(finish_reason="tool_calls", usage={"prompt_tokens": 32, "completion_tokens": 10})),
                ]
            return events, None

        with _MockSSEServer(handler) as srv:
            r0 = bench.run_single_benchmark(
                base_url=srv.base_url,
                model=bench.DEFAULT_MODEL,
                prompt="hi",
                effort="low",
                run_index=0,
                vmstat_path=Path("/nonexistent/vmstat"),
            )
            r1 = bench.run_single_benchmark(
                base_url=srv.base_url,
                model=bench.DEFAULT_MODEL,
                prompt="call tool",
                effort="low",
                run_index=1,
                vmstat_path=Path("/nonexistent/vmstat"),
            )

        self.assertEqual(r0["parse_mode"], "reasoning_content")
        self.assertGreater(r0["ttft_first_visible_answer_ms"], r0["ttft_first_token_ms"])
        self.assertEqual(r0["visible_answer_chars"], len("Visible response"))

        self.assertTrue(r1["saw_tool_calls"])
        self.assertIsNotNone(r1["ttft_first_visible_answer_ms"])
        self.assertGreater(r1["ttft_first_visible_answer_ms"], r1["ttft_first_token_ms"])
        self.assertFalse(r1["budget_exhausted_inside_think"])

    def test_budget_exhausted_inside_think_warning(self) -> None:
        def handler(req: Dict[str, Any], idx: int) -> Tuple[List[Tuple[float, Dict[str, Any]]], None]:
            events = [
                (0.01, _chunk(content="[THINK]still thinking when limit hits...")),
                (0.01, _chunk(finish_reason="length", usage={"prompt_tokens": 40, "completion_tokens": 512})),
            ]
            return events, None

        with _MockSSEServer(handler) as srv:
            report = bench.run_benchmark_suite(
                base_url=srv.base_url,
                model=bench.DEFAULT_MODEL,
                prompt="hard problem",
                efforts=["high"],
                runs_per_effort=1,
                max_tokens=512,
                vmstat_path=Path("/nonexistent/vmstat"),
            )

        codes = [w["code"] for w in report["warnings"]]
        self.assertIn("effort_max_tokens_too_low", codes)
        self.assertIn("budget_exhausted_inside_think", codes)
        self.assertEqual(report["overall"]["budget_exhausted_runs"], 1)
        run0 = report["efforts"][0]["runs"][0]
        self.assertTrue(run0["budget_exhausted_inside_think"])
        self.assertIsNone(run0["ttft_first_visible_answer_ms"])
        self.assertEqual(run0["visible_answer_chars"], 0)

    def test_cold_vs_warm_speedup_swap_violation_and_atomic_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            vmstat_file = td_path / "vmstat"
            vmstat_file.write_text("pswpin 10\npswpout 20\npgmajfault 1\n", encoding="utf-8")

            def handler(req: Dict[str, Any], idx: int) -> Tuple[List[Tuple[float, Dict[str, Any]]], Optional[Callable[[], None]]]:
                # Run 0 = cold (slow, 0 cached_tokens); Runs 1,2 = warm (fast, cached_tokens=256)
                is_cold = (idx == 0)
                first_delay = 0.08 if is_cold else 0.01
                vis_delay = 0.04 if is_cold else 0.01
                usage = {
                    "prompt_tokens": 256,
                    "completion_tokens": 32,
                    "prompt_tokens_details": {"cached_tokens": 0 if is_cold else 256},
                }
                events = [
                    (first_delay, _chunk(reasoning_content="brief thought")),
                    (vis_delay, _chunk(content="concise answer")),
                    (0.00, _chunk(finish_reason="stop", usage=usage)),
                ]
                hook = None
                if idx == 2:
                    # Simulate a swap-out during run 3 to verify 0-SSD violation detection
                    def trigger_swap() -> None:
                        vmstat_file.write_text("pswpin 10\npswpout 23\npgmajfault 4\n", encoding="utf-8")

                    hook = trigger_swap
                return events, hook

            out_json = td_path / "nested" / "bench_out.json"
            out_md = td_path / "nested" / "bench_out.md"

            with _MockSSEServer(handler) as srv:
                rc = bench.main(
                    [
                        "--base-url",
                        srv.base_url,
                        "--effort",
                        "low",
                        "--runs",
                        "3",
                        "--top-p",
                        "0.9",
                        "--vmstat-path",
                        str(vmstat_file),
                        "--out-json",
                        str(out_json),
                        "--out-md",
                        str(out_md),
                        "--fail-on-swap",
                    ]
                )

            # Should exit 2 because --fail-on-swap was passed and run 3 had pswpout_delta=3
            self.assertEqual(rc, 2)
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())

            # Verify no leftover temp files from atomic writes
            leftovers = [p.name for p in out_json.parent.iterdir() if p.name.endswith(".tmp")]
            self.assertEqual(leftovers, [])

            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertFalse(data["overall"]["zero_ssd_passed"])
            self.assertEqual(data["overall"]["zero_ssd_violation_count"], 1)

            warn_codes = [w["code"] for w in data["warnings"]]
            self.assertIn("sampling_top_p_override", warn_codes)
            self.assertIn("zero_ssd_swap_violation", warn_codes)

            eff = data["efforts"][0]
            self.assertEqual(eff["num_runs"], 3)
            self.assertGreater(eff["prefix_cache_speedup_first_token"], 1.5)
            self.assertGreater(eff["prefix_cache_speedup_visible_answer"], 1.5)
            self.assertEqual(eff["runs"][0]["phase"], "cold")
            self.assertEqual(eff["runs"][0]["cached_tokens"], 0)
            self.assertEqual(eff["runs"][1]["phase"], "warm")
            self.assertEqual(eff["runs"][1]["cached_tokens"], 256)
            self.assertFalse(eff["runs"][1]["vmstat"]["zero_ssd_violation"])
            self.assertTrue(eff["runs"][2]["vmstat"]["zero_ssd_violation"])
            self.assertEqual(eff["runs"][2]["vmstat"]["pswpout_delta"], 3)

            md = out_md.read_text(encoding="utf-8")
            self.assertIn("NemoChonk-Nano-95B-A7B-Preview", md)
            self.assertIn("Effort Summary (First vs Repeat)", md)
            self.assertIn("zero_ssd_swap_violation", md)
            self.assertIn("sampling_top_p_override", md)


class TestPhase6AnalyticalAndCombinedBench(unittest.TestCase):
    def test_hisparse_host_kv_footprint_suite(self) -> None:
        suite = bench.compute_hisparse_kv_footprint_suite()
        self.assertEqual(suite["upstream_refs"], ["vllm#75369", "vllm#75372"])
        by_label = {row["context_label"]: row for row in suite["scenarios"]}

        self.assertEqual(by_label["80K"]["dense_vram_kv_gib"], 0.45)
        self.assertEqual(by_label["80K"]["hisparse_vram_kv_gib"], 0.23)
        self.assertTrue(by_label["80K"]["fits_rx7800xt_zero_ssd"])

        self.assertEqual(by_label["1M"]["dense_vram_kv_gib"], 5.21)
        self.assertEqual(by_label["1M"]["hisparse_vram_kv_gib"], 1.19)
        self.assertTrue(by_label["1M"]["fits_rx7800xt_zero_ssd"])
        self.assertGreater(by_label["1M"]["vram_reduction_pct"], 75.0)

    def test_draft_lm_head_quant_suite(self) -> None:
        suite = bench.compute_draft_lm_head_quant_suite()
        self.assertEqual(suite["upstream_refs"], ["vllm#75378"])
        self.assertEqual(suite["shape"], [262144, 3072])
        self.assertEqual(suite["projected_tok_s_gain_pct_min"], 8.0)
        self.assertEqual(suite["projected_tok_s_gain_pct_max"], 15.0)

        by_fmt = {row["quant"]: row for row in suite["formats"]}
        self.assertEqual(by_fmt["fp32"]["footprint_mib"], 3072.0)
        self.assertEqual(by_fmt["fp8"]["footprint_mib"], 768.0)
        self.assertEqual(by_fmt["mxfp4"]["footprint_mib"], 408.0)
        self.assertEqual(by_fmt["fp8"]["projected_tok_s_gain_pct_range"][0], 8.0)
        self.assertEqual(by_fmt["mxfp4"]["projected_tok_s_gain_pct_range"][1], 15.0)

    def test_snapshot_prefix_cache_and_mall_64mib_suite(self) -> None:
        suite = bench.compute_snapshot_prefix_and_mall_suite()
        self.assertEqual(suite["upstream_refs"], ["vllm#74749", "vllm#75326"])

        snap = suite["snapshot_prefix_cache"]
        self.assertEqual(snap["mode"], "snapshot")
        self.assertGreaterEqual(len(snap["scenarios"]), 3)
        for row in snap["scenarios"]:
            self.assertGreater(row["snapshot_prefix_hit_rate"], row["standard_prefix_hit_rate"])
            self.assertGreater(row["tokens_saved_per_turn"], 0)

        mall = suite["mall_64mib_hot_experts"]
        self.assertEqual(mall["mall_capacity_mib"], 64.0)
        self.assertGreaterEqual(len(mall["scenarios"]), 4)
        self.assertTrue(any(r["fits_within_64mib_mall"] for r in mall["scenarios"]))
        self.assertTrue(any(not r["fits_within_64mib_mall"] for r in mall["scenarios"]))

    def test_cli_phase6_analytical_hardware_free_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "phase6.json"
            out_md = Path(td) / "phase6.md"
            rc = bench.main(
                [
                    "--mode",
                    "phase6-analytical",
                    "--out-json",
                    str(out_json),
                    "--out-md",
                    str(out_md),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())

            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(data["hardware_free"])
            self.assertEqual(data["schema_version"], "nemochonk_rx7800xt_phase6_bench_v1")
            self.assertIn("hisparse_kv", data)
            self.assertIn("draft_lm_head_quant", data)
            self.assertIn("snapshot_prefix_and_mall", data)

            md = out_md.read_text(encoding="utf-8")
            self.assertIn("vllm#75369/#75372", md)
            self.assertIn("vllm#75378", md)
            self.assertIn("vllm#74749", md)
            self.assertIn("vllm#75326", md)
            self.assertIn("3072.0", md)
            self.assertIn("768.0", md)
            self.assertIn("408.0", md)

    def test_cli_combined_all_mode_with_mock_server(self) -> None:
        def handler(req: Dict[str, Any], idx: int) -> Tuple[List[Tuple[float, Dict[str, Any]]], None]:
            events = [
                (0.005, _chunk(reasoning_content="think")),
                (0.005, _chunk(content="ok")),
                (0.0, _chunk(finish_reason="stop", usage={"prompt_tokens": 16, "completion_tokens": 8})),
            ]
            return events, None

        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "all.json"
            out_md = Path(td) / "all.md"
            with _MockSSEServer(handler) as srv:
                rc = bench.main(
                    [
                        "--mode",
                        "all",
                        "--base-url",
                        srv.base_url,
                        "--effort",
                        "low",
                        "--runs",
                        "1",
                        "--vmstat-path",
                        str(Path(td) / "no_vmstat"),
                        "--out-json",
                        str(out_json),
                        "--out-md",
                        str(out_md),
                    ]
                )
            self.assertEqual(rc, 0)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("efforts", data)
            self.assertIn("phase6_analytical", data)
            self.assertIn("phase7_analytical", data)
            md = out_md.read_text(encoding="utf-8")
            self.assertIn("Phase 6 Analytical Suites", md)
            self.assertIn("Effort Summary (First vs Repeat)", md)




class TestPhase7RooflineAndCrossoverModels(unittest.TestCase):
    def test_fused_gdp_gates_suite_mistral5_21(self) -> None:
        suite = bench.compute_phase7_fused_gdp_gates_suite()
        self.assertEqual(suite["upstream_refs"], ["Mistral5#21"])
        by_c = {row["concurrency"]: row for row in suite["scenarios"]}

        self.assertEqual(by_c[1]["decode_speedup_pct"], 8.0)
        self.assertEqual(by_c[1]["decode_speedup_multiplier"], 1.08)
        self.assertEqual(by_c[4]["decode_speedup_pct"], 5.0)
        self.assertEqual(by_c[4]["decode_speedup_multiplier"], 1.05)
        self.assertEqual(by_c[16]["decode_speedup_pct"], 2.0)
        self.assertEqual(by_c[16]["decode_speedup_multiplier"], 1.02)
        for row in suite["scenarios"]:
            self.assertGreater(row["projected_decode_tok_s"], row["baseline_decode_tok_s"])

    def test_householder3_gdp_decode_suite_mistral5_15(self) -> None:
        suite = bench.compute_phase7_householder3_gdp_suite()
        self.assertEqual(suite["upstream_refs"], ["Mistral5#15"])
        self.assertEqual(suite["batch_size"], 1)
        self.assertTrue(suite["register_resident"])
        self.assertEqual(suite["householder_rank"], 3)
        self.assertEqual(suite["launch_reduction_modes"], ["19->1", "20->1"])
        self.assertEqual(suite["bs1_gdp_speedup_range_x"], [1.91, 3.30])

        reductions = {row["launch_reduction"] for row in suite["profiles"]}
        self.assertIn("19->1", reductions)
        self.assertIn("20->1", reductions)
        speedups = [row["bs1_gdp_speedup_x"] for row in suite["profiles"]]
        self.assertEqual(min(speedups), 1.91)
        self.assertEqual(max(speedups), 3.30)

    def test_zero_bf16_materialization_suite_mistral5_13(self) -> None:
        suite = bench.compute_phase7_zero_bf16_materialization_suite()
        self.assertEqual(suite["upstream_refs"], ["Mistral5#13"])
        self.assertEqual(suite["transient_vram_saved_gib_per_layer"], 3.0)
        self.assertEqual(suite["activation_mode"], "CLAMPED_RELU2_NO_MUL")
        self.assertEqual(suite["cache_layout"], "NORMAL")
        self.assertEqual(suite["rx7800xt_total_vram_gib"], 16.0)
        self.assertFalse(suite["fits_rx7800xt_16gib_before"])
        self.assertTrue(suite["fits_rx7800xt_16gib_after"])
        self.assertTrue(suite["zero_ssd_safe_after"])
        self.assertGreater(suite["vram_headroom_after_gib"], 0.0)

    def test_rdna3_wmma_moe_crossover_and_warmup_suite(self) -> None:
        suite = bench.compute_phase7_rdna3_wmma_moe_crossover_suite()
        self.assertEqual(suite["upstream_refs"], ["vllm#68201", "vllm#69480"])
        self.assertEqual(suite["wmma_tile_shape"], [16, 16, 16])
        self.assertEqual(suite["quant_format"], "W4A16")
        self.assertEqual(suite["skinny_max_m"], 5)
        self.assertEqual(suite["skinny_latency_us"], 65.0)
        self.assertEqual(suite["wmma_min_m"], 16)
        self.assertEqual(suite["wmma_per_moe_speedup_range_x"], [1.3, 6.7])
        self.assertEqual(suite["wmma_ttft_speedup_range_x"], [2.0, 3.7])

        warmup = suite["tile_warmup"]
        self.assertEqual(warmup["first_prefill_stall_ms_before"], 250.0)
        self.assertEqual(warmup["first_prefill_stall_ms_after"], 0.0)
        self.assertEqual(warmup["stall_eliminated_ms"], 250.0)

        by_m = {row["m_tokens"]: row for row in suite["crossover_sweep"]}
        for m in (1, 2, 4, 5):
            self.assertEqual(by_m[m]["selected_kernel"], "skinny_w4a16_gemv")
            self.assertEqual(by_m[m]["optimized_moe_us"], 65.0)
        for m in (16, 32, 64, 128, 256):
            self.assertEqual(by_m[m]["selected_kernel"], "wmma_16x16x16_w4a16")
            self.assertGreaterEqual(by_m[m]["per_moe_speedup_x"], 1.3)
            self.assertLessEqual(by_m[m]["per_moe_speedup_x"], 6.7)
            self.assertGreaterEqual(by_m[m]["ttft_speedup_x"], 2.0)
            self.assertLessEqual(by_m[m]["ttft_speedup_x"], 3.7)

    def test_cli_phase7_analytical_and_all_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "phase7.json"
            out_md = Path(td) / "phase7.md"
            rc = bench.main(
                [
                    "--mode",
                    "phase7-analytical",
                    "--out-json",
                    str(out_json),
                    "--out-md",
                    str(out_md),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())

            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(data["hardware_free"])
            self.assertEqual(data["schema_version"], "nemochonk_rx7800xt_phase7_bench_v1")
            self.assertEqual(
                data["upstream_refs"],
                ["Mistral5#21", "Mistral5#15", "Mistral5#13", "vllm#68201", "vllm#69480"],
            )
            self.assertIn("fused_gdp_gates", data)
            self.assertIn("householder3_gdp_decode", data)
            self.assertIn("zero_bf16_materialization", data)
            self.assertIn("rdna3_wmma_moe_crossover", data)

            md = out_md.read_text(encoding="utf-8")
            self.assertIn("Mistral5#21", md)
            self.assertIn("Mistral5#15", md)
            self.assertIn("Mistral5#13", md)
            self.assertIn("vllm#68201", md)
            self.assertIn("vllm#69480", md)
            self.assertIn("CLAMPED_RELU2_NO_MUL", md)
            self.assertIn("NORMAL", md)
            self.assertIn("250 ms", md)


class TestDay0LiveRunnerMockEndToEnd(unittest.TestCase):
    def test_day0_runner_mock_full_4_scenarios_probes_and_json_out(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            vmstat_file = td_path / "vmstat"
            vmstat_file.write_text("pswpin 42\npswpout 99\npgmajfault 3\n", encoding="utf-8")
            out_json = td_path / "day0_summary.json"

            rc = day0_runner.main(
                [
                    "--mock",
                    "--vmstat-path",
                    str(vmstat_file),
                    "--json-out",
                    str(out_json),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.is_file())

            report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(report["schema_version"], "nemochonk_day0_live_runner_v1")
            self.assertEqual(report["mode"], "mock")
            self.assertTrue(report["overall"]["passed"])
            self.assertTrue(report["overall"]["all_probes_passed"])
            self.assertTrue(report["overall"]["all_scenarios_passed"])
            self.assertTrue(report["overall"]["zero_ssd_passed"])

            # Verify /health, /v1/status, /v1/models probes
            probes = report["probes"]
            self.assertTrue(probes["health"]["validated"])
            self.assertEqual(probes["health"]["body"]["status"], "ok")
            self.assertTrue(probes["status"]["validated"])
            self.assertTrue(probes["status"]["body"]["ready"])
            self.assertTrue(probes["status"]["body"]["zero_ssd_feasible"])
            self.assertTrue(probes["models"]["validated"])
            self.assertEqual(probes["models"]["body"]["data"][0]["id"], day0_runner.DEFAULT_MODEL)

            # Verify all 4 scenarios
            by_id = {sc["id"]: sc for sc in report["scenarios"]}
            self.assertEqual(
                set(by_id.keys()),
                {"japanese_prose", "code_generation", "tool_calling_json", "long_context_dual_ttft"},
            )
            for sc in report["scenarios"]:
                self.assertTrue(sc["passed"], f"Scenario {sc['id']} failed: {sc['reason']}")
                self.assertFalse(sc["zero_ssd_violation"])
                self.assertGreater(sc["total_tokens"], 0)
                self.assertIsNotNone(sc["decode_tok_s"])

            # Verify tool-calling scenario parsed a tool call
            self.assertEqual(by_id["tool_calling_json"]["tool_call_count"], 1)

            # Verify 8K+ long-context dual-TTFT cold vs warm SnapshotPrefixCache speedup
            lc = by_id["long_context_dual_ttft"]
            self.assertGreaterEqual(lc["estimated_prompt_tokens"], 8192)
            self.assertGreater(lc["cold_ttft_first_token_ms"], lc["warm_ttft_first_token_ms"])
            self.assertGreater(lc["prefix_cache_speedup_first_token"], 1.5)
            self.assertGreaterEqual(lc["warm_cached_tokens"], 8192)

            # Verify 0-SSD /proc/vmstat delta == 0
            vm = report["vmstat_overall"]
            self.assertTrue(vm["available"])
            self.assertEqual(vm["pswpin_delta"], 0)
            self.assertEqual(vm["pswpout_delta"], 0)
            self.assertFalse(vm["zero_ssd_violation"])
            self.assertEqual(vm["status"], "PASS")

            # Verify human-readable table output contains all key sections
            table = day0_runner.render_human_table(report)
            self.assertIn("/v1/status", table)
            self.assertIn("Japanese Prose", table)
            self.assertIn("Code Generation", table)
            self.assertIn("Tool-Calling JSON", table)
            self.assertIn("Long-Context (8K+) Dual-TTFT", table)
            self.assertIn("Overall Verdict: PASS", table)

    def test_day0_runner_detects_zero_ssd_swap_violation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vmstat_file = Path(td) / "vmstat"
            vmstat_file.write_text("pswpin 10\npswpout 20\npgmajfault 0\n", encoding="utf-8")

            before = day0_runner.read_vmstat_counters(vmstat_file)
            vmstat_file.write_text("pswpin 11\npswpout 22\npgmajfault 3\n", encoding="utf-8")
            after = day0_runner.read_vmstat_counters(vmstat_file)
            delta = day0_runner.compute_vmstat_delta(before, after)

            self.assertTrue(delta["available"])
            self.assertEqual(delta["pswpin_delta"], 1)
            self.assertEqual(delta["pswpout_delta"], 2)
            self.assertTrue(delta["zero_ssd_violation"])
            self.assertEqual(delta["status"], "VIOLATION")


if __name__ == "__main__":
    unittest.main()
