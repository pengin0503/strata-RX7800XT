"""Invariants for R53 Stream 8: model/quant-agnostic optimization of structured output,
loop guard, MCP dispatch, and context compression.
"""
from __future__ import annotations

import os
import py_compile
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

_ROOT = Path(os.environ.get("STRATA_WORK_ROOT", str(Path(__file__).resolve().parents[1])))
_TERMINAL_DIR = str(_ROOT / "terminal")
if _TERMINAL_DIR not in sys.path:
    sys.path.insert(0, _TERMINAL_DIR)

from serve import context_compress, loop_guard, mcp, structured  # noqa: E402


class TestStream8SyntaxInvariants(unittest.TestCase):
    def test_py_compile_all_owned_modules(self):
        serve_dir = _ROOT / "terminal" / "serve"
        for name in ("structured.py", "loop_guard.py", "mcp.py", "context_compress.py"):
            path = serve_dir / name
            self.assertTrue(path.is_file(), f"missing {path}")
            py_compile.compile(str(path), doraise=True)


class TestStructuredOutputInvariants(unittest.TestCase):
    def test_repair_latex_escapes_edge_cases(self):
        # Fast path: no backslashes
        plain = '{"text":"hello world"}'
        self.assertIs(structured.repair_latex_escapes(plain), plain)
        # Valid JSON escapes preserved, LaTeX escapes doubled, pairs skipped
        src = r'{"a":"\alpha","b":"\\alpha","c":"\\\alpha","d":"\n\t\"\/","e":"\u03b1","f":"\u03bG","g":"\\"}'
        got = structured.repair_latex_escapes(src)
        want = r'{"a":"\\alpha","b":"\\alpha","c":"\\\\alpha","d":"\n\t\"\/","e":"\u03b1","f":"\\u03bG","g":"\\"}'
        self.assertEqual(got, want)
        # Trailing lone backslash
        self.assertEqual(structured.repair_latex_escapes("abc\\"), "abc\\\\")

    def test_extract_json_edge_cases(self):
        self.assertEqual(structured.extract_json(""), "")
        self.assertEqual(structured.extract_json('```json\n{"a": 1}\n```'), '{"a": 1}')
        self.assertEqual(structured.extract_json('Here is it: {"k": "v}still"} trailing'), '{"k": "v}still"}')
        self.assertEqual(structured.extract_json(r'{"k": "escaped \" } quote"} extra'), r'{"k": "escaped \" } quote"}')
        # Unclosed string containing } and trailing backslash must not close outer object early
        unclosed = '{"a": "unclosed }\\'
        self.assertEqual(structured.extract_json(unclosed), unclosed)
        # Array before object preserved when wrapping the object
        self.assertEqual(structured.extract_json('prefix [1, {"a": 1}] tail'), '[1, {"a": 1}]')

    def test_prepare_format_caches_schema_and_json_object_fast_path(self):
        msgs, v1 = structured.prepare_format({"type": "json_object"}, [{"role": "user", "content": "hi"}])
        _, v2 = structured.prepare_format({"type": "json_object"}, [{"role": "user", "content": "hi"}], with_tools=True)
        self.assertIs(v1, structured._OBJECT_ONLY)
        self.assertIs(v2, structured._OBJECT_ONLY)
        self.assertEqual(msgs[0]["role"], "system")

        schema = {
            "type": "object",
            "properties": {"answer": {"type": "string"}, "score": {"type": "integer"}},
            "required": ["answer"],
            "additionalProperties": False,
        }
        rf = {"type": "json_schema", "json_schema": {"name": "resp", "schema": schema}}
        _, sv1 = structured.prepare_format(rf, [{"role": "user", "content": "q"}])
        _, sv2 = structured.prepare_format(rf, [{"role": "user", "content": "q2"}])
        self.assertIs(sv1, sv2)

        # Validated JSON + repair_latex_escapes + error checks
        rf_repair = {**rf, "repair_latex_escapes": True}
        _, rv = structured.prepare_format(rf_repair, [{"role": "user", "content": "q"}])
        self.assertEqual(structured.validated_json(r'{"answer":"\alpha"}', rv, "stop"), r'{"answer":"\\alpha"}')
        with self.assertRaises(structured.StructuredOutputError):
            structured.validated_json('{"answer":"a","answer":"b"}', sv1, "stop")
        with self.assertRaises(structured.StructuredOutputError):
            structured.validated_json('{"answer":"a"}', sv1, "length")


class TestLoopGuardInvariants(unittest.TestCase):
    def test_need_table_cache_and_detector_boundaries(self):
        d1 = loop_guard.LoopDetector()
        d2 = loop_guard.LoopDetector()
        self.assertIs(d1.need, d2.need)
        self.assertIs(d1.need_think, d2.need_think)

        # Short periodic block triggers in answer mode
        block = list(range(100, 112))  # period = 12
        det = loop_guard.LoopDetector()
        hit = None
        for _ in range(12):
            for tok in block:
                hit = det.push(tok, thinking=False)
                if hit is not None:
                    break
            if hit is not None:
                break
        self.assertIsNotNone(hit)
        self.assertEqual(hit.period, 12)
        self.assertGreaterEqual(hit.repeats + hit.period, loop_guard.MIN_SPAN)

        # Thinking requires more repeats than answer
        det_think = loop_guard.LoopDetector()
        ans_steps = sum(1 for _ in range(hit.repeats + hit.period))
        think_hit = None
        for idx in range(ans_steps):
            think_hit = det_think.push(block[idx % len(block)], thinking=True)
            if think_hit is not None:
                break
        self.assertIsNone(think_hit)

    def test_scan_rewind_and_tool_safe_tie_breaking(self):
        vocab = {
            1: "<think>",
            2: "plan ",
            3: "<|end_message|>",
            4: "<tool_call>",
            5: "</tool_call>",
            6: "to=functions.search",
            7: "<|call|>",
            8: "hello ",
        }

        def make_pieces():
            return lambda tid: vocab.get(tid, "")

        g = loop_guard.ToolSafeGuard(in_think=False, pieces=make_pieces)
        # Enter thinking, then enter tool inside thinking, then <|end_message|> must close thinking first (tie-break)
        for tok in (1, 2, 4, 2):
            g.follow(tok)
        self.assertTrue(g.in_think)
        self.assertTrue(g.in_tool)
        g.follow(3)  # <|end_message|> matches both think_close and tool_close at same start(); think wins
        self.assertFalse(g.in_think)
        self.assertTrue(g.in_tool)
        g.follow(5)
        self.assertFalse(g.in_tool)

        # Rewind bulk scan matches incremental follow state
        seq = [1, 2, 4, 2, 3, 5, 6, 8, 7]
        g_inc = loop_guard.ToolSafeGuard(in_think=False, pieces=make_pieces)
        for tok in seq:
            g_inc.follow(tok)
        g_rew = loop_guard.ToolSafeGuard(in_think=False, pieces=make_pieces)
        g_rew.rewind(seq)
        self.assertEqual((g_rew.in_think, g_rew.in_tool, g_rew.tail), (g_inc.in_think, g_inc.in_tool, g_inc.tail))

    def test_held_stream_heartbeats_stop_and_drop(self):
        det = loop_guard.LoopDetector(p_min=4, p_max=32, min_span=16, reps_short=3, reps_long=3, short_below=8)
        guard = loop_guard.LoopGuard(detector=det)
        tokens = [None, 1, 2, 3, 4] * 10
        hs = loop_guard.HeldStream(guard, iter(tokens), stop_ids={999}, written=0)
        emitted = list(hs)
        self.assertIsNotNone(hs.act)
        self.assertTrue(hs.finished)
        self.assertIn(None, emitted)
        self.assertEqual(hs.act.period, 4)


class TestContextCompressInvariants(unittest.TestCase):
    def test_compact_json_skips_bracketed_logs_and_compacts_table(self):
        log_like = "[INFO] boot sequence started\n" + ("line of log output\n" * 40)
        self.assertEqual(context_compress._compact_json(log_like), log_like)

        rows = [{"id": i, "name": f"item_{i}", "ok": True} for i in range(10)]
        pretty = context_compress.json.dumps(rows, indent=2)
        compacted = context_compress._compact_json(pretty)
        self.assertTrue(compacted.startswith("[10 items: id\tname\tok]\n"))
        self.assertLess(len(compacted), len(pretty))

    def test_html_log_and_ascii_token_estimation(self):
        non_html = "plain text without tags " * 300
        self.assertIsNone(context_compress._compress_html(non_html))

        html = "<!DOCTYPE html><html><body><script>var x=1;</script><div>Hello   World</div></body></html>"
        extracted = context_compress._compress_html(html)
        self.assertIsNotNone(extracted)
        self.assertIn("Hello World", extracted)
        self.assertNotIn("var x=1", extracted)

        # Early-exit non-log lines
        plain_lines = [f"plain prose line {i}" for i in range(100)]
        self.assertIsNone(context_compress._compress_log(plain_lines))

        # Dense log with an error keeps error neighborhood
        log_lines = [f"2026-12-17 10:00:{i % 60:02d} info step {i}" for i in range(120)]
        log_lines[60] = "2026-12-17 10:01:00 error: disk failed"
        comp_log = context_compress._compress_log(log_lines)
        self.assertIsNotNone(comp_log)
        self.assertIn("error: disk failed", comp_log)
        self.assertIn("lines omitted", comp_log)

        # ASCII fast path matches UTF-8 formula exactly
        for sample in ("", "a", "hello world 12345", "日本語のテスト文字列🚀"):
            expected = 0 if not sample else max(1, (len(sample.encode("utf-8", errors="replace")) + 2) // 3)
            self.assertEqual(context_compress._estimate_text_tokens(sample), expected)

    def test_auto_watermark_determinism_and_excluded_tools(self):
        big_out = "\n".join(f"2026-12-17 12:00:{i % 60:02d} info item {i} payload " + ("x" * 60) for i in range(100))
        msgs = [
            {"role": "user", "content": "u" * 300},
            {"role": "assistant", "tool_calls": [{"_call_id": "c1", "function": {"name": "fs__read_file"}}]},
            {"role": "tool", "_call_id": "c1", "content": big_out},
            {"role": "assistant", "tool_calls": [{"_call_id": "c2", "function": {"name": "shell__run"}}]},
            {"role": "tool", "_call_id": "c2", "content": big_out},
        ]
        out, stats = context_compress.compress_messages(msgs, {"mode": "tool"})
        self.assertTrue(stats["applied"])
        self.assertEqual(out[2]["content"], big_out)  # excluded via __read_file suffix
        self.assertLess(len(out[4]["content"]), len(big_out))


class TestMcpDispatchInvariants(unittest.TestCase):
    def test_route_and_template_tool_caching_and_invalidation(self):
        hub = mcp.McpHub({"srv.a": {"command": "echo"}})
        srv = hub.servers["srv.a"]
        srv.status = "ready"
        srv.tools = [
            {"name": "run-cmd", "description": "run", "inputSchema": {"type": "object", "properties": {}}},
            {"name": "run cmd", "description": "dup", "inputSchema": {"type": "object", "properties": {}}},
        ]
        r1 = hub.routes()
        r2 = hub.routes()
        self.assertIs(r1, r2)  # cache hit returns same dict
        self.assertEqual(sorted(r1.keys()), ["srv_a__run-cmd", "srv_a__run_cmd"])

        t_all = hub.template_tools()
        t_excl = hub.template_tools(exclude=["srv_a__run-cmd"])
        self.assertEqual(len(t_all), 2)
        self.assertEqual([t["name"] for t in t_excl], ["srv_a__run_cmd"])

        # Mutating returned dict must not corrupt cache
        t_all[0]["description"] = "mutated"
        self.assertEqual(hub.template_tools()[0]["description"], "run")

        # Replacing server.tools invalidates cache
        srv.tools = [{"name": "ping", "description": "p"}]
        r3 = hub.routes()
        self.assertIsNot(r3, r1)
        self.assertEqual(list(r3.keys()), ["srv_a__ping"])

        st = hub.status()
        self.assertEqual(st["tools"], 1)
        self.assertEqual(st["servers"][0]["tools"][0]["name"], "srv_a__ping")

    def test_hub_call_truncation_errors_and_wait_fast_paths(self):
        hub = mcp.McpHub({"s": {"command": "echo"}}, settings={"max_result_chars": 20})
        srv = hub.servers["s"]
        srv.status = "ready"
        srv.tools = [{"name": "echo", "description": "e"}]

        with mock.patch.object(srv, "call", return_value={"content": [{"type": "text", "text": "x" * 50}]}):
            res = hub.call("s__echo", {"k": 1})
        self.assertTrue(res["ok"])
        self.assertTrue(res["truncated"])
        self.assertEqual(res["chars"], 50)
        self.assertIn("truncated", res["text"])

        missing = hub.call("s__unknown", {})
        self.assertFalse(missing["ok"])
        self.assertTrue(missing["text"].startswith("error:"))

        # _wait fast path (cancel=None) and cancel path
        slot = mcp._Slot()
        slot.msg = {"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}
        slot.done.set()
        self.assertEqual(mcp._wait(slot, 1.0, None, "test"), {"ok": True})

        empty_slot = mcp._Slot()
        with self.assertRaises(mcp.McpTimeout):
            mcp._wait(empty_slot, 0.02, None, "test")

        ev = threading.Event()
        ev.set()
        with self.assertRaises(mcp.McpCancelled):
            mcp._wait(empty_slot, 1.0, ev, "test")

        # HttpTransport header control-char guard
        with self.assertRaises(mcp.McpError):
            mcp.HttpTransport("h", {"url": "http://127.0.0.1:9999/mcp", "headers": {"X-Bad": "a\r\nb"}})
        t = mcp.HttpTransport("h", {"url": "http://127.0.0.1:9999/mcp", "headers": {"X-Ok": "1"}})
        self.assertEqual(t._headers()["X-Ok"], "1")


if __name__ == "__main__":
    unittest.main()
