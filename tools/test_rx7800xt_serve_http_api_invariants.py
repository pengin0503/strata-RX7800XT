#!/usr/bin/env python3
"""R53 Stream 7 invariants: model-agnostic & quant-agnostic HTTP/Chat/Sampling/Responses streaming paths."""
from __future__ import annotations

import io
import json
import os
import py_compile
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace


def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    return here.parent.parent


REPO_ROOT = _find_repo_root()
TERMINAL_DIR = REPO_ROOT / "terminal"
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve import responses as responses_mod  # noqa: E402
from serve.frontend import Event, ToolCall  # noqa: E402
from serve.server_parts import chat_api, http_api, http_sampling  # noqa: E402


OWNED_FILES = (
    REPO_ROOT / "terminal/serve/server_parts/chat_api.py",
    REPO_ROOT / "terminal/serve/server_parts/http_api.py",
    REPO_ROOT / "terminal/serve/server_parts/http_sampling.py",
    REPO_ROOT / "terminal/serve/responses.py",
)


class TestSyntaxAndStaticInvariants(unittest.TestCase):
    def test_py_compile_all_owned_files(self) -> None:
        for path in OWNED_FILES:
            self.assertTrue(path.is_file(), f"Missing owned file: {path}")
            py_compile.compile(str(path), doraise=True)

    def test_http_api_hot_path_invariants(self) -> None:
        src = (REPO_ROOT / "terminal/serve/server_parts/http_api.py").read_text(encoding="utf-8")
        self.assertIn("_SSE_JSON_ENCODER = json.JSONEncoder(", src)
        self.assertIn("_SSE_EVENT_PREFIX_CACHE", src)
        self.assertIn("_ANTHROPIC_ERROR_TYPES = {", src)
        self.assertIn("_ASCII_HOST_RE = re.compile(", src)
        self.assertIn("def _reject_json_constant(", src)
        self.assertNotIn("lambda c: (_ for _ in ()).throw(", src)
        # format_sse_frame must use prebuilt encoder rather than per-token json.dumps(...)
        fn_body = src.split("def format_sse_frame(", 1)[1].split("class _CoalescingSseWfile:", 1)[0]
        self.assertIn("_SSE_JSON_ENCODE(", fn_body)
        self.assertNotIn("json.dumps(", fn_body)

    def test_responses_hot_path_invariants(self) -> None:
        src = (REPO_ROOT / "terminal/serve/responses.py").read_text(encoding="utf-8")
        self.assertIn("_JSON_ENCODE = json.JSONEncoder(ensure_ascii=False).encode", src)
        self.assertIn("_JSON_STRICT_ENCODE = json.JSONEncoder(allow_nan=False).encode", src)
        self.assertIn("def _clone_json_value(", src)
        self.assertNotIn("io.StringIO()", src)
        self.assertIn("self._output_index", src)
        asm_body = src.split("class Assembler:", 1)[1]
        self.assertNotIn("copy.deepcopy(", asm_body)
        self.assertNotIn("json.dumps(", asm_body)

    def test_http_sampling_and_chat_api_invariants(self) -> None:
        samp_src = (REPO_ROOT / "terminal/serve/server_parts/http_sampling.py").read_text(encoding="utf-8")
        self.assertIn("_REQUEST_SAMPLING_FIELDS = (", samp_src)
        self.assertIn("_HISTORY_OUTPUT_TYPES = frozenset(", samp_src)
        self.assertIn("_HISTORY_CALL_TYPES = frozenset(", samp_src)
        self.assertIn("_TRACK14_HARD_LOCKS = (", samp_src)
        chat_src = (REPO_ROOT / "terminal/serve/server_parts/chat_api.py").read_text(encoding="utf-8")
        self.assertIn("cur_block = None", chat_src)
        self.assertIn("cur_buf = None", chat_src)


class TestHttpApiSseAndGuards(unittest.TestCase):
    def test_format_sse_frame_wire_parity(self) -> None:
        payload = {"id": "chatcmpl-1", "delta": {"content": "こんにちは🚀"}, "n": 42}
        expected_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.assertEqual(http_api.format_sse_frame(payload), b"data: " + expected_json + b"\n\n")
        self.assertEqual(
            http_api.format_sse_frame(payload, event="content_block_delta"),
            b"event: content_block_delta\ndata: " + expected_json + b"\n\n",
        )
        self.assertEqual(
            http_api.format_sse_frame(payload, event="custom.stream.event"),
            b"event: custom.stream.event\ndata: " + expected_json + b"\n\n",
        )
        self.assertEqual(http_api.format_sse_frame("[DONE]"), b"data: [DONE]\n\n")
        self.assertEqual(http_api.format_sse_frame(b"raw-bytes"), b"data: raw-bytes\n\n")
        self.assertEqual(http_api.format_sse_frame(bytearray(b"raw-ba")), b"data: raw-ba\n\n")

    def test_coalescing_sse_wfile_ttft_coalescing_and_terminal_flush(self) -> None:
        writes: list[bytes] = []

        class _PartialSink:
            def __init__(self, cap: int = 1024):
                self.cap = cap
                self.flushes = 0

            def write(self, data):
                chunk = bytes(data[: self.cap])
                writes.append(chunk)
                return len(chunk)

            def flush(self):
                self.flushes += 1

            def close(self):
                pass

        sink = _PartialSink(cap=1024)
        w = http_api._CoalescingSseWfile(sink, interval_s=10.0, max_bytes=4096)
        # First frame flushes immediately (0ms TTFT overhead)
        f1 = http_api.format_sse_frame({"i": 1})
        self.assertEqual(w.write(f1), len(f1))
        self.assertEqual(b"".join(writes), f1)
        self.assertEqual(sink.flushes, 1)

        # Second & third normal frames coalesce within interval
        f2 = http_api.format_sse_frame({"i": 2})
        f3 = http_api.format_sse_frame({"i": 3})
        w.write(f2)
        w.write(memoryview(f3))
        self.assertEqual(sink.flushes, 1)

        # Terminal marker split across writes triggers immediate drain
        w.write(b"data: [DO")
        self.assertEqual(sink.flushes, 1)
        w.write(b"NE]\n\n")
        self.assertEqual(sink.flushes, 2)
        self.assertEqual(b"".join(writes), f1 + f2 + f3 + b"data: [DONE]\n\n")

        # Named terminal event triggers immediate drain
        ev_done = http_api.format_sse_frame({"type": "response.completed"}, event="response.completed")
        w.write(ev_done)
        self.assertEqual(sink.flushes, 3)

        # Partial write sink drains cleanly without losing or duplicating bytes
        writes.clear()
        small_sink = _PartialSink(cap=7)
        w2 = http_api._CoalescingSseWfile(small_sink, interval_s=0.0, max_bytes=4096)
        frame = http_api.format_sse_frame({"text": "abcdefghijklmnopqrstuvwxyz"})
        w2.write(frame)
        self.assertEqual(b"".join(writes), frame)

    def test_host_name_and_guards_parity(self) -> None:
        self.assertEqual(http_api.host_name("LocalHost:8080"), "localhost")
        self.assertEqual(http_api.host_name("[::1]:8095"), "::1")
        self.assertEqual(http_api.host_name("127.0.0.1:8080"), "127.0.0.1")
        self.assertEqual(http_api.host_name("bad host!"), "")
        self.assertTrue(http_api.host_allowed("localhost:8080", ()))
        self.assertTrue(http_api.host_allowed("sub.localhost:8080", ()))
        self.assertTrue(http_api.host_allowed("127.0.0.1:8080", ()))
        self.assertFalse(http_api.host_allowed("evil.example.com", ()))
        self.assertTrue(http_api.host_allowed("a.example.com", (".example.com",)))
        self.assertEqual(http_api.anthropic_error_type(401, None), "authentication_error")
        self.assertEqual(http_api.anthropic_error_type(503, "server_error"), "server_error")
        self.assertEqual(http_api.anthropic_error_type(400, None), "invalid_request_error")
        self.assertEqual(http_api.sse_flush_interval_s({"STRATA_SSE_FLUSH_MS": "12.5"}), 0.0125)
        self.assertEqual(http_api.sse_flush_interval_s({"STRATA_SSE_FLUSH_MS": "9999"}), 0.25)
        self.assertEqual(http_api.sse_flush_interval_s({"STRATA_SSE_FLUSH_MS": ""}), 0.0)


class TestChatApiCollectorsAndLogprobs(unittest.TestCase):
    def test_openai_collect_streaming_and_tool_calls(self) -> None:
        chunks = [
            None,
            {
                "id": "chatcmpl-x", "created": 100, "model": "m",
                "choices": [{"index": 0, "delta": {"reasoning_content": "plan "}, "finish_reason": None,
                             "logprobs": {"reasoning_content": [{"token": "plan ", "logprob": -0.1}]}}],
                "usage": None,
            },
            {
                "id": "chatcmpl-x", "created": 100, "model": "m",
                "choices": [{"index": 0, "delta": {"reasoning_content": "step"}, "finish_reason": None}],
                "usage": None,
            },
            {
                "id": "chatcmpl-x", "created": 100, "model": "m",
                "choices": [{"index": 0, "delta": {
                    "tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "read_", "arguments": '{"path":'}}]
                }, "finish_reason": None}],
                "usage": None,
            },
            {
                "id": "chatcmpl-x", "created": 100, "model": "m",
                "choices": [{"index": 0, "delta": {
                    "tool_calls": [{"index": 0, "function": {"name": "file", "arguments": '"/tmp/a"}'}}]
                }, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
                "timings": {"tok_per_s": 120.0},
            },
        ]
        out = chat_api.openai_collect(chunks)
        msg = out["choices"][0]["message"]
        self.assertIsNone(msg["content"])
        self.assertEqual(msg["reasoning_content"], "plan step")
        self.assertEqual(len(msg["tool_calls"]), 1)
        self.assertEqual(msg["tool_calls"][0]["id"], "call_1")
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "read_file")
        self.assertEqual(msg["tool_calls"][0]["function"]["arguments"], '{"path":"/tmp/a"}')
        self.assertEqual(out["choices"][0]["logprobs"]["reasoning_content"][0]["token"], "plan ")
        self.assertEqual(out["timings"]["tok_per_s"], 120.0)

    def test_anthropic_collect_streaming_and_dedup(self) -> None:
        events = [
            None,
            ("message_start", {"message": {"id": "msg_1", "type": "message", "role": "assistant", "usage": {"input_tokens": 3}}}),
            ("content_block_start", {"content_block": {"type": "thinking", "thinking": ""}}),
            ("content_block_delta", {"delta": {"type": "thinking_delta", "thinking": "hmm "}}),
            ("content_block_delta", {"delta": {"type": "thinking_delta", "thinking": "ok"}}),
            ("content_block_stop", {}),
            ("content_block_start", {"content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"delta": {"type": "text_delta", "text": "Hello "}}),
            ("content_block_delta", {"delta": {"type": "text_delta", "text": "world"}}),
            ("content_block_stop", {}),
            ("content_block_start", {"content_block": {"type": "tool_use", "id": "tu_1", "name": "ls", "input": {}}}),
            ("content_block_delta", {"delta": {"type": "input_json_delta", "partial_json": '{"dir":'}}),
            ("content_block_delta", {"delta": {"type": "input_json_delta", "partial_json": '"."}'}}),
            ("content_block_stop", {}),
            ("message_delta", {"delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 9}}),
        ]
        msg = chat_api.anthropic_collect(events)
        self.assertEqual(len(msg["content"]), 3)
        self.assertEqual(msg["content"][0]["thinking"], "hmm ok")
        self.assertEqual(msg["content"][1]["text"], "Hello world")
        self.assertEqual(msg["content"][2]["input"], {"dir": "."})
        self.assertEqual(msg["stop_reason"], "tool_use")
        self.assertEqual(msg["usage"], {"input_tokens": 3, "output_tokens": 9})

    def test_logprob_entries_take_spell_and_renormalise(self) -> None:
        class _Tok:
            def token_bytes(self, t: int) -> bytes:
                return {1: b"he", 2: b"llo", 3: b"!"}[t]

        owner = threading.Event()
        lines = chat_api.LPLines(owner=owner)
        lines.append((1, "LP -0.5 2:-1.5 3:-2.5"))
        lines.append((99, "LP -0.1"))  # stop id, ignored
        lines.append((2, "LP nan 1:-1.0"))  # non-finite, ignored
        lines.append((2, "LP -0.2 1:-1.2"))
        eng = SimpleNamespace(lp_lines=lines)
        svc = SimpleNamespace(tok=_Tok(), stop_ids={99})
        lp = chat_api.LogprobEntries(svc, allowed=(1, 2), owner=owner)
        entries = lp.spell(eng, "he")
        self.assertEqual([e["token"] for e in entries], ["he"])
        # Renormalised over allowed {1, 2}
        top_tokens = {e["token"] for e in entries[0]["top_logprobs"]}
        self.assertEqual(top_tokens, {"he", "llo"})
        entries2 = lp.spell(eng, "llo")
        self.assertEqual([e["token"] for e in entries2], ["llo"])


class TestResponsesAssemblerAndInput(unittest.TestCase):
    def test_assembler_streaming_snapshot_and_collect_parity(self) -> None:
        req = {
            "instructions": "be concise",
            "tools": [{"type": "function", "name": "calc", "parameters": {"type": "object", "properties": {}}}],
            "metadata": {"k": "v"},
        }
        asm = responses_mod.Assembler(req, "test-model", 12, {"calc": (None, "calc", "function")}, encrypted=True)
        events = []
        events.extend(asm.start())
        events.extend(asm.feed(Event("reasoning", text="step 1 ")))
        events.extend(asm.feed(Event("reasoning", text="step 2")))
        ka = asm.in_progress()
        events.append(ka)
        # Mutating snapshot must not corrupt assembler state
        ka["response"]["output"][0]["content"][0]["text"] = "MUTATED"
        events.extend(asm.feed(Event("content", text="Answer: ")))
        events.extend(asm.feed(Event("content", text="42")))
        call = ToolCall(id="call_42", name="calc", arguments={"expr": "6*7"})
        events.extend(asm.feed(Event("tool_start", call=call)))
        events.extend(asm.feed(Event("tool_args", call=call, text='{"expr":')))
        events.extend(asm.feed(Event("tool_args", call=call, text='"6*7"}')))
        events.extend(asm.feed(Event("tool_call", call=call)))
        events.extend(asm.finish({"finish": "stop", "tokens": 20, "reused": 4, "reasoning_tokens": 5}))

        # Sequence numbers must be strictly consecutive from 0
        self.assertEqual([e["sequence_number"] for e in events], list(range(len(events))))
        final = responses_mod.collect(events)
        self.assertEqual(final["status"], "completed")
        self.assertEqual(len(final["output"]), 3)
        self.assertEqual(final["output"][0]["content"][0]["text"], "step 1 step 2")
        self.assertTrue(final["output"][0]["encrypted_content"].startswith(responses_mod.ENCRYPTED_PREFIX))
        self.assertEqual(final["output"][1]["content"][0]["text"], "Answer: 42")
        self.assertEqual(final["output"][2]["arguments"], '{"expr":"6*7"}')
        self.assertEqual(final["output"][2]["status"], "completed")

    def test_client_found_tools_dedup_and_order(self) -> None:
        req = {
            "input": [
                {"type": "tool_search_output", "tools": [
                    {"type": "function", "name": "alpha", "description": "first"},
                    {"type": "function", "name": "beta", "description": "second"},
                ]},
                {"type": "tool_search_output", "tools": [
                    {"type": "function", "name": "alpha", "description": "dup"},
                    {"type": "function", "name": "gamma", "description": "third"},
                ]},
            ]
        }
        tools, names = responses_mod.client_found_tools(req)
        self.assertEqual([t["name"] for t in tools], ["alpha", "beta", "gamma"])
        self.assertEqual(tools[0]["description"], "first")
        self.assertEqual(set(names.keys()), {"alpha", "beta", "gamma"})


class TestHttpSamplingParity(unittest.TestCase):
    def test_check_request_sampling_and_aliases(self) -> None:
        req = {"temperature": "0.75", "repeat_penalty": 1.1, "repeat_last_n": 64, "seed": "123456789012345678901"}
        http_sampling.check_request_sampling(req)
        self.assertEqual(req["temperature"], 0.75)
        self.assertEqual(req["repetition_penalty"], 1.1)
        self.assertEqual(req["penalty_last_n"], 64)
        self.assertEqual(req["seed"], 123456789012345678901)

        for bad in ({"temperature": True}, {"temperature": float("nan")}, {"top_k": 4.5}, {"seed": "1.5"}):
            with self.assertRaises(ValueError):
                http_sampling.check_request_sampling(dict(bad))

    def test_track14_options_fast_path_and_hard_locks(self) -> None:
        self.assertEqual(http_sampling.extract_mix_track1_4_request_options({"messages": []}), {})
        opts = http_sampling.extract_mix_track1_4_request_options({
            "mixTrack14": {
                "enable_lossless_sampler": True,
                "sampler_preset": "ja_chat",
                "yarn_target_ctx": 262144,
                "lora_adapters": ["LPFchan-v1"],
            }
        })
        self.assertEqual(opts["enable_lossless_sampler"], True)
        self.assertEqual(opts["sampler_preset"], "ja_chat")
        self.assertEqual(opts["yarn_target_ctx"], 262144)
        self.assertEqual(opts["lora_adapters"], ["LPFchan-v1"])

        for locked in (
            {"mixTrack14": {"hc_q8": True}},
            {"mixTrack14": {"kv_fp8": True}},
            {"mixTrack14": {"tree_verify": True}},
            {"mixTrack14": {"drive_temp": "/tmp/spill"}},
            {"mixTrack14": {"lora_adapters": ["LPFchan", "OS-Software"]}},  # rejected by the request guard
        ):
            with self.assertRaises(ValueError):
                http_sampling.extract_mix_track1_4_request_options(locked)

    def test_with_history_tools_refusal_filtering(self) -> None:
        declared = [{"name": "read", "parameters": {"type": "object", "properties": {}}}]
        req = {
            "messages": [
                {"role": "assistant", "tool_calls": [
                    {"id": "c1", "function": {"name": "search", "arguments": "{}"}},
                    {"id": "c2", "function": {"name": "ghost_tool", "arguments": "{}"}},
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": "ok"},
                {"role": "tool", "tool_call_id": "c2", "content": "AI_NoSuchToolError: unavailable tool 'ghost_tool'"},
            ]
        }
        merged = http_sampling.with_history_tools(declared, req)
        self.assertEqual([t["name"] for t in merged], ["read", "search"])
        # No history calls -> returns original list object untouched
        self.assertIs(http_sampling.with_history_tools(declared, {"messages": [{"role": "user", "content": "hi"}]}), declared)


if __name__ == "__main__":
    unittest.main()
