#!/usr/bin/env python3
"""R55 Stream 6 invariants: model-agnostic & quant-agnostic optimization of terminal/serve/server.py."""
from __future__ import annotations

import collections
import importlib.util
import json
import math
import os
import py_compile
import queue
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace


def _find_repo_root() -> Path:
    env_root = os.environ.get("STRATA_TEST_ROOT")
    if env_root:
        return Path(env_root).resolve()
    cwd = Path.cwd().resolve()
    if (cwd / "terminal/serve/server.py").is_file():
        return cwd
    return Path(__file__).resolve().parent.parent


def _load_server_module(repo_root: Path):
    server_path = repo_root / "terminal/serve/server.py"
    terminal_dir = repo_root / "terminal"
    # Support isolated work trees where only owned files are copied and tools/ is symlinked to the repo.
    support_terminal = terminal_dir
    if not (terminal_dir / "serve/frontend.py").is_file():
        tools_link = repo_root / "tools"
        if tools_link.is_symlink():
            support_terminal = tools_link.resolve().parent / "terminal"
    if str(support_terminal) not in sys.path:
        sys.path.insert(0, str(support_terminal))
    if str(terminal_dir) not in sys.path:
        sys.path.insert(0, str(terminal_dir))
    spec = importlib.util.spec_from_file_location("serve.server_r55_s6", str(server_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["serve.server_r55_s6"] = mod
    spec.loader.exec_module(mod)
    return mod


REPO_ROOT = _find_repo_root()
SERVER_PATH = REPO_ROOT / "terminal/serve/server.py"
server = _load_server_module(REPO_ROOT)
from serve.frontend import Event, ToolCall  # noqa: E402


class TestSyntaxAndStaticInvariants(unittest.TestCase):
    def test_py_compile_server_main(self) -> None:
        self.assertTrue(SERVER_PATH.is_file(), f"Missing owned file: {SERVER_PATH}")
        py_compile.compile(str(SERVER_PATH), doraise=True)

    def test_precompiled_regexes_and_hoisted_constants(self) -> None:
        src = SERVER_PATH.read_text(encoding="utf-8")
        for symbol in (
            "_IDWIRECAP1_RE = re.compile(",
            "_UINT7_RE = re.compile(",
            "_LOWER_HEX_RE = re.compile(",
            "_SYS_RANDOM = random.SystemRandom()",
            "_RATE_SAMPLE_STEP_S = RATE_WINDOW_S / 30",
            "_REASONING_STATES = frozenset(",
            "_ANSWERED_EVENT_KINDS = frozenset(",
            "_FINAL_REPLY_FRAGMENT_KINDS = frozenset(",
            "_SYSTEM_ROLES = frozenset(",
            "_PREFIX_SPEC_KEYS = frozenset(",
            "_PREFIX_SPEC_SHAPES = frozenset(",
            "_REQUEST_NUMERIC_FIELDS = (",
            "_OPENAI_FINISH_MAP = {",
            "_TERMINAL_FINISH_EVENTS = {",
            "_ANTHROPIC_ERROR_PATHS = frozenset(",
            "_HY4_RAW_SUPPORTED_KEYS = frozenset(",
            "_COMPACT_JSON_ENCODE = _COMPACT_JSON_ENCODER.encode",
            "_DEFAULT_JSON_ENCODE = _DEFAULT_JSON_ENCODER.encode",
            "_TOOL_ARGS_JSON_ENCODE = json.JSONEncoder(ensure_ascii=False).encode",
            "_SSE_EVENT_PREFIX_CACHE: dict[str, bytes] = {",
            "def _encode_compact_json_safe(",
            "def _format_sse_data_frame(",
            "def _format_sse_event_frame(",
        ):
            self.assertIn(symbol, src)
        self.assertNotIn('re.fullmatch(r"idwirecap1=', src)
        self.assertNotIn('re.fullmatch(r"[0-9]{1,7}"', src)
        self.assertNotIn("random.SystemRandom().randrange", src)

    def test_hot_path_elimination_invariants(self) -> None:
        src = SERVER_PATH.read_text(encoding="utf-8")
        # Service._run must not do O(N^2) reasoning_text += string concatenation per token.
        run_body = src.split("    def _run(", 1)[1].split("def _debug_req(", 1)[0]
        self.assertNotIn("reasoning_text +=", run_body)
        self.assertIn("reasoning_chunks", run_body)
        self.assertIn("filter_evs =", run_body)
        self.assertIn("has_reasoning_now =", run_body)
        # StrataEngine._pump must fast-path T and BT frames with bounded split.
        pump_body = src.split("    def _pump(self):", 1)[1].split("    def death_note(", 1)[0]
        self.assertLess(pump_body.index('if line.startswith("T "):'), pump_body.index("if line.startswith(FATAL_PREFIXES):"))
        self.assertIn("line.split(None, 2)[1]", pump_body)
        # SSE streaming helpers must route through prebuilt frame formatters.
        sse_body = src.split("        def _sse_data(", 1)[1].split("        def _capture(", 1)[0]
        self.assertIn("_format_sse_data_frame(payload)", sse_body)
        self.assertIn("_format_sse_event_frame(event_name, payload)", sse_body)
        self.assertNotIn("_json_dumps_safe(", sse_body)
        # openai_chunks & anthropic_events must use hoisted _TOOL_ARGS_JSON_ENCODE.
        oai_body = src.split("def openai_chunks(", 1)[1].split("def structured_chunks(", 1)[0]
        self.assertIn("_TOOL_ARGS_JSON_ENCODE(", oai_body)
        self.assertNotIn("json.dumps(", oai_body)
        ant_body = src.split("def anthropic_events(", 1)[1].split("CHUNKED_BODY_MAX =", 1)[0]
        self.assertIn("_TOOL_ARGS_JSON_ENCODE(", ant_body)
        self.assertNotIn("json.dumps(", ant_body)


class TestJsonAndSseParity(unittest.TestCase):
    def test_sse_frame_formatters_wire_parity(self) -> None:
        payload = {"id": "chatcmpl-1", "delta": {"content": "日本語テスト🚀"}, "n": 7}
        expected_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.assertEqual(server._format_sse_data_frame(payload), b"data: " + expected_json + b"\n\n")
        self.assertEqual(
            server._format_sse_event_frame("content_block_delta", payload),
            b"event: content_block_delta\ndata: " + expected_json + b"\n\n",
        )
        self.assertEqual(
            server._format_sse_event_frame("custom.event.v1", payload),
            b"event: custom.event.v1\ndata: " + expected_json + b"\n\n",
        )

    def test_sse_and_json_dumps_safe_sanitize_nonfinite(self) -> None:
        bad = {"a": math.nan, "b": [1.0, math.inf, -math.inf], "c": ("ok", math.nan)}
        expected = '{"a":null,"b":[1.0,null,null],"c":["ok",null]}'
        self.assertEqual(server._encode_compact_json_safe(bad), expected)
        self.assertEqual(server._format_sse_data_frame(bad), b"data: " + expected.encode("utf-8") + b"\n\n")
        self.assertEqual(server._json_dumps_safe(bad, ensure_ascii=False, separators=(",", ":")), expected)
        self.assertEqual(
            server._json_dumps_safe(bad, ensure_ascii=False),
            '{"a": null, "b": [1.0, null, null], "c": ["ok", null]}',
        )
        self.assertEqual(
            server._json_dumps_safe({"msg": "あ"}, ensure_ascii=True, separators=(",", ":")),
            '{"msg":"\\u3042"}',
        )

    def test_load_request_json_rejects_nonfinite_with_field_prefix(self) -> None:
        self.assertEqual(server._load_request_json(b""), {})
        self.assertEqual(server._load_request_json(b'{"temperature": 0.7}'), {"temperature": 0.7})
        with self.assertRaises(ValueError) as ctx:
            server._load_request_json(b'{"temperature": NaN}')
        self.assertIn("temperature: invalid JSON constant 'NaN'", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx2:
            server._load_request_json(b'{"other": Infinity}')
        self.assertIn("invalid JSON constant 'Infinity'", str(ctx2.exception))


class TestEnginePumpAndSamplingParity(unittest.TestCase):
    def test_pump_routes_tokens_slots_and_fatal_lines(self) -> None:
        eng = object.__new__(server.StrataEngine)
        terminated = []

        class _FakeProc:
            def __init__(self, lines):
                self.stdout = iter(lines)
                self.returncode = 0

            def poll(self):
                return self.returncode

            def terminate(self):
                terminated.append(True)

        eng.proc = _FakeProc([
            "T 101\n",
            "BT 0 202 extra\n",
            "BT 1 303 extra\n",
            "BDONE 0 1 stop\n",
            "INFO expert_slots=16\n",
            "ERR verify: timed out at layer 4\n",
            "DONE 1 0 1 1 1 stop\n",
        ])
        eng.lines = queue.Queue()
        eng.slot_q = [queue.Queue(), queue.Queue()]
        eng.slot_busy = [True, False]
        eng.info = {}
        eng.ended = False
        eng.log = None
        eng.stale_frames = 0

        eng._pump()

        self.assertEqual(eng.lines.get_nowait(), "T 101\n")
        self.assertIsNone(eng.lines.get_nowait())
        self.assertEqual(eng.slot_q[0].get_nowait(), "BT 0 202 extra\n")
        self.assertEqual(eng.slot_q[0].get_nowait(), "BDONE 0 1 stop\n")
        self.assertIsNone(eng.slot_q[0].get_nowait())
        # Slot 1 was not busy -> stale frame dropped, only EOF sentinel queued.
        self.assertEqual(eng.stale_frames, 1)
        self.assertIsNone(eng.slot_q[1].get_nowait())
        self.assertEqual(eng.info.get("expert_slots"), 16)
        self.assertTrue(eng.ended)
        self.assertTrue(terminated)
        self.assertIn("Unrecoverable native verification failure", eng.silent_note)

    def test_sampling_keys_parity(self) -> None:
        keys = server.StrataEngine.sampling_keys({
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 40,
            "min_p": 0.05,
            "repetition_penalty": 1.1,
            "seed": 42,
            "strata_checkpoint": False,
            "strata_img_keys": ["0123456789abcdef", "deadbeef"],
            "strata_prefix": {"tokens": 512},
        })
        self.assertIn(" temperature=0.6", keys)
        self.assertIn(" top_p=0.95", keys)
        self.assertIn(" top_k=40", keys)
        self.assertIn(" min_p=0.05", keys)
        self.assertIn(" penalty_repeat=1.1", keys)
        self.assertIn(" penalty_last_n=64", keys)
        self.assertIn(" seed=42", keys)
        self.assertIn(" ckpt=0", keys)
        self.assertIn(" img_keys=0123456789abcdef,deadbeef", keys)
        self.assertIn(" pin=512", keys)

        # Invalid hex key must be omitted.
        bad_hex = server.StrataEngine.sampling_keys({"strata_img_keys": ["ZZZZ"]})
        self.assertNotIn("img_keys=", bad_hex)

        # Auto-seed when temperature > 0 and seed is None.
        auto_seed = server.StrataEngine.sampling_keys({"temperature": 0.8})
        self.assertIn(" seed=", auto_seed)

        # Inkling mode keeps pin and ckpt=0 while stripping Flash-Next keys.
        ink = server.StrataEngine.sampling_keys(
            {"temperature": 0.5, "seed": 7, "strata_prefix": {"tokens": 256}, server.KEEP_CKPT_KEY: True, "strata_checkpoint": False},
            inkling=True,
        )
        self.assertEqual(ink, " temperature=0.5 seed=7 pin=256 ckpt=0")

    def test_prompt_wire_negotiated_limit(self) -> None:
        self.assertEqual(server._PromptWire.negotiated_limit(["idwirecap1=786432"], 1048576), 786432)
        self.assertEqual(server._PromptWire.negotiated_limit(["idwirecap1=bad"], 1048576), server._PromptWire.LEGACY_LIMIT)
        self.assertEqual(
            server._PromptWire.negotiated_limit(["idwirecap1=600000", "idwirecap1=700000"], 1048576),
            server._PromptWire.LEGACY_LIMIT,
        )


class TestServiceAndStreamingHelpersParity(unittest.TestCase):
    def test_service_note_and_progress_shared_timestamp(self) -> None:
        svc = object.__new__(server.Service)
        svc.status_lock = threading.Lock()
        svc.status = {"started": 100.0, "max_tokens": 128}
        svc.rate = collections.deque(maxlen=32)
        svc.engine = SimpleNamespace(progress=None)

        svc._note(1, [Event("reasoning", "plan")], now=101.0)
        self.assertEqual(svc.status["generated"], 1)
        self.assertEqual(svc.status["first_token"], 101.0)
        self.assertEqual(svc.status["phase"], "thinking")
        self.assertEqual(svc.status["tail"], "plan")

        svc._note(2, [Event("content", "x" * 700)], now=101.01)
        self.assertEqual(svc.status["phase"], "answering")
        self.assertEqual(len(svc.status["tail"]), 600)

        # Shared timestamp under interval skips print and returns prior last_print.
        self.assertEqual(svc._progress(100.5, every=1.0, now=101.0), 100.5)

    def test_final_reply_runs_coalesces_adjacent_fragments(self) -> None:
        call = ToolCall(name="read_file", arguments={"path": "a.py"}, id="call_1")
        items = [
            ("event", Event("reasoning", "step ")),
            ("event", Event("reasoning", "1")),
            ("event", Event("content", "hel")),
            ("event", Event("content", "lo")),
            ("event", Event("tool_start", "", call)),
            ("event", Event("tool_args", '{"path":', call)),
            ("event", Event("tool_args", '"a.py"}', call)),
            ("event", Event("tool_call", "", call)),
            ("done", {"finish": "stop", "completion_tokens": 5}),
        ]
        out = list(server._final_reply_runs(items))
        self.assertEqual(len(out), 6)
        self.assertEqual((out[0][1].kind, out[0][1].text), ("reasoning", "step 1"))
        self.assertEqual((out[1][1].kind, out[1][1].text), ("content", "hello"))
        self.assertEqual(out[2][1].kind, "tool_start")
        self.assertEqual((out[3][1].kind, out[3][1].text), ("tool_args", '{"path":"a.py"}'))
        self.assertEqual(out[4][1].kind, "tool_call")
        self.assertEqual(out[5][0], "done")

    def test_openai_chunks_and_anthropic_events_tool_args_parity(self) -> None:
        call = ToolCall(name="search", arguments={"q": "東京"}, id="call_jp")

        class _FakeSvc:
            engine = SimpleNamespace(gen=1)

            def model_for(self, req):
                return "test-model"

            def run(self, *args, **kwargs):
                yield "event", Event("content", "hi")
                yield "event", Event("tool_call", "", call)
                yield "done", {"finish": "stop", "completion_tokens": 3, "reused": 0, "reasoning_tokens": 0}

        svc = _FakeSvc()
        oai = list(server.openai_chunks(svc, {}, [1, 2], False, None, 32, threading.Event()))
        tool_deltas = [c["choices"][0]["delta"]["tool_calls"][0] for c in oai if c and "tool_calls" in c["choices"][0]["delta"]]
        self.assertEqual(len(tool_deltas), 1)
        self.assertEqual(tool_deltas[0]["function"]["arguments"], '{"q": "東京"}')
        self.assertEqual(oai[-1]["choices"][0]["finish_reason"], "tool_calls")

        ant = list(server.anthropic_events(svc, {}, [1, 2], False, None, 32, threading.Event()))
        json_deltas = [ev["delta"]["partial_json"] for name, ev in ant if name == "content_block_delta" and ev["delta"]["type"] == "input_json_delta"]
        self.assertEqual(json_deltas, ['{"q": "東京"}'])
        msg_delta = [ev for name, ev in ant if name == "message_delta"][0]
        self.assertEqual(msg_delta["delta"]["stop_reason"], "tool_use")

    def test_resolve_prefix_validation_parity(self) -> None:
        svc = object.__new__(server.Service)
        self.assertEqual(svc.resolve_prefix({"tokens": 10}, [], None, {}, list(range(20))), {"tokens": 10})
        for bad in ({}, {"unknown": 1}, {"messages": 1, "tokens": 2}, {"message": 0}, {"tokens": 0}, {"tokens": True}):
            with self.assertRaises(ValueError):
                svc.resolve_prefix(bad, [], None, {}, list(range(20)))


if __name__ == "__main__":
    unittest.main()
