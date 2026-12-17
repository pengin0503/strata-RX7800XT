#!/usr/bin/env python3
"""R54 Stream 7 invariants: model-agnostic & quant-agnostic Serve Core Request Dispatch, Engine Lifecycle & Lifeline."""
from __future__ import annotations

import errno
import os
import py_compile
import signal
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace


def _find_repo_root() -> Path:
    override = os.environ.get("STRATA_WORK_ROOT")
    if override:
        return Path(override).resolve()
    return Path(__file__).resolve().parent.parent


REPO_ROOT = _find_repo_root()
TERMINAL_DIR = REPO_ROOT / "terminal"
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve import lifeline  # noqa: E402
from serve.frontend import Event, ToolCall  # noqa: E402
from serve.server_parts import base, core, engines  # noqa: E402


OWNED_FILES = (
    REPO_ROOT / "terminal/serve/server_parts/base.py",
    REPO_ROOT / "terminal/serve/server_parts/core.py",
    REPO_ROOT / "terminal/serve/server_parts/engines.py",
    REPO_ROOT / "terminal/serve/lifeline.py",
)


class TestSyntaxAndStaticInvariants(unittest.TestCase):
    def test_py_compile_all_owned_files(self) -> None:
        for path in OWNED_FILES:
            self.assertTrue(path.is_file(), f"Missing owned file: {path}")
            py_compile.compile(str(path), doraise=True)

    def test_base_hot_path_invariants(self) -> None:
        src = (REPO_ROOT / "terminal/serve/server_parts/base.py").read_text(encoding="utf-8")
        self.assertIn("_ADDR_IN_USE_CODES = frozenset(", src)
        self.assertIn("_ADDR_ACCES_CODES = frozenset(", src)
        self.assertIn("_ADDR_NOTAVAIL_CODES = frozenset(", src)
        self.assertIn("_TEMP_OPEN_FLAGS =", src)
        self.assertIn("shutil.copyfileobj(", src)
        cov_body = src.split("def reasoning_repeat_coverage(", 1)[1].split("def focused_recovery_prompt(", 1)[0]
        self.assertIn("tail.find(head, 1, head_end)", cov_body)

    def test_core_hot_path_invariants(self) -> None:
        src = (REPO_ROOT / "terminal/serve/server_parts/core.py").read_text(encoding="utf-8")
        self.assertIn('_UTF8_INC_DECODER = codecs.getincrementaldecoder("utf-8")', src)
        self.assertIn("self._inc_decode = inc.decode", src)
        self.assertIn("self._prefix_stops = tuple(", src)
        self.assertIn("_WIN_DEVICES = frozenset(", src)
        self.assertIn("_SLOT_CTRL_RE = re.compile(", src)
        self.assertIn("_SLOT_BAD_CHARS_RE = re.compile(", src)
        self.assertIn("_SAVE_DIR_CTRL_RE = re.compile(", src)
        self.assertIn("_TOOL_RETRY_EXAMPLES = {", src)
        self.assertIn("_REQUIRED_WORK_SET = frozenset(_REQUIRED_WORK)", src)
        self.assertIn("_WORK_KEYS = _REQUIRED_WORK + _OPTIONAL_WORK", src)
        self.assertIn("_REQUEST_STATS_KEYS = _WORK_KEYS +", src)
        push_body = src.split("class ThinkSplit:", 1)[1].split("def think_text(", 1)[0]
        self.assertIn("self.in_think and self.close_tag not in rest", push_body)
        self.assertIn("not self.in_think and self.open_tag not in rest", push_body)

    def test_engines_hot_path_invariants(self) -> None:
        src = (REPO_ROOT / "terminal/serve/server_parts/engines.py").read_text(encoding="utf-8")
        self.assertIn("_UNLOAD_WAIT_FALSY = frozenset(", src)
        self.assertIn("_UNLOAD_WAIT_TRUTHY = frozenset(", src)
        self.assertIn("_CRASH_SIGNALS = frozenset(", src)
        self.assertIn("_LORA_IDX_ERR_MARKS = (", src)
        self.assertIn("self._resolved_roles: tuple[str | None, ...]", src)
        self.assertIn("@functools.lru_cache(maxsize=64)", src)
        self.assertIn("def _adapter_kwarg_spec(", src)
        ro_body = src.split("class _RequestOwned:", 1)[1].split("def network_path(", 1)[0]
        self.assertNotIn("setdefault(\"_own_tl\", threading.local())", ro_body)
        self.assertNotIn("setdefault(\"_own_plain\", {})", ro_body)

    def test_lifeline_hot_path_invariants(self) -> None:
        src = (REPO_ROOT / "terminal/serve/lifeline.py").read_text(encoding="utf-8")
        anchor_body = src.split("def _the_anchor(", 1)[1].split("def _die_with_parent(", 1)[0]
        self.assertIn("if _anchor is not None:", anchor_body)
        self.assertIn('raw.rindex(b")")', src)
        self.assertIn('rest[0] == b"Z"', src)
        reap_body = src.split("def reap(", 1)[1].split("def end_children(", 1)[0]
        self.assertIn("if not _children:", reap_body)
        self.assertIn("if not alive:", reap_body)
        self.assertIn("_STOP_SIGNALS = (", src)
        self.assertIn("_WIN_CONSOLE_EVENTS = {", src)


class TestBaseFunctionalParity(unittest.TestCase):
    def test_write_temporary_concatenates_parts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "a.bin"
            p2 = Path(td) / "b.bin"
            out = Path(td) / "out.bin"
            p1.write_bytes(b"hello " * 1000)
            p2.write_bytes(b"world!" * 1000)
            base.write_temporary(out, [p1, p2])
            self.assertEqual(out.read_bytes(), b"hello " * 1000 + b"world!" * 1000)

    def test_listen_problem_messages(self) -> None:
        e_inuse = OSError(errno.EADDRINUSE, "Address already in use")
        self.assertIn("already in use", base.listen_problem("127.0.0.1", 8080, e_inuse))
        e_acces = OSError(errno.EACCES, "Permission denied")
        self.assertIn("80", base.listen_problem("127.0.0.1", 80, e_acces))
        e_notavail = OSError(errno.EADDRNOTAVAIL, "Cannot assign requested address")
        self.assertIn("not an address", base.listen_problem("192.0.2.1", 8080, e_notavail))

    def test_reasoning_repeat_coverage_periodic_and_word_loops(self) -> None:
        # Short text cannot trigger tail period or 2000-word window
        self.assertEqual(base.reasoning_repeat_coverage("abc" * 10), 0.0)
        # Periodic tail with period 1, 11, and 64
        for period in (1, 11, 64):
            pat = "".join(chr(ord("a") + (i % 26)) for i in range(period))
            text = "prefix " + (pat * (base.LOOP_TAIL_CHARS // period + 3))
            self.assertEqual(base.reasoning_repeat_coverage(text), 1.0, f"failed period={period}")
        # Period 65 (> LOOP_TAIL_PERIOD=64) in a single long token must NOT trigger tail period
        pat65 = "".join(chr(ord("a") + (i % 26)) for i in range(64)) + "Z"
        text65 = pat65 * 40
        self.assertEqual(base.reasoning_repeat_coverage(text65), 0.0)
        # 12-word passage repeated >= 3 times across a 2000-word window
        passage = "the quick brown fox jumps over the lazy sleeping dog near river "
        words_text = (passage * 200)
        self.assertGreater(base.reasoning_repeat_coverage(words_text), 0.9)


class TestCoreFunctionalParity(unittest.TestCase):
    def test_detokenizer_incremental_utf8_and_fallback(self) -> None:
        # Multi-byte UTF-8 ("あ" = E3 81 82) split across 3 tokens
        raw = "Hello あ🚀!".encode("utf-8")

        class _ByteTok:
            def token_bytes(self, t: int) -> bytes:
                return bytes([t])

        detok = core.Detokenizer(_ByteTok())
        self.assertIsNotNone(detok.inc)
        out = []
        saw_pending = False
        for b in raw:
            out.append(detok.push(b))
            if detok.pending():
                saw_pending = True
        self.assertTrue(saw_pending)
        self.assertFalse(detok.pending())
        self.assertEqual("".join(out), "Hello あ🚀!")

        # Fallback tokenizer without token_bytes
        class _DecodeOnlyTok:
            def decode(self, ids: list[int]) -> str:
                return bytes(ids).decode("utf-8", errors="replace")

        detok2 = core.Detokenizer(_DecodeOnlyTok())
        self.assertIsNone(detok2.inc)
        out2 = "".join(detok2.push(b) for b in raw)
        self.assertEqual(out2, "Hello あ🚀!")

    def test_stop_matcher_fast_paths_and_splits(self) -> None:
        # Single-char stop: _prefix_stops is empty
        m1 = core.StopMatcher(["\n"])
        self.assertEqual(m1._prefix_stops, ())
        self.assertEqual(m1.push("hello"), "hello")
        self.assertEqual(m1.push(" world\ntrailing"), " world")
        self.assertEqual(m1.hit, "\n")
        self.assertEqual(m1.push("more"), "")

        # Multi-char stop split across chunks
        m2 = core.StopMatcher(["<|im_end|>", "STOP"])
        self.assertEqual(m2.push("abc<|im_"), "abc")
        self.assertEqual(m2.held, "<|im_")
        self.assertEqual(m2.push("end|>after"), "")
        self.assertEqual(m2.hit, "<|im_end|>")

        # Partial prefix that turns out not to match
        m3 = core.StopMatcher(["STOP"])
        self.assertEqual(m3.push("go ST"), "go ")
        self.assertEqual(m3.held, "ST")
        self.assertEqual(m3.push("ART"), "START")
        self.assertIsNone(m3.hit)
        self.assertEqual(m3.flush(), "")

        # >4 stops uses compiled regex search
        stops = [f"END_{i}" for i in range(6)]
        m4 = core.StopMatcher(stops)
        self.assertIsNotNone(m4._search)
        self.assertEqual(m4.push("hello END_3 world"), "hello ")
        self.assertEqual(m4.hit, "END_3")

    def test_slot_filename_problem_and_closest_declared(self) -> None:
        self.assertIsNone(core.slot_filename_problem("session_01.bin"))
        self.assertIn("control", core.slot_filename_problem("bad\x07name"))
        self.assertIn("plain file name", core.slot_filename_problem("a/b"))
        self.assertIn("Windows device", core.slot_filename_problem("NUL.txt"))
        self.assertIn("dot", core.slot_filename_problem(".hidden"))
        self.assertIn("dot or a space", core.slot_filename_problem("file. "))
        self.assertIn("too long", core.slot_filename_problem("a" * 201))

        self.assertEqual(core.closest_declared("read_file", ["read", "write"]), "read")
        self.assertEqual(core.closest_declared("seach_web", ["search_web", "run_cmd"]), "search_web")
        self.assertIsNone(core.closest_declared("zzzzzz", ["read", "write"]))

    def test_markup_names_and_tool_retry_note(self) -> None:
        text = (
            '<tool_call><function=alpha></function></tool_call>\n'
            '<tool_call>{"name": "beta", "arguments": {}}</tool_call>\n'
            '<tool_call>{"name": "alpha", "arguments": {}}</tool_call>\n'
            '<tool_call>{"name": "beta", "arguments": {}}</tool_call>'
        )
        self.assertEqual(core.markup_names(text), ["alpha", "beta"])
        note = core.tool_retry_note("rejected", ["read_file"], ["read", "write"], "read", form="json")
        self.assertIn("`read_file`", note)
        self.assertIn("Did you mean `read`?", note)
        self.assertIn('"arguments"', note)

    def test_tool_markup_hold_events(self) -> None:
        hold = core.ToolMarkupHold(True)
        ev1 = Event("content", "Hello ")
        ev2 = Event("tool_start", "", ToolCall(id="c1", name="read", arguments=""))
        ev3 = Event("tool_call", "", ToolCall(id="c1", name="read", arguments="{}"))
        out = hold.push([ev1, ev2, ev3])
        self.assertEqual(len(out), 3)
        self.assertTrue(hold.calls)
        self.assertEqual(hold.started, {"c1"})
        self.assertEqual(hold.finished, {"c1"})
        self.assertEqual(hold.reply_text(), "Hello ")

    def test_think_split_fast_path_and_transitions(self) -> None:
        ts = core.ThinkSplit(in_think=False)
        # Fast path: plain answer without tags
        r1 = ts.push("Hello world", tokens=2)
        self.assertEqual(r1["think"], "")
        self.assertEqual(r1["answer"], "Hello world")
        self.assertEqual(ts.answer_tokens, 2)
        self.assertEqual(ts.think_tokens, 0)
        # Transition into think and back in one chunk
        r2 = ts.push("!<think>step 1</think>Done", tokens=4)
        self.assertEqual(r2["think"], "step 1")
        self.assertEqual(r2["answer"], "!Done")
        self.assertFalse(ts.in_think)
        # Enter think and stay in think (fast path inside think)
        ts.push("<think>alpha", tokens=2)
        self.assertTrue(ts.in_think)
        r3 = ts.push(" beta", tokens=1)
        self.assertEqual(r3["think"], " beta")
        self.assertEqual(r3["answer"], "")
        self.assertEqual(ts.think_text(), "step 1alpha beta")
        self.assertEqual(ts.answer_text(), "Hello world!Done")

    def test_accounting_and_request_stats(self) -> None:
        self.assertEqual(core._finite_nonneg(5), 5.0)
        self.assertEqual(core._finite_nonneg(0.0), 0.0)
        self.assertIsNone(core._finite_nonneg(-1))
        self.assertIsNone(core._finite_nonneg(True))
        self.assertIsNone(core._finite_nonneg(float("nan")))
        seg1 = {"reused": 10, "prompt_read": 20, "prompt_ms": 50.0, "decode_ms": 100.0, "generated": 10}
        seg2 = {"reused": 0, "prompt_read": 5, "prompt_ms": 10.0, "decode_ms": 200.0, "generated": 20, "finish": "stop"}
        tot = core.request_stats([seg1, seg2])
        self.assertEqual(tot["reused"], 10)
        self.assertEqual(tot["prompt_read"], 20)
        self.assertEqual(tot["generated"], 30)
        self.assertEqual(tot["decode_ms"], 300.0)
        self.assertEqual(tot["prompt_ms"], 60.0)
        self.assertEqual(tot["finish"], "stop")


class TestEnginesFunctionalParity(unittest.TestCase):
    def test_hook_reason_unload_wait_and_crash_signals(self) -> None:
        self.assertEqual(engines.hook_reason("stdout line\n\n  \n", stderr="\n  \x07err line\n  "), "err line")
        self.assertEqual(engines.unload_wait("false", 15.0), 0.0)
        self.assertEqual(engines.unload_wait("true", 15.0), 15.0)
        self.assertEqual(engines.unload_wait("45", 15.0), 45.0)
        self.assertEqual(engines.unload_wait("99999", 15.0), 3600.0)
        if os.name != "nt":
            self.assertTrue(engines.engine_crashed(-int(signal.SIGSEGV)))
            self.assertFalse(engines.engine_crashed(0))
            self.assertFalse(engines.engine_crashed(1))

    def test_request_owned_no_reallocation_and_thread_isolation(self) -> None:
        class _DummyEngine:
            ctl = engines._RequestOwned("init")

            def __init__(self, batch: int) -> None:
                self.batch = batch

        # Single-resident (non-batch) reuses the exact same plain dict
        eng_single = _DummyEngine(batch=0)
        self.assertEqual(eng_single.ctl, "init")
        plain_id = id(eng_single.__dict__["_own_plain"])
        eng_single.ctl = "running"
        self.assertEqual(eng_single.ctl, "running")
        self.assertEqual(id(eng_single.__dict__["_own_plain"]), plain_id)

        # Batch mode reuses the exact same threading.local and isolates threads
        eng_batch = _DummyEngine(batch=2)
        eng_batch.ctl = "main-thread"
        tl_id = id(eng_batch.__dict__["_own_tl"])
        seen_in_worker = []

        def _worker() -> None:
            seen_in_worker.append(eng_batch.ctl)
            eng_batch.ctl = "worker-thread"
            seen_in_worker.append(eng_batch.ctl)

        t = threading.Thread(target=_worker)
        t.start()
        t.join()
        self.assertEqual(seen_in_worker, ["init", "worker-thread"])
        self.assertEqual(eng_batch.ctl, "main-thread")
        self.assertEqual(id(eng_batch.__dict__["_own_tl"]), tl_id)

    def test_helper_gpus_conversation_and_parallel_slots(self) -> None:
        env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "2,0,1"}
        cfg = {"backend": "cuda", "args": ["--expert-cache-device1", "auto", "--peer-device", "2", "--peer-device", "2"]}
        self.assertEqual(engines.helper_gpus(cfg, env), [(0, "helper cache"), (1, "peer tier")])
        fake = SimpleNamespace(spawn=("exe", ["--conversation-cache-slots", "4"]), info={})
        self.assertEqual(engines.conversation_slots(fake), 4)
        self.assertEqual(engines.parallel_slots({"args": ["--batch", "3"]}), 3)
        self.assertEqual(engines.parallel_slots({"args": [], "parallel": 4}), 4)

    def test_mix_serve_lora_session_cached_roles_and_call_adapter(self) -> None:
        sent: list[str] = []

        def _send(cmd: str, _timeout: float) -> str:
            sent.append(cmd)
            parts = cmd.split()
            if parts[0] == "LORA_SCALE":
                return f"OK LORA_SCALE idx={parts[1]} scale={parts[2]}"
            if parts[0] == "LORA_LAYER_MASK":
                return f"OK LORA_LAYER_MASK idx={parts[1]} start={parts[2]} end={parts[3]} scale={parts[4]}"
            raise AssertionError(f"unexpected cmd: {cmd}")

        loras = [
            {"index": 0, "path": "/models/stem-rft-v4.gguf", "scale": 0.5, "estimated_vram_mib": 64.0},
            {"index": 1, "path": "/models/pi-coding-070.gguf", "scale": 0.5, "estimated_vram_mib": 64.0},
        ]
        sess = engines.MixServeLoraSession(loras, send_command=_send)
        self.assertEqual(sess._resolved_roles, ("stem_rft_v4", "pi_coding_070"))

        # Coding route updates scales; repeated coding route sends 0 commands (cache hit)
        r1 = sess.apply_task_route("coding")
        self.assertEqual(r1["commands_sent"], 2)
        sent.clear()
        r2 = sess.apply_task_route("coding")
        self.assertEqual(r2["commands_sent"], 0)
        self.assertEqual(r2["cache_hits"], 2)
        self.assertEqual(sent, [])

        # Vision safety invariant: stem_rft_v4 forced to 0.0 when has_images=True
        r3 = sess.apply_task_route("stem", has_images=True)
        self.assertEqual(r3["scales"][0], 0.0)

        # _call_adapter negotiates legacy vs modern bound/unbound callables
        class _Legacy:
            def f(self, a: int, b: int) -> tuple[int, int]:
                return a, b

            def g(self, a: int, **kw) -> tuple[int, dict]:
                return a, kw

        obj = _Legacy()
        self.assertEqual(engines._call_adapter(obj.f, 1, 2, timeout=5.0, extra="drop"), (1, 2))
        self.assertEqual(engines._call_adapter(obj.g, 1, timeout=5.0), (1, {"timeout": 5.0}))


class TestLifelineFunctionalParity(unittest.TestCase):
    def test_start_token_and_reap_empty(self) -> None:
        if sys.platform.startswith("linux"):
            tok = lifeline._start_token(os.getpid())
            self.assertTrue(tok.startswith("l:"), f"unexpected linux start token: {tok!r}")
            self.assertEqual(lifeline._start_token(999_999_999), "")
        self.assertEqual(lifeline.reap(grace=0.0), 0)
        self.assertIn(lifeline.mechanism(), ("pdeathsig", "watcher", "job"))


if __name__ == "__main__":
    unittest.main()
