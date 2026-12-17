#!/usr/bin/env python3
"""Hardware-free invariants for model-agnostic & quant-agnostic Engine IPC Bridge,
Line Process, and Session Save/Resume Adapter on RX 7800 XT (gfx1101 / ROCm 10.2).

Verifies:
  1. Python syntax compilation (`py_compile`) for all four serve adapter modules.
  2. `parse_mix_serve_line` hot-path (`T <id>`) and full wire-protocol parity across
     `T`, `PP`, `DONE` (positional + key=value), `RESUME`, `INFO`, `STAT`, `OK`,
     `ERR`, `READY`, `LORA` (literal path with spaces/`=`), `EMPTY`, and `UNKNOWN`.
  3. `MockMixServeSession` multi-turn `RESUME n` strict-prefix reuse, `LORA_SCALE`
     invalidation, and `STOP`/`QUIT` protocol semantics.
  4. `matching_tokens`, `validate_resume_prefix_extension`, and `ByteTokenizer`
     correctness across short, multi-block, and mixed `list`/`tuple` sequences.
  5. `line_process` (`pump_lines`, `shutdown`, `popen`, Linux pipe buffer tuning)
     framing, sentinel, ready-only handoff, and binary/text stdin semantics.
  6. `session_save_retry` bounded retry, cached `required_mib` parsing, deadlock-free
     early exit on process death, and fail-closed memory telemetry.
"""
from __future__ import annotations

import importlib.util
import io
import math
import py_compile
import queue
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SERVE_DIR = ROOT / "terminal" / "serve"

MIX_ADAPTER_PATH = SERVE_DIR / "mix_serve_adapter.py"
LINE_PROCESS_PATH = SERVE_DIR / "line_process.py"
ENGINES_MIX_PATH = SERVE_DIR / "server_parts" / "engines_mix.py"
SESSION_RETRY_PATH = SERVE_DIR / "session_save_retry.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module spec from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


mix_serve_adapter = _load_module("_r53_s9_mix_serve_adapter", MIX_ADAPTER_PATH)
line_process = _load_module("_r53_s9_line_process", LINE_PROCESS_PATH)
engines_mix = _load_module("_r53_s9_engines_mix", ENGINES_MIX_PATH)
session_save_retry = _load_module("_r53_s9_session_save_retry", SESSION_RETRY_PATH)


class TestSyntaxCompilation(unittest.TestCase):
    def test_all_owned_modules_compile_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for path in (
                MIX_ADAPTER_PATH,
                LINE_PROCESS_PATH,
                ENGINES_MIX_PATH,
                SESSION_RETRY_PATH,
                Path(__file__).resolve(),
            ):
                with self.subTest(path=str(path)):
                    cfile = str(Path(td) / f"{path.stem}.pyc")
                    py_compile.compile(str(path), cfile=cfile, doraise=True)


class TestMixServeLineParserParity(unittest.TestCase):
    def test_token_line_fast_path_and_edge_cases(self) -> None:
        parse = mix_serve_adapter.parse_mix_serve_line
        self.assertEqual(parse("T 0\n"), {"kind": "T", "token_id": 0})
        self.assertEqual(parse("T 151645\r\n"), {"kind": "T", "token_id": 151645})
        self.assertEqual(parse("T -1\n"), {"kind": "T", "token_id": -1})
        self.assertEqual(parse("T  42  \n"), {"kind": "T", "token_id": 42})
        self.assertEqual(parse("  T 99\n"), {"kind": "T", "token_id": 99})
        self.assertEqual(parse("T 123 extra_meta\n"), {"kind": "T", "token_id": 123})
        self.assertEqual(parse("T\n"), {"kind": "UNKNOWN", "raw": "T"})
        self.assertEqual(parse("T not_an_int\n"), {"kind": "UNKNOWN", "raw": "T not_an_int"})
        self.assertEqual(parse("T   \n"), {"kind": "UNKNOWN", "raw": "T"})

    def test_pp_ready_resume_err_ok_info_stat_empty(self) -> None:
        parse = mix_serve_adapter.parse_mix_serve_line
        self.assertEqual(parse("   \r\n"), {"kind": "EMPTY"})
        self.assertEqual(
            parse("PP 2048 4096 12.50 1800.25\n"),
            {"kind": "PP", "done": 2048, "total": 4096, "ms": 12.5, "tok_s": 1800.25},
        )
        self.assertEqual(parse("PP 1 2 nan 10.0")["kind"], "UNKNOWN")
        self.assertEqual(parse("PP 1 2 1.0 inf")["kind"], "UNKNOWN")
        self.assertEqual(parse("PP 1 2")["kind"], "UNKNOWN")
        self.assertEqual(
            parse("READY 196608 stop\n"),
            {"kind": "READY", "max_ctx": 196608, "supports_stop": True},
        )
        self.assertEqual(
            parse("READY 32768\n"),
            {"kind": "READY", "max_ctx": 32768, "supports_stop": False},
        )
        self.assertEqual(parse("RESUME 4096\n"), {"kind": "RESUME", "reused_tokens": 4096})
        self.assertEqual(parse("RESUME bad")["kind"], "UNKNOWN")
        self.assertEqual(
            parse("INFO engine=strata-mix kv=k8v4\n"),
            {"kind": "INFO", "fields": {"engine": "strata-mix", "kv": "k8v4"}},
        )
        self.assertEqual(
            parse("STAT gen=4 reused=128 mtp_mode=rejection\n"),
            {"kind": "STAT", "fields": {"gen": "4", "reused": "128", "mtp_mode": "rejection"}},
        )
        self.assertEqual(
            parse("OK LORA_SCALE idx=0 scale=0.5\n"),
            {"kind": "OK", "command": "LORA_SCALE", "fields": {"idx": "0", "scale": "0.5"}},
        )
        self.assertEqual(parse("ERR   bad lora index \n"), {"kind": "ERR", "message": "bad lora index"})

    def test_done_positional_and_kv_and_lora_literal_path(self) -> None:
        parse = mix_serve_adapter.parse_mix_serve_line
        self.assertEqual(
            parse("DONE 4 29 12.5 15.9 length 0 0 14 0 0\n"),
            {
                "kind": "DONE",
                "fields": {
                    "generated": "4",
                    "prompt_tokens": "29",
                    "prompt_ms": "12.5",
                    "decode_ms": "15.9",
                    "reason": "length",
                    "drafts_accepted": "0",
                    "drafts_offered": "0",
                    "reused": "14",
                    "hits": "0",
                    "lookups": "0",
                },
            },
        )
        self.assertEqual(
            parse("DONE 1 2 0.5 1.5 eos\n"),
            {
                "kind": "DONE",
                "fields": {
                    "generated": "1",
                    "prompt_tokens": "2",
                    "prompt_ms": "0.5",
                    "decode_ms": "1.5",
                    "reason": "eos",
                },
            },
        )
        self.assertEqual(parse("DONE reason=eos"), {"kind": "DONE", "fields": {"reason": "eos"}})
        for bad in (
            "DONE 1 2",
            "DONE -1 2 0.5 1.5 eos",
            "DONE 1 2 nan 1.5 eos",
            "DONE 1 2 0.5 inf eos",
        ):
            self.assertEqual(parse(bad)["kind"], "UNKNOWN")

        path = "/mnt/AI Models/日本語 scale=0.gguf"
        got = parse("LORA 2 scale=0.75 rank=8 path=" + path)
        self.assertEqual(
            got,
            {"kind": "LORA", "index": 2, "fields": {"scale": "0.75", "rank": "8", "path": path}},
        )

    def test_mock_session_multiturn_resume_and_hard_invariants(self) -> None:
        session = mix_serve_adapter.MockMixServeSession(
            loras=[mix_serve_adapter.LoraAdapterSpec(path="adapter.gguf", scale=1.0)]
        )
        turn1_tokens = list(range(1, 5001))
        out1 = session.handle_command("GEN 2 temperature=0.6 " + ",".join(map(str, turn1_tokens)))
        self.assertFalse(any(line.startswith("RESUME ") for line in out1))
        self.assertIn("T 1001", out1)
        self.assertIn("T 1002", out1)
        self.assertEqual(len(session.last_tokens), 5002)

        # Strict extension reuses exact previous 5002 tokens without full-slice copy bug.
        turn2_tokens = list(session.last_tokens) + [9001, 9002, 9003]
        out2 = session.handle_command("GEN 1 " + ",".join(map(str, turn2_tokens)))
        self.assertEqual(out2[0], "RESUME 5002")
        self.assertTrue(out2[1].startswith("PP 3 3 "))

        # Non-strict (equal length) must not RESUME.
        out_eq = session.handle_command("GEN 0 " + ",".join(map(str, session.last_tokens)))
        self.assertFalse(any(line.startswith("RESUME ") for line in out_eq))

        # Invalid LORA_SCALE preserves prefix; valid LORA_SCALE clears prefix.
        self.assertTrue(session.handle_command("LORA_SCALE 9 0.5")[0].startswith("ERR"))
        self.assertGreater(len(session.last_tokens), 0)
        self.assertEqual(session.handle_command("LORA_SCALE 0 0.5"), ["OK LORA_SCALE idx=0 scale=0.5"])
        self.assertEqual(session.last_tokens, [])

        self.assertEqual(session.handle_command("STOP"), ["DONE reason=stop"])
        self.assertEqual(session.handle_command("QUIT"), [])
        self.assertTrue(session.closed)

    def test_classify_has_images_short_circuits_and_launch_invariants(self) -> None:
        class BoomMapping(dict):
            def get(self, *args, **kwargs):
                raise AssertionError("messages should not be scanned when has_images=True")

        self.assertEqual(
            mix_serve_adapter.classify_prompt_task_intent([BoomMapping()], has_images=True),
            "vision",
        )
        plan = mix_serve_adapter.build_mix_serve_plan(
            "strata-mix",
            "model.strata",
            "ple.gguf",
            base_env={"STRATA_DRIVE_TEMP": "/tmp/forbidden", "STRATA_HC_Q8": "1"},
        )
        self.assertEqual(plan.env["STRATA_HC_Q8"], "0")
        self.assertEqual(plan.env["STRATA_KV_FP8"], "0")
        self.assertNotIn("STRATA_DRIVE_TEMP", plan.env)


class TestEnginesMixPrefixAndTokenizerInvariants(unittest.TestCase):
    def test_matching_tokens_exact_across_sizes_blocks_and_types(self) -> None:
        mt = engines_mix.matching_tokens
        self.assertEqual(mt([], [], 10), 0)
        self.assertEqual(mt([1, 2], [1, 2], 0), 0)
        self.assertEqual(mt([1, 2], [1, 2], -5), 0)
        with self.assertRaises(ValueError):
            mt([1, 2], [1, 2], 2, block=0)

        same = list(range(100))
        self.assertEqual(mt(same, same, 50), 50)

        # Short sequences (<=32)
        for diff_idx in (0, 1, 15, 31):
            a = list(range(32))
            b = list(range(32))
            b[diff_idx] = -1
            self.assertEqual(mt(a, b, 32), diff_idx)
            self.assertEqual(mt(tuple(a), b, 32), diff_idx)

        # Multi-block sequences with binary-search mismatch localization
        n = 10000
        base = list(range(n))
        base_tuple = tuple(base)
        for diff_idx in (0, 1, 32, 33, 2047, 4095, 4096, 4097, 6500, 9999):
            other = list(base)
            other[diff_idx] = -999
            self.assertEqual(mt(base, other, n), diff_idx)
            self.assertEqual(mt(base_tuple, other, n), diff_idx)
            self.assertEqual(mt(base, tuple(other), n), diff_idx)
        self.assertEqual(mt(base, base_tuple, n), n)
        self.assertEqual(mt(base, base + [10000], n), n)

    def test_validate_resume_prefix_extension(self) -> None:
        val = engines_mix.validate_resume_prefix_extension
        prev = list(range(5000))
        prompt = list(range(5000)) + [5000, 5001]
        self.assertEqual(val(prev, prompt, 5000), 5000)
        self.assertEqual(val(prev, prompt, 4999), 4999)
        self.assertEqual(val(prev, prompt, 5001), 0)
        # Boundary mismatch rejected in O(1)
        bad_tail = list(prompt)
        bad_tail[4999] = -1
        self.assertEqual(val(prev, bad_tail, 5000), 0)
        # Interior mismatch rejected
        bad_mid = list(prompt)
        bad_mid[2500] = -1
        self.assertEqual(val(prev, bad_mid, 5000), 0)
        # Non-int / bool rejected
        for bad in (True, 1.0, "10", 0, -1, None):
            self.assertEqual(val(prev, prompt, bad), 0)

    def test_byte_tokenizer_cached_encode_and_decode_parity(self) -> None:
        tok = engines_mix.ByteTokenizer()
        text = "<|im_start|>user\nこんにちは<|im_end|><|vision_start|>"
        ids, marks = tok.encode_marked(text, parse_special=True)
        self.assertEqual(tok.decode(ids), text)
        self.assertEqual(len(marks), 3)
        # Plain span suppresses special matching
        ids_plain, marks_plain = tok.encode_marked(text, parse_special=True, plain=[(0, 12)])
        self.assertEqual(tok.decode(ids_plain), text)
        self.assertEqual(len(marks_plain), 2)

        class AlwaysThink(engines_mix.ByteTokenizer):
            SPECIALS = ["<think>", "</think>"]
            ALWAYS = ("<think>",)

        t2 = AlwaysThink()
        self.assertEqual(t2.encode("<think>a</think>", parse_special=False)[0], 256)
        self.assertEqual(t2.control_tokens, ["</think>"])


class TestLineProcessInvariants(unittest.TestCase):
    def test_pump_lines_all_modes_and_eof_sentinel(self) -> None:
        for strip in (False, True):
            q: queue.Queue = queue.Queue()
            proc = SimpleNamespace(stdout=["T 1\n", "T 2\r\n", "DONE reason=eos\n"])
            line_process.pump_lines(proc, q, strip=strip, ready_only=False)
            items = []
            while not q.empty():
                items.append(q.get_nowait())
            expected = (
                ["T 1", "T 2", "DONE reason=eos", None]
                if strip
                else ["T 1\n", "T 2\r\n", "DONE reason=eos\n", None]
            )
            self.assertEqual(items, expected)

    def test_pump_lines_ready_only_preserves_remaining_stream(self) -> None:
        script = (
            "print('INFO boot=1', flush=True)\n"
            "print('READY 32768 stop', flush=True)\n"
            "print('T 77', flush=True)\n"
        )
        proc = line_process.popen(
            "test-engine",
            [sys.executable, "-u", "-c", script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        try:
            q: queue.Queue = queue.Queue()
            line_process.pump_lines(proc, q, strip=True, ready_only=True)
            items = []
            while not q.empty():
                items.append(q.get_nowait())
            self.assertEqual(items, ["INFO boot=1", "READY 32768 stop"])
            self.assertEqual(proc.stdout.readline().strip(), "T 77")
            self.assertTrue(line_process.shutdown(proc, 5.0, 2.0, 2.0, close_stdin=True))
        finally:
            line_process.end_gpu_process(proc, grace=2.0)
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    pipe.close()

    def test_pump_lines_handles_none_proc_and_binary_shutdown(self) -> None:
        q: queue.Queue = queue.Queue()
        line_process.pump_lines(None, q)
        self.assertEqual(q.get_nowait(), None)

        bin_proc = mock.Mock()
        bin_proc.poll.return_value = None
        bin_proc.stdin = io.BytesIO()
        bin_proc.wait.return_value = 0
        self.assertTrue(line_process.shutdown(bin_proc, 1.0, 1.0, close_stdin=True))
        self.assertTrue(bin_proc.stdin.closed)

        # Mock Popen must never fail inside _tune_pipe_buffers
        fake_proc = mock.Mock()
        with mock.patch.object(line_process, "lifeline", None), \
                mock.patch.object(line_process.subprocess, "Popen", return_value=fake_proc):
            got = line_process.popen("mock", ["echo"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.assertIs(got, fake_proc)


class _DummyRefused(Exception):
    def __init__(self, kind: str, msg: str, published: bool = False):
        super().__init__(msg)
        self.kind = kind
        self.published = published


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []
        self.on_sleep = lambda: None

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        assert 0.0 < seconds <= session_save_retry.POLL_SECONDS, f"bad sleep: {seconds}"
        self.sleeps.append(seconds)
        self.now += seconds
        self.on_sleep()


class TestSessionSaveRetryInvariants(unittest.TestCase):
    def test_cached_required_mib_and_no_zero_sleeps(self) -> None:
        clock = _FakeClock()
        proc = SimpleNamespace(poll=lambda: None)
        err = _DummyRefused(
            "memory",
            "not enough RAM to save the session (400 MiB plus a floor of 768 MiB needed, 500 MiB available)",
        )
        engine = SimpleNamespace(proc=proc, ended=False, session_file=mock.Mock(side_effect=[err, {"ok": True}]))
        service = SimpleNamespace(engine=engine)
        avail = [500, 600, 900, 1200]
        with mock.patch.object(session_save_retry, "time", clock), \
                mock.patch.object(session_save_retry, "available_mib", side_effect=avail), \
                mock.patch.object(session_save_retry, "required_mib", wraps=session_save_retry.required_mib) as req_spy, \
                mock.patch("sys.stdout", new_callable=io.StringIO):
            res = session_save_retry.session_file(service, "save", "slot.bin", _DummyRefused)
        self.assertEqual(res, {"ok": True})
        # Parsed exactly once for the initial refusal, NOT once per poll iteration!
        self.assertEqual(req_spy.call_count, 1)
        self.assertEqual(clock.now, 1.5)

    def test_dead_process_during_retry_releases_immediately_without_sleep(self) -> None:
        clock = _FakeClock()
        proc = SimpleNamespace(poll=lambda: None)
        err1 = _DummyRefused(
            "memory",
            "not enough RAM to save the session (400 MiB plus a floor of 768 MiB needed, 500 MiB available)",
        )
        err2 = _DummyRefused(
            "memory",
            "not enough RAM to save the session (410 MiB plus a floor of 768 MiB needed, 500 MiB available)",
        )

        calls = 0

        def fake_save(action, path):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise err1
            proc.poll = lambda: 1  # process dies during retry attempt
            raise err2

        engine = SimpleNamespace(proc=proc, ended=False, session_file=fake_save)
        service = SimpleNamespace(engine=engine)
        with mock.patch.object(session_save_retry, "time", clock), \
                mock.patch.object(session_save_retry, "available_mib", return_value=2000), \
                mock.patch("sys.stdout", new_callable=io.StringIO):
            with self.assertRaises(_DummyRefused) as ctx:
                session_save_retry.session_file(service, "save", "slot.bin", _DummyRefused)
        self.assertIs(ctx.exception, err2)
        self.assertEqual(clock.sleeps, [])

    def test_available_mib_fail_closed_values(self) -> None:
        for val, expected in ((2048 << 20, 2048), (0, 0), (-1, None), (True, None), (None, None), (math.nan, None)):
            fake_psutil = SimpleNamespace(virtual_memory=lambda v=val: SimpleNamespace(available=v))
            with mock.patch.dict("sys.modules", {"psutil": fake_psutil}):
                self.assertEqual(session_save_retry.available_mib(), expected)


if __name__ == "__main__":
    unittest.main()
