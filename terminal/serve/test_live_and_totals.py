# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for serve.live (answer_now registry), serve.totals (atomic persistence & cost),
and serve.lifeline (reap & POSIX process_group safety improvements).
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import lifeline, live, totals as totals_api  # noqa: E402


class LiveRequestsUnit(unittest.TestCase):
    def test_answer_now_refuses_missing_or_unknown_targets(self):
        reg = live.LiveRequests()

        with self.assertRaises(live.AnswerNowRefused) as ctx:
            reg.answer_now()
        self.assertEqual((ctx.exception.status, ctx.exception.code), (400, "no_target"))
        self.assertEqual(ctx.exception.body()["error"]["type"], "invalid_request_error")
        self.assertNotIn("state", ctx.exception.body()["error"])

        with self.assertRaises(live.AnswerNowRefused) as ctx:
            reg.answer_now(request_id="missing-id")
        self.assertEqual((ctx.exception.status, ctx.exception.code), (404, "unknown_request"))
        self.assertEqual(ctx.exception.body()["error"]["type"], "not_found_error")

        with self.assertRaises(live.AnswerNowRefused) as ctx:
            reg.answer_now(session="missing-session")
        self.assertEqual((ctx.exception.status, ctx.exception.code), (404, "unknown_session"))
        self.assertEqual(ctx.exception.body()["error"]["type"], "not_found_error")

    def test_answer_now_by_request_id_client_id_and_session(self):
        reg = live.LiveRequests()
        req1 = reg.open("req-1", session="sess-a", client_id="cli-1")
        req1.state = "thinking"
        req1.thinking = True

        reply = reg.answer_now(request_id="cli-1")
        self.assertEqual(reply, {"object": "answer_now", "request_id": "req-1", "state": "thinking"})
        self.assertTrue(req1.answer_now.is_set())

        # Multiple requests in one session: session lookup targets the most recent live request.
        req2 = reg.open("req-2", session="sess-a", client_id="cli-2")
        req2.state = "prompt"
        reply2 = reg.answer_now(session="sess-a")
        self.assertEqual(reply2, {"object": "answer_now", "request_id": "req-2", "state": "prompt"})
        self.assertTrue(req2.answer_now.is_set())

        # Queued state is also eligible.
        req3 = reg.open("req-3")
        reply3 = reg.answer_now(request_id="req-3")
        self.assertEqual(reply3, {"object": "answer_now", "request_id": "req-3", "state": "queued"})
        self.assertTrue(req3.answer_now.is_set())

    def test_answer_now_refuses_thinking_off_answering_and_finished(self):
        reg = live.LiveRequests()
        req = reg.open("req-10", session="sess-10", client_id="cli-10")
        req.state = "thinking"
        req.thinking = False

        with self.assertRaises(live.AnswerNowRefused) as ctx:
            reg.answer_now(request_id="req-10")
        self.assertEqual((ctx.exception.status, ctx.exception.code, ctx.exception.state),
                         (409, "not_thinking", "thinking"))
        self.assertEqual(ctx.exception.body()["error"]["state"], "thinking")

        req.thinking = True
        req.state = "answering"
        with self.assertRaises(live.AnswerNowRefused) as ctx:
            reg.answer_now(request_id="req-10")
        self.assertEqual((ctx.exception.status, ctx.exception.code, ctx.exception.state),
                         (409, "not_thinking", "answering"))

        reg.close(req)
        self.assertEqual(req.state, "finished")
        self.assertNotIn("req-10", reg.live)

        for key in ("req-10", "cli-10"):
            with self.assertRaises(live.AnswerNowRefused) as ctx:
                reg.answer_now(request_id=key)
            self.assertEqual((ctx.exception.status, ctx.exception.code, ctx.exception.state),
                             (409, "not_thinking", "finished"))

    def test_finished_history_is_bounded_by_finished_kept(self):
        reg = live.LiveRequests()
        with mock.patch.object(live, "FINISHED_KEPT", 3):
            for i in range(5):
                req = reg.open(f"r-{i}")
                reg.close(req)
            self.assertEqual(list(reg.finished.keys()), ["r-2", "r-3", "r-4"])
            with self.assertRaises(live.AnswerNowRefused) as ctx:
                reg.answer_now(request_id="r-0")
            self.assertEqual(ctx.exception.status, 404)

    def test_answer_now_wakes_waiting_worker_thread(self):
        reg = live.LiveRequests()
        req = reg.open("req-thread", session="sess-thread")
        req.state = "thinking"
        req.thinking = True
        started = threading.Event()
        woke = threading.Event()

        def worker():
            started.set()
            if req.answer_now.wait(5.0):
                woke.set()

        t = threading.Thread(target=worker)
        t.start()
        self.assertTrue(started.wait(5.0))
        reply = reg.answer_now(session="sess-thread")
        self.assertEqual(reply["request_id"], "req-thread")
        self.assertTrue(woke.wait(5.0))
        t.join(5.0)
        reg.close(req)


class TotalsPersistenceUnit(unittest.TestCase):
    def test_totals_path_of_resolution_and_disable(self):
        self.assertEqual(
            totals_api.totals_path_of(None, "/tmp/demo/model.json"),
            str(Path("/tmp/demo/model.totals.json")),
        )
        self.assertEqual(totals_api.totals_path_of("  /tmp/custom.json  ", "/tmp/demo/model.json"), "/tmp/custom.json")
        self.assertIsNone(totals_api.totals_path_of("off", "/tmp/demo/model.json"))
        self.assertIsNone(totals_api.totals_path_of(" NONE ", "/tmp/demo/model.json"))
        self.assertIsNone(totals_api.totals_path_of(None, None))

    def test_load_add_write_cost_and_reset(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "nested" / "model.totals.json"
            self.assertEqual(totals_api.totals_load_file(path), {})

            # Corrupt and non-dict files return {}
            bad = Path(td) / "bad.json"
            bad.write_text("{not-json", encoding="utf-8")
            self.assertEqual(totals_api.totals_load_file(bad), {})
            arr = Path(td) / "list.json"
            arr.write_text("[1, 2, 3]", encoding="utf-8")
            self.assertEqual(totals_api.totals_load_file(arr), {})

            # Accumulate with legacy aliases + filter invalid values
            totals: dict = {"since": 2000.0, "requests": 1, "prompt_tokens": 100, "reused": 20, "output_tokens": 50}
            saved = {
                "since": 1500.0,
                "requests": 2,
                "prompt": 400,           # legacy alias -> prompt_tokens
                "written": 150,          # legacy alias -> output_tokens
                "reused": 80,
                "prompt_ms": 12.5,
                "decode_ms": float("nan"),     # ignored
                "drafts_offered": -5,          # ignored
                "drafts_accepted": True,       # bool ignored
            }
            totals_api.totals_add_saved(totals, saved)
            self.assertEqual(totals["since"], 1500.0)
            self.assertEqual(totals["requests"], 3)
            self.assertEqual(totals["prompt_tokens"], 500)
            self.assertEqual(totals["reused"], 100)
            self.assertEqual(totals["output_tokens"], 200)
            self.assertEqual(totals["prompt_ms"], 12.5)
            self.assertNotIn("decode_ms", totals)
            self.assertNotIn("drafts_offered", totals)
            self.assertNotIn("drafts_accepted", totals)

            # Cost accounting: (500-100)*2.5 + 100*0.5 + 200*10.0 = 1000 + 50 + 2000 = 3050 / 1e6 = 0.00305
            raw_cost = totals_api.totals_cost(totals, 2.0, 10.0, 2.5, 0.5)
            self.assertTrue(math.isclose(raw_cost, 0.00305, rel_tol=1e-9))

            totals_api.totals_with_cost(totals, 2.0, 10.0, 2.5, 0.5)
            self.assertEqual(totals["cost_usd"], 0.0031)
            self.assertEqual(totals["cost_cache_write_per_million"], 2.5)
            self.assertEqual(totals["cost_cache_hit_per_million"], 0.5)

            # Atomic write creates parent dirs and leaves no .tmp artifacts
            totals_api.totals_write_file(path, totals)
            self.assertTrue(path.is_file())
            self.assertEqual(list(path.parent.glob("*.tmp")), [])
            reloaded = totals_api.totals_load_file(path)
            self.assertEqual(reloaded["requests"], 3)
            self.assertEqual(reloaded["prompt_tokens"], 500)
            self.assertEqual(reloaded["cost_usd"], 0.0031)

            # Reset rotates to .prev.json
            prev = totals_api.totals_reset_file(path)
            self.assertIsNotNone(prev)
            assert prev is not None
            self.assertTrue(prev.is_file())
            self.assertFalse(path.exists())
            self.assertIsNone(totals_api.totals_reset_file(path))
            self.assertIsNone(totals_api.totals_reset_file(None))

    def test_totals_cost_clamps_reused_and_defaults_cache_rates(self):
        # reused > prompt_tokens clamps held to prompt_tokens; cache rates default to in_per_million
        cost = totals_api.totals_cost({"prompt": 1000, "reused": 5000, "written": 500}, 3.0, 12.0)
        # 1000 * 3.0 + 500 * 12.0 = 9000 / 1e6 = 0.009
        self.assertTrue(math.isclose(cost, 0.009, rel_tol=1e-9))


class LifelineSafetyImprovementsUnit(unittest.TestCase):
    def test_reap_stops_remembered_child_and_returns_count(self):
        with tempfile.TemporaryDirectory(prefix="strata-reap-") as td:
            with mock.patch.dict(os.environ, {"XDG_STATE_HOME": td, "LOCALAPPDATA": td}):
                child = lifeline.popen([sys.executable, "-c", "import time; time.sleep(60)"], "engine")
            try:
                self.assertIsNone(child.poll())
                reaped = lifeline.reap(grace=3.0)
                self.assertGreaterEqual(reaped, 1)
                self.assertIsNotNone(child.poll())
                # Second call finds nothing still running
                self.assertEqual(lifeline.reap(grace=1.0), 0)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait(timeout=5)
                lifeline.release(child)

    @unittest.skipIf(os.name == "nt", "POSIX process_group guard test")
    def test_popen_respects_explicit_process_group_and_start_new_session_false(self):
        captured: list[dict] = []

        class _FakeProc:
            pid = 999999

            def poll(self):
                return 0

            def wait(self, timeout=None):
                return 0

        def fake_popen(args, **kw):
            captured.append(dict(kw))
            return _FakeProc()

        with mock.patch.object(lifeline.subprocess, "Popen", side_effect=fake_popen), \
                mock.patch.object(lifeline, "mechanism", return_value="watcher"), \
                mock.patch.object(lifeline, "_watch"), \
                mock.patch.object(lifeline.procs, "write_record", return_value=None):
            # Explicit process_group skips _own_group preexec_fn
            lifeline.popen(["true"], role="engine", process_group=0)
            self.assertNotIn("preexec_fn", captured[-1])

            # start_new_session=False still applies _own_group preexec_fn
            lifeline.popen(["true"], role="engine", start_new_session=False)
            self.assertIn("preexec_fn", captured[-1])

            # start_new_session=True skips _own_group preexec_fn
            lifeline.popen(["true"], role="engine", start_new_session=True)
            self.assertNotIn("preexec_fn", captured[-1])


if __name__ == "__main__":
    unittest.main()
