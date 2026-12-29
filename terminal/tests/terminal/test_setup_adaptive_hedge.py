"""#8265/#12098 (upstream v0.2.45): opt-in adaptive per-host concurrency + tail-stall hedge
(STRATA_DL_ADAPTIVE=1). Offline: injected clock and fake ranged responses, no sockets or port binding."""
from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import setup

URL = "https://huggingface.co/org/model/resolve/main/file.gguf"


class FakeRange:
    def __init__(self, body: bytes, start: int, end: int, total: int, delay: float = 0.0):
        self.body = body[start:end + 1]
        self.status = 206
        self.headers = {"Content-Range": f"bytes {start}-{end}/{total}", "Content-Length": str(end - start + 1)}
        self.delay = delay
        self.pos = 0
        self.url = URL

    def geturl(self):
        return self.url

    def read(self, amt=None):
        if self.delay:
            time.sleep(self.delay)
        if amt is None:
            out, self.pos = self.body[self.pos:], len(self.body)
            return out
        out = self.body[self.pos:self.pos + amt]
        self.pos += len(out)
        return out

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeSource:
    def __init__(self, url=URL):
        self._url = url
        self.etag = None

    def get(self):
        return self._url

    def resolve(self):
        return self._url


class AdaptiveHedge(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {}, clear=False)
        self.env.start()
        os.environ.pop("STRATA_DL_ADAPTIVE", None)
        os.environ.pop("STRATA_DL_CONNECTIONS", None)
        self.addCleanup(self.env.stop)

    def test_host_classification_and_opt_in_default(self):
        self.assertFalse(setup.adaptive_enabled())
        self.assertTrue(setup._is_china_or_mirror_host("https://hf-mirror.com/a/b"))
        self.assertTrue(setup._is_china_or_mirror_host("https://www.modelscope.cn/models/a/b"))
        self.assertFalse(setup._is_china_or_mirror_host(URL))
        os.environ["STRATA_DL_ADAPTIVE"] = "1"
        self.assertTrue(setup.adaptive_enabled())

    def test_controller_initial_ramp_and_backoff(self):
        now = [100.0]
        clock = lambda: now[0]
        ctrl = setup.AdaptiveConcurrency(URL, 16, clock=clock, cooldown_s=30.0, ramp_chunks=3)
        self.assertEqual(ctrl.target, setup.ADAPTIVE_INIT_DEFAULT)
        mirror = setup.AdaptiveConcurrency("https://hf-mirror.com/a/b", 16, clock=clock)
        self.assertEqual(mirror.target, setup.ADAPTIVE_INIT_CHINA)
        explicit = setup.AdaptiveConcurrency(URL, 16, explicit=True, clock=clock)
        self.assertFalse(explicit.adaptive)

        for i in range(3):
            ctrl.on_chunk_ok(1e6 * (i + 1))
        self.assertEqual(ctrl.target, 10)
        self.assertEqual(ctrl.events[0][1], "ramp")

        before = ctrl.target
        ctrl.on_error("http 429")
        self.assertEqual(ctrl.target, max(setup.ADAPTIVE_MIN_CONNS, before // 2))
        self.assertEqual(ctrl.events[-1][1], "backoff")
        # in cooldown: clean chunks do not ramp
        for _ in range(6):
            ctrl.on_chunk_ok(1e9)
        self.assertEqual(ctrl.target, max(setup.ADAPTIVE_MIN_CONNS, before // 2))
        now[0] += 31.0
        for _ in range(3):
            ctrl.on_chunk_ok(1e9)
        self.assertGreater(ctrl.target, max(setup.ADAPTIVE_MIN_CONNS, before // 2))

    def test_hedge_pick_prefers_slow_tail_and_respects_limits(self):
        now = [100.0]
        st = setup._Pieces(4 * setup.DL_CHUNK, {3}, 2, clock=lambda: now[0], hedge_enabled=True)
        st.flight[0], st.flight_since[0] = setup.DL_CHUNK, now[0] - 2.0         # fast
        st.flight[1], st.flight_since[1] = setup.DL_CHUNK, now[0] - 2.0         # fast
        st.flight[2], st.flight_since[2] = setup.DL_CHUNK // 8, now[0] - 30.0   # tail stall
        self.assertEqual(st.hedge_pick(min_wait=3.0), 2)
        self.assertEqual(st.raced[2], [100.0])
        # same piece cannot be raced again before min_wait
        self.assertNotEqual(st.hedge_pick(min_wait=3.0), 2)
        now[0] += 4.0
        self.assertEqual(st.hedge_pick(min_wait=3.0), 2)
        now[0] += 4.0
        self.assertEqual(len(st.raced[2]), 2)
        self.assertIsNone(st.hedge_pick(min_wait=3.0))     # at HEDGE_MAX_EXTRA now

    def test_hedge_race_commits_same_bytes_safely(self):
        with mock.patch.object(setup, "DL_CHUNK", 4096):
            body = bytes((i * 37 + 11) % 256 for i in range(4096))
            total = len(body)
            st = setup._Pieces(total, set(), 2, concurrency=setup.AdaptiveConcurrency(URL, 4), hedge_enabled=True)
            src = FakeSource()
            with tempfile.TemporaryDirectory() as td:
                part = Path(td) / "f.part"
                part.touch()
                calls = [0]
                def fake_urlopen(req, *a, **kw):
                    rng = req.get_header("Range")
                    start, end = (int(x) for x in rng[len("bytes="):].split("-"))
                    delay = 0.002 if calls[0] == 0 else 0.0
                    calls[0] += 1
                    return FakeRange(body, start, end, total, delay=delay)
                # A slow normal reader and a fast hedge reading the same piece concurrently.
                with mock.patch.object(setup, "_urlopen", side_effect=fake_urlopen):
                    with open(part, "r+b", buffering=0) as f:
                        slow = threading.Thread(target=setup._fetch_run, args=(src, st, f, [0]))
                        slow.start()
                        time.sleep(0.01)
                        hedge = threading.Thread(target=setup._fetch_run, args=(src, st, f, [0], True))
                        hedge.start()
                        hedge.join(2.0)
                        slow.join(2.0)
                self.assertEqual(st.done, {0})
                self.assertEqual(part.read_bytes(), body)

    def test_parallel_download_with_adaptive_opt_in_fills_every_byte(self):
        os.environ["STRATA_DL_ADAPTIVE"] = "1"
        with mock.patch.object(setup, "DL_CHUNK", 4096), \
             mock.patch.object(setup, "_probe_ranges", return_value=True):
            body = bytes((i * 17 + 3) % 256 for i in range(3 * 4096))
            total = len(body)
            def fake_urlopen(req, *a, **kw):
                rng = req.get_header("Range")
                start, end = (int(x) for x in rng[len("bytes="):].split("-"))
                return FakeRange(body, start, end, total)
            with tempfile.TemporaryDirectory() as td:
                part = Path(td) / "f.part"
                with mock.patch.object(setup, "_urlopen", side_effect=fake_urlopen):
                    ok = setup.parallel_download(URL, part, total, "f", 4, "f", quiet=True)
                self.assertTrue(ok)
                self.assertEqual(part.read_bytes(), body)


if __name__ == "__main__":
    unittest.main()
