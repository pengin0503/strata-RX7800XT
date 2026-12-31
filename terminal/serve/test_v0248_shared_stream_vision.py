"""In-flight streams and repeated image requests on the common serving path."""
import hashlib
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from serve import frontend, server

TERMINAL = Path(__file__).resolve().parents[1]

class TestQueueProgress12108(unittest.TestCase):
    def test_queued_ping_does_not_leak_active_prompt_progress(self):
        tok = server.ByteTokenizer()
        eng = server.MockEngine(tok, "hi", max_context=4096)
        svc = server.Service(eng, tok, frontend.ChatTemplate(TERMINAL / "serve/chat_template.jinja"))
        fake_pp = {"total": 20007, "cache": 0, "processed": 20007, "time_ms": 500}
        fake_run = [
            ("ping", "queued"), ("ping", "tool"),
            ("ping", None),
            ("event", frontend.Event("content", "ok")),
            ("done", {"finish": "stop", "prompt_tokens": 5, "completion_tokens": 1}),
        ]
        with mock.patch.object(server, "prompt_progress", return_value=fake_pp):
            chunks = list(server.openai_chunks(svc, {"return_progress": True}, [1, 2], False, None, 10, threading.Event(), run=fake_run))
        # First ping ("queued") MUST yield None (SSE keep-alive comment only, NOT another request's prompt_progress).
        self.assertEqual(chunks[:2], [None, None])
        # Second ping (None = admitted PP line) yields role chunk + prompt_progress chunk.
        pp_chunks = [c for c in chunks if isinstance(c, dict) and "prompt_progress" in c]
        self.assertEqual(len(pp_chunks), 1)
        self.assertEqual(pp_chunks[0]["prompt_progress"], fake_pp)


class TestDynamicVisionCache12048(unittest.TestCase):
    def test_configurable_cache_images_honored_by_batch_and_direct_encode(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            v = server.Vision.__new__(server.Vision)
            v.dir, v.lock, v.cache, v.cache_batches = root, threading.RLock(), {}, 0
            v.cache_limit = 81
            v.stopped = False

            class FakePipe:
                def __init__(self):
                    self.calls = 0
                    self.ans = ""

                def write(self, line):
                    _, img, out = line.split()
                    self.calls += 1
                    (root / out).write_bytes(hashlib.sha256((root / img).read_bytes()).digest())
                    self.ans = "OK 1 1 1 0\n"

                def flush(self):
                    pass

                def readline(self):
                    return self.ans

            pipe = FakePipe()
            v.proc = SimpleNamespace(stdin=pipe, stdout=pipe, poll=lambda: None)
            pics = [b"\x89PNG\r\n\x1a\n" + i.to_bytes(4, "big") for i in range(81)]
            with v.batch():
                for p in pics[:80]:
                    v.encode(p)
            self.assertEqual(len(v.cache), 80)
            self.assertEqual(pipe.calls, 80)
            # Direct encode of 81st image must NOT shrink cache back to 64!
            v.encode(pics[80])
            self.assertEqual(len(v.cache), 81)
            self.assertEqual(pipe.calls, 81)
            # Re-encoding image 0 hits cache (0 new encoder calls)
            v.encode(pics[0])
            self.assertEqual(pipe.calls, 81)
            # Adding 82nd image evicts oldest (pics[1], since pics[0] was touched); re-encoding pics[1] calls the reader
            pic82 = b"\x89PNG\r\n\x1a\n" + (999).to_bytes(4, "big")
            v.encode(pic82)
            self.assertEqual(len(v.cache), 81)
            v.encode(pics[1])
            self.assertEqual(pipe.calls, 83)
