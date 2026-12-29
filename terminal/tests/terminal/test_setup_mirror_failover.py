"""#11924 (upstream v0.2.45): unified mirror failover HF/ModelScope/hf-mirror + HF_ENDPOINT consistency.
Opt-in STRATA_DL_FAILOVER=1; offline tests with fake network responses, no sockets or port binding."""
from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import setup
from strata_control import netpolicy

CANON = "https://huggingface.co/test-org/test-model/resolve/main/tiny.gguf"
HM = "https://hf-mirror.com/test-org/test-model/resolve/main/tiny.gguf"
MS = "https://www.modelscope.cn/models/test-org/test-model/resolve/master/tiny.gguf"


class FakeHead:
    def __init__(self, length):
        self.headers = {"Content-Length": str(length)}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeGet:
    def __init__(self, body):
        self.status = 200
        self.headers = {}
        self._buf = io.BytesIO(body)

    def read(self, amt=None):
        return self._buf.read(amt) if amt else self._buf.read()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class MirrorFailover(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {}, clear=False)
        self.env.start()
        for name in ("STRATA_DL_FAILOVER", "STRATA_SOURCE", "HF_ENDPOINT", "MODELSCOPE_ENDPOINT"):
            os.environ.pop(name, None)
        setup._sources.clear()
        self.addCleanup(self.env.stop)
        self.addCleanup(setup._sources.clear)

    def test_rehost_and_canonical_url(self):
        self.assertEqual(setup.hf_rehost(CANON), CANON)
        self.assertEqual(setup._canonical_hf_url(CANON), CANON)
        self.assertEqual(setup._canonical_hf_url(HM), CANON)
        self.assertEqual(setup._canonical_hf_url(MS), None)
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com/"
        self.assertEqual(setup.hf_endpoint(), "https://hf-mirror.com")
        self.assertEqual(setup.hf_rehost(CANON), HM)
        repo = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"
        self.assertEqual(setup.hf(repo), f"https://hf-mirror.com/{repo}/resolve/{setup.HF_REVISIONS[repo]}/")
        self.assertEqual(setup._canonical_hf_url(HM), CANON)

    def test_candidate_order_auto_hf_endpoint_and_modelscope(self):
        self.assertEqual([u for u, _ in setup._model_download_candidates(CANON)], [CANON, HM])
        self.assertEqual(setup._model_download_candidates(MS), [(MS, None)])

        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        self.assertEqual([u for u, _ in setup._model_download_candidates(CANON)], [HM, CANON])

        os.environ.pop("HF_ENDPOINT", None)
        os.environ["STRATA_SOURCE"] = "modelscope"
        with mock.patch.object(setup, "ms_file", return_value=("test-org/test-model", "tiny.gguf")), \
             mock.patch.object(setup, "ms_url", return_value=MS):
            self.assertEqual([u for u, _ in setup._model_download_candidates(CANON)], [MS, CANON, HM])

    def test_failover_error_classification(self):
        self.assertTrue(setup._is_failover_error(urllib.error.HTTPError(CANON, 503, "down", {}, None)))
        self.assertTrue(setup._is_failover_error(urllib.error.HTTPError(CANON, 200, "ok", {}, None)) is False)
        self.assertTrue(setup._is_failover_error(netpolicy.NetFailure("huggingface.co", "no_answer")))
        self.assertTrue(setup._is_failover_error(TimeoutError("timed out")))
        self.assertTrue(setup._is_failover_error(urllib.error.URLError(TimeoutError("timed out"))))
        self.assertTrue(setup._is_failover_error(OSError("html challenge page")))
        self.assertFalse(setup._is_failover_error(ValueError("bad pin")))

    def test_claim_part_keeps_piece_when_url_is_a_known_mirror(self):
        with tempfile.TemporaryDirectory() as td:
            part = Path(td) / "tiny.gguf.part"
            src = part.with_name(part.name + ".src")
            chunks = part.with_name(part.name + ".chunks")
            part.write_bytes(b"data")
            chunks.write_text("{}")
            src.write_text(json.dumps({"url": CANON, "etag": "abc"}))
            setup._claim_part(part, HM, mirrors=(CANON, HM))
            self.assertEqual(part.read_bytes(), b"data")
            self.assertTrue(chunks.is_file())
            self.assertEqual(json.loads(src.read_text()), {"url": HM, "etag": None})
            setup._claim_part(part, MS, mirrors=(CANON, HM))
            self.assertFalse(part.exists())
            self.assertFalse(chunks.exists())

    def test_download_fails_over_to_second_mirror_and_verifies_pin(self):
        body = b"data"
        expect = (len(body), hashlib.sha256(body).hexdigest())
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "tiny.gguf"
            os.environ["STRATA_DL_FAILOVER"] = "1"
            seen = []

            def fake_open_net(req, *a, **kw):
                seen.append(req.full_url)
                if req.full_url == CANON:
                    raise urllib.error.HTTPError(CANON, 503, "unavailable", {}, None)
                return FakeHead(len(body))

            def fake_urlopen(req, *a, **kw):
                seen.append(req.full_url)
                return FakeGet(body)

            with mock.patch.object(setup, "acquisition"), \
                 mock.patch.object(setup, "_open_net", side_effect=fake_open_net), \
                 mock.patch.object(setup, "_urlopen", side_effect=fake_urlopen), \
                 mock.patch("strata_control.discovery.find_in_hf_cache", return_value=None):
                setup.download(CANON, dst, expect=expect)
            self.assertEqual(dst.read_bytes(), body)
            self.assertTrue(setup.done(dst))
            self.assertIn(HM, seen)

    def test_failover_off_keeps_single_candidate_behavior(self):
        body = b"data"
        expect = (len(body), hashlib.sha256(body).hexdigest())
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "tiny.gguf"
            with mock.patch.object(setup, "acquisition"), \
                 mock.patch("strata_control.discovery.find_in_hf_cache", return_value=None), \
                 mock.patch.object(setup, "_open_net", side_effect=urllib.error.HTTPError(CANON, 503, "down", {}, None)):
                with self.assertRaises(SystemExit):
                    setup.download(CANON, dst, expect=expect)
            self.assertFalse(dst.exists())


if __name__ == "__main__":
    unittest.main()
