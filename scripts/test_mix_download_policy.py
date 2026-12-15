"""Offline tests: synthetic credentials, .invalid hosts and no network transport."""

from email.message import Message
from io import BytesIO
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import urllib.request
from urllib.response import addinfourl

from scripts import mix_lora_tool as tool


class AdapterRedirects(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name) / "adapter.gguf"
        self.output.write_bytes(b"previous")

    def fetch(self, *redirects):
        self.auth = []

        def transport(_handler, _connection, req, **kwargs):
            hop = len(self.auth)
            self.auth.append(req.get_header("Authorization"))
            headers = Message()
            if hop < len(redirects):
                headers["Location"] = redirects[hop]
                response = addinfourl(BytesIO(), headers, req.full_url, 302)
            else:
                response = addinfourl(BytesIO(b"fixture"), headers, req.full_url, 200)
            response.msg = "fixture"
            return response

        with patch.dict(os.environ, {"HF_TOKEN": "synthetic", "NO_PROXY": "*"}, clear=True), \
             patch.object(tool, "_HF_HOST", "catalog.invalid"), \
             patch("socket.create_connection", side_effect=AssertionError("network not allowed")), \
             patch.object(urllib.request, "_opener", None), \
             patch.object(urllib.request.AbstractHTTPHandler, "do_open", transport):
            tool._download_file_streaming("https://catalog.invalid/start", str(self.output))

    def test_token_never_leaves_origin_or_returns_after_cross_origin(self):
        for target in ("https://cdn.invalid/blob", "https://files.catalog.invalid/blob",
                       "https://catalog.invalid:444/blob"):
            with self.subTest(target=target):
                self.fetch("/same", "https://catalog.invalid:443/same", target, "https://catalog.invalid/return")
                self.assertEqual(self.auth, ["Bearer synthetic"] * 3 + [None, None])
                self.assertEqual(self.output.read_bytes(), b"fixture")

    def test_insecure_redirect_is_rejected_without_following_or_replacing(self):
        with self.assertRaises(ValueError):
            self.fetch("http://catalog.invalid/plain")
        self.assertEqual(self.auth, ["Bearer synthetic"])
        self.assertEqual(self.output.read_bytes(), b"previous")
        self.assertFalse(list(self.output.parent.glob("*.part")))
