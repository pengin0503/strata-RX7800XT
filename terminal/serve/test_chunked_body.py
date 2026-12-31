"""#893 / #894: a request body sent as Transfer-Encoding: chunked (a relay or proxy) is decoded, on every route that
reads a body; a malformed or oversized one is a 400 / 413, not an empty body. Incomplete chunked framing must not
apply an otherwise valid JSON body.

    python -m unittest serve.test_chunked_body -v
"""
import io
import json
import socket
import tracemalloc
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve
import serve.server as server

ROOT = Path(__file__).resolve().parent.parent
CRLF = b"\r\n"


def chunked(data: bytes, size: int = 7, trailers: bytes = b"") -> bytes:
    out = b""
    for i in range(0, len(data), size):
        piece = data[i:i + size]
        out += b"%x;ext=1" % len(piece) + CRLF + piece + CRLF
    return out + b"0" + CRLF + trailers + CRLF


class ChunkedBody(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = MockEngine(tok, "hello there", max_context=4096)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def send(self, head: bytes, body: bytes):
        """-> (status, JSON body) of one raw request."""
        with socket.create_connection(("127.0.0.1", self.port), timeout=20) as s:
            s.sendall(b"POST " + head + b"Host: 127.0.0.1" + CRLF + b"Connection: close" + CRLF + CRLF + body)
            s.shutdown(socket.SHUT_WR)
            data = b""
            while True:
                piece = s.recv(65536)
                if not piece:
                    break
                data += piece
        status = int(data.split(b" ", 2)[1])
        payload = data.split(CRLF + CRLF, 1)[1]
        return status, (json.loads(payload) if payload.strip().startswith(b"{") else payload)

    def chat(self, extra: bytes, body: bytes):
        return self.send(b"/v1/chat/completions HTTP/1.1" + CRLF + b"Content-Type: application/json" + CRLF + extra, body)

    def test_chunked_accumulator_only_keeps_one_body(self):
        n, size = 192, 16384

        class Body:
            chunks = 0

            def readline(self, _):
                if self.chunks < n:
                    self.chunks += 1
                    return b"4000\r\n"
                if self.chunks == n:
                    self.chunks += 1
                    return b"0\r\n"
                return b"\r\n"

            def read(self, num):
                return b"\r\n" if num == 2 else bytes([self.chunks]) * num

        handler = object.__new__(self.httpd.RequestHandlerClass)
        handler.rfile = Body()
        tracemalloc.start()
        try:
            body = handler._read_chunked(n * size)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(len(body), n * size)
        self.assertEqual(body[::size], bytes(range(1, n + 1)))
        self.assertLess(peak, n * size * 1.5)

    def test_a_chunked_chat_request_is_read(self):
        req = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}).encode()
        status, body = self.chat(b"Transfer-Encoding: chunked" + CRLF, chunked(req))
        self.assertEqual(status, 200, body)
        self.assertIn("choices", body)

    def test_chunked_wins_over_content_length(self):
        req = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}).encode()
        status, body = self.chat(b"Transfer-Encoding: chunked" + CRLF + b"Content-Length: 3" + CRLF,
                                 chunked(req, trailers=b"X-Trailer: 1" + CRLF))
        self.assertEqual(status, 200, body)

    def test_a_content_length_request_is_unchanged(self):
        req = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}).encode()
        status, body = self.chat(b"Content-Length: %d" % len(req) + CRLF, req)
        self.assertEqual(status, 200, body)

    def test_large_fixed_body_never_requests_an_allocation_the_size_of_the_body(self):
        body=b"x"*(3<<20)
        class Reader(io.BytesIO):
            def read(self,n=-1):
                if n>1<<20:
                    raise AssertionError("unbounded fixed-body read")
                return super().read(n)
            def read1(self,n):
                if n>1<<20:
                    raise AssertionError("unbounded fixed-body read1")
                return super().read(min(n,137021))
        h=object.__new__(self.httpd.RequestHandlerClass)
        h.headers={"Content-Length":str(len(body))}
        h.rfile=Reader(body)
        self.assertEqual(h._body(),body)

    def test_body_read_timeout_has_an_explicit_status(self):
        class Reader:
            def read(self,n=-1): raise TimeoutError("stalled")
            read1=read
        h=object.__new__(self.httpd.RequestHandlerClass)
        h.headers={"Content-Length":"16"}
        h.rfile=Reader()
        with self.assertRaises(server.BadBody) as cm:
            h._body()
        self.assertEqual(cm.exception.status,408)

    def test_a_bad_chunk_size_is_a_400(self):
        status, body = self.chat(b"Transfer-Encoding: chunked" + CRLF, b"zz" + CRLF + b"{}" + CRLF + b"0" + CRLF + CRLF)
        self.assertEqual(status, 400, body)
        self.assertIn("chunk", body["error"]["message"])

    def test_a_truncated_chunked_body_is_a_400(self):
        status, body = self.chat(b"Transfer-Encoding: chunked" + CRLF, b"10" + CRLF + b"{}")
        self.assertEqual(status, 400, body)

    def test_an_oversized_chunked_body_is_a_413_and_is_never_allocated(self):
        old = server.CHUNKED_BODY_MAX
        server.CHUNKED_BODY_MAX = 1000
        try:
            status, body = self.chat(b"Transfer-Encoding: chunked" + CRLF, b"FFFFFFFF" + CRLF)   # announces 4 GiB
            self.assertEqual(status, 413, body)
            status, body = self.chat(b"Transfer-Encoding: chunked" + CRLF, chunked(b"x" * 3000, size=500))
            self.assertEqual(status, 413, body)
        finally:
            server.CHUNKED_BODY_MAX = old

    def test_a_chunked_settings_body_is_read_too(self):
        body = json.dumps({"defaults": {"temperature": 0.5}}).encode()
        head = (b"/settings HTTP/1.1" + CRLF + b"Content-Type: application/json" + CRLF +
                b"Transfer-Encoding: chunked" + CRLF)
        status, got = self.send(head, chunked(body))
        self.assertEqual(status, 200, got)

    def assert_settings_body_rejected(self, extra: bytes, body: bytes):
        previous = dict(self.svc.shared)
        self.addCleanup(self.svc.set_shared, previous)
        before = self.svc.set_shared({"temperature": 0.7})
        head = b"/settings HTTP/1.1" + CRLF + b"Content-Type: application/json" + CRLF + extra
        status, got = self.send(head, body)
        self.assertEqual((status, self.svc.shared), (400, before), got)

    def test_incomplete_chunked_trailers_do_not_change_settings(self):
        body = json.dumps({"defaults": {"temperature": 0.5}}).encode()
        prefix = chunked(body)[:-len(CRLF)]                 # the zero chunk, without the terminating blank line
        for tail in (b"", b"X-Trailer: 1", b"X-Trailer: 1" + CRLF, b"\r", b"\n", b" " + CRLF):
            with self.subTest(tail=tail):
                self.assert_settings_body_rejected(b"Transfer-Encoding: chunked" + CRLF, prefix + tail)

    def test_chunked_trailer_limit_does_not_change_settings(self):
        body = json.dumps({"defaults": {"temperature": 0.5}}).encode()
        prefix = chunked(body)[:-len(CRLF)]
        for end in (b"", CRLF):
            with self.subTest(end=end):
                trailers = (b"X-Trailer: 1" + CRLF) * 64 + end
                self.assert_settings_body_rejected(b"Transfer-Encoding: chunked" + CRLF, prefix + trailers)

    def test_an_overlong_chunked_trailer_does_not_change_settings(self):
        body = json.dumps({"defaults": {"temperature": 0.5}}).encode()
        trailers = b"X-Trailer: " + b"x" * 8193 + CRLF
        self.assert_settings_body_rejected(b"Transfer-Encoding: chunked" + CRLF, chunked(body, trailers=trailers))

    def test_truncated_fixed_body_does_not_apply_valid_json_prefix(self):
        body = json.dumps({"defaults": {"temperature": 0.5}}).encode()
        self.assert_settings_body_rejected(b"Content-Length: %d" % (len(body) + 1) + CRLF, body)

    def test_reject_non_decimal_lengths_and_python_only_hex_spellings(self):
        body = json.dumps({"defaults": {"temperature": 0.5}}).encode()
        for size in (b"+" + str(len(body)).encode(), b"0_" + str(len(body)).encode()):
            self.assert_settings_body_rejected(b"Content-Length: " + size + CRLF, body)
        for size in (b"+%x" % len(body), b"0x%x" % len(body), b"0_%x" % len(body)):
            self.assert_settings_body_rejected(b"Transfer-Encoding: chunked" + CRLF,
                                                size + CRLF + body + CRLF + b"0" + CRLF + CRLF)

    def test_reject_invalid_trailer_header(self):
        body = json.dumps({"defaults": {"temperature": 0.5}}).encode()
        for trailer in (b"NoColon", b"White Space:invalid", b":empty"):
            self.assert_settings_body_rejected(b"Transfer-Encoding: chunked" + CRLF,
                                                chunked(body, trailers=trailer + CRLF))

    def test_complete_settings_bodies_still_apply(self):
        previous = dict(self.svc.shared)
        self.addCleanup(self.svc.set_shared, previous)
        body = json.dumps({"defaults": {"temperature": 0.5}}).encode()
        for extra, framed in ((b"Content-Length: %d" % len(body) + CRLF, body),
                              (b"Transfer-Encoding: chunked" + CRLF, chunked(body)),
                              (b"Transfer-Encoding: chunked" + CRLF,
                               chunked(body, trailers=(b"X-Trailer: 1" + CRLF) * 63))):
            with self.subTest(extra=extra, size=len(framed)):
                self.svc.set_shared({"temperature": 0.7})
                head = b"/settings HTTP/1.1" + CRLF + b"Content-Type: application/json" + CRLF + extra
                status, got = self.send(head, framed)
                self.assertEqual((status, self.svc.shared), (200, {"temperature": 0.5}), got)

    def test_unsupported_transfer_codings_cannot_reach_settings(self):
        body = json.dumps({"defaults": {"temperature": 0.5}}).encode()
        for headers, framed in (
                (b"Transfer-Encoding: gzip" + CRLF + b"Content-Length: %d" % len(body) + CRLF, body),
                (b"Transfer-Encoding: gzip, chunked" + CRLF, chunked(body)),
                (b"Transfer-Encoding: chunked" + CRLF + b"Transfer-Encoding: gzip" + CRLF, chunked(body)),
                (b"Transfer-Encoding: chunked, chunked" + CRLF, chunked(body))):
            with self.subTest(headers=headers):
                self.assert_settings_body_rejected(headers, framed)

    def test_control_and_json_share_decimal_length_contract(self):
        for value in (b"+2", b"0_2", b"-1"):
            with self.subTest(value=value):
                head = (b"/unload HTTP/1.1" + CRLF + b"Content-Type: application/json" + CRLF
                        + b"Content-Length: " + value + CRLF)
                self.assertEqual(self.send(head, b"{}")[0], 400)

    def test_expired_chunked_control_body_is_not_complete(self):
        from io import BytesIO
        from unittest.mock import Mock
        import time
        h = object.__new__(self.httpd.RequestHandlerClass)
        h.rfile = BytesIO(chunked(b"{}"))
        h.connection = Mock()
        with self.assertRaisesRegex(server.BadBody, "deadline"):
            h._read_chunked(65536, keep=False, deadline=time.monotonic() - 1)

    def test_numeric_overflow_and_deep_json_do_not_change_settings(self):
        for body in (b'{"defaults":{"temperature":0.5},"nested":[1e999]}',
                     b'{"defaults":{"temperature":0.5},"nested":[-1e999],"nested":0}',
                     b'{"defaults":{"temperature":0.5},"nested":' + b"[" * 2000 + b"0" + b"]" * 2000 + b"}"):
            self.assert_settings_body_rejected(b"Content-Length: %d" % len(body) + CRLF, body)

    def test_duplicate_origin_and_host_are_ambiguous(self):
        body = b'{"defaults":{"temperature":0.5}}'
        extra = b"Content-Length: %d" % len(body) + CRLF
        for framing in (b"Host: localhost" + CRLF,
                        (b"Origin: http://127.0.0.1:%d" % self.port) + CRLF + b"Origin: https://foreign.example" + CRLF):
            self.assert_settings_body_rejected(extra + framing, body)

    def test_malformed_origin_is_a_refusal_not_a_dropped_connection(self):
        body = b'{"defaults":{"temperature":0.5}}'
        head = (b"/settings HTTP/1.1" + CRLF + b"Content-Type: application/json" + CRLF
                + b"Content-Length: %d" % len(body) + CRLF + b"Origin: http://[invalid" + CRLF)
        before = dict(self.svc.shared)
        self.assertEqual(self.send(head, body)[0], 403)
        self.assertEqual(self.svc.shared, before)

    def test_lora_body_limit_applies_before_native_body_allocation(self):
        head = b"/v1/loras/scale HTTP/1.1" + CRLF + b"Content-Type: application/json" + CRLF
        for framing, data in ((b"Content-Length: 1048577" + CRLF, b"{}"),
                              (b"Transfer-Encoding: chunked" + CRLF, b"100001" + CRLF)):
            with self.subTest(framing=framing):
                status, _ = self.send(head + framing, data)
                self.assertEqual(status, 413)

    def test_chunked_control_deadline_survives_slow_chunk_line(self):
        import threading
        import time
        head = (b"POST /unload HTTP/1.1" + CRLF + b"Host: 127.0.0.1" + CRLF +
                b"Content-Type: application/json" + CRLF + b"Transfer-Encoding: chunked" + CRLF + CRLF)
        with socket.create_connection(("127.0.0.1", self.port), timeout=5) as conn:
            conn.sendall(head)
            stop = threading.Event()
            def trickle():
                for part in b"00000002\r\n{}\r\n0\r\n\r\n":
                    if stop.wait(0.3):
                        return
                    try:
                        conn.sendall(bytes([part]))
                    except OSError:
                        return
            writer = threading.Thread(target=trickle, daemon=True)
            start = time.monotonic()
            writer.start()
            try:
                conn.settimeout(3)
                reply = conn.recv(4096)
                self.assertIn(b" 400 ", reply.split(CRLF, 1)[0])
                self.assertLess(time.monotonic() - start, 3)
            finally:
                stop.set()
                writer.join(2)

    def test_a_chunked_control_body_is_consumed(self):
        head = (b"/unload HTTP/1.1" + CRLF + b"Content-Type: application/json" + CRLF +
                b"Transfer-Encoding: chunked" + CRLF)
        status, got = self.send(head, chunked(b"{}"))
        self.assertIn(status, (200, 409), got)


if __name__ == "__main__":
    unittest.main()
