"""#11589 (upstream v0.2.45): opt-in HTTP/1.1 connection reuse (STRATA_HTTP_REUSE=1) keyed by proxy and
CONNECT tunnel target so distinct HTTPS hosts behind one HTTP CONNECT proxy never share a tunnel socket.
Offline: fake connection/response objects, no sockets, no port binding."""
from __future__ import annotations

import http.client
import os
import unittest
import urllib.error
import urllib.request
from unittest import mock

from strata_control import netpolicy as N


class FakeSock:
    def __init__(self):
        self.timeouts = []

    def settimeout(self, val):
        self.timeouts.append(val)


class FakeResp:
    def __init__(self, body=b"ok", status=200, length=None, chunked=False, will_close=False):
        self._body = body
        self.status = status
        self.length = len(body) if length is None else length
        self.chunked = chunked
        self.will_close = will_close
        self.reason = "OK"
        self.url = None
        self.msg = None
        self.read_calls = 0
        self.closed = False

    def read(self, amt=None):
        self.read_calls += 1
        return self._body

    def isclosed(self):
        return self.read_calls > 0 or self.length == 0

    def close(self):
        self.closed = True


class FakeConn(http.client.HTTPSConnection):
    created = []

    def __init__(self, host, timeout=None, **kw):
        self.host = host
        self.timeout = timeout
        self.kw = kw
        self.sock = None                       # new connection: set_tunnel is allowed
        self.tunnel = None
        self.tunnel_headers = None
        self.requests = []
        self.debuglevel = None
        self.closed = False
        self.fail_next = False
        self.resp = FakeResp()
        FakeConn.created.append(self)

    def set_debuglevel(self, level):
        self.debuglevel = level

    def set_tunnel(self, host, headers=None):
        if self.sock is not None:
            raise RuntimeError("Can't set up tunnel for established connection")
        self.tunnel = host
        self.tunnel_headers = headers

    def request(self, method, selector, data, headers, encode_chunked=False):
        if self.sock is None:
            self.sock = FakeSock()                 # a real connection connects here
        self.requests.append((method, selector, headers, encode_chunked))

    def getresponse(self):
        if self.fail_next:
            raise OSError("stale socket")
        return self.resp

    def close(self):
        self.closed = True

    def finish(self):
        self.sock = FakeSock()


class Handler:
    _debuglevel = 0


def _open(http_class, req):
    if not hasattr(req, "timeout"):
        req.timeout = 12.0                       # OpenerDirector.open sets this before calling do_open
    return N._ReuseMixin.do_open(Handler(), http_class, req), N._reuse_pool()


class ReusePool(unittest.TestCase):
    def setUp(self):
        FakeConn.created.clear()
        self.env = mock.patch.dict(os.environ, {}, clear=False)
        self.env.start()
        os.environ.pop("STRATA_HTTP_REUSE", None)
        self.addCleanup(self.env.stop)
        had = hasattr(N._reuse_local, "conns")
        old = getattr(N._reuse_local, "conns", None)
        N._reuse_local.conns = {}
        if had:
            self.addCleanup(setattr, N._reuse_local, "conns", old)
        else:
            self.addCleanup(delattr, N._reuse_local, "conns")

    def test_opt_in_default_off(self):
        self.assertFalse(N.reuse_enabled())
        http_h, https_h = N._handlers(60.0)
        self.assertNotIn(N._ReuseMixin, http_h.__mro__)
        self.assertNotIn(N._ReuseMixin, https_h.__mro__)
        os.environ["STRATA_HTTP_REUSE"] = "1"
        self.assertTrue(N.reuse_enabled())
        http_h, https_h = N._handlers(60.0)
        self.assertIn(N._ReuseMixin, http_h.__mro__)
        self.assertIn(N._ReuseMixin, https_h.__mro__)

    def test_tunnel_target_normalization(self):
        self.assertEqual(N._tunnel_target("huggingface.co", 443), ("huggingface.co", 443))
        self.assertEqual(N._tunnel_target("HF-Mirror.com:8443", 443), ("hf-mirror.com", 8443))
        self.assertEqual(N._tunnel_target("[::1]:8080", 443), ("::1", 8080))
        self.assertEqual(N._tunnel_target("[::1]", 443), ("::1", 443))

    def test_tunnel_key_separates_targets_behind_one_proxy(self):
        def req(url, headers=None):
            r = urllib.request.Request(url, headers=headers or {})
            r.set_proxy("proxy.local:8080", "https")
            return r

        r1 = req("https://huggingface.co/a", {"Proxy-Authorization": "Basic abc"})
        w1, pool = _open(FakeConn, r1)
        w1.read()
        w1.close()
        c1 = FakeConn.created[-1]
        self.assertEqual(c1.tunnel, "huggingface.co")
        self.assertEqual(c1.tunnel_headers, {"Proxy-Authorization": "Basic abc"})
        self.assertNotIn("Proxy-authorization", c1.requests[0][2])
        self.assertIn(c1, pool.values())

        # A different target host through the same proxy must not reuse the first tunnel.
        r2 = req("https://hf-mirror.com/b", {"Proxy-Authorization": "Basic abc"})
        w2, pool = _open(FakeConn, r2)
        c2 = FakeConn.created[-1]
        self.assertIsNot(c1, c2)
        self.assertEqual(c2.tunnel, "hf-mirror.com")
        self.assertEqual(len(pool), 2)
        w2.read()
        w2.close()

        # Repeating the first target reuses its connection without re-tunnelling.
        c1.finish()
        w3, pool = _open(FakeConn, req("https://huggingface.co/c", {"Proxy-Authorization": "Basic abc"}))
        self.assertEqual(len(FakeConn.created), 2)        # no third connection: the first tunnel was reused
        self.assertIs(w3._conn, c1)
        self.assertEqual(len(c1.requests), 2)
        self.assertEqual(c1.sock.timeouts, [12.0])
        w3.read()
        w3.close()

        # Different proxy credentials also get their own tunnel.
        w4, _ = _open(FakeConn, req("https://huggingface.co/d", {"Proxy-Authorization": "Basic xyz"}))
        w4.read()
        w4.close()
        self.assertEqual(len(FakeConn.created), 3)

    def test_direct_connection_and_aborted_response(self):
        url = "https://huggingface.co/file"
        r = urllib.request.Request(url)
        w, pool = _open(FakeConn, r)
        self.assertEqual(next(iter(pool)), ("https", "huggingface.co", None, None, None))
        c = FakeConn.created[-1]
        self.assertIsNone(c.tunnel)
        w.read()
        w.close()
        self.assertIn(c, pool.values())

        # An unfinished response must close the socket and drop the pool entry.
        c.resp = FakeResp(body=b"partial", length=100)
        c.resp.read_calls = 0
        w2, pool = _open(FakeConn, r)
        w2.close()
        self.assertNotIn(("https", "huggingface.co", None, None, None), pool)
        self.assertTrue(c.closed)

    def test_stale_get_reopens_once_and_post_is_not_replayed(self):
        r = urllib.request.Request("https://huggingface.co/file")
        w, pool = _open(FakeConn, r)
        w.read()
        w.close()
        c = FakeConn.created[-1]
        c.finish()
        c.fail_next = True
        reply, _ = _open(FakeConn, r)
        self.assertTrue(c.closed)
        self.assertEqual(len(FakeConn.created), 2)
        self.assertEqual(reply.read(), b"ok")
        reply.close()
        second = FakeConn.created[-1]
        second.finish()
        second.fail_next = True
        with self.assertRaises(urllib.error.URLError):
            _open(FakeConn, urllib.request.Request(r.full_url, data=b"body"))
        self.assertEqual(len(FakeConn.created), 2)
        self.assertTrue(second.closed)


if __name__ == "__main__":
    unittest.main()
