"""HTTP calls to this computer's own servers (127.0.0.1, localhost, ::1) never go through a proxy.

`urllib.request.urlopen` follows the system proxy (HTTP_PROXY, the Windows registry, a PAC file). A school or office PC sends
`http://127.0.0.1:PORT/health` to that proxy, which cannot reach it, and Strata then reports a healthy server as "did not answer".
Everything that talks to a local server uses `urlopen` below; any other address is passed on unchanged.
"""

from __future__ import annotations

import urllib.error
import urllib.request
from urllib.parse import urlsplit


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, "redirects are not followed on loopback requests", headers, fp)


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)
_LOCAL = {"127.0.0.1", "localhost", "::1"}
_ALLOWED_SCHEMES = {"http", "https"}
DEFAULT_TIMEOUT_S: float = 30.0


def is_loopback(url: str) -> bool:
    try:
        parsed = urlsplit(url)
        return parsed.scheme.lower() in _ALLOWED_SCHEMES and (parsed.hostname or "").lower() in _LOCAL
    except ValueError:
        return False


def urlopen(request, timeout: float | None = None):
    url = request if isinstance(request, str) else request.full_url
    effective_timeout = DEFAULT_TIMEOUT_S if timeout is None else timeout
    if is_loopback(url):
        return _OPENER.open(request, timeout=effective_timeout)
    return urllib.request.urlopen(request, timeout=effective_timeout)
