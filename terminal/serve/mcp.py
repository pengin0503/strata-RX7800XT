"""serve/mcp.py - tools from MCP (Model Context Protocol) servers for the web app's chats.

The user lists servers in the run config (`"mcp_servers"`, or Claude Desktop's `"mcpServers"` block pasted as is) or
in a separate file (`--mcp-config`).  Each one is either a program Strata starts (`command`, `args`, `env`, `cwd`:
the stdio transport, newline-delimited JSON-RPC 2.0 on its stdin/stdout) or an address (`url`, `headers`: the
Streamable HTTP transport, JSON-RPC POSTed, answered as JSON or as an event stream).  Both are implemented here with
the standard library only; no MCP SDK is needed.

`McpHub` owns every configured server: it starts them in the background when the server starts, offers their tools to
the model as OpenAI function tools named `<server>__<tool>` (two servers may both have a `search`), and routes a call
back to the server that has it.  A server that does not start is left out with one log line; the chat works without
it.  A server that stops later (a crash) is started again on its next call.

Tool results reach the model as text: the MCP content blocks joined, capped at `max_result_chars` (a directory tree or
a web page can be megabytes, far more than a context holds) with a note saying so.  A failed call - the tool's own
error, a crash, a timeout - becomes a result that starts with "error:", so the model can react instead of the chat
breaking.
"""
from __future__ import annotations
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import collections
import base64
import functools
import hashlib
from pathlib import Path
import json
import math
import os

try:
    from strata_control.atomic import replace as _atomic_replace
except ImportError:
    _atomic_replace = os.replace
import re
import shutil
import signal
import subprocess
import threading
import time
import http.client
import urllib.error
import urllib.parse
import urllib.request

from serve import lifeline

PROTOCOL = "2025-06-18"               # the MCP revision Strata asks for; the server's answer is used as given
# image_results: None = not set in the config, which means on when the loaded model has a picture reader (#2343, the owner's rule
# that every picture-capable model reads pictures by default); true / false in the config decide it (resolve_image_results)
DEFAULTS = {"timeout_s": 60.0, "max_result_chars": 20000, "max_rounds": 8, "start_timeout_s": 120.0, "image_results": None}


def resolve_image_results(settings: dict, has_picture_reader: bool) -> bool:
    """Whether MCP tool images reach the model: the config's mcp.image_results when it says true or false, else on exactly
    when the loaded model has a picture reader (#2343)."""
    value = settings.get("image_results")
    return value if isinstance(value, bool) else bool(has_picture_reader)


class McpError(RuntimeError):
    """A server answered with an error, stopped, or could not be reached."""


class McpTimeout(McpError):
    pass


class McpCancelled(McpError):
    """The chat was stopped while the call ran."""


class _Slot:
    """One request waiting for its response."""
    __slots__ = ("done", "msg", "error", "submitted")

    def __init__(self):
        self.done = threading.Event()
        self.msg = None
        self.error = None
        self.submitted = False


class McpSessionGone(McpError):
    """An HTTP server no longer knows our session (it was restarted) and refused the request: nothing ran, so a new
    session may send it again."""


_SESSION_WORD = re.compile(r"\bsession", re.I)
_GONE_WORD = re.compile(r"unknown|invalid|expired|not found|no valid|missing|terminated|reinitiali[sz]e", re.I)
_CLEAN_NAME_RE = re.compile(r"[^A-Za-z0-9_-]")
_HEADER_CTRL_RE = re.compile(r"[\r\n\0]")
_JSON_SEPARATORS = (",", ":")
_JSON_COMPACT_ENCODE = json.JSONEncoder(ensure_ascii=False, separators=_JSON_SEPARATORS).encode
_JSON_ENCODE = json.JSONEncoder(ensure_ascii=False).encode
_SESSION_GONE_CODES = frozenset((-32600, -32001, -32000))
_ALLOWED_HTTP_SCHEMES = frozenset(("http", "https"))
_SERVER_INFO_KEYS = frozenset(("name", "title", "version"))
_ROUTABLE_STATUSES = frozenset(("ready", "stopped"))
_STATUS_SETTINGS_KEYS = ("timeout_s", "max_result_chars", "max_rounds")
_IMAGE_TYPES = {
    "image/png": ("png", b"\x89PNG\r\n\x1a\n"),
    "image/jpeg": ("jpg", b"\xff\xd8\xff"),
    "image/webp": ("webp", b"RIFF"),
}


class _HttpOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        scheme = urllib.parse.urlsplit(newurl).scheme.lower()
        if scheme not in _ALLOWED_HTTP_SCHEMES:
            raise urllib.error.URLError(f"blocked redirect to unsupported scheme: {scheme!r}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_HTTP_OPENER = urllib.request.build_opener(_HttpOnlyRedirectHandler)


def _valid_timeout(timeout) -> float:
    if isinstance(timeout, (int, float)) and not isinstance(timeout, bool) and math.isfinite(timeout) and timeout > 0:
        return float(timeout)
    return float(DEFAULTS["timeout_s"])


def _session_gone_error(err: dict) -> bool:
    """A JSON-RPC error that says the session is unknown: "Unknown session id '...'; client should reinitialize"
    (-32600), "Session not found" (-32001), "Bad Request: No valid session ID provided" (-32000 / -32600)."""
    msg = str(err.get("message") or "")
    return err.get("code") in _SESSION_GONE_CODES and bool(_SESSION_WORD.search(msg) and _GONE_WORD.search(msg))


def _session_gone_text(body: str) -> bool:
    """The same for the body of an HTTP 400 (a JSON-RPC error object, or one in a list)."""
    try:
        parsed = json.loads(body)
    except ValueError:
        return False
    for m in parsed if isinstance(parsed, list) else (parsed,):
        if isinstance(m, dict) and isinstance(m.get("error"), dict) and _session_gone_error(m["error"]):
            return True
    return False


def _check_cancel(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise McpCancelled("stopped")


def _wait(slot: _Slot, timeout: float, cancel: threading.Event | None, what: str):
    """Wait for a response, checking the chat's stop button and the deadline a few times a second."""
    timeout = _valid_timeout(timeout)
    if cancel is None:
        if not slot.done.wait(timeout):
            raise McpTimeout(f"{what} timed out after {timeout:g} s")
    else:
        deadline = time.monotonic() + timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                _check_cancel(cancel)
                raise McpTimeout(f"{what} timed out after {timeout:g} s")
            if slot.done.wait(0.05 if rem > 0.05 else rem):
                break
            _check_cancel(cancel)
    _check_cancel(cancel)  # a response and Stop may arrive together
    if slot.error:
        raise slot.error
    msg = slot.msg
    if not isinstance(msg, dict):
        raise McpError("the server returned a malformed response")
    if "error" in msg:
        err = msg["error"] if isinstance(msg["error"], dict) else {"message": str(msg["error"])}
        raise McpError(f"{err.get('message') or 'error'} (code {err.get('code')})")
    res = msg.get("result")
    return res if isinstance(res, dict) else {}


# ------------------------------------------------------------------------------------------------ transports
class StdioTransport:
    """A server Strata starts: JSON-RPC messages one per line on its stdin and stdout; its stderr is its log."""
    kind = "stdio"

    def __init__(self, name: str, cfg: dict):
        self.name, self.cfg = name, cfg
        self.proc = None
        self.lock = threading.Lock()                    # the pending requests
        self.write_lock = threading.Lock()              # stdin; separate, so a full pipe can't block the reader
        self.pending: dict[int, _Slot] = {}
        self.next_id = 0
        self.stderr = collections.deque(maxlen=40)       # its last log lines, for the error message when it fails
        self.protocol = PROTOCOL
        self.ended = False

    def start(self):
        if self.proc is not None:
            self.close()
        self.ended = False
        env = dict(os.environ)
        env.update({str(k): str(v) for k, v in (self.cfg.get("env") or {}).items()})
        command = str(self.cfg["command"])
        # On Windows `npx`, `uvx` and friends are .cmd files that CreateProcess finds only with their extension
        exe = shutil.which(command, path=env.get("PATH")) or command
        extra = {}
        if os.name == "nt":
            extra["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            extra["start_new_session"] = True           # its own process group, so close() ends its children too
        try:
            self.proc = lifeline.popen([exe, *[str(a) for a in self.cfg.get("args") or []]], "mcp", stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=self.cfg.get("cwd") or None,
                                       env=env, **extra)
        except OSError as e:
            raise McpError(f"could not start {command!r}: {e}") from None
        self._err_reader = threading.Thread(target=self._read_stderr, daemon=True)
        self._err_reader.start()
        threading.Thread(target=self._read, daemon=True).start()

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None and not getattr(self, "ended", False)

    MAX_STDOUT_LINE_BYTES = 16 * 1024 * 1024
    MAX_STDERR_LINE_BYTES = 64 * 1024

    @staticmethod
    def _lines(f, max_line_bytes: int = MAX_STDOUT_LINE_BYTES):
        """A pipe's lines (bounded per line to prevent OOM) until it closes."""
        try:
            while True:
                raw = f.readline(max_line_bytes + 1)
                if not raw:
                    return
                if len(raw) > max_line_bytes and not raw.endswith(b"\n"):
                    # Drain oversized line remainder to the next newline or EOF.
                    while True:
                        chunk = f.readline(65536)
                        if not chunk or chunk.endswith(b"\n"):
                            break
                    continue
                yield raw
        except (OSError, ValueError):
            return

    def _read_stderr(self):
        p = self.proc
        if p is None or p.stderr is None:
            return
        for raw in self._lines(p.stderr, self.MAX_STDERR_LINE_BYTES):
            line = raw.decode("utf-8", "replace").rstrip()
            if line:
                self.stderr.append(line)
                if os.environ.get("STRATA_DEBUG"):
                    print(f"[mcp {self.name}] {line}", flush=True)

    def _read(self):
        p = self.proc
        if p is None or p.stdout is None:
            self.ended = True
            return
        for raw in self._lines(p.stdout):
            raw = raw.strip()
            if not raw:
                continue
            line = raw.decode("utf-8", "replace")
            try:
                msg = json.loads(line)
            except ValueError:                           # a server that prints to stdout; the spec forbids it
                self.stderr.append(line)
                continue
            for m in msg if isinstance(msg, list) else (msg,):
                if isinstance(m, dict):
                    self._dispatch(m)
        self.ended = True
        # the server's last log line says why it stopped: let the stderr reader take it first (the pipe closes with
        # the process), or the error raced it and said only "the server stopped"
        self._err_reader.join(1.0)
        code = p.poll()
        err = McpError(f"the server stopped{f' (exit code {code})' if code is not None else ''}{self._tail()}")
        with self.lock:
            slots, self.pending = list(self.pending.values()), {}
        for s in slots:
            s.error = err
            s.done.set()

    def _tail(self) -> str:
        return f": {self.stderr[-1][:300]}" if self.stderr else ""

    def _dispatch(self, m: dict):
        if "method" in m:
            if "id" in m:                                # a request from the server: we offer no client features
                try:
                    if m["method"] == "ping":
                        self._send({"jsonrpc": "2.0", "id": m["id"], "result": {}})
                    else:
                        self._send({"jsonrpc": "2.0", "id": m["id"],
                                    "error": {"code": -32601, "message": f"method not supported: {m['method']}"}})
                except McpError:
                    pass
            return                                       # notifications (log messages, list changes): not used
        with self.lock:
            slot = self.pending.pop(m.get("id"), None)
        if slot is not None:                             # an answer to a call that timed out is simply dropped
            slot.msg = m
            slot.done.set()

    def _send(self, msg: dict, cancel: threading.Event | None = None):
        p = self.proc
        if p is None or p.stdin is None:
            raise McpError(f"the server stopped{self._tail()}")
        data = _JSON_COMPACT_ENCODE(msg).encode("utf-8") + b"\n"
        try:
            with self.write_lock:
                _check_cancel(cancel)
                p.stdin.write(data)
                p.stdin.flush()
        except (OSError, ValueError):
            raise McpError(f"the server stopped{self._tail()}") from None

    def request(self, method: str, params: dict, timeout: float, cancel=None):
        _check_cancel(cancel)
        if not self.alive():
            raise McpError(f"the server is not running{self._tail()}")
        slot = _Slot()
        with self.lock:
            self.next_id += 1
            rid = self.next_id
            self.pending[rid] = slot
        try:
            self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}, cancel)
            slot.submitted = True
            return _wait(slot, timeout, cancel, method)
        except (McpTimeout, McpCancelled) as e:
            with self.lock:
                self.pending.pop(rid, None)
            if slot.submitted and not slot.done.is_set():  # no notice for a tool we did not send, or already finished
                try:
                    self.notify("notifications/cancelled", {"requestId": rid, "reason": str(e)})
                except McpError:
                    pass
            raise
        except BaseException:
            with self.lock:
                self.pending.pop(rid, None)
            raise

    def notify(self, method: str, params: dict | None = None):
        self._send({"jsonrpc": "2.0", "method": method, **({"params": params} if params is not None else {})})

    def close(self):
        """As the spec says: close its stdin, give it a moment to exit, then end it (and what it started)."""
        p = self.proc
        if p is None:
            return
        self.proc = None
        if p.stdin is not None:
            try:
                p.stdin.close()
            except OSError:
                pass
        try:
            p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self._kill_tree(p)
        lifeline.release(p)
        for f in (p.stdout, p.stderr):
            if f is not None:
                try:
                    f.close()
                except OSError:
                    pass

    @staticmethod
    def _kill_tree(p):
        try:
            if os.name == "nt":                          # npx.cmd -> node: end the whole tree
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=10)
            else:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
        except (OSError, subprocess.SubprocessError):
            pass
        try:
            p.kill()
        except OSError:
            pass
        try:
            p.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            pass


class HttpTransport:
    """A server at an address (Streamable HTTP): every message is a POST; the answer is JSON or an event stream that
    carries it.  The session id the server hands out at `initialize` rides on every later request."""
    kind = "http"

    MAX_RESPONSE_BYTES = 16 * 1024 * 1024

    def __init__(self, name: str, cfg: dict):
        url = str(cfg["url"]).strip()
        scheme = urllib.parse.urlsplit(url).scheme.lower()
        if scheme not in _ALLOWED_HTTP_SCHEMES:
            raise McpError(f"unsupported MCP HTTP URL scheme: {scheme!r}")
        self.name, self.url = name, url
        self.headers = {}
        for k, v in (cfg.get("headers") or {}).items():
            ks, vs = str(k), str(v)
            if _HEADER_CTRL_RE.search(ks) or _HEADER_CTRL_RE.search(vs):
                raise McpError(f"invalid control character in MCP HTTP header {ks!r}")
            self.headers[ks] = vs
        self._base_headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": "strata",
            **self.headers,
        }
        self.session = None
        self.protocol = None                             # sent as MCP-Protocol-Version once negotiated
        self.next_id = 0
        self.lock = threading.Lock()
        self.broken = None

    def start(self):
        pass

    def alive(self) -> bool:
        return self.broken is None

    def _headers(self) -> dict:
        h = dict(self._base_headers)
        if self.session:
            h["Mcp-Session-Id"] = self.session
        if self.protocol:
            h["MCP-Protocol-Version"] = self.protocol
        return h

    @staticmethod
    def _http_opener():
        return _HTTP_OPENER

    def _post(self, msg: dict, rid, timeout: float, slot: _Slot | None, cancel: threading.Event | None = None):
        try:
            req = urllib.request.Request(
                self.url,
                data=_JSON_COMPACT_ENCODE(msg).encode("utf-8"),
                headers=self._headers(),
                method="POST",
            )
            if slot is not None:
                with self.lock:
                    _check_cancel(cancel)
                    slot.submitted = True
            with self._http_opener().open(req, timeout=timeout) as r:
                if r.headers.get("Mcp-Session-Id"):
                    sid = str(r.headers["Mcp-Session-Id"])
                    if not _HEADER_CTRL_RE.search(sid):
                        self.session = sid
                if slot is None:                         # a notification: 202, nothing to read
                    return
                ctype = r.headers.get("Content-Type", "")
                if "text/event-stream" in ctype:
                    found = self._from_events(r, rid)
                else:
                    body = r.read(self.MAX_RESPONSE_BYTES + 1)
                    if len(body) > self.MAX_RESPONSE_BYTES:
                        raise McpError("the server's response exceeded the size limit")
                    found = None
                    parsed = json.loads(body) if body.strip() else None
                    for m in parsed if isinstance(parsed, list) else (parsed,):
                        if isinstance(m, dict) and m.get("id") == rid and "method" not in m:
                            found = m
                if found is None:
                    raise McpError("the server's answer did not contain a response")
                err = found.get("error")
                if self.session and isinstance(err, dict) and _session_gone_error(err):
                    # some servers answer a session they no longer know with a JSON-RPC error in a 200 (#6014)
                    self.broken = McpSessionGone("the server ended the session")
                    raise McpSessionGone(f"{err.get('message')} (code {err.get('code')})")
                slot.msg = found
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read(65536).decode("utf-8", "replace")
            except OSError:
                pass
            finally:
                try:
                    e.close()
                except (OSError, http.client.HTTPException, AttributeError):
                    pass
            detail = body[:300]
            gone = bool(self.session) and (e.code == 404 or (e.code == 400 and _session_gone_text(body)))
            if gone:                                     # the session expired: a restart starts a new one
                self.broken = McpSessionGone("the server ended the session")
            err = (McpSessionGone if gone else McpError)(f"HTTP {e.code} {e.reason}{': ' + detail if detail else ''}")
            if slot is None:
                raise err from None
            slot.error = err
        except (OSError, http.client.HTTPException, ValueError, McpError) as e:
            err = e if isinstance(e, McpError) else McpError(f"could not reach {self.url}: {e}")
            if slot is None:
                raise err from None
            slot.error = err
        finally:
            if slot is not None:
                slot.done.set()

    @classmethod
    def _from_events(cls, r, rid):
        """Read the event stream until the event that answers `rid` (it may carry notifications first)."""
        data = []
        total_bytes = 0
        max_bytes = cls.MAX_RESPONSE_BYTES
        readline = getattr(r, "readline", None)
        it = None if readline is not None else iter(r)
        while True:
            remaining = max_bytes - total_bytes
            raw = readline(remaining + 1) if readline is not None else next(it, b"")
            if not raw:
                break
            total_bytes += len(raw)
            if total_bytes > max_bytes:
                raise McpError("the server's event stream exceeded the size limit")
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if line.startswith("data:"):
                data.append(line[5:].lstrip(" "))
            elif not line and data:
                found = cls._match_event_data(data, rid)
                data.clear()
                if found is not None:
                    return found
        return cls._match_event_data(data, rid) if data else None

    @staticmethod
    def _match_event_data(data: list[str], rid):
        try:
            m = json.loads(data[0] if len(data) == 1 else "\n".join(data))
        except ValueError:
            return None
        for x in m if isinstance(m, list) else (m,):
            if isinstance(x, dict) and x.get("id") == rid and "method" not in x:
                return x
        return None

    def request(self, method: str, params: dict, timeout: float, cancel=None):
        _check_cancel(cancel)
        if self.broken:
            raise self.broken
        with self.lock:
            self.next_id += 1
            rid = self.next_id
        slot = _Slot()
        timeout = _valid_timeout(timeout)
        # the POST runs on its own thread so the stop button and the deadline are noticed while it waits
        threading.Thread(target=self._post, args=({"jsonrpc": "2.0", "id": rid, "method": method, "params": params},
                                                  rid, timeout + 5, slot, cancel), daemon=True).start()
        try:
            return _wait(slot, timeout, cancel, method)
        except (McpTimeout, McpCancelled) as e:
            with self.lock:
                notify = slot.submitted and not slot.done.is_set()
            if notify:
                threading.Thread(target=self._quiet_notify, args=("notifications/cancelled",
                                                                  {"requestId": rid, "reason": str(e)}), daemon=True).start()
            raise

    def _quiet_notify(self, method, params):
        try:
            self.notify(method, params)
        except McpError:
            pass

    def notify(self, method: str, params: dict | None = None):
        self._post({"jsonrpc": "2.0", "method": method, **({"params": params} if params is not None else {})},
                   None, 10, None)

    def close(self):
        if not self.session:
            return
        try:                                             # end the session on the server (it may not allow that)
            req = urllib.request.Request(self.url, headers=self._headers(), method="DELETE")
            with self._http_opener().open(req, timeout=3):
                pass
        except urllib.error.HTTPError as e:
            try:
                e.close()
            except (OSError, http.client.HTTPException, AttributeError):
                pass
        except (OSError, http.client.HTTPException, ValueError):
            pass


# ------------------------------------------------------------------------------------------------ one server
class McpServer:
    """One configured server: started once (and again after it stopped), with the tools it listed."""

    def __init__(self, name: str, cfg: dict, settings: dict):
        self.name, self.cfg, self.settings = name, cfg, settings
        self.kind = "http" if cfg.get("url") else "stdio"
        self.status = "idle"             # idle -> starting -> ready | failed; ready -> stopped when it ends
        self.error = None
        self.tools: list[dict] = []
        self.info: dict = {}
        self.transport = None
        self.lock = threading.Lock()
        self.last_start = 0.0

    def start(self) -> bool:
        with self.lock:
            return self._start()

    def _start(self) -> bool:
        if self.transport is not None:
            self.transport.close()
        self.status, self.error, self.last_start = "starting", None, time.monotonic()
        t = HttpTransport(self.name, self.cfg) if self.kind == "http" else StdioTransport(self.name, self.cfg)
        self.transport = t
        timeout = float(self.settings["start_timeout_s"])
        try:
            t.start()
            res = t.request("initialize", {"protocolVersion": PROTOCOL, "capabilities": {},
                                           "clientInfo": {"name": "strata", "title": "Strata", "version": "1"}},
                            timeout)
            t.protocol = str(res.get("protocolVersion") or PROTOCOL)
            sinfo = res.get("serverInfo")
            self.info = {k: v for k, v in (sinfo if isinstance(sinfo, dict) else {}).items() if k in _SERVER_INFO_KEYS}
            self.info["protocol"] = t.protocol
            t.notify("notifications/initialized")
            tools, cursor = [], None
            for _ in range(100):                         # pages; a server that never stops paging is cut off
                try:
                    page = t.request("tools/list", {"cursor": cursor} if cursor else {}, timeout)
                except McpError as e:
                    if "code -32601" in str(e) and not tools:   # a server without tools (prompts/resources only)
                        break
                    raise
                tools.extend(x for x in page.get("tools") or () if isinstance(x, dict) and x.get("name"))
                cursor = page.get("nextCursor")
                if not cursor:
                    break
            self.tools, self.status = tools, "ready"
            names = ", ".join(x["name"] for x in tools[:8]) + (", ..." if len(tools) > 8 else "")
            print(f"[strata] MCP server {self.name!r}: {len(tools)} tool{'s' * (len(tools) != 1)}"
                  f"{' (' + names + ')' if tools else ''}", flush=True)
            return True
        except McpError as e:
            self.status, self.error, self.tools = "failed", str(e), []
            t.close()
            print(f"[strata] MCP server {self.name!r} did not start: {e}. Its tools are left out; the chat works "
                  "without them.", flush=True)
            return False

    def call(self, tool: str, arguments: dict, timeout: float, cancel=None) -> dict:
        for attempt in (1, 2):
            _check_cancel(cancel)
            with self.lock:
                _check_cancel(cancel)  # don't restart the worker for a cancelled waiter
                if self.transport is None or not self.transport.alive():
                    # it stopped since its last call (a crash, an expired session): start it again; one that failed
                    # to start is tried again at most every 10 s, so a broken command does not run on every call.
                    # Callers that saw the same expired session wait here for one new session, not one each.
                    if self.status == "failed" and time.monotonic() - self.last_start < 10:
                        raise McpError(f"the server is not running ({self.error or 'it stopped'})")
                    print(f"[strata] MCP server {self.name!r} had stopped; starting it again", flush=True)
                    if not self._start():
                        raise McpError(f"the server could not be started again: {self.error}")
                t = self.transport
            try:
                return t.request("tools/call", {"name": tool, "arguments": arguments}, timeout, cancel)
            except McpSessionGone as e:
                # the server was restarted and refused the call without running it (#6014): a new session sends it
                # once more; a server that forgets the new session as well gets no third try
                with self.lock:
                    if self.transport is t:
                        self.status, self.error = "stopped", str(e)
                if attempt == 2:
                    raise
            except McpError as e:
                if not t.alive():
                    with self.lock:
                        if self.transport is t:
                            self.status, self.error = "stopped", str(e)
                raise

    def close(self):
        with self.lock:
            if self.transport is not None:
                self.transport.close()
            if self.status in ("ready", "starting"):
                self.status = "stopped"


# ------------------------------------------------------------------------------------------------ the hub
def result_text(result: dict) -> str:
    """An MCP tool result as the text the model reads: the text blocks as they are, other blocks named."""
    if not isinstance(result, dict):
        return ""
    content = result.get("content")
    if isinstance(content, list) and len(content) == 1:
        block = content[0]
        if isinstance(block, dict) and block.get("type") == "text":
            return str(block.get("text", ""))
    parts = []
    for block in content or ():
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text":
            parts.append(str(block.get("text", "")))
        elif kind == "resource":
            res = block.get("resource")
            res = res if isinstance(res, dict) else {}
            parts.append(str(res["text"]) if "text" in res else f"[resource {res.get('uri', '')} "
                                                                  f"({res.get('mimeType', 'binary')}), not shown]")
        elif kind == "resource_link":
            parts.append(f"[resource link: {block.get('name') or ''} {block.get('uri', '')}]".replace("  ", " "))
        elif kind in ("image", "audio"):
            size = len(block.get("data") or "") * 3 // 4
            parts.append(f"[{kind} ({block.get('mimeType', '?')}, {size:,} bytes): not shown to the model]")
        else:
            parts.append(_JSON_ENCODE(block))
    if not parts and result.get("structuredContent") is not None:
        return _JSON_ENCODE(result["structuredContent"])
    return "\n".join(parts)


def cache_images(result, directory):
    """Keep raster tool outputs outside chat history; never expose arbitrary tool paths."""
    if not isinstance(result, dict):
        return []
    images = []
    directory = Path(directory)
    dir_ready = False
    for block in result.get("content") or ():
        if not isinstance(block, dict):
            continue
        if len(images) >= 4:
            break
        if block.get("type") != "image":
            continue
        mime = block.get("mimeType")
        if mime not in _IMAGE_TYPES:
            continue
        encoded = block.get("data")
        if not isinstance(encoded, str) or len(encoded) > 24_000_000:
            continue
        try:
            data = base64.b64decode(encoded, validate=True)
        except (ValueError, TypeError):
            continue
        ext, magic = _IMAGE_TYPES[mime]
        if not data.startswith(magic) or (ext == "webp" and data[8:12] != b"WEBP"):
            continue
        if not dir_ready:
            directory.mkdir(parents=True, exist_ok=True)
            dir_ready = True
        name = hashlib.sha256(data).hexdigest() + "." + ext
        target = directory / name
        if not target.exists():
            temporary = directory / (name + "." + os.urandom(8).hex() + ".tmp")
            try:
                temporary.write_bytes(data)
                _atomic_replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
        images.append({"url": "tool-media/" + name, "mimeType": mime, "name": "tool-image." + ext})
    return images


@functools.lru_cache(maxsize=512)
def _clean_str(text: str) -> str:
    return _CLEAN_NAME_RE.sub("_", text) or "x"


def _clean(name: str) -> str:
    return _clean_str(name if isinstance(name, str) else str(name))


class McpHub:
    """Every configured server, and the merged, namespaced tool list the model sees."""

    def __init__(self, servers: dict[str, dict], settings: dict | None = None):
        self.media_dir = None
        self.settings = {**DEFAULTS, **(settings or {})}
        self.servers = {name: McpServer(name, cfg, self.settings) for name, cfg in servers.items()}
        self.threads: list[threading.Thread] = []
        self._routes: dict[str, tuple[McpServer, str]] = {}
        self._routes_sig: tuple | None = None
        self._template_tools_cache: tuple[dict, ...] | None = None

    def start(self, wait: bool = False):
        """Start every server on its own thread (npx may download a package first: that must not delay the chat)."""
        self.threads = [threading.Thread(target=s.start, daemon=True, name=f"mcp-{s.name}")
                        for s in self.servers.values()]
        for t in self.threads:
            t.start()
        if wait:
            self.wait(None)

    def wait(self, timeout: float | None) -> None:
        """Wait (up to `timeout` s in all) for servers that are still starting."""
        end = None if timeout is None else time.monotonic() + timeout
        for t in self.threads:
            t.join(None if end is None else max(0.0, end - time.monotonic()))

    def _routes_signature(self) -> tuple:
        return tuple((s.status, id(s.tools), len(s.tools)) for s in self.servers.values())

    def routes(self) -> dict[str, tuple[McpServer, str]]:
        """tool name the model sees -> (server, the tool's own name).  A server that stopped after it was ready keeps
        its tools here: a call starts it again."""
        sig = self._routes_signature()
        if sig == self._routes_sig:
            return self._routes
        out = {}
        for s in self.servers.values():
            if s.status not in _ROUTABLE_STATUSES:
                continue
            prefix = _clean(s.name) + "__"
            for t in s.tools:
                tname = t["name"]
                name = (prefix + _clean(tname))[:64]
                n = 2
                while name in out:                       # two names that differ only in cleaned characters
                    name = f"{name[:60]}_{n}"
                    n += 1
                out[name] = (s, tname)
        self._routes = out
        self._routes_sig = sig
        self._template_tools_cache = None
        return out

    def template_tools(self, exclude=()) -> list[dict]:
        """The tools in the chat template's form ({name, description, parameters}); `exclude`: names the request
        brought itself (those win)."""
        routes = self.routes()
        cached = self._template_tools_cache
        if cached is None:
            built = []
            by_server: dict[int, dict[str, dict]] = {}
            for name, (s, tool) in routes.items():
                tmap = by_server.get(id(s))
                if tmap is None:
                    tmap = {x["name"]: x for x in list(s.tools) if isinstance(x, dict) and x.get("name")}
                    by_server[id(s)] = tmap
                t = tmap.get(tool)
                if t is None:
                    continue
                schema = t.get("inputSchema") if isinstance(t.get("inputSchema"), dict) else {}
                built.append({"name": name, "description": str(t.get("description") or t.get("title") or ""),
                              "parameters": schema or {"type": "object", "properties": {}}})
            cached = tuple(built)
            self._template_tools_cache = cached
        if not exclude:
            return [dict(t) for t in cached]
        exclude_set = exclude if isinstance(exclude, (set, frozenset)) else set(exclude)
        return [dict(t) for t in cached if t["name"] not in exclude_set]

    def openai_tools(self) -> list[dict]:
        return [{"type": "function", "function": t} for t in self.template_tools()]

    def call(self, name: str, arguments: dict, cancel: threading.Event | None = None) -> dict:
        """Run one tool -> {"ok", "text" (what the model reads, capped), "chars" (its full length), "truncated",
        "ms", "server", "tool"}.  Errors become text starting with "error:"; only McpCancelled is raised."""
        _check_cancel(cancel)
        t0 = time.monotonic()
        server, tool = self._routes.get(name) or self.routes().get(name, (None, name))
        out = {"server": server.name if server else None, "tool": tool}
        if server is None:
            text, ok = f"error: there is no tool named {name!r}", False
        else:
            try:
                res = server.call(tool, arguments if isinstance(arguments, dict) else {},
                                  float(self.settings["timeout_s"]), cancel)
                _check_cancel(cancel)
                text, ok = result_text(res), not res.get("isError")
                if ok and self.settings["image_results"] and self.media_dir is not None:
                    try:
                        images = cache_images(res, self.media_dir)
                    except OSError as e:
                        print(f"[strata] MCP image cache unavailable: {e}", file=sys.stderr, flush=True)
                    else:
                        if images:
                            out["images"] = images
                if not ok:
                    text = "error: " + (text or "the tool reported an error")
            except McpCancelled:
                raise
            except McpError as e:
                text, ok = f"error: {e}", False
        cap = int(self.settings["max_result_chars"])
        full = len(text)
        truncated = cap > 0 and full > cap
        if truncated:
            text = text[:cap] + (f"\n\n[... truncated: the tool returned {full:,} characters; only the first "
                                 f"{cap:,} are shown]")
        imgs = out.get("images")
        if ok and imgs:
            media_dir = Path(self.media_dir)
            out["model_content"] = [{"type": "text", "text": text.replace(": not shown to the model]", ": image attached]")}] + [
                {"type": "image", "source": str(media_dir / im["url"].rsplit("/", 1)[-1])}
                for im in imgs]
        out.update(ok=ok, text=text, chars=full, truncated=truncated,
                   ms=int((time.monotonic() - t0) * 1000))
        return out

    def status(self) -> dict:
        """GET /mcp: every server, its state and its tools (for the web app)."""
        routes = self.routes()
        names_by_server: dict[int, dict[str, str]] = {}
        for n, (srv, tool) in routes.items():
            sid = id(srv)
            mapping = names_by_server.get(sid)
            if mapping is None:
                mapping = {}
                names_by_server[sid] = mapping
            mapping[tool] = n
        servers = []
        for s in self.servers.values():
            names = names_by_server.get(id(s)) or {}
            servers.append({"name": s.name, "transport": s.kind, "status": s.status, "error": s.error,
                            "info": s.info,
                            "tools": [{"name": names.get(t["name"], t["name"]), "tool": t["name"],
                                       "description": str(t.get("description") or "")[:300]} for t in s.tools]})
        return {"servers": servers, "tools": len(routes),
                "settings": {k: self.settings[k] for k in _STATUS_SETTINGS_KEYS}}

    def close(self):
        for s in self.servers.values():
            try:
                s.close()
            except (OSError, RuntimeError, AttributeError):
                pass


# ------------------------------------------------------------------------------------------------ config
def _check_server(name, cfg, where) -> dict:
    if not isinstance(cfg, dict):
        raise SystemExit(f"[strata] {where}: MCP server {name!r} must be an object with \"command\" or \"url\"")
    if cfg.get("url"):
        if cfg.get("type") == "sse":
            raise SystemExit(f"[strata] {where}: MCP server {name!r} uses the old SSE transport (\"type\": \"sse\"); "
                             "Strata speaks Streamable HTTP - most servers offer it at /mcp")
        if not isinstance(cfg.get("headers") or {}, dict):
            raise SystemExit(f"[strata] {where}: MCP server {name!r}: \"headers\" must be an object")
        return cfg
    if not isinstance(cfg.get("command"), str) or not cfg["command"].strip():
        raise SystemExit(f"[strata] {where}: MCP server {name!r} needs \"command\" (a program to start) or \"url\"")
    if not isinstance(cfg.get("args") or [], list):
        raise SystemExit(f"[strata] {where}: MCP server {name!r}: \"args\" must be a list")
    if not isinstance(cfg.get("env") or {}, dict):
        raise SystemExit(f"[strata] {where}: MCP server {name!r}: \"env\" must be an object")
    return cfg


def servers_from(block, where: str) -> dict[str, dict]:
    """{"name": {...}} with the entries checked; `"disabled": true` leaves one out."""
    if block is None:
        return {}
    if not isinstance(block, dict):
        raise SystemExit(f"[strata] {where}: the MCP servers must be an object {{\"name\": {{...}}}}")
    return {str(n): _check_server(n, c, where) for n, c in block.items()
            if not (isinstance(c, dict) and c.get("disabled") is True)}


def settings_from(cfg: dict) -> dict:
    """The run config's optional `"mcp"` block: timeout_s, max_result_chars, max_rounds, start_timeout_s, image_results."""
    out = {}
    raw_mcp = cfg.get("mcp")
    for key, value in (raw_mcp if isinstance(raw_mcp, dict) else {}).items():
        number = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        if key == "image_results":
            if not isinstance(value, bool):
                raise SystemExit(f"[strata] config mcp.{key}={value!r}: expected a boolean")
            out[key] = value
        elif key in ("timeout_s", "start_timeout_s"):
            if not number or value <= 0:
                raise SystemExit(f"[strata] config mcp.{key}={value!r}: expected a number of seconds > 0")
            out[key] = float(value)
        elif key in ("max_result_chars", "max_rounds"):
            if not number or value != int(value) or value < 1:
                raise SystemExit(f"[strata] config mcp.{key}={value!r}: expected a positive integer")
            out[key] = int(value)
        else:
            print(f"[strata] config mcp.{key}={value!r}: unknown key, ignored", flush=True)
    return out


def hub_from_config(cfg: dict, mcp_config_path: str | None = None) -> McpHub | None:
    """The run config's `"mcp_servers"` (or `"mcpServers"`) plus the servers in the --mcp-config file (Claude
    Desktop's format: {"mcpServers": {...}}); a name in both takes the file's entry.  None when there are none."""
    servers = {}
    servers.update(servers_from(cfg.get("mcp_servers"), "config mcp_servers"))
    servers.update(servers_from(cfg.get("mcpServers"), "config mcpServers"))
    if mcp_config_path:
        try:
            with open(mcp_config_path, encoding="utf-8-sig") as f:
                data = json.load(f)
        except (OSError, ValueError) as e:
            raise SystemExit(f"[strata] --mcp-config {mcp_config_path}: {e}") from None
        block = data.get("mcpServers", data.get("mcp_servers")) if isinstance(data, dict) else None
        if block is None:
            raise SystemExit(f"[strata] --mcp-config {mcp_config_path}: expected {{\"mcpServers\": {{...}}}}")
        servers.update(servers_from(block, f"--mcp-config {mcp_config_path}"))
    if not servers:
        return None
    return McpHub(servers, settings_from(cfg))


if __name__ == "__main__":                               # python -m serve.mcp config.json: list what a config offers
    if len(sys.argv) > 1:
        with open(sys.argv[1], encoding="utf-8-sig") as _f:
            _cfg = json.load(_f)
    else:
        _cfg = {}
    hub = hub_from_config(_cfg if isinstance(_cfg, dict) else {},
                          sys.argv[2] if len(sys.argv) > 2 else None)
    if hub is None:
        sys.exit("no MCP servers configured")
    try:
        hub.start(wait=True)
        print(json.dumps(hub.status(), indent=1))
    finally:
        hub.close()
