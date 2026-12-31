# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/context_compress.py - opt-in BETA compression of large tool outputs on API requests.

Every transform is a deterministic, position-independent function of `(text, tool_name)` so earlier
turns' compressed tool results stay byte-identical on follow-up turns and preserve KV-cache prefix reuse.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping
from html.parser import HTMLParser
from typing import Any

OFF = "off"
AUTO = "auto"
LOSSLESS = "lossless"
TOOL = "tool"
MODES = (AUTO, LOSSLESS, TOOL)
AUTO_WATERMARK_RATIO = 0.75
USAGE = 'context_compress: "off", "auto", "lossless", "tool", or {"mode": one of them}'

EXCLUDED_TOOLS = frozenset({
    "read", "read_file", "view", "view_file", "cat",
    "read_mcp_resource", "artifact_read", "lsp",
    "edit", "edit_file", "multiedit", "multi_edit",
    "write", "write_file",
    "patch", "apply_patch",
    "replace_file_content", "multi_replace_file_content",
    "str_replace", "str_replace_editor",
    "copy",
    "skill", "load_skill",
    "artifact_create", "artifact_update", "artifact_delete",
    "todo", "todowrite", "board", "team",
})

_MIN_COMPRESS_CHARS = 512
_MIN_LOSSY_CHARS = 4000
_MIN_PLAIN_CHARS = 8000
_ERROR_PROTECT_MAX_CHARS = 12000
_MIN_SAVINGS_CHARS = 64

_ANSI_RE = re.compile(r"\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|\[[0-9;?]*[ -/]*[@-~])")
_EXIT_NONZERO_RE = re.compile(r"^exit\s+[1-9]\d*(?:\s|$)")
_SEARCH_LINE_RE = re.compile(r"^([^\s:][^:\n]*):(\d+):(.*)$")
_LOG_LINE_RE = re.compile(
    r"^(?:\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}|\[\d+/\d+\]|\s*(?:warning|note|info|debug|trace)\b"
    r"|\s*(?:Compiling|Building|Linking|Installing|Fetching|Downloading|Running|Collecting)\b"
    r"|\s*test .+ \.\.\. (?:ok|PASSED|FAILED|ignored|skipped)\b)",
    re.IGNORECASE,
)
_ERROR_LINE_RE = re.compile(
    r"(?:\berror\b[:\[]|\bfailed\b|\bfatal\b|\bpanic:|\btraceback\b"
    r"|\bexception\b|\bassert(?:ion)?(?:error)?\b|\bsummary\b)",
    re.IGNORECASE,
)
_HTML_DIV_RE = re.compile(r"</div", re.IGNORECASE)
_HTML_BODY_OR_SCRIPT_RE = re.compile(r"</(?:body|script)", re.IGNORECASE)
_WS_RUN_RE = re.compile(r"[ \t]+")

# Bounded LRU cache for deterministic compress_text() results so multi-turn conversations do not
# re-scan historical tool outputs on every turn.
_CACHE_MAX_ENTRIES = 256
_CACHE_MAX_BYTES = 8 * 1024 * 1024
_CACHE_LOCK = threading.Lock()
_CACHE: OrderedDict[tuple[str, str], tuple[str, int]] = OrderedDict()
_CACHE_BYTES = 0


def _env_get(env_name: str, env: Mapping[str, str] | None = None) -> tuple[str | None, str]:
    """Read STRATA_<env_name>, falling back to XESTRATA_<env_name> for compatibility."""
    env_map = os.environ if env is None else env
    for prefix in ("STRATA_", "XESTRATA_"):
        key = prefix + env_name
        if key in env_map:
            return env_map[key], key
    return None, "STRATA_" + env_name


def _parse_mode_token(value: Any) -> str | None:
    if isinstance(value, bool):
        return TOOL if value else OFF
    if isinstance(value, str):
        v = value.strip().lower()
        if v in (OFF, "false", "0", "none"):
            return OFF
        if v == AUTO:
            return AUTO
        if v == LOSSLESS:
            return LOSSLESS
        if v in (TOOL, "on", "true", "1"):
            return TOOL
    return None


def parse(value: Any, where: str = "context_compress") -> dict[str, str] | str | None:
    """Parse a request, header, shared setting, or config value -> "off" or {"mode": ...}; None if unset."""
    if value is None or value == "":
        return None
    mode = _parse_mode_token(value.get("mode")) if (isinstance(value, dict) and set(value) <= {"mode"}) else _parse_mode_token(value)
    if mode is not None:
        return OFF if mode == OFF else {"mode": mode}
    raise ValueError(USAGE.replace("context_compress", where, 1))


def setting(cfg: dict[str, Any] | None, env: Mapping[str, str] | None = None) -> dict[str, str] | str | None:
    """Server default: STRATA_CONTEXT_COMPRESS (or XESTRATA_CONTEXT_COMPRESS) when set, else config."""
    v, env_key = _env_get("CONTEXT_COMPRESS", env=env)
    if v is not None and str(v).strip():
        return parse(v, env_key)
    return parse((cfg or {}).get("context_compress"), 'config "context_compress"')


def name(value: Any) -> str:
    """Display name for /props and /metrics."""
    return value["mode"] if isinstance(value, dict) else OFF


def _is_excluded(tool_name: str | None) -> bool:
    if not tool_name:
        return False
    low = tool_name.strip().lower()
    if low in EXCLUDED_TOOLS:
        return True
    if "__" in low and low.rsplit("__", 1)[-1] in EXCLUDED_TOOLS:
        return True
    if "." in low and low.rsplit(".", 1)[-1] in EXCLUDED_TOOLS:
        return True
    return False


def _strip_ansi_and_cr(text: str) -> str:
    cleaned = _ANSI_RE.sub("", text) if "\x1b" in text else text
    if "\r" not in cleaned:
        return cleaned
    cleaned = cleaned.replace("\r\n", "\n")
    if "\r" not in cleaned:
        return cleaned
    return "\n".join(line.rsplit("\r", 1)[-1] if "\r" in line else line for line in cleaned.split("\n"))


def _collapse_lines(text: str) -> str:
    if "\n" not in text:
        return text.rstrip(" \t")
    lines = [line.rstrip(" \t") for line in text.split("\n")]
    out: list[str] = []
    append = out.append
    extend = out.extend
    blank_run = 0
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if line == "":
            blank_run += 1
            if blank_run <= 1:
                append(line)
            i += 1
            continue
        blank_run = 0
        j = i + 1
        while j < n and lines[j] == line:
            j += 1
        run = j - i
        if run >= 4:
            append(line)
            append(f"[... repeated {run - 1} more times]")
        else:
            extend(lines[i:j])
        i = j
    return "\n".join(out)


def _cell(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _compact_json(text: str) -> str:
    stripped = text.strip()
    if len(stripped) < 2:
        return text
    c0 = stripped[0]
    if not ((c0 == "[" and stripped[-1] == "]") or (c0 == "{" and stripped[-1] == "}")):
        return text
    try:
        obj = json.loads(stripped)
    except ValueError:
        return text
    if (
        isinstance(obj, list)
        and len(obj) >= 5
        and all(isinstance(row, dict) for row in obj)
    ):
        first_keys = obj[0].keys()
        if (
            len(first_keys) >= 2
            and all("\n" not in k and "\t" not in k for k in first_keys)
            and all(row.keys() == first_keys for row in obj)
        ):
            keys = list(first_keys)
            primitive = True
            for row in obj:
                for k in keys:
                    v = row[k]
                    if v is not None and not isinstance(v, (bool, int, float, str)):
                        primitive = False
                        break
                    if isinstance(v, str) and ("\n" in v or "\r" in v or "\t" in v):
                        primitive = False
                        break
                if not primitive:
                    break
            if primitive:
                header = f"[{len(obj)} items: " + "\t".join(keys) + "]"
                rows = ["\t".join(_cell(row[k]) for k in keys) for row in obj]
                tsv = header + "\n" + "\n".join(rows)
                if len(tsv) < len(text):
                    return tsv
    minified = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    if len(minified) <= int(len(text) * 0.85):
        return minified
    return text


def _lossless(text: str) -> str:
    cur = _strip_ansi_and_cr(text)
    cur = _collapse_lines(cur)
    cur = _compact_json(cur)
    return cur


def _looks_like_error(text: str) -> bool:
    head = text[:2000]
    return bool(_EXIT_NONZERO_RE.match(head) or _ERROR_LINE_RE.search(head))


class _HtmlTextExtractor(HTMLParser):
    _SKIP_TAGS = frozenset({"script", "style", "svg", "noscript"})
    _BLOCK_TAGS = frozenset({
        "p", "div", "br", "li", "tr", "td", "th", "h1", "h2", "h3", "h4", "h5", "h6",
        "section", "article", "header", "footer", "nav", "pre", "blockquote", "hr",
    })

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low = tag.lower()
        if low in self._SKIP_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0 and low in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._skip_depth == 0 and low in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._parts.append(data)

    def extracted(self) -> str:
        raw = "".join(self._parts)
        ws_sub = _WS_RUN_RE.sub
        lines = [ws_sub(" ", line).strip() for line in raw.splitlines()]
        compact: list[str] = []
        append = compact.append
        for line in lines:
            if line or (compact and compact[-1] != ""):
                append(line)
        return "\n".join(compact).strip()


def _compress_html(text: str) -> str | None:
    if "<" not in text:
        return None
    low = text[:4096].lstrip().lower()
    is_html = low.startswith(("<!doctype html", "<html")) or (
        "</" in text and _HTML_DIV_RE.search(text) is not None and _HTML_BODY_OR_SCRIPT_RE.search(text) is not None
    )
    if not is_html:
        return None
    parser = _HtmlTextExtractor()
    parser.feed(text)
    parser.close()
    extracted = parser.extracted()
    if not extracted:
        return None
    return "[HTML text extracted (context_compress BETA)]\n" + extracted


def _compress_diff(text: str, lines: list[str]) -> str | None:
    if len(lines) <= 200:
        return None
    if not ("diff --git " in text or ("--- a/" in text and "+++ b/" in text)):
        return None
    # Use offsets into the original lines. Holding every section and copying an
    # entire hunk just to report its first/last lines used to double large diffs.
    out: list[str] = []
    start = 0
    body = None
    adds = dels = 0

    def emit(end: int) -> None:
        if body is not None and adds + dels > 100 and end - body > 70:
            out.extend(lines[start:body + 40])
            out.append(f"[... {end - body - 65} diff lines omitted (+{adds}/-{dels}) (context_compress BETA)]")
            out.extend(lines[end - 25:end])
        else:
            out.extend(lines[start:end])

    for i, line in enumerate(lines):
        if i > start and line.startswith("diff --git "):
            emit(i)
            start, body, adds, dels = i, None, 0, 0
        if body is None:
            if line.startswith("@@"):
                body = i
        elif len(line) >= 2:
            if line[0] == "+" and line[1] != "+":
                adds += 1
            elif line[0] == "-" and line[1] != "-":
                dels += 1
    emit(len(lines))
    return "\n".join(out)


def _compress_search(lines: list[str]) -> str | None:
    n = len(lines)
    if n < 40:
        return None
    needed = int(n * 0.6)
    max_misses = n - needed
    counts: dict[str, int] = {}
    visible: dict[str, list[str]] = {}
    trailing: list[str] = []
    match = _SEARCH_LINE_RE.match
    for line in lines:
        m = match(line)
        if m is None:
            max_misses -= 1
            if max_misses < 0:
                return None
            if len(trailing) < 5 and line.strip():
                trailing.append(line)
            continue
        path = m.group(1)
        count = counts.get(path, 0)
        counts[path] = count + 1
        if count == 0 and len(visible) < 40:
            visible[path] = []
        if count < 15 and path in visible:
            visible[path].append(f"{m.group(2)}:{m.group(3)}")

    out: list[str] = []
    for path, hits in visible.items():
        out.append(f"## {path}")
        out.extend(hits)
        if counts[path] > 15:
            out.append(f"[... {counts[path] - 15} more matches in {path}]")
    if len(counts) > 40:
        out.append(f"[... {len(counts) - 40} more files omitted (context_compress BETA)]")
    out.extend(trailing)
    return "\n".join(out)


def _compress_log(lines: list[str]) -> str | None:
    n = len(lines)
    if n < 60:
        return None
    threshold = max(5, int(n * 0.2))
    log_hits = 0
    # Merge the protected intervals while scanning. A log consisting entirely
    # of errors needs one interval, not N indices and N overlapping slice writes.
    spans = [(0, min(25, n))]
    def keep(lo: int, hi: int) -> None:
        last_lo, last_hi = spans[-1]
        if lo <= last_hi + 4:   # omission markers are only emitted for gaps >= 5
            if hi > last_hi:
                spans[-1] = (last_lo, hi)
        else:
            spans.append((lo, hi))

    error_search = _ERROR_LINE_RE.search
    log_search = _LOG_LINE_RE.search
    for i, ln in enumerate(lines):
        if error_search(ln):
            log_hits += 1
            keep(max(0, i - 3), min(n, i + 4))
        elif log_search(ln):
            log_hits += 1
        elif log_hits + (n - 1 - i) < threshold:
            return None
    if log_hits < threshold:
        return None
    # Errors near EOF can start after the tail window. Extend the final
    # spans backwards to include ALL tail rows rather than only their end.
    tail = max(0, n - 35)
    while len(spans) > 1 and spans[-1][0] >= tail:
        spans.pop()
    keep(tail, n)
    if len(spans) == 1:
        return "\n".join(lines)
    out = []
    end = 0
    for lo, hi in spans:
        if lo != end:
            out.append(f"[... {lo - end} lines omitted (context_compress BETA)]")
        out.extend(lines[lo:hi])
        end = hi
    return "\n".join(out)


def _compress_plain(text: str) -> str | None:
    if len(text) < _MIN_PLAIN_CHARS:
        return None
    head_cut = text.rfind("\n", 0, 2500)
    if head_cut < 800:
        head_cut = 2500
    tail_start = len(text) - 2500
    tail_cut = text.find("\n", tail_start)
    if tail_cut == -1 or len(text) - tail_cut < 800:
        tail_cut = tail_start
    if head_cut >= tail_cut:
        return None

    middle = text[head_cut:tail_cut]
    middle_lines = middle.splitlines()
    highlights: list[str] = []
    error_search = _ERROR_LINE_RE.search
    for ln in middle_lines:
        if error_search(ln):
            highlights.append(ln[:500] + "..." if len(ln) > 500 else ln)
            if len(highlights) == 15:
                break
    parts = [text[:head_cut].rstrip("\n")]
    parts.append(
        f"[... {len(middle_lines)} lines / {len(middle)} chars omitted (context_compress BETA)]"
    )
    if highlights:
        parts.append("\n".join(highlights))
    parts.append(text[tail_cut:].lstrip("\n"))
    return "\n".join(parts)


def compress_text(text: str, mode: str, tool_name: str | None = None) -> str:
    """Compress one tool output deterministically according to `mode` ("lossless" or "tool")."""
    global _CACHE_BYTES
    if mode == OFF or not text or len(text) < _MIN_COMPRESS_CHARS:
        return text
    if _is_excluded(tool_name):
        return text

    # The name only selects the exclusion above. Non-excluded tools share
    # exactly the same transform. Budget Python string storage, not character
    # counts (one astral character can widen a whole string to four bytes/char).
    # Do not hash or lock for an input that cannot possibly fit.
    source_bytes = sys.getsizeof(text)
    key = (mode, text) if source_bytes <= _CACHE_MAX_BYTES // 2 else None
    if key is not None:
        with _CACHE_LOCK:
            cached = _CACHE.get(key)
            if cached is not None:
                _CACHE.move_to_end(key)
                return cached[0]

    cur = _lossless(text)
    if mode == TOOL and len(cur) >= _MIN_LOSSY_CHARS:
        if not (len(cur) <= _ERROR_PROTECT_MAX_CHARS and _looks_like_error(cur)):
            lines: list[str] | None = None
            candidate: str | None = None
            if "diff --git " in cur or ("--- a/" in cur and "+++ b/" in cur):
                lines = cur.splitlines()
                candidate = _compress_diff(cur, lines)
            if candidate is None:
                candidate = _compress_html(cur)
            if candidate is None:
                if lines is None:
                    lines = cur.splitlines()
                candidate = _compress_search(lines)
                if candidate is None:
                    candidate = _compress_log(lines)
            if candidate is None:
                candidate = _compress_plain(cur)
            if candidate is not None:
                cur = candidate

    saved = len(text) - len(cur)
    if saved <= 0 or (saved < _MIN_SAVINGS_CHARS and len(cur) > int(len(text) * 0.95)):
        result = text
    else:
        result = cur

    entry_bytes = source_bytes + (sys.getsizeof(result) if result is not text else 0)
    if key is not None and entry_bytes <= _CACHE_MAX_BYTES // 2:
        with _CACHE_LOCK:
            if key not in _CACHE:
                _CACHE[key] = (result, entry_bytes)
                _CACHE_BYTES += entry_bytes
                while len(_CACHE) > _CACHE_MAX_ENTRIES or _CACHE_BYTES > _CACHE_MAX_BYTES:
                    _, (_, old_bytes) = _CACHE.popitem(last=False)
                    _CACHE_BYTES -= old_bytes
    return result


def _resolve_tool_names(messages: list[dict[str, Any]]) -> list[str | None]:
    """Resolve the tool name for each message (via _call_id, message name, or positional call pairing)."""
    by_id: dict[str, str] = {}
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        calls = msg.get("tool_calls")
        if not isinstance(calls, list):
            continue
        for call in calls:
            if not isinstance(call, dict):
                continue
            cid = call.get("_call_id")
            if isinstance(cid, str) and cid:
                fn = call.get("function")
                tname = fn.get("name") if isinstance(fn, dict) else None
                if isinstance(tname, str) and tname:
                    by_id[cid] = tname

    resolved: list[str | None] = [None] * len(messages)
    i = 0
    n = len(messages)
    while i < n:
        if not isinstance(messages[i], dict) or messages[i].get("role") != "tool":
            i += 1
            continue
        j = i
        while j < n and isinstance(messages[j], dict) and messages[j].get("role") == "tool":
            j += 1
        # _order_chat_tool_results / _order_tool_results drop _call_id after aligning each tool run
        # positionally with the preceding assistant turn's tool_calls.
        groups = []
        remaining = j - i
        k = i - 1
        while k >= 0 and isinstance(messages[k], dict) and messages[k].get("role") == "assistant":
            calls = messages[k].get("tool_calls")
            if isinstance(calls, list) and calls:
                remaining -= len(calls)
                if remaining < 0:
                    break
                groups.append(calls)
            k -= 1
        run_calls: list[str | None] = []
        if remaining == 0:
            for calls in reversed(groups):
                for call in calls:
                    fn = call.get("function") if isinstance(call, dict) else None
                    tname = fn.get("name") if isinstance(fn, dict) else None
                    run_calls.append(tname if isinstance(tname, str) and tname else None)
        for offset, idx in enumerate(range(i, j)):
            msg = messages[idx]
            cid = msg.get("_call_id")
            if isinstance(cid, str) and cid in by_id:
                resolved[idx] = by_id[cid]
            elif isinstance(msg.get("name"), str) and msg["name"]:
                resolved[idx] = msg["name"]
            elif run_calls:
                resolved[idx] = run_calls[offset]
        i = j
    return resolved


from strata_control.json_helpers import is_finite_number as _is_finite_number


def _estimate_text_tokens(text: str, count_tokens: Callable[[str], int] | None = None) -> int:
    if not text:
        return 0
    if count_tokens is not None:
        counted = count_tokens(text)
        if _is_finite_number(counted):
            return max(0, int(counted))
    if text.isascii():
        return max(1, (len(text) + 2) // 3)
    return max(1, (len(text.encode("utf-8", errors="replace")) + 2) // 3)


def _estimate_message_tokens(
    msg: dict[str, Any], count_tokens: Callable[[str], int] | None = None
) -> int:
    """Deterministic, position-independent uncompressed token estimate for a single message."""
    total = 4
    content = msg.get("content")
    if isinstance(content, str):
        total += _estimate_text_tokens(content, count_tokens)
    elif isinstance(content, list):
        for part in content:
            if isinstance(part, str):
                total += _estimate_text_tokens(part, count_tokens)
            elif isinstance(part, dict):
                if isinstance(part.get("text"), str):
                    total += _estimate_text_tokens(part["text"], count_tokens)
                elif isinstance(part.get("content"), str):
                    total += _estimate_text_tokens(part["content"], count_tokens)
    for rkey in ("reasoning_content", "reasoning"):
        rval = msg.get(rkey)
        if isinstance(rval, str) and rval:
            total += _estimate_text_tokens(rval, count_tokens)
    calls = msg.get("tool_calls")
    if isinstance(calls, list):
        for call in calls:
            if not isinstance(call, dict):
                continue
            fn = call.get("function")
            if isinstance(fn, dict):
                if isinstance(fn.get("name"), str):
                    total += _estimate_text_tokens(fn["name"], count_tokens)
                args = fn.get("arguments")
                if isinstance(args, str):
                    total += _estimate_text_tokens(args, count_tokens)
                elif args is not None:
                    total += _estimate_text_tokens(
                        json.dumps(args, ensure_ascii=False, separators=(",", ":"), sort_keys=True, default=str),
                        count_tokens,
                    )
    return total


def auto_watermark_index(
    messages: list[dict[str, Any]],
    max_context: int,
    count_tokens: Callable[[str], int] | None = None,
) -> int:
    """First message index i* where cumulative uncompressed tokens exceed 75% of `max_context`.

    Because each message's uncompressed estimate depends only on that message itself and clients
    resend historical messages verbatim, i* is invariant across all subsequent turns once crossed,
    keeping both the 0..75% uncompressed prefix and the >= i* compressed suffix byte-identical in KV.
    """
    if not _is_finite_number(max_context) or max_context <= 0 or not messages:
        return len(messages)
    limit = int(max_context * AUTO_WATERMARK_RATIO)
    cum = 0
    for idx, msg in enumerate(messages):
        if isinstance(msg, dict):
            cum += _estimate_message_tokens(msg, count_tokens)
        if cum > limit:
            return idx
    return len(messages)


def compress_messages(
    messages: list[dict[str, Any]],
    cfg: dict[str, str] | str | None,
    *,
    max_context: int | None = None,
    count_tokens: Callable[[str], int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return `(new_messages, stats)` with tool results compressed; fail-open on any unexpected error."""
    if not isinstance(cfg, dict):
        return messages, {"applied": False, "compressed": 0, "chars_before": 0, "chars_after": 0}
    mode = cfg.get("mode", OFF)
    if mode not in MODES:
        return messages, {"applied": False, "compressed": 0, "chars_before": 0, "chars_after": 0}
    try:
        safe_max_ctx = int(max_context) if _is_finite_number(max_context) else 0
        start_idx = (
            auto_watermark_index(messages, safe_max_ctx, count_tokens)
            if mode == AUTO
            else 0
        )
        eff_mode = TOOL if mode == AUTO else mode
        if start_idx >= len(messages):
            return messages, {
                "applied": True,
                "compressed": 0,
                "chars_before": 0,
                "chars_after": 0,
                "watermark_index": start_idx,
            }
        tool_names = None
        out: list[dict[str, Any]] | None = None
        compressed = 0
        chars_before = 0
        chars_after = 0
        for idx in range(start_idx, len(messages)):
            msg = messages[idx]
            if not isinstance(msg, dict) or msg.get("role") != "tool":
                continue
            content = msg.get("content")
            if isinstance(content, str):
                if len(content) < _MIN_COMPRESS_CHARS:
                    continue
                if tool_names is None:
                    tool_names = _resolve_tool_names(messages)
                new_text = compress_text(content, eff_mode, tool_names[idx])
                if new_text != content:
                    compressed += 1
                    chars_before += len(content)
                    chars_after += len(new_text)
                    if out is None:
                        out = messages.copy()
                    out[idx] = {**msg, "content": new_text}
            elif isinstance(content, list):
                new_parts = None
                for pos, part in enumerate(content):
                    orig = part.get("text") if isinstance(part, dict) and part.get("type") == "text" else None
                    if isinstance(orig, str) and len(orig) >= _MIN_COMPRESS_CHARS:
                        if tool_names is None:
                            tool_names = _resolve_tool_names(messages)
                        new_text = compress_text(orig, eff_mode, tool_names[idx])
                        if new_text != orig:
                            compressed += 1
                            chars_before += len(orig)
                            chars_after += len(new_text)
                            if new_parts is None:
                                new_parts = content.copy()
                            new_parts[pos] = {**part, "text": new_text}
                if new_parts is not None:
                    if out is None:
                        out = messages.copy()
                    out[idx] = {**msg, "content": new_parts}
        return (out if out is not None else messages), {
            "applied": True,
            "compressed": compressed,
            "chars_before": chars_before,
            "chars_after": chars_after,
        }
    except Exception:  # noqa: BLE001 - fail-open: never break an API request during compression
        return messages, {"applied": False, "compressed": 0, "chars_before": 0, "chars_after": 0, "error": True}
