#!/usr/bin/env python3
"""Shared utilities for RX 7800 XT (gfx1101) NemoChonk-95B Python tools.

Consolidates numeric/JSON sanitizers, URL normalization, atomic file I/O,
/proc/vmstat 0-SSD swap delta tracking, validation helpers, and the incremental
[THINK]...[/THINK] + tool_calls SSE stream parser.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Type
import urllib.parse

DEFAULT_BASE_URL = "http://127.0.0.1:8095"
DEFAULT_MODEL = "NemoChonk-Nano-95B-A7B-Preview"

RECOMMENDED_TEMPERATURE = 1.0
RECOMMENDED_TOP_P = 1.0
RECOMMENDED_MIN_P = 0.005

OPEN_THINK_TAG = "[THINK]"
CLOSE_THINK_TAG = "[/THINK]"


def normalize_base_url(base_url: str) -> str:
    """Validate http/https scheme and strip trailing '/' and redundant '/v1' suffix."""
    raw = str(base_url or "").strip().rstrip("/")
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Unsupported or invalid base URL: {base_url!r}")
    if raw.endswith("/v1"):
        raw = raw[:-3].rstrip("/")
    return raw


def safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    """Convert value to a finite float, or return default if invalid/NaN/Inf."""
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def safe_div(
    numerator: Any,
    denominator: Any,
    default: Optional[float] = None,
) -> Optional[float]:
    """NaN/Inf/zero-division safe division."""
    num = safe_float(numerator)
    den = safe_float(denominator)
    if num is None or den is None or den == 0.0:
        return default
    res = num / den
    return res if math.isfinite(res) else default


def round_opt(val: Optional[float], ndigits: int = 2) -> Optional[float]:
    f = safe_float(val)
    if f is None:
        return None
    return round(f, ndigits)


def validate_finite_float(
    value: Any,
    name: str,
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    strictly_positive: bool = False,
    error_cls: Type[Exception] = ValueError,
) -> float:
    """Validate that value is a finite number within optional bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise error_cls(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if math.isnan(fval) or math.isinf(fval):
        raise error_cls(f"{name} must be finite (not NaN/Inf), got {value!r}")
    if strictly_positive and fval <= 0.0:
        raise error_cls(f"{name} must be > 0, got {fval}")
    if min_value is not None and fval < min_value:
        raise error_cls(f"{name} must be >= {min_value}, got {fval}")
    if max_value is not None and fval > max_value:
        raise error_cls(f"{name} must be <= {max_value}, got {fval}")
    return fval


def validate_int(
    value: Any,
    name: str,
    *,
    min_value: Optional[int] = None,
    max_value: Optional[int] = None,
    error_cls: Type[Exception] = ValueError,
) -> int:
    """Validate that value is an integer (not bool) within optional bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise error_cls(f"{name} must be an integer, got {value!r}")
    if min_value is not None and value < min_value:
        raise error_cls(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise error_cls(f"{name} must be <= {max_value}, got {value}")
    return value


def sanitize_json_value(obj: Any) -> Any:
    """Recursively replace any non-finite float with None for strict RFC 8259 JSON."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_value(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via temp file + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    except BaseException:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write strictly valid JSON (allow_nan=False)."""
    sanitized = sanitize_json_value(payload)
    encoded = json.dumps(sanitized, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    atomic_write_text(path, encoded)


def read_vmstat_counters(vmstat_path: Path = Path("/proc/vmstat")) -> Optional[Dict[str, int]]:
    """Read pswpin, pswpout, and pgmajfault counters from /proc/vmstat."""
    try:
        text = Path(vmstat_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    wanted = {"pswpin", "pswpout", "pgmajfault"}
    found: Dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] in wanted:
            try:
                found[parts[0]] = int(parts[1])
            except ValueError:
                continue

    if "pswpin" not in found or "pswpout" not in found:
        return None
    return found


def compute_vmstat_delta(
    before: Optional[Dict[str, int]],
    after: Optional[Dict[str, int]],
) -> Dict[str, Any]:
    """Compute swap/page-fault deltas and flag any non-zero swap as a 0-SSD violation."""
    if before is None or after is None:
        return {
            "available": False,
            "pswpin_before": None,
            "pswpin_after": None,
            "pswpin_delta": None,
            "pswpout_before": None,
            "pswpout_after": None,
            "pswpout_delta": None,
            "swap_total_delta": None,
            "pgmajfault_delta": None,
            "zero_ssd_violation": False,
            "status": "unavailable",
        }

    pswpin_b = int(before["pswpin"])
    pswpin_a = int(after["pswpin"])
    pswpout_b = int(before["pswpout"])
    pswpout_a = int(after["pswpout"])

    pswpin_delta = pswpin_a - pswpin_b
    pswpout_delta = pswpout_a - pswpout_b
    swap_total_delta = max(0, pswpin_delta) + max(0, pswpout_delta)

    pgmaj_delta: Optional[int] = None
    if "pgmajfault" in before and "pgmajfault" in after:
        pgmaj_delta = int(after["pgmajfault"]) - int(before["pgmajfault"])

    violation = (pswpin_delta != 0) or (pswpout_delta != 0)
    return {
        "available": True,
        "pswpin_before": pswpin_b,
        "pswpin_after": pswpin_a,
        "pswpin_delta": pswpin_delta,
        "pswpout_before": pswpout_b,
        "pswpout_after": pswpout_a,
        "pswpout_delta": pswpout_delta,
        "swap_total_delta": swap_total_delta,
        "pgmajfault_delta": pgmaj_delta,
        "zero_ssd_violation": violation,
        "status": "VIOLATION" if violation else "PASS",
    }


def _longest_tag_prefix_suffix(text: str, tag: str) -> int:
    """Return length k > 0 of the longest suffix of `text` that is a proper prefix of `tag`."""
    max_k = min(len(text), len(tag) - 1)
    for k in range(max_k, 0, -1):
        if text.endswith(tag[:k]):
            return k
    return 0


class ThinkStreamParser:
    """Incremental parser tracking dual TTFT across `reasoning_content`, split `[THINK]...[/THINK]`
    tags in `content`, and `tool_calls`."""

    def __init__(self, t_submit: float) -> None:
        self.t_submit = t_submit
        self.t_first_token: Optional[float] = None
        self.t_first_visible_answer: Optional[float] = None
        self.in_think = False
        self.saw_think_open = False
        self.saw_think_close = False
        self.used_reasoning_content = False
        self.saw_tool_calls = False
        self.tool_call_chunks = 0
        self._pending = ""
        self._reasoning_parts: List[str] = []
        self._answer_parts: List[str] = []
        self._tool_calls_by_index: Dict[int, Dict[str, Any]] = {}

    def _mark_first_token(self, now: float) -> None:
        if self.t_first_token is None:
            self.t_first_token = now

    def _emit_answer(self, text: str, now: float) -> None:
        if not text:
            return
        self._answer_parts.append(text)
        if self.t_first_visible_answer is None and text.strip():
            self.t_first_visible_answer = now

    def _emit_reasoning(self, text: str) -> None:
        if text:
            self._reasoning_parts.append(text)

    def feed_reasoning(self, text: str, now: float) -> None:
        if not text:
            return
        self._mark_first_token(now)
        self.used_reasoning_content = True
        self._emit_reasoning(text)

    def feed_tool_calls(self, tool_calls: Any, now: float) -> None:
        if not tool_calls:
            return
        self._mark_first_token(now)
        if self.t_first_visible_answer is None:
            self.t_first_visible_answer = now
        self.saw_tool_calls = True
        items = tool_calls if isinstance(tool_calls, list) else [tool_calls]
        self.tool_call_chunks += len(items)
        for item in items:
            if not isinstance(item, dict):
                continue
            raw_idx = item.get("index", 0)
            if isinstance(raw_idx, bool):
                idx = 0
            else:
                try:
                    idx = int(raw_idx)
                except (TypeError, ValueError):
                    idx = 0
            slot = self._tool_calls_by_index.setdefault(
                idx,
                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
            )
            if item.get("id"):
                slot["id"] = str(item["id"])
            if item.get("type"):
                slot["type"] = str(item["type"])
            fn = item.get("function")
            if isinstance(fn, dict):
                if fn.get("name"):
                    slot["function"]["name"] += str(fn["name"])
                if fn.get("arguments"):
                    slot["function"]["arguments"] += str(fn["arguments"])

    def feed_content(self, text: str, now: float) -> None:
        if not text:
            return
        self._mark_first_token(now)
        self._pending += text

        while self._pending:
            if not self.in_think:
                idx = self._pending.find(OPEN_THINK_TAG)
                if idx != -1:
                    before = self._pending[:idx]
                    if before:
                        self._emit_answer(before, now)
                    self._pending = self._pending[idx + len(OPEN_THINK_TAG) :]
                    self.in_think = True
                    self.saw_think_open = True
                    continue

                k = _longest_tag_prefix_suffix(self._pending, OPEN_THINK_TAG)
                if k > 0:
                    safe = self._pending[:-k]
                    self._pending = self._pending[-k:]
                else:
                    safe = self._pending
                    self._pending = ""
                if safe:
                    self._emit_answer(safe, now)
                break
            else:
                idx = self._pending.find(CLOSE_THINK_TAG)
                if idx != -1:
                    before = self._pending[:idx]
                    if before:
                        self._emit_reasoning(before)
                    self._pending = self._pending[idx + len(CLOSE_THINK_TAG) :]
                    self.in_think = False
                    self.saw_think_close = True
                    continue

                k = _longest_tag_prefix_suffix(self._pending, CLOSE_THINK_TAG)
                if k > 0:
                    safe = self._pending[:-k]
                    self._pending = self._pending[-k:]
                else:
                    safe = self._pending
                    self._pending = ""
                if safe:
                    self._emit_reasoning(safe)
                break

    def finalize(self, now: float) -> None:
        if not self._pending:
            return
        leftover = self._pending
        self._pending = ""
        if self.in_think:
            self._emit_reasoning(leftover)
        else:
            self._emit_answer(leftover, now)

    @property
    def reasoning_text(self) -> str:
        return "".join(self._reasoning_parts)

    @property
    def answer_text(self) -> str:
        return "".join(self._answer_parts)

    @property
    def tool_calls(self) -> List[Dict[str, Any]]:
        return [self._tool_calls_by_index[k] for k in sorted(self._tool_calls_by_index)]

    @property
    def ttft_first_token_ms(self) -> Optional[float]:
        if self.t_first_token is None:
            return None
        return round_opt((self.t_first_token - self.t_submit) * 1000.0, 2)

    @property
    def ttft_first_visible_answer_ms(self) -> Optional[float]:
        if self.t_first_visible_answer is None:
            return None
        return round_opt((self.t_first_visible_answer - self.t_submit) * 1000.0, 2)
