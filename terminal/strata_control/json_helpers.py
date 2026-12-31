"""Canonical strict JSON loading, NaN/Inf sanitization, and safe encoding helpers (SSOT).

All modules under `terminal/serve/`, `terminal/strata_control/`, and `terminal/strata_cli/`
must import from this module instead of re-implementing `_reject_json_constant`,
`_json_loads`, `_sanitize_json_value`, `_json_dumps_safe`, `_is_finite_number`, or
`_clone_json_value` locally.
See `docs/MODEL_DEDUP_ARCHITECTURE.md`.
"""
from __future__ import annotations

import copy
import json
import math
from typing import Any

_JSON_SCALAR_TYPES = frozenset((str, int, float, bool, type(None)))


def is_finite_number(value: Any) -> bool:
    """Return True iff *value* is a non-bool int/float with a finite numeric value."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        # Numeric settings are consumed by finite floating-point APIs.
        return False


def clone_json_value(obj: Any) -> Any:
    """Fast recursive clone for JSON-like dicts/lists/scalars, falling back to deepcopy."""
    t = type(obj)
    if t in _JSON_SCALAR_TYPES:
        return obj
    if t is dict:
        return {k: clone_json_value(v) for k, v in obj.items()}
    if t is list:
        return [clone_json_value(v) for v in obj]
    return copy.deepcopy(obj)


def reject_json_constant(constant: str) -> Any:
    """Reject non-standard JSON constants (NaN, Infinity, -Infinity) per RFC 8259."""
    raise ValueError(f"Non-standard JSON constant is not allowed: {constant}")


def finite_json_float(raw: str) -> float:
    """Parse a JSON number without silently turning exponent overflow into infinity."""
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("JSON number is outside the finite floating-point range")
    return value


def unique_json_object(pairs) -> dict:
    """Object hook for signed/control documents whose interpretation must be unique."""
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate key {key!r}")
        obj[key] = value
    return obj


def strict_json_loads(raw: str | bytes | bytearray, *, reject_duplicates: bool = False) -> Any:
    """Parse JSON rejecting nonfinite numbers; optionally forbid duplicate object keys."""
    try:
        return json.loads(raw, parse_constant=reject_json_constant, parse_float=finite_json_float,
                          object_pairs_hook=unique_json_object if reject_duplicates else None)
    except RecursionError:
        raise ValueError("JSON nesting exceeds the parser limit") from None


def sanitize_json_value(value: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for RFC 8259 safety."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_json_value(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_json_value(item) for item in value]
    return value


_COMPACT_UTF8_ENCODE = json.JSONEncoder(
    ensure_ascii=False, separators=(",", ":"), allow_nan=False
).encode
_DEFAULT_UTF8_ENCODE = json.JSONEncoder(
    ensure_ascii=False, allow_nan=False
).encode
_COMPACT_ASCII_SAFE_ENCODE = json.JSONEncoder(
    ensure_ascii=True, separators=(",", ":"), allow_nan=False
).encode
_CANONICAL_SORTED_ENCODE = json.JSONEncoder(
    sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
).encode


def encode_compact_json_safe(obj: Any) -> str:
    """Fast-path compact UTF-8 JSON encoder with automatic non-finite float fallback."""
    try:
        return _COMPACT_UTF8_ENCODE(obj)
    except ValueError:
        return _COMPACT_UTF8_ENCODE(sanitize_json_value(obj))


def canonical_json_dumps(obj: Any) -> str:
    """Canonical sorted-key ASCII JSON encoder with automatic non-finite float fallback."""
    try:
        return _CANONICAL_SORTED_ENCODE(obj)
    except ValueError:
        return _CANONICAL_SORTED_ENCODE(sanitize_json_value(obj))


def json_dumps_safe(
    obj: Any,
    *,
    ensure_ascii: bool = False,
    separators: tuple[str, str] | None = None,
) -> str:
    """Serialize *obj* to strict RFC 8259 JSON, sanitizing NaN/Inf only on ValueError."""
    if not ensure_ascii:
        if separators == (",", ":"):
            return encode_compact_json_safe(obj)
        if separators is None:
            try:
                return _DEFAULT_UTF8_ENCODE(obj)
            except ValueError:
                return _DEFAULT_UTF8_ENCODE(sanitize_json_value(obj))
    elif separators == (",", ":"):
        try:
            return _COMPACT_ASCII_SAFE_ENCODE(obj)
        except ValueError:
            return _COMPACT_ASCII_SAFE_ENCODE(sanitize_json_value(obj))
    try:
        return json.dumps(obj, ensure_ascii=ensure_ascii, separators=separators, allow_nan=False)
    except ValueError:
        return json.dumps(
            sanitize_json_value(obj),
            ensure_ascii=ensure_ascii,
            separators=separators,
            allow_nan=False,
        )
