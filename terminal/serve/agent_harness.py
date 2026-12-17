"""Opt-in Qwen4 agent harness guards for Strata serve (0 MiB VRAM, <1 ms CPU).

Disabled by default (`AgentHarnessConfig(enabled=False)`). Provides stdlib-only
guards (with optional `json_repair` acceleration):
  1. Qwen4 `<tool_call>` parser guards:
     - `finish_reason == "length"` pre-check rejecting truncated tool calls.
     - `llama.cpp#33752` empty single-newline parameter swallowing guard.
     - `llama.cpp#33897` `sanitize_tool_schema` stripping root `oneOf`/`anyOf` alongside `properties`.
     - `llama.cpp#30078` recovery of `<tool_call>` leaked into plain `message.content`.
     - Deterministic JSON repair + schema scalar coercion + canonical sorted JSON keys.
  2. Deterministic loop & stagnation guards (`StuckDetector`):
     - `SHA-256(tool + sorted_args)` repeat counter (2 warn, 3 halt).
     - `SHA-256` circular-edit file hash (`H_t == H_{t-k}`).
     - Mid-session `reasoning_effort` toggle guard (prevents KV-busting Jinja mutation).
  3. Write-once deterministic ingress compactor (`compact_tool_output`).
  4. 5-regime `ThinkingBudgetController` (`--min-think-max-tokens 32768`).
"""
from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import math
import re
from typing import Any

try:
    import json_repair as _json_repair  # type: ignore[import-not-found]
except ImportError:
    _json_repair = None

DEFAULT_MIN_THINK_MAX_TOKENS: int = 32768
DEFAULT_COMPACT_MAX_TOKENS: int = 1200
DEFAULT_MAX_TRACKED_CALLS: int = 4096
DEFAULT_MAX_TRACKED_FILES: int = 512
DEFAULT_MAX_HASHES_PER_FILE: int = 256

_FENCED_CODE_RE = re.compile(r"```[^\n]*\n.*?```", re.DOTALL)
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_XML_FUNC_RE = re.compile(r"<function=([A-Za-z0-9_.\-:]+)>\s*(.*?)\s*</function>", re.DOTALL)
_XML_PARAM_TAG_RE = re.compile(r"<parameter=([A-Za-z0-9_.\-:]+)>")
_LEAKED_PARAM_MARKER_RE = re.compile(r"</parameter>|<parameter=[A-Za-z0-9_.\-:]+>")
_CODE_FENCE_STRIP_RE = re.compile(r"^\s*```(?:json|JSON)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_INT_LITERAL_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_LITERAL_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")
_ERROR_LINE_RE = re.compile(r"(?:^|\b)(?:error|fatal|panic|failed|exception|traceback|assertionerror|syntaxerror|typeerror|valueerror|runtimeerror|segfault|exit code [1-9])(?:\b|:)", re.IGNORECASE)
_FILE_LINE_ANCHOR_RE = re.compile(r"(?:(?:[A-Za-z]:)?[\w./\\-]+\.(?:py|c|cpp|h|hpp|rs|go|js|ts|tsx|mjs|java|cs|ps1):\d+(?::\d+)?|File\s+\"[^\"]+\",\s+line\s+\d+)")
_JA_CHAR_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]")
_DEBUG_HARD_RE = re.compile(r"(?:traceback|segfault|deadlock|race condition|assertionerror|stack\s*trace|バグ|原因調査|デバッグ|クラッシュ|例外)", re.IGNORECASE)
_CODE_SINGLE_RE = re.compile(r"(?:```|def\s+\w+\(|class\s+\w+|function\s+\w+|\b(?:implement|refactor|unit\s*test|python|rust|typescript)\b|実装|リファクタ|コードを書)", re.IGNORECASE)
_LONG_DOC_QA_RE = re.compile(r"(?:\b(?:summarize|summary|document|paper|report|spec|transcript)\b|要約|ドキュメント|長文|論文|仕様書)", re.IGNORECASE)
_READONLY_TOOLS = frozenset({"read_file", "grep", "ls", "list_dir", "find"})
_BOOL_STRINGS = frozenset({"true", "false", "1", "0"})
_BOOL_TRUE_STRINGS = frozenset({"true", "1"})
_COERCIBLE_TYPES = frozenset({"integer", "number", "boolean"})
_CLOSE_BRACKETS = frozenset({"}", "]"})
_COMBINATOR_KEYS = frozenset({"oneOf", "anyOf"})
_PARAM_CLOSE_TAG = "</parameter>"
_PARAM_CLOSE_LEN = len(_PARAM_CLOSE_TAG)
_PARAM_OPEN_PREFIX = "<parameter="
_HEAD_MARK = b"\x01" * 15
_TAIL_MARK = b"\x01" * 25
_KEEP_ONE = b"\x01"
_CANONICAL_JSON_ENCODE = json.JSONEncoder(
    sort_keys=True,
    separators=(",", ":"),
    ensure_ascii=False,
    allow_nan=False,
).encode


class GuardAction(str, Enum):
    ALLOW = "allow"
    WARN = "warn"
    HALT = "halt"
    BLOCK = "block"


class ThinkingRegime(str, Enum):
    AGENT_TOOL_ROUTINE = "AGENT_TOOL_ROUTINE"
    AGENT_DEBUG_HARD = "AGENT_DEBUG_HARD"
    LONG_DOC_QA = "LONG_DOC_QA"
    CODE_SINGLE = "CODE_SINGLE"
    JA_CHAT = "JA_CHAT"


@dataclass(frozen=True, slots=True)
class AgentHarnessConfig:
    enabled: bool = False
    min_think_max_tokens: int = DEFAULT_MIN_THINK_MAX_TOKENS
    compact_max_tokens: int = DEFAULT_COMPACT_MAX_TOKENS
    repeat_warn_threshold: int = 2
    repeat_halt_threshold: int = 3
    block_reasoning_effort_toggle: bool = True
    guard_tool_call_implicit_think_end: bool = False
    recover_unclosed_think_on_empty_stop: bool = False


@dataclass(slots=True)
class ToolCallGuardResult:
    tool_calls: list[dict[str, Any]]
    rejected: bool = False
    rejection_reason: str | None = None
    recovered_from_content: bool = False
    reparsed_empty_params: bool = False
    cleaned_content: str | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class StuckCheckResult:
    action: GuardAction
    reason: str
    digest: str | None = None
    repeat_count: int = 0
    cycle_length: int = 0


@dataclass(frozen=True, slots=True)
class BudgetDecision:
    regime: ThinkingRegime
    soft_close_tokens: int
    max_tokens: int
    min_think_max_tokens: int
    reason: str


_STUCK_ALLOW_UNSET = StuckCheckResult(GuardAction.ALLOW, "unset")
_STUCK_ALLOW_UNCHANGED = StuckCheckResult(GuardAction.ALLOW, "unchanged")


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _sanitize_json_value(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def canonical_json(obj: Any) -> str:
    try:
        return _CANONICAL_JSON_ENCODE(obj)
    except ValueError:
        return _CANONICAL_JSON_ENCODE(_sanitize_json_value(obj))


def _clone_json_value(val: Any) -> Any:
    if val is None or isinstance(val, (str, int, float, bool)):
        return val
    if isinstance(val, dict):
        return {k: _clone_json_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_clone_json_value(v) for v in val]
    return copy.deepcopy(val)


def _strip_combinators(node: Any) -> Any:
    if not isinstance(node, dict):
        return _clone_json_value(node)
    has_props = isinstance(node.get("properties"), dict)
    out: dict[str, Any] = {}
    for k, v in node.items():
        if has_props and k in _COMBINATOR_KEYS:
            continue
        if k == "properties" and has_props:
            out[k] = {pk: _strip_combinators(pv) for pk, pv in v.items()}
        elif k == "items" and isinstance(v, dict):
            out[k] = _strip_combinators(v)
        else:
            out[k] = _clone_json_value(v)
    return out


def sanitize_tool_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Guard llama.cpp#33897: strip root oneOf/anyOf alongside properties."""
    if not isinstance(schema, dict):
        return {}
    fn = schema.get("function")
    if schema.get("type") == "function" and isinstance(fn, dict):
        params = fn.get("parameters")
        if isinstance(params, dict):
            cleaned = {k: _clone_json_value(v) for k, v in schema.items() if k != "function"}
            cleaned_fn = {k: _clone_json_value(v) for k, v in fn.items() if k != "parameters"}
            cleaned_fn["parameters"] = _strip_combinators(params)
            cleaned["function"] = cleaned_fn
            return cleaned
    return _strip_combinators(schema)


def coerce_arguments(args: dict[str, Any], schema: dict[str, Any] | None = None) -> dict[str, Any]:
    props: Any = None
    if isinstance(schema, dict):
        sp = schema.get("properties")
        if isinstance(sp, dict):
            props = sp
        else:
            fn = schema.get("function")
            if isinstance(fn, dict):
                params = fn.get("parameters")
                if isinstance(params, dict):
                    props = params.get("properties")
    if not isinstance(props, dict) or not props:
        return dict(args)
    out: dict[str, Any] = {}
    for k, v in args.items():
        if isinstance(v, str):
            ps = props.get(k)
            if isinstance(ps, dict):
                t = ps.get("type")
                if isinstance(t, str):
                    if t in _COERCIBLE_TYPES:
                        s = v.strip()
                        if t == "integer" and _INT_LITERAL_RE.match(s):
                            try:
                                out[k] = int(s)
                                continue
                            except ValueError:
                                pass
                        elif t == "number" and _FLOAT_LITERAL_RE.match(s):
                            fval = float(s)
                            if math.isfinite(fval):
                                try:
                                    out[k] = int(s) if _INT_LITERAL_RE.match(s) else fval
                                    continue
                                except ValueError:
                                    out[k] = fval
                                    continue
                        elif t == "boolean":
                            sl = s.lower()
                            if sl in _BOOL_STRINGS:
                                out[k] = sl in _BOOL_TRUE_STRINGS
                                continue
                elif isinstance(t, list) and t:
                    has_int = "integer" in t
                    has_num = "number" in t
                    has_bool = "boolean" in t
                    if has_int or has_num or has_bool:
                        s = v.strip()
                        if has_int and _INT_LITERAL_RE.match(s):
                            try:
                                out[k] = int(s)
                                continue
                            except ValueError:
                                pass
                        if has_num and _FLOAT_LITERAL_RE.match(s):
                            fval = float(s)
                            if math.isfinite(fval):
                                try:
                                    out[k] = int(s) if _INT_LITERAL_RE.match(s) else fval
                                    continue
                                except ValueError:
                                    out[k] = fval
                                    continue
                        if has_bool:
                            sl = s.lower()
                            if sl in _BOOL_STRINGS:
                                out[k] = sl in _BOOL_TRUE_STRINGS
                                continue
        out[k] = v
    return out


def _stdlib_repair_json(raw: str) -> Any:
    text = raw.strip()
    m = _CODE_FENCE_STRIP_RE.match(text)
    if m:
        text = m.group(1).strip()
    idx = text.find("{")
    if idx > 0:
        text = text[idx:]
    text = _TRAILING_COMMA_RE.sub(r"\1", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    stack: list[str] = []
    in_str = esc = False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            stack.append("}")
        elif ch == "[":
            stack.append("]")
        elif ch in _CLOSE_BRACKETS and stack and stack[-1] == ch:
            stack.pop()
    if in_str:
        text += '\\"' if esc else '"'
    if stack:
        text += "".join(reversed(stack))
    text = _TRAILING_COMMA_RE.sub(r"\1", text)
    return json.loads(text)


def _parse_json_arguments(raw: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw, dict):
        parsed: Any = dict(raw)
    elif isinstance(raw, str):
        s = raw.strip()
        if not s:
            parsed = {}
        else:
            try:
                parsed = json.loads(s)
            except json.JSONDecodeError:
                parsed = None
                if _json_repair is not None:
                    try:
                        parsed = _json_repair.loads(s)
                    except Exception:
                        parsed = None
                if not isinstance(parsed, dict):
                    try:
                        parsed = _stdlib_repair_json(s)
                    except Exception as exc:
                        raise ValueError(f"Unrepairable JSON arguments: {exc}") from exc
    else:
        raise ValueError("Unsupported arguments type")
    if not isinstance(parsed, dict):
        raise ValueError("Tool arguments must be a JSON object")
    return parsed


def repair_json_arguments(raw: str | dict[str, Any], schema: dict[str, Any] | None = None) -> tuple[dict[str, Any], str]:
    parsed = _parse_json_arguments(raw)
    coerced = coerce_arguments(parsed, schema)
    return coerced, canonical_json(coerced)


def _strip_layout_newlines(val: str) -> str:
    if val.startswith("\r\n"):
        val = val[2:]
    elif val.startswith("\n"):
        val = val[1:]
    if val.endswith("\r\n"):
        val = val[:-2]
    elif val.endswith("\n"):
        val = val[:-1]
    return val


def parse_qwen4_xml_parameters(body: str) -> dict[str, str]:
    params: dict[str, str] = {}
    pos = 0
    n = len(body)
    while pos < n:
        m = _XML_PARAM_TAG_RE.search(body, pos)
        if not m:
            break
        name = m.group(1)
        vs = m.end()
        ce = body.find(_PARAM_CLOSE_TAG, vs)
        if ce == -1:
            params[name] = _strip_layout_newlines(body[vs:])
            break
        params[name] = _strip_layout_newlines(body[vs:ce])
        pos = ce + _PARAM_CLOSE_LEN
    return params


def repair_swallowed_arguments(args: dict[str, Any]) -> tuple[dict[str, Any], bool, str | None]:
    """Guard llama.cpp#33752 empty single-newline parameter swallowing."""
    has_lt = False
    for v in args.values():
        if isinstance(v, str) and "<" in v:
            has_lt = True
            break
    if not has_lt:
        return dict(args), False, None
    fixed: dict[str, Any] = {}
    reparsed = False
    for k, v in args.items():
        if isinstance(v, str) and "<" in v and _LEAKED_PARAM_MARKER_RE.search(v):
            ci = v.find(_PARAM_CLOSE_TAG)
            if ci == -1:
                return {}, False, f"llama.cpp#33752 guard: unrecoverable leaked tag in '{k}'"
            first_v = _strip_layout_newlines(v[:ci])
            rem = v[ci + _PARAM_CLOSE_LEN :]
            fixed[k] = first_v
            if rem.strip():
                if not rem.lstrip().startswith(_PARAM_OPEN_PREFIX):
                    return {}, False, f"llama.cpp#33752 guard: malformed remainder in '{k}'"
                extra = parse_qwen4_xml_parameters(rem)
                if not extra:
                    return {}, False, f"llama.cpp#33752 guard: failed to re-parse '{k}'"
                fixed.update(extra)
            reparsed = True
        else:
            fixed[k] = v
    return fixed, reparsed, None


def guard_tool_calls(
    *,
    finish_reason: str | None,
    tool_calls: list[dict[str, Any]] | None = None,
    content: str | None = None,
    schemas_by_name: dict[str, dict[str, Any]] | None = None,
) -> ToolCallGuardResult:
    """Run all Qwen4 <tool_call> parser guards in deterministic order."""
    if finish_reason == "length":
        return ToolCallGuardResult(tool_calls=[], rejected=True, rejection_reason="finish_reason == 'length': truncated tool calls rejected unexecuted", cleaned_content=content)

    schemas = schemas_by_name or {}
    calls: list[Any] = list(tool_calls) if tool_calls else []
    recovered = False
    reparsed_any = False
    cleaned = content

    # llama.cpp#30078: recover <tool_call> leaked into plain content when finish_reason == "stop"
    if not calls and finish_reason == "stop" and content and "<tool_call>" in content:
        code_spans = [(m.start(), m.end()) for m in _FENCED_CODE_RE.finditer(content)] if "```" in content else []
        remove_spans: list[tuple[int, int]] = []
        for idx, m in enumerate(_TOOL_CALL_BLOCK_RE.finditer(content)):
            if code_spans:
                ms, me = m.start(), m.end()
                if any(not (me <= s or ms >= e) for s, e in code_spans):
                    continue
            inner = m.group(1).strip()
            xm = _XML_FUNC_RE.search(inner)
            if xm:
                fn_name = xm.group(1).strip()
                raw_args: Any = parse_qwen4_xml_parameters(xm.group(2))
            else:
                try:
                    pl = _parse_json_arguments(inner)
                    fn_name = str(pl.get("name", "")).strip()
                    raw_args = pl.get("arguments", {})
                except ValueError:
                    continue
            if fn_name:
                calls.append({"id": f"recovered_{idx}", "type": "function", "function": {"name": fn_name, "arguments": raw_args}})
                remove_spans.append((m.start(), m.end()))
        if calls:
            recovered = True
            pieces: list[str] = []
            cur = 0
            for s, e in remove_spans:
                pieces.append(content[cur:s])
                cur = e
            pieces.append(content[cur:])
            cleaned = "".join(pieces).strip()

    normalized_calls: list[dict[str, Any]] = []
    for raw_tc in calls:
        if not isinstance(raw_tc, dict):
            return ToolCallGuardResult(tool_calls=[], rejected=True, rejection_reason="Malformed tool call entry", cleaned_content=cleaned)
        tc = dict(raw_tc)
        raw_fn = tc.get("function")
        if raw_fn is None:
            fn: dict[str, Any] = {}
        elif isinstance(raw_fn, dict):
            fn = dict(raw_fn)
        else:
            return ToolCallGuardResult(tool_calls=[], rejected=True, rejection_reason="Malformed tool call function payload", cleaned_content=cleaned)
        name = str(fn.get("name", "")).strip()
        schema = schemas.get(name)
        raw_args_val = fn.get("arguments")
        if raw_args_val is None:
            raw_args_val = {}
        try:
            args_dict = _parse_json_arguments(raw_args_val)
        except ValueError as exc:
            return ToolCallGuardResult(tool_calls=[], rejected=True, rejection_reason=str(exc), cleaned_content=cleaned)
        fixed_args, was_reparsed, err = repair_swallowed_arguments(args_dict)
        if err:
            return ToolCallGuardResult(tool_calls=[], rejected=True, rejection_reason=err, cleaned_content=cleaned)
        reparsed_any = reparsed_any or was_reparsed
        coerced = coerce_arguments(fixed_args, schema)
        canon = canonical_json(coerced)
        fn["arguments"] = canon
        tc["function"] = fn
        tc["parsed_arguments"] = coerced
        normalized_calls.append(tc)

    return ToolCallGuardResult(
        tool_calls=normalized_calls,
        rejected=False,
        recovered_from_content=recovered,
        reparsed_empty_params=reparsed_any,
        cleaned_content=cleaned,
    )


class StuckDetector:
    """Deterministic loop, circular-edit, and mid-session reasoning_effort toggle guard."""

    __slots__ = (
        "warn_threshold",
        "halt_threshold",
        "block_effort_toggle",
        "max_tracked_calls",
        "max_tracked_files",
        "max_hashes_per_file",
        "_call_counts",
        "_file_hashes",
        "_file_hash_pos",
        "_locked_effort",
    )

    def __init__(
        self,
        *,
        warn_threshold: int = 2,
        halt_threshold: int = 3,
        block_effort_toggle: bool = True,
        max_tracked_calls: int = DEFAULT_MAX_TRACKED_CALLS,
        max_tracked_files: int = DEFAULT_MAX_TRACKED_FILES,
        max_hashes_per_file: int = DEFAULT_MAX_HASHES_PER_FILE,
    ) -> None:
        self.warn_threshold = max(1, int(warn_threshold)) if _is_finite_number(warn_threshold) else 2
        halt_val = int(halt_threshold) if _is_finite_number(halt_threshold) else 3
        self.halt_threshold = max(self.warn_threshold, halt_val)
        self.block_effort_toggle = bool(block_effort_toggle)
        self.max_tracked_calls = max(1, int(max_tracked_calls)) if _is_finite_number(max_tracked_calls) else DEFAULT_MAX_TRACKED_CALLS
        self.max_tracked_files = max(1, int(max_tracked_files)) if _is_finite_number(max_tracked_files) else DEFAULT_MAX_TRACKED_FILES
        self.max_hashes_per_file = max(1, int(max_hashes_per_file)) if _is_finite_number(max_hashes_per_file) else DEFAULT_MAX_HASHES_PER_FILE
        self._call_counts: dict[str, int] = {}
        self._file_hashes: dict[str, deque[str]] = {}
        self._file_hash_pos: dict[str, tuple[dict[str, int], int]] = {}
        self._locked_effort: str | None = None

    def record_tool_call(self, tool_name: str, arguments: dict[str, Any]) -> StuckCheckResult:
        digest = hashlib.sha256(f"{tool_name}:{canonical_json(arguments)}".encode("utf-8", errors="replace")).hexdigest()
        if digest in self._call_counts:
            count = self._call_counts.pop(digest) + 1
        else:
            while len(self._call_counts) >= self.max_tracked_calls:
                self._call_counts.pop(next(iter(self._call_counts)))
            count = 1
        self._call_counts[digest] = count
        if count >= self.halt_threshold:
            return StuckCheckResult(GuardAction.HALT, f"Repeated identical tool call '{tool_name}' {count}x", digest=digest, repeat_count=count)
        if count >= self.warn_threshold:
            return StuckCheckResult(GuardAction.WARN, f"Duplicate tool call '{tool_name}' {count}x", digest=digest, repeat_count=count)
        return StuckCheckResult(GuardAction.ALLOW, "ok", digest=digest, repeat_count=count)

    def record_file_state(self, path: str, content: str | bytes) -> StuckCheckResult:
        if isinstance(content, str):
            raw: bytes | bytearray | memoryview = content.encode("utf-8", errors="replace")
        elif isinstance(content, (bytes, bytearray, memoryview)):
            raw = content
        else:
            raw = bytes(content)
        digest = hashlib.sha256(raw).hexdigest()
        if path in self._file_hashes:
            hist = self._file_hashes.pop(path)
            self._file_hashes[path] = hist
            pos_map, seq = self._file_hash_pos[path]
        else:
            while len(self._file_hashes) >= self.max_tracked_files:
                evicted_path = next(iter(self._file_hashes))
                self._file_hashes.pop(evicted_path)
                self._file_hash_pos.pop(evicted_path, None)
            hist = deque(maxlen=self.max_hashes_per_file)
            self._file_hashes[path] = hist
            pos_map = {}
            seq = 0

        prev_seq = pos_map.get(digest)
        if len(hist) == self.max_hashes_per_file:
            oldest = hist[0]
            if pos_map.get(oldest) == seq - self.max_hashes_per_file:
                del pos_map[oldest]
        hist.append(digest)
        pos_map[digest] = seq
        self._file_hash_pos[path] = (pos_map, seq + 1)

        if prev_seq is not None:
            cycle_len = seq - prev_seq
            return StuckCheckResult(GuardAction.HALT, f"Circular edit detected on '{path}' (H_t == H_{{t-{cycle_len}}})", digest=digest, cycle_length=cycle_len)
        return StuckCheckResult(GuardAction.ALLOW, "ok", digest=digest)

    def check_reasoning_effort(self, effort: str | None) -> StuckCheckResult:
        if not effort:
            return _STUCK_ALLOW_UNSET
        norm = effort.strip().lower()
        if self._locked_effort is None:
            self._locked_effort = norm
            return StuckCheckResult(GuardAction.ALLOW, f"locked reasoning_effort={norm}")
        if norm != self._locked_effort:
            action = GuardAction.BLOCK if self.block_effort_toggle else GuardAction.WARN
            return StuckCheckResult(action, f"Mid-session reasoning_effort change '{self._locked_effort}' -> '{norm}' busts 100% of Qwen4 KV prefix")
        return _STUCK_ALLOW_UNCHANGED


def compact_tool_output(
    text: str,
    *,
    max_tokens: int = DEFAULT_COMPACT_MAX_TOKENS,
    chars_per_token: int = 4,
    spool_path: str | None = None,
) -> str:
    """Write-once deterministic ingress compactor preserving error lines and file:line anchors."""
    if not text:
        return ""
    safe_max_tokens = max(1, int(max_tokens)) if _is_finite_number(max_tokens) else DEFAULT_COMPACT_MAX_TOKENS
    safe_cpt = max(1, int(chars_per_token)) if _is_finite_number(chars_per_token) else 4
    max_chars = safe_max_tokens * safe_cpt
    if len(text) <= max_chars:
        return text

    lines = text.splitlines()
    n_lines = len(lines)
    keep = bytearray(n_lines)
    head_end = min(15, n_lines)
    tail_start = max(0, n_lines - 25)
    keep[:head_end] = _HEAD_MARK[:head_end]
    tail_len = n_lines - tail_start
    keep[tail_start:n_lines] = _TAIL_MARK[:tail_len]

    # Interior head [0..13] and interior tail [tail_start+1..n_lines-1] already have
    # themselves and both neighbors marked; only scan lines whose [i-1..i+1] can add new marks.
    scan_start = max(0, head_end - 1)
    scan_end = min(n_lines, tail_start + 1)
    if scan_start < scan_end:
        err_search = _ERROR_LINE_RE.search
        anchor_search = _FILE_LINE_ANCHOR_RE.search
        for i in range(scan_start, scan_end):
            line = lines[i]
            if err_search(line) or anchor_search(line):
                if i > 0:
                    keep[i - 1] = 1
                keep[i] = 1
                if i + 1 < n_lines:
                    keep[i + 1] = 1

    out_lines: list[str] = []
    prev = -1
    kept_count = 0
    find_keep = keep.find
    keep_one = _KEEP_ONE
    i = find_keep(keep_one, 0)
    while i != -1:
        if prev != -1 and i > prev + 1:
            out_lines.append(f"... [{i - prev - 1} lines compacted deterministically] ...")
        out_lines.append(lines[i])
        prev = i
        kept_count += 1
        i = find_keep(keep_one, i + 1)

    footer = f"\n[strata-compact: orig_chars={len(text)}, kept_lines={kept_count}/{n_lines}"
    if spool_path:
        footer += f", full_log={spool_path}"
    footer += "]"
    compacted = "\n".join(out_lines)
    budget = max(min(256, max_chars), max_chars - len(footer))
    if len(compacted) > budget:
        compacted = compacted[:budget]
    return compacted + footer


def _has_unclosed_tool_call(text: str) -> bool:
    """Return True if `text` contains an unclosed `<tool_call>` opening tag."""
    if not text:
        return False
    last_open = text.rfind("<tool_call>")
    if last_open == -1:
        return False
    return last_open > text.rfind("</tool_call>")


def recover_unclosed_think_stop(
    content: str | None,
    reasoning: str | None,
    finish_reason: str | None,
    *,
    already_continued: bool = False,
) -> dict[str, Any]:
    """Guard Strata#1053: single-shot recovery when `<think>` ends at stop with empty content."""
    if already_continued:
        return {"should_continue": False, "close_prefix": "", "reason": "already_continued"}
    if finish_reason != "stop":
        return {"should_continue": False, "close_prefix": "", "reason": "finish_reason_not_stop"}
    if (content or "").strip():
        return {"should_continue": False, "close_prefix": "", "reason": "content_non_empty"}
    if not (reasoning or "").strip():
        return {"should_continue": False, "close_prefix": "", "reason": "reasoning_empty"}
    return {"should_continue": True, "close_prefix": "</think>\n", "reason": "unclosed_think_empty_stop"}


class ThinkingBudgetController:
    """5-regime thinking budget classifier enforcing --min-think-max-tokens 32768."""

    __slots__ = (
        "min_think_max_tokens",
        "_default_soft_close_tokens",
        "_last_decision",
    )

    def __init__(self, *, min_think_max_tokens: int = DEFAULT_MIN_THINK_MAX_TOKENS, soft_close_tokens: int | None = None) -> None:
        safe_min = (
            int(min_think_max_tokens)
            if _is_finite_number(min_think_max_tokens)
            else DEFAULT_MIN_THINK_MAX_TOKENS
        )
        self.min_think_max_tokens = max(DEFAULT_MIN_THINK_MAX_TOKENS, safe_min)
        self._default_soft_close_tokens = (
            int(soft_close_tokens)
            if _is_finite_number(soft_close_tokens)
            else None
        )
        self._last_decision: BudgetDecision | None = None

    def classify(
        self,
        *,
        prompt: str,
        is_agent_turn: bool = False,
        last_tool_exit_code: int | None = None,
        last_tool_name: str | None = None,
        retry_count: int = 0,
        context_tokens: int = 0,
        requested_max_tokens: int | None = None,
    ) -> BudgetDecision:
        prompt_text = prompt if isinstance(prompt, str) else ""
        safe_retry = max(0, int(retry_count)) if _is_finite_number(retry_count) else 0
        safe_ctx = max(0, int(context_tokens)) if _is_finite_number(context_tokens) else 0
        safe_req = (
            max(0, int(requested_max_tokens))
            if _is_finite_number(requested_max_tokens)
            else 0
        )
        if is_agent_turn:
            is_ro = bool(last_tool_name) and last_tool_name.lower() in _READONLY_TOOLS
            exit_ok = last_tool_exit_code == 0 and not isinstance(last_tool_exit_code, bool)
            if exit_ok and is_ro and safe_retry == 0 and not _DEBUG_HARD_RE.search(prompt_text):
                regime, soft, reason = ThinkingRegime.AGENT_TOOL_ROUTINE, 320, "Read-only exit_code==0 agent turn"
            else:
                regime, soft, reason = ThinkingRegime.AGENT_DEBUG_HARD, 24576, "Debug/edit/retry/error agent turn"
        elif safe_ctx >= 32768 or _LONG_DOC_QA_RE.search(prompt_text):
            regime, soft, reason = ThinkingRegime.LONG_DOC_QA, 2048, "Long-document QA regime"
        elif _CODE_SINGLE_RE.search(prompt_text) or _DEBUG_HARD_RE.search(prompt_text):
            regime, soft, reason = ThinkingRegime.CODE_SINGLE, 8192, "Single-turn coding regime"
        elif not prompt_text.isascii() and _JA_CHAR_RE.search(prompt_text):
            regime, soft, reason = ThinkingRegime.JA_CHAT, 1024, "Japanese chat regime"
        else:
            regime, soft, reason = ThinkingRegime.CODE_SINGLE, 4096, "Default technical regime"

        enforced_max = max(self.min_think_max_tokens, safe_req)
        decision = BudgetDecision(regime=regime, soft_close_tokens=soft, max_tokens=enforced_max, min_think_max_tokens=self.min_think_max_tokens, reason=reason)
        self._last_decision = decision
        return decision

    def should_force_close(
        self,
        think_tokens_used: int,
        *,
        inside_tool_call: bool = False,
        recent_text: str = "",
        budget: int | None = None,
    ) -> bool:
        """Guard vllm#44676: never force-insert `</think>` inside an active/unclosed `<tool_call>`."""
        if not _is_finite_number(think_tokens_used) or think_tokens_used < 0:
            return False
        if inside_tool_call or _has_unclosed_tool_call(recent_text):
            return False
        if budget is not None:
            if not _is_finite_number(budget):
                return False
            threshold = int(budget)
        elif self._last_decision is not None:
            threshold = self._last_decision.soft_close_tokens
        elif self._default_soft_close_tokens is not None:
            threshold = self._default_soft_close_tokens
        else:
            threshold = self.min_think_max_tokens
        return threshold > 0 and think_tokens_used >= threshold
