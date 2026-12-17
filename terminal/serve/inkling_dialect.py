"""Inkling-2-Mini's wire dialect, translated to Strata's OutputParser / JsonOutputParser form.

Inkling-2-Mini renders its assistant output with explicit channel tokens:
    <|message_model|><|content_thinking|> ... <|end_message|>
    <|message_model|><|content_text|> ... <|end_message|>
    <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>
    <|message_model|>NAME<|content_invoke_tool_text|>...<|end_message|>
    <|content_model_end_sampling|>

`InklingDialect.feed()` streams these tokens into:
    <think>...</think>
    plain text
    <tool_call>\n{"name": "NAME", "arguments": {...}}\n</tool_call>

Using JSON inside `<tool_call>...</tool_call>` (read by InklingOutputParser -> JsonOutputParser) preserves
arbitrary XML special characters (`<`, `>`, `&`, `</parameter>`), nested quotes, booleans/numbers/arrays,
and multiline code losslessly while reusing all downstream OpenAI / Anthropic / Responses / MCP streaming!
"""
from __future__ import annotations

import json
import math
import os
import re

MSG_MODEL = "<|message_model|>"
CONTENT_THINK = "<|content_thinking|>"
CONTENT_TEXT = "<|content_text|>"
CONTENT_TOOL_ERROR = "<|content_tool_error|>"   # a text block the model can open (id 200022): read as text, not shown as a tag
CONTENT_TOOL_JSON = "<|content_invoke_tool_json|>"
CONTENT_TOOL_TEXT = "<|content_invoke_tool_text|>"
CONTENT_XML = "<|content_xml|>"
END_MSG = "<|end_message|>"
END_SAMPLING = "<|content_model_end_sampling|>"
ENDOFTEXT = "<|endoftext|>"

ALL_CHANNEL_TAGS = frozenset((
    MSG_MODEL, CONTENT_THINK, CONTENT_TEXT, CONTENT_TOOL_ERROR, CONTENT_TOOL_JSON, CONTENT_TOOL_TEXT,
    CONTENT_XML, END_MSG, END_SAMPLING, ENDOFTEXT,
))
_HEADER_TAGS = (CONTENT_THINK, CONTENT_TEXT, CONTENT_TOOL_ERROR, CONTENT_TOOL_JSON, CONTENT_TOOL_TEXT, CONTENT_XML, END_MSG, END_SAMPLING, ENDOFTEXT, MSG_MODEL)
_IDLE_TAGS = (MSG_MODEL, CONTENT_THINK, CONTENT_TEXT, CONTENT_TOOL_ERROR, CONTENT_TOOL_JSON, CONTENT_TOOL_TEXT, CONTENT_XML, END_MSG, END_SAMPLING, ENDOFTEXT)
_THINK_TAGS = (END_MSG, CONTENT_TEXT, CONTENT_TOOL_ERROR, END_SAMPLING, ENDOFTEXT)
_TEXT_TAGS = (END_MSG, END_SAMPLING, ENDOFTEXT)
_MAX_TAG = max(len(t) for t in _HEADER_TAGS)
_MAX_HEADER_CHARS = 128
def _compile_tag_matcher(tags: tuple[str, ...]):
    return (tags, frozenset(tags), re.compile("|".join(re.escape(t) for t in tags)), max(len(t) for t in tags))


_IDLE_MATCHER = _compile_tag_matcher(_IDLE_TAGS)
_THINK_MATCHER = _compile_tag_matcher(_THINK_TAGS)
_TEXT_MATCHER = _compile_tag_matcher(_TEXT_TAGS)
_STATE_MATCHERS = {
    "idle": _IDLE_MATCHER,
    "think_end": _IDLE_MATCHER,
    "text_end": _IDLE_MATCHER,
    "think": _THINK_MATCHER,
    "header": _IDLE_MATCHER,
}
_CLOSEABLE_BEFORE_CHANNEL = frozenset({"think", "think_end", "text_end"})
_JSON_ENCODE = json.JSONEncoder(ensure_ascii=False).encode
_JSON_ENCODE_ASCII = json.JSONEncoder().encode
_EMPTY_THINK = f"{MSG_MODEL}{CONTENT_THINK}{END_MSG}"
_OPEN_TEXT = f"{MSG_MODEL}{CONTENT_TEXT}"
_OPEN_EMPTY_THINK_SUFFIX = f"{CONTENT_THINK}{END_MSG}"
_PROMPT_ALREADY_OPEN = (CONTENT_TEXT, CONTENT_TOOL_JSON, CONTENT_TOOL_TEXT, _EMPTY_THINK)
_RE_JSON_OBJ = re.compile(r"\{.*\}", re.S)
_RE_XML_CALL = re.compile(r'<(?:tool_call|invoke)\b[^>]*\bname=["\']([^"\']+)["\'][^>]*>(.*?)</(?:tool_call|invoke)>', re.S)
_RE_XML_PARAM = re.compile(r'<(?:param|parameter)\b[^>]*\bname=["\']([^"\']+)["\'][^>]*>(.*?)</(?:param|parameter)>', re.S)
_RE_FORCE_CALL = re.compile(r"<tool_call>\n(?:<function=([^>\n]+)>\n)?")


def _safe_json_call(name: str, arguments) -> str:
    """Serialize a tool call as `<tool_call>\\n{...}\\n</tool_call>` with `</` escaped as `<\\/` so literal `</tool_call>` in args never breaks framing."""
    payload = _JSON_ENCODE({"name": name, "arguments": arguments}).replace("</", "<\\/")
    return f"<tool_call>\n{payload}\n</tool_call>"


def _parse_tool_body(header_name: str, body: str, kind: str, *, truncated: bool = False) -> str:
    raw = body.strip()
    fallback_name = header_name.strip()
    if kind == "tool_json":
        try:
            obj = json.loads(raw)
        except ValueError:
            # Recover common trailing garbage / unclosed brace if cut
            obj = None
            m = _RE_JSON_OBJ.search(raw)
            if m:
                try:
                    obj = json.loads(m.group(0))
                except ValueError:
                    obj = None
        if isinstance(obj, dict):
            name = str(obj.get("name") or fallback_name).strip()
            args = obj.get("args") if "args" in obj else obj.get("arguments")
            if args is None:
                args = {k: v for k, v in obj.items() if k != "name"} if "name" in obj else {}
            if isinstance(args, str):
                try:
                    parsed = json.loads(args)
                    if isinstance(parsed, dict):
                        args = parsed
                except ValueError:
                    args = {"raw": args}
            if not isinstance(args, dict):
                args = {"value": args}
            if name:
                return _safe_json_call(name, args)
        if truncated and raw and not raw.startswith("{"):
            return raw
        if fallback_name:
            return _safe_json_call(fallback_name, {"raw": raw} if raw else {})
        return raw
    # tool_text / content_xml: check if it is JSON or XML `<function=...>` / raw text
    if raw.startswith("{"):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                name = str(obj.get("name") or fallback_name).strip()
                args = obj.get("args") if "args" in obj else obj.get("arguments", {})
                if name and isinstance(args, dict):
                    return _safe_json_call(name, args)
        except ValueError:
            pass
    if "<function=" in raw:
        return f"<tool_call>\n{raw}\n</tool_call>"
    if "<tool_call" in raw or "<invoke" in raw:
        m_call = _RE_XML_CALL.search(raw)
        if m_call:
            xname = m_call.group(1).strip()
            xbody = m_call.group(2)
            xargs = {
                pm.group(1).strip(): pm.group(2)
                for pm in _RE_XML_PARAM.finditer(xbody)
            }
            if xname:
                return _safe_json_call(xname, xargs)
    if fallback_name:
        return _safe_json_call(fallback_name, {"input": raw} if raw else {})
    return raw


class InklingDialect:
    """Stateful streaming translator: one instance per assistant reply."""

    def __init__(self):
        self.state = "idle"          # idle | header | think | think_end | text | text_end | tool_json | tool_text
        self.buf = ""
        self._header_parts: list[str] = []
        self._header_len = 0
        self._tool_parts: list[str] = []
        self._end_ws_parts: list[str] = []
        self.calls = 0
        self._in_think = False

    def _matcher_for(self):
        return _STATE_MATCHERS.get(self.state, _TEXT_MATCHER)

    @staticmethod
    def _split(buf: str, pos: int, tags: tuple[str, ...], tag_re: re.Pattern, max_tag: int):
        n = len(buf)
        first_open = buf.find("<|", pos)
        if first_open < 0:
            if n > pos and buf[-1] == "<":
                return -1, None, n - 1
            return -1, None, -1
        m = tag_re.search(buf, first_open)
        if m is not None:
            return m.start(), m.group(0), -1
        start = max(first_open, n - max_tag + 1)
        j = buf.find("<|", start)
        while j >= 0:
            tail = buf[j:]
            if any(t.startswith(tail) for t in tags):
                return -1, None, j
            j = buf.find("<|", j + 1)
        if buf[-1] == "<":
            return -1, None, n - 1
        return -1, None, -1

    def feed_channels(self, text: str = "", final: bool = False, reason: str | None = None) -> list[tuple[str, str]]:
        """Stream raw Inkling-2-Mini output into typed `("reasoning" | "content", text)` chunks.
        Tool invocations are emitted in the `"content"` channel as `<tool_call>\\n{...}\\n</tool_call>` JSON frames."""
        buf = (self.buf + text) if self.buf else text
        pos = 0
        n = len(buf)
        out: list[tuple[str, str]] = []
        while True:
            tags, _tag_set, tag_re, max_tag = self._matcher_for()
            i, tag, hold = self._split(buf, pos, tags, tag_re, max_tag)
            if tag is None:
                end = n if (hold < 0 or final) else hold
                if end > pos:
                    self._emit_typed(buf[pos:end], out)
                self.buf = "" if end >= n else buf[end:]
                break
            if i > pos:
                self._emit_typed(buf[pos:i], out)
            pos = i + len(tag)
            if tag in self._matcher_for()[1]:
                self._handle_tag_typed(tag, out)
            else:
                self._emit_typed(tag, out)
        if final:
            self._finish_typed(out, reason=reason)
        return out

    def feed_token(self, piece: str, *, is_special: bool) -> list[tuple[str, str]]:
        """Token-aware streaming entry point (#6675): ordinary BPE tokens (`is_special=False`) are emitted as
        literal text in the current channel and can never trigger structural channel transitions even when they
        spell `<|message_model|>`, `<|content_thinking|>`, or `<|end_message|>`. Real special channel tokens
        (`is_special=True`) drive the state machine directly."""
        out: list[tuple[str, str]] = []
        if not piece:
            return out
        if self.buf:
            pending, self.buf = self.buf, ""
            self._emit_typed(pending, out)
        if is_special and piece in ALL_CHANNEL_TAGS:
            if piece in self._matcher_for()[1]:
                self._handle_tag_typed(piece, out)
            else:
                self._emit_typed(piece, out)
            return out
        self._emit_typed(piece, out)
        return out

    def feed(self, text: str = "", final: bool = False, reason: str | None = None) -> str:
        """Stream raw Inkling-2-Mini output into `<think>...</think>` + text + `<tool_call>...</tool_call>` string."""
        parts: list[str] = []
        for kind, chunk in self.feed_channels(text, final=final, reason=reason):
            if kind == "reasoning":
                if not self._in_think:
                    parts.append("<think>")
                    self._in_think = True
                parts.append(chunk)
            else:
                if self._in_think:
                    parts.append("</think>")
                    self._in_think = False
                parts.append(chunk)
        if final and self._in_think:
            parts.append("</think>")
            self._in_think = False
        return "".join(parts)

    def _emit_typed(self, chunk: str, out: list[tuple[str, str]]) -> None:
        if not chunk:
            return
        state = self.state
        if state == "think":
            # The thinking goes out as it is written (the reasoning channel: reasoning_content, thinking blocks, reasoning items).
            out.append(("reasoning", chunk))
            return
        if state == "text":
            out.append(("content", chunk))
            return
        if state in ("tool_json", "tool_text"):
            self._tool_parts.append(chunk)
            return
        if state == "think_end":
            # Lookahead after <|end_message|> in thinking (#6675): only another structural tag confirms end-of-thinking;
            # ordinary text means <|end_message|> was quoted inside thinking, so stay in think without leaking!
            if not chunk.strip():
                self._end_ws_parts.append(chunk)
                return
            ws = "".join(self._end_ws_parts)
            self._end_ws_parts.clear()
            out.append(("reasoning", END_MSG + ws + chunk))
            self.state = "think"
            return
        if state == "text_end":
            # Lookahead after <|end_message|> in visible text (#6675): ordinary text means <|end_message|> was quoted
            # literally in the answer, so restore it verbatim and continue in text state!
            if not chunk.strip():
                self._end_ws_parts.append(chunk)
                return
            ws = "".join(self._end_ws_parts)
            self._end_ws_parts.clear()
            out.append(("content", END_MSG + ws + chunk))
            self.state = "text"
            return
        if state == "idle":
            out.append(("content", chunk))
            if chunk.strip():
                self.state = "text"
        elif state == "header":
            self._header_parts.append(chunk)
            self._header_len += len(chunk)
            # A real Inkling tool-name header is short and single-line; if newlines or >128 chars arrive without a
            # `<|content_*|>` tag, the model omitted `<|content_text|>` and is writing plain text (#6620).
            if "\n" in chunk or self._header_len > _MAX_HEADER_CHARS:
                out.append(("content", "".join(self._header_parts)))
                self._header_parts.clear()
                self._header_len = 0
                self.state = "text"

    def _close_channel_typed(self, out: list[tuple[str, str]]) -> None:
        if self.state in ("tool_json", "tool_text"):
            rendered = _parse_tool_body("".join(self._header_parts), "".join(self._tool_parts), self.state)
            if rendered:
                if "<tool_call>" in rendered:
                    self.calls += 1
                out.append(("content", rendered))
            self._tool_parts.clear()
            self._header_parts.clear()
            self._header_len = 0
        elif self.state == "header":
            if self._header_parts:
                out.append(("content", "".join(self._header_parts)))
                self._header_parts.clear()
                self._header_len = 0
        elif self.state in _CLOSEABLE_BEFORE_CHANNEL:
            self._end_ws_parts.clear()

    def _handle_tag_typed(self, tag: str, out: list[tuple[str, str]]) -> None:
        if tag in (END_SAMPLING, ENDOFTEXT):
            self._close_channel_typed(out)
            self.state = "idle"
            return
        if tag == END_MSG:
            if self.state == "think":
                self._end_ws_parts.clear()
                self.state = "think_end"
                return
            if self.state == "think_end":
                # Second <|end_message|> after a quoted one inside thinking: keep absorbing the first and hold the second
                out.append(("reasoning", END_MSG + "".join(self._end_ws_parts)))
                self._end_ws_parts.clear()
                return
            if self.state == "text":
                self._end_ws_parts.clear()
                self.state = "text_end"
                return
            if self.state == "text_end":
                # Adjacent quoted + real <|end_message|> in visible text (#6675): emit the first, hold the second
                out.append(("content", END_MSG + "".join(self._end_ws_parts)))
                self._end_ws_parts.clear()
                return
            self._close_channel_typed(out)
            self.state = "idle"
            return
        if tag == MSG_MODEL:
            self._close_channel_typed(out)
            self.state = "header"
            self._header_parts.clear()
            self._header_len = 0
            return
        if tag == CONTENT_THINK:
            self._close_channel_typed(out)
            self._header_parts.clear()
            self._header_len = 0
            self.state = "think"
            return
        if tag in (CONTENT_TEXT, CONTENT_TOOL_ERROR):
            if self.state in _CLOSEABLE_BEFORE_CHANNEL:
                self._close_channel_typed(out)
            self._header_parts.clear()
            self._header_len = 0
            self.state = "text"
            return
        if tag == CONTENT_TOOL_JSON:
            if self.state in _CLOSEABLE_BEFORE_CHANNEL:
                self._close_channel_typed(out)
            self.state = "tool_json"
            self._tool_parts.clear()
            return
        if tag in (CONTENT_TOOL_TEXT, CONTENT_XML):
            if self.state in _CLOSEABLE_BEFORE_CHANNEL:
                self._close_channel_typed(out)
            self.state = "tool_text"
            self._tool_parts.clear()
            return

    def _finish_typed(self, out: list[tuple[str, str]], reason: str | None = None) -> None:
        if self.state == "header" and self._header_parts:
            out.append(("content", "".join(self._header_parts)))
        elif self.state in ("tool_json", "tool_text"):
            header_acc = "".join(self._header_parts)
            tool_acc = "".join(self._tool_parts)
            if tool_acc.strip() or header_acc.strip():
                rendered = _parse_tool_body(header_acc, tool_acc, self.state, truncated=True)
                if rendered:
                    if "<tool_call>" in rendered:
                        self.calls += 1
                    out.append(("content", rendered))
        self._header_parts.clear()
        self._header_len = 0
        self._tool_parts.clear()
        self._end_ws_parts.clear()
        self.state = "idle"


# #6734: what the server writes into the model's hidden thinking when its budget (reasoning_budget_tokens) is spent: a short
# sentence and the block's own end.  The model then opens its next turn itself (`<|message_model|>` and the text, or a call).
# The Qwen wrap-up ends in `</think>`, which Inkling does not use.
REASONING_WRAP_UP = "\n\nI have thought about this long enough; time to give my answer.<|end_message|>"


def force_text(force):
    """Translate Qwen-style forced tool call opener into Inkling-2-Mini's native invocation prefix."""
    if not isinstance(force, str):
        return force
    m = _RE_FORCE_CALL.fullmatch(force)
    if not m:
        return force
    name = m.group(1) or ""
    if name:
        return f'{MSG_MODEL}{name}{CONTENT_TOOL_JSON}{{"name":{_JSON_ENCODE_ASCII(name)},"args":'
    return MSG_MODEL


def translate(text: str) -> str:
    return InklingDialect().feed(text, final=True)


# ---- thinking levels: the template's own (chat_template.jinja: "Thinking effort level: <number>") ----
# The model is designed for these levels: 0 = no thinking, then the more the higher.  A request's reasoning_effort / enable_thinking / thinking
# block reaches the template as the word below (None -> the default level).  Like robertkarl/UnbiasedStrata (MIT): none, 0 or enable_thinking
# false is level 0; every other level goes through to the template.
EFFORT_LEVEL = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}
DEFAULT_EFFORT = os.environ.get("STRATA_INKLING_EFFORT", "low").strip().lower() or "low"
EFFORT = {
    "none": "none", "off": "none", "no_think": "none", "disabled": "none", "false": "none", "0": "none", "0.0": "none",
    "minimal": "minimal", "min": "minimal", "low": "low", "medium": "medium", "med": "medium", "high": "high", "auto": "high", "default": "high",
    "xhigh": "xhigh", "max": "max", "maximum": "max",
}


def normalize_effort(value=None):
    """A client's effort -> the template's word (or a number in (0, 0.99]).  None / "" -> the default level.  ValueError for anything else."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return DEFAULT_EFFORT if DEFAULT_EFFORT in EFFORT_LEVEL else "low"
    if value is False:
        return "none"
    if value is True:
        return normalize_effort(None)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        f = float(value)
        if not math.isfinite(f):
            raise ValueError(f"unknown reasoning effort {value!r}: use none, minimal, low, medium, high or max (or a number from 0 to 0.99)")
        if f <= 0:
            return "none"
        if f > 0.99:
            return "max"
        return f
    key = str(value).strip().lower()
    if key in EFFORT:
        return EFFORT[key]
    try:
        return normalize_effort(float(key))
    except ValueError:
        raise ValueError(f"unknown reasoning effort {value!r}: use none, minimal, low, medium, high or max (or a number from 0 to 0.99)") from None


def effort_of(kwargs: dict | None):
    """The level a request's kwargs ask for: (the template's word or number, its number).  enable_thinking false is level 0."""
    kwargs = kwargs or {}
    word = "none" if kwargs.get("enable_thinking") is False else normalize_effort(kwargs.get("reasoning_effort"))
    return word, (EFFORT_LEVEL[word] if isinstance(word, str) else float(word))


def thinking_on(kwargs: dict | None) -> bool:
    return effort_of(kwargs)[1] > 0.0


def template_kwargs(kwargs: dict) -> dict:
    """Kwargs for Inkling-2-Mini's chat_template.jinja: the request's level (the default when it names none) as reasoning_effort."""
    out = dict(kwargs)
    out.pop("thinking_mode", None)
    word, level = effort_of(out)
    out["reasoning_effort"] = word
    out["enable_thinking"] = level > 0.0
    return out


# ---- #7241 (opt-in, the config's "effort_position": "end"): the thinking level at the tail ----
# The template writes `Thinking effort level: X` right after the tool declarations, so a request at another level starts differently and the engine reads
# the whole conversation again.  With the option the HISTORY is rendered at the one constant level (the default) and a request at another level adds the
# same system turn the template writes, at the END, right before the answer.  Needs an Inkling engine that checkpoints in front of that turn
# (--tail-role-token, as the main engine's #458); without it the option is off.  A later line only BLENDS with the header level (the reporter's
# numbers: header 0.9 + tail 0.2 gave 485 thinking tokens between 253 at 0.2 and 712 at 0.9), so this is not the default and not the same answers.
TAIL_ROLE_TEXT = "<|message_system|>"                                # the token that opens the trailing turn: the engine's --tail-role-token
EFFORT_TAIL_TURN = "<|message_system|><|content_text|>Thinking effort level: {}<|end_message|>"     # the template's own line


TAIL_TURN_MAX_TOKENS = 64      # the engine looks for the trailing turn within the last this many tokens (ink_serve.h kTailTurnMaxTokens)
TAIL_TURN_AFTER = 16           # ... and only after the first this many (the head's own level / tool turns are not a tail)


def ckpt_position(ids: list[int], tail_role_token: int = -1) -> int:
    """Where the engine takes the prompt-end checkpoint of `ids` (ink_serve.h prompt_ckpt_position): the last token's place, prompt_len - 1, or - with
    `--tail-role-token T` and a turn that opens with T within the last 64 tokens (after the first 16) - one token in front of that turn, so the
    checkpoint holds the conversation whichever level the next request asks for.  The engine reuses a checkpoint only when its `ids[:position]` start
    the next prompt, so serve's slot choice has to use this same position, not prompt_len - 1 (the prompt of a request at a non-default level ends
    with the level turn; the next request's history does not)."""
    n = len(ids)
    at = n - 1
    if tail_role_token is None or isinstance(tail_role_token, bool) or tail_role_token < 0:
        return at
    i = n - 1
    while i > TAIL_TURN_AFTER and n - i <= TAIL_TURN_MAX_TOKENS:
        if ids[i] == tail_role_token:
            return min(at, i - 1)
        i -= 1
    return at


def tail_role_token_of(args) -> int:
    """The id after `--tail-role-token` in an engine's arguments, -1 when there is none."""
    items = [str(a) for a in (args or ())]
    for i, a in enumerate(items):
        if a == "--tail-role-token":
            try:
                return int(items[i + 1])
            except (IndexError, ValueError):
                return -1
        if a.startswith("--tail-role-token="):
            try:
                return int(a.split("=", 1)[1])
            except ValueError:
                return -1
    return -1


def level_text(level: float) -> str:
    """The level as the template prints it: "0" for none, else the number (0.2, 0.9, 0.99)."""
    return "0" if level == 0.0 else str(float(level))


def effort_tail(kwargs: dict | None) -> tuple[str, str]:
    """(the level word the history is rendered at, the trailing turn) for the effort-at-the-end option.  The history is always rendered at the
    default level (STRATA_INKLING_EFFORT, low unless set); a request at that level has no trailing turn and renders exactly as without the option."""
    base = normalize_effort(None)
    _, base_level = effort_of({"reasoning_effort": base})
    _, level = effort_of(kwargs)
    if level == base_level:
        return base, ""
    return base, EFFORT_TAIL_TURN.format(level_text(level))


def prepare_messages(messages: list[dict], *, has_tools: bool = False, thinking: bool = False) -> list[dict]:
    """Canonicalize assistant tool_call arguments from JSON strings to dicts so Inkling-2-Mini's chat_template.jinja
    never raises `tool call arguments must be a parsed object, not a JSON string`.

    With `has_tools` at level 0 (no `thinking`) the history also gets the empty thinking turn `finish_prompt` forces (see
    `_mark_forced_thinking`); pass the same `has_tools` and `thinking` to `finish_prompt`, which takes the marker out again.
    With thinking on nothing is appended to the prompt, so nothing is replayed either."""
    out = []
    for m in messages:
        if not isinstance(m, dict) or not m.get("tool_calls"):
            out.append(m)
            continue
        new_calls = []
        changed = False
        for tc in m["tool_calls"]:
            if not isinstance(tc, dict) or not isinstance(tc.get("function"), dict):
                new_calls.append(tc)
                continue
            fn = dict(tc["function"])
            args = fn.get("arguments")
            if isinstance(args, str):
                changed = True
                try:
                    parsed = json.loads(args) if args.strip() else {}
                    fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                except ValueError:
                    fn["arguments"] = {"raw": args}
            elif args is None:
                changed = True
                fn["arguments"] = {}
            new_calls.append({**tc, "function": fn})
        out.append({**m, "tool_calls": new_calls} if changed else m)
    return _mark_forced_thinking(out) if (has_tools and not thinking) else out


# A private-use marker, put in an assistant message's `reasoning_content` and removed again by `finish_prompt`.
_EMPTY_THINK_MARK = "\ue000strata-inkling-empty-thinking\ue001"


def _has_mark(obj) -> bool:
    if obj is None or isinstance(obj, (bool, int, float)):
        return False
    if isinstance(obj, str):
        return _EMPTY_THINK_MARK in obj
    if isinstance(obj, dict):
        return any(_has_mark(k) or _has_mark(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return any(_has_mark(x) for x in obj)
    return _EMPTY_THINK_MARK in str(obj)


def _mark_forced_thinking(messages: list[dict]) -> list[dict]:
    """With tools, `finish_prompt` ends every prompt with an empty thinking turn and the model answers after it. When
    that answer comes back in the history, the template leaves the turn out (it renders a thinking turn only for a
    non-empty `reasoning_content`), so the next prompt stops matching the previous one right before the answer and the
    engine reads the whole conversation again on every turn of an agent.  Give each earlier assistant turn that has no
    thinking of its own a marker as its `reasoning_content`: the template then writes the thinking turn where the model
    wrote it, from the structure of the messages, and `finish_prompt` empties the marker.  Left alone: the last message
    (a prefilled reply), a named assistant, an assistant turn with neither text nor tool calls, and everything when
    a message already contains the marker."""
    if not messages or _has_mark(messages):
        return messages
    last = len(messages) - 1
    out = []
    for i, m in enumerate(messages):
        if (i != last and isinstance(m, dict) and m.get("role") == "assistant" and not m.get("reasoning_content")
                and not m.get("name") and (m.get("tool_calls") or m.get("content"))):
            m = {**m, "reasoning_content": _EMPTY_THINK_MARK}
        out.append(m)
    return out


def finish_prompt(prompt: str, *, has_tools: bool = False, forced: bool = False, thinking: bool = False) -> str:
    """Append an explicit non-thinking turn opener to a rendered Inkling-2-Mini prompt (#6612, #6620, #6627).

    Inkling-2-Mini's `chat_template.jinja` ends at `<|end_message|>` with no assistant opener, so even with
    `Thinking effort level: 0` the model still generates `<|message_model|><|content_thinking|>...<|end_message|>`
    (burning `max_tokens`, causing empty replies, and breaking multi-turn prefix reuse).
    - Without tools: append `<|message_model|><|content_text|>` so generation starts directly in visible text
      and matches the next turn's rendered assistant prefix verbatim.
    - With tools: append an empty thinking turn `<|message_model|><|content_thinking|><|end_message|>` so the
      model immediately selects either `<|message_model|><|content_text|>` or a tool invocation without wasting
      tokens or looping inside hidden thinking.
    With `thinking` (a level above 0) nothing is appended: the model opens its own thinking turn, then its answer or a call.
    Idempotent if the prompt already carries an opener or when a forced tool-call opener will be appended.
    """
    if _EMPTY_THINK_MARK in prompt:
        prompt = prompt.replace(_EMPTY_THINK_MARK, "")
    if not prompt or forced or thinking:
        return prompt
    if prompt.endswith(_PROMPT_ALREADY_OPEN):
        return prompt
    if prompt.endswith(MSG_MODEL):
        return prompt + (_OPEN_EMPTY_THINK_SUFFIX if has_tools else CONTENT_TEXT)
    return prompt + (_EMPTY_THINK if has_tools else _OPEN_TEXT)
