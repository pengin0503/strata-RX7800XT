"""Moved unchanged out of serve/server.py (file split, cleanup step 5): the core part. `serve.server` imports these names back,
so every caller and test still reaches them as `serve.server.<name>`."""
from __future__ import annotations

from array import array
import codecs
import difflib
import io
import math
from collections.abc import Mapping, Sequence
import os
import re
import time
from serve.frontend import CALL_END, CALL_START, FUNC_END, FUNC_START, Event

from serve.server_parts.base import IM_END, RATE_MIN_SPAN_S


def end_token_ids(tokenizer) -> set[int]:
    """The ids that end a reply for a tokenizer whose family was not named.

    Qwen's <|im_end|> and <|endoftext|> end a reply only where each is ONE token.  A tokenizer without them (one that
    splits "<|im_end|>" into '<', '|', 'im', '_end', '|', '>') would make every piece of them a stop id: the reply ended in front
    of the first "|", ">", "end", "of", "text" or "im" it wrote, so "Nerazim" came out as "Neraz" (#4576, and a table's first
    "|" in #4137).  Those ids are left out, and the end token the tokenizer names (special_ids "eos") ends the reply instead."""
    ids: set[int] = set()
    for marker in (IM_END, "<|endoftext|>", "<|plamo:tag|>", "<|plamo:bos|>"):
        got = tokenizer.encode(marker, parse_special=True)
        if len(got) == 1:
            ids.add(int(got[0]))
    if not ids:
        eos = (getattr(tokenizer, "special_ids", None) or {}).get("eos")
        if eos is not None:
            ids.add(int(eos))
    return ids


_UTF8_INC_DECODER = codecs.getincrementaldecoder("utf-8")


class Detokenizer:
    """Incremental decode: each token's bytes go through an incremental UTF-8 decoder, which emits the complete
    characters and holds a multi-byte character split across tokens until it is complete (invalid bytes become
    U+FFFD, as a whole decode with errors="replace" makes them).  Constant time per token - the old re-decode of
    every generated id cost 2 ms per token after 8K tokens and 4 ms after 16K (perf-review F-1).  A tokenizer
    without `token_bytes` (the tests' byte tokenizer) keeps the re-decode."""

    def __init__(self, tok):
        self.tok, self.ids, self.sent = tok, [], 0
        token_bytes = getattr(tok, "token_bytes", None)
        if token_bytes is not None:
            inc = _UTF8_INC_DECODER(errors="replace")
            self.inc = inc
            self._inc_decode = inc.decode
            self._token_bytes = token_bytes
        else:
            self.inc = None
            self._inc_decode = None
            self._token_bytes = None

    def pending(self) -> bool:
        """A character is split across the tokens so far: its first bytes are held."""
        if self.inc is not None:
            return bool(self.inc.getstate()[0])
        return self.tok.decode(self.ids).endswith("\ufffd")

    def push(self, t: int) -> str:
        if self._inc_decode is not None:
            return self._inc_decode(self._token_bytes(t))
        self.ids.append(t)
        text = self.tok.decode(self.ids)
        if text.endswith("\ufffd"):
            return ""
        delta, self.sent = text[self.sent:], len(text)
        return delta


OPENAI_MAX_STOP = 4                                  # OpenAI's limit on `stop`
_TOKEN_LIMIT_INT_RE = re.compile(r"[+-]?[0-9]+")
_CLOSEST_NORM_RE = re.compile(r"[_\-.\s]")
_FUNC_NAME_RE = re.compile(r"<function=([^<>\n]+?)>")
_JSON_CALL_NAME_RE = re.compile(r'<tool_call>\s*\{[^{}]*?"name"\s*:\s*"([^"\\\n]+)"', re.S)


#: What a request may ask for that the all-cards split engine cannot do (its GEN parser has no such keys): answered with a 400 before anything is sent, not with an error in
#: the middle of a reply. logit_bias is refused the same way by logit_bias.validate_request (the split engine does not report logit_bias=1).
SPLIT_REFUSED_FEATURES = ("logprobs", "logit_bias")


def top_logprobs(req: dict):
    """The K for the engine's logprobs=K, or None when the request did not ask.

    OpenAI: "logprobs": true with "top_logprobs" 0..20; the legacy completions form,
    "logprobs": N, is taken as N."""
    lp = req.get("logprobs")
    if lp is True:
        k = req.get("top_logprobs")
        return max(0, min(20, k)) if isinstance(k, int) and not isinstance(k, bool) else 0
    if isinstance(lp, int) and not isinstance(lp, bool) and lp >= 0:
        return min(20, lp)
    return None


def allowed_ids(req: dict) -> list:
    """`allowed_token_ids`: the ids a caller named, or [] (vLLM's semantics, see LogprobEntries)."""
    ids = req.get("allowed_token_ids")
    if not isinstance(ids, (list, tuple)):
        return []
    return [x for x in ids if isinstance(x, int) and not isinstance(x, bool) and x >= 0]


def batch_slots_on(engine) -> bool:
    """Does this engine run requests in batch slots ("parallel", whose `BT` lines carry no LP lines)?

    Asked of each engine behind a ReplicaEngine: its own `batch` is how many requests it can run at once, so it
    counts a replica without slots as one (serve/replicas.py) -- a server with `--replicas 2` and no `--parallel`
    has none, and reads every reply by the GEN path, which does write them."""
    return any(int(getattr(e, "batch", 0) or 0) for e in (getattr(engine, "engines", None) or [engine]))


NO_LINE = object()                                   # StrataEngine.generate: no line held after a token


def token_limit(value, name: str):
    """#4037: a reply's token limit (max_tokens, max_completion_tokens) is a whole number: 1 or more, or -1 / 0 for no cap
    (docs/DETAILS.md).  None (absent or null) stays None.  A whole number written as a float (4096.0) or as a string of
    digits with an optional sign ("1024": clients rely on it, as int() always took it) is converted.  A boolean, a fraction
    (2.5, "2.5"), any other string or any other type is refused: int() used to turn true into 1 and 2.5 into 2.
    ValueError = a 400."""
    if value is None:
        return None
    if isinstance(value, str) and _TOKEN_LIMIT_INT_RE.fullmatch(value):
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (isinstance(value, float) and (not math.isfinite(value) or not value.is_integer())) \
            or value < -1:
        raise ValueError(f"{name} must be a whole number, 1 or more, or -1 or 0 for no cap")
    return int(value)


def stop_strings(req: dict) -> list[str]:
    """The request's stop strings: OpenAI's `stop` (a string or a list of up to 4) or Anthropic's `stop_sequences`
    (a list).  Empty strings are left out.  A bad value is a ValueError, so a 400 before anything is generated."""
    req = req or {}
    if req.get("stop") is not None:
        stop = req["stop"]
        stop = [stop] if isinstance(stop, str) else stop
        if not isinstance(stop, list) or not all(isinstance(x, str) for x in stop):
            raise ValueError("stop must be a string or a list of strings")
        if len(stop) > OPENAI_MAX_STOP:
            raise ValueError(f"stop takes at most {OPENAI_MAX_STOP} strings")
    elif req.get("stop_sequences") is not None:
        stop = req["stop_sequences"]
        if not isinstance(stop, list) or not all(isinstance(x, str) for x in stop):
            raise ValueError("stop_sequences must be a list of strings")
    else:
        return []
    return [x for x in stop if x]


class StopMatcher:
    """Cuts the answer's text at the first stop string.  Text that could still be the start of a stop string is held
    back (only that tail, never more), so a stop string split across tokens or chunks is still found and never sent."""

    def __new__(cls, stops: list[str]):
        # Keep the normal small-stop hot path unchanged. Cap the table at
        # 256 KiB, and use it only for a single long delimiter.
        if cls is StopMatcher and len(stops) == 1 and 64 <= len(stops[0]) <= 65536:
            return object.__new__(_LongStopMatcher)
        return object.__new__(cls)

    def __init__(self, stops: list[str]):
        self.stops, self.held, self.hit = tuple(dict.fromkeys(stops)), "", None
        self._initials = frozenset(s[0] for s in self.stops if s)
        self._has_empty = "" in self.stops
        self._prefix_stops = tuple((s, len(s) - 1, s[0]) for s in self.stops if len(s) > 1)
        # Anthropic accepts arbitrary lists; bound how much request text we
        # compile/cache as a pattern, with the original search as fallback.
        compile_search = (4 < len(self.stops) <= 64 and all(self.stops)
                          and sum(map(len, self.stops)) <= 4096)
        self._search = (re.compile("|".join(re.escape(s) for s in self.stops))
                        if compile_search else None)

    def push(self, text: str) -> str:
        """-> the text that is safe to send now; after a match, self.hit is the stop string and nothing more comes."""
        if self.hit is not None:
            return ""
        if not self.held:
            if not text and not self._has_empty:
                return ""
            # Short deltas without any stop initial can neither match nor
            # start a held prefix. Keep long chunks in the native searches.
            if len(text) == 1:
                if text not in self._initials:
                    return text
            elif len(text) <= 32 and not self._has_empty and self._initials.isdisjoint(text):
                return text
        buf = self.held + text if self.held else text
        if self._search is not None:
            m = self._search.search(buf)
            if m is not None:
                self.held, self.hit = "", m.group(0)
                return buf[:m.start()]
        else:
            first = None
            for s in self.stops:
                i = buf.find(s)
                if i >= 0 and (first is None or i < first[0]):
                    first = (i, s)
            if first is not None:
                self.held, self.hit = "", first[1]
                return buf[:first[0]]
        if not self._prefix_stops:
            self.held = ""
            return buf
        keep = 0                                      # the longest end of buf that a stop string starts with
        buf_len = len(buf)
        for s, max_prefix, s0 in self._prefix_stops:
            if max_prefix <= keep:
                continue
            top = max_prefix if max_prefix < buf_len else buf_len
            if top - keep < 16:
                # Most served stop strings are short. Avoid a separate
                # search in that case, or when a previous stop already
                # accounts for almost the whole eligible tail.
                for k in range(top, keep, -1):
                    if buf[buf_len - k] == s0 and buf.endswith(s[:k]):
                        keep = k
                        break
            else:
                # A proper prefix suffix can only start with the stop's
                # first character. Skip impossible starts in the native
                # string search, testing the remaining starts longest first.
                end = buf_len - keep
                start = buf.find(s0, buf_len - top, end)
                while start != -1:
                    if s.startswith(buf[start:]):
                        keep = buf_len - start
                        break
                    start = buf.find(s0, start + 1, end)
        if keep:
            cut = buf_len - keep
            self.held = buf[cut:]
            return buf[:cut]
        self.held = ""
        return buf

    def flush(self) -> str:
        held, self.held = self.held, ""
        return held


class _LongStopMatcher(StopMatcher):
    """Incremental KMP for a single long delimiter with overlapping prefixes."""

    def __init__(self, stops: list[str]):
        self.stops = tuple(stops)
        self.hit = None
        self._long_stop_matched = 0
        self._long_stop_fail = None

    @property
    def held(self) -> str:
        return self.stops[0][:self._long_stop_matched] if self._long_stop_matched else ""

    def push(self, text: str) -> str:
        if self.hit is not None or not text:
            return ""
        stop = self.stops[0]
        # The pending text is exactly stop[:matched]. Do not reconstruct
        # or rescan it just because another fragment arrived.
        pending = matched = self._long_stop_matched
        size = len(stop)
        start = 0
        if not matched:
            # A large unsplit chunk can search for full matches in C. Once
            # ruled out, only its last size-1 characters may need holdback.
            if len(text) >= size:
                found = text.find(stop)
                if found >= 0:
                    self.hit = stop
                    return text[:found]
                start = len(text) - size + 1
            start = text.find(stop[0], start)
            if start < 0:
                return text
        # Pure continuation cannot require a failure link. Compare it in C,
        # and leave the bounded table unallocated until actual overlap.
        room = size - matched
        available = len(text) - start
        piece = text if not start and available <= room else text[start:start + room]
        if stop.startswith(piece, matched):
            finished = available >= room
            self._long_stop_matched = 0 if finished else matched + available
            if finished:
                self.hit = stop
            return text[:start] if start else ""
        fail = self._long_stop_fail
        end = len(text)
        for i in range(start, end):
            c = text[i]
            while matched and stop[matched] != c:
                if matched == 1:
                    matched = 0
                    break
                if fail is None:
                    self._long_stop_fail = fail = array("I", [0])
                if len(fail) < matched:
                    k = fail[-1]
                    for j in range(len(fail), matched):
                        key = stop[j]
                        while k and stop[k] != key:
                            k = fail[k - 1]
                        if stop[k] == key:
                            k += 1
                        fail.append(k)
                matched = fail[matched - 1]
            if stop[matched] == c:
                matched += 1
                if matched == size:
                    self.hit = stop
                    end = i + 1
                    break
        safe = pending + end - matched
        self._long_stop_matched = 0 if self.hit is not None else matched
        if safe <= pending:
            return stop[:safe] if safe else ""
        return (stop[:pending] + text[:safe - pending]
                if pending else text[:safe])

    def flush(self) -> str:
        held = self.held
        self._long_stop_matched = 0
        return held


# Windows names that open a device whatever their extension or folder (Microsoft, "Naming Files, Paths, and Namespaces")
_WIN_DEVICES = frozenset({"con", "prn", "aux", "nul", "conin$", "conout$", *(f"com{i}" for i in "123456789\u00b9\u00b2\u00b3"),
                          *(f"lpt{i}" for i in "123456789\u00b9\u00b2\u00b3")})
_SLOT_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_SLOT_BAD_CHARS_RE = re.compile(r'[/\\:*?"<>|]')
_SAVE_DIR_CTRL_RE = re.compile(r"[\x00-\x1f]")


def slot_filename_problem(name) -> str | None:
    """/slots/0 {"filename": NAME}: why NAME is not one plain file name inside the slot save path, on Linux and on
    Windows alike (None when it is).  No separator or drive (`D:x`), no stream (`a:b`), no device (`NUL.txt`), no
    trailing dot or space (Windows drops them), no control character, no leading dot (temporary files use it)."""
    if not isinstance(name, str) or not name:
        return "must be a non-empty string"
    if len(name.encode("utf-8", "surrogatepass")) > 200:
        return "is too long (at most 200 bytes)"
    if _SLOT_CTRL_RE.search(name) is not None:
        return "must not contain control characters"
    if _SLOT_BAD_CHARS_RE.search(name) is not None:
        return "must be a plain file name (no / \\ : * ? \" < > |)"
    if name.startswith("."):
        return "must not start with a dot"
    if name.endswith((".", " ")):
        return "must not end with a dot or a space"
    if name.split(".")[0].rstrip(" ").lower() in _WIN_DEVICES:
        return "names a Windows device"
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return "is not valid Unicode"
    return None


def slot_save_dir(value, base: str | None = None) -> str:
    """The slot save path as one absolute, normalized directory (relative to `base`, else the server's working
    directory), created private to this user when missing.  ValueError for anything else."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("slot_save_path must be a directory path (a string)")
    if _SAVE_DIR_CTRL_RE.search(value) is not None:
        raise ValueError("slot_save_path must not contain control characters")
    path = os.path.abspath(os.path.join(base, value) if base and not os.path.isabs(value) else value)
    os.makedirs(path, mode=0o700, exist_ok=True)
    if not os.path.isdir(path):
        raise ValueError(f"slot_save_path {path} is not a directory")
    return path


def closest_declared(name: str, declared: list[str]) -> str | None:
    """#5904 / #5933: the declared tool name an undeclared one comes closest to (`read_file` -> `read`), for the hint in
    strata_rejected_tool_calls; None when none is clearly close.  The one declared name the written one contains or is
    contained in (ignoring case and `_` / `-` / `.`), else the best difflib match at a ratio of 0.75 or more."""
    if not name or not declared:
        return None
    low_name = name.lower()
    n = _CLOSEST_NORM_RE.sub("", low_name)
    inside = []
    low_map: dict[str, str] = {}
    for d in declared:
        dl = d.lower()
        low_map.setdefault(dl, d)
        nd = _CLOSEST_NORM_RE.sub("", dl)
        if nd and (nd in n or n in nd):
            inside.append(d)
    if len(inside) == 1:
        return inside[0]
    best = difflib.get_close_matches(low_name, list(low_map), n=1, cutoff=0.75)
    return low_map[best[0]] if best else None


TOOL_RETRY_MIN_ROOM = 64     # (a): the retry runs only with this many output tokens left after its note


_MARKUP_OPENER = re.compile(r"<tool_call>|<function=")


def _line_start(s: str, i: int, prev: str = "") -> bool:
    # Only the indent and its preceding character matter. Do not copy the
    # entire reply prefix for each opener in a generated example or file.
    while i and s[i - 1] in " \t":
        i -= 1
    if i:
        return s[i - 1] == "\n"
    prior = prev.rstrip(" \t")
    return not prior or prior.endswith("\n")


def _last_opener(s: str, marker: str, end: int) -> int:
    i = s.rfind(marker, 0, end)
    while i >= 0 and not _line_start(s, i):
        i = s.rfind(marker, 0, i)
    return i


def dead_markup_tail(text: str) -> tuple[int, str] | None:
    """The tool-call markup a reply's text ends in: (where the run of blocks at the end starts, "cut_off" | "unreadable"),
    or None when the text does not end in one.  A block opens with `<tool_call>` (or a bare `<function=`) at a line
    start, outside a ``` fence; "cut_off": the last block has no closer (`</tool_call>`, or `</function>` for a bare one),
    "unreadable": it closed (the parser read it as no call).  Text after a block's closer means the reply went on: None."""
    s = text.rstrip()
    start, reason, end = None, None, len(s)
    # Keep each search cursor until that opener has been consumed. Blocks
    # may mix wrapped and bare calls; a bare opener inside an unclosed
    # wrapper still belongs to that wrapper.
    iw = _last_opener(s, CALL_START, end)
    ib = _last_opener(s, FUNC_START, end)
    close = s.find(CALL_END, iw) if iw >= 0 else -1
    while iw >= 0 or ib >= 0:
        bare = ib > iw and (iw < 0 or 0 <= close < ib)
        i = ib if bare else iw
        k = s.find(FUNC_END, i, end) if bare else close
        if k >= 0 and k + (len(FUNC_END) if bare else len(CALL_END)) < end:
            break                                       # the block closed and text follows it: not the reply's end
        if reason is None:
            reason = "unreadable" if k >= 0 or s.endswith(FUNC_END, i, end) else "cut_off"
        elif k < 0:
            break                                       # an unclosed block before the last one: the run starts after it
        start = end = i
        while end and s[end - 1].isspace():
            end -= 1
        if iw >= end:
            iw = _last_opener(s, CALL_START, end)
            close = s.find(CALL_END, iw, end) if iw >= 0 else -1
        if ib >= end:
            ib = _last_opener(s, FUNC_START, end)
    if start is None or s.count("```", 0, start) % 2:
        return None
    return start, reason


def markup_names(text: str) -> list[str]:
    """The names written in `<function=NAME>` or JSON `<tool_call>` openers of a piece of text."""
    out = [m.group(1).strip() for m in _FUNC_NAME_RE.finditer(text)]
    seen = set(out)
    for m in _JSON_CALL_NAME_RE.finditer(text):
        name = m.group(1).strip()
        if name and name not in seen:
            seen.add(name)
            out.append(name)
    return out


_TOOL_RETRY_EXAMPLES = {
    "json": f'{CALL_START}\n{{"name": "TOOL_NAME", "arguments": {{"PARAMETER_NAME": "value"}}}}\n{CALL_END}\n',
    "inkling": 'TOOL_NAME<|content_invoke_tool_json|>{"name": "TOOL_NAME", "args": {"PARAMETER_NAME": "value"}}<|end_message|>\n',
    "hy4": '<tool_calls:opensource><tool_call:opensource>TOOL_NAME<arg_key:opensource>PARAMETER_NAME</arg_key:opensource><arg_value:opensource>value</arg_value:opensource></tool_call:opensource></tool_calls:opensource>\n',
}
_TOOL_RETRY_XML_EXAMPLE = f"{CALL_START}\n{FUNC_START}TOOL_NAME>\n<parameter=PARAMETER_NAME>\nvalue\n</parameter>\n{FUNC_END}\n{CALL_END}\n"


def tool_retry_note(reason: str, names: list[str], declared: list[str], near: str | None, *, form: str = "xml") -> str:
    """(a): the user-turn note the one retry reads: why the call was not run, the declared tools, the hint."""
    if reason == "rejected":
        what = "it names " + ", ".join(f"`{x}`" for x in names) + ", which is not one of the tools you can call"
    elif reason == "cut_off":
        what = "it was cut off before its end"
    elif reason == "unreadable":
        what = "it is not in a form that can be read"
    else:
        what = "it could not be run"
    listed = ", ".join(declared[:40]) + (f" and {len(declared) - 40} more" if len(declared) > 40 else "")
    hint = f" Did you mean `{near}`?" if near else ""
    example = _TOOL_RETRY_EXAMPLES.get(form, _TOOL_RETRY_XML_EXAMPLE)
    return (f"[Strata server] Your last reply ended with a tool call that was not run: {what}.{hint} The tools you can "
            f"call are: {listed}. Write the call again in this form, with a tool from that list:\n"
            f"{example}"
            "or answer in plain text if no tool is needed.")


_CLOSER_OVERLAP = max(len(CALL_END), len(FUNC_END)) - 1
_MAX_HOLD_CHARS = 512 * 1024  # cap unclosed tool-call markup hold buffer


class ToolMarkupHold:
    """(a) The answer's text from a tool-call opener at a line start is held back until the reply goes on past the block
    (then it is sent as it is) or ends in it (then the server may write the reply's end again, once, in place of it).
    Unarmed it holds nothing; it always keeps the text it sent, for strata_unread_tool_markup."""

    def __init__(self, armed: bool):
        self.armed = armed
        self.held: list[Event] = []
        self._nheld = 0
        self._near = ""
        self.closed = False                             # a closer (`</tool_call>` / `</function>`) is in the held text
        self.sent = io.StringIO()                       # do not retain each individual sent fragment
        self.prev = ""                                  # last character other than space/tab (across deltas)
        self.fences = 0                                 # non-overlapping ``` marks sent so far
        self._ticks = ""                                # 0..2 trailing unconsumed backticks
        self.calls = False                              # a tool call came out: the reply does not end in dead markup
        self.started: set = set()                       # the ids of calls announced (tool_start) ...
        self.finished: set = set()                      # ... and of those whose final tool_call came

    def _send(self, ev: Event) -> Event:
        if ev.text:
            self.sent.write(ev.text)
            significant = ev.text.rstrip(" \t")
            if significant:
                self.prev = significant[-1]
            if "`" in ev.text:
                chunk = self._ticks + ev.text if self._ticks else ev.text
                self.fences += chunk.count("```")
                self._ticks = ("`" * ((len(chunk) - len(chunk.rstrip("`"))) % 3)
                               if chunk.endswith("`") else "")
            else:
                self._ticks = ""
        return ev

    def _opener(self, text: str) -> int:
        # Preserve a fence split across deltas and never re-count a prefix
        # from zero for each literal example inside a long fenced code block.
        fenced = self._ticks + text if self._ticks else text
        prefix = len(self._ticks)
        counted, fences = 0, self.fences
        for m in _MARKUP_OPENER.finditer(text):
            pos = m.start()
            if _line_start(text, pos, self.prev):
                end = prefix + pos
                fences += fenced.count("```", counted, end)
                if fences % 2 == 0:
                    return pos
                counted = end                         # a '<' separates tick runs here
        return -1

    def push(self, evs: list) -> list:
        out = []
        for ev in evs:
            kind = ev.kind
            if kind != "content":
                if kind == "tool_start":
                    self.calls = True
                    self.started.add(ev.call.id)
                elif kind == "tool_call":
                    self.calls = True
                    self.finished.add(ev.call.id)
                if self.held:
                    out += self.release()
                out.append(ev)
                continue
            text = ev.text or ""
            if not self.held:
                p = self._opener(text) if self.armed and "<" in text else -1
                if p < 0:
                    out.append(self._send(ev))
                    continue
                if p:
                    out.append(self._send(Event("content", text[:p])))
                text = text[p:]
                ev = Event("content", text)
            self.held.append(ev)
            # Events already own the text. A bounded overlap suffices until
            # a closer actually needs the complete body for disambiguation.
            self._nheld += len(text)
            if not self.closed:
                near = self._near + text
                self.closed = CALL_END in near or FUNC_END in near
                self._near = near[-_CLOSER_OVERLAP:]
            if self._nheld > _MAX_HOLD_CHARS:
                out += self.release()
            elif self.closed and text.strip() and dead_markup_tail(self.text) is None:
                out += self.release()                   # text after the block: the reply goes on
        return out

    @property
    def text(self) -> str:
        return "".join(ev.text or "" for ev in self.held)

    def _take_held(self) -> list:
        events, self.held = self.held, []
        self._nheld, self._near, self.closed = 0, "", False
        return events

    _EMPTY_ENVELOPES = re.compile(r"\s*(?:<tool_call>\s*</tool_call>\s*)+")

    def release(self) -> list:
        held = self._take_held()
        if self.calls and held and self._EMPTY_ENVELOPES.fullmatch("".join(ev.text or "" for ev in held)):
            return []
        return [self._send(ev) for ev in held]

    def drop(self) -> str:
        return "".join(ev.text or "" for ev in self._take_held())

    def reply_text(self) -> str:
        return self.sent.getvalue()


def prompt_tokens_seen(prompt_tokens: int, last: dict) -> int:
    """#471: the prompt tokens a request got through - all of them, unless the engine's DONE line says a cancel stopped
    its prompt read part-way (then the reused ones plus those read).  /metrics' history and totals count these, so a
    cancelled read is neither recorded as the whole prompt nor given a rate from tokens it never read.  An engine
    before 0.1.36 does not say (no `prompt_read`): the whole prompt, as before."""
    read = last.get("prompt_read")
    if read is None or last.get("finish") != "cancel":
        return prompt_tokens
    return min(prompt_tokens, _count(last.get("reused")) + _count(read))


def _finite_nonneg(value) -> float | None:
    t = type(value)
    if t is int:
        if value < 0:
            return None
        try:
            return float(value)
        except OverflowError:
            return None
    if t is float:
        return value if math.isfinite(value) and value >= 0.0 else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        f = float(value)
    except OverflowError:
        return None
    return f if math.isfinite(f) and f >= 0 else None


def _finite_pos(value) -> float | None:
    return _finite_nonneg(value) or None


def _usage_count(value, fallback=0):
    """Engine counters are nonnegative whole numbers, never flags."""
    if type(value) is int and 0 <= value < (1 << 63):
        return value
    if isinstance(value, float) and value.is_integer() and 0 <= value < (1 << 63):
        return int(value)
    return fallback


def usage_counts(done, prompt_tokens):
    """Shared chat/Responses token totals and subset bounds at the wire."""
    prompt = _usage_count(done.get("prompt_tokens"), _usage_count(prompt_tokens))
    generated = _usage_count(done.get("completion_tokens"))
    cached = min(prompt, _usage_count(done.get("reused")))
    reasoning = min(generated, _usage_count(done.get("reasoning_tokens")))
    return prompt, generated, cached, reasoning


def _count(value) -> int:
    return int(_finite_nonneg(value) or 0)


_REQUIRED_WORK = ("decode_ms", "generated")
_REQUIRED_WORK_SET = frozenset(_REQUIRED_WORK)
_OPTIONAL_WORK = ("drafts_offered", "drafts_accepted", "hits", "lookups", "offloaded",
                  "ram_blobs", "file_blobs", "file_mb", "experts_streamed")
_WORK_KEYS = _REQUIRED_WORK + _OPTIONAL_WORK
_REQUEST_STATS_KEYS = _WORK_KEYS + ("prompt_ms", "think_tokens", "answer_tokens", "think_ms", "answer_ms")


def _accumulate(out: dict, leg: dict, keys: tuple[str, ...]) -> None:
    """Sum engine work without silently presenting a partial duration or token count as a complete one."""
    for key in keys:
        value = leg.get(key)
        if value is None and key not in _REQUIRED_WORK_SET:
            continue                                # older engines can omit optional counters entirely
        previous = out.get(key, 0)
        if _finite_nonneg(previous) is None or _finite_nonneg(value) is None:
            out[key] = None
            continue
        total = previous + value
        out[key] = total if _finite_nonneg(total) is not None else None


def carry_leg(carry: dict, leg: dict) -> None:
    """#1869: retain each completed native leg before another admission or solo DONE replaces it."""
    _accumulate(carry, leg, _WORK_KEYS)
    carry.setdefault("prompt_ms", _finite_nonneg(leg.get("prompt_ms")) or 0.0)
    for key in ("prompt_read", "chunk", "reused"):
        if leg.get(key) is not None:
            carry.setdefault(key, _count(leg[key]))


def add_carry(carry: dict, last: dict) -> dict:
    """BDONE already includes its admission. Add each leg once; keep the original prompt and final finish reason."""
    work = dict(carry)
    _accumulate(work, last, _WORK_KEYS)
    work["prompt_ms"] = max(_finite_nonneg(last.get("prompt_ms")) or 0.0, work.get("prompt_ms") or 0.0)
    return {**last, **work}


def answer_speed(last: dict, generated: int, wall_s: float | None = None) -> float | None:
    """The one definition of "answer speed": every token the model produced (thinking and answer, the tokens it kept - not
    the MTP drafts it threw away) over the decode time, first generated token to last.  The engine's DONE line holds both
    numbers; /metrics (`decode_tok_s`), the timings (`predicted_per_second`), the Terminal monitor and the app all use them.
    Only an engine that sent no DONE falls back to the server's own clock from the first token, and a clock younger than
    RATE_MIN_SPAN_S says nothing (it printed 1000000 tok/s for a one-token reply).  Prompt reading is never in it."""
    if "generated" in last or "decode_ms" in last:
        return _tok_s(last.get("generated"), last.get("decode_ms"), min_tokens=2)
    generated_f = _finite_pos(generated)
    wall_f = _finite_pos(wall_s)
    if generated_f is not None and generated_f >= 2 and wall_f is not None and wall_f >= RATE_MIN_SPAN_S:
        return _finite_nonneg(round(generated_f / wall_f, 1))
    return None


def _tok_s(tokens: int | None, ms: float | None, min_tokens: int = 1) -> float | None:
    tokens_f = _finite_nonneg(tokens)
    ms_f = _finite_pos(ms)
    if tokens_f is None or ms_f is None or tokens_f < min_tokens:
        return None
    span = ms_f / 1000.0
    return _finite_nonneg(round(tokens_f / span, 1)) if span else None


# ---------------------------------------------------------------------------
# Opt-in Thinking Budget Controller v2 wiring (STRATA_THINKING_BUDGET_V2=0 default OFF)
# ---------------------------------------------------------------------------

THINKING_BUDGET_V2_ENV = "STRATA_THINKING_BUDGET_V2"
_BUDGET_V2_TRUTHY = frozenset({"1", "true", "yes", "on"})
_BUDGET_V2_FALSY = frozenset({"0", "false", "no", "off", ""})


def _parse_budget_v2_flag(value) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in _BUDGET_V2_TRUTHY:
            return True
        if norm in _BUDGET_V2_FALSY:
            return False
        return None
    if isinstance(value, Mapping):
        if "enabled" in value:
            parsed = _parse_budget_v2_flag(value["enabled"])
            return True if parsed is None else parsed
        return True
    return None


AGENT_HARNESS_ENV = "STRATA_AGENT_HARNESS"
EG_STCS_ENV = "STRATA_EG_STCS"


def agent_harness_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True only when explicitly opted in via `STRATA_AGENT_HARNESS=1` (zero import cost when OFF)."""
    source_env = os.environ if env is None else env
    return bool(_parse_budget_v2_flag(source_env.get(AGENT_HARNESS_ENV)))


def load_agent_harness_module(env: Mapping[str, str] | None = None):
    """Lazily import `terminal.serve.agent_harness` only when `STRATA_AGENT_HARNESS=1`."""
    if not agent_harness_enabled(env):
        return None
    from . import agent_harness
    return agent_harness


def entropy_spec_coscheduler_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True only when explicitly opted in via `STRATA_EG_STCS=1` (zero import cost when OFF)."""
    source_env = os.environ if env is None else env
    return bool(_parse_budget_v2_flag(source_env.get(EG_STCS_ENV)))


def load_entropy_spec_coscheduler_module(env: Mapping[str, str] | None = None):
    """Lazily import `terminal.serve.entropy_spec_coscheduler` only when `STRATA_EG_STCS=1`."""
    if not entropy_spec_coscheduler_enabled(env):
        return None
    from . import entropy_spec_coscheduler
    return entropy_spec_coscheduler


def thinking_budget_v2_enabled(
    req: Mapping | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return True only when explicitly opted in via `req["thinking_budget_v2"]` or `STRATA_THINKING_BUDGET_V2=1`.
    Defaults to OFF (False) with zero imports or allocations."""
    if isinstance(req, Mapping):
        raw_v2 = req.get("thinking_budget_v2")
        if raw_v2 is not None:
            req_flag = _parse_budget_v2_flag(raw_v2)
            if req_flag is not None:
                return req_flag
    source_env = os.environ if env is None else env
    env_flag = _parse_budget_v2_flag(source_env.get(THINKING_BUDGET_V2_ENV))
    return bool(env_flag)


def _extract_preserve_thinking(req: Mapping | None) -> bool:
    """Read `preserve_thinking` without mutating `req`; defaults to True to uphold the Qwen4/Strata invariant."""
    if not isinstance(req, Mapping):
        return True
    pt = req.get("preserve_thinking")
    if isinstance(pt, bool):
        return pt
    kwargs = req.get("chat_template_kwargs")
    if isinstance(kwargs, Mapping):
        kpt = kwargs.get("preserve_thinking")
        if isinstance(kpt, bool):
            return kpt
    return True


def _extract_reasoning_effort(req: Mapping | None) -> str | None:
    """Read `reasoning_effort` lock value without mutating `req`."""
    if not isinstance(req, Mapping):
        return None
    effort = req.get("reasoning_effort")
    if not effort:
        reasoning = req.get("reasoning")
        if isinstance(reasoning, Mapping):
            effort = reasoning.get("effort")
    if not effort:
        kwargs = req.get("chat_template_kwargs")
        if isinstance(kwargs, Mapping):
            effort = kwargs.get("reasoning_effort")
    if isinstance(effort, str):
        norm = effort.strip().lower()
        return norm or None
    return None


def _extract_request_prompt(req: Mapping | None, cfg: Mapping) -> str:
    if isinstance(cfg.get("prompt"), str):
        return cfg["prompt"]
    if not isinstance(req, Mapping):
        return ""
    if isinstance(req.get("prompt"), str):
        return req["prompt"]
    messages = req.get("messages")
    if isinstance(messages, Sequence) and not isinstance(messages, (str, bytes)):
        for msg in reversed(messages):
            if not isinstance(msg, Mapping) or msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
                parts = [
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, Mapping) and part.get("type") == "text"
                ]
                if parts:
                    return "\n".join(p for p in parts if p)
    return ""


def _infer_is_agent_turn(req: Mapping | None) -> bool:
    if not isinstance(req, Mapping):
        return False
    messages = req.get("messages")
    if isinstance(messages, Sequence) and not isinstance(messages, (str, bytes)):
        if any(isinstance(m, Mapping) and m.get("role") == "tool" for m in messages):
            return True
    return False


def create_thinking_budget_v2_controller(
    req: Mapping | None,
    env: Mapping[str, str] | None = None,
    *,
    skill_memory=None,
):
    """Zero-overhead opt-in factory for `ThinkingBudgetControllerV2`.

    Returns `None` immediately when disabled (default OFF unless `STRATA_THINKING_BUDGET_V2=1`
    or `req.get("thinking_budget_v2")` opts in). Never mutates `req`, preserving `preserve_thinking=true`
    and `reasoning_effort` lock invariants.
    """
    if not thinking_budget_v2_enabled(req, env=env):
        return None

    from serve.thinking_budget_v2 import (
        DEFAULT_CLOSE_SEQUENCE,
        DEFAULT_MIN_THINK_MAX_TOKENS,
        ThinkingBudgetControllerV2,
        ThinkingRegime,
    )

    cfg = (
        req["thinking_budget_v2"]
        if isinstance(req, Mapping) and isinstance(req.get("thinking_budget_v2"), Mapping)
        else {}
    )

    min_think_raw = cfg.get("min_think_max_tokens", DEFAULT_MIN_THINK_MAX_TOKENS)
    min_think_max_tokens = (
        int(min_think_raw)
        if isinstance(min_think_raw, int) and not isinstance(min_think_raw, bool)
        else DEFAULT_MIN_THINK_MAX_TOKENS
    )
    close_seq = str(cfg.get("close_sequence", DEFAULT_CLOSE_SEQUENCE))

    controller = ThinkingBudgetControllerV2(
        min_think_max_tokens=min_think_max_tokens,
        skill_memory=skill_memory,
        close_sequence=close_seq,
    )

    regime_raw = cfg.get("regime_override", cfg.get("regime"))
    regime_override = None
    if isinstance(regime_raw, ThinkingRegime):
        regime_override = regime_raw
    elif isinstance(regime_raw, str) and regime_raw.strip():
        regime_override = ThinkingRegime(regime_raw.strip().upper())

    req_max = cfg.get("requested_max_tokens")
    if req_max is None and isinstance(req, Mapping):
        req_max = req.get("max_completion_tokens")
        if req_max is None:
            req_max = req.get("max_tokens")
    requested_max_tokens = (
        int(req_max) if isinstance(req_max, int) and not isinstance(req_max, bool) and req_max > 0 else None
    )

    is_agent_turn = (
        bool(cfg["is_agent_turn"]) if "is_agent_turn" in cfg else _infer_is_agent_turn(req)
    )
    last_tool_exit_code = cfg.get("last_tool_exit_code")
    if isinstance(last_tool_exit_code, bool) or not isinstance(last_tool_exit_code, int):
        last_tool_exit_code = None
    last_tool_name = cfg.get("last_tool_name") if isinstance(cfg.get("last_tool_name"), str) else None
    retry_count = int(cfg.get("retry_count", 0)) if isinstance(cfg.get("retry_count", 0), int) and not isinstance(cfg.get("retry_count", 0), bool) else 0
    context_tokens = int(cfg.get("context_tokens", 0)) if isinstance(cfg.get("context_tokens", 0), int) and not isinstance(cfg.get("context_tokens", 0), bool) else 0
    enable_trs = bool(cfg.get("enable_trs", True))

    controller.prepare_turn(
        prompt=_extract_request_prompt(req, cfg),
        is_agent_turn=is_agent_turn,
        last_tool_exit_code=last_tool_exit_code,
        last_tool_name=last_tool_name,
        retry_count=retry_count,
        context_tokens=context_tokens,
        requested_max_tokens=requested_max_tokens,
        regime_override=regime_override,
        enable_trs=enable_trs,
    )

    # Record immutable invariant snapshots on the controller without touching `req`
    controller.preserve_thinking = _extract_preserve_thinking(req)
    controller.locked_reasoning_effort = _extract_reasoning_effort(req)
    return controller


def thinking_budget_v2_summary(
    budget_v2,
    *,
    last_decision=None,
    preserve_thinking: bool | None = None,
    reasoning_effort: str | None = None,
) -> dict | None:
    """Build compact JSON-serializable DECS/EAT/TRS summary metadata, or None when OFF."""
    if budget_v2 is None:
        return None
    if isinstance(budget_v2, Mapping):
        return dict(budget_v2)
    if hasattr(budget_v2, "budget_v2_summary") and callable(budget_v2.budget_v2_summary):
        return budget_v2.budget_v2_summary()

    plan = getattr(budget_v2, "current_plan", None)
    dec = last_decision if last_decision is not None else getattr(budget_v2, "last_decision", None)
    decs_state = getattr(getattr(budget_v2, "_decs", None), "state", None)
    eat_state = getattr(getattr(budget_v2, "_eat", None), "state", None)

    trs_skills = [
        {
            "skill_id": rs.skill.skill_id,
            "title": rs.skill.title,
            "score": rs.score,
        }
        for rs in (plan.retrieved_skills if plan is not None else ())
    ]
    return {
        "enabled": True,
        "regime": plan.regime.value if plan is not None else None,
        "base_soft_close_tokens": plan.base_soft_close_tokens if plan is not None else None,
        "effective_soft_close_tokens": plan.effective_soft_close_tokens if plan is not None else None,
        "max_tokens": plan.max_tokens if plan is not None else None,
        "min_think_max_tokens": plan.min_think_max_tokens if plan is not None else None,
        "preserve_thinking": (
            preserve_thinking
            if preserve_thinking is not None
            else bool(getattr(budget_v2, "preserve_thinking", True))
        ),
        "reasoning_effort": (
            reasoning_effort
            if reasoning_effort is not None
            else getattr(budget_v2, "locked_reasoning_effort", None)
        ),
        "nrp_reached": (
            bool(dec.nrp_reached)
            if dec is not None
            else bool(decs_state.nrp_reached) if decs_state is not None else False
        ),
        "post_nrp_redundant_markers": (
            int(dec.post_nrp_redundant_markers)
            if dec is not None
            else int(decs_state.post_nrp_redundant_markers) if decs_state is not None else 0
        ),
        "eat_converged": (
            bool(dec.eat_converged)
            if dec is not None
            else bool(eat_state.converged) if eat_state is not None else False
        ),
        "eat_entropy_ema": (
            dec.eat_entropy_ema
            if dec is not None
            else (eat_state.ema_mean if eat_state is not None else None)
        ),
        "eat_variance_ema": (
            dec.eat_variance_ema
            if dec is not None
            else (eat_state.plateau_var if eat_state is not None and eat_state.steps > 0 else None)
        ),
        "early_stopped": bool(dec.should_close) if dec is not None else False,
        "stop_reason": dec.reason if (dec is not None and dec.should_close) else None,
        "close_sequence": dec.close_sequence if (dec is not None and dec.should_close) else "",
        "trs_skills_used": trs_skills,
        "trs_skill_count": len(trs_skills),
        "trs_injection_active": bool(plan is not None and plan.skill_injection_prompt),
    }


class ThinkSplit:
    """Streaming helper separating `<think>...</think>` reasoning from visible answer text,
    with optional zero-overhead `ThinkingBudgetControllerV2` integration.

    When `budget_v2` is None (default OFF), behaves as a pure `<think>`/`</think>` splitter
    with zero controller overhead and never emits an early-stop signal.
    """

    def __init__(
        self,
        *,
        in_think: bool = False,
        open_tag: str = "<think>",
        close_tag: str = "</think>",
        budget_v2=None,
        req: Mapping | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        if budget_v2 is None and req is not None:
            budget_v2 = create_thinking_budget_v2_controller(req, env=env)
        self.in_think = in_think
        self.open_tag = open_tag
        self.close_tag = close_tag
        self.budget_v2 = budget_v2
        self.think_parts: list[str] = []
        self.answer_parts: list[str] = []
        self.think_tokens: int = 0
        self.answer_tokens: int = 0
        self.last_decision = None
        self.early_stopped: bool = False
        self.close_sequence: str = ""
        self.stop_reason: str | None = None
        self.preserve_thinking: bool = (
            _extract_preserve_thinking(req)
            if req is not None
            else bool(getattr(budget_v2, "preserve_thinking", True))
        )
        self.locked_reasoning_effort: str | None = (
            _extract_reasoning_effort(req)
            if req is not None
            else getattr(budget_v2, "locked_reasoning_effort", None)
        )

    def check_invariants(self, req: Mapping | None = None) -> tuple[bool, str]:
        """Verify `preserve_thinking=true` and `reasoning_effort` lock invariants have not drifted."""
        if req is not None:
            if self.preserve_thinking and not _extract_preserve_thinking(req):
                return False, "preserve_thinking_violation"
            new_effort = _extract_reasoning_effort(req)
            if self.locked_reasoning_effort is not None and new_effort is not None and new_effort != self.locked_reasoning_effort:
                return False, f"reasoning_effort_locked:{self.locked_reasoning_effort}!={new_effort}"
        return True, "ok"

    def push(
        self,
        text: str,
        *,
        tokens: int | None = None,
        entropy: float | None = None,
        logprobs: Sequence[float] | None = None,
        confidence: float | None = None,
        inside_tool_call: bool = False,
    ) -> dict:
        """Split one streamed chunk into thinking vs answer text and optionally step `budget_v2`."""
        rest = text or ""
        if not rest:
            think_delta = ""
            answer_delta = ""
        elif self.in_think and self.close_tag not in rest:
            think_delta = rest
            answer_delta = ""
        elif not self.in_think and self.open_tag not in rest:
            think_delta = ""
            answer_delta = rest
        else:
            think_chunks: list[str] = []
            answer_chunks: list[str] = []
            open_tag, close_tag = self.open_tag, self.close_tag
            open_len, close_len = len(open_tag), len(close_tag)
            while rest:
                if self.in_think:
                    idx = rest.find(close_tag)
                    if idx < 0:
                        think_chunks.append(rest)
                        rest = ""
                    else:
                        if idx > 0:
                            think_chunks.append(rest[:idx])
                        self.in_think = False
                        rest = rest[idx + close_len:]
                else:
                    idx = rest.find(open_tag)
                    if idx < 0:
                        answer_chunks.append(rest)
                        rest = ""
                    else:
                        if idx > 0:
                            answer_chunks.append(rest[:idx])
                        self.in_think = True
                        rest = rest[idx + open_len:]
            think_delta = "".join(think_chunks)
            answer_delta = "".join(answer_chunks)
        if think_delta:
            self.think_parts.append(think_delta)
        if answer_delta:
            self.answer_parts.append(answer_delta)

        if tokens is not None:
            if type(tokens) is int:
                tok_n = tokens if tokens > 0 else 0
            elif isinstance(tokens, bool):
                tok_n = 0
            else:
                try:
                    tok_n = max(0, int(tokens)) if not (isinstance(tokens, float) and not math.isfinite(tokens)) else 0
                except (TypeError, ValueError, OverflowError):
                    tok_n = 0
            if think_delta and answer_delta:
                t_len, a_len = len(think_delta), len(answer_delta)
                t_share = int(round(tok_n * (t_len / (t_len + a_len))))
                self.think_tokens += t_share
                self.answer_tokens += max(0, tok_n - t_share)
            elif think_delta or self.in_think:
                self.think_tokens += tok_n
            else:
                self.answer_tokens += tok_n
        else:
            if think_delta:
                self.think_tokens += max(1, len(think_delta.split()))
            if answer_delta:
                self.answer_tokens += max(1, len(answer_delta.split()))

        if self.budget_v2 is None:
            return {
                "think": think_delta,
                "answer": answer_delta,
                "should_close": False,
                "close_sequence": "",
                "reason": None,
                "decision": None,
            }

        dec = None
        if think_delta and not self.early_stopped:
            dec = self.budget_v2.step(
                chunk_text=think_delta,
                think_tokens_used=self.think_tokens,
                entropy=entropy,
                logprobs=logprobs,
                confidence=confidence,
                inside_tool_call=inside_tool_call,
            )
            self.last_decision = dec
            if dec.should_close:
                self.early_stopped = True
                self.close_sequence = dec.close_sequence
                self.stop_reason = dec.reason

        return {
            "think": think_delta,
            "answer": answer_delta,
            "should_close": bool(dec is not None and dec.should_close),
            "close_sequence": dec.close_sequence if (dec is not None and dec.should_close) else "",
            "reason": dec.reason if dec is not None else None,
            "decision": dec,
        }

    def think_text(self) -> str:
        return "".join(self.think_parts)

    def answer_text(self) -> str:
        return "".join(self.answer_parts)

    def budget_v2_summary(self) -> dict | None:
        if self.budget_v2 is None:
            return None
        return thinking_budget_v2_summary(
            self.budget_v2,
            last_decision=self.last_decision,
            preserve_thinking=self.preserve_thinking,
            reasoning_effort=self.locked_reasoning_effort,
        )


class _StreamSpan:
    """Arrival rate between the first and last observed token groups."""

    def __init__(self):
        self.first = self.last = None
        self.initial = self.count = 0

    def add(self, n):
        self.last = time.perf_counter()
        if self.first is None:
            self.first, self.initial = self.last, n
        self.count += n

    def rate(self):
        # The first group has no preceding interval. Never extrapolate a
        # buffered burst into a sustained rate.
        if self.first is None or self.last - self.first < RATE_MIN_SPAN_S:
            return None
        return round((self.count - self.initial) / (self.last - self.first), 1)


class StreamTimings:
    """Track visible output at the parser boundary, without retaining or re-tokenizing the reply.

    Only native tokens feed this counter: EOS, forced separators and retries'
    injected text are not answer tokens. A split UTF-8 character or a held stop
    prefix counts when released, not each time the parser is polled.
    """

    def __init__(self, started):
        self.started = started
        self.answer, self.think = _StreamSpan(), _StreamSpan()
        self.pending = 0

    def token(self, events, piece, parser):
        self.pending += 1
        if events:
            self.release(events)
        elif piece and (parser.state != "content" or getattr(parser, "lead", False)):
            self.pending = 0  # hidden control bytes or newlines immediately after </think>

    def release(self, events):
        if not self.pending:
            return
        # One token can end reasoning and begin a reply; count it once,
        # on the visible side of the boundary.
        span = None
        for ev in events:
            if ev.kind == "content" and ev.text:
                span = self.answer
                break
            if ev.kind == "reasoning" and ev.text:
                span = self.think
        if span is not None:
            span.add(self.pending)
        self.pending = 0

    def fields(self, last):
        # Keep native decode/per-token clocks intact. The channel rates are
        # observed delivery, TTFA includes the queue, and effective answer
        # speed uses *all* native decode time including the hidden work.
        decode = _finite_pos(last.get("decode_ms"))
        return {"ttfa_ms": None if self.answer.first is None else round((self.answer.first - self.started) * 1000, 1),
                "answer_tok_s": self.answer.rate(), "think_tok_s": self.think.rate(),
                "effective_answer_tok_s": _tok_s(self.answer.count, decode, min_tokens=0)}


def think_split_metrics(
    last: dict,
    generated: int = 0,
    wall_s: float | None = None,
    *,
    budget_v2=None,
) -> dict:
    """Separate raw decode speed from thinking vs. visible-answer speed and time-to-first-answer-token (`ttfa_ms`).
    Backward-compatible with legacy DONE dicts that omit split keys (treated as pure answer without `<think>`)."""
    last = last or {}
    produced, decode_ms, prompt_ms = last.get("generated"), last.get("decode_ms"), last.get("prompt_ms")
    think_tokens, answer_tokens = last.get("think_tokens"), last.get("answer_tokens")
    think_ms, answer_ms = last.get("think_ms"), last.get("answer_ms")
    has_split = any(v is not None for v in (think_tokens, answer_tokens, think_ms, answer_ms))

    produced_f = _finite_nonneg(produced)
    if produced_f is not None:
        total_tokens = int(produced_f)
    elif think_tokens is not None or answer_tokens is not None:
        total_tokens = max(0, int(_finite_nonneg(think_tokens) or 0)) + max(0, int(_finite_nonneg(answer_tokens) or 0))
    else:
        total_tokens = int(_finite_nonneg(generated) or 0)

    decode_ms_f = _finite_nonneg(decode_ms)
    think_ms_f = _finite_nonneg(think_ms)
    answer_ms_f = _finite_nonneg(answer_ms)
    if decode_ms_f is not None:
        total_decode_ms = decode_ms_f
    elif think_ms_f is not None or answer_ms_f is not None:
        total_decode_ms = (think_ms_f or 0.0) + (answer_ms_f or 0.0)
    else:
        total_decode_ms = None

    if has_split:
        if think_tokens is None and answer_tokens is not None:
            think_tokens = max(0, total_tokens - int(_finite_nonneg(answer_tokens) or 0))
        if answer_tokens is None and think_tokens is not None:
            answer_tokens = max(0, total_tokens - int(_finite_nonneg(think_tokens) or 0))
        if think_ms_f is None and answer_ms_f is not None and total_decode_ms is not None:
            think_ms = max(0.0, total_decode_ms - answer_ms_f)
            think_ms_f = think_ms
        if answer_ms_f is None and think_ms_f is not None and total_decode_ms is not None:
            answer_ms = max(0.0, total_decode_ms - think_ms_f)
            answer_ms_f = answer_ms
    else:
        think_tokens, think_ms = 0, 0.0
        answer_tokens, answer_ms = total_tokens, total_decode_ms
        if "generated" in last and produced_f is None:
            answer_tokens = None                    # API output count is not the missing native count

    decode_tok_s = answer_speed(last, total_tokens, wall_s)
    if decode_tok_s is None and "generated" not in last and total_decode_ms is not None:
        decode_tok_s = _tok_s(total_tokens, total_decode_ms, min_tokens=2)

    min_answer = 1 if has_split else 2
    think_tok_s = _tok_s(think_tokens, think_ms, min_tokens=1)
    answer_tok_s = _tok_s(answer_tokens, answer_ms, min_tokens=min_answer)
    wall_s_f = _finite_pos(wall_s)
    if answer_tok_s is None and not has_split and total_decode_ms is None and (answer_tokens or 0) >= min_answer and wall_s_f is not None and wall_s_f >= RATE_MIN_SPAN_S:
        answer_tok_s = round(answer_tokens / wall_s_f, 1)

    if answer_tokens is not None and answer_tokens >= 0 and total_decode_ms is not None and total_decode_ms > 0:
        if answer_tokens == 0:
            effective_answer_tok_s = 0.0
        elif answer_tokens < min_answer:
            effective_answer_tok_s = None
        else:
            effective_answer_tok_s = _tok_s(answer_tokens, total_decode_ms, min_tokens=min_answer)
    elif answer_tokens is not None and answer_tokens >= min_answer and total_decode_ms is None and wall_s_f is not None and wall_s_f >= RATE_MIN_SPAN_S:
        effective_answer_tok_s = round(answer_tokens / wall_s_f, 1)
    else:
        effective_answer_tok_s = None

    explicit_ttfa = _finite_nonneg(last.get("ttfa_ms"))
    prompt_ms_f = _finite_nonneg(prompt_ms)
    think_ms_cur = _finite_nonneg(think_ms)
    if answer_tokens == 0:
        ttfa_ms = None
    elif explicit_ttfa is not None:
        ttfa_ms = round(explicit_ttfa, 1)
    elif answer_tokens is not None and answer_tokens > 0:
        if prompt_ms_f is not None:
            ttfa_ms = round(prompt_ms_f + (think_ms_cur or 0.0), 1)
        elif has_split and think_ms_cur is not None:
            ttfa_ms = round(think_ms_cur, 1)
        else:
            ttfa_ms = None
    else:
        ttfa_ms = None

    out = {"decode_tok_s": decode_tok_s, "think_tok_s": think_tok_s, "answer_tok_s": answer_tok_s,
           "effective_answer_tok_s": effective_answer_tok_s, "ttfa_ms": ttfa_ms}
    if budget_v2 is not None:
        summary = thinking_budget_v2_summary(budget_v2)
        if summary is not None:
            out["thinking_budget_v2"] = summary
    return out


def request_timings(
    prompt_tokens: int,
    generated: int,
    last: dict,
    *,
    budget_v2=None,
) -> dict | None:
    """One request's `timings` in llama.cpp's names (what its clients show as speed), from the engine's own clock
    (StrataEngine.last): prompt_n is what was read, cache_n what the conversation cache already held.  None when the
    engine keeps no clock (MockEngine)."""
    if last.get("prompt_ms") is None:
        return None
    cache_n = min(prompt_tokens, _count(last.get("reused")))
    if _finite_nonneg(last.get("prompt_read")) is not None and last.get("finish") != "cancel":
        # #1870: the engine says how many prompt tokens it read: the slot's own session may have held the rest
        # (not the conversation cache), so the rate is not made of tokens it never read
        cache_n = max(cache_n, max(0, prompt_tokens - int(last["prompt_read"])))
    prompt_ms_f = _finite_nonneg(last.get("prompt_ms"))
    if prompt_ms_f is None:
        return None
    prompt_n, prompt_ms, decode_ms = max(0, prompt_tokens - cache_n), prompt_ms_f, _finite_nonneg(last.get("decode_ms"))
    decoded = _finite_pos(last.get("generated"))  # explicit zero and missing native work are not the API's output count
    offered, accepted = _finite_nonneg(last.get("drafts_offered")), _finite_nonneg(last.get("drafts_accepted"))
    return {"cache_n": cache_n, "prompt_n": prompt_n, "prompt_ms": round(prompt_ms, 1),
            "prompt_per_token_ms": round(prompt_ms / prompt_n, 3) if prompt_n else None,
            "prompt_per_second": _tok_s(prompt_n, prompt_ms),
            "predicted_n": generated, "predicted_ms": round(decode_ms, 1) if decode_ms is not None else None,
            "predicted_per_token_ms": round(decode_ms / decoded, 3) if decoded is not None and decode_ms is not None else None,
            "predicted_per_second": _tok_s(decoded, decode_ms, min_tokens=2),
            **think_split_metrics(last, generated, budget_v2=budget_v2),
            # the speculative drafts, as llama.cpp names them (from PR #83, @mikicvi): only when the engine reported them
            **({"wrapup_ms": round(float(last["wrapup_ms"]), 1)} if _finite_nonneg(last.get("wrapup_ms")) is not None else {}),
            **({"draft_n": int(offered), "draft_n_accepted": int(accepted)}
               if offered is not None and accepted is not None and accepted <= offered else {})}


def request_stats(segments: list[dict]) -> dict:
    """Keep input/cache accounting at the original API boundary and total native work across continuations."""
    if not segments:
        return {}
    result = dict(segments[-1])
    for key in ("reused", "prompt_read", "chunk"):
        if key in segments[0]:
            result[key] = segments[0][key]
        else:
            result.pop(key, None)
    work = {}
    wrapup_ms = 0.0
    has_wrapup = False
    for segment in segments:
        is_later = segment.get("pass_n", 1) > 1
        if is_later:
            pms = _finite_nonneg(segment.get("prompt_ms"))
            if pms is not None:
                wrapup_ms += pms
                has_wrapup = True
            seg_keys = tuple(k for k in _REQUEST_STATS_KEYS if k != "prompt_ms")
        else:
            seg_keys = _REQUEST_STATS_KEYS
        _accumulate(work, segment, seg_keys)
        if "ttfa_ms" not in work and _finite_nonneg(segment.get("ttfa_ms")) is not None:
            work["ttfa_ms"] = segment["ttfa_ms"]
    if has_wrapup:
        work["wrapup_ms"] = wrapup_ms
    result.update(work)
    return result


def prefill_leg_stats(earlier: list[dict], last: dict, prompt_tokens: int) -> dict:
    """Total yielded reads once, retaining only reuse from before this API request."""
    legs = [*earlier, last]
    total = request_stats(legs)
    if all(leg.get("prompt_read") is not None for leg in legs):
        fresh = max(0, prompt_tokens - _count(total.get("reused")))
        total["prompt_read"] = min(fresh, sum(_count(leg["prompt_read"]) for leg in legs))
    return total
