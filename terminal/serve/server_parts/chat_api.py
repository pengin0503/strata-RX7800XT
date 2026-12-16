"""Chat completion collectors and logprob alignment; re-exported by serve.server."""
from __future__ import annotations

import collections
import codecs
from bisect import bisect_left
from itertools import islice
import json
import math
from serve.structured import extract_json


# The engine's last PP line stops short of the prompt: up to `--short-read` tokens (generate.cpp's `short_read`, 64 by
# default) are read through the verify windows instead of the batched path, so the batched path never reports the whole
# prompt.  A PP that close to the end says the prompt is read.  It matters because a prompt shorter than one `--prefill`
# chunk sends exactly one PP, that one: a client would see a bar that appears already full.  Such a line is dropped, and
# the answer's first token ends the progress for the client anyway.
PP_DONE_TAIL = 64


class LPLines(collections.deque):
    """One request's LP lines, tagged with its cancel Event (one per request, handed unchanged from the handler
    through Service.run to Engine.generate).  The last events of a request - the parser's and the stop strings'
    tail - come after it has left the queue, when the next request may already have replaced the engine's lp_lines
    with its own: LogprobEntries reads only the lines tagged with its own request's Event."""

    def __init__(self, owner=None):
        super().__init__()
        self.owner = owner


class LogprobEntries:
    """The engine's LP lines as OpenAI's logprobs.content entries.

    Each token's "token" is the text it completes (an incremental UTF-8 decode, as the reply's
    text is made), so a character split across tokens lands in the token that finishes it and
    the tokens, joined, spell the reply.  "bytes" are the token's own bytes.  The stop token
    ends the reply and is not listed (OpenAI does not list it either).  Tokens that make no
    text of the reply are left out, because spell() gives each piece of text the tokens that
    spell it.

    `allowed_token_ids`: only those ids are kept, and the logprobs are renormalised over them,
    so a caller asking about specific candidates gets a distribution over exactly those instead
    of a top-K list it has to hope contains them.  vLLM, which named the field, masks generation
    with these ids instead (every other logit -inf before sampling) and reports the unmasked
    distribution; here they filter what is reported, so the chosen token can be outside them.

    On `--parallel`: only a `max_tokens` 1 request gets entries (an admission, decoded through the single-token path
    that writes an LP line); the slot's `BT` lines carry none, so a longer reply is refused (400) before it starts.
    """

    def __init__(self, svc, allowed=(), owner=None):
        self.tok, self.stop_ids = svc.tok, svc.stop_ids
        self.allowed = frozenset(allowed)
        self.inc = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.pending = collections.deque()          # entries read but not yet given to a piece of text
        self.owner = owner                         # the request's cancel Event (LPLines)
        self.lines = None                          # this request's current LPLines, kept once seen

    def spell(self, eng, text: str) -> list:
        """The entries whose tokens spell `text`, the next piece of the reply."""
        fresh = self.take(eng)
        pending = self.pending
        if not pending and len(fresh) <= 1:
            return fresh
        pending.extend(fresh)
        if text:
            # When a held parser releases multiple deltas, their token
            # entries are commonly already queued in exact output order.
            # Seek the first boundary at offset zero without replaying or
            # copying the entire unsent suffix on each delta.
            at = 0
            for end, e in enumerate(pending, 1):
                token = e["token"]
                if not text.startswith(token, at):
                    break
                at += len(token)
                if at == len(text):
                    return [pending.popleft() for _ in range(end)]

            starts = [0]
            for entry in pending:
                starts.append(starts[-1] + len(entry["token"]))
            joined = "".join(e["token"] for e in pending)
            i = joined.find(text)
            while i >= 0:
                a = bisect_left(starts, i)          # first boundary even when some tokens are empty
                if a < len(starts) and starts[a] == i:
                    b = bisect_left(starts, i + len(text), a + 1)
                    if b < len(starts) and starts[b] == i + len(text):
                        out = list(islice(pending, a, b))
                        for _ in range(b):
                            pending.popleft()
                        return out
                i = joined.find(text, i + 1)
        out = list(pending)
        pending.clear()
        return out

    def raw(self, t):
        if hasattr(self.tok, "token_bytes"):
            return self.tok.token_bytes(t)
        return self.tok.decode([t]).encode("utf-8")

    def take(self, eng) -> list:
        # the engine's current lines are this request's only when they carry its Event (a later generate pass
        # of the same request makes new ones: the old ones are read to the end first); another request's never are.
        # A batch admission keeps its own lines on the request's cancel Event: the engine's is one attribute, and
        # the next request to read control lines may already have replaced it.
        own = getattr(self.owner, "_strata_lp_lines", None)
        cur, old = (own if own is not None else getattr(eng, "lp_lines", None)), None
        if cur is not self.lines and getattr(cur, "owner", None) is self.owner:
            old, self.lines = self.lines, cur
        out = []
        for lines in (old, self.lines):
            while lines:
                t, line = lines.popleft()
                if t in self.stop_ids:
                    continue
                f = line.split()
                if len(f) < 2 or f[0] != "LP":
                    continue
                try:                               # "nan" (no head logits for that window row), "-nan(ind)"
                    lp = float(f[1])               # (MSVC) or a cut line: no entry for that token
                    alts = [(int(i), float(v)) for i, _, v in (x.partition(":") for x in f[2:])]
                except ValueError:
                    continue
                if not math.isfinite(lp) or not all(math.isfinite(v) for _, v in alts):
                    continue
                # Decode the chosen bytes only after every required ID has
                # resolved: a discarded line must not leave a partial UTF-8
                # character in the incremental decoder for the next token.
                try:
                    b = self.raw(t)
                    top = []
                    seen = {t} if self.allowed else None
                    for i, v in alts:
                        if seen is not None:
                            if i not in self.allowed or i in seen:
                                continue
                            seen.add(i)
                        alt = b if i == t else self.raw(i)
                        top.append({"token": alt.decode("utf-8", "replace"),
                                    "logprob": v, "bytes": list(alt)})
                except (IndexError, KeyError, ValueError, OverflowError):
                    continue
                e = {"token": self.inc.decode(b), "logprob": lp, "bytes": list(b),
                     "top_logprobs": top}
                if self.allowed:
                    e = self._renormalise(e, t, lp, b)
                out.append(e)
        return out

    def _renormalise(self, e, t, lp, b):
        """Keep only the named ids and normalise over them, so they sum to 1.

        The line carries the chosen token's own logprob on its head and the named ids after it, and never
        repeats the chosen one among them.  So the chosen token is put back when the caller named it: with
        `allowed_token_ids` naming only the token the model chose, that token is then the whole distribution,
        at 1 (logprob 0), which is what vLLM's mask gives -- here it used to leave nothing to normalise over,
        which returned None, the entry was appended all the same, and the reply failed on e["token"].  A line
        that carries none of the named ids has nothing to normalise over either: the entry keeps the chosen
        token and its own logprob, with no alternatives.  It is never None and never dropped, because the
        reply's tokens have to keep spelling its text.
        """
        cand = e["top_logprobs"]
        own = None
        if t in self.allowed:                      # named, and not repeated on the line: it is a candidate
            own = {"token": b.decode("utf-8", "replace"), "logprob": lp, "bytes": list(b)}
            cand = [own] + cand
        if not cand:
            return e                               # no named id observed for this token: its own logprob, no top
        mx = max(x["logprob"] for x in cand)
        se = sum(math.exp(x["logprob"] - mx) for x in cand)
        log_sum = math.log(se)
        for x in cand:
            x["logprob"] = (x["logprob"] - mx) - log_sum
        cand.sort(key=lambda x: -x["logprob"])     # most likely first, as the unfiltered top-k already is
        e["top_logprobs"] = cand
        if own is not None:                        # the chosen token is in the distribution: report its own value
            e["logprob"] = own["logprob"]           # (it used to copy the first alternative's, another token's)
        return e


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except ValueError:
        return False


def openai_collect(chunks) -> dict:
    content, reasoning, by_index, last, mcp = [], [], {}, None, []
    lps = {}                                       # "content" / "reasoning_content" -> logprob entries
    for c in chunks:
        if c is None:                              # a heartbeat
            continue
        if c.get("strata_mcp"):
            mcp.append(c["strata_mcp"])
        choice = c["choices"][0]
        if choice.get("logprobs"):
            for k, v in choice["logprobs"].items():
                if k not in lps:
                    lps[k] = []
                lps[k].extend(v)
        d = choice["delta"]
        if d.get("content"):
            content.append(d["content"])
        if d.get("reasoning_content"):
            reasoning.append(d["reasoning_content"])
        for tc in d.get("tool_calls") or ():       # streamed calls arrive in pieces: merge them by index
            index = tc.get("index", len(by_index))
            if index not in by_index:
                by_index[index] = {"id": None, "type": "function", "function": {"name": [], "arguments": []}}
            cur = by_index[index]
            cur["id"] = tc.get("id") or cur["id"]
            fn = tc.get("function") or {}
            for key in ("name", "arguments"):
                if fn.get(key):
                    cur["function"][key].append(fn[key])
        last = c
    calls = []
    complete = last["choices"][0]["finish_reason"] == "tool_calls"
    for i in sorted(by_index):
        call = by_index[i]
        fn = call["function"]
        fn["arguments"] = "".join(fn["arguments"])
        if complete or _is_json(fn["arguments"]):   # a call the output ended inside (#211)
            fn["name"] = "".join(fn["name"])
            calls.append(call)
    # null content only beside tool calls, as OpenAI sends it; a reply that ran out of tokens while thinking gets ""
    # so strict OpenAI clients and proxies that require a string do not fail on it.
    text = "".join(content)
    thought = "".join(reasoning)
    msg = {"role": "assistant", "content": text or (None if calls else "")}
    if thought:
        stripped = thought.strip()
        if not stripped or stripped != text.strip():  # unclosed thinking sent as the answer: do not duplicate it
            msg["reasoning_content"] = thought
    if calls:
        msg["tool_calls"] = calls
    if mcp:
        msg["strata_mcp"] = mcp
    out = {"id": last["id"], "object": "chat.completion", "created": last["created"], "model": last["model"],
           "choices": [{"index": 0, "message": msg, "finish_reason": last["choices"][0]["finish_reason"]}],
           "usage": last["usage"]}
    if lps:
        out["choices"][0]["logprobs"] = {"content": lps.get("content", []), "refusal": None, **(
            {"reasoning_content": lps["reasoning_content"]} if lps.get("reasoning_content") else {})}
    if last.get("timings"):
        out["timings"] = last["timings"]
    if last.get("strata_rejected_tool_calls"):
        out["strata_rejected_tool_calls"] = last["strata_rejected_tool_calls"]
    if last.get("strata_unread_tool_markup"):
        out["strata_unread_tool_markup"] = last["strata_unread_tool_markup"]
    return out


def logprob_span(text: str, part: str, entries: list):
    """The entries whose tokens spell `part`, a piece of `text`, or None when the tokens do not
    spell `text` or no token boundary falls at both ends of `part`."""
    if "".join(e["token"] for e in entries) != text:
        return None
    start = text.find(part)
    if start < 0:
        return None
    at, first = 0, None
    for i, e in enumerate(entries):
        if at == start and first is None:
            first = i
        if at == start + len(part) and first is not None:
            return entries[first:i]
        at += len(e["token"])
    return entries[first:] if first is not None and at == start + len(part) else None


def _same_json(a: str, b: str) -> bool:
    """Are two strings the same JSON value (whitespace and key order aside)?  No -> False."""
    try:
        return json.loads(a) == json.loads(b)
    except Exception:
        return False


def _structured_logprobs(choice: dict, content: str):
    """`content`'s logprobs, and the content the tokens actually spell.

    Returns `(content, logprobs)`: on failure `(the content as validated, None)`.

    `structured_chunks` returns the canonical JSON the validator produced, which the model never
    generated, so its tokens do not spell it.  Two honest outcomes:

      1. a run of tokens spells what is being returned -> use it as it is;
      2. the tokens spell the model's own JSON, which is the same JSON value (the fenced-with-spaces
         case, the common one) -> return the model's form, so `''.join(token) == content` again.

    Neither holds (a rearranged key order, or a reply that is not that JSON at all) and there are no
    logprobs: a caller that joins the tokens must not silently get something that does not match.
    """
    lps = choice.get("logprobs")
    if not lps or not lps.get("content"):
        return content, None
    raw = choice["message"]["content"] or ""
    entries = lps["content"]
    if raw == content:                          # not rewritten: the entries are already its
        return content, _with_reasoning(lps, entries)
    span = logprob_span(raw, content, entries)
    if span is not None:
        return content, _with_reasoning(lps, span)
    inner = extract_json(raw)
    if inner and _same_json(inner, content):
        span = logprob_span(raw, inner, entries)
        if span is not None:
            return inner, _with_reasoning(lps, span)   # the model's own form: the tokens spell it
    return content, None


def _with_reasoning(lps: dict, entries: list) -> dict:
    out = {"content": entries}
    if lps.get("reasoning_content"):
        out["reasoning_content"] = lps["reasoning_content"]
    return out


def anthropic_collect(events) -> dict:
    msg, blocks = None, []
    for item in events:
        if item is None:                           # a heartbeat
            continue
        name, e = item
        if name == "message_start":
            msg = e["message"]
        elif name == "content_block_start":
            blocks.append(dict(e["content_block"]))
        elif name == "content_block_delta":
            d, b = e["delta"], blocks[-1]
            if d["type"] == "text_delta":
                key, part = "text", d["text"]
            elif d["type"] == "thinking_delta":
                key, part = "thinking", d["thinking"]
            else:                                  # input_json_delta pieces: parsed when complete
                key, part = "_json", d["partial_json"]
            if isinstance(b.get(key, ""), str):
                b[key] = [b.get(key, "")]
            b[key].append(part)
        elif name == "content_block_stop" and blocks and "_json" in blocks[-1]:
            b = blocks[-1]
            try:
                b["input"] = json.loads("".join(b.pop("_json")) or "{}")
            except ValueError:                     # a call the output ended inside (#211): it has no input to give
                blocks.pop()
        elif name == "message_delta":
            msg["stop_reason"] = e["delta"]["stop_reason"]
            msg["stop_sequence"] = e["delta"].get("stop_sequence")
            msg["usage"].update(e["usage"])
            if e.get("strata_rejected_tool_calls"):
                msg["strata_rejected_tool_calls"] = e["strata_rejected_tool_calls"]
            if e.get("strata_unread_tool_markup"):
                msg["strata_unread_tool_markup"] = e["strata_unread_tool_markup"]
    for block in blocks:
        for key in ("text", "thinking", "_json"):
            if isinstance(block.get(key), list):
                block[key] = "".join(block[key])
    for i in range(len(blocks) - 1):    # a turn with no </think>: the text is the answer; it is not also a thinking block
        a, b = blocks[i], blocks[i + 1]
        if a.get("type") == "thinking" and b.get("type") == "text" and a.get("thinking", "").strip() == b.get("text", "").strip():
            del blocks[i]
            break
    msg["content"] = blocks
    return msg
