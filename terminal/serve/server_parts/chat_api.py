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
#: #8535: non-empty signature on /v1/messages thinking blocks so strict clients (pi-ai) keep them as thinking.
THINKING_SIGNATURE = "strata"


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
            tlen = len(text)
            at = 0
            for end, e in enumerate(pending, 1):
                token = e["token"]
                if not text.startswith(token, at):
                    break
                at += len(token)
                if at == tlen:
                    popleft = pending.popleft
                    return [popleft() for _ in range(end)]

            starts = [0]
            tokens = []
            pos = 0
            starts_append = starts.append
            tokens_append = tokens.append
            for entry in pending:
                tok = entry["token"]
                tokens_append(tok)
                pos += len(tok)
                starts_append(pos)
            joined = "".join(tokens)
            n_starts = len(starts)
            i = joined.find(text)
            while i >= 0:
                a = bisect_left(starts, i)          # first boundary even when some tokens are empty
                if a < n_starts and starts[a] == i:
                    target = i + tlen
                    b = bisect_left(starts, target, a + 1)
                    if b < n_starts and starts[b] == target:
                        out = list(islice(pending, a, b))
                        popleft = pending.popleft
                        for _ in range(b):
                            popleft()
                        return out
                i = joined.find(text, i + 1)
        out = list(pending)
        pending.clear()
        return out

    def raw(self, t):
        token_bytes = getattr(self.tok, "token_bytes", None)
        if token_bytes is not None:
            return token_bytes(t)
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
        stop_ids = self.stop_ids
        allowed = self.allowed
        isfinite = math.isfinite
        inc_decode = self.inc.decode
        out_append = out.append
        tok = self.tok
        token_bytes = getattr(tok, "token_bytes", None)
        for lines in (old, self.lines):
            if not lines:
                continue
            popleft = lines.popleft
            while lines:
                t, line = popleft()
                if t in stop_ids:
                    continue
                f = line.split()
                if len(f) < 2 or f[0] != "LP":
                    continue
                try:                               # "nan" (no head logits for that window row), "-nan(ind)"
                    lp = float(f[1])               # (MSVC) or a cut line: no entry for that token
                    if not isfinite(lp):
                        continue
                    alts = []
                    bad = False
                    for x in f[2:]:
                        idx_s, _, val_s = x.partition(":")
                        v = float(val_s)
                        if not isfinite(v):
                            bad = True
                            break
                        alts.append((int(idx_s), v))
                    if bad:
                        continue
                except ValueError:
                    continue
                # Decode the chosen bytes only after every required ID has
                # resolved: a discarded line must not leave a partial UTF-8
                # character in the incremental decoder for the next token.
                try:
                    b = token_bytes(t) if token_bytes is not None else tok.decode([t]).encode("utf-8")
                    top = []
                    top_append = top.append
                    seen = {t} if allowed else None
                    for i, v in alts:
                        if seen is not None:
                            if i not in allowed or i in seen:
                                continue
                            seen.add(i)
                        if i == t:
                            alt = b
                        elif token_bytes is not None:
                            alt = token_bytes(i)
                        else:
                            alt = tok.decode([i]).encode("utf-8")
                        top_append({"token": alt.decode("utf-8", "replace"),
                                    "logprob": v, "bytes": list(alt)})
                except (IndexError, KeyError, ValueError, OverflowError):
                    continue
                e = {"token": inc_decode(b), "logprob": lp, "bytes": list(b),
                     "top_logprobs": top}
                if allowed:
                    e = self._renormalise(e, t, lp, b)
                out_append(e)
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
            cand.insert(0, own)
        if not cand:
            return e                               # no named id observed for this token: its own logprob, no top
        mx = max(x["logprob"] for x in cand)
        exp = math.exp
        se = sum(exp(x["logprob"] - mx) for x in cand)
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
    content_append = content.append
    reasoning_append = reasoning.append
    mcp_append = mcp.append
    for c in chunks:
        if c is None:                              # a heartbeat
            continue
        smcp = c.get("strata_mcp")
        if smcp:
            mcp_append(smcp)
        choices = c.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            last = c
            continue
        choice = choices[0]
        clp = choice.get("logprobs")
        if isinstance(clp, dict):
            for k, v in clp.items():
                if not isinstance(v, (list, tuple)):
                    continue
                bucket = lps.get(k)
                if bucket is None:
                    lps[k] = list(v)
                else:
                    bucket.extend(v)
        d = choice.get("delta") or {}
        dc = d.get("content")
        if dc:
            content_append(dc)
        dr = d.get("reasoning_content")
        if dr:
            reasoning_append(dr)
        tcs = d.get("tool_calls")
        if tcs:                                    # streamed calls arrive in pieces: merge them by index
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                raw_idx = tc.get("index", len(by_index))
                if isinstance(raw_idx, bool) or not isinstance(raw_idx, int) or raw_idx < 0:
                    index = len(by_index)
                else:
                    index = raw_idx
                cur = by_index.get(index)
                if cur is None:
                    cur = {"id": None, "type": "function", "function": {"name": [], "arguments": []}}
                    by_index[index] = cur
                tc_id = tc.get("id")
                if tc_id:
                    cur["id"] = tc_id
                fn = tc.get("function")
                if fn:
                    cur_fn = cur["function"]
                    fn_name = fn.get("name")
                    if fn_name:
                        cur_fn["name"].append(fn_name)
                    fn_args = fn.get("arguments")
                    if fn_args:
                        cur_fn["arguments"].append(fn_args)
        last = c
    if last is None:
        return {
            "id": "",
            "object": "chat.completion",
            "created": 0,
            "model": "",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": None}],
        }
    calls = []
    choices_last = last.get("choices") or []
    complete = bool(choices_last and choices_last[0].get("finish_reason") == "tool_calls")
    for i in sorted(by_index):
        call = by_index[i]
        fn = call["function"]
        args_str = "".join(fn["arguments"])
        fn["arguments"] = args_str
        if complete or _is_json(args_str):         # a call the output ended inside (#211)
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
    finish_reason = choices_last[0].get("finish_reason") if (choices_last and isinstance(choices_last[0], dict)) else None
    out = {"id": last.get("id", ""), "object": "chat.completion", "created": last.get("created", 0), "model": last.get("model", ""),
           "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
           "usage": last.get("usage")}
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
    target_end = start + len(part)
    at, first = 0, None
    for i, e in enumerate(entries):
        if at == start and first is None:
            first = i
        if at == target_end and first is not None:
            return entries[first:i]
        at += len(e["token"])
    return entries[first:] if first is not None and at == target_end else None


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
    cur_block = None
    cur_key = None
    cur_buf = None
    for item in events:
        if item is None:                           # a heartbeat
            continue
        name, e = item
        if name == "content_block_delta":
            d = e["delta"]
            dtype = d["type"]
            if dtype == "text_delta":
                key, part = "text", d["text"]
            elif dtype == "thinking_delta":
                key, part = "thinking", d["thinking"]
            elif dtype == "input_json_delta":      # input_json_delta pieces: parsed when complete
                key, part = "_json", d["partial_json"]
            elif dtype == "signature_delta":       # #8535: thinking block signature emitted before stop
                target = cur_block if cur_block is not None else (blocks[-1] if blocks else None)
                if target is not None:
                    target["signature"] = d["signature"]
                continue
            else:
                continue
            if key == cur_key and cur_buf is not None:
                cur_buf.append(part)
            else:
                if cur_block is None and not blocks:
                    continue
                b = cur_block if cur_block is not None else blocks[-1]
                existing = b.get(key)
                if type(existing) is list:
                    existing.append(part)
                    cur_buf = existing
                else:
                    buf = [existing, part] if existing else [part]
                    b[key] = buf
                    cur_buf = buf
                cur_key = key
        elif name == "content_block_start":
            cur_block = dict(e["content_block"])
            blocks.append(cur_block)
            cur_key = None
            cur_buf = None
        elif name == "content_block_stop":
            if blocks and "_json" in blocks[-1]:
                b = blocks[-1]
                try:
                    b["input"] = json.loads("".join(b.pop("_json")) or "{}")
                except ValueError:                 # a call the output ended inside (#211): it has no input to give
                    blocks.pop()
            cur_block = None
            cur_key = None
            cur_buf = None
        elif name == "message_start":
            msg = e["message"]
        elif name == "message_delta":
            if msg is None:
                msg = {"type": "message", "role": "assistant", "content": [], "usage": {}}
            msg["stop_reason"] = e["delta"].get("stop_reason")
            msg["stop_sequence"] = e["delta"].get("stop_sequence")
            msg.setdefault("usage", {}).update(e.get("usage") or {})
            if e.get("strata_rejected_tool_calls"):
                msg["strata_rejected_tool_calls"] = e["strata_rejected_tool_calls"]
            if e.get("strata_unread_tool_markup"):
                msg["strata_unread_tool_markup"] = e["strata_unread_tool_markup"]
    for block in blocks:
        for key in ("text", "thinking", "_json"):
            val = block.get(key)
            if type(val) is list:
                block[key] = "".join(val)
    for i in range(len(blocks) - 1):    # a turn with no </think>: the text is the answer; it is not also a thinking block
        a, b = blocks[i], blocks[i + 1]
        if a.get("type") == "thinking" and b.get("type") == "text" and a.get("thinking", "").strip() == b.get("text", "").strip():
            del blocks[i]
            break
    if msg is None:
        msg = {"type": "message", "role": "assistant", "content": [], "usage": {}}
    msg["content"] = blocks
    return msg
