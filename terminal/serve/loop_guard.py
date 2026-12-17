# SPDX-FileCopyrightText: 2026 Peasant Smith and the Project Maya contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""serve/loop_guard.py - the loop guard: an answer that has fallen into a loop - the same block of tokens again and
again until the token cap - is seen as it starts and broken.  It works on the token ids the server reads from the
engine, so every model gets it alike, in the thinking and in the answer.

Ported from MistVVK/XeStrata (tag xe0.2.23-3, HEAD 4fab388), originally transcribed from Project Maya
(https://github.com/mw00/project-maya, MIT; commits 249f914de, 86041fe69, afd465ed1):
  - LoopDetector   the rolling check: is the tail of what was written exactly periodic - a block of P_MIN..P_MAX
                   tokens repeated back to back REPS_LONG times (REPS_SHORT for a block under SHORT_BELOW tokens),
                   MIN_SPAN tokens at least?  Each token is compared only with the earlier places of the same id
                   (within P_MAX), so a token costs microseconds.
  - LoopGuard      one request's guard: the detector, the short tail the stream holds back (at most HOLD_MAX
                   tokens), and what each loop does:
                     penalty          the repeats not sent yet are dropped (what was sent stays) and the engine goes
                                      on from there with a short repetition penalty (LOOP_PENALTY over the last
                                      2 x period tokens, at least PENALTY_MIN_N, for the next 2 x period +
                                      PENALTY_EXTRA): the 1st loop in the answer, the 1st and 2nd in the thinking
                     close thinking   the 3rd loop in the thinking: the server closes it as the thinking budget does,
                                      and it answers (never a silent end while it thinks)
                     stop             the 2nd loop in the answer, or a 4th in all: the answer ends (finish "stop")
                   A loop in the thinking needs more copies (REPS_*_THINK, MIN_SPAN_THINK): reasoning that drafts a
                   plan again is not one.  A loop that touches a tool call is never cut (ToolSafeGuard).
  - HeldStream     streaming wrapper that holds back up to HOLD_MAX tokens while a repeating tail is forming.

In strata_repo, loop_guard_enabled() uses opt-in default-OFF semantics unless explicitly enabled via
XESTRATA_LOOP_GUARD / STRATA_LOOP_GUARD or request/config ``loop_guard``.
"""
from __future__ import annotations

from collections import deque
import functools
from itertools import islice
import math
import os
import re
from typing import Any, Callable, Mapping, NamedTuple

P_MIN = 8               # the shortest block: shorter loops (one token, "0, 0, 0") repeat a multiple of it in 8..15
# the longest block: a loop of whole paragraphs or a plan written again (Maya saw a ~1,170-token plan thought 4 times)
P_MAX = 2048
SHORT_BELOW = 32        # blocks under this many tokens must repeat REPS_SHORT times, longer ones REPS_LONG times
REPS_SHORT = 4
REPS_LONG = 3
MIN_SPAN = 96           # ... and the copies together cover this many tokens at least
REPS_SHORT_THINK = 5    # in the thinking: more copies (a model re-drafting its plan is not looping)
REPS_LONG_THINK = 4
MIN_SPAN_THINK = 192
# the most the stream holds back (~1-3 s): a copied block streams on; past this tail, a loop's repeats are already on
# screen and only the ones not sent yet are dropped
HOLD_MAX = 64
THINK_PENALTIES = 2     # loops in the thinking broken by the penalty before the guard closes the thinking
STOP_AFTER = 4          # loops in all after which the answer ends (in the answer; the thinking is closed first)
LOOP_PENALTY = 1.15     # the temporary repetition penalty after a loop
PENALTY_MIN_N = 128     # its window (penalty_last_n): 2 x the period, at least this
PENALTY_EXTRA = 128     # it applies to the next 2 x period + this many tokens, then the request's own sampling again
PENALTY_N_MAX = 4096    # (the engine counts at most this many: kPenaltyWindowCap in src/program/generate.cpp)

PENALTY, CLOSE_THINKING, STOP = "penalty", "close_thinking", "stop"
_ACTION_DESC = {
    PENALTY: "repeats dropped, a short repetition penalty",
    CLOSE_THINKING: "thinking closed",
    STOP: "answer ended",
}

_BOOL_TRUE = frozenset({"1", "true", "on", "yes"})
_BOOL_FALSE = frozenset({"0", "false", "off", "no", "none"})


def _env_get(name: str, env: Mapping[str, str] | None = None) -> str | None:
    """Read STRATA_<name> first, falling back to legacy XESTRATA_<name>, from `env` (or os.environ)."""
    mapping = os.environ if env is None else env
    v = mapping.get("STRATA_" + name)
    if v is None:
        v = mapping.get("XESTRATA_" + name)
    return v


def parse_loop_guard_value(value: Any) -> bool:
    """Parse a boolean or string loop_guard setting; raises ValueError on unrecognized values."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        if value in (0, 1):
            return bool(value)
        raise ValueError(f"loop_guard: expected boolean or 0/1, got {value!r}")
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in _BOOL_TRUE:
            return True
        if norm in _BOOL_FALSE:
            return False
        raise ValueError(f"loop_guard: unrecognized boolean string {value!r}")
    raise ValueError(f"loop_guard: expected boolean, got {type(value).__name__}")


def loop_guard_enabled(
    cfg: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
    *,
    default: bool = False,
) -> bool:
    """Opt-in setting resolver (default OFF).

    Environment (`STRATA_LOOP_GUARD`, else `XESTRATA_LOOP_GUARD`) takes precedence over `cfg["loop_guard"]`.
    When neither is provided, returns `default` (False by default for opt-in safety).
    """
    raw = _env_get("LOOP_GUARD", env=env)
    if raw is not None and str(raw).strip():
        return parse_loop_guard_value(str(raw))
    if cfg is not None and "loop_guard" in cfg and cfg["loop_guard"] is not None:
        return parse_loop_guard_value(cfg["loop_guard"])
    return bool(default)


class Loop(NamedTuple):
    """A loop at the tail: `period` tokens a copy; the last `repeats` tokens repeat the `period` before them."""
    period: int
    repeats: int

    @property
    def copies(self) -> float:
        if self.period <= 0:
            return 0.0
        return (self.repeats + self.period) / self.period


class Action(NamedTuple):
    kind: str           # PENALTY, CLOSE_THINKING or STOP
    period: int
    copies: float
    drop: int           # the repeats to drop from the end (the first copy stays)
    where: str          # "thinking", "answer" or "tool call"
    at: int             # the tokens written when it was seen (before the drop)

    def describe(self) -> str:
        what = "a short repetition penalty, the call kept whole" if self.where == "tool call" else _ACTION_DESC[self.kind]
        return (f"a {self.period}-token block {self.copies:.0f} times in the {self.where} at token {self.at:,}: "
                f"{what}")


@functools.lru_cache(maxsize=32)
def _build_need_tables(
    p_min: int,
    p_max: int,
    min_span: int,
    reps_short: int,
    reps_long: int,
    short_below: int,
    reps_short_think: int,
    reps_long_think: int,
    min_span_think: int,
) -> tuple[tuple[int, ...], tuple[int, ...], int, int]:
    need = [0] * (p_max + 1)
    need_think = [0] * (p_max + 1)
    min_need = 1 << 60
    min_need_think = 1 << 60
    for p in range(p_min, p_max + 1):
        reps = reps_short if p < short_below else reps_long
        nv = max((reps - 1) * p, min_span - p)
        need[p] = nv
        if nv < min_need:
            min_need = nv
        reps = reps_short_think if p < short_below else reps_long_think
        ntv = max((reps - 1) * p, min_span_think - p)
        need_think[p] = ntv
        if ntv < min_need_think:
            min_need_think = ntv
    return tuple(need), tuple(need_think), min_need, min_need_think


class LoopDetector:
    """The tail's exact periodicity, updated a token at a time.  `runs[p]` is how many tokens in a row (to the last
    one) equal the token p before them; p is a loop's period once its run covers the copies it needs (`need[p]`).
    Only the periods where the new token equals the one p back go on (the earlier places of that id within P_MAX),
    every other run ends - so the work a token is the number of times its id occurred in the last P_MAX tokens.
    `hold` is the longest run now: the tokens that could still turn out to be a loop's repeats."""

    def __init__(self, p_min: int = P_MIN, p_max: int = P_MAX, min_span: int = MIN_SPAN,
                 reps_short: int = REPS_SHORT, reps_long: int = REPS_LONG, short_below: int = SHORT_BELOW,
                 reps_short_think: int = REPS_SHORT_THINK, reps_long_think: int = REPS_LONG_THINK,
                 min_span_think: int = MIN_SPAN_THINK):
        self.p_min = max(1, int(p_min))
        self.p_max = max(self.p_min, int(p_max))
        self.need, self.need_think, self._min_need, self._min_need_think = _build_need_tables(
            self.p_min, self.p_max, int(min_span), int(reps_short), int(reps_long), int(short_below),
            int(reps_short_think), int(reps_long_think), int(min_span_think),
        )
        self.reset()

    def reset(self, tokens=()) -> None:
        """Keep only the positions a future token can match, with all period runs reset."""
        span = self.p_max
        if isinstance(tokens, (list, tuple)):
            self.n = min(len(tokens), 3 * span)
            self.recent = deque(tokens[-span:])
        else:
            # Consume the whole iterable as before, without keeping the expired prefix.
            self.recent = deque(maxlen=span)
            n = 0
            for n, token in enumerate(tokens, 1):
                self.recent.append(token)
            self.n = min(n, 3 * span)
        self.hold, self.runs = 0, {}
        seen: dict[int, deque[int]] = {}
        seen_get = seen.get
        for pos, token in enumerate(self.recent, self.n - len(self.recent)):
            q = seen_get(token)
            if q is None:
                seen[token] = deque((pos,))
            else:
                q.append(pos)
        self.seen = seen

    def push(self, t: int, thinking: bool = False) -> Loop | None:
        i = self.n
        self.n = i + 1
        seen = self.seen
        q = seen.get(t)
        runs: dict[int, int] = {}
        hold = 0
        best = 0
        if q is None:
            seen[t] = deque((i,))
        else:
            p_min = self.p_min
            if i - q[0] >= p_min:
                old = self.runs
                need = self.need_think if thinking else self.need
                min_need = self._min_need_think if thinking else self._min_need
                if not old:
                    hold = 1
                    if min_need > 1:
                        if i - q[-1] >= p_min:
                            runs = {i - j: 1 for j in q}
                        else:
                            for j in q:
                                p = i - j
                                if p < p_min:
                                    break
                                runs[p] = 1
                    else:
                        for j in q:
                            p = i - j
                            if p < p_min:
                                break
                            runs[p] = 1
                            if 1 >= need[p]:
                                best = p
                else:
                    old_get = old.get
                    if i - q[-1] >= p_min:
                        for j in q:
                            p = i - j
                            r = old_get(p, 0) + 1
                            runs[p] = r
                            if r > hold:
                                hold = r
                            if r >= min_need and r >= need[p]:
                                best = p
                    else:
                        for j in q:
                            p = i - j
                            if p < p_min:
                                break
                            r = old_get(p, 0) + 1
                            runs[p] = r
                            if r > hold:
                                hold = r
                            if r >= min_need and r >= need[p]:
                                best = p
            q.append(i)
        # Evict AFTER matching: a token exactly p_max back is still valid.
        recent = self.recent
        if i >= self.p_max:
            expired = recent.popleft()
            positions = seen[expired]
            if len(positions) == 1:
                del seen[expired]
            else:
                positions.popleft()
        recent.append(t)
        self.runs, self.hold = runs, hold
        return Loop(best, runs[best]) if best else None


def penalty_window(period: int) -> int:
    return min(PENALTY_N_MAX, max(PENALTY_MIN_N, 2 * period))


# the thinking's edges in the text: Qwen's and GLM's <think> ... </think>, ERNIE 5.5's <ernie:think> ... </ernie:think>,
# Inkling's <|content_thinking|> ... <|end_message|>|<|content_text|>, and Harmony's analysis channel
_THINK_OPEN_SRC = r"<think>|<ernie:think>|<\|content_thinking\|>|<\|channel\|>analysis"
_THINK_CLOSE_SRC = r"</think>|</ernie:think>|<\|end_message\|>|<\|content_text\|>|<\|channel\|>(?:final|commentary)"
_THINK_OPEN = re.compile(_THINK_OPEN_SRC)
_THINK_CLOSE = re.compile(_THINK_CLOSE_SRC)
_TAIL = 48              # the text kept to find a marker split across tokens


def think_penalties_setting(env: Mapping[str, str] | None = None) -> int:
    """How many thinking loops get a repetition penalty before auto-closing thinking (0 = close on the 1st loop)."""
    raw = (_env_get("LOOP_GUARD_THINK_PENALTIES", env=env) or "").strip()
    if raw:
        try:
            v = int(raw)
            if v >= 0:
                return v
        except ValueError:
            pass
    return THINK_PENALTIES


class LoopGuard:
    """One request's loop guard (Service.run): push() every id the engine writes, send only what lies before the last
    `hold` of them (at most HOLD_MAX), and do what an Action says: drop its repeats not sent yet, close the thinking,
    or end; then resume() with what is kept and sampling() for each engine call after it.  `piece(id)` is the id's
    text (a server Detokenizer's push), `pieces()` makes a fresh one (rewind); without it the thinking is followed
    only through `in_think` as given.  `can_close`: the server can close this model's thinking (not Harmony's)."""

    def __init__(self, in_think: bool = False, detector: LoopDetector | None = None,
                 pieces: Callable[[], Callable[[int], str]] | None = None, can_close: bool = True,
                 think_penalties: int | None = None):
        self.det = detector or LoopDetector()
        self.pieces = pieces
        self.can_close = can_close
        self.think_penalties = THINK_PENALTIES if (think_penalties is None or isinstance(think_penalties, bool)) else max(0, int(think_penalties))
        self.hits = {"thinking": 0, "answer": 0}
        self.events: list[Action] = []
        self.until = 0                          # the tokens written up to which the temporary penalty applies
        self.window = 0                         # ... and its penalty_last_n
        self.in_think0 = self.in_think = bool(in_think)
        self._text_reset()

    def _text_reset(self) -> None:
        self.piece = self.pieces() if self.pieces is not None else None
        self.in_think = self.in_think0
        self.tail = ""

    def _scan(self, text: str) -> None:
        """Follow the markers in the text (the thinking's edges here, the tool calls' too in ToolSafeGuard)."""
        if not text:
            return
        buf = self.tail + text
        pos = 0
        if "<" in buf:
            in_think = self.in_think
            while True:
                m = (_THINK_CLOSE if in_think else _THINK_OPEN).search(buf, pos)
                if m is None:
                    break
                in_think = not in_think
                pos = m.end()
            self.in_think = in_think
        cut = len(buf) - _TAIL
        self.tail = buf[pos if pos > cut else (cut if cut > 0 else 0):]

    def follow(self, t: int) -> None:
        """A token the guard does not judge (one the server wrote itself: a wrap-up, a closing tag): its text only."""
        if self.piece is not None:
            self._scan(self.piece(t) or "")

    @property
    def hold(self) -> int:
        """The tail held back now: what could still be a loop's repeats, never more than HOLD_MAX tokens (a whole
        copied block held until it ends was a long silence, then a burst)."""
        return min(self.det.hold, HOLD_MAX)

    def push(self, t: int, written: int | None = None) -> Action | None:
        self.follow(t)
        loop = self.det.push(t, self.in_think)
        if loop is None:
            return None
        where = "thinking" if self.in_think else "answer"
        self.hits[where] += 1
        if where == "thinking":                 # (never STOP while it thinks: that ends with no answer at all)
            kind = PENALTY if self.hits[where] <= self.think_penalties or not self.can_close else CLOSE_THINKING
        else:
            kind = PENALTY if self.hits[where] == 1 and sum(self.hits.values()) < STOP_AFTER else STOP
        act = Action(kind, loop.period, loop.copies, loop.repeats, where, written if written is not None else 0)
        self.events.append(act)
        return act

    def rewind(self, kept: list[int]) -> None:
        """Start again from what is kept (the tokens the client got): the detector and the text's state."""
        self._text_reset()
        piece = self.piece
        if piece is not None and kept:
            joined = "".join(chunk for t in kept if (chunk := piece(t)))
            if joined:
                self._scan(joined)
        self.det.reset(kept)

    def resume(self, kept: list[int], act: Action) -> None:
        """After the repeats were dropped (and the thinking closed): check on from what is kept, with the temporary
        penalty for the next 2 x period + PENALTY_EXTRA tokens."""
        self.det.reset(kept)
        if act.kind != STOP:
            self.window = penalty_window(act.period)
            self.until = len(kept) + 2 * act.period + PENALTY_EXTRA

    def sampling(self, base: Any, written: int, left: int) -> tuple[Any, int]:
        """The sampling for an engine call that starts after `written` tokens, and how many tokens it may write:
        the request's own (and `left`) - unless the temporary penalty runs, which then ends that call where it ends.
        A request's own stronger penalty or longer window stays."""
        if written >= self.until:
            return base, left
        smp = dict(base or {})
        rp = smp.get("repetition_penalty")
        rp = float(rp) if isinstance(rp, (int, float)) and not isinstance(rp, bool) else 1.0
        if not math.isfinite(rp):
            rp = 1.0
        smp["repetition_penalty"] = max(rp, LOOP_PENALTY)
        pln = smp.get("penalty_last_n")
        if not (isinstance(pln, int) and not isinstance(pln, bool) and (pln == -1 or pln >= self.window)):
            smp["penalty_last_n"] = self.window
        if left <= 0:
            return smp, 0
        return smp, max(1, min(left, self.until - written))

    def summary(self) -> list[str]:
        return [a.describe() for a in self.events]


# ------------------------------------------------------------------ never inside a tool call
# A tool call is written as text between the family's markers - `<tool_call>` ... `</tool_call>` (Qwen, GLM), Harmony's
# `to=functions.NAME` ... `<|call|>` - and calls that repeat (three alike in one reply: three files read, three
# commands run) are legitimate: dropping "the repeats" would cut a call in half and hand the client broken JSON.  So a
# loop whose repeated tokens touch a tool call is never cut and never closes the thinking; a loop inside one call's
# own text (a line written again and again) only gets the short repetition penalty, once a call.  Outside tool calls
# nothing changes.
_TOOL_OPEN_SRC = r"<tool_call>|<ernie:tool_call>|<\|content_invoke_tool_(?:json|text)\|>|to=functions\."
_TOOL_CLOSE_SRC = r"</tool_call>|</ernie:tool_call>|<\|end_message\|>|<\|call\|>"
_TOOL_OPEN = re.compile(_TOOL_OPEN_SRC)
_TOOL_CLOSE = re.compile(_TOOL_CLOSE_SRC)
# Pre-compiled combined state regexes: `think` precedes `tool` so ties at equal start() resolve to `think`.
_TOOL_SAFE_PATTERNS = {
    (False, False): re.compile(f"(?P<think>{_THINK_OPEN_SRC})|(?P<tool>{_TOOL_OPEN_SRC})"),
    (False, True): re.compile(f"(?P<think>{_THINK_OPEN_SRC})|(?P<tool>{_TOOL_CLOSE_SRC})"),
    (True, False): re.compile(f"(?P<think>{_THINK_CLOSE_SRC})|(?P<tool>{_TOOL_OPEN_SRC})"),
    (True, True): re.compile(f"(?P<think>{_THINK_CLOSE_SRC})|(?P<tool>{_TOOL_CLOSE_SRC})"),
}


class ToolSafeGuard(LoopGuard):
    """LoopGuard that leaves tool calls alone (it needs `pieces`: without them this is the plain LoopGuard)."""

    def _text_reset(self) -> None:
        super()._text_reset()
        self.in_tool = False
        self.tool_penalised = False             # (the penalty went to this call's loop already)
        self.call_n = 0                         # the tokens written in the tool call now
        self.since_tool = 1 << 60               # the tokens written since the last one in a tool call

    def _scan(self, text: str) -> None:
        if not text:
            return
        buf = self.tail + text
        pos = 0
        if "<" in buf or "to=" in buf:
            in_think = self.in_think
            in_tool = self.in_tool
            patterns = _TOOL_SAFE_PATTERNS
            while True:                         # the thinking's edges and the calls', in the order they come
                m = patterns[(in_think, in_tool)].search(buf, pos)
                if m is None:
                    break
                if m.lastgroup == "tool":
                    in_tool = not in_tool
                    if in_tool:
                        self.tool_penalised, self.call_n = False, 0
                else:
                    in_think = not in_think
                pos = m.end()
            self.in_think = in_think
            self.in_tool = in_tool
        cut = len(buf) - _TAIL
        self.tail = buf[pos if pos > cut else (cut if cut > 0 else 0):]

    def push(self, t: int, written: int | None = None) -> Action | None:
        if self.piece is None:
            return super().push(t, written)
        was = self.in_tool
        act = super().push(t, written)          # (follows the text first: in_tool is this token's)
        inside = was or self.in_tool
        self.since_tool = 0 if inside else self.since_tool + 1
        self.call_n += self.in_tool
        if act is None or (not inside and self.since_tool >= act.drop):
            return act                          # (no loop, or one wholly outside the tool calls: as ever)
        self.events.pop()                       # a loop that touches a tool call: not counted, nothing dropped
        self.hits[act.where] -= 1
        if not self.in_tool or self.tool_penalised or self.call_n < act.period + act.drop:
            return None                         # (a loop of whole calls, or one this call began with: nothing)
        self.tool_penalised = True              # (inside one call's text: only the penalty, the tokens stay)
        act = act._replace(kind=PENALTY, drop=0, where="tool call")
        self.events.append(act)
        return act

    def resume(self, kept: list[int], act: Action) -> None:
        self.since_tool = max(0, self.since_tool - act.drop)
        super().resume(kept, act)


class HeldStream:
    """One engine call's tokens through the guard: iterate it in place of the engine's generator.  It yields the
    heartbeats (None) as they come and the ids that lie before the guard's held tail; a stop id flushes the tail
    before it.  On a loop it yields what is kept of the tail (the repeats not sent yet are dropped) and ends, with the
    action in `act` (`finished` then True: every kept id was taken).  At the engine's end it flushes the tail.
    The engine's generator is not closed here: the caller closes it (its STOP and drain)."""

    def __init__(self, guard: LoopGuard, gen, stop_ids, written: int):
        self.guard, self.gen, self.stop_ids = guard, gen, stop_ids
        self.written = written                  # the reply's tokens before this call (the guard's `at`)
        self.held: deque[int] = deque()
        self.act: Action | None = None
        self.finished = False
        self.draining = False

    def __iter__(self):
        held = self.held
        guard = self.guard
        det = guard.det
        push = guard.push
        append = held.append
        popleft = held.popleft
        stop_ids = self.stop_ids
        for t in self.gen:
            if t is None:
                yield None
                continue
            if t in stop_ids:
                self.draining = True
                yield from self._flush()
                yield t
                continue
            append(t)
            act = push(t, self.written + len(held))
            if act is not None:
                self.act = act
                self.draining = True
                keep_n = max(0, len(held) - act.drop)
                keep = list(islice(held, keep_n))
                held.clear()
                self.written += len(keep)
                yield from keep
                self.finished = True
                return
            hold_limit = det.hold
            if hold_limit > HOLD_MAX:
                hold_limit = HOLD_MAX
            while len(held) > hold_limit:
                self.written += 1
                yield popleft()
        self.draining = True
        yield from self._flush()
        self.finished = True

    def _flush(self):
        if self.held:
            held = list(self.held)
            self.held.clear()
            self.written += len(held)
            yield from held
