# SPDX-FileCopyrightText: 2026 Peasant Smith and the Project Maya contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""Tests for serve/loop_guard.py ported from MistVVK/XeStrata (xe0.2.23-3, HEAD 4fab388).

Covers:
  - LoopDetector periodicity detection and legitimate repetition non-triggering
  - LoopGuard policy escalation (penalty -> stop in answer; penalty -> close_thinking in thinking)
  - Thinking-tag tracking and rewind across Qwen/GLM, ERNIE, Inkling, and Harmony markers
  - ToolSafeGuard protection for repeated whole tool calls vs. inner tool-call loops
  - HeldStream streaming holdback, heartbeat passthrough, stop-id flush, and recovery loop
  - Opt-in default-OFF setting resolution (`loop_guard_enabled`, `think_penalties_setting`)
"""
from __future__ import annotations

import json
import random
import re
import unittest

from serve import loop_guard as LG
from serve.server import IM_END, ByteTokenizer, Detokenizer


class Words:
    """A stand-in for a BPE vocabulary: a word with its leading space, a run of punctuation or of white space."""
    PIECE = re.compile(r" ?\w+| ?[^\w\s]+|\s+")

    def __init__(self):
        self.ids: dict[str, int] = {}

    def __call__(self, text: str) -> list[int]:
        return [self.ids.setdefault(p, len(self.ids)) for p in self.PIECE.findall(text)]


def first_loop(ids):
    det = LG.LoopDetector()
    for i, t in enumerate(ids):
        loop = det.push(t)
        if loop is not None:
            return i, loop
    return None


LONG_BLOCK = " ".join(random.Random(11).choices(
    "check the metric logs then the deploy diff and the gc pauses before the p99 of each host".split(), k=600)) + "\n"

LEGIT = {
    "markdown table": "| id | name | score |\n|---|---|---|\n" + "".join(
        f"| {i} | user{i * 7 % 13} | {(i * 37) % 100} |\n" for i in range(60)),
    "a long block twice": "Draft:\n" + LONG_BLOCK + "Final:\n" + LONG_BLOCK + "Done.",
    "JSON array": json.dumps(list(range(300))),
    "one function name": "".join(f"result = process_item(items[{i}], options)\n" for i in range(80)),
    "similar code lines": "".join(f"    x[{i}] = a[{i}] * w[{i % 4}] + b[{i}];\n" for i in range(64)),
    "a short line three times": "Hello there, world!\n" * 3 + "Done.",
    "a short row of zeros": "board = [" + ", ".join(["0"] * 30) + "]\n",
    "japanese cjk latin mixed": "".join(
        f"ステップ{i}: RX 7800 XT の VRAM 使用量は {i * 128} MiB (ROCm 10.2) です。\n" for i in range(40)
    ),
}


class Detection(unittest.TestCase):
    def test_positions_expire_after_the_longest_possible_period(self):
        det = LG.LoopDetector(p_min=1, p_max=32)
        for t in range(10000):
            det.push(t)
        self.assertLessEqual(sum(map(len, det.seen.values())), 32)
        det.push(9968)  # exactly 32 tokens back still qualifies
        self.assertEqual(det.hold, 1)
        det.reset(iter(range(10000)))
        self.assertEqual(det.hold, 0)
        det.push(9967)  # 33 tokens back does not
        self.assertEqual(det.hold, 0)
        self.assertLessEqual(len(det.seen), 32)

    def test_reset_loads_only_live_positions_without_replaying_detection(self):
        class Counted(LG.LoopDetector):
            pushes = 0

            def push(self, *args, **kwargs):
                self.pushes += 1
                return super().push(*args, **kwargs)

        rng = random.Random(230)
        for width in (1, 8, 32, 67):
            for length in (0, width - 1, width, width + 1, 3 * width, 9 * width):
                history = [rng.randrange(4) for _ in range(length)]
                baseline = LG.LoopDetector(p_min=1, p_max=width, min_span=12)
                for token in history[-3 * width:]:
                    baseline.push(token)
                baseline.hold, baseline.runs = 0, {}
                for source in (history, tuple(history), iter(history)):
                    fast = Counted(p_min=1, p_max=width, min_span=12)
                    fast.pushes = 0
                    fast.reset(source)
                    self.assertEqual(fast.pushes, 0)
                    control = LG.LoopDetector(p_min=1, p_max=width, min_span=12)
                    control.n, control.recent = baseline.n, baseline.recent.copy()
                    control.seen = {k: q.copy() for k, q in baseline.seen.items()}
                    self.assertEqual((fast.n, fast.recent, fast.seen, fast.hold, fast.runs),
                                     (control.n, control.recent, control.seen, 0, {}))
                    for index in range(200):
                        token = rng.randrange(4)
                        self.assertEqual(fast.push(token, index % 2), control.push(token, index % 2))
                        self.assertEqual(fast.hold, control.hold)

    def test_real_loops_fire(self):
        w = Words()
        for name, head, block, n in (("number sequence", "The values are: ", "1017, 245, 26, 100, 47, 187, ", 40),
                                     ("one token", "Result: ", "0 ", 300),
                                     ("a long plan", "Let me plan. ", LONG_BLOCK, 3)):
            with self.subTest(name):
                got = first_loop(w(head) + w(block) * n)
                self.assertIsNotNone(got)
                self.assertGreaterEqual(got[1].repeats + got[1].period, LG.MIN_SPAN)

    def test_legit_repetition_does_not_fire(self):
        for name, text in LEGIT.items():
            with self.subTest(name):
                self.assertIsNone(first_loop(Words()(text)))
                self.assertIsNone(first_loop(list(text.encode())))     # byte by byte, as the tests' tokenizer


class Policy(unittest.TestCase):
    loop = list(range(100, 120)) * 12

    def fire(self, g, ids):
        return next((a for a in (g.push(t) for t in ids) if a is not None), None)

    def test_answer_penalty_then_stop(self):
        g = LG.LoopGuard()
        a = self.fire(g, self.loop)
        self.assertIsNotNone(a)
        self.assertEqual((a.kind, a.where, a.period), (LG.PENALTY, "answer", 20))
        self.assertIn("repeats dropped", a.describe())
        g.resume(list(range(100, 120)), a)
        a2 = self.fire(g, self.loop)
        self.assertIsNotNone(a2)
        self.assertEqual(a2.kind, LG.STOP)
        self.assertEqual(len(g.summary()), 2)

    def test_thinking_penalties_then_close(self):
        g = LG.LoopGuard(in_think=True)
        kinds = []
        for _ in range(4):
            a = self.fire(g, self.loop * 2)
            self.assertIsNotNone(a)
            kinds.append(a.kind)
            if a.kind != LG.PENALTY:
                break
            g.resume([], a)
        self.assertEqual(kinds, [LG.PENALTY] * LG.THINK_PENALTIES + [LG.CLOSE_THINKING])
        # a model whose thinking the server cannot close (Harmony): never closed, never stopped
        g = LG.LoopGuard(in_think=True, can_close=False)
        for _ in range(5):
            a = self.fire(g, self.loop * 2)
            self.assertIsNotNone(a)
            self.assertEqual(a.kind, LG.PENALTY)
            g.resume([], a)

    def test_thinking_penalties_zero_closes_immediately(self):
        g = LG.LoopGuard(in_think=True, think_penalties=0)
        a = self.fire(g, self.loop * 2)
        self.assertIsNotNone(a)
        self.assertEqual(a.kind, LG.CLOSE_THINKING)

    def test_the_thinking_followed_through_the_text(self):
        tok = ByteTokenizer()
        g = LG.LoopGuard(in_think=True, pieces=lambda: Detokenizer(tok).push)
        for t in tok.encode("planning\n</think>\n\n"):
            g.push(t)
        self.assertFalse(g.in_think)
        g.rewind(tok.encode("still planning"))                   # what was kept: back in the thinking
        self.assertTrue(g.in_think)

    def test_never_inside_a_tool_call(self):
        tok = ByteTokenizer()
        call = '<tool_call>\n<function=read>\n<parameter=path>\nsrc/a.py\n</parameter>\n</function>\n</tool_call>\n'
        g = LG.ToolSafeGuard(pieces=lambda: Detokenizer(tok).push)
        self.assertIsNone(self.fire(g, tok.encode(call * 6)))      # whole calls again and again: left alone
        g = LG.ToolSafeGuard(pieces=lambda: Detokenizer(tok).push)
        inner = '<tool_call>\n<function=write>\n<parameter=content>\n' + "0 1 2 3 4 5 6 7 8 9\n" * 30
        a = self.fire(g, tok.encode(inner))
        self.assertIsNotNone(a)
        self.assertEqual((a.kind, a.drop, a.where), (LG.PENALTY, 0, "tool call"))   # a loop in one call: penalty
        self.assertIn("kept whole", a.describe())

    def test_penalty_sampling(self):
        g = LG.LoopGuard()
        a = self.fire(g, self.loop)
        self.assertIsNotNone(a)
        g.resume([1] * 50, a)
        smp, n = g.sampling({"temperature": 0.7, "repetition_penalty": 1.3}, 50, 4000)
        self.assertEqual((smp["repetition_penalty"], smp["penalty_last_n"], smp["temperature"]), (1.3, 128, 0.7))
        self.assertEqual(n, 2 * 20 + LG.PENALTY_EXTRA)
        self.assertEqual(g.sampling({"top_k": 5}, 50 + n, 4000 - n), ({"top_k": 5}, 4000 - n))


class LoopingEngine:
    """Writes `head` and then `block` until its limit; with a repetition penalty (`steered`) or once the prompt holds
    a closed thinking (`</think>`) it writes `answer` and the end of the turn instead."""

    def __init__(self, tok: ByteTokenizer, head: str, block: str, answer: str, steered: bool = True):
        self.tok, self.head, self.block, self.answer, self.steered = tok, head, block, answer, steered
        self.calls: list[tuple[list[int], int, dict]] = []
        self.start: int | None = None

    def generate(self, ids: list[int], max_new: int, sampling: dict | None):
        self.calls.append((list(ids), max_new, dict(sampling or {})))
        if self.start is None:
            self.start = len(ids)
        written = self.tok.decode(ids[self.start:])
        if (self.steered and (sampling or {}).get("repetition_penalty", 1) > 1) or "</think>" in written:
            out = self.tok.encode(self.answer) + self.tok.encode(IM_END, parse_special=True)
        else:
            text = "" if written else self.head
            out = self.tok.encode(text + self.block * 400)
        yield from out[:max_new]


class HeldStreamRecovery(unittest.TestCase):
    block = "Wait, I should check the second step again. "

    def _run_loop(self, engine: LoopingEngine, thinking: bool, guard_on: bool = True, max_new: int = 6000):
        tok = engine.tok
        stop_ids = set(tok.encode(IM_END, parse_special=True))
        prompt = tok.encode(
            "<|im_start|>user\nsolve<|im_end|>\n<|im_start|>assistant\n" + ("<think>\n" if thinking else ""),
            parse_special=True,
        )
        kept: list[int] = []
        guard = (
            LG.ToolSafeGuard(in_think=thinking, pieces=lambda: Detokenizer(tok).push)
            if guard_on
            else None
        )
        counts = {"detected": 0, "penalised": 0, "thinking_closed": 0, "stopped": 0}
        finish = "length"

        while len(kept) < max_new:
            left = max_new - len(kept)
            sampling, budget = guard.sampling({}, len(kept), left) if guard else ({}, left)
            gen = engine.generate(prompt + kept, budget, sampling)
            if guard is None:
                for t in gen:
                    if t in stop_ids:
                        finish = "stop"
                        break
                    kept.append(t)
                break
            stream = LG.HeldStream(guard, gen, stop_ids, len(kept))
            hit_stop = False
            for t in stream:
                if t is None:
                    continue
                if t in stop_ids:
                    hit_stop = True
                    finish = "stop"
                    break
                kept.append(t)
            if hit_stop:
                break
            if stream.act is None:
                if len(kept) < max_new:
                    continue
                break
            act = stream.act
            counts["detected"] += 1
            if act.kind == LG.PENALTY:
                counts["penalised"] += 1
                guard.resume(kept, act)
            elif act.kind == LG.CLOSE_THINKING:
                counts["thinking_closed"] += 1
                close_ids = tok.encode("\n</think>\n\n")
                for cid in close_ids:
                    guard.follow(cid)
                    kept.append(cid)
                guard.resume(kept, act)
            else:
                counts["stopped"] += 1
                finish = "stop"
                break

        text = tok.decode(kept)
        return text, finish, counts

    def test_an_answer_loop_is_steered_out(self):
        engine = LoopingEngine(ByteTokenizer(), "Answer: ", self.block, "The step is right.")
        text, finish, counts = self._run_loop(engine, thinking=False)
        self.assertEqual(finish, "stop")
        self.assertTrue(text.startswith("Answer: " + self.block))
        self.assertTrue(text.endswith("The step is right."))
        self.assertLess(text.count(self.block), 4)
        self.assertEqual(engine.calls[1][2]["repetition_penalty"], LG.LOOP_PENALTY)
        self.assertEqual(counts["penalised"], 1)

    def test_a_loop_that_comes_back_ends_the_answer(self):
        engine = LoopingEngine(ByteTokenizer(), "Answer: ", self.block, "unused", steered=False)
        text, finish, counts = self._run_loop(engine, thinking=False)
        self.assertEqual(finish, "stop")
        self.assertLess(text.count(self.block), 8)
        self.assertEqual(counts["stopped"], 1)

    def test_a_thinking_loop_is_closed_and_answered(self):
        engine = LoopingEngine(ByteTokenizer(), "Let me see. ", self.block, "Four.", steered=False)
        text, finish, counts = self._run_loop(engine, thinking=True)
        self.assertEqual(finish, "stop")
        self.assertTrue(text.endswith("Four."))
        self.assertEqual(counts, {"detected": 3, "penalised": 2, "thinking_closed": 1, "stopped": 0})

    def test_off_is_the_engine_as_it_writes(self):
        engine = LoopingEngine(ByteTokenizer(), "Answer: ", self.block, "unused")
        text, finish, _ = self._run_loop(engine, thinking=False, guard_on=False, max_new=3000)
        self.assertEqual((finish, len(engine.calls)), ("length", 1))
        self.assertEqual(len(text), 3000)

    def test_held_stream_heartbeats_and_stop_flush(self):
        g = LG.LoopGuard()
        tokens = [10, None, 11, 12, 999]
        stream = LG.HeldStream(g, iter(tokens), stop_ids={999}, written=0)
        out = list(stream)
        self.assertEqual(out, [10, None, 11, 12, 999])
        self.assertTrue(stream.finished)
        self.assertIsNone(stream.act)


class Settings(unittest.TestCase):
    def test_opt_in_default_off_semantics(self):
        self.assertFalse(LG.loop_guard_enabled({}, env={}))
        self.assertFalse(LG.loop_guard_enabled(None, env={}))
        self.assertTrue(LG.loop_guard_enabled({"loop_guard": True}, env={}))
        self.assertFalse(LG.loop_guard_enabled({"loop_guard": False}, env={}))
        self.assertTrue(LG.loop_guard_enabled({"loop_guard": False}, env={"XESTRATA_LOOP_GUARD": "1"}))
        self.assertFalse(LG.loop_guard_enabled({"loop_guard": True}, env={"XESTRATA_LOOP_GUARD": "off"}))
        self.assertTrue(LG.loop_guard_enabled({}, env={"STRATA_LOOP_GUARD": "on"}))
        self.assertTrue(
            LG.loop_guard_enabled({}, env={"XESTRATA_LOOP_GUARD": "0", "STRATA_LOOP_GUARD": "1"})
        )

    def test_parse_loop_guard_value_validation(self):
        self.assertIs(LG.parse_loop_guard_value("false"), False)
        self.assertIs(LG.parse_loop_guard_value("true"), True)
        self.assertIs(LG.parse_loop_guard_value(1), True)
        self.assertIs(LG.parse_loop_guard_value(0), False)
        with self.assertRaises(ValueError):
            LG.parse_loop_guard_value("maybe")
        with self.assertRaises(ValueError):
            LG.parse_loop_guard_value(2)

    def test_think_penalties_setting_env_precedence(self):
        self.assertEqual(LG.think_penalties_setting(env={}), LG.THINK_PENALTIES)
        self.assertEqual(LG.think_penalties_setting(env={"STRATA_LOOP_GUARD_THINK_PENALTIES": "3"}), 3)
        self.assertEqual(
            LG.think_penalties_setting(
                env={"XESTRATA_LOOP_GUARD_THINK_PENALTIES": "0", "STRATA_LOOP_GUARD_THINK_PENALTIES": "3"}
            ),
            3,
        )
        self.assertEqual(LG.think_penalties_setting(env={"XESTRATA_LOOP_GUARD_THINK_PENALTIES": "-1"}), LG.THINK_PENALTIES)
        self.assertEqual(LG.think_penalties_setting(env={"XESTRATA_LOOP_GUARD_THINK_PENALTIES": "bad"}), LG.THINK_PENALTIES)


if __name__ == "__main__":
    unittest.main()
