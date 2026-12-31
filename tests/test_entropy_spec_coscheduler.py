#!/usr/bin/env python3
"""Comprehensive unittest suite for Entropy-Guided Speculative-Thinking Co-Scheduler (EG-STCS)."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
import os
import sys
import unittest

# Ensure repo root is importable regardless of working directory
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from terminal.serve.entropy_spec_coscheduler import (  # noqa: E402
    CoScheduleState,
    CoSchedulerConfig,
    EntropySpecCoScheduler,
    MIN_THINK_MAX_TOKENS,
    ThinkRegime,
    main,
    raw_spec_tok_s,
    run_benchmark_simulation,
    estimate_acceptance_from_entropy,
)


class TestEntropySpecCoScheduler(unittest.TestCase):
    """Verify all EG-STCS invariants, guards, and throughput gains."""

    def test_default_off_opt_in_behavior(self) -> None:
        cfg = CoSchedulerConfig()
        self.assertFalse(cfg.enabled)
        self.assertEqual(cfg.min_think_max_tokens, MIN_THINK_MAX_TOKENS)

        sched = EntropySpecCoScheduler(cfg)
        # Even under high-entropy explore or convergent overthink, default OFF passes fixed K & never fires EAT
        k, eat, state, eff_tps, diag = sched.step(
            entropy_nats=2.4,
            in_think=True,
            token_text="exploring...",
            think_tokens_used=100,
        )
        self.assertEqual(k, cfg.default_fixed_k)
        self.assertFalse(eat)
        self.assertEqual(state, CoScheduleState.EXPLORE_THINK)
        self.assertEqual(eff_tps, 0.0)
        self.assertFalse(diag["enabled"])
        self.assertTrue(diag["passthrough"])

        for i in range(10):
            k2, eat2, _, _, diag2 = sched.step(
                entropy_nats=0.20,
                in_think=True,
                token_text="wait let me double check again",
                decs_nrp_marker=True,
                think_tokens_used=120 + i,
            )
            self.assertEqual(k2, cfg.default_fixed_k)
            self.assertFalse(eat2)
            self.assertTrue(diag2["passthrough"])

    def test_min_think_max_tokens_32768_preservation(self) -> None:
        with self.assertRaises(ValueError):
            CoSchedulerConfig(enabled=True, min_think_max_tokens=16384)
        cfg = CoSchedulerConfig(enabled=True, min_think_max_tokens=32768)
        self.assertEqual(cfg.min_think_max_tokens, 32768)

    def test_high_entropy_explore_think_clamps_k_to_avoid_verify_regression(self) -> None:
        cfg = CoSchedulerConfig(enabled=True, default_fixed_k=4)
        sched = EntropySpecCoScheduler(cfg)

        k, eat, state, eff_tps, diag = sched.step(
            entropy_nats=2.30,
            in_think=True,
            token_text="branching into novel proof strategy",
            think_tokens_used=40,
        )
        self.assertIn(k, (1, 2))
        self.assertFalse(eat)
        self.assertEqual(state, CoScheduleState.EXPLORE_THINK)
        self.assertEqual(eff_tps, 0.0)

        # Verify MLSys 2026 verification-cost regression is genuinely avoided
        alpha = estimate_acceptance_from_entropy(2.30, 0, False)
        clamped_tps = raw_spec_tok_s(k, alpha, cfg, sam_tree_boost=False)
        fixed_k4_tps = raw_spec_tok_s(4, alpha, cfg, sam_tree_boost=False)
        self.assertGreater(clamped_tps, fixed_k4_tps)
        self.assertGreater(diag["verify_cost_regression_avoided_pct"], 0.0)

    def test_convergent_low_entropy_think_triggers_eat(self) -> None:
        cfg = CoSchedulerConfig(enabled=True, converge_min_streak=4, min_think_tokens_before_eat=20)
        sched = EntropySpecCoScheduler(cfg)

        triggered = False
        last_res = None
        for i in range(6):
            last_res = sched.step(
                entropy_nats=0.25,
                in_think=True,
                token_text="wait let me double check that result",
                think_tokens_used=30 + i,
            )
            if last_res.should_trigger_eat:
                triggered = True
                break

        self.assertTrue(triggered)
        assert last_res is not None
        self.assertEqual(last_res.phase_state, CoScheduleState.CONVERGE_THINK)
        self.assertEqual(last_res.k_draft, cfg.converge_k_cap)
        self.assertGreater(last_res.expected_effective_answer_tok_s, 0.0)
        self.assertEqual(last_res.diagnostics["eat_closing_tag"], "</think>")

    def test_vllm_44676_never_fires_eat_inside_unclosed_tool_call(self) -> None:
        cfg = CoSchedulerConfig(enabled=True, converge_min_streak=3, min_think_tokens_before_eat=10)
        sched = EntropySpecCoScheduler(cfg)

        # Open <tool_call> inside <think> without closing </think> (vllm#44676 scenario)
        for i in range(8):
            chunk = '<tool_call>{"name": "run_test", "arguments": {' if i == 0 else '"wait": "double check",'
            k, eat, state, _, diag = sched.step(
                entropy_nats=0.18,
                in_think=True,
                token_text=chunk,
                decs_nrp_marker=True,
                think_tokens_used=50 + i,
            )
            self.assertFalse(eat, "EAT must NEVER fire inside an unclosed <tool_call> (vllm#44676)")
            self.assertEqual(state, CoScheduleState.TOOL_CALL_LOCKED)
            self.assertTrue(diag["tool_call_locked"])
            self.assertTrue(diag["vllm_44676_guard_active"])
            self.assertGreaterEqual(k, cfg.tool_call_k_min)
            self.assertLessEqual(k, cfg.tool_call_k_max)

        # Once </tool_call> closes, lock releases and convergent overthink can safely trigger EAT
        sched.step(
            entropy_nats=0.22,
            in_think=True,
            token_text="}}</tool_call>",
            think_tokens_used=60,
        )
        eat_after_close = False
        for i in range(5):
            res = sched.step(
                entropy_nats=0.22,
                in_think=True,
                token_text="wait let me double check again",
                decs_nrp_marker=True,
                think_tokens_used=61 + i,
            )
            if res.should_trigger_eat:
                eat_after_close = True
                break
        self.assertTrue(eat_after_close)

    def test_answer_code_json_burst_unlocks_high_k_and_auto_sam(self) -> None:
        cfg = CoSchedulerConfig(enabled=True, answer_k_max=5)
        sched = EntropySpecCoScheduler(cfg)

        k, eat, state, eff_tps, diag = sched.step(
            entropy_nats=0.25,
            in_think=False,
            token_text='{"status": "ok", "kernel": "gfx1101_moe_v4"}',
            sam_match_len=6,
            answer_tokens_used=40,
        )
        self.assertFalse(eat)
        self.assertEqual(state, CoScheduleState.ANSWER_BURST)
        self.assertGreaterEqual(k, 4)
        self.assertLessEqual(k, 5)
        self.assertTrue(diag["sam_tree_boost"])
        # Effective answer throughput should significantly exceed 80 tok/s autoregressive baseline
        self.assertGreater(eff_tps, 150.0)

    def test_end_to_end_simulation_exceeds_1_35x_effective_answer_tok_s(self) -> None:
        cfg = CoSchedulerConfig(enabled=True, regime=ThinkRegime.MEDIUM, default_fixed_k=4)
        report = run_benchmark_simulation(cfg)
        agg = report["aggregate"]

        self.assertGreaterEqual(
            agg["speedup_ratio"],
            1.35,
            f"Expected >= 1.35x effective_answer_tok_s speedup, got {agg['speedup_ratio']}x",
        )
        self.assertGreater(agg["eg_stcs_effective_answer_tok_s"], agg["baseline_effective_answer_tok_s"] * 1.35)
        self.assertLess(agg["eg_stcs_total_turn_latency_s"], agg["baseline_total_turn_latency_s"])
        self.assertTrue(agg["all_tool_guards_preserved"])
        self.assertGreater(agg["total_wasted_think_tokens_saved"], 0)

        for w in report["workloads"]:
            self.assertIn(w["eg_stcs"]["explore_k"], (1, 2))
            self.assertGreaterEqual(w["eg_stcs"]["answer_k"], 4)
            self.assertTrue(w["eg_stcs"]["eat_triggered"])
            self.assertTrue(w["eg_stcs"]["tool_guard_preserved"])
            self.assertGreaterEqual(w["speedup_ratio"], 1.35)

    def test_cli_json_output(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--json", "--regime", "medium", "--min-think-max-tokens", "32768"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["min_think_max_tokens"], 32768)
        self.assertGreaterEqual(payload["aggregate"]["speedup_ratio"], 1.35)
        self.assertEqual(len(payload["workloads"]), 4)


class FrequentSuffixIndex(unittest.TestCase):
    def test_window_wrap_activation_deactivation_and_reset(self):
        from terminal.serve.entropy_spec_coscheduler import AutoSAMTracker
        from collections import deque
        import random
        rng = random.Random(801)
        for win in (16, 33, 64, 256):
            for depth in (3, 8, 24):
                tracker = AutoSAMTracker(win, depth)
                hist, recent = deque(maxlen=win), deque(maxlen=16)
                seq = ["common" if i % 2 else f"unique{i}" for i in range(600)]
                seq += [f"uniqueagain{i}" for i in range(600)]
                seq += rng.choices(["common","a","b","c","tail","next"], weights=[20,2,1,2,3,1], k=600)
                for i, tok in enumerate(seq):
                    if i == 900:
                        tracker.reset()
                        hist.clear()
                        recent.clear()
                    words = list(hist)
                    n = len(words)
                    best = 0
                    if n >= 2:
                        for j, v in enumerate(words):
                            if v != tok:
                                continue
                            k = 1
                            while k < min(depth,n) and k <= j and words[j-k] == words[n-k]:
                                k += 1
                            best = max(best,k)
                    recent.append(best)
                    expected = best, sum(x >= 2 for x in recent) / len(recent)
                    self.assertEqual(tracker.observe(tok), expected)
                    hist.append(tok)


if __name__ == "__main__":
    unittest.main()
