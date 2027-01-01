#!/usr/bin/env python3
"""Wave s11p54 Python optimization & safety invariant tests."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

_TERMINAL_DIR = Path(__file__).resolve().parents[1]
if str(_TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(_TERMINAL_DIR))

from strata_control import conversation_cache_size as ccs
from strata_control import hipblaslt_tuning as hlt
from serve import vram_ledger
from serve import vision_dynamic_policy as vdp
from serve import entropy_spec_coscheduler as esc
from serve.server_parts import http_sampling as hs
from serve.server_parts import engines as eng


class TestS11P54Optimizations(unittest.TestCase):
    def test_conversation_cache_split_gguf_and_equals_flags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p1 = d / "model-00001-of-00002.gguf"
            p2 = d / "model-00002-of-00002.gguf"
            p1.write_bytes(b"a" * (2 * 1024 * 1024))
            p2.write_bytes(b"b" * (3 * 1024 * 1024))
            mib = ccs.model_mib([f"--native={p1}"])
            self.assertAlmostEqual(mib, 5.0, places=3)
        self.assertFalse(ccs.wanted(["--conversation-cache-mib=4096"]))
        self.assertIsNone(ccs.budget_mib(float("nan"), 64000.0, 1000.0))
        self.assertIsNone(ccs.budget_mib(64000.0, float("inf"), 1000.0))

    def test_hipblaslt_tuning_respects_cfg_env_off(self) -> None:
        cfg = {"env": {"STRATA_HIPBLASLT_TABLE": "off"}}
        self.assertEqual(hlt.mode(environ={}, cfg=cfg), "off")
        cfg_on = {"env": {"STRATA_HIPBLASLT_TABLE": "on"}}
        self.assertEqual(hlt.mode(environ={}, cfg=cfg_on), "on")

    def test_vram_ledger_nan_margin_safe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            led = vram_ledger.Ledger("s11p54_test", margin_mib=float("nan"), folder=td)
            self.assertIsNone(led.margin_mib)
            led2 = vram_ledger.Ledger("s11p54_test2", margin_mib=float("inf"), folder=td)
            self.assertIsNone(led2.margin_mib)

    def test_http_sampling_int64_and_f32_caps(self) -> None:
        huge_int = (1 << 63)
        with self.assertRaises(ValueError):
            hs.clean_shared_defaults({"reasoning_budget_tokens": huge_int})
        with self.assertRaises(SystemExit):
            hs.sampling_defaults_from_config({"sampling": {"penalty_last_n": huge_int}})
        for seed in (huge_int, (1 << 64) - 1):
            self.assertEqual(hs.sampling_defaults_from_config({"sampling": {"seed": seed}})["seed"], seed)
        with self.assertRaises(SystemExit):
            hs.sampling_defaults_from_config({"sampling": {"seed": 1 << 64}})
        with self.assertRaises(SystemExit):
            hs.sampling_defaults_from_config({"sampling": {"temperature": 1e300}})
        with self.assertRaises(ValueError):
            hs.check_request_sampling({"temperature": 1e300})

    def test_vision_dynamic_policy_guards(self) -> None:
        with self.assertRaises(ValueError):
            vdp.resolve_vision_budget(None, True, "dynamic", 32768)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            vdp.resolve_vision_budget(None, float("nan"), "dynamic", 32768)  # type: ignore[arg-type]
        budget = vdp.evaluate_vram_loan(
            resident_vram_mib=1000.0,
            requested_loan_mib=500.0,
            borrowable_tail_mib=0.0,
            os_profile="ubuntu_2404_display",
            margin_mib=999999,
        )
        self.assertEqual(budget.usable_ceiling_mib, 0)
        self.assertFalse(budget.can_loan)

    def test_entropy_spec_coscheduler_guards(self) -> None:
        with self.assertRaises(ValueError):
            esc.CoSchedulerConfig(sam_draft_cost_discount=1.5)
        with self.assertRaises(ValueError):
            esc.CoSchedulerConfig(explore_entropy_threshold=0.3, converge_entropy_threshold=0.9)
        sched = esc.EntropySpecCoScheduler(esc.CoSchedulerConfig(enabled=True))
        res = sched.step(entropy_nats=0.2, in_think=True, token_text="<tool_call>")
        self.assertEqual(res.phase_state, esc.CoScheduleState.TOOL_CALL_LOCKED)
        self.assertEqual(res.expected_effective_answer_tok_s, 0.0)
        # simulate_turn preserves custom fields via dataclasses.replace
        cfg_off = esc.CoSchedulerConfig(enabled=False, base_decode_ms=20.0)
        sim = esc.simulate_turn(esc.TurnWorkload(name="t", explore_think_tokens=30, converge_overthink_tokens=20, answer_tokens=40), cfg_off)
        self.assertIn("eg_stcs", sim)

    def test_engines_parallel_args_trailing_batch_flag(self) -> None:
        args = ["--batch"]
        eng.parallel_args({"split_engine_note": True, "parallel": 2}, args)
        self.assertEqual(args, ["--batch", "2"])


if __name__ == "__main__":
    unittest.main()
