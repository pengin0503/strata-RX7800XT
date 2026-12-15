#!/usr/bin/env python3
"""Unit tests for unified run_context.context_tokens (backported from upstream PR #8118)."""

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "terminal"))

from strata_control import run_context  # noqa: E402


class TestRunContext(unittest.TestCase):
    def test_swift_alias_is_in_place_and_last_value_wins_in_both_spellings(self):
        from strata_cli.launch.runner import apply_choices
        from strata_cli.launch.settings import LaunchSettings

        files = ["--native", "s.gguf", "--ple-gguf", "s.gguf", "--mtp", "draft", "--mtp-draft-vocab", "ids.bin"]
        for flags, expected in ((["--max-ctx", "32768"], ["--max-ctx", "65536"]),
                                (["--max-context", "8192", "--max-ctx=32768"], ["--max-context", "8192", "--max-ctx=65536"]),
                                (["--max-ctx=8192", "--max-context", "32768"], ["--max-ctx=8192", "--max-context", "65536"]),
                                (["--max-ctx", "8192", "--max-ctx", "32768"], ["--max-ctx", "8192", "--max-ctx", "65536"])):
            with self.subTest(flags=flags):
                cfg = {"arch": "qwen4exp_q4_lite", "args": files + flags}
                changed = apply_choices(cfg, LaunchSettings(context=65536))
                self.assertEqual(changed["args"], files + expected)
                self.assertEqual(run_context.context_tokens(changed), 65536)
                self.assertEqual(run_context.context_tokens(cfg), 32768)
                self.assertEqual(cfg["args"], files + flags)

    def test_swift_memory_plans_use_the_same_context_as_control(self):
        from unittest import mock
        from strata_control import autotune, drafting, vram_fit

        args = ["--max-context", "32768", "--max-ctx=65536", "--kv", "int8"]
        cfg = {"arch": "qwen4exp_q4_lite", "args": args}
        with mock.patch.object(autotune.engine_component, "hip_archs_present", return_value=["gfx1101"]):
            ctx = autotune.context_from_config(cfg, engine_backend="hip", opts=autotune.Options(), system={"gpus": []})
        self.assertEqual(ctx.context_tokens, 65536)
        self.assertEqual(drafting.expected_slots(16384, args), drafting.expected_slots(16384, ["--max-context", "65536"]))
        with mock.patch.object(vram_fit, "plan", wraps=vram_fit.plan) as plan:
            vram_fit.fit_start(cfg, args, 16384, "hip")
            self.assertEqual(plan.call_args.args[2], 65536)

    def test_invalid_last_alias_does_not_revive_a_stale_value(self):
        for raw in ("", "oops", "-1", "1" * 5000):
            self.assertIsNone(run_context.context_tokens({"args": ["--max-context", "8192", "--max-ctx=" + raw]}))

    def test_all_four_flags(self):
        for flag in ("--max-context", "--max-ctx", "--ctx", "--context"):
            self.assertEqual(run_context.context_tokens({"args": [flag, "131072"]}), 131072)

    def test_arch_priority(self):
        cfg = {"arch": "hy4-flash", "args": ["--max-context", "32768", "--context", "262144"]}
        self.assertEqual(run_context.context_tokens(cfg), 262144)
        cfg2 = {"arch": "ling32", "args": ["--max-context", "32768", "--ctx", "65536"]}
        self.assertEqual(run_context.context_tokens(cfg2), 65536)
        cfg3 = {"arch": "qwen4exp", "args": ["--max-ctx", "131072"]}
        self.assertEqual(run_context.context_tokens(cfg3), 131072)

    def test_invalid_and_bounds(self):
        self.assertEqual(run_context.context_tokens({"args": ["--max-context", "16777216"]}), 16777216)
        for bad in ("0", "-1", "16777217", "32k", "１３１０７２", ""):
            self.assertIsNone(run_context.context_tokens({"args": ["--max-context", bad]}))
        self.assertIsNone(run_context.context_tokens({"args": ["--max-context"]}))
        self.assertIsNone(run_context.context_tokens({}))
        self.assertIsNone(run_context.context_tokens(None))


if __name__ == "__main__":
    unittest.main()
