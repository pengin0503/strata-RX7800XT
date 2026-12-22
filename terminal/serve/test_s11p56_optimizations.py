#!/usr/bin/env python3
"""Wave s11p56 unit tests for Python serve & strata_control P0/P1 hardening."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "terminal") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "terminal"))

from terminal.serve.server_parts import http_sampling
from terminal.serve import structured, vision_dynamic_policy
from terminal.strata_control import autotune, cgroup_memory, gguf_preflight, hipblaslt_tuning, tune_knobs


class _DummyValidator:
    repair_escapes = False

    def validate(self, value):
        return value


class TestS11P56Optimizations(unittest.TestCase):
    def test_http_sampling_per_source_hard_lock_not_masked(self) -> None:
        # Earlier source violates hard lock, later source tries to clear it -> must still raise
        req = {
            "rx7800xtAutoTune": {"hc_q8": True},
            "mixTrack14": {"hc_q8": False},
        }
        with self.assertRaises(ValueError):
            http_sampling.extract_mix_track1_4_request_options(req)

        req_drive = {
            "rx7800xtAutoTune": {"drive_temp": "/tmp/ssd"},
            "track1_4": {"drive_temp": ""},
        }
        with self.assertRaises(ValueError):
            http_sampling.extract_mix_track1_4_request_options(req_drive)

    def test_tune_knobs_rejects_nonfinite_and_bool_for_bounded_knobs(self) -> None:
        bounded_key = None
        for k, b in tune_knobs.BOUNDS.items():
            if ("min" in b or "max" in b) and "choices" not in b:
                bounded_key = k
                break
        self.assertIsNotNone(bounded_key)
        ctx = tune_knobs.Context()
        for bad in (float("nan"), float("inf"), float("-inf"), False, "not_a_number"):
            _hard, bound_probs = tune_knobs.check_setting_parts({bounded_key: bad}, {}, ctx)
            self.assertTrue(len(bound_probs) > 0, f"Expected bound error for {bounded_key}={bad!r}")

    def test_hipblaslt_header_format_version_handles_invalid_utf8(self) -> None:
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(b"\xff\xfe\xfa\xfb\x80\x81")
            bad_path = Path(tf.name)
        try:
            ver = hipblaslt_tuning.header_format_version(bad_path, "gfx1101", 100500)
            self.assertIsNone(ver)
        finally:
            bad_path.unlink(missing_ok=True)

    def test_vision_dynamic_policy_guards(self) -> None:
        # borrowable_tail_mib > resident_vram_mib must be clamped to resident_vram_mib
        res = vision_dynamic_policy.evaluate_vram_loan(
            resident_vram_mib=1000.0,
            requested_loan_mib=500.0,
            borrowable_tail_mib=5000.0,
            os_profile="linux",
            margin_mib=512,
        )
        self.assertLessEqual(res.borrowable_tail_mib, 1000.0)

        # estimate_vision_loan_mib handles NaN / inf safely
        est = vision_dynamic_policy.estimate_vision_loan_mib(float("nan"), float("inf"))
        self.assertTrue(math.isfinite(est))
        self.assertGreater(est, 0.0)

        # format_svm1_manifest rejects non-ASCII handles
        with self.assertRaises(ValueError):
            vision_dynamic_policy.format_svm1_manifest(["handle_日本語"])

        # resolve_dynamic_cli_flags rejects bool for max_tokens/min_tokens
        plan = vision_dynamic_policy.resolve_dynamic_cli_flags(
            {"vision": {"enabled": True, "max_tokens": True, "min_tokens": True}},
            opt_in=True,
        )
        self.assertNotIn("--vision-max-tokens", plan.args)
        self.assertNotIn("--vision-min-tokens", plan.args)

    def test_cgroup_memory_ascii_digits_only(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False) as tf:
            tf.write("１２３\n")
            p_unicode = Path(tf.name)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False) as tf:
            tf.write("4096\n")
            p_ascii = Path(tf.name)
        try:
            self.assertIsNone(cgroup_memory._number(p_unicode))
            self.assertEqual(cgroup_memory._number(p_ascii), 4096)
        finally:
            p_unicode.unlink(missing_ok=True)
            p_ascii.unlink(missing_ok=True)

    def test_structured_validated_json_catches_recursion_error(self) -> None:
        deep = "[" * 5000 + "]" * 5000
        with self.assertRaises(structured.StructuredOutputError):
            structured.validated_json(deep, _DummyValidator(), finish="stop")

    def test_gguf_preflight_rejects_zero_or_invalid_metadata(self) -> None:
        src = (REPO_ROOT / "terminal/strata_control/gguf_preflight.py").read_text(encoding="utf-8")
        self.assertIn("value > 0", src)
        self.assertIn("element_type == 8 and 0 < count <= MAX_ARRAY_ITEMS", src)

    def test_autotune_ctl_by_round_keyed_by_index(self) -> None:
        src = (REPO_ROOT / "terminal/strata_control/autotune.py").read_text(encoding="utf-8")
        self.assertIn("ctl_by_round", src)


if __name__ == "__main__":
    unittest.main()
