#!/usr/bin/env python3
"""Hardware-free, CI-safe unittest suite for tools/agy_dead_end_checker.py."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import agy_dead_end_checker as checker  # noqa: E402


class TestAgyDeadEndChecker(unittest.TestCase):
    """Verify dead-end classification, OS scoping, ledger scanning, and CLI."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.empty_repo = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _run_cli(self, *args: str) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = checker.main(["--repo", str(self.empty_repo), *args])
        return code, buf.getvalue()

    def test_gpu_max_hw_queues_nogo_all_oses(self) -> None:
        for os_tag in ("win11", "linux-headless"):
            with self.subTest(os_tag=os_tag):
                code, out = self._run_cli(
                    "--target", "GPU_MAX_HW_QUEUES=1", "--os", os_tag
                )
                self.assertEqual(code, 2)
                lines = out.strip().splitlines()
                self.assertEqual(len(lines), 3)
                self.assertEqual(
                    lines[0], f"Target: GPU_MAX_HW_QUEUES=1 on {os_tag}"
                )
                self.assertTrue(lines[1].startswith("Prior Evidence: "))
                self.assertTrue(lines[2].startswith("Verdict: NO-GO \u2014 "))

    def test_hc_q8_and_kv_fp8_nogo_on_linux_headless(self) -> None:
        for target in ("STRATA_HC_Q8=1", "STRATA_KV_FP8=1"):
            with self.subTest(target=target):
                code, out = self._run_cli(
                    "--target", target, "--os", "linux-headless"
                )
                self.assertEqual(code, 2)
                self.assertIn("Verdict: NO-GO \u2014 ", out)

    def test_hip_graph_os_specific_verdicts(self) -> None:
        code_win, out_win = self._run_cli(
            "--target", "STRATA_HIP_GRAPH=1", "--os", "win11"
        )
        self.assertEqual(code_win, 2)
        self.assertIn("Verdict: NO-GO \u2014 ", out_win)

        for linux_os in ("linux-headless", "linux-display"):
            with self.subTest(os_tag=linux_os):
                code_lin, out_lin = self._run_cli(
                    "--target", "STRATA_HIP_GRAPH=1", "--os", linux_os
                )
                self.assertEqual(code_lin, 0)
                self.assertIn("Verdict: CONDITIONAL-GO \u2014 ", out_lin)
                self.assertIn("Linux KFD", out_lin)

    def test_redesigned_precision_experiment_is_conditional(self) -> None:
        code, out = self._run_cli("--idea", "STRATA_KV_FP8=1", "--changed-mechanism",
                                  "Per-head scaling with FP16 outlier fallback")
        self.assertEqual(code, 0)
        self.assertIn("CONDITIONAL-GO", out)
        self.assertIn("Per-head scaling", out)

    def test_changed_mechanism_does_not_override_queue_safety(self) -> None:
        code, out = self._run_cli("--target", "GPU_MAX_HW_QUEUES=6",
                                  "--changed-mechanism", "New scheduler")
        self.assertEqual(code, 2)
        self.assertIn("NO-GO", out)

    def test_new_candidate_is_go(self) -> None:
        code, out = self._run_cli(
            "--target", "STRATA_GDN_FUSE_V2=1", "--os", "linux-headless"
        )
        self.assertEqual(code, 0)
        lines = out.strip().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertEqual(
            lines[0], "Target: STRATA_GDN_FUSE_V2=1 on linux-headless"
        )
        self.assertTrue(lines[1].startswith("Prior Evidence: "))
        self.assertTrue(lines[2].startswith("Verdict: GO \u2014 "))

    def test_json_output_schema(self) -> None:
        code, out = self._run_cli(
            "--target", "STRATA_HIP_GRAPH=1", "--os", "linux-headless", "--json"
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        for required_key in (
            "verdict",
            "os_tag",
            "prior_evidence",
            "rationale",
        ):
            self.assertIn(required_key, payload)
            self.assertIsInstance(payload[required_key], str)
            self.assertTrue(payload[required_key].strip())

        self.assertEqual(payload["verdict"], "CONDITIONAL-GO")
        self.assertEqual(payload["os_tag"], "linux-headless")

    def test_additional_permanent_dead_ends(self) -> None:
        permanent_targets = (
            "GPU_MAX_HW_QUEUES=6",
            "STRATA_L2_PF=2",
            "STRATA_QSA_SEL_BATCH=64",
            "MAX_T=8",
            "lm_head_lora_proj_b_kernel MAX_T=8",
            "global LDS-staged MoE",
        )
        for target in permanent_targets:
            with self.subTest(target=target):
                code, out = self._run_cli(
                    "--target", target, "--os", "linux-headless"
                )
                self.assertEqual(code, 2)
                self.assertIn("Verdict: NO-GO \u2014 ", out)

    def test_no_fail_on_nogo_returns_zero(self) -> None:
        code, out = self._run_cli(
            "--target",
            "STRATA_KV_FP8=1",
            "--os",
            "linux-headless",
            "--no-fail-on-nogo",
        )
        self.assertEqual(code, 0)
        self.assertIn("Verdict: NO-GO \u2014 ", out)

    def test_ledger_scan_graceful_and_detects_hits(self) -> None:
        docs_dir = self.empty_repo / "docs"
        tools_dir = self.empty_repo / "tools"
        docs_dir.mkdir(parents=True)
        tools_dir.mkdir(parents=True)

        (docs_dir / "RX7800XT_MEASURED_LEDGER.md").write_text(
            "# Measured Ledger\n- STRATA_CUSTOM_EXP=1: +0.2% neutral on decode\n",
            encoding="utf-8",
        )
        (tools_dir / "agy_kld_gate_ledger.py").write_text(
            'ENTRIES = [{"flag": "STRATA_CUSTOM_EXP", "kld": 0.0012}]\n',
            encoding="utf-8",
        )

        code, out = self._run_cli(
            "--target", "STRATA_CUSTOM_EXP=1", "--os", "linux-headless", "--json"
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["verdict"], "CONDITIONAL-GO")
        self.assertEqual(len(payload["ledger_hits"]), 2)

    def test_cli_subprocess_invocation(self) -> None:
        script_path = TOOLS_DIR / "agy_dead_end_checker.py"
        proc = subprocess.run(
            [
                sys.executable,
                str(script_path),
                "--target",
                "STRATA_GDN_FUSE_V2=1",
                "--repo",
                str(self.empty_repo),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("Verdict: GO \u2014 ", proc.stdout)


if __name__ == "__main__":
    unittest.main()
