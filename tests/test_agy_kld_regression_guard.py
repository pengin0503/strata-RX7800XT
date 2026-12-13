"""Hardware-free unit tests for tools/agy_kld_regression_guard.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "tools" / "agy_kld_regression_guard.py"


class TestAgyKldRegressionGuard(unittest.TestCase):
    def _run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, check=False)

    def test_pass_and_warn_pass(self) -> None:
        p = self._run("--kld", "0.0012", "--needle-passed", "3", "--needle-total", "3", "--swap-in-delta", "0", "--swap-out-delta", "0", "--format", "json")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout)["verdict"], "PASS")

        w = self._run("--kld", "0.005", "--needle-passed", "3", "--needle-total", "3", "--swap-in-delta", "0", "--swap-out-delta", "0", "--format", "json")
        self.assertEqual(w.returncode, 0, w.stderr)
        self.assertEqual(json.loads(w.stdout)["verdict"], "WARN_PASS")

    def test_reject_cases(self) -> None:
        self.assertEqual(self._run("--kld", "0.0061", "--needle-passed", "3").returncode, 2)
        self.assertEqual(self._run("--kld", "0.001", "--needle-passed", "2", "--needle-total", "3").returncode, 2)
        self.assertEqual(self._run("--kld", "0.001", "--swap-in-delta", "1").returncode, 2)
        self.assertEqual(self._run("--kld", "0.001", "--ppl-delta-pct", "2.1").returncode, 2)

    def test_missing_evidence_and_hard_ceiling(self) -> None:
        evidence = ("--needle-passed", "3", "--swap-in-delta", "0", "--swap-out-delta", "0")
        self.assertEqual(self._run(*evidence).returncode, 2)
        self.assertEqual(self._run("--kld", "0.001").returncode, 2)
        self.assertEqual(self._run("--kld", "0.007", "--max-kld", "0.01", *evidence).returncode, 2)
        self.assertEqual(self._run("--kld", "0.001", "--needle-passed", "1", "--needle-total", "1", "--swap-in-delta", "0", "--swap-out-delta", "0").returncode, 2)

    def test_batch_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "batch.jsonl"
            f.write_text(
                json.dumps({"kld": 0.001, "needle_passed": 3, "needle_total": 3, "context_len": "96k", "swap_in_delta": 0, "swap_out_delta": 0}) + "\n"
                + json.dumps({"kld": 0.008, "needle_passed": 3, "needle_total": 3, "context_len": "256k", "swap_in_delta": 0, "swap_out_delta": 0}) + "\n",
                encoding="utf-8",
            )
            res = self._run("--input", str(f), "--format", "json")
            self.assertEqual(res.returncode, 2)
            self.assertEqual(json.loads(res.stdout)["verdict"], "REJECT")


if __name__ == "__main__":
    unittest.main()
