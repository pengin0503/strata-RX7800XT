"""Hardware-free unit tests for tools/agy_pr24_readiness_report.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "tools" / "agy_pr24_readiness_report.py"


class TestAgyPr24ReadinessReport(unittest.TestCase):
    def test_checks_current_linux_caps_and_historical_windows_cap_separately(self) -> None:
        from tools.agy_pr24_readiness_report import evaluate_repo

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rules = root / ".agents" / "rules" / "dual-os-invariants.md"
            history = root / "docs" / "NEXT_ACTION_ARCHIVE_2027_01_01.md"
            rules.parent.mkdir(parents=True)
            history.parent.mkdir()

            def checks():
                return {row["name"]: row["passed"] for row in evaluate_repo(root)["details"]}

            linux = "Display 15360 MiB\nHeadless 15872 MiB\n"
            record = "2026-12-07 126.42 161.03 3,904.19"
            rules.write_text(linux)
            history.write_text(record)
            self.assertTrue(checks()["dual_os_invariants"])
            self.assertFalse(checks()["win11_anchors_preserved"])
            history.write_text(record + " STRATA_HIP_SAFE_CAP_MIB=14848")
            self.assertTrue(checks()["win11_anchors_preserved"])
            for damaged in ("15360", "15872"):
                rules.write_text(linux.replace(damaged, "9" + damaged))
                self.assertFalse(checks()["dual_os_invariants"])

    def test_real_repo_is_ready(self) -> None:
        rj = subprocess.run([sys.executable, str(SCRIPT), "--format", "json"], capture_output=True, text=True)
        self.assertEqual(rj.returncode, 0, rj.stdout + rj.stderr)
        data = json.loads(rj.stdout)
        self.assertTrue(data["ready"])
        self.assertEqual(data["checks_passed"], data["checks_total"])

        rm = subprocess.run([sys.executable, str(SCRIPT), "--format", "markdown"], capture_output=True, text=True)
        self.assertEqual(rm.returncode, 0, rm.stderr)
        self.assertIn("READY", rm.stdout)

    def test_broken_repo_returns_exit_2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "AGENTS.md").write_text("x" * 7000, encoding="utf-8")
            (root / "docs").mkdir()
            (root / "docs" / "bad.md").write_text("broken [span_1](start_span) link", encoding="utf-8")
            res = subprocess.run(
                [sys.executable, str(SCRIPT), "--repo-root", str(root), "--format", "json"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 2)
            data = json.loads(res.stdout)
            self.assertFalse(data["ready"])


if __name__ == "__main__":
    unittest.main()
