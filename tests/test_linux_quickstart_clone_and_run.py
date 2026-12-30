"""Hardware-free unit tests for tools/LINUX-QUICKSTART-CLONE-AND-RUN.sh."""

from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "tools" / "LINUX-QUICKSTART-CLONE-AND-RUN.sh"


class TestLinuxQuickstartCloneAndRun(unittest.TestCase):
    def test_syntax_help_and_dry_run(self) -> None:
        self.assertEqual(subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True).returncode, 0)
        self.assertEqual(subprocess.run(["bash", str(SCRIPT), "--help"], capture_output=True, text=True).returncode, 0)
        r = subprocess.run(["bash", str(SCRIPT), "--dry-run"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("pengin0503/strata-RX7800XT.git", r.stdout)
        self.assertIn('checkout "rx7800xt-opt"', r.stdout)
        self.assertIn("SETUP-LINUX-ZERO-SSD-SYSCTL.sh", r.stdout)
        self.assertIn("agy_priority_pipeline_runner.py", r.stdout)


if __name__ == "__main__":
    unittest.main()
