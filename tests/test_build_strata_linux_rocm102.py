"""Hardware-free unit tests for tools/BUILD-STRATA-LINUX-ROCM102.sh."""

from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "tools" / "BUILD-STRATA-LINUX-ROCM102.sh"


class TestBuildStrataLinuxRocm102(unittest.TestCase):
    def test_syntax_help_and_dry_run(self) -> None:
        self.assertEqual(subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True).returncode, 0)
        self.assertEqual(subprocess.run(["bash", str(SCRIPT), "--help"], capture_output=True, text=True).returncode, 0)
        r = subprocess.run(["bash", str(SCRIPT), "--dry-run", "--clean"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("DAMDGPU_TARGETS=gfx1101", r.stdout)
        self.assertIn("DSTRATA_ENABLE_CUDA=OFF", r.stdout)
        self.assertIn("DSTRATA_ENABLE_HIP=ON", r.stdout)
        self.assertIn("DCMAKE_HIP_ARCHITECTURES=gfx1101", r.stdout)


if __name__ == "__main__":
    unittest.main()
