"""Offline integration tests for the POSIX setup launcher (no model, sudo or network)."""

import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import venv


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux launcher")
class SetupLauncher(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="Strata test ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.terminal = self.root / "terminal"
        self.terminal.mkdir()
        self.launcher = self.root / "setup.sh"
        shutil.copy(Path(__file__).resolve().parents[1] / "setup.sh", self.launcher)
        self.private = self.terminal / ".venv"
        (self.terminal / "setup.py").write_text(
            'import os, sys\n'
            'assert "PYTHONPATH" not in os.environ and "PYTHONHOME" not in os.environ\n'
            'print("setup", repr(sys.argv[1:]))\n'
        )
        self.bin = self.root / "bin"
        self.bin.mkdir()
        # No fallback to real package managers or installers even on a broken launch.
        for cmd in ("sudo", "uv", "python3", "python"):
            self.executable(self.bin / cmd, "exit 45")

    def executable(self, path, body):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(0o755)

    def launch(self, **env):
        return subprocess.run(
            ["sh", str(self.launcher), "--setup", "quoted arg"], cwd=self.root.parent,
            env={"PATH": f"{self.bin}:/usr/bin:/bin", "HOME": str(self.root), **env},
            text=True, capture_output=True, timeout=30,
        )

    def test_existing_venv_avoids_pip_cli_and_isolates_inherited_python(self):
        # Model a pre-0.2.16 checkout: the launcher must relocate .venv once.
        old = self.root / ".venv"
        venv.EnvBuilder(with_pip=False, symlinks=True).create(old)
        pip = next(old.glob("lib/python*/site-packages")) / "pip"
        pip.mkdir()
        (pip / "__init__.py").touch()
        (pip / "__main__.py").write_text('open("pip-started", "w").close()\n')
        for env in ({}, {"PYTHONPATH": "/foreign", "PYTHONHOME": "/missing"}):
            run = self.launch(**env)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("setup ['--setup', 'quoted arg']", run.stdout)
            self.assertTrue((self.private / "pyvenv.cfg").is_file())
            self.assertFalse((self.terminal / "pip-started").exists())

    def test_broken_or_partial_environment_is_not_deleted(self):
        marker = self.private / "installed-wheel"
        self.private.mkdir()
        marker.touch()
        self.executable(self.private / "bin/python", "exit 4")
        run = self.launch()
        self.assertNotEqual(run.returncode, 0)
        self.assertTrue(marker.is_file())
        self.assertIn(".venv", run.stderr)

    @unittest.skipUnless(importlib.util.find_spec("ensurepip"), "Python without bundled pip")
    def test_missing_pip_repaired_offline_in_place(self):
        venv.EnvBuilder(with_pip=False, symlinks=True).create(self.private)
        marker = self.private / "installed-wheel"
        marker.touch()
        run = self.launch(PIP_NO_INDEX="1")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertTrue(marker.is_file())
        self.assertTrue(list(self.private.glob("lib/python*/site-packages/pip/__main__.py")))

    def test_failed_first_creation_does_not_destroy_partial_files(self):
        self.executable(self.bin / "python3", """
if [ "$1" = -c ]; then exit 0; fi
mkdir -p .venv
touch .venv/diagnostics
exit 1
""")
        self.assertNotEqual(self.launch().returncode, 0)
        self.assertTrue((self.private / "diagnostics").is_file())

    def test_bundled_python_still_wins(self):
        self.executable(self.terminal / "python/bin/python3", 'echo "bundled: $*"; exit 9')
        run = self.launch()
        self.assertEqual(run.returncode, 9)
        self.assertIn("bundled: setup.py --setup quoted arg", run.stdout)
        self.assertFalse(self.private.exists())


if __name__ == "__main__":
    unittest.main()
