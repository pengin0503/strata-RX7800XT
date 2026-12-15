"""Offline checks for the bundled Node runtime installer."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2].parent / "app" / "desktop" / "scripts"
POWERSHELL = shutil.which("powershell") or shutil.which("pwsh")


class PinTests(unittest.TestCase):
    @unittest.skipUnless((SCRIPTS / "fetch-node.ps1").is_file(), "legacy PowerShell installer is not shipped")
    def test_both_scripts_pin_the_same_windows_digest_and_version(self):
        sh = (SCRIPTS / "fetch-node.sh").read_text()
        ps = (SCRIPTS / "fetch-node.ps1").read_text()
        sh_digest = re.search(r'win-x64\)\s+echo "([0-9a-f]{64})"', sh).group(1)
        ps_digest = re.search(r"\$Expected = '([0-9a-f]{64})'", ps).group(1)
        self.assertEqual(sh_digest, ps_digest)
        self.assertEqual(re.search(r'PINNED_NODE_VERSION="([\d.]+)"', sh).group(1),
                         re.search(r"else \{ '([\d.]+)' \}", ps).group(1))


@unittest.skipUnless(shutil.which("bash"), "bash is not installed")
class ShellTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.scripts = self.root / "scripts"
        self.scripts.mkdir()
        self.script = Path(shutil.copy(SCRIPTS / "fetch-node.sh", self.scripts))
        self.bin = self.root / "bin"
        self.bin.mkdir()
        curl = self.bin / "curl"
        curl.write_text('#!/bin/sh\n: > "$CURL_CALLED"\nprintf "not node" > "$3"\n')
        curl.chmod(0o755)
        self.called = self.root / "curl-called"
        self.env = dict(os.environ, PATH=f"{self.bin}{os.pathsep}{os.environ['PATH']}", CURL_CALLED=str(self.called))
        self.env.pop("STRATA_NODE_VERSION", None)

    def run_installer(self, target):
        return subprocess.run(["bash", str(self.script), "--target", target], env=self.env,
                              capture_output=True, text=True, timeout=15)

    def test_no_digest_means_no_download(self):
        result = self.run_installer("darwin-x64")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.called.exists())

    def test_version_override_without_pinned_hash_does_not_download(self):
        self.env["STRATA_NODE_VERSION"] = "99.0.0"
        result = self.run_installer("linux-x64")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.called.exists())

    def test_wrong_digest_does_not_install(self):
        result = self.run_installer("linux-x64")
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(self.called.exists())
        self.assertIn("REFUSING", result.stderr)
        self.assertFalse((self.root / "src-tauri/resources/node/node").exists())


@unittest.skipUnless(os.name == "nt" and POWERSHELL and (SCRIPTS / "fetch-node.ps1").is_file(),
                     "Windows PowerShell installer not shipped or unsupported")
class PowerShellTests(unittest.TestCase):
    def run_script(self, *args):
        return subprocess.run([POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                               str(SCRIPTS / "fetch-node.ps1"), *args],
                              capture_output=True, text=True, timeout=120)

    def test_a_zip_with_the_wrong_digest_is_refused_and_nothing_is_installed(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "node.zip"
            with zipfile.ZipFile(archive, "w") as bundle:
                bundle.writestr("node-v24.12.0-win-x64/node.exe", b"not node")
            dest = Path(directory) / "out"
            result = self.run_script("-FromFile", str(archive), "-Dest", str(dest))
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertIn("REFUSING", result.stderr)
            self.assertFalse((dest / "node.exe").exists())

    def test_check_reports_a_missing_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_script("-Check", "-Dest", directory)
            self.assertEqual(result.returncode, 1)
            self.assertIn("not installed", result.stderr)


if __name__ == "__main__":
    unittest.main()
