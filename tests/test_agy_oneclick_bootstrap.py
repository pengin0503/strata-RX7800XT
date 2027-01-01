#!/usr/bin/env python3
"""Hardware-free, CI-safe unittest suite for tools/AGY-LINUX-ONECLICK-BOOTSTRAP.sh."""

from __future__ import annotations

import sys
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
BOOTSTRAP_SCRIPT = REPO_ROOT / "tools" / "AGY-LINUX-ONECLICK-BOOTSTRAP.sh"
POINTER_START = "<!-- STRATA-RX7800XT-POINTER-START -->"
POINTER_END = "<!-- STRATA-RX7800XT-POINTER-END -->"


class TestAgyOneclickBootstrap(unittest.TestCase):
    """Tests for tools/AGY-LINUX-ONECLICK-BOOTSTRAP.sh."""

    def _run_bootstrap(self, *args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(BOOTSTRAP_SCRIPT), *args],
            cwd=str(cwd or REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )

    def test_01_bash_syntax_check(self) -> None:
        """bash -n tools/AGY-LINUX-ONECLICK-BOOTSTRAP.sh passes."""
        self.assertTrue(BOOTSTRAP_SCRIPT.is_file(), f"Missing script: {BOOTSTRAP_SCRIPT}")
        result = subprocess.run(
            ["bash", "-n", str(BOOTSTRAP_SCRIPT)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            result.returncode,
            0,
            f"bash -n failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}",
        )

    def test_02_help_documents_required_flags(self) -> None:
        """--help exits 0 and documents --dry-run, --apply, --home-dir, --repo-dir."""
        result = self._run_bootstrap("--help")
        self.assertEqual(
            result.returncode,
            0,
            f"--help failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}",
        )
        for flag in ("--dry-run", "--apply", "--home-dir", "--repo-dir", "--handoff-path"):
            self.assertIn(flag, result.stdout, f"Missing {flag} in --help output")

    def test_03_default_dry_run_is_readonly_and_ci_safe(self) -> None:
        """Default --dry-run exits 0 in hardware-free CI without modifying files."""
        with tempfile.TemporaryDirectory(prefix="strata_bootstrap_dryrun_") as tmp:
            tmp_path = Path(tmp)
            fake_home = tmp_path / "home"
            fake_home.mkdir()
            handoff_path = tmp_path / "handoff.md"

            result = self._run_bootstrap(
                "--home-dir",
                str(fake_home),
                "--handoff-path",
                str(handoff_path),
            )
            self.assertEqual(
                result.returncode,
                0,
                f"Default --dry-run failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}",
            )

            self.assertFalse(
                (fake_home / ".gemini" / "AGENTS.md").exists(),
                "Dry-run must not create ~/.gemini/AGENTS.md",
            )
            self.assertFalse(
                handoff_path.exists(),
                "Dry-run must not create handoff file",
            )

            output = result.stdout
            self.assertIn("bash tools/SETUP-AGY-LINUX.sh --print-prompt", output)
            self.assertIn("amdgpu-install", output)
            self.assertIn("/mnt/win-k-models", output)
            self.assertIn("[DRY-RUN]", output)

    def test_04_apply_creates_pointer_and_handoff_idempotently(self) -> None:
        """--apply creates <tmp>/.gemini/AGENTS.md and <tmp>/handoff.md and is idempotent."""
        with tempfile.TemporaryDirectory(prefix="strata_bootstrap_apply_") as tmp:
            tmp_path = Path(tmp)
            fake_home = tmp_path / "home"
            fake_home.mkdir()
            handoff_path = tmp_path / "handoff.md"

            # --apply chmods *all* matching scripts. Isolate the repo too,
            # not just HOME and the handoff, and exercise that side effect.
            repo = tmp_path / "isolated clone"
            tools = repo / "tools"
            tools.mkdir(parents=True)
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from next_action_fixture import make
            make(repo)
            for filename in ("SETUP-AGY-LINUX.sh", "agy_context_pack.py", "next_action.py", "check_links.py", "doc_pages.py"):
                shutil.copyfile(REPO_ROOT / "tools" / filename, tools / filename)
            probe = tools / "AGY-VERIFY-RX7800XT-LINUX.sh"
            probe.touch(mode=0o644)
            args = ("--apply", "--repo-dir", str(repo), "--home-dir", str(fake_home),
                    "--handoff-path", str(handoff_path))
            first = self._run_bootstrap(*args)
            self.assertEqual(
                first.returncode,
                0,
                f"First --apply failed:\nSTDOUT:\n{first.stdout}\nSTDERR:\n{first.stderr}",
            )

            agents_md = fake_home / ".gemini" / "AGENTS.md"
            self.assertTrue(agents_md.is_file(), f"Expected {agents_md} to be created")
            self.assertTrue(handoff_path.is_file(), f"Expected {handoff_path} to be created")

            agents_text_1 = agents_md.read_text(encoding="utf-8")
            self.assertIn(POINTER_START, agents_text_1)
            self.assertIn(POINTER_END, agents_text_1)
            self.assertIn(str(repo.resolve()), agents_text_1)
            self.assertTrue(probe.stat().st_mode & stat.S_IXUSR)
            self.assertEqual(agents_text_1.count(POINTER_START), 1)
            self.assertEqual(agents_text_1.count(POINTER_END), 1)

            handoff_text_1 = handoff_path.read_text(encoding="utf-8")
            self.assertIn("# AGY Last Handoff", handoff_text_1)

            second = self._run_bootstrap(*args)
            self.assertEqual(
                second.returncode,
                0,
                f"Second --apply failed:\nSTDOUT:\n{second.stdout}\nSTDERR:\n{second.stderr}",
            )

            agents_text_2 = agents_md.read_text(encoding="utf-8")
            self.assertEqual(
                agents_text_1,
                agents_text_2,
                "~/.gemini/AGENTS.md must be identical across repeated --apply runs",
            )
            self.assertEqual(agents_text_2.count(POINTER_START), 1)
            self.assertEqual(agents_text_2.count(POINTER_END), 1)

            handoff_text_2 = handoff_path.read_text(encoding="utf-8")
            self.assertEqual(handoff_text_2.count("# AGY Last Handoff"), 1)

    def test_05_headless_detector_json_integration_in_custom_repo_dir(self) -> None:
        """Reports linux-headless (15872 MiB) and linux-display (15360 MiB) when detector is present."""
        with tempfile.TemporaryDirectory(prefix="strata_bootstrap_detect_") as tmp:
            fake_repo = Path(tmp) / "custom-strata-clone"
            tools_dir = fake_repo / "tools"
            tools_dir.mkdir(parents=True)

            real_setup = REPO_ROOT / "tools" / "SETUP-AGY-LINUX.sh"
            if real_setup.is_file():
                shutil.copy2(real_setup, tools_dir / "SETUP-AGY-LINUX.sh")

            detector = tools_dir / "DETECT-GFX1101-HEADLESS-LINUX.sh"

            detector.write_text(
                '#!/usr/bin/env bash\necho \'{"profile": "linux-headless", "safe_cap_mib": 15872}\'\n',
                encoding="utf-8",
            )
            detector.chmod(detector.stat().st_mode | stat.S_IXUSR)

            res_headless = self._run_bootstrap("--dry-run", "--repo-dir", str(fake_repo))
            self.assertEqual(res_headless.returncode, 0, res_headless.stderr)
            self.assertIn("linux-headless", res_headless.stdout)
            self.assertIn("15872 MiB", res_headless.stdout)

            detector.write_text(
                '#!/usr/bin/env bash\necho \'{"profile": "linux-display", "safe_cap_mib": 15360}\'\n',
                encoding="utf-8",
            )
            res_display = self._run_bootstrap("--dry-run", "--repo-dir", str(fake_repo))
            self.assertEqual(res_display.returncode, 0, res_display.stderr)
            self.assertIn("linux-display", res_display.stdout)
            self.assertIn("15360 MiB", res_display.stdout)


if __name__ == "__main__":
    unittest.main()
