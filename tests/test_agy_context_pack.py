"""Hardware-free, CI-safe unittest suite for tools/agy_context_pack.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "tools" / "agy_context_pack.py"

sys.path.insert(0, str(REPO_ROOT / "tools"))
import agy_context_pack as acp  # noqa: E402


class TestAgyContextPack(unittest.TestCase):
    """Tests for tools/agy_context_pack.py (stdlib-only, 100% hardware-free)."""

    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT_PATH), *args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )

    def test_os_profile_separation(self) -> None:
        win11 = acp.detect_os_profile("win11")
        self.assertEqual(win11["safe_cap_mib"], 14848)
        self.assertEqual(win11["hip_graph"], "0")
        self.assertTrue(win11["simulated"])

        linux_disp = acp.detect_os_profile("linux-display")
        self.assertEqual(linux_disp["safe_cap_mib"], 15360)
        self.assertIn("opt-in", linux_disp["hip_graph"])

        linux_head = acp.detect_os_profile("linux-headless")
        self.assertEqual(linux_head["safe_cap_mib"], 15872)
        self.assertIn("opt-in", linux_head["hip_graph"])

    def test_compact_output_structure_and_budget(self) -> None:
        proc = self._run_cli("--compact", "--simulate-os", "linux-display")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = proc.stdout
        for heading in (
            "## OS Profile",
            "## Hard Invariants",
            "## Next Action Queue",
            "## Available Skills",
        ):
            self.assertIn(heading, out)
        self.assertIn("15360", out)
        self.assertLess(len(out), 8000, f"Compact output too long: {len(out)} chars")

    def test_json_output_valid_schema(self) -> None:
        proc = self._run_cli("--json", "--simulate-os", "linux-headless")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        for key in ("os_profile", "invariants", "git", "skills", "next_actions"):
            self.assertIn(key, data)
        self.assertEqual(data["os_profile"]["safe_cap_mib"], 15872)

    def test_write_handoff_to_temp_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            handoff_path = Path(tmpdir) / "AGY_LAST_HANDOFF.md"
            proc = self._run_cli(
                "--write-handoff",
                "--handoff-path",
                str(handoff_path),
                "--simulate-os",
                "win11",
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(handoff_path.is_file())
            text = handoff_path.read_text(encoding="utf-8")
            self.assertIn("# AGY Last Handoff", text)
            self.assertIn("STRATA_HIP_SAFE_CAP_MIB=14848", text)
            self.assertIn("## Hard Invariants", text)

    def test_parse_synthetic_repo_docs_and_skills(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_repo = Path(tmpdir)
            (fake_repo / "docs").mkdir(parents=True)
            (fake_repo / "docs" / "NEXT_ACTION.md").write_text(
                "# Next Action\n"
                "## Current Records\n"
                "- 32K decode ja: 126.42 tok/s\n"
                "## Next Action Queue\n"
                "- Test STRATA_HIP_GRAPH=1 on Linux KFD\n"
                "## History\n"
                "## Current records — previous week\n"
                "- Old record\n"
                "## Active Priority — previous week\n"
                "- Superseded task\n",
                encoding="utf-8",
            )
            (fake_repo / "docs" / "RX7800XT_MEASURED_LEDGER.md").write_text(
                "# Ledger\n"
                "## Dead Ends\n"
                "- GPU_MAX_HW_QUEUES=1 (permanent regression)\n",
                encoding="utf-8",
            )
            skill_dir = fake_repo / ".agents" / "skills" / "demo-skill"
            skill_dir.mkdir(parents=True)
            (skill_dir / "SKILL.md").write_text(
                "---\n"
                "name: demo-skill\n"
                "description: Demo skill for unit testing context pack.\n"
                "---\n# Demo\n",
                encoding="utf-8",
            )

            pack = acp.build_context_pack(fake_repo, simulate_os="linux-display")
            self.assertTrue(pack["next_actions"]["found"])
            self.assertEqual(pack["next_actions"]["current_records"], ["32K decode ja: 126.42 tok/s"])
            self.assertEqual(
                pack["next_actions"]["next_action_queue"],
                ["Test STRATA_HIP_GRAPH=1 on Linux KFD"],
            )
            self.assertEqual(
                pack["dead_ends"]["items"],
                ["GPU_MAX_HW_QUEUES=1 (permanent regression)"],
            )
            self.assertEqual(len(pack["skills"]), 1)
            self.assertEqual(pack["skills"][0]["name"], "demo-skill")

    def test_linux_headless_drm_ignores_virtual_writeback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            drm = Path(tmpdir) / "drm"
            drm.mkdir()
            rx = drm / "card1"
            (rx / "device").mkdir(parents=True)
            (rx / "device" / "vendor").write_text("0x1002\n", encoding="ascii")
            (rx / "device" / "device").write_text("0x747e\n", encoding="ascii")
            for name, st in (("card1-DP-1", "disconnected"), ("card1-Writeback-1", "unknown")):
                p = drm / name
                p.mkdir()
                (p / "status").write_text(st + "\n", encoding="ascii")
            igpu = drm / "card3"
            (igpu / "device").mkdir(parents=True)
            (igpu / "device" / "vendor").write_text("0x1002\n", encoding="ascii")
            (igpu / "device" / "device").write_text("0x13c0\n", encoding="ascii")
            p = drm / "card3-DP-3"
            p.mkdir()
            (p / "status").write_text("connected\n", encoding="ascii")
            self.assertTrue(acp._detect_linux_rx7800xt_headless(drm))
            prof = acp.detect_os_profile("auto", drm_root=drm)
            self.assertEqual(prof["profile_id"], "linux-headless")
            self.assertEqual(prof["safe_cap_mib"], 15872)

    def test_graceful_fallback_when_docs_and_git_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            empty_repo = Path(tmpdir)
            pack = acp.build_context_pack(empty_repo, simulate_os="linux-display")
            self.assertFalse(pack["git"]["available"])
            self.assertFalse(pack["next_actions"]["found"])
            self.assertFalse(pack["dead_ends"]["found"])
            self.assertEqual(pack["skills"], [])
            rendered = acp.render_compact_markdown(pack)
            self.assertIn("# Strata Cold-Start Context Pack", rendered)


if __name__ == "__main__":
    unittest.main()
