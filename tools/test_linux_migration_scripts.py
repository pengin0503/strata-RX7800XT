#!/usr/bin/env python3
"""Unit test suite for Linux migration & NTFS model bridge scripts (stdlib only)."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parent
MIGRATE_SCRIPT = TOOLS_DIR / "MIGRATE-WIN11-TO-UBUNTU-KDRIVE.sh"
SETUP_SCRIPT = TOOLS_DIR / "SETUP-UBUNTU2404-ROCM102-RX7800XT.sh"
SERVE_SCRIPT = TOOLS_DIR / "SERVE-RX7800XT-LINUX.sh"


def _run_migrate(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(MIGRATE_SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )


class TestLinuxMigrationScripts(unittest.TestCase):
    def test_bash_syntax_valid(self) -> None:
        self.assertTrue(MIGRATE_SCRIPT.is_file(), f"Missing {MIGRATE_SCRIPT}")
        for script in (MIGRATE_SCRIPT, SETUP_SCRIPT, SERVE_SCRIPT):
            if script.is_file():
                res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
                self.assertEqual(res.returncode, 0, f"bash -n failed for {script.name}: {res.stderr}")

    def test_default_mode_is_dry_run_and_non_destructive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kdrive = root / "win_k"
            models_src = kdrive / "Strata" / "models" / "Qwen4-35B-A3B-GSQ-RCO"
            (models_src / "ngram").mkdir(parents=True)
            gguf = models_src / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
            ple = models_src / "ngram" / "Qwen4-35B-A3B-engram-Q5_1.gguf_file"
            gguf.write_bytes(b"GGUF_STUB")
            ple.write_bytes(b"PLE_STUB")

            repo_dir = root / "Strata"
            proc_ver = root / "proc_version"
            proc_ver.write_text("Linux version 6.8.0-49-generic (ubuntu@build) #49-Ubuntu SMP\n", encoding="utf-8")
            proc_mnt = root / "proc_mounts"
            proc_mnt.write_text(
                f"/dev/nvme1n1p1 {kdrive} ntfs3 ro,nofail,uid=1000,gid=1000 0 0\n",
                encoding="utf-8",
            )

            # Default invocation (no mode flag) must default to --dry-run and create nothing
            res = _run_migrate([
                "--kdrive-mount", str(kdrive),
                "--ddrive-mount", str(root / "win_d"),
                "--repo-dir", str(repo_dir),
                "--proc-version", str(proc_ver),
                "--proc-mounts", str(proc_mnt),
            ])
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("(dry-run)", res.stdout)
            self.assertIn("[DRY-RUN]", res.stdout)
            self.assertIn("Bare-metal Linux environment detected", res.stdout)
            self.assertIn("mounted read-only via kernel ntfs3 (ro)", res.stdout)
            self.assertIn("git clone https://github.com/pengin0503/strata-RX7800XT.git", res.stdout)
            self.assertFalse((repo_dir / "models").exists(), "Dry-run must not create directories or symlinks")

    def test_wsl2_warning_and_ntfs_rw_warning_and_unmounted_guidance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kdrive = root / "win_k"
            ddrive = root / "win_d"
            proc_ver = root / "proc_version"
            proc_ver.write_text(
                "Linux version 5.15.153.1-microsoft-standard-WSL2 (root@build) #1 SMP\n",
                encoding="utf-8",
            )
            proc_mnt = root / "proc_mounts"
            # K: mounted rw (unsafe), D: unmounted
            proc_mnt.write_text(
                f"/dev/nvme1n1p1 {kdrive} ntfs3 rw,relatime,uid=1000,gid=1000 0 0\n",
                encoding="utf-8",
            )

            res = _run_migrate([
                "--check-only",
                "--kdrive-mount", str(kdrive),
                "--ddrive-mount", str(ddrive),
                "--repo-dir", str(root / "Strata"),
                "--proc-version", str(proc_ver),
                "--proc-mounts", str(proc_mnt),
            ])
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("WSL2 environment detected", res.stdout)
            self.assertIn("mounted READ-WRITE", res.stdout)
            self.assertIn("ntfs3", res.stdout)
            self.assertIn("ro,nofail", res.stdout)
            self.assertIn("is not currently mounted", res.stdout)

    def test_ext4_guard_rejects_repo_inside_ntfs_mount(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kdrive = root / "win_k"
            proc_ver = root / "proc_version"
            proc_ver.write_text("Linux version 6.8.0-49-generic\n", encoding="utf-8")
            proc_mnt = root / "proc_mounts"
            proc_mnt.write_text("", encoding="utf-8")

            res = _run_migrate([
                "--check-only",
                "--strict",
                "--kdrive-mount", str(kdrive),
                "--repo-dir", str(kdrive / "Strata"),
                "--proc-version", str(proc_ver),
                "--proc-mounts", str(proc_mnt),
            ])
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("inside a Windows NTFS mount", res.stdout)

    def test_apply_creates_zero_duplication_symlinks_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kdrive = root / "win_k"
            models_src = kdrive / "Strata" / "models" / "Qwen4-35B-A3B-GSQ-RCO"
            (models_src / "ngram").mkdir(parents=True)
            gguf = models_src / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
            ple = models_src / "ngram" / "Qwen4-35B-A3B-engram-Q5_1.gguf_file"
            readme = models_src / "README.txt"
            gguf.write_bytes(b"GGUF_PAYLOAD_0123456789")
            ple.write_bytes(b"PLE_PAYLOAD_0123456789")
            readme.write_text("ignore non-model text file\n", encoding="utf-8")

            repo_dir = root / "Strata"
            target_models = repo_dir / "models"
            proc_ver = root / "proc_version"
            proc_ver.write_text("Linux version 6.8.0-49-generic\n", encoding="utf-8")
            proc_mnt = root / "proc_mounts"
            proc_mnt.write_text(
                f"/dev/nvme1n1p1 {kdrive} ntfs3 ro,nofail 0 0\n",
                encoding="utf-8",
            )

            common_args = [
                "--apply",
                "--kdrive-mount", str(kdrive),
                "--ddrive-mount", str(root / "win_d"),
                "--repo-dir", str(repo_dir),
                "--proc-version", str(proc_ver),
                "--proc-mounts", str(proc_mnt),
            ]
            res1 = _run_migrate(common_args)
            self.assertEqual(res1.returncode, 0, res1.stderr)
            self.assertIn("LINKED=2", res1.stdout)

            dst_gguf = target_models / "Qwen4-35B-A3B-GSQ-RCO" / gguf.name
            dst_ple = target_models / "Qwen4-35B-A3B-GSQ-RCO" / "ngram" / ple.name
            dst_readme = target_models / "Qwen4-35B-A3B-GSQ-RCO" / readme.name

            # Verify zero-duplication symlinks (same inode, is_symlink=True)
            self.assertTrue(dst_gguf.is_symlink())
            self.assertTrue(dst_ple.is_symlink())
            self.assertEqual(Path(os.readlink(dst_gguf)), gguf)
            self.assertEqual(Path(os.readlink(dst_ple)), ple)
            self.assertEqual(os.stat(dst_gguf).st_ino, os.stat(gguf).st_ino)
            self.assertEqual(os.stat(dst_ple).st_ino, os.stat(ple).st_ino)
            self.assertFalse(dst_readme.exists(), "Non-model files should not be linked")

            # Re-running --apply must be idempotent (0 new links, 2 already linked)
            res2 = _run_migrate(common_args)
            self.assertEqual(res2.returncode, 0, res2.stderr)
            self.assertIn("LINKED=0", res2.stdout)
            self.assertIn("ALREADY_LINKED=2", res2.stdout)

    def test_apply_refuses_to_overwrite_existing_regular_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kdrive = root / "win_k"
            src_dir = kdrive / "Strata" / "models"
            src_dir.mkdir(parents=True)
            src_gguf = src_dir / "model.gguf"
            src_gguf.write_bytes(b"SOURCE_MODEL")

            repo_dir = root / "Strata"
            dst_dir = repo_dir / "models"
            dst_dir.mkdir(parents=True)
            existing = dst_dir / "model.gguf"
            existing.write_bytes(b"EXISTING_LOCAL_FILE")

            proc_ver = root / "proc_version"
            proc_ver.write_text("Linux version 6.8.0-49-generic\n", encoding="utf-8")
            proc_mnt = root / "proc_mounts"
            proc_mnt.write_text(f"/dev/nvme1n1p1 {kdrive} ntfs3 ro,nofail 0 0\n", encoding="utf-8")

            res = _run_migrate([
                "--apply",
                "--kdrive-mount", str(kdrive),
                "--repo-dir", str(repo_dir),
                "--proc-version", str(proc_ver),
                "--proc-mounts", str(proc_mnt),
            ])
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("Refusing to overwrite existing non-symlink file", res.stdout)
            self.assertFalse(existing.is_symlink())
            self.assertEqual(existing.read_bytes(), b"EXISTING_LOCAL_FILE")


if __name__ == "__main__":
    unittest.main()
