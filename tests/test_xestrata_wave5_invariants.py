#!/usr/bin/env python3
"""Wave 5 MistVVK/XeStrata (xe0.2.23-3 @ 4fab388) disk_watch & repository invariant tests."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "terminal") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "terminal"))

from serve import disk_watch  # noqa: E402

MANIFEST_PATH = REPO_ROOT / "docs" / "XESTRATA_XE0223_WAVE5_PORT_MANIFEST.md"

PROTECTED_ZERO_TOUCH_DIRS = (
    "engine/src/split",
    "engine/src/inkling2",
)

# Actual committed Wave 5 non-test target files in PR #27.
WAVE5_CANDIDATE_FILES = (
    "docs/XESTRATA_XE0223_WAVE5_PORT_MANIFEST.md",
    "engine/include/strata/program/phase_sampling.hpp",
    "engine/include/strata/kernels/sampler_edt_host.hpp",
    "engine/include/strata/core/context_fit_rx7800xt.hpp",
    "engine/include/strata/core/kv_elastic_rx7800xt.hpp",
    "engine/include/strata/core/script_guard.hpp",
    "engine/include/strata/spec/copy_draft_pack_rx7800xt.hpp",
    "engine/include/strata/spec/drafter_policy_rx7800xt.hpp",
    "terminal/serve/context_compress.py",
    "terminal/serve/loop_guard.py",
    "terminal/serve/vram_ledger.py",
    "terminal/serve/idle_watch.py",
    "terminal/serve/tool_parallel.py",
    "terminal/serve/vision_splice.py",
    "terminal/serve/private_dir.py",
    "terminal/serve/file_lock.py",
    "terminal/serve/downgrades.py",
    "terminal/serve/line_process.py",
    "terminal/serve/disk_watch.py",
)

# Patterns that actively SET/ENABLE forbidden flags (ignoring prose/error/rejection strings).
FORBIDDEN_ENABLE_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "STRATA_HC_Q8=1": (
        re.compile(r"""(?m)^\s*(?:export\s+)?STRATA_HC_Q8\s*=\s*["']?1["']?(?:\s|$|#)"""),
        re.compile(r"""os\.environ\s*\[\s*["']STRATA_HC_Q8["']\s*\]\s*=\s*["']1["']"""),
        re.compile(r"""os\.environ\.setdefault\s*\(\s*["']STRATA_HC_Q8["']\s*,\s*["']1["']\s*\)"""),
        re.compile(r"""setenv\s*\(\s*"STRATA_HC_Q8"\s*,\s*"1"\s*,"""),
        re.compile(r"""_putenv_s\s*\(\s*"STRATA_HC_Q8"\s*,\s*"1"\s*\)"""),
        re.compile(r"""(?i)\$env:STRATA_HC_Q8\s*=\s*["']?1["']?(?!\d)"""),
    ),
    "STRATA_KV_FP8=1": (
        re.compile(r"""(?m)^\s*(?:export\s+)?STRATA_KV_FP8\s*=\s*["']?1["']?(?:\s|$|#)"""),
        re.compile(r"""os\.environ\s*\[\s*["']STRATA_KV_FP8["']\s*\]\s*=\s*["']1["']"""),
        re.compile(r"""os\.environ\.setdefault\s*\(\s*["']STRATA_KV_FP8["']\s*,\s*["']1["']\s*\)"""),
        re.compile(r"""setenv\s*\(\s*"STRATA_KV_FP8"\s*,\s*"1"\s*,"""),
        re.compile(r"""_putenv_s\s*\(\s*"STRATA_KV_FP8"\s*,\s*"1"\s*\)"""),
        re.compile(r"""(?i)\$env:STRATA_KV_FP8\s*=\s*["']?1["']?(?!\d)"""),
    ),
    "STRATA_DRIVE_TEMP default-ON": (
        re.compile(r"""(?m)^\s*(?:export\s+)?STRATA_DRIVE_TEMP\s*=\s*(?!""|''|\s*$)\S+"""),
        re.compile(r"""os\.environ\s*\[\s*["']STRATA_DRIVE_TEMP["']\s*\]\s*=\s*["'][^"']+["']"""),
        re.compile(r"""os\.environ\.setdefault\s*\(\s*["']STRATA_DRIVE_TEMP["']\s*,\s*["'][^"']+["']\s*\)"""),
        re.compile(r"""os\.environ\.get\s*\(\s*["']STRATA_DRIVE_TEMP["']\s*,\s*["'][^"']+["']\s*\)"""),
        re.compile(r"""setenv\s*\(\s*"STRATA_DRIVE_TEMP"\s*,\s*"[^"]+"\s*,"""),
        re.compile(r"""_putenv_s\s*\(\s*"STRATA_DRIVE_TEMP"\s*,\s*"[^"]+"\s*\)"""),
        re.compile(r"""(?i)\$env:STRATA_DRIVE_TEMP\s*=\s*(?!\$null\b|""|''|\s*$)\S+"""),
    ),
}

G = 1 << 30
TOTAL = 464 * G


class FakeClock:
    def __init__(self) -> None:
        self.wall = 1_700_000_000.0
        self.mono = 1000.0

    def time(self) -> float:
        return self.wall

    def monotonic(self) -> float:
        return self.mono


def _strip_comments_for_scan(path: Path, text: str) -> list[tuple[int, str]]:
    """Return (line_no, code) pairs with single-line comments stripped for code files."""
    suffix = path.suffix.lower()
    rows: list[tuple[int, str]] = []
    for idx, line in enumerate(text.splitlines(), start=1):
        stripped = line.lstrip()
        if suffix in {".py", ".sh", ".ps1"} and stripped.startswith("#"):
            continue
        if suffix in {".cpp", ".cc", ".c", ".hpp", ".h", ".cu", ".cuh"} and stripped.startswith("//"):
            continue
        rows.append((idx, line))
    return rows


def _git_status_porcelain(*paths: str) -> list[str]:
    cmd = ["git", "status", "--porcelain", "--untracked-files=all", "--", *paths]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    return [line for line in proc.stdout.splitlines() if line.strip()]


def _git_committed_diff_from_base(*paths: str, base_ref: str = "origin/rx7800xt-opt") -> list[str]:
    verify = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", base_ref],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if verify.returncode != 0:
        return []
    proc = subprocess.run(
        ["git", "diff", "--name-only", f"{base_ref}...HEAD", "--", *paths],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        return []
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


class TestXeStrataWave5Invariants(unittest.TestCase):
    def setUp(self) -> None:
        disk_watch.reset()

    def tearDown(self) -> None:
        disk_watch.reset()

    # ---------------------------------------------------------------------------
    # 1. disk_watch: default OFF (0-SSD invariant) & opt-in threshold alerts
    # ---------------------------------------------------------------------------

    def test_disk_watch_default_off_zero_ssd_io(self) -> None:
        clean_env = os.environ.copy()
        clean_env.pop(disk_watch.ENV_ENABLE_DISK_WATCH, None)
        clean_env.pop("STRATA_DRIVE_TEMP", None)

        with tempfile.TemporaryDirectory() as tmpdir, mock.patch.dict(os.environ, clean_env, clear=True):
            tmp_path = Path(tmpdir)
            self.assertFalse(disk_watch.is_enabled())

            usage_calls: list[Path] = []

            def fail_if_called(path: Path):
                usage_calls.append(path)
                raise AssertionError("disk_usage must not be called when disk_watch is OFF")

            with mock.patch.object(disk_watch, "disk_usage", side_effect=fail_if_called):
                self.assertIsNone(disk_watch.start([("data", tmp_path)], schedule=False))
                w = disk_watch.Watcher([("data", tmp_path)], state_path=tmp_path / "state.json")
                self.assertFalse(w.enabled)
                self.assertFalse(w.persist_state)
                self.assertFalse(w.check())

            self.assertEqual(usage_calls, [])
            self.assertEqual(list(tmp_path.iterdir()), [])
            self.assertNotIn("STRATA_DRIVE_TEMP", os.environ)
            v = disk_watch.view()
            self.assertFalse(v["enabled"])
            self.assertFalse(v["measured"])
            self.assertIsNone(disk_watch.warning_line())

    def test_disk_watch_opt_in_env_and_read_only_no_writes(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            mock.patch.dict(os.environ, {disk_watch.ENV_ENABLE_DISK_WATCH: "1"}),
        ):
            tmp_path = Path(tmpdir)
            self.assertTrue(disk_watch.is_enabled())

            clock = FakeClock()
            lines: list[str] = []
            with (
                mock.patch.object(
                    disk_watch,
                    "disk_usage",
                    return_value=SimpleNamespace(total=TOTAL, free=int(0.09 * TOTAL)),
                ),
                mock.patch.object(disk_watch, "_device", return_value=1),
                mock.patch.object(disk_watch, "_mount_kind", return_value="disk"),
            ):
                w = disk_watch.start([("data", tmp_path)], say=lines.append, clock=clock, schedule=False)
                self.assertIsNotNone(w)
                assert w is not None
                self.assertTrue(w.enabled)
                self.assertFalse(w.persist_state)
                self.assertEqual(w.level, disk_watch.WARN)
                self.assertEqual(len(lines), 1)
                self.assertIn("nearly full", lines[0])

            # Strict 0-SSD: no state or lock file written when explicitly enabled in default read-only mode.
            self.assertEqual(list(tmp_path.iterdir()), [])
            v = disk_watch.view()
            self.assertTrue(v["enabled"])
            self.assertTrue(v["measured"])
            self.assertNotIn("path", v)
            self.assertNotIn("paths", v)
            health = disk_watch.warning_line()
            self.assertIsNotNone(health)
            assert health is not None
            self.assertTrue(health.startswith("Disk is nearly full:"))
            self.assertNotIn(str(tmp_path), health)

    def test_disk_watch_thresholds_and_severity(self) -> None:
        warn, danger = disk_watch.thresholds(TOTAL)
        self.assertEqual(warn, int(0.10 * TOTAL))
        self.assertEqual(danger, int(0.03 * TOTAL))

        small_warn, small_danger = disk_watch.thresholds(32 * G)
        self.assertEqual(small_warn, 8 * G)
        self.assertEqual(small_danger, int(0.10 * 32 * G))

        self.assertEqual(disk_watch.severity("disk is nearly full: ..."), "WARNING")
        self.assertEqual(disk_watch.severity("disk is critically full: ..."), "ERROR")
        self.assertEqual(disk_watch.severity("disk space recovered: ..."), "INFO")
        self.assertEqual(disk_watch.severity("disk is no longer critically full: ..."), "INFO")

    def test_disk_watch_hysteresis_danger_backoff_and_recovery(self) -> None:
        clock = FakeClock()
        lines: list[str] = []
        free_bytes = int(0.09 * TOTAL)
        temp_root = Path(tempfile.gettempdir())

        with (
            mock.patch.object(
                disk_watch,
                "disk_usage",
                side_effect=lambda _p: SimpleNamespace(total=TOTAL, free=free_bytes),
            ),
            mock.patch.object(disk_watch, "_device", return_value=1),
            mock.patch.object(disk_watch, "_mount_kind", return_value="disk"),
        ):
            w = disk_watch.Watcher([("data", temp_root)], say=lines.append, clock=clock, enabled=True)
            self.assertTrue(w.check())
            self.assertEqual(w.level, disk_watch.WARN)
            self.assertEqual(len(lines), 1)

            # Inside hysteresis band: stays WARN without duplicate alert.
            free_bytes = int(0.10 * TOTAL) + 2 * G
            w.check()
            self.assertEqual(w.level, disk_watch.WARN)
            self.assertEqual(len(lines), 1)

            # Drops straight to DANGER.
            free_bytes = int(0.01 * TOTAL)
            w.check()
            self.assertEqual(w.level, disk_watch.DANGER)
            self.assertIn("critically full", lines[-1])
            base_count = len(lines)

            # Exponential repeat backoff (60s -> 120s -> 240s -> 300s cap).
            for advance, expected_delta in ((59, 0), (1, 1), (119, 1), (1, 2), (239, 2), (1, 3), (299, 3), (1, 4)):
                clock.mono += advance
                w.check()
                self.assertEqual(len(lines), base_count + expected_delta)

            self.assertIn("repeat 1", lines[base_count])
            self.assertIn("repeat 4", lines[-1])

            # Leaves DANGER to WARN, then recovers to OK.
            free_bytes = int(0.055 * TOTAL)
            w.check()
            self.assertEqual(w.level, disk_watch.WARN)
            self.assertIn("no longer critically full", lines[-1])

            free_bytes = TOTAL // 2
            w.check()
            self.assertEqual(w.level, disk_watch.OK)
            self.assertIn("recovered", lines[-1])

    def test_disk_watch_unmeasured_on_oserror_is_silent(self) -> None:
        clock = FakeClock()
        lines: list[str] = []
        temp_root = Path(tempfile.gettempdir())
        with (
            mock.patch.object(disk_watch, "disk_usage", side_effect=OSError(5, "input/output error")),
            mock.patch.object(disk_watch, "_device", return_value=1),
            mock.patch.object(disk_watch, "_mount_kind", return_value="disk"),
        ):
            w = disk_watch.Watcher([("data", temp_root)], say=lines.append, clock=clock, enabled=True)
            self.assertTrue(w.check())
            self.assertEqual(w.level, disk_watch.UNMEASURED)
            self.assertEqual(lines, [])
            self.assertFalse(w.view_data["measured"])

    # ---------------------------------------------------------------------------
    # 2. Wave 5 Port Manifest validation
    # ---------------------------------------------------------------------------

    def test_wave5_manifest_documents_all_10_lanes_and_commits(self) -> None:
        self.assertTrue(MANIFEST_PATH.is_file(), f"Missing Wave 5 manifest: {MANIFEST_PATH}")
        text = MANIFEST_PATH.read_text(encoding="utf-8")

        for token in (
            "MistVVK/XeStrata",
            "xe0.2.23-3",
            "4fab388",
            "e188886",
            "2d2ab03",
            "97ec779",
            "7c483f4",
            "Phase-Aware 3-Phase Sampling",
            "75% Monotonic Context Compression",
            "Online Block Draft Window Calibration",
            "3-Tier Elastic Context Auto-Growth",
            "Loop Guard & Script Guard",
            "VRAM Ledger & Idle Watch",
            "Parallel Tool Dispatch & Vision Splice",
            "Zero-GPU Copy/Edit/Wide-Copy/N-gram Drafter Pack",
            "private_dir",
            "file_lock",
            "downgrades",
            "line_process",
            "Opt-in Disk Watch",
        ):
            self.assertIn(token, text, f"Wave 5 manifest missing required token: {token}")

    def test_wave5_manifest_documents_rx7800xt_invariants_and_exclusions(self) -> None:
        text = MANIFEST_PATH.read_text(encoding="utf-8")

        for invariant_token in (
            "15,360 MiB",
            "14,848 MiB",
            "15,872 MiB",
            "14,336 MiB",
            "30",
            "GDN",
            "Linear-Only",
            "0-SSD",
            "STRATA_DRIVE_TEMP",
            "STRATA_HC_Q8=0",
            "STRATA_KV_FP8=0",
            "cumulative ΔKLD <= 0.01",
        ):
            self.assertIn(invariant_token, text, f"Wave 5 manifest missing RX 7800 XT invariant: {invariant_token}")

        for excluded_token in (
            "SYCL",
            "oneMKL",
            "oneDNN",
            "DiT",
            "VAE",
            "mix-m",
            ".github/workflows/*",
            "engine/src/split/",
            "engine/src/inkling2/",
        ):
            self.assertIn(excluded_token, text, f"Wave 5 manifest missing exclusion token: {excluded_token}")

    # ---------------------------------------------------------------------------
    # 3. Repository invariants: zero-touch dirs & zero forbidden flag defaults
    # ---------------------------------------------------------------------------

    def test_overlay_paths_are_clean_and_inkling_is_frozen(self) -> None:
        dirty = _git_status_porcelain(*PROTECTED_ZERO_TOUCH_DIRS)
        self.assertEqual(
            dirty,
            [],
            f"Protected directories {PROTECTED_ZERO_TOUCH_DIRS} must have zero untracked/modified files; "
            f"found: {dirty}",
        )
        # Split is protected from XeStrata overlay edits, not independent
        # Strata maintenance on a branch rebased on upstream.
        committed = _git_committed_diff_from_base("engine/src/inkling2")
        self.assertEqual(
            committed,
            [],
            f"Frozen engine/src/inkling2 must have zero committed changes vs "
            f"origin/rx7800xt-opt; found: {committed}",
        )

    def test_github_workflows_have_zero_uncommitted_changes(self) -> None:
        dirty_workflows = _git_status_porcelain(".github/workflows")
        self.assertEqual(
            dirty_workflows,
            [],
            f".github/workflows must have zero uncommitted untracked/modified files; found: {dirty_workflows}",
        )

    def test_no_wave5_non_test_file_enables_forbidden_flags_by_default(self) -> None:
        candidate_paths: set[Path] = set()
        for rel in WAVE5_CANDIDATE_FILES:
            p = REPO_ROOT / rel
            self.assertTrue(p.is_file(), f"Missing listed Wave 5 file: {rel}")
            candidate_paths.add(p)

        for entry in _git_status_porcelain():
            rel_path = entry[3:].split(" -> ")[-1].strip()
            if rel_path.startswith("tests/") or "/test_" in rel_path or Path(rel_path).name.startswith("test_"):
                continue
            if rel_path.endswith(".ps1") and rel_path.startswith("tools/"):
                continue
            p = REPO_ROOT / rel_path
            if p.is_file():
                candidate_paths.add(p)

        self.assertTrue(candidate_paths, "Expected at least one Wave 5 non-test file to audit")

        violations: list[str] = []
        for path in sorted(candidate_paths):
            text = path.read_text(encoding="utf-8", errors="replace")
            for lineno, line in _strip_comments_for_scan(path, text):
                for label, patterns in FORBIDDEN_ENABLE_PATTERNS.items():
                    if any(pat.search(line) for pat in patterns):
                        rel = path.relative_to(REPO_ROOT).as_posix()
                        violations.append(f"{rel}:{lineno} [{label}]: {line.strip()}")

        self.assertEqual(violations, [], f"Forbidden Wave 5 flag default/assignment found: {violations}")


if __name__ == "__main__":
    unittest.main()
