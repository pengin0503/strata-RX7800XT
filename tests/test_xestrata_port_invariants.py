#!/usr/bin/env python3
"""Wave 4 MistVVK/XeStrata (xe0.2.23-3 @ 4fab388) port & repository invariant tests."""
from __future__ import annotations

import re
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "docs" / "XESTRATA_XE0223_PORT_MANIFEST.md"

PROTECTED_ZERO_TOUCH_DIRS = (
    "engine/src/split",
    "engine/src/inkling2",
)

# Actual committed Wave 4 target files in PR #27.
WAVE4_CANDIDATE_FILES = (
    "docs/XESTRATA_XE0223_PORT_MANIFEST.md",
    "engine/include/strata/platform/working_set.hpp",
    "engine/src/platform/memory.cpp",
    "engine/include/strata/core/conversation_cache.hpp",
    "engine/include/strata/core/host_range_lock.hpp",
    "engine/include/strata/core/conversation_disk.hpp",
    "engine/src/core/conversation_disk.cpp",
    "engine/include/strata/core/vision_loan.hpp",
    "engine/include/strata/core/vision_preprocess.hpp",
    "engine/include/strata/program/media_cache.hpp",
    "engine/include/strata/program/vision_loan_cmd.hpp",
    "engine/include/strata/program/message_boundary.hpp",
    "engine/include/strata/spec/external_block_drafter_rx7800xt.hpp",
    "engine/include/strata/spec/traversal_verify.hpp",
    "engine/src/core/dflash2.cpp",
    "engine/src/core/dflash2_parity.cpp",
    "engine/src/mix/mix_composite_drafter.hpp",
    "engine/src/mix/mix_lossless_sampler.hpp",
    "engine/src/mix/mix_track1_4_runtime_facade.hpp",
    "terminal/serve/live.py",
    "terminal/serve/totals.py",
    "terminal/serve/documents.py",
    "terminal/serve/image_source.py",
    "terminal/serve/lifeline.py",
    "terminal/serve/vision_dynamic_policy.py",
    "terminal/serve/server_parts/engines.py",
    "terminal/serve/server_parts/http_api.py",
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


class TestXeStrataPortInvariants(unittest.TestCase):
    def test_port_manifest_exists_and_documents_upstream_and_5_features(self) -> None:
        self.assertTrue(MANIFEST_PATH.is_file(), f"Missing manifest: {MANIFEST_PATH}")
        text = MANIFEST_PATH.read_text(encoding="utf-8")

        # Upstream source & anchor commits
        for token in (
            "MistVVK/XeStrata",
            "xe0.2.23-3",
            "4fab388",
            "725e13c",
            "e4ad10e",
            "44fecb4",
            "30e16d7",
            "a257b0f",
            "c2f0c25",
            "48dc8b7",
            "a9d3d94",
            "63a651b",
        ):
            self.assertIn(token, text, f"Manifest missing upstream reference: {token}")

        # All 5 ported features
        for feature_marker in (
            "Exact Speculative Sampling",
            "Parked K/V",
            "answer_now",
            "Dynamic Vision Loan",
            "ConversationDisk",
        ):
            self.assertIn(feature_marker, text, f"Manifest missing feature documentation: {feature_marker}")

    def test_port_manifest_documents_rx7800xt_invariants_and_exclusions(self) -> None:
        text = MANIFEST_PATH.read_text(encoding="utf-8")

        # Wave 4 keeps feature-specific mappings; Wave 5 now owns the shared
        # requirements. Make both the pointer and its actual target mandatory.
        canonical = "XESTRATA_XE0223_WAVE5_PORT_MANIFEST.md"
        self.assertIn(f"]({canonical})", text)
        shared = MANIFEST_PATH.with_name(canonical).read_text(encoding="utf-8")
        # RX 7800 XT adaptations & hard invariants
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
            self.assertIn(invariant_token, shared, f"Manifest missing RX 7800 XT invariant: {invariant_token}")

        # Explicitly excluded upstream items
        for excluded_token in (
            "Intel Arc A770",
            "SYCL",
            "src/kernels/xe/dflash2.cpp",
            ".github/workflows/",
            "engine/src/split/",
            "engine/src/inkling2/",
        ):
            self.assertIn(excluded_token, shared, f"Manifest missing exclusion documentation: {excluded_token}")

    def test_overlay_paths_are_clean(self) -> None:
        dirty = _git_status_porcelain(*PROTECTED_ZERO_TOUCH_DIRS)
        self.assertEqual(
            dirty,
            [],
            f"Protected directories {PROTECTED_ZERO_TOUCH_DIRS} must have zero untracked/modified files; "
            f"found: {dirty}",
        )
        # Both split and inkling2 are protected from XeStrata overlay/patch
        # edits, not deliberate native in-tree Strata commits.

    def test_github_workflows_have_zero_uncommitted_changes(self) -> None:
        dirty_workflows = _git_status_porcelain(".github/workflows")
        self.assertEqual(
            dirty_workflows,
            [],
            f".github/workflows must have zero uncommitted untracked/modified files; found: {dirty_workflows}",
        )

    def test_no_wave4_file_enables_forbidden_flags_by_default(self) -> None:
        # Combine known Wave 4 candidate files with any currently untracked/modified non-test Wave 4 files.
        candidate_paths: set[Path] = set()
        for rel in WAVE4_CANDIDATE_FILES:
            p = REPO_ROOT / rel
            self.assertTrue(p.is_file(), f"Missing listed Wave 4 file: {rel}")
            candidate_paths.add(p)

        for entry in _git_status_porcelain():
            rel_path = entry[3:].split(" -> ")[-1].strip()
            # Exclude test files and pre-existing Win11 preset scripts outside Wave 4 scope.
            if rel_path.startswith("tests/") or "/test_" in rel_path or Path(rel_path).name.startswith("test_"):
                continue
            if rel_path.endswith(".ps1") and rel_path.startswith("tools/"):
                continue
            p = REPO_ROOT / rel_path
            if p.is_file():
                candidate_paths.add(p)

        self.assertTrue(candidate_paths, "Expected at least one Wave 4 file to audit")

        violations: list[str] = []
        for path in sorted(candidate_paths):
            text = path.read_text(encoding="utf-8", errors="replace")
            for lineno, line in _strip_comments_for_scan(path, text):
                for label, patterns in FORBIDDEN_ENABLE_PATTERNS.items():
                    if any(pat.search(line) for pat in patterns):
                        rel = path.relative_to(REPO_ROOT).as_posix()
                        violations.append(f"{rel}:{lineno} [{label}]: {line.strip()}")

        self.assertEqual(violations, [], f"Forbidden Wave 4 flag default/assignment found: {violations}")


if __name__ == "__main__":
    unittest.main()
