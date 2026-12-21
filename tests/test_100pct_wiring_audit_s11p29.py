#!/usr/bin/env python3
"""Track 10 (s11p29): 100% Complete Wiring Audit Test.

Checks:
1. Reachability of ALL `.hpp`/`.h`/`.cuh` headers under `engine/src/`
   (excluding `engine/src/mix/` and `third_party/`) from real
   `.cpp`/`.cu`/`.hip`/`.c`/`CMakeLists.txt` roots (asserts `unreachable == []`).
2. Direct `.cpp`/`.cu`/`.hip` inclusion of ALL `gfx1101`/`rdna3`/`swift_`/
   `glimmer_w`/`strata_0236` optimization headers (excluding `mix/`,
   `third_party/`, `split/`, `inkling2/`), asserting `no_direct_tu == []`.
3. Zero file deletions under `engine/` (and zero deletions outside the explicit
   s11p30 consolidated archive allowlist) relative to `s11p25_8464dac_baseline`.
4. Zero edits in `engine/include/strata/` and `engine/src/mix/` relative to
   `s11p25_8464dac_baseline` (and working tree).

Pure Python 3.11+ standard library only.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
BASELINE_REF = "s11p25_8464dac_baseline"
PROTECTED_PREFIXES: tuple[str, ...] = (
    "engine/include/strata/",
    "engine/src/mix/",
)
ALLOWED_ARCHIVE_DELETION_EXACT: frozenset[str] = frozenset(
    {
        "docs/WIN11_ROCM_RX7800XT_RUNBOOK.md",
    }
)
EXCLUDED_ARCHIVE_DELETIONS: frozenset[str] = frozenset(
    {
        "docs/AGY_LAST_HANDOFF.md",
        "docs/AGY_LINUX_COLDSTART_PLAYBOOK.md",
    }
)
ALLOWED_ARCHIVE_DELETION_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"^tools/test_rx7800xt_[^/]*_invariants\.py$"),
    re.compile(r"^docs/AGY_[^/]*\.md$"),
    re.compile(r"^docs/SESSION11_PART[^/]*\.md$"),
)


def _is_allowed_archive_deletion(rel_posix: str) -> bool:
    # Wave s11p40 consolidated non-engine archives & superseded patch/doc/shim cleanup
    if rel_posix.startswith(("patches/wave_aa/", "patches/wave_z/")):
        return True
    if rel_posix in {
        "patches/rx7800xt_breakthrough_phase_bc_large_files.patch",
        "patches/rx7800xt_breakthrough_phase_d_format_agnostic.patch",
        "tools/RUN-R20-ALL-TESTS-LINUX.sh",
        "tools/RUN-R20-R21-ALL-TESTS-LINUX.sh",
    }:
        return True
    if rel_posix.startswith("docs/RX7800XT_") and rel_posix.endswith(".md"):
        return True
    if rel_posix.startswith("engine/"):
        return False
    if rel_posix in EXCLUDED_ARCHIVE_DELETIONS:
        return False
    if rel_posix in ALLOWED_ARCHIVE_DELETION_EXACT:
        return True
    return any(pat.match(rel_posix) for pat in ALLOWED_ARCHIVE_DELETION_RES)

HEADER_SUFFIXES: tuple[str, ...] = (".hpp", ".h", ".cuh")
ROOT_SOURCE_SUFFIXES: tuple[str, ...] = (".cpp", ".cu", ".hip", ".c")
DIRECT_TU_SUFFIXES: tuple[str, ...] = (".cpp", ".cu", ".hip")

OPT_HEADER_TOKENS: tuple[str, ...] = (
    "gfx1101",
    "rdna3",
    "swift_",
    "glimmer_w",
    "strata_0236",
)
OPT_EXCLUDE_SEGMENTS: tuple[str, ...] = (
    "/mix/",
    "/third_party/",
    "/split/",
    "/inkling2/",
)

_RE_INCLUDE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.MULTILINE)
_RE_CMAKE_HEADER = re.compile(r'([A-Za-z0-9_./-]+\.(?:hpp|h|cuh))\b')


def _is_excluded_path(rel_posix: str, exclude_segments: tuple[str, ...]) -> bool:
    wrapped = f"/{rel_posix.lstrip('/')}"
    return any(seg in wrapped for seg in exclude_segments)


def _strip_cpp_comments(text: str) -> str:
    text = re.sub(r"//[^\n]*", "", text)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return text


def _build_header_index(all_headers: list[str]) -> tuple[set[str], dict[str, list[str]]]:
    exact = set(all_headers)
    by_basename: dict[str, list[str]] = {}
    for rel in all_headers:
        name = Path(rel).name
        by_basename.setdefault(name, []).append(rel)
    return exact, by_basename


def _resolve_include(
    inc: str,
    src_rel: str,
    exact: set[str],
    by_basename: dict[str, list[str]],
) -> list[str]:
    norm = inc.replace("\\", "/").lstrip("./")
    src_dir = Path(src_rel).parent.as_posix()
    candidates = [
        Path(src_dir, norm).as_posix() if src_dir != "." else norm,
        norm,
        f"engine/src/{norm}",
        f"engine/include/{norm}",
    ]
    resolved: list[str] = []
    for cand in candidates:
        parts: list[str] = []
        for part in cand.split("/"):
            if part in ("", "."):
                continue
            if part == "..":
                if parts:
                    parts.pop()
                continue
            parts.append(part)
        collapsed = "/".join(parts)
        if collapsed in exact and collapsed not in resolved:
            resolved.append(collapsed)
    if resolved:
        return resolved

    # Fallback: unique suffix or basename match inside engine/src.
    suffix_hits = [
        h for h in by_basename.get(Path(norm).name, []) if h.endswith(f"/{norm}") or h == norm
    ]
    if suffix_hits:
        return sorted(suffix_hits)
    base_hits = by_basename.get(Path(norm).name, [])
    if len(base_hits) == 1:
        return base_hits
    return []


def collect_repo_files(repo_root: Path) -> tuple[list[str], list[str], list[str]]:
    """Return (headers_under_engine_src, root_sources_and_cmake, direct_tus)."""
    headers: list[str] = []
    roots: list[str] = []
    direct_tus: list[str] = []

    engine_src = repo_root / "engine" / "src"
    if engine_src.is_dir():
        for p in sorted(engine_src.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(repo_root).as_posix()
            if _is_excluded_path(rel, ("/mix/", "/third_party/")):
                continue
            if p.suffix in HEADER_SUFFIXES:
                headers.append(rel)

    for p in sorted(repo_root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(repo_root).as_posix()
        if rel.startswith(".git/") or "/third_party/" in f"/{rel}":
            continue
        if p.name == "CMakeLists.txt":
            roots.append(rel)
        elif p.suffix in ROOT_SOURCE_SUFFIXES:
            roots.append(rel)
            if p.suffix in DIRECT_TU_SUFFIXES:
                direct_tus.append(rel)

    return headers, roots, direct_tus


def compute_wiring_gaps(repo_root: Path) -> tuple[list[str], list[str]]:
    """Return (unreachable_headers, opt_headers_without_direct_tu)."""
    headers, roots, direct_tus = collect_repo_files(repo_root)
    exact, by_basename = _build_header_index(headers)

    direct_tu_set = set(direct_tus)
    directly_included_by_tu: set[str] = set()
    adjacency: dict[str, list[str]] = {}
    root_edges: list[str] = []

    for rel in roots:
        raw = (repo_root / rel).read_text(encoding="utf-8", errors="replace")
        if rel.endswith("CMakeLists.txt"):
            for m in _RE_CMAKE_HEADER.finditer(raw):
                for target in _resolve_include(m.group(1), rel, exact, by_basename):
                    root_edges.append(target)
        else:
            cleaned = _strip_cpp_comments(raw)
            for m in _RE_INCLUDE.finditer(cleaned):
                targets = _resolve_include(m.group(1), rel, exact, by_basename)
                root_edges.extend(targets)
                if rel in direct_tu_set:
                    directly_included_by_tu.update(targets)

    for rel in headers:
        raw = (repo_root / rel).read_text(encoding="utf-8", errors="replace")
        cleaned = _strip_cpp_comments(raw)
        targets: list[str] = []
        for m in _RE_INCLUDE.finditer(cleaned):
            for target in _resolve_include(m.group(1), rel, exact, by_basename):
                if target not in targets:
                    targets.append(target)
        adjacency[rel] = targets

    reachable: set[str] = set()
    q: deque[str] = deque()
    for t in root_edges:
        if t not in reachable:
            reachable.add(t)
            q.append(t)
    while q:
        cur = q.popleft()
        for nxt in adjacency.get(cur, ()):
            if nxt not in reachable:
                reachable.add(nxt)
                q.append(nxt)

    unreachable = sorted(h for h in headers if h not in reachable)

    no_direct_tu = sorted(
        h
        for h in headers
        if not _is_excluded_path(h, OPT_EXCLUDE_SEGMENTS)
        and any(tok in Path(h).name.lower() for tok in OPT_HEADER_TOKENS)
        and h not in directly_included_by_tu
    )
    return unreachable, no_direct_tu


def _git_lines(repo_root: Path, *args: str) -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


class WiringAuditHelperUnitTest(unittest.TestCase):
    """Self-contained tests for the reachability and direct-TU audit logic."""

    def test_reachability_and_direct_tu_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "engine" / "src" / "kernels" / "hip").mkdir(parents=True)
            (root / "engine" / "src" / "mix").mkdir(parents=True)

            # Direct TU includes a.hpp, which transitively includes b.hpp.
            # swift_opt.hpp is reachable only transitively (no direct TU!).
            # orphan.hpp is unreachable.
            # engine/src/mix/ignored.hpp must be excluded from both checks.
            (root / "engine" / "src" / "kernels" / "hip" / "a.hpp").write_text(
                '#include "b.hpp"\n#include "swift_opt.hpp"\n', encoding="utf-8"
            )
            (root / "engine" / "src" / "kernels" / "hip" / "b.hpp").write_text(
                "#pragma once\n", encoding="utf-8"
            )
            (root / "engine" / "src" / "kernels" / "hip" / "swift_opt.hpp").write_text(
                "#pragma once\n", encoding="utf-8"
            )
            (root / "engine" / "src" / "kernels" / "hip" / "orphan.hpp").write_text(
                "#pragma once\n", encoding="utf-8"
            )
            (root / "engine" / "src" / "mix" / "ignored.hpp").write_text(
                "#pragma once\n", encoding="utf-8"
            )
            (root / "engine" / "src" / "kernels" / "hip" / "driver.cpp").write_text(
                '#include "a.hpp"\n', encoding="utf-8"
            )

            unreachable, no_direct_tu = compute_wiring_gaps(root)
            self.assertEqual(unreachable, ["engine/src/kernels/hip/orphan.hpp"])
            self.assertEqual(no_direct_tu, ["engine/src/kernels/hip/swift_opt.hpp"])


class WiringAudit100PctS11p29Test(unittest.TestCase):
    """Full repository 100% wiring, zero-deletion, and protected-path audit."""

    def test_all_engine_src_headers_reachable(self) -> None:
        unreachable, _ = compute_wiring_gaps(REPO_ROOT)
        self.assertEqual(
            unreachable,
            [],
            f"{len(unreachable)} unreachable header(s) under engine/src/: {unreachable}",
        )

    def test_all_optimization_headers_have_direct_tu_include(self) -> None:
        _, no_direct_tu = compute_wiring_gaps(REPO_ROOT)
        self.assertEqual(
            no_direct_tu,
            [],
            f"{len(no_direct_tu)} optimization header(s) without direct .cpp/.cu/.hip include: {no_direct_tu}",
        )

    def test_zero_files_deleted_relative_to_baseline(self) -> None:
        deleted = _git_lines(REPO_ROOT, "diff", "--diff-filter=D", "--name-only", BASELINE_REF)
        deleted_engine = [p for p in deleted if p.startswith("engine/")]
        self.assertEqual(
            deleted_engine,
            [],
            f"Forbidden deleted file(s) under engine/ relative to {BASELINE_REF}: {deleted_engine}",
        )
        disallowed_deleted = [p for p in deleted if not _is_allowed_archive_deletion(p)]
        self.assertEqual(
            disallowed_deleted,
            [],
            f"Unexpected deleted file(s) outside consolidated archive allowlist relative to {BASELINE_REF}: {disallowed_deleted}",
        )

    def test_protected_paths_clean(self) -> None:
        dirty = _git_lines(REPO_ROOT, "status", "--short", "--", *PROTECTED_PREFIXES)
        diff_vs_base = _git_lines(REPO_ROOT, "diff", "--name-only", BASELINE_REF, "--", *PROTECTED_PREFIXES)
        self.assertEqual(dirty, [], f"Dirty protected path(s): {dirty}")
        self.assertEqual(
            diff_vs_base,
            [],
            f"Protected path(s) modified vs {BASELINE_REF}: {diff_vs_base}",
        )


if __name__ == "__main__":
    unittest.main()
