#!/usr/bin/env python3
"""Track 9 (s11p31): KV Disk Backing Wiring, Hygiene & Isolation Audit.

Checks:
1. Existence of all new s11p31 files:
   - direct_file_rw.hpp, direct_file_rw_posix.cpp
   - kv_disk_backing.hpp, kv_disk_backing.cpp, kv_disk_options.hpp
   - kv_stream_disk_gfx1101.hpp
   - StrataKvDiskProofs.lean
   - KV_DISK_RX7800XT_GUIDE_JA.md
   - 4 C++20 test files for s11p31 under tests/
2. Direct #include / TU wiring in engine sources (including parent-TU wiring for .inl files).
3. Zero forbidden patterns in active (comment-stripped) code of all new s11p31 files:
   - v_dot4_i32_i8
   - s_sign_mask[16]
   - STRATA_KV_FP8=1 enabled
4. Zero deletions under engine/ and zero modifications under engine/include/strata/
   and engine/src/mix/ via git diff --cached --name-status and git status.

Pure Python 3.11+ standard library only.
"""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_CORE_FILES: tuple[str, ...] = (
    "engine/src/platform/direct_file_rw.hpp",
    "engine/src/platform/direct_file_rw_posix.cpp",
    "engine/src/core/kv_disk_backing.hpp",
    "engine/src/core/kv_disk_backing.cpp",
    "engine/src/core/kv_disk_options.hpp",
    "engine/src/kernels/hip/kv_stream_disk_gfx1101.hpp",
    "proofs/lean/StrataKvDiskProofs.lean",
    "docs/KV_DISK_RX7800XT_GUIDE_JA.md",
)

EXPECTED_CPP20_TEST_COUNT = 4
_RE_S11P31_CPP_TEST = re.compile(r"test_(?:kv_disk|direct_file_rw).*s11p31\.cpp$", re.IGNORECASE)

# Direct #include checks on TUs / headers.
WIRED_INCLUDE_REQUIREMENTS: dict[str, tuple[str, ...]] = {
    "engine/src/kernels/cuda/kv_stream.cu": ("kv_stream_disk_gfx1101.hpp",),
    "engine/src/kernels/cuda/kv_q8.cu": ("kv_stream_disk_gfx1101.hpp",),
    "engine/src/core/layer.cpp": ("kv_disk_backing.hpp",),
    "engine/src/core/session.cpp": ("kv_disk_backing.hpp", "kv_disk_options.hpp"),
    "engine/src/core/conversation_snapshot.cpp": ("kv_disk_backing.hpp",),
    "engine/src/core/verify.cpp": ("kv_disk_backing.hpp",),
    "engine/src/prefill/prefill.cpp": ("kv_disk_backing.hpp",),
    "engine/src/program/generate_cli.hpp": ("kv_disk_options.hpp",),
}

# Active symbol wiring checks in .inl and .cpp files.
WIRED_SYMBOL_REQUIREMENTS: dict[str, tuple[str, ...]] = {
    "engine/src/core/layer_qsa_kv.inl": ("KvDiskRegistry", "kv_stream_resolve_disk_dispatch"),
    "engine/src/core/verify_runtime.inl": ("KvDiskRegistry", "flush_all_layers"),
    "engine/src/core/verify_record_qsa.inl": ("KvDiskRegistry", "kv_stream_resolve_disk_dispatch"),
    "engine/src/prefill/prefill_run_qsa.inl": ("KvDiskRegistry", "kv_disk_pack_from_stage_dispatch"),
    "engine/src/program/generate.cpp": ("--kv-disk", "kv_disk_validate_options"),
}

PROTECTED_PREFIXES: tuple[str, ...] = (
    "engine/include/strata/",
    "engine/src/mix/",
)

_RE_INCLUDE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.MULTILINE)
_RE_FORBIDDEN_VDOT4 = re.compile(r"\bv_dot4_i32_i8\b")
_RE_FORBIDDEN_SIGN_MASK = re.compile(r"\bs_sign_mask\s*\[\s*16\s*\]")
_RE_FORBIDDEN_KV_FP8_ON = re.compile(r"\bSTRATA_KV_FP8\s*=\s*1\b")
_RE_STATIC_ASSERT = re.compile(r"\bstatic_assert\s*\(")


def _strip_comments(text: str, *, is_lean: bool = False) -> str:
    if is_lean:
        text = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
        text = re.sub(r"--[^\n]*", "", text)
        return text
    text = re.sub(r"//[^\n]*", "", text)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return text


def _blank_static_assert_calls(code: str) -> str:
    chars = list(code)
    n = len(chars)
    for m in _RE_STATIC_ASSERT.finditer(code):
        idx = m.end() - 1
        depth = 0
        in_str: str | None = None
        while idx < n:
            c = code[idx]
            if in_str is not None:
                if c == "\\" and idx + 1 < n:
                    if code[idx] != "\n":
                        chars[idx] = " "
                    if code[idx + 1] != "\n":
                        chars[idx + 1] = " "
                    idx += 2
                    continue
                if c == in_str:
                    in_str = None
                if c != "\n":
                    chars[idx] = " "
                idx += 1
                continue
            if c in ('"', "'"):
                in_str = c
                chars[idx] = " "
                idx += 1
                continue
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    break
            idx += 1
    return "".join(chars)


def _find_s11p31_cpp_tests(repo_root: Path) -> list[str]:
    tests_dir = repo_root / "tests"
    if not tests_dir.is_dir():
        return []
    hits: list[str] = []
    for p in sorted(tests_dir.glob("*.cpp")):
        if p.is_file() and _RE_S11P31_CPP_TEST.search(p.name):
            hits.append(p.relative_to(repo_root).as_posix())
    return hits


def _git_lines(repo_root: Path, *args: str) -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


class KvDiskWiringAuditS11p31Test(unittest.TestCase):
    """Wave s11p31 KV disk backing file existence, wiring, hygiene, and isolation audit."""

    def test_all_s11p31_files_exist(self) -> None:
        missing = [rel for rel in REQUIRED_CORE_FILES if not (REPO_ROOT / rel).is_file()]
        self.assertEqual(missing, [], f"Missing required s11p31 file(s): {missing}")

        cpp_tests = _find_s11p31_cpp_tests(REPO_ROOT)
        self.assertGreaterEqual(
            len(cpp_tests),
            EXPECTED_CPP20_TEST_COUNT,
            f"Expected >= {EXPECTED_CPP20_TEST_COUNT} C++20 s11p31 test file(s) under "
            f"tests/, found {len(cpp_tests)}: {cpp_tests}",
        )

    def test_direct_include_and_symbol_wiring(self) -> None:
        failures: list[str] = []
        for rel, required_headers in WIRED_INCLUDE_REQUIREMENTS.items():
            path = REPO_ROOT / rel
            if not path.is_file():
                failures.append(f"{rel}: file does not exist")
                continue
            cleaned = _strip_comments(path.read_text(encoding="utf-8", errors="replace"))
            includes = [Path(m.group(1).replace("\\", "/")).name for m in _RE_INCLUDE.finditer(cleaned)]
            for hdr in required_headers:
                if hdr not in includes:
                    failures.append(f"{rel}: missing direct #include of {hdr}")

        for rel, required_tokens in WIRED_SYMBOL_REQUIREMENTS.items():
            path = REPO_ROOT / rel
            if not path.is_file():
                failures.append(f"{rel}: file does not exist")
                continue
            cleaned = _strip_comments(path.read_text(encoding="utf-8", errors="replace"))
            for tok in required_tokens:
                if tok not in cleaned:
                    failures.append(f"{rel}: missing active wiring token `{tok}`")

        self.assertEqual(failures, [], "Wiring failures:\n" + "\n".join(failures))

    def test_zero_forbidden_patterns_in_new_s11p31_files(self) -> None:
        files_to_scan = list(REQUIRED_CORE_FILES) + _find_s11p31_cpp_tests(REPO_ROOT)
        violations: list[str] = []
        for rel in sorted(set(files_to_scan)):
            path = REPO_ROOT / rel
            if not path.is_file() or path.suffix == ".md":
                continue
            raw = path.read_text(encoding="utf-8", errors="replace")
            cleaned = _strip_comments(raw, is_lean=(path.suffix == ".lean"))
            if path.suffix != ".lean":
                cleaned = _blank_static_assert_calls(cleaned)
            # Allow explicit rejection string literals in kv_disk_options.hpp / test_kv_disk_options_s11p31.cpp
            if path.name in ("kv_disk_options.hpp", "test_kv_disk_options_s11p31.cpp"):
                cleaned = re.sub(r'"[^"]*"', '""', cleaned)
            for label, pat in (
                ("v_dot4_i32_i8", _RE_FORBIDDEN_VDOT4),
                ("s_sign_mask[16]", _RE_FORBIDDEN_SIGN_MASK),
                ("STRATA_KV_FP8=1", _RE_FORBIDDEN_KV_FP8_ON),
            ):
                m = pat.search(cleaned)
                if m:
                    line_no = cleaned.count("\n", 0, m.start()) + 1
                    violations.append(f"{rel}:{line_no}: forbidden pattern `{label}`")
        self.assertEqual(violations, [], "Forbidden pattern(s) found:\n" + "\n".join(violations))

    def test_zero_engine_deletions_and_protected_paths_clean(self) -> None:
        staged_status = _git_lines(REPO_ROOT, "diff", "--cached", "--name-status")
        staged_engine_deletes = [
            line for line in staged_status
            if line.split("\t", 1)[0].startswith("D") and "\tengine/" in line
        ]
        staged_protected = [
            line for line in staged_status
            if any(f"\t{prefix}" in line for prefix in PROTECTED_PREFIXES)
        ]

        wt_status = _git_lines(REPO_ROOT, "status", "--short", "--", "engine/")
        wt_engine_deletes = [line for line in wt_status if line.startswith(("D ", " D", "DD"))]
        wt_protected = _git_lines(REPO_ROOT, "status", "--short", "--", *PROTECTED_PREFIXES)

        self.assertEqual(staged_engine_deletes, [], f"Staged deletion(s) under engine/: {staged_engine_deletes}")
        self.assertEqual(wt_engine_deletes, [], f"Working-tree deletion(s) under engine/: {wt_engine_deletes}")
        self.assertEqual(staged_protected, [], f"Staged change(s) in protected path(s): {staged_protected}")
        self.assertEqual(wt_protected, [], f"Working-tree change(s) in protected path(s): {wt_protected}")


if __name__ == "__main__":
    unittest.main()
