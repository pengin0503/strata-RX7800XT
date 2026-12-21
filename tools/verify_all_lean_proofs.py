#!/usr/bin/env python3
"""Unified Lean 4 full-suite verifier for all files under `proofs/lean/`.

Features:
- Discovers all `.lean` files under `proofs/lean/` (recursively or flat, sorted).
- Auto-detects the `lean` compiler (`/home/spark/.elan/bin/lean`, then `PATH`).
- Scans comment- and string-stripped Lean 4 source for:
  - `theorem` and `lemma` declarations (exact per-file and total counts)
  - forbidden proof holes (`sorry`, `admit`, `axiom`)
  - unbalanced comments or unclosed string literals
- Modes:
  - Default (full): compiles every discovered `.lean` file in parallel via
    `concurrent.futures.ThreadPoolExecutor` and checks `sorry=0` across all files.
  - `--quick`: compiles `StrataOptProofs.lean` and scans all discovered `.lean`
    files for `sorry=0` (and `admit=0`, `axiom=0`) + theorem/lemma counts.
  - `--self-test`: runs built-in checks on the theorem/sorry scanner and file
    discovery logic using temporary files (no external compiler required).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import dataclasses
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_PROOFS_DIR = REPO_ROOT / "proofs" / "lean"
QUICK_TARGET_NAME = "StrataOptProofs.lean"
ELAN_LEAN_PATH = pathlib.Path("/home/spark/.elan/bin/lean")

FORBIDDEN_RE = re.compile(r"\b(sorry|admit|axiom)\b")
DECL_RE = re.compile(
    r"(?m)^\s*(?:(?:private|protected|noncomputable|unsafe|partial)\s+|@\[[^\]]*\]\s*)*"
    r"(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_.']*)"
)


@dataclasses.dataclass
class LeanFileResult:
    name: str
    path: str
    ok: bool
    compiled: bool
    status: str
    theorem_count: int
    theorems: List[str]
    sorry_count: int
    forbidden_tokens: List[str]
    returncode: Optional[int]
    duration_s: float
    errors: List[str]
    stderr: str = ""
    stdout: str = ""


def resolve_lean_binary(explicit: Optional[str] = None) -> Optional[str]:
    """Return path to the `lean` executable, preferring explicit, elan, then PATH."""
    if explicit:
        found = shutil.which(explicit)
        if found:
            return found
        p = pathlib.Path(explicit)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
        return None
    if ELAN_LEAN_PATH.is_file() and os.access(ELAN_LEAN_PATH, os.X_OK):
        return str(ELAN_LEAN_PATH)
    return shutil.which("lean")


def discover_lean_files(proofs_dir: pathlib.Path) -> List[pathlib.Path]:
    """Discover and return all `.lean` files under `proofs_dir` in sorted order."""
    if not proofs_dir.is_dir():
        return []
    return sorted(p for p in proofs_dir.rglob("*.lean") if p.is_file())


def strip_lean_comments_and_strings(source: str) -> Tuple[str, List[str]]:
    """Strip Lean 4 `--` comments, nested `/- ... -/` block comments, and string literals.

    Preserves newlines so line numbers match the original file.
    """
    out: List[str] = []
    errors: List[str] = []
    i = 0
    n = len(source)
    line = 1
    block_depth = 0
    block_open_lines: List[int] = []
    in_line_comment = False
    in_string = False
    string_open_line = 1

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                out.append("\n")
                line += 1
            else:
                out.append(" ")
            i += 1
            continue

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                block_open_lines.append(line)
                out.append("  ")
                i += 2
                continue
            if ch == "-" and nxt == "/":
                block_depth -= 1
                block_open_lines.pop()
                out.append("  ")
                i += 2
                continue
            if ch == "\n":
                out.append("\n")
                line += 1
            else:
                out.append(" ")
            i += 1
            continue

        if in_string:
            if ch == "\\" and i + 1 < n:
                if nxt == "\n":
                    out.append(" \n")
                    line += 1
                else:
                    out.append("  ")
                i += 2
                continue
            if ch == '"':
                in_string = False
                out.append(" ")
                i += 1
                continue
            if ch == "\n":
                out.append("\n")
                line += 1
            else:
                out.append(" ")
            i += 1
            continue

        if ch == "-" and nxt == "-":
            in_line_comment = True
            out.append("  ")
            i += 2
            continue
        if ch == "/" and nxt == "-":
            block_depth = 1
            block_open_lines.append(line)
            out.append("  ")
            i += 2
            continue
        if ch == "-" and nxt == "/":
            errors.append(f"Unmatched block comment close '-/' at line {line}")
            out.append("  ")
            i += 2
            continue
        if ch == '"':
            in_string = True
            string_open_line = line
            out.append(" ")
            i += 1
            continue

        out.append(ch)
        if ch == "\n":
            line += 1
        i += 1

    if block_depth > 0:
        errors.append(f"Unclosed block comment '/-' opened at line {block_open_lines[-1]}")
    if in_string:
        errors.append(f"Unclosed string literal opened at line {string_open_line}")

    return "".join(out), errors


def scan_lean_source(source: str) -> Tuple[List[str], List[str], List[str]]:
    """Return `(declarations, forbidden_tokens, scan_errors)` from Lean 4 source."""
    stripped, errors = strip_lean_comments_and_strings(source)
    decls = DECL_RE.findall(stripped)
    forbidden = FORBIDDEN_RE.findall(stripped)
    return decls, forbidden, errors


def verify_one_file(
    path: pathlib.Path,
    proofs_dir: pathlib.Path,
    lean_bin: Optional[str],
    should_compile: bool,
    timeout_s: float,
) -> LeanFileResult:
    """Scan and optionally compile a single Lean 4 file."""
    rel_name = path.relative_to(proofs_dir).as_posix()
    t0 = time.monotonic()
    errors: List[str] = []

    try:
        source = path.read_text(encoding="utf-8")
    except OSError as exc:
        return LeanFileResult(
            name=rel_name,
            path=str(path),
            ok=False,
            compiled=False,
            status="READ_ERROR",
            theorem_count=0,
            theorems=[],
            sorry_count=0,
            forbidden_tokens=[],
            returncode=None,
            duration_s=time.monotonic() - t0,
            errors=[f"Failed to read file: {exc}"],
        )

    decls, forbidden, scan_errors = scan_lean_source(source)
    sorry_count = sum(1 for tok in forbidden if tok == "sorry")
    errors.extend(scan_errors)
    if forbidden:
        counts = {tok: forbidden.count(tok) for tok in sorted(set(forbidden))}
        errors.append(f"Forbidden token(s) found: {counts}")

    compiled = False
    returncode: Optional[int] = None
    stderr = ""
    stdout = ""

    if should_compile:
        if not lean_bin:
            errors.append("Lean binary not found (checked /home/spark/.elan/bin/lean and PATH)")
        else:
            try:
                proc = subprocess.run(
                    [lean_bin, str(path)],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
                compiled = True
                returncode = proc.returncode
                stdout = proc.stdout.strip()
                stderr = proc.stderr.strip()
                if proc.returncode != 0:
                    errors.append(f"lean exited with code {proc.returncode}")
            except subprocess.TimeoutExpired:
                errors.append(f"lean timed out after {timeout_s:.1f}s")
            except OSError as exc:
                errors.append(f"Failed to execute lean: {exc}")

    ok = len(errors) == 0
    if not ok:
        status = "FAIL"
    elif should_compile:
        status = "PASS"
    else:
        status = "SCAN_OK"

    return LeanFileResult(
        name=rel_name,
        path=str(path),
        ok=ok,
        compiled=compiled,
        status=status,
        theorem_count=len(decls),
        theorems=decls,
        sorry_count=sorry_count,
        forbidden_tokens=forbidden,
        returncode=returncode,
        duration_s=time.monotonic() - t0,
        errors=errors,
        stderr=stderr,
        stdout=stdout,
    )


def verify_all(
    proofs_dir: pathlib.Path = DEFAULT_PROOFS_DIR,
    quick: bool = False,
    lean_bin: Optional[str] = None,
    max_workers: Optional[int] = None,
    timeout_s: float = 180.0,
) -> Tuple[bool, List[LeanFileResult], Optional[str]]:
    """Verify all Lean files under `proofs_dir` (full parallel compile or `--quick`)."""
    files = discover_lean_files(proofs_dir)
    if not files:
        return False, [], lean_bin

    resolved_lean = resolve_lean_binary(lean_bin)
    workers = max_workers if max_workers and max_workers > 0 else min(8, os.cpu_count() or 4, len(files))

    def _run(p: pathlib.Path) -> LeanFileResult:
        should_compile = (not quick) or (p.name == QUICK_TARGET_NAME)
        return verify_one_file(
            path=p,
            proofs_dir=proofs_dir,
            lean_bin=resolved_lean,
            should_compile=should_compile,
            timeout_s=timeout_s,
        )

    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(_run, files))

    results.sort(key=lambda r: r.name)
    all_ok = all(r.ok for r in results)
    if quick and not any(r.name == QUICK_TARGET_NAME and r.compiled for r in results):
        all_ok = False
    return all_ok, results, resolved_lean


def run_self_test() -> int:
    """Validate theorem/sorry scanner and file discovery without calling `lean`."""
    sample_clean = """
    -- line comment mentioning sorry and theorem fake_a
    /- nested comment /- sorry admit axiom -/
       theorem fake_b : True := by trivial -/
    namespace Demo
    def msg : String := "sorry inside string theorem fake_c"
    theorem t1 : 1 = 1 := rfl
    private lemma l1 : True := trivial
    @[simp] theorem t2 : 2 = 2 := rfl
    protected theorem t3 : 3 = 3 := rfl
    end Demo
    """
    decls, forbidden, errors = scan_lean_source(sample_clean)
    assert errors == [], f"Unexpected scan errors: {errors}"
    assert decls == ["t1", "l1", "t2", "t3"], f"Unexpected decls: {decls}"
    assert forbidden == [], f"Unexpected forbidden tokens: {forbidden}"

    sample_bad = "theorem bad : False := by\n  sorry\n"
    decls_b, forbidden_b, errors_b = scan_lean_source(sample_bad)
    assert errors_b == [], f"Unexpected scan errors: {errors_b}"
    assert decls_b == ["bad"], f"Unexpected decls: {decls_b}"
    assert forbidden_b == ["sorry"], f"Expected sorry token, got: {forbidden_b}"

    sample_unclosed = "/- unclosed comment\ntheorem x : True := trivial\n"
    _, _, errors_u = scan_lean_source(sample_unclosed)
    assert errors_u, "Expected error for unclosed block comment"

    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        (root / "B.lean").write_text("theorem b : True := trivial\n", encoding="utf-8")
        (root / "A.lean").write_text("theorem a : True := trivial\n", encoding="utf-8")
        (root / "notes.txt").write_text("ignore\n", encoding="utf-8")
        found = discover_lean_files(root)
        names = [p.name for p in found]
        assert names == ["A.lean", "B.lean"], f"Unexpected discovery result: {names}"

    print("SELF_TEST PASS: scanner (comments/strings/theorems/lemmas/sorry) and file discovery OK")
    return 0


def format_report(
    results: Sequence[LeanFileResult],
    lean_bin: Optional[str],
    quick: bool,
    all_ok: bool,
) -> str:
    mode = "quick" if quick else "full"
    lines = [
        f"Lean 4 Unified Verification ({mode} mode)",
        f"lean binary: {lean_bin or 'NOT FOUND'}",
        f"files discovered: {len(results)}",
        "",
    ]
    total_thms = 0
    total_sorry = 0
    pass_count = 0
    for r in results:
        total_thms += r.theorem_count
        total_sorry += r.sorry_count
        if r.ok:
            pass_count += 1
        comp_tag = "compiled" if r.compiled else "scanned"
        lines.append(
            f"  {r.status:7s}  {comp_tag:8s}  {r.duration_s:6.2f}s  "
            f"thm={r.theorem_count:3d}  sorry={r.sorry_count}  {r.name}"
        )
        for err in r.errors:
            lines.append(f"    ERROR: {err}")
        if r.returncode not in (None, 0) and r.stderr:
            snippet = r.stderr.splitlines()[:5]
            for sline in snippet:
                lines.append(f"    stderr: {sline}")
    lines.extend(
        [
            "",
            f"SUMMARY: {pass_count}/{len(results)} PASS, "
            f"total_theorems={total_thms}, total_sorry={total_sorry}",
            f"OVERALL: {'PASS' if all_ok else 'FAIL'}",
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified verifier for all Lean 4 proof files under proofs/lean/."
    )
    parser.add_argument(
        "--proofs-dir",
        type=pathlib.Path,
        default=DEFAULT_PROOFS_DIR,
        help="Directory containing .lean files (default: proofs/lean/).",
    )
    parser.add_argument(
        "--lean-bin",
        default=None,
        help="Explicit path to the lean compiler binary.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help=f"Compile only {QUICK_TARGET_NAME} and scan all .lean files for sorry=0.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="Max parallel worker threads for full mode (default: min(8, cpu_count)).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="Per-file lean compile timeout in seconds (default: 180).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in unit checks for theorem/sorry scanning and file discovery.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    all_ok, results, resolved_lean = verify_all(
        proofs_dir=args.proofs_dir,
        quick=args.quick,
        lean_bin=args.lean_bin,
        max_workers=args.jobs,
        timeout_s=args.timeout,
    )

    if args.json:
        payload = {
            "mode": "quick" if args.quick else "full",
            "lean_bin": resolved_lean,
            "ok": all_ok,
            "file_count": len(results),
            "pass_count": sum(1 for r in results if r.ok),
            "total_theorems": sum(r.theorem_count for r in results),
            "total_sorry": sum(r.sorry_count for r in results),
            "files": [dataclasses.asdict(r) for r in results],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(format_report(results, resolved_lean, args.quick, all_ok))

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
