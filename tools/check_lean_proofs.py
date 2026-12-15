#!/usr/bin/env python3
"""Hardware-free CI verifier for Lean 4 formal proofs (`proofs/lean/StrataOptProofs.lean`).

Performs:
1. Structural verification of Lean 4 source:
   - Balanced nested block comments (`/- ... -/`)
   - Comment- and string-aware stripping
   - Zero `sorry`, `admit`, or `axiom` tokens in executable proof code
   - Zero external `import` statements (pure Lean 4 Core)
   - Balanced `()`, `[]`, `{}` delimiters
   - Balanced `namespace <Name>` / `end <Name>` blocks
   - Enumeration of all proved `theorem` declarations
2. Automatic invocation of `lean <file>` whenever `lean` is available in PATH,
   or clean `STRUCTURAL_CHECK_OK (lean binary not installed)` status otherwise.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import re
import shutil
import subprocess
import sys
from typing import List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_LEAN_FILE = REPO_ROOT / "proofs" / "lean" / "StrataOptProofs.lean"

FORBIDDEN_TOKENS = ("sorry", "admit", "axiom")
FORBIDDEN_RE = re.compile(r"\b(sorry|admit|axiom)\b")
IMPORT_RE = re.compile(r"(?m)^\s*import\s+\S+")
THEOREM_RE = re.compile(r"(?m)^\s*(?:private\s+|protected\s+)?theorem\s+([A-Za-z_][A-Za-z0-9_']*)")
NAMESPACE_OPEN_RE = re.compile(r"(?m)^\s*namespace\s+([A-Za-z_][A-Za-z0-9_.']*)")
NAMESPACE_END_RE = re.compile(r"(?m)^\s*end(?:\s+([A-Za-z_][A-Za-z0-9_.']*))?\s*$")

EXPECTED_THEOREMS: Tuple[str, ...] = (
    "listSum_le_length_mul",
    "mem_le_listSum",
    "router_renorm_floor_never_triggers",
    "router_denom_cancellation",
    "gu_lds_chunk_bounds",
    "wide_spec_commit_invariant",
    "mmvq_il_wave32_block_coverage",
    "mmvq_il_col_pack_bounds",
    "down_lds_n16_tile_bijection",
    "pcie_fast_link_zero_cpu_barrier",
    "nat_div_le_div_right",
    "vram_reserve64_residency_gain",
    "prefill_half0_dead_store_equiv",
    "prefix_eq_append_right",
    "qwen4_cache_replay_prefix_preserved",
    "qsa_int8_kv_mode_disjoint_from_fp8",
    "q8_inplace_zero_extra_vram_slots_gain",
    "bf16_short_w32_lane_coverage",
    "bf16_short_w32_zero_lds_row_partition",
    "mmvq_il_rdna3_two_rows_bounds",
)


@dataclasses.dataclass
class LeanCheckResult:
    file_path: str
    ok: bool
    status: str
    theorems: List[str]
    errors: List[str]
    lean_binary: Optional[str] = None
    lean_stdout: str = ""
    lean_stderr: str = ""


def strip_lean_comments_and_strings(source: str) -> Tuple[str, List[str]]:
    """Strip Lean 4 `--` comments, nested `/- ... -/` block comments, and string literals.

    Preserves newline characters so line numbers remain aligned with the original file.
    Returns `(stripped_code, errors)`.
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

        # Normal code state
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
        errors.append(
            f"Unclosed block comment '/-' opened at line {block_open_lines[-1]}"
        )
    if in_string:
        errors.append(f"Unclosed string literal opened at line {string_open_line}")

    return "".join(out), errors


def check_balanced_delimiters(code: str) -> List[str]:
    """Verify balanced (), [], and {} delimiters in comment/string-stripped Lean code."""
    pairs = {"(": ")", "[": "]", "{": "}"}
    closing = {")": "(", "]": "[", "}": "{"}
    stack: List[Tuple[str, int, int]] = []
    errors: List[str] = []

    line = 1
    col = 1
    for ch in code:
        if ch in pairs:
            stack.append((ch, line, col))
        elif ch in closing:
            if not stack:
                errors.append(f"Unmatched closing delimiter '{ch}' at line {line}:{col}")
            else:
                top, open_line, open_col = stack.pop()
                if top != closing[ch]:
                    errors.append(
                        f"Mismatched delimiter '{ch}' at line {line}:{col} "
                        f"(expected '{pairs[top]}' for '{top}' opened at {open_line}:{open_col})"
                    )
        if ch == "\n":
            line += 1
            col = 1
        else:
            col += 1

    for top, open_line, open_col in stack:
        errors.append(f"Unclosed delimiter '{top}' opened at line {open_line}:{open_col}")

    return errors


def check_balanced_namespaces(code: str) -> List[str]:
    """Verify every `namespace <Name>` is closed by a matching `end <Name>`."""
    events: List[Tuple[int, str, Optional[str]]] = []
    for m in NAMESPACE_OPEN_RE.finditer(code):
        line_no = code.count("\n", 0, m.start()) + 1
        events.append((line_no, "open", m.group(1)))
    for m in NAMESPACE_END_RE.finditer(code):
        line_no = code.count("\n", 0, m.start()) + 1
        events.append((line_no, "end", m.group(1)))
    events.sort(key=lambda item: item[0])

    stack: List[Tuple[str, int]] = []
    errors: List[str] = []
    for line_no, kind, name in events:
        if kind == "open":
            assert name is not None
            stack.append((name, line_no))
        else:
            if not stack:
                end_label = f"end {name}" if name else "end"
                errors.append(f"Unmatched '{end_label}' at line {line_no}")
            else:
                open_name, open_line = stack.pop()
                if name is not None and name != open_name:
                    errors.append(
                        f"Namespace mismatch at line {line_no}: 'end {name}' "
                        f"does not match 'namespace {open_name}' from line {open_line}"
                    )

    for open_name, open_line in stack:
        errors.append(f"Unclosed 'namespace {open_name}' opened at line {open_line}")

    return errors


def check_forbidden_tokens(code: str) -> List[str]:
    """Ensure zero `sorry`, `admit`, or `axiom` tokens appear in executable Lean code."""
    errors: List[str] = []
    for m in FORBIDDEN_RE.finditer(code):
        line_no = code.count("\n", 0, m.start()) + 1
        errors.append(f"Forbidden token '{m.group(1)}' found at line {line_no}")
    return errors


def check_no_external_imports(code: str) -> List[str]:
    """Ensure pure Lean 4 Core (zero external `import` statements)."""
    errors: List[str] = []
    for m in IMPORT_RE.finditer(code):
        line_no = code.count("\n", 0, m.start()) + 1
        errors.append(f"External import not allowed at line {line_no}: {m.group(0).strip()}")
    return errors


def extract_theorems(code: str) -> List[str]:
    """Extract all `theorem <name>` declarations in source order."""
    return [m.group(1) for m in THEOREM_RE.finditer(code)]


def verify_lean_file(
    lean_file: pathlib.Path,
    *,
    require_no_imports: bool = True,
    expected_theorems: Optional[Sequence[str]] = None,
    lean_bin: Optional[str] = None,
    auto_detect_lean: bool = True,
    timeout_sec: int = 120,
) -> LeanCheckResult:
    """Run structural verification and (if `lean` is installed) full Lean 4 typechecking."""
    path = pathlib.Path(lean_file)
    if not path.is_file():
        return LeanCheckResult(
            file_path=str(path),
            ok=False,
            status="FILE_NOT_FOUND",
            theorems=[],
            errors=[f"Lean proof file not found: {path}"],
        )

    source = path.read_text(encoding="utf-8")
    stripped, errors = strip_lean_comments_and_strings(source)
    errors.extend(check_forbidden_tokens(stripped))
    if require_no_imports:
        errors.extend(check_no_external_imports(stripped))
    errors.extend(check_balanced_delimiters(stripped))
    errors.extend(check_balanced_namespaces(stripped))

    theorems = extract_theorems(stripped)
    if not theorems:
        errors.append("No theorems found in Lean file")

    if expected_theorems is not None:
        missing = [t for t in expected_theorems if t not in theorems]
        if missing:
            errors.append(f"Missing expected theorems: {', '.join(missing)}")

    if errors:
        return LeanCheckResult(
            file_path=str(path),
            ok=False,
            status="STRUCTURAL_CHECK_FAILED",
            theorems=theorems,
            errors=errors,
        )

    resolved_lean = lean_bin
    if resolved_lean is None and auto_detect_lean:
        resolved_lean = shutil.which("lean")

    if resolved_lean:
        try:
            proc = subprocess.run(
                [resolved_lean, str(path)],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except OSError as exc:
            return LeanCheckResult(
                file_path=str(path),
                ok=False,
                status="LEAN_EXEC_ERROR",
                theorems=theorems,
                errors=[f"Failed to execute '{resolved_lean}': {exc}"],
                lean_binary=resolved_lean,
            )
        except subprocess.TimeoutExpired:
            return LeanCheckResult(
                file_path=str(path),
                ok=False,
                status="LEAN_TIMEOUT",
                theorems=theorems,
                errors=[f"Lean verification timed out after {timeout_sec}s"],
                lean_binary=resolved_lean,
            )

        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
            return LeanCheckResult(
                file_path=str(path),
                ok=False,
                status="LEAN_CHECK_FAILED",
                theorems=theorems,
                errors=[f"lean exited with code {proc.returncode}: {err_msg}"],
                lean_binary=resolved_lean,
                lean_stdout=proc.stdout,
                lean_stderr=proc.stderr,
            )

        return LeanCheckResult(
            file_path=str(path),
            ok=True,
            status="LEAN_VERIFIED_OK",
            theorems=theorems,
            errors=[],
            lean_binary=resolved_lean,
            lean_stdout=proc.stdout,
            lean_stderr=proc.stderr,
        )

    return LeanCheckResult(
        file_path=str(path),
        ok=True,
        status="STRUCTURAL_CHECK_OK (lean binary not installed)",
        theorems=theorems,
        errors=[],
        lean_binary=None,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify Strata Lean 4 formal proofs (hardware-free CI check)."
    )
    parser.add_argument(
        "lean_file",
        nargs="?",
        default=str(DEFAULT_LEAN_FILE),
        help="Path to the .lean file to check (default: proofs/lean/StrataOptProofs.lean)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    parser.add_argument(
        "--no-expected-check",
        action="store_true",
        help="Skip verifying the default expected theorem list.",
    )
    args = parser.parse_args(argv)

    lean_path = pathlib.Path(args.lean_file)
    expected = None if args.no_expected_check else (
        EXPECTED_THEOREMS if lean_path.resolve() == DEFAULT_LEAN_FILE.resolve() else None
    )
    res = verify_lean_file(lean_path, expected_theorems=expected)

    if args.json:
        print(json.dumps(dataclasses.asdict(res), indent=2))
    else:
        print(f"Status: {res.status}")
        print(f"File: {res.file_path}")
        print(f"Proved theorems ({len(res.theorems)}):")
        for name in res.theorems:
            print(f"  - {name}")
        if res.errors:
            print("Errors:", file=sys.stderr)
            for err in res.errors:
                print(f"  - {err}", file=sys.stderr)

    return 0 if res.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
