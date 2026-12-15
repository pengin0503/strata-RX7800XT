#!/usr/bin/env python3
"""Static & Invariant Audit Gate for RX 7800 XT Decode 200 Redesign.

Fast, hardware-free static auditor checking modified or target engine source files for:
  1. Zero `static const ... std::getenv` (breaks runtime A/B toggling)
  2. Zero raw `atoi`/`atol`/`atoll`/`atof(std::getenv(...))` (null-deref UB / unsafe parsing)
  3. Zero DPP `bound_ctrl=false` / `bound_ctrl=0` hazards on gfx1101/RDNA3
  4. Balanced `#if`/`#ifdef`/`#ifndef` ... `#endif` preprocessor blocks
  5. `audit_shared_align.py` P0=0 P1=0 P2=0 (ROCm/TheRock#10272 LDS alignment)

Pure Python 3.11+ standard library; zero hardware required.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Sequence

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import audit_shared_align as ASA  # noqa: E402

ENGINE_SOURCE_EXTS: frozenset[str] = frozenset(
    {".cu", ".cuh", ".hip", ".cpp", ".cc", ".cxx", ".c", ".hpp", ".hh", ".h", ".inl", ".inc"}
)

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")
_RE_STRING_LITERAL = re.compile(r'"(?:\\.|[^"\\])*"')

# 1. static const ... std::getenv (or getenv)
_RE_STATIC_CONST_GETENV = re.compile(
    r"\bstatic\s+(?:const|constexpr)\b[^;{}]*?\b(?:std::)?getenv\s*\(",
    re.MULTILINE,
)

# 2. raw atoi/atol/atoll/atof(std::getenv(...))
_RE_RAW_ATOI_GETENV = re.compile(
    r"\b(?:std::)?(?:atoi|atol|atoll|atof)\s*\(\s*(?:std::)?getenv\s*\(",
    re.MULTILINE,
)

# 3. DPP bound_ctrl=false / bound_ctrl=0 hazards
_RE_BOUND_CTRL_ASSIGN = re.compile(
    r"\bbound_ctrl\s*=\s*(?:false|0)\b",
    re.MULTILINE,
)
_RE_DPP_BUILTIN = re.compile(
    r"\b__builtin_amdgcn_(?:update_dpp|mov_dpp)\s*\(",
    re.MULTILINE,
)

# 4. Preprocessor directive matcher
_RE_PP_DIRECTIVE = re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif|elifdef|elifndef|else|endif)\b")


@dataclass(frozen=True)
class AuditViolation:
    check: str
    file: str
    line: int
    message: str
    snippet: str


def _strip_comments_preserve_lines(src: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        return "\n" * match.group(0).count("\n")

    no_block = _RE_BLOCK_COMMENT.sub(_repl, src)
    return _RE_LINE_COMMENT.sub("", no_block)


def _strip_strings_preserve_lines(src: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        return '""' + ("\n" * match.group(0).count("\n"))

    return _RE_STRING_LITERAL.sub(_repl, src)


def _line_snippet(lines: Sequence[str], line_no: int) -> str:
    if 1 <= line_no <= len(lines):
        return lines[line_no - 1].strip()[:140]
    return ""


def _split_top_level_args(call_body: str) -> list[str]:
    args: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(call_body):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            args.append(call_body[start:idx].strip())
            start = idx + 1
    tail = call_body[start:].strip()
    if tail:
        args.append(tail)
    return args


def _find_matching_paren(text: str, open_idx: int) -> int:
    depth = 0
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return idx
    return -1


def check_static_const_getenv(cleaned: str, raw_lines: Sequence[str], filename: str) -> list[AuditViolation]:
    violations: list[AuditViolation] = []
    for match in _RE_STATIC_CONST_GETENV.finditer(cleaned):
        line_no = cleaned.count("\n", 0, match.start()) + 1
        violations.append(
            AuditViolation(
                check="static_const_getenv",
                file=filename,
                line=line_no,
                message="Disallowed `static const ... getenv(...)` caches toggle across A/B runs",
                snippet=_line_snippet(raw_lines, line_no),
            )
        )
    return violations


def check_raw_atoi_getenv(cleaned: str, raw_lines: Sequence[str], filename: str) -> list[AuditViolation]:
    violations: list[AuditViolation] = []
    for match in _RE_RAW_ATOI_GETENV.finditer(cleaned):
        line_no = cleaned.count("\n", 0, match.start()) + 1
        violations.append(
            AuditViolation(
                check="raw_atoi_getenv",
                file=filename,
                line=line_no,
                message="Disallowed raw `atoi/atol/atoll/atof(getenv(...))` (UB on nullptr); use safe env parser",
                snippet=_line_snippet(raw_lines, line_no),
            )
        )
    return violations


def check_dpp_bound_ctrl(cleaned: str, raw_lines: Sequence[str], filename: str) -> list[AuditViolation]:
    violations: list[AuditViolation] = []
    seen_lines: set[int] = set()

    for match in _RE_BOUND_CTRL_ASSIGN.finditer(cleaned):
        line_no = cleaned.count("\n", 0, match.start()) + 1
        seen_lines.add(line_no)
        violations.append(
            AuditViolation(
                check="dpp_bound_ctrl_false",
                file=filename,
                line=line_no,
                message="DPP hazard: `bound_ctrl=false/0` can read stale lane values on gfx1101",
                snippet=_line_snippet(raw_lines, line_no),
            )
        )

    for match in _RE_DPP_BUILTIN.finditer(cleaned):
        open_idx = match.end() - 1
        close_idx = _find_matching_paren(cleaned, open_idx)
        if close_idx == -1:
            continue
        body = cleaned[open_idx + 1 : close_idx]
        args = _split_top_level_args(body)
        is_update = "update_dpp" in match.group(0)
        expected_args = 6 if is_update else 5
        if len(args) >= expected_args:
            bound_arg = args[-1].strip()
            if bound_arg in ("false", "0", "0u", "0U", "false /*bound_ctrl*/"):
                line_no = cleaned.count("\n", 0, match.start()) + 1
                if line_no not in seen_lines:
                    seen_lines.add(line_no)
                    violations.append(
                        AuditViolation(
                            check="dpp_bound_ctrl_false",
                            file=filename,
                            line=line_no,
                            message=(
                                f"DPP hazard: `{match.group(0).rstrip('(').strip()}` called with "
                                f"bound_ctrl={bound_arg} (must be true/1)"
                            ),
                            snippet=_line_snippet(raw_lines, line_no),
                        )
                    )
    return violations


def check_balanced_if_endif(cleaned: str, raw_lines: Sequence[str], filename: str) -> list[AuditViolation]:
    violations: list[AuditViolation] = []
    stack: list[tuple[str, int]] = []
    lines = cleaned.splitlines()
    for idx, line in enumerate(lines, start=1):
        match = _RE_PP_DIRECTIVE.match(line)
        if not match:
            continue
        directive = match.group(1)
        if directive in ("if", "ifdef", "ifndef"):
            stack.append((directive, idx))
        elif directive in ("elif", "elifdef", "elifndef", "else"):
            if not stack:
                violations.append(
                    AuditViolation(
                        check="balanced_if_endif",
                        file=filename,
                        line=idx,
                        message=f"Unmatched `#{directive}` without opening `#if/#ifdef/#ifndef`",
                        snippet=_line_snippet(raw_lines, idx),
                    )
                )
        elif directive == "endif":
            if not stack:
                violations.append(
                    AuditViolation(
                        check="balanced_if_endif",
                        file=filename,
                        line=idx,
                        message="Unmatched `#endif` without opening `#if/#ifdef/#ifndef`",
                        snippet=_line_snippet(raw_lines, idx),
                    )
                )
            else:
                stack.pop()

    for directive, open_line in stack:
        violations.append(
            AuditViolation(
                check="balanced_if_endif",
                file=filename,
                line=open_line,
                message=f"Unclosed `#{directive}` opened at line {open_line} (missing `#endif`)",
                snippet=_line_snippet(raw_lines, open_line),
            )
        )
    return violations


def audit_source_text(text: str, *, filename: str = "<memory>", check_shared_align: bool = True) -> dict[str, Any]:
    """Run all 5 static & invariant checks on a single source text."""
    raw_lines = text.splitlines()
    no_comments = _strip_comments_preserve_lines(text)
    cleaned = _strip_strings_preserve_lines(no_comments)

    violations: list[AuditViolation] = []
    violations.extend(check_static_const_getenv(cleaned, raw_lines, filename))
    violations.extend(check_raw_atoi_getenv(cleaned, raw_lines, filename))
    violations.extend(check_dpp_bound_ctrl(cleaned, raw_lines, filename))
    violations.extend(check_balanced_if_endif(no_comments, raw_lines, filename))

    shared_counts = {"P0": 0, "P1": 0, "P2": 0}
    if check_shared_align:
        sa_findings = ASA.audit_source_text(text, filename=filename)
        for item in sa_findings:
            shared_counts[item.severity] += 1
            violations.append(
                AuditViolation(
                    check="shared_align",
                    file=filename,
                    line=item.line,
                    message=f"[{item.severity}] {item.symbol}: {item.reason} -> {item.suggestion}",
                    snippet=_line_snippet(raw_lines, item.line),
                )
            )

    return {
        "file": filename,
        "passed": len(violations) == 0,
        "shared_align_counts": shared_counts,
        "violations": [asdict(v) for v in violations],
    }


def _collect_git_diff_files(repo_root: Path, base_ref: str) -> list[Path]:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "diff", "--name-only", base_ref],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git diff failed for ref {base_ref!r}: {proc.stderr.strip()}")
    files: list[Path] = []
    for rel in proc.stdout.splitlines():
        rel_s = rel.strip()
        if not rel_s:
            continue
        p = repo_root / rel_s
        if p.is_file() and p.suffix.lower() in ENGINE_SOURCE_EXTS and rel_s.startswith("engine/"):
            files.append(p)
    return sorted(files)


def collect_target_files(
    paths: Sequence[Path],
    *,
    tier0_only: bool = False,
    git_diff_ref: str | None = None,
    repo_root: Path | None = None,
) -> list[Path]:
    if git_diff_ref is not None:
        root = repo_root or Path.cwd()
        return _collect_git_diff_files(root, git_diff_ref)

    tier0_set = set(ASA.TIER0_FILENAMES)
    collected: list[Path] = []
    seen: set[Path] = set()
    for p in paths:
        if p.is_file():
            candidates = [p]
        elif p.is_dir():
            candidates = sorted(
                f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in ENGINE_SOURCE_EXTS
            )
        else:
            continue
        for f in candidates:
            if tier0_only and f.name not in tier0_set:
                continue
            try:
                rp = f.resolve()
            except OSError:
                rp = f
            if rp not in seen:
                seen.add(rp)
                collected.append(f)
    return collected


def audit_files(files: Sequence[Path]) -> dict[str, Any]:
    """Audit a list of source files and return a consolidated report."""
    all_violations: list[dict[str, Any]] = []
    shared_counts = {"P0": 0, "P1": 0, "P2": 0}
    check_counts: dict[str, int] = {
        "static_const_getenv": 0,
        "raw_atoi_getenv": 0,
        "dpp_bound_ctrl_false": 0,
        "balanced_if_endif": 0,
        "shared_align": 0,
    }

    for f in files:
        text = f.read_text(encoding="utf-8", errors="replace")
        run_sa = f.suffix.lower() in ASA.SOURCE_EXTS
        res = audit_source_text(text, filename=str(f), check_shared_align=run_sa)
        for sev in ("P0", "P1", "P2"):
            shared_counts[sev] += res["shared_align_counts"][sev]
        for v in res["violations"]:
            check_counts[v["check"]] = check_counts.get(v["check"], 0) + 1
            all_violations.append(v)

    shared_align_ok = shared_counts["P0"] == 0 and shared_counts["P1"] == 0 and shared_counts["P2"] == 0
    passed = len(all_violations) == 0 and shared_align_ok
    return {
        "passed": passed,
        "files_scanned": len(files),
        "shared_align": {
            "pass": shared_align_ok,
            "counts": shared_counts,
            "summary": f"P0={shared_counts['P0']} P1={shared_counts['P1']} P2={shared_counts['P2']}",
        },
        "check_counts": check_counts,
        "violations": all_violations,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="audit_decode200_redesign.py",
        description="Static & Invariant Audit Gate for RX 7800 XT Decode 200 Redesign.",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        default=[],
        help="Engine source files or directories to audit",
    )
    parser.add_argument(
        "--git-diff",
        dest="git_diff_ref",
        default=None,
        help="Audit modified engine/ files relative to a git ref (e.g. HEAD or base commit SHA)",
    )
    parser.add_argument(
        "--tier0",
        action="store_true",
        help="Restrict directory scan to the 7 Tier-0 RX 7800 XT HIP files",
    )
    parser.add_argument("--repo-root", type=Path, default=None, help="Repository root for --git-diff")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    args = parser.parse_args(argv)

    target_paths = args.paths if args.paths else [Path("engine/src")]
    try:
        files = collect_target_files(
            target_paths,
            tier0_only=args.tier0 or (not args.paths and args.git_diff_ref is None),
            git_diff_ref=args.git_diff_ref,
            repo_root=args.repo_root,
        )
        report = audit_files(files)
    except (OSError, RuntimeError) as exc:
        err = {"passed": False, "error": str(exc)}
        if args.as_json:
            print(json.dumps(err, indent=2, ensure_ascii=False))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.as_json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        status = "PASS" if report["passed"] else "FAIL"
        sa_sum = report["shared_align"]["summary"]
        print(
            f"[{status}] Audited {report['files_scanned']} files | "
            f"shared_align({sa_sum}) | violations={len(report['violations'])}"
        )
        for v in report["violations"]:
            print(f"  [{v['check']}] {v['file']}:{v['line']} {v['message']}")

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
