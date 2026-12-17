#!/usr/bin/env python3
"""Static Auditor for ROCm/TheRock#10272 (gfx1101 unaligned __shared__ LDS accesses).

Detects `__shared__` array declarations lacking 16B+ alignment (`__align__(16)`,
`alignas(16)`, `__attribute__((aligned(16)))`, or `STRATA_SHARED_ALIGN16`) and
classifies findings by severity:
  - P0: Unaligned `__shared__` symbol in a file that also performs 16-byte vector
        loads/stores (`float4`, `int4`, `uint4`, `double2`, `ulong2`, `long2`).
  - P1: Unaligned `__shared__` symbol in a file with 8-byte vector accesses
        (`float2`, `int2`, `uint2`, `half2`, `__half2`, `__hip_bfloat162`).
  - P2: Other unaligned `__shared__` array declarations.

Pure Python 3.11+ standard library; zero hardware required.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import sys
from typing import Sequence

TIER0_FILENAMES: tuple[str, ...] = (
    "rdna_mmvq.cu",
    "s_gemv.cu",
    "qsa_select.cu",
    "hip_unsloth_wmma.cu",
    "iq_kernels.cu",
    "q4_qsa_two_pass.cuh",
    "q4_attn.cu",
)

SOURCE_EXTS: frozenset[str] = frozenset({".cu", ".cuh", ".hip", ".hpp", ".h"})

_ALIGN_ATTR_RE = (
    r"(?:"
    r"__align__\s*\(\s*\d+\s*\)"
    r"|alignas\s*\(\s*[^)]+\s*\)"
    r"|__attribute__\s*\(\(\s*aligned\s*\(\s*\d+\s*\)\s*\)\)"
    r"|\bSTRATA_SHARED_ALIGN16\b"
    r")"
)

_RE_SHARED_DECL = re.compile(
    rf"(?P<prefix>(?:{_ALIGN_ATTR_RE}\s*)*)"
    r"(?P<linkage>(?:(?:extern|static)\s+)?)"
    r"__shared__\s+"
    rf"(?P<mid>(?:{_ALIGN_ATTR_RE}\s*|volatile\s+|const\s+)*)"
    r"(?P<type>[A-Za-z_][A-Za-z0-9_:<>\s\*]*?)\s+"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*"
    r"(?P<dims>\[[^\]]*\](?:\s*\[[^\]]*\])*)"
    rf"(?P<suffix>\s*(?:{_ALIGN_ATTR_RE}\s*)*(?:=\s*\{{[^;]*\}})?);",
    re.MULTILINE,
)
_RE_ALIGN16 = re.compile(
    r"(?:"
    r"(?:__align__|alignas)\s*\(\s*(?:16|32|64|128|256|512|1024|2048|4096)\s*\)"
    r"|alignas\s*\(\s*(?:float4|int4|uint4|double2|long2|ulong2)\s*\)"
    r"|__attribute__\s*\(\(\s*aligned\s*\(\s*(?:16|32|64|128|256|512|1024|2048|4096)\s*\)\s*\)\)"
    r"|\bSTRATA_SHARED_ALIGN16\b"
    r")"
)
_RE_VEC16 = re.compile(r"\b(?:float4|int4|uint4|double2|ulong2|long2|ushort8|short8)\b")
_RE_VEC8 = re.compile(r"\b(?:float2|int2|uint2|half2|__half2|__hip_bfloat162|ushort4|short4)\b")
_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")

SEVERITY_ORDER: dict[str, int] = {"P0": 0, "P1": 1, "P2": 2}


@dataclass(frozen=True)
class SharedAlignFinding:
    file: str
    line: int
    symbol: str
    decl_type: str
    severity: str
    reason: str
    suggestion: str


def _strip_comments_preserve_lines(src: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        return "\n" * match.group(0).count("\n")

    no_block = _RE_BLOCK_COMMENT.sub(_repl, src)
    return _RE_LINE_COMMENT.sub("", no_block)


def audit_source_text(text: str, *, filename: str = "<memory>") -> list[SharedAlignFinding]:
    cleaned = _strip_comments_preserve_lines(text)
    has_vec16 = bool(_RE_VEC16.search(cleaned))
    has_vec8 = bool(_RE_VEC8.search(cleaned))

    findings: list[SharedAlignFinding] = []
    for match in _RE_SHARED_DECL.finditer(cleaned):
        decl_text = match.group(0)
        if _RE_ALIGN16.search(decl_text):
            continue
        decl_type = " ".join(match.group("type").split())
        if _RE_VEC16.search(decl_type):
            continue
        symbol = match.group("name")
        line_no = cleaned.count("\n", 0, match.start()) + 1
        if has_vec16:
            sev = "P0"
            reason = "Unaligned __shared__ array in file with 16-byte vector accesses (TheRock#10272 risk)"
        elif has_vec8:
            sev = "P1"
            reason = "Unaligned __shared__ array in file with 8-byte vector accesses"
        else:
            sev = "P2"
            reason = "Unaligned __shared__ array (missing __align__(16))"
        linkage_kw = match.group("linkage")
        suggestion = f"{linkage_kw}__shared__ __align__(16) {decl_type} {symbol}{match.group('dims')};"
        findings.append(SharedAlignFinding(
            file=filename,
            line=line_no,
            symbol=symbol,
            decl_type=decl_type,
            severity=sev,
            reason=reason,
            suggestion=suggestion,
        ))
    return findings


def collect_target_files(paths: Sequence[Path], *, tier0_only: bool = False) -> list[Path]:
    tier0_set = set(TIER0_FILENAMES)
    collected: list[Path] = []
    seen: set[Path] = set()
    for p in paths:
        if p.is_file():
            candidates = [p]
        elif p.is_dir():
            candidates = sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in SOURCE_EXTS)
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


def audit_paths(paths: Sequence[Path], *, tier0_only: bool = False) -> dict[str, object]:
    files = collect_target_files(paths, tier0_only=tier0_only)
    all_findings: list[SharedAlignFinding] = []
    read_errors: list[str] = []
    scanned_ok = 0
    for f in files:
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            read_errors.append(f"{f}: {exc}")
            continue
        scanned_ok += 1
        all_findings.extend(audit_source_text(text, filename=str(f)))
    counts = {"P0": 0, "P1": 0, "P2": 0}
    for item in all_findings:
        counts[item.severity] += 1
    return {
        "files_scanned": scanned_ok,
        "tier0_only": tier0_only,
        "counts": counts,
        "findings": [asdict(f) for f in all_findings],
        "read_errors": read_errors,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="audit_shared_align.py", description="Static auditor for ROCm/TheRock#10272 __shared__ alignment")
    parser.add_argument("paths", nargs="*", type=Path, default=[Path("engine/src")])
    parser.add_argument("--tier0", action="store_true", help="Restrict scan to the 7 Tier-0 RX 7800 XT HIP files")
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--fail-on", choices=("P0", "P1", "P2", "none"), default="P0")
    args = parser.parse_args(argv)

    missing_paths = [str(p) for p in args.paths if not p.exists()]
    if missing_paths:
        err_payload = {
            "files_scanned": 0,
            "tier0_only": args.tier0,
            "counts": {"P0": 0, "P1": 0, "P2": 0},
            "findings": [],
            "error": f"Target path(s) not found: {', '.join(missing_paths)}",
        }
        if args.as_json:
            print(json.dumps(err_payload, indent=2, ensure_ascii=False))
        else:
            print(f"Error: {err_payload['error']}", file=sys.stderr)
        return 1
    report = audit_paths(args.paths, tier0_only=args.tier0)
    if args.as_json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(f"Scanned {report['files_scanned']} files | P0={report['counts']['P0']} P1={report['counts']['P1']} P2={report['counts']['P2']}")
        for item in report["findings"]:
            print(f"[{item['severity']}] {item['file']}:{item['line']} {item['symbol']} -> {item['suggestion']}")

    if report.get("read_errors"):
        return 1
    if args.fail_on == "none":
        return 0
    cutoff = SEVERITY_ORDER[args.fail_on]
    failed = any(SEVERITY_ORDER[item["severity"]] <= cutoff for item in report["findings"])
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
