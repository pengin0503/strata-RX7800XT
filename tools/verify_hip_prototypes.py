#!/usr/bin/env python3
"""Unified hardware-free HIP/Universal prototype verification gate for RX 7800 XT (gfx1101).

Verifies all Round 31 `.cuh` HIP kernel prototypes and Round 32 Tier S/A
universal core headers (`.cuh` and optional `.hpp` via `--include-hpp`) under
a target directory (default: `tools/patches/hip_prototypes`) without requiring
AMD GPU hardware:

1. Runs `audit_rdna3_roofline.py` static gfx1101 hazard audit and enforces
   **0 P0 findings** (catching `STRATA_KV_FP8=1`, `__builtin_nontemporal_load`
   / `slc=1`, unaligned `__shared__` arrays with 16B vectors, `hipGraph`
   mis-activation, `v_dot8_i32_i4`, `global_load_lds`, `-mwavefrontsize64`,
   `STRATA_HC_Q8=1`, and VGPR > 128 / spill reports).
2. Enforces `#pragma once` header hygiene on every checked header.
3. Enforces an opt-in default-OFF `#define STRATA_{RX7800XT,GFX1101,UNIVERSAL}_* 0`
   compile guard on every header (and rejects default-ON non-zero definitions).
4. Tracks Future-Proof Tier S / A / B governance (`// @strata-tier: S|A|B` or
   the canonical `ROUND31_PROTOTYPES` registry), optionally enforcing tier
   metadata (`--enforce-tiers`), the Round 32 Tier B stop-line
   (`--forbid-new-tier-b`), and zero Qwen4-hardcoded symbol leaks inside
   Round 32+ Tier S universal headers.
5. Optionally runs `g++ -std=c++20 -x c++ -fsyntax-only -Wall -Wextra` on each
   header (`--check-syntax`).

Exit codes:
  0 - All checked headers passed every enabled gate.
  1 - One or more violations detected (or missing/empty target directory).

Pure Python 3.11+ standard library only.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import ModuleType
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class PrototypeSpec:
    guard_macro: str
    tier: str  # "S", "A", or "B"
    round_num: int  # 31 or 32
    status: str = "active"  # "active", "split", or "retired"


# Canonical Round 31 RX 7800 XT (gfx1101) HIP prototypes with Tier S/A/B governance
ROUND31_PROTOTYPES: dict[str, PrototypeSpec] = {
    "d256_wmma_fa_gfx1101.cuh": PrototypeSpec("STRATA_RX7800XT_D256_WMMA_FA", "S", 31),
    "grouped_wmma_prefill_gfx1101.cuh": PrototypeSpec("STRATA_RX7800XT_GROUPED_WMMA_PREFILL", "S", 31),
    "mall_dlc_moe_gfx1101.cuh": PrototypeSpec("STRATA_RX7800XT_MALL_DLC_MOE", "S", 31),
    "frspec48k_mtp_gfx1101.cuh": PrototypeSpec("STRATA_RX7800XT_FRSPEC48K_MTP", "S", 31, "split"),
    "gdn_specla_bole_gfx1101.cuh": PrototypeSpec("STRATA_RX7800XT_GDN_SPECLA_BOLE", "A", 31),
    "pooled_qsa_indexer_gfx1101.cuh": PrototypeSpec("STRATA_RX7800XT_POOLED_QSA_INDEXER", "A", 31),
    "hc_fusion_wave32_sample_gfx1101.cuh": PrototypeSpec("STRATA_RX7800XT_HC_FUSION_SAMPLE", "B", 31, "split"),
    "qsa_udot8_fa_gfx1101.cuh": PrototypeSpec("STRATA_RX7800XT_QSA_UDOT8_FA", "B", 31, "split"),
    "octave_k3v4_gfx1101.cuh": PrototypeSpec("STRATA_RX7800XT_OCTAVE_K3V4", "B", 31, "retired"),
}

DEFAULT_PROTOTYPES_DIR = Path("tools/patches/hip_prototypes")
DEFAULT_CXX = "g++"
SUPPORTED_HEADER_SUFFIXES: tuple[str, ...] = (".cuh", ".hpp")

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")
_RE_PRAGMA_ONCE = re.compile(r"^\s*#\s*pragma\s+once\b", re.MULTILINE)
_RE_OPT_IN_OFF = re.compile(
    r"^\s*#\s*define\s+((?:STRATA_RX7800XT|STRATA_GFX1101|STRATA_UNIVERSAL)_[A-Z0-9_]+)\s+0(?:\s|$)",
    re.MULTILINE,
)
_RE_OPT_IN_ON = re.compile(
    r"^\s*#\s*define\s+((?:STRATA_RX7800XT|STRATA_GFX1101|STRATA_UNIVERSAL)_[A-Z0-9_]+)\s+([1-9][0-9]*)\b",
    re.MULTILINE,
)
_RE_TIER_TAG = re.compile(
    r"^\s*//\s*@strata-tier\s*:\s*([SAB])\b",
    re.MULTILINE | re.IGNORECASE,
)
# Qwen4-specific hardcoded symbols forbidden inside Round 32+ Tier S universal headers
_RE_TIER_S_QWEN4_LEAK = re.compile(
    r"\b(?:blk\.40|248058|248059|248068|248069|hc_4stream|qsa_blk4|nozhleak_28428)\b"
)


@dataclass(frozen=True)
class GateViolation:
    code: str
    file: str
    message: str
    line: int = 0
    remediation: str = ""


@dataclass(frozen=True)
class SyntaxCheckResult:
    ran: bool
    passed: bool
    compiler: str
    command: tuple[str, ...]
    returncode: int
    stderr: str


def _strip_c_comments(src: str) -> str:
    """Strip C/C++ comments while preserving line structure."""
    def _repl(match: re.Match[str]) -> str:
        return "\n" * match.group(0).count("\n")

    no_block = _RE_BLOCK_COMMENT.sub(_repl, src)
    return _RE_LINE_COMMENT.sub("", no_block)


def load_roofline_auditor(auditor_path: Path | None = None) -> ModuleType:
    """Load `audit_rdna3_roofline.py` from sibling tools/ directory or sys.path."""
    if auditor_path is None:
        sibling = Path(__file__).resolve().parent / "audit_rdna3_roofline.py"
        if sibling.is_file():
            auditor_path = sibling
        else:
            try:
                import audit_rdna3_roofline  # type: ignore[import-not-found]
                return audit_rdna3_roofline
            except ImportError as exc:
                raise FileNotFoundError(
                    f"Could not locate audit_rdna3_roofline.py next to {__file__} or on sys.path"
                ) from exc

    spec = importlib.util.spec_from_file_location("audit_rdna3_roofline", auditor_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to create module spec for {auditor_path}")
    module = importlib.util.module_from_spec(spec)
    # Register in sys.modules before exec_module (required by Python 3.11+ dataclasses)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def check_pragma_once(source_text: str) -> bool:
    """Return True if `#pragma once` appears outside comments."""
    cleaned = _strip_c_comments(source_text)
    return bool(_RE_PRAGMA_ONCE.search(cleaned))


def find_opt_in_guards(source_text: str) -> tuple[list[str], list[tuple[str, str]]]:
    """Return `(default_off_macros, default_on_macros)` for `STRATA_{RX7800XT,GFX1101,UNIVERSAL}_*`."""
    cleaned = _strip_c_comments(source_text)
    off_guards = list(dict.fromkeys(_RE_OPT_IN_OFF.findall(cleaned)))
    on_guards = [(m.group(1), m.group(2)) for m in _RE_OPT_IN_ON.finditer(cleaned)]
    return off_guards, on_guards


def resolve_prototype_tier(cuh_path: Path, source_text: str) -> tuple[str, int, str]:
    """Return `(tier, round_num, source)` from `@strata-tier` tag or `ROUND31_PROTOTYPES`."""
    match = _RE_TIER_TAG.search(source_text)
    if match:
        tier = match.group(1).upper()
        spec = ROUND31_PROTOTYPES.get(cuh_path.name)
        return tier, (spec.round_num if spec else 32), "header_tag"
    if cuh_path.name in ROUND31_PROTOTYPES:
        spec = ROUND31_PROTOTYPES[cuh_path.name]
        return spec.tier, spec.round_num, "round31_registry"
    return "UNSPECIFIED", 32, "none"


def find_tier_s_qwen4_leaks(source_text: str) -> list[tuple[int, str]]:
    """Detect Qwen4-specific hardcoded symbols inside Tier S universal headers."""
    cleaned = _strip_c_comments(source_text)
    leaks: list[tuple[int, str]] = []
    for lineno, line in enumerate(cleaned.splitlines(), start=1):
        for match in _RE_TIER_S_QWEN4_LEAK.finditer(line):
            leaks.append((lineno, match.group(0)))
    return leaks


def run_syntax_check(
    cuh_path: Path,
    *,
    cxx: str = DEFAULT_CXX,
    timeout_sec: int = 30,
) -> SyntaxCheckResult:
    """Run `g++ -std=c++20 -x c++ -fsyntax-only -Wall -Wextra` on a header file."""
    eff_timeout = timeout_sec if isinstance(timeout_sec, (int, float)) and not isinstance(timeout_sec, bool) and timeout_sec > 0 else 30
    cmd = (cxx, "-std=c++20", "-x", "c++", "-fsyntax-only", "-Wall", "-Wextra", str(cuh_path))
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=eff_timeout,
            check=False,
        )
    except FileNotFoundError:
        return SyntaxCheckResult(
            ran=False,
            passed=False,
            compiler=cxx,
            command=cmd,
            returncode=127,
            stderr=f"Compiler not found: {cxx}",
        )
    except subprocess.TimeoutExpired:
        return SyntaxCheckResult(
            ran=True,
            passed=False,
            compiler=cxx,
            command=cmd,
            returncode=124,
            stderr=f"Syntax check timed out after {timeout_sec}s",
        )

    return SyntaxCheckResult(
        ran=True,
        passed=(proc.returncode == 0),
        compiler=cxx,
        command=cmd,
        returncode=proc.returncode,
        stderr=(proc.stderr or "").strip(),
    )


def verify_file(
    cuh_path: Path,
    *,
    auditor: ModuleType,
    check_syntax: bool = False,
    cxx: str = DEFAULT_CXX,
    enforce_tiers: bool = False,
    forbid_new_tier_b: bool = False,
) -> dict[str, Any]:
    """Run all verification checks on a single `.cuh` or `.hpp` prototype header."""
    file_str = str(cuh_path)
    text = cuh_path.read_text(encoding="utf-8", errors="replace")
    violations: list[GateViolation] = []

    # 1. `#pragma once` check
    has_pragma = check_pragma_once(text)
    if not has_pragma:
        violations.append(
            GateViolation(
                code="MISSING_PRAGMA_ONCE",
                file=file_str,
                message="Missing `#pragma once` header guard",
                remediation="Add `#pragma once` at the top of the prototype header.",
            )
        )

    # 2. Opt-in default-OFF `#define STRATA_{RX7800XT,GFX1101,UNIVERSAL}_* 0` guard check
    off_guards, on_guards = find_opt_in_guards(text)
    if not off_guards:
        violations.append(
            GateViolation(
                code="MISSING_OPT_IN_GUARD",
                file=file_str,
                message=(
                    "Missing opt-in default-OFF `#define STRATA_{RX7800XT,GFX1101,UNIVERSAL}_* 0` guard"
                ),
                remediation=(
                    "Add `#ifndef STRATA_RX7800XT_<NAME>` / `#define STRATA_RX7800XT_<NAME> 0` / `#endif` "
                    "(or `STRATA_GFX1101_*` / `STRATA_UNIVERSAL_*`)."
                ),
            )
        )
    for macro_name, macro_val in on_guards:
        violations.append(
            GateViolation(
                code="OPT_IN_GUARD_DEFAULT_ON",
                file=file_str,
                message=f"Prototype guard `{macro_name}` defaults to non-zero (`{macro_val}`); must default to `0`",
                remediation=f"Change `#define {macro_name} {macro_val}` to `#define {macro_name} 0`.",
            )
        )

    # 3. Tier S / A / B governance checks
    tier, round_num, tier_source = resolve_prototype_tier(cuh_path, text)
    if enforce_tiers and tier == "UNSPECIFIED":
        violations.append(
            GateViolation(
                code="MISSING_TIER_METADATA",
                file=file_str,
                message="Missing `// @strata-tier: S|A|B` governance metadata tag",
                remediation="Add `// @strata-tier: S` or `// @strata-tier: A` in the header preamble.",
            )
        )
    if forbid_new_tier_b and round_num >= 32 and tier == "B":
        violations.append(
            GateViolation(
                code="TIER_B_STOPLINE_VIOLATION",
                file=file_str,
                message="New Round 32+ Tier B (Qwen4-specific) prototype violates the Tier B stop-line",
                remediation=(
                    "Generalize behind a Tier S universal primitive or Tier A model trait, "
                    "or keep out of the universal prototype directory."
                ),
            )
        )
    if tier == "S" and round_num >= 32:
        for leak_line, leak_sym in find_tier_s_qwen4_leaks(text):
            violations.append(
                GateViolation(
                    code="TIER_S_QWEN4_LEAK",
                    file=file_str,
                    line=leak_line,
                    message=f"Qwen4-specific symbol `{leak_sym}` detected inside Tier S universal header",
                    remediation=(
                        "Remove model-specific constants from Tier S headers or move them into "
                        "a Tier A model-trait config."
                    ),
                )
            )

    # 4. `audit_rdna3_roofline.py` static gfx1101 hazard audit (0 P0 required)
    raw_findings = auditor.audit_source_text(text, filename=file_str)
    findings_dicts = [asdict(f) for f in raw_findings]
    audit_counts = {"P0": 0, "P1": 0, "P2": 0}
    p0_findings: list[dict[str, Any]] = []
    for item in findings_dicts:
        sev = item.get("severity", "P2")
        if sev in audit_counts:
            audit_counts[sev] += 1
        if sev == "P0":
            p0_findings.append(item)
            violations.append(
                GateViolation(
                    code=str(item.get("rule_id", "GFX1101_P0")),
                    file=file_str,
                    line=int(item.get("line", 0)),
                    message=str(item.get("message", "P0 gfx1101 hazard detected")),
                    remediation=str(item.get("remediation", "")),
                )
            )

    # 5. Optional host C++20 syntax check (`g++ -std=c++20 -x c++ -fsyntax-only -Wall -Wextra`)
    syntax_result: dict[str, Any] | None = None
    if check_syntax:
        syn = run_syntax_check(cuh_path, cxx=cxx)
        syntax_result = {
            "ran": syn.ran,
            "passed": syn.passed,
            "compiler": syn.compiler,
            "command": list(syn.command),
            "returncode": syn.returncode,
            "stderr": syn.stderr,
        }
        if not syn.passed:
            first_err = syn.stderr.splitlines()[0] if syn.stderr else f"exit code {syn.returncode}"
            violations.append(
                GateViolation(
                    code="SYNTAX_CHECK_FAILED",
                    file=file_str,
                    message=f"{cxx} -std=c++20 -fsyntax-only failed: {first_err}",
                    remediation=(
                        "Ensure host-compilable C++20 declarations and guard HIP-only device code "
                        "under `#if STRATA_*` or `#ifdef __HIPCC__`."
                    ),
                )
            )

    return {
        "file": file_str,
        "name": cuh_path.name,
        "passed": len(violations) == 0,
        "tier": tier,
        "round": round_num,
        "tier_source": tier_source,
        "has_pragma_once": has_pragma,
        "opt_in_guards": off_guards,
        "audit_counts": audit_counts,
        "p0_findings": p0_findings,
        "all_findings": findings_dicts,
        "syntax_check": syntax_result,
        "violations": [asdict(v) for v in violations],
    }


def verify_directory(
    target_dir: Path,
    *,
    check_syntax: bool = False,
    cxx: str = DEFAULT_CXX,
    auditor_path: Path | None = None,
    require_all_9: bool = False,
    include_hpp: bool = False,
    enforce_tiers: bool = False,
    forbid_new_tier_b: bool = False,
    jobs: int | None = None,
) -> dict[str, Any]:
    """Verify all prototype headers under `target_dir` and return a structured report."""
    dir_violations: list[dict[str, Any]] = []
    empty_tier_counts = {"S": 0, "A": 0, "B": 0, "UNSPECIFIED": 0}
    if not target_dir.exists() or not target_dir.is_dir():
        dir_violations.append(
            asdict(
                GateViolation(
                    code="DIRECTORY_NOT_FOUND",
                    file=str(target_dir),
                    message=f"Target directory does not exist: {target_dir}",
                    remediation="Pass a valid directory with `--dir`.",
                )
            )
        )
        return {
            "status": "FAIL",
            "directory": str(target_dir),
            "check_syntax": check_syntax,
            "include_hpp": include_hpp,
            "enforce_tiers": enforce_tiers,
            "forbid_new_tier_b": forbid_new_tier_b,
            "files_checked": 0,
            "passed_files": 0,
            "failed_files": 0,
            "p0_findings": 0,
            "p1_findings": 0,
            "p2_findings": 0,
            "tier_counts": empty_tier_counts,
            "directory_violations": dir_violations,
            "results": [],
        }

    suffixes = SUPPORTED_HEADER_SUFFIXES if include_hpp else (".cuh",)
    header_files = sorted(
        p for p in target_dir.rglob("*") if p.is_file() and p.suffix in suffixes
    )
    if not header_files:
        ext_desc = " or ".join(f"`{s}`" for s in suffixes)
        dir_violations.append(
            asdict(
                GateViolation(
                    code="NO_CUH_FILES",
                    file=str(target_dir),
                    message=f"No {ext_desc} files found in {target_dir}",
                    remediation="Verify `--dir` points to the HIP/universal prototype headers directory.",
                )
            )
        )

    if require_all_9:
        found_names = {p.name for p in header_files}
        missing = sorted(set(ROUND31_PROTOTYPES) - found_names)
        if missing:
            dir_violations.append(
                asdict(
                    GateViolation(
                        code="MISSING_ROUND31_PROTOTYPES",
                        file=str(target_dir),
                        message=f"Missing {len(missing)} Round 31 prototype(s): {', '.join(missing)}",
                        remediation="Ensure all 9 Round 31 `.cuh` files are present.",
                    )
                )
            )

    auditor = load_roofline_auditor(auditor_path)
    default_jobs = min(len(header_files), os.cpu_count() or 4) if header_files else 1
    effective_jobs = (
        default_jobs
        if jobs is None
        else max(1, min(len(header_files), jobs) if header_files else 1)
    )

    def _verify_one(hdr: Path) -> dict[str, Any]:
        return verify_file(
            hdr,
            auditor=auditor,
            check_syntax=check_syntax,
            cxx=cxx,
            enforce_tiers=enforce_tiers,
            forbid_new_tier_b=forbid_new_tier_b,
        )

    if effective_jobs <= 1 or len(header_files) <= 1:
        results = [_verify_one(hdr) for hdr in header_files]
    else:
        with ThreadPoolExecutor(max_workers=effective_jobs) as executor:
            results = list(executor.map(_verify_one, header_files))

    passed_files = sum(1 for r in results if r["passed"])
    failed_files = len(results) - passed_files
    p0_total = sum(r["audit_counts"]["P0"] for r in results)
    p1_total = sum(r["audit_counts"]["P1"] for r in results)
    p2_total = sum(r["audit_counts"]["P2"] for r in results)
    tier_counts = {"S": 0, "A": 0, "B": 0, "UNSPECIFIED": 0}
    for r in results:
        t = r.get("tier", "UNSPECIFIED")
        tier_counts[t] = tier_counts.get(t, 0) + 1

    overall_pass = (len(dir_violations) == 0) and (failed_files == 0)
    return {
        "status": "PASS" if overall_pass else "FAIL",
        "directory": str(target_dir),
        "check_syntax": check_syntax,
        "include_hpp": include_hpp,
        "enforce_tiers": enforce_tiers,
        "forbid_new_tier_b": forbid_new_tier_b,
        "files_checked": len(results),
        "passed_files": passed_files,
        "failed_files": failed_files,
        "p0_findings": p0_total,
        "p1_findings": p1_total,
        "p2_findings": p2_total,
        "tier_counts": tier_counts,
        "directory_violations": dir_violations,
        "results": results,
    }


def _format_human_report(report: Mapping[str, Any]) -> str:
    tc = report.get("tier_counts", {"S": 0, "A": 0, "B": 0, "UNSPECIFIED": 0})
    lines = [
        "=== RX 7800 XT (gfx1101) HIP & Universal Core Verification Gate ===",
        (
            f"Directory: {report['directory']} | Status: {report['status']} | "
            f"Files: {report['passed_files']}/{report['files_checked']} PASS | "
            f"Tier: S={tc.get('S', 0)} A={tc.get('A', 0)} B={tc.get('B', 0)} "
            f"UNSPEC={tc.get('UNSPECIFIED', 0)} | "
            f"Audit: P0={report['p0_findings']} P1={report['p1_findings']} P2={report['p2_findings']} | "
            f"Syntax Check: {'ON' if report['check_syntax'] else 'OFF'}"
        ),
    ]
    for dv in report.get("directory_violations", []):
        lines.append(f"  [FAIL] {dv['code']}: {dv['message']}")

    for res in report.get("results", []):
        tag = "PASS" if res["passed"] else "FAIL"
        guards = ", ".join(res["opt_in_guards"]) if res["opt_in_guards"] else "<none>"
        cnt = res["audit_counts"]
        syn_str = ""
        if res["syntax_check"] is not None:
            syn_str = f" | g++={'PASS' if res['syntax_check']['passed'] else 'FAIL'}"
        lines.append(
            f"  [{tag}] {res['name']} | tier={res['tier']} (R{res['round']}) | "
            f"pragma_once={res['has_pragma_once']} | "
            f"guard={guards} | P0={cnt['P0']} P1={cnt['P1']} P2={cnt['P2']}{syn_str}"
        )
        for v in res["violations"]:
            loc = f":{v['line']}" if v.get("line") else ""
            lines.append(f"         -> {v['code']}{loc}: {v['message']}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="verify_hip_prototypes.py",
        description=(
            "Unified hardware-free verification gate for RX 7800 XT (gfx1101) "
            "HIP `.cuh` and Round 32 Tier S/A `.hpp` prototype headers"
        ),
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=DEFAULT_PROTOTYPES_DIR,
        dest="target_dir",
        help=f"Directory containing prototype headers (default: {DEFAULT_PROTOTYPES_DIR})",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output",
    )
    parser.add_argument(
        "--check-syntax",
        action="store_true",
        help="Run `g++ -std=c++20 -x c++ -fsyntax-only -Wall -Wextra` on each header",
    )
    parser.add_argument(
        "--cxx",
        default=DEFAULT_CXX,
        help=f"C++ compiler executable for `--check-syntax` (default: {DEFAULT_CXX})",
    )
    parser.add_argument(
        "--require-all-9",
        action="store_true",
        help="Fail unless all 9 canonical Round 31 `.cuh` prototype files are present",
    )
    parser.add_argument(
        "--include-hpp",
        action="store_true",
        help="Also scan `.hpp` universal core headers (Round 32 Lanes 1-8)",
    )
    parser.add_argument(
        "--enforce-tiers",
        action="store_true",
        help="Require `// @strata-tier: S|A|B` metadata on all non-Round-31 headers",
    )
    parser.add_argument(
        "--forbid-new-tier-b",
        action="store_true",
        help="Enforce the Round 32 Tier B stop-line (fail on new Round 32+ Tier B headers)",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=None,
        help="Max parallel worker threads for per-file audit and syntax checks (default: min(files, cpu_count))",
    )
    args = parser.parse_args(argv)
    if args.jobs is not None and args.jobs < 1:
        parser.error("--jobs must be >= 1")

    try:
        report = verify_directory(
            args.target_dir,
            check_syntax=args.check_syntax,
            cxx=args.cxx,
            require_all_9=args.require_all_9,
            include_hpp=args.include_hpp,
            enforce_tiers=args.enforce_tiers,
            forbid_new_tier_b=args.forbid_new_tier_b,
            jobs=args.jobs,
        )
    except (FileNotFoundError, ImportError) as exc:
        err = {"status": "ERROR", "error": str(exc)}
        if args.as_json:
            print(json.dumps(err, indent=2))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_human_report(report))

    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
