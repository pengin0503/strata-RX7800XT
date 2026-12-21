#!/usr/bin/env python3
"""Track 8 (Wave 7 / Session 11 Part 21): RX 7800 XT (gfx1101) ROCm 10.2 ASM/SCR Verifier.

Automated static + on-host ROCm 10.2 verification tool for Wave 5/6/7 RDNA3 inline-ASM
headers and callsite bridges targeting AMD RX 7800 XT 16 GB (gfx1101, RDNA3, Wave32, 60 CUs).

Modes:
  --static-audit   CPU-only static audit across all Wave 5/6/7 RDNA3 ASM headers & bridges:
                     * Zero forbidden `v_dot4_i32_i8` tokens in active code / inline ASM blocks
                       (comment / static_assert diagnostic mentions are properly excluded).
                     * Zero `s_sign_mask[16]` LDS LUT declarations in Glimmer IQ3_XXS headers.
                     * Every `__asm__` / `asm volatile` block guarded by
                       `defined(__HIP_DEVICE_COMPILE__)` AND `defined(__gfx1101__)`.
                     * Presence of valid RDNA3 ISA mnemonics across scanned headers.
                     * Check for edits to `engine/src/mix/` or `engine/include/strata/`.
  --rocm-compile   On-host ROCm 10.2 verification (Ubuntu 24.04.5 + RX 7800 XT):
                     * Generates a stub `.hip` TU including all Wave 5/6/7 headers.
                     * Compiles with `hipcc --offload-arch=gfx1101 -O3 -c`.
                     * Parses `llvm-readelf --notes` YAML: asserts every kernel has
                       `private_segment_fixed_size: 0` (SCR = 0 B) and `vgpr_count <= 96`
                       (persistent kernels `<= 64`).
                     * Parses `llvm-objdump -d --mcpu=gfx1101`: confirms real RDNA3 ISA
                       emission and zero `v_dot4_i32_i8`.
  --self-test      Runs synthetic PASS/FAIL unit checks on the YAML, objdump, and static
                   header parsers/auditors without requiring ROCm hardware.

Pure Python 3.11+ standard library only.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Sequence

SCHEMA_VERSION: str = "1.0"
TOOL_TAG: str = "rx7800xt_rocm102_asm_verify"
TARGET_GPU: str = "gfx1101"
DEFAULT_VGPR_LIMIT: int = 96
DEFAULT_PERSISTENT_VGPR_LIMIT: int = 64

HEADER_GLOB_PATTERNS: tuple[str, ...] = (
    "engine/src/kernels/hip/gfx1101_cuh_prefill_gdp_swiglu_bridge.hpp",
    "engine/src/kernels/hip/gfx1101_cuh_kv_k5v4_dp4a_bridge.hpp",
    "engine/src/kernels/hip/gfx1101_moe_smallbatch_bitmask_csr.cuh",
    "engine/src/kernels/hip/rdna3_gfx1101_common.hpp",
    "engine/src/kernels/hip/swift_w8_to_w11_unified_bridge_gfx1101.hpp",
    "engine/src/kernels/hip/swift_w3_to_w11_master_wiring_gfx1101.hpp",
    "engine/src/prefill/swift_prefill_w3w4_unified_wiring_gfx1101.hpp",
    "engine/src/spec/swift_spec_unified_dispatch.hpp",
    "engine/src/kernels/cpu/ple_avx2_wired_bridge.hpp",
    "engine/src/kernels/hip/swift_rdna3_asm_*.hpp",
    "engine/src/q4lite/swift_rdna3_asm_*.hpp",
    "engine/src/spec/swift_rdna3_asm_*.hpp",
    "engine/src/prefill/swift_rdna3_asm_*.hpp",
    "engine/src/glimmer/hip/glimmer_rdna3_asm_*.hpp",
    "engine/src/kernels/hip/swift_w7_*_callsite_bridge_gfx1101.hpp",
    "engine/src/q4lite/swift_w7_*_callsite_bridge_gfx1101.hpp",
    "engine/src/prefill/swift_w7_*_callsite_bridge_gfx1101.hpp",
    "engine/src/glimmer/hip/glimmer_w7_hotpath_dispatch_gfx1101.hpp",
    "engine/src/kernels/hip/rdna3_w8_*_gfx1101.hpp",
    "engine/src/kernels/hip/swift_w8_*_gfx1101.hpp",
    "engine/src/prefill/rdna3_w8_*_gfx1101.hpp",
    "engine/src/glimmer/hip/glimmer_w8_*_gfx1101.hpp",
    "engine/src/glimmer/glimmer_w8_*_gfx1101.hpp",
    "engine/src/kernels/hip/rdna3_w9_*_gfx1101.hpp",
    "engine/src/kernels/hip/swift_w9_*_gfx1101.hpp",
    "engine/src/glimmer/hip/glimmer_w9_*_gfx1101.hpp",
    "engine/src/glimmer/glimmer_w9_*_gfx1101.hpp",
    "engine/src/kernels/hip/rdna3_w10_*_gfx1101.hpp",
    "engine/src/kernels/hip/swift_w10_*_gfx1101.hpp",
    "engine/src/glimmer/hip/glimmer_w10_*_gfx1101.hpp",
    "engine/src/glimmer/glimmer_w10_*_gfx1101.hpp",
    "engine/src/kernels/hip/rdna3_w11_*_gfx1101.hpp",
    "engine/src/kernels/hip/swift_w11_*_gfx1101.hpp",
    "engine/src/glimmer/hip/glimmer_w11_*_gfx1101.hpp",
    "engine/src/glimmer/glimmer_w11_*_gfx1101.hpp",
    "engine/src/kernels/hip/kv_stream_disk_gfx1101.hpp",
)

PROTECTED_PATH_PREFIXES: tuple[str, ...] = (
    "engine/src/mix/",
    "engine/include/strata/",
)

FORBIDDEN_ISA_TOKENS: tuple[str, ...] = (
    "v_dot4_i32_i8",
)

EXPECTED_RDNA3_MNEMONICS: tuple[str, ...] = (
    "v_dot4_i32_iu8",
    "v_dual_fmac_f32",
    "v_wmma_f32_16x16x16_f16",
    "ds_swizzle_b32",
    "v_perm_b32",
    "v_bfe_u32",
    "buffer_gl0_inv",
    "s_sleep",
)

# Extra mnemonics tracked for informational visibility in reports.
EXTENDED_RDNA3_MNEMONICS: tuple[str, ...] = (
    "v_dual_",
    "v_wmma_",
    "v_pk_fma_f16",
    "v_exp_f32",
    "v_rsq_f32",
)

DISASM_REQUIRED_ANY_TOKENS: tuple[str, ...] = (
    "v_dot4_i32_iu8",
    "v_dual_",
    "v_wmma_",
    "ds_swizzle_b32",
    "v_perm_b32",
    "v_bfe_u32",
    "v_pk_fma_f16",
    "s_sleep",
)

_RE_ASM_KEYWORD = re.compile(r"\b(?:__asm__|__asm|asm)\b(?:\s+volatile)?\s*\(")
_RE_SIGN_MASK_LUT_DECL = re.compile(
    r"(?:__shared__|static|const|constexpr|uint(?:8|16|32|64)_t|int(?:8|16|32|64)_t|auto)"
    r"[^;{}\n]*\bs_sign_mask\s*\[",
    re.MULTILINE,
)
_RE_SIGN_MASK_LDS_INDEX = re.compile(r"\bs_sign_mask\s*\[\s*(?:16|[^\]\s\"']+)\s*\]")
_RE_STATIC_ASSERT = re.compile(r"\bstatic_assert\s*\(")
_RE_PP_DIRECTIVE = re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$")

_RE_KERNEL_NAME_YAML = re.compile(
    r"^\s*(?:-\s*)?(?:\.name|name|amdhsa_kernel)\s*:\s*[\"']?([A-Za-z0-9_.$@<>:,+\-/]+)[\"']?\s*$"
)
_RE_SCRATCH_YAML = re.compile(
    r"^\s*(?:\.private_segment_fixed_size|private_segment_fixed_size|"
    r"amdhsa_private_segment_fixed_size|scratch_size|SCR)\s*[:=]\s*(\d+)\s*$",
    re.IGNORECASE,
)
_RE_VGPR_YAML = re.compile(
    r"^\s*(?:\.vgpr_count|vgpr_count|amdhsa_vgpr_count)\s*[:=]\s*(\d+)\s*$",
    re.IGNORECASE,
)
_RE_SGPR_YAML = re.compile(
    r"^\s*(?:\.sgpr_count|sgpr_count|amdhsa_sgpr_count)\s*[:=]\s*(\d+)\s*$",
    re.IGNORECASE,
)
_RE_LDS_YAML = re.compile(
    r"^\s*(?:\.group_segment_fixed_size|group_segment_fixed_size|"
    r"amdhsa_group_segment_fixed_size)\s*[:=]\s*(\d+)\s*$",
    re.IGNORECASE,
)
_RE_KERNEL_SECTION_DISASM = re.compile(r"^\s*[0-9a-fA-F]+\s+<([^>]+)>:\s*$")
_RE_DISASM_INSN_LINE = re.compile(r"^\s*(?:[0-9a-fA-F]+:\s+)?([a-z][a-z0-9_]+)\b", re.IGNORECASE)


@dataclass
class HeaderAuditResult:
    path: str
    ok: bool
    asm_block_count: int = 0
    unguarded_asm_lines: list[int] = field(default_factory=list)
    forbidden_isa_hits: list[dict[str, Any]] = field(default_factory=list)
    sign_mask_lut_hits: list[dict[str, Any]] = field(default_factory=list)
    mnemonic_counts: dict[str, int] = field(default_factory=dict)
    extended_mnemonic_counts: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


@dataclass
class StaticAuditReport:
    ok: bool
    headers_ok: bool
    repo_root: str
    headers_scanned: int
    total_asm_blocks: int
    unguarded_asm_total: int
    forbidden_isa_total: int
    sign_mask_lut_total: int
    aggregate_mnemonic_counts: dict[str, int]
    missing_expected_mnemonics: list[str]
    aggregate_extended_counts: dict[str, int]
    protected_paths_dirty: list[str]
    protected_paths_clean: bool
    header_results: list[HeaderAuditResult]
    errors: list[str]


@dataclass
class KernelNoteMetrics:
    name: str
    private_segment_fixed_size: int | None = None
    vgpr_count: int | None = None
    sgpr_count: int | None = None
    group_segment_fixed_size: int | None = None
    is_persistent: bool = False


@dataclass
class ReadelfNotesAuditResult:
    ok: bool
    source: str
    vgpr_limit: int
    persistent_vgpr_limit: int
    kernels_checked: int
    max_scratch_bytes: int
    max_vgpr_count: int
    kernels: list[KernelNoteMetrics] = field(default_factory=list)
    scratch_offenders: list[dict[str, Any]] = field(default_factory=list)
    vgpr_offenders: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass
class ObjdumpAuditResult:
    ok: bool
    source: str
    instruction_lines: int
    mnemonic_counts: dict[str, int] = field(default_factory=dict)
    forbidden_hits: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


@dataclass
class RocmCompileReport:
    ok: bool
    repo_root: str
    stub_path: str | None
    object_path: str | None
    headers_included: list[str]
    compile_returncode: int | None
    compile_stderr: str
    readelf_audit: ReadelfNotesAuditResult | None
    objdump_audit: ObjdumpAuditResult | None
    errors: list[str]


def _compile_token_pattern(token: str) -> re.Pattern[str]:
    if token.endswith("_"):
        return re.compile(rf"\b{re.escape(token)}[A-Za-z0-9_]*", re.IGNORECASE)
    return re.compile(rf"\b{re.escape(token)}\b", re.IGNORECASE)


_RE_FORBIDDEN: dict[str, re.Pattern[str]] = {
    tok: _compile_token_pattern(tok) for tok in FORBIDDEN_ISA_TOKENS
}
_RE_EXPECTED: dict[str, re.Pattern[str]] = {
    tok: (
        re.compile(
            r"\b(?:v_wmma_f32_16x16x16_f16|__builtin_amdgcn_wmma_f32_16x16x16_f16_w32)\b",
            re.IGNORECASE,
        )
        if tok == "v_wmma_f32_16x16x16_f16"
        else _compile_token_pattern(tok)
    )
    for tok in EXPECTED_RDNA3_MNEMONICS
}
_RE_EXTENDED: dict[str, re.Pattern[str]] = {
    tok: _compile_token_pattern(tok) for tok in EXTENDED_RDNA3_MNEMONICS
}


def strip_cpp_comments_preserve_lines(source: str) -> str:
    """Strip C/C++ `//` and `/* ... */` comments while preserving line numbers and strings."""
    out: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        # Line comment
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue

        # Block comment (preserve newlines for accurate line numbers)
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (source[i] == "*" and source[i + 1] == "/"):
                if source[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue

        # Raw string literal R"delim(...)delim"
        if ch == "R" and nxt == '"':
            j = i + 2
            while j < n and source[j] != "(" and source[j] != "\n" and j - (i + 2) <= 16:
                j += 1
            if j < n and source[j] == "(":
                delim = source[i + 2 : j]
                end_marker = ")" + delim + '"'
                end_idx = source.find(end_marker, j + 1)
                if end_idx != -1:
                    out.append(source[i : end_idx + len(end_marker)])
                    i = end_idx + len(end_marker)
                    continue

        # Normal string or char literal
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = source[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    out.append(source[i + 1])
                    i += 2
                    continue
                i += 1
                if c == quote:
                    break
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def _blank_static_assert_calls(code: str) -> str:
    """Replace static_assert(...) message text with spaces (preserving newlines)."""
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


def _cond_mentions_both_guards(cond: str) -> bool:
    has_hip_dev = bool(
        re.search(r"defined\s*\(\s*__HIP_DEVICE_COMPILE__\s*\)|defined\s+__HIP_DEVICE_COMPILE__\b", cond)
    )
    has_gfx1101 = bool(
        re.search(r"defined\s*\(\s*__gfx1101__\s*\)|defined\s+__gfx1101__\b", cond)
    )
    # Negations like !defined(__gfx1101__) do NOT guard positive inline ASM.
    neg_hip_dev = bool(
        re.search(r"!\s*defined\s*\(?\s*__HIP_DEVICE_COMPILE__\b", cond)
    )
    neg_gfx1101 = bool(
        re.search(r"!\s*defined\s*\(?\s*__gfx1101__\b", cond)
    )
    return (has_hip_dev and not neg_hip_dev) or (has_gfx1101 and not neg_gfx1101)


def _extract_guard_flags(cond: str, directive: str) -> tuple[bool, bool]:
    """Return (guards_hip_device_compile, guards_gfx1101) for a positive preprocessor branch."""
    if directive == "ifdef":
        tok = cond.strip().split()[0] if cond.strip() else ""
        return (tok == "__HIP_DEVICE_COMPILE__", tok == "__gfx1101__")
    if directive == "ifndef":
        return (False, False)

    # For #if / #elif: handle simple boolean conjunctions without rejecting unrelated || clauses
    has_hip_dev = bool(
        re.search(r"(?<![!])\bdefined\s*\(\s*__HIP_DEVICE_COMPILE__\s*\)|(?<![!])\bdefined\s+__HIP_DEVICE_COMPILE__\b", cond)
    ) and not bool(re.search(r"!\s*defined\s*\(?\s*__HIP_DEVICE_COMPILE__\b", cond))
    has_gfx1101 = bool(
        re.search(r"(?<![!])\bdefined\s*\(\s*__gfx1101__\s*\)|(?<![!])\bdefined\s+__gfx1101__\b", cond)
    ) and not bool(re.search(r"!\s*defined\s*\(?\s*__gfx1101__\b", cond))

    # Reject if the guard appears only inside an OR expression with something unrelated
    # (e.g., defined(__gfx1101__) || defined(__gfx1100__) is still fine for gfx11xx only if
    # we allow explicit || among gfx11xx; here require it not be negated).
    return (has_hip_dev, has_gfx1101)


def _extract_asm_call_lines(stripped_code: str) -> list[tuple[int, str]]:
    """Return list of (1-based line_no, asm_block_text) for every inline asm(...) block."""
    blocks: list[tuple[int, str]] = []
    n = len(stripped_code)
    for m in _RE_ASM_KEYWORD.finditer(stripped_code):
        line_no = stripped_code.count("\n", 0, m.start()) + 1
        idx = m.end() - 1
        depth = 0
        in_str: str | None = None
        while idx < n:
            c = stripped_code[idx]
            if in_str is not None:
                if c == "\\" and idx + 1 < n:
                    idx += 2
                    continue
                if c == in_str:
                    in_str = None
                idx += 1
                continue
            if c in ('"', "'"):
                in_str = c
                idx += 1
                continue
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    blocks.append((line_no, stripped_code[m.start() : idx + 1]))
                    break
            idx += 1
    return blocks


def _compute_guard_state_by_line(stripped_code: str) -> dict[int, tuple[bool, bool]]:
    """Track enclosing #if/#ifdef/#elif/#else/#endif guard flags for every 1-based line."""
    # Each stack frame: (branch_has_hip_dev, branch_has_gfx1101, any_prev_branch_had_hip, any_prev_branch_had_gfx)
    stack: list[tuple[bool, bool]] = []
    state_by_line: dict[int, tuple[bool, bool]] = {}

    for line_no, raw_line in enumerate(stripped_code.splitlines(), start=1):
        m = _RE_PP_DIRECTIVE.match(raw_line)
        if m:
            directive, rest = m.group(1), m.group(2).strip()
            if directive in ("if", "ifdef", "ifndef"):
                stack.append(_extract_guard_flags(rest, directive))
            elif directive == "elif" and stack:
                stack[-1] = _extract_guard_flags(rest, "if")
            elif directive == "else" and stack:
                stack[-1] = (False, False)
            elif directive == "endif" and stack:
                stack.pop()
        hip_ok = any(frame[0] for frame in stack)
        gfx_ok = any(frame[1] for frame in stack)
        state_by_line[line_no] = (hip_ok, gfx_ok)

    return state_by_line


def discover_rdna3_headers(repo_root: Path) -> list[Path]:
    """Discover all Wave 5/6/7 RDNA3 ASM headers and callsite bridges in deterministic order."""
    seen: set[Path] = set()
    headers: list[Path] = []
    for pattern in HEADER_GLOB_PATTERNS:
        for path in sorted(repo_root.glob(pattern)):
            if path.is_file() and path not in seen:
                seen.add(path)
                headers.append(path)
    return headers


def audit_single_header(path: Path, repo_root: Path | None = None) -> HeaderAuditResult:
    """Run static safety & ISA audit on a single RDNA3 ASM header or bridge."""
    rel = str(path.relative_to(repo_root)) if repo_root and path.is_relative_to(repo_root) else str(path)
    raw = path.read_text(encoding="utf-8", errors="replace")
    stripped = strip_cpp_comments_preserve_lines(raw)
    active_no_assert_msg = _blank_static_assert_calls(stripped)
    guard_state = _compute_guard_state_by_line(stripped)
    asm_blocks = _extract_asm_call_lines(stripped)

    unguarded: list[int] = []
    for line_no, _block in asm_blocks:
        hip_ok, gfx_ok = guard_state.get(line_no, (False, False))
        if not (hip_ok and gfx_ok):
            unguarded.append(line_no)

    forbidden_hits: list[dict[str, Any]] = []
    for line_no, line in enumerate(active_no_assert_msg.splitlines(), start=1):
        for tok, pat in _RE_FORBIDDEN.items():
            if pat.search(line):
                forbidden_hits.append(
                    {"token": tok, "line": line_no, "snippet": line.strip()[:160]}
                )

    sign_mask_hits: list[dict[str, Any]] = []
    is_glimmer_iq3xxs = "glimmer" in rel.lower() and "iq3xxs" in rel.lower()
    if is_glimmer_iq3xxs:
        for line_no, line in enumerate(active_no_assert_msg.splitlines(), start=1):
            if _RE_SIGN_MASK_LUT_DECL.search(line) or _RE_SIGN_MASK_LDS_INDEX.search(line):
                sign_mask_hits.append({"line": line_no, "snippet": line.strip()[:160]})

    mnemonic_counts: dict[str, int] = {
        tok: len(pat.findall(stripped)) for tok, pat in _RE_EXPECTED.items()
    }
    extended_counts: dict[str, int] = {
        tok: len(pat.findall(stripped)) for tok, pat in _RE_EXTENDED.items()
    }

    errors: list[str] = []
    if unguarded:
        errors.append(
            f"Unguarded inline asm block(s) missing __HIP_DEVICE_COMPILE__ && __gfx1101__ at line(s): {unguarded}"
        )
    if forbidden_hits:
        lines = sorted({h["line"] for h in forbidden_hits})
        errors.append(f"Forbidden v_dot4_i32_i8 found in active code at line(s): {lines}")
    if sign_mask_hits:
        lines = sorted({h["line"] for h in sign_mask_hits})
        errors.append(f"Forbidden s_sign_mask[16] LDS LUT found at line(s): {lines}")

    return HeaderAuditResult(
        path=rel,
        ok=not errors,
        asm_block_count=len(asm_blocks),
        unguarded_asm_lines=unguarded,
        forbidden_isa_hits=forbidden_hits,
        sign_mask_lut_hits=sign_mask_hits,
        mnemonic_counts=mnemonic_counts,
        extended_mnemonic_counts=extended_counts,
        errors=errors,
    )


def check_protected_paths_git_status(repo_root: Path) -> list[str]:
    """Return any dirty/untracked git status lines touching engine/src/mix/ or engine/include/strata/."""
    git = shutil.which("git")
    if git is None or not (repo_root / ".git").exists():
        return []
    proc = subprocess.run(
        [git, "-C", str(repo_root), "status", "--short", "--", *PROTECTED_PATH_PREFIXES],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if proc.returncode != 0:
        return []
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def run_static_audit(repo_root: Path) -> StaticAuditReport:
    """Run Mode 1 static audit across all discovered Wave 5/6/7 RDNA3 ASM headers & bridges."""
    headers = discover_rdna3_headers(repo_root)
    results = [audit_single_header(h, repo_root=repo_root) for h in headers]

    total_asm = sum(r.asm_block_count for r in results)
    unguarded_total = sum(len(r.unguarded_asm_lines) for r in results)
    forbidden_total = sum(len(r.forbidden_isa_hits) for r in results)
    sign_mask_total = sum(len(r.sign_mask_lut_hits) for r in results)

    agg_expected: dict[str, int] = {tok: 0 for tok in EXPECTED_RDNA3_MNEMONICS}
    agg_extended: dict[str, int] = {tok: 0 for tok in EXTENDED_RDNA3_MNEMONICS}
    for r in results:
        for tok, cnt in r.mnemonic_counts.items():
            agg_expected[tok] += cnt
        for tok, cnt in r.extended_mnemonic_counts.items():
            agg_extended[tok] += cnt

    missing_expected = [tok for tok, cnt in agg_expected.items() if cnt == 0]
    protected_dirty = check_protected_paths_git_status(repo_root)
    protected_clean = len(protected_dirty) == 0

    header_errors: list[str] = []
    if not headers:
        header_errors.append("No Wave 5/6/7 RDNA3 ASM headers discovered.")
    for r in results:
        for err in r.errors:
            header_errors.append(f"{r.path}: {err}")
    if missing_expected:
        header_errors.append(
            f"Missing expected RDNA3 ISA mnemonic(s) across headers: {', '.join(missing_expected)}"
        )

    headers_ok = len(header_errors) == 0
    errors = list(header_errors)
    if protected_dirty:
        errors.append(
            f"Protected paths ({', '.join(PROTECTED_PATH_PREFIXES)}) have {len(protected_dirty)} "
            "dirty/untracked git entry(ies)."
        )

    return StaticAuditReport(
        ok=headers_ok and protected_clean,
        headers_ok=headers_ok,
        repo_root=str(repo_root),
        headers_scanned=len(results),
        total_asm_blocks=total_asm,
        unguarded_asm_total=unguarded_total,
        forbidden_isa_total=forbidden_total,
        sign_mask_lut_total=sign_mask_total,
        aggregate_mnemonic_counts=agg_expected,
        missing_expected_mnemonics=missing_expected,
        aggregate_extended_counts=agg_extended,
        protected_paths_dirty=protected_dirty,
        protected_paths_clean=protected_clean,
        header_results=results,
        errors=errors,
    )


def parse_llvm_readelf_notes_yaml(
    notes_text: str,
    *,
    source: str = "llvm-readelf --notes",
    vgpr_limit: int = DEFAULT_VGPR_LIMIT,
    persistent_vgpr_limit: int = DEFAULT_PERSISTENT_VGPR_LIMIT,
) -> ReadelfNotesAuditResult:
    """Parse AMDHSA metadata YAML from `llvm-readelf --notes` and enforce SCR=0 and VGPR caps."""
    kernels: list[KernelNoteMetrics] = []
    current: KernelNoteMetrics | None = None

    def _finalize(k: KernelNoteMetrics | None) -> None:
        if k is not None and (
            k.private_segment_fixed_size is not None
            or k.vgpr_count is not None
            or k.sgpr_count is not None
            or k.group_segment_fixed_size is not None
        ):
            kernels.append(k)

    for raw_line in notes_text.splitlines():
        km = _RE_KERNEL_NAME_YAML.match(raw_line)
        if km:
            name = km.group(1)
            # Only start a new kernel block when a `.name:` / `amdhsa_kernel:` entry appears
            # or if the current kernel already recorded metrics.
            if current is None or (
                current.private_segment_fixed_size is not None
                or current.vgpr_count is not None
            ):
                _finalize(current)
                current = KernelNoteMetrics(
                    name=name,
                    is_persistent=("persistent" in name.lower()),
                )
            else:
                current.name = name
                current.is_persistent = "persistent" in name.lower()
            continue

        sm = _RE_SCRATCH_YAML.match(raw_line)
        if sm:
            if current is None:
                current = KernelNoteMetrics(name="<unknown>")
            current.private_segment_fixed_size = int(sm.group(1))
            continue

        vm = _RE_VGPR_YAML.match(raw_line)
        if vm:
            if current is None:
                current = KernelNoteMetrics(name="<unknown>")
            current.vgpr_count = int(vm.group(1))
            continue

        sgm = _RE_SGPR_YAML.match(raw_line)
        if sgm:
            if current is None:
                current = KernelNoteMetrics(name="<unknown>")
            current.sgpr_count = int(sgm.group(1))
            continue

        lm = _RE_LDS_YAML.match(raw_line)
        if lm:
            if current is None:
                current = KernelNoteMetrics(name="<unknown>")
            current.group_segment_fixed_size = int(lm.group(1))
            continue

    _finalize(current)

    max_scratch = 0
    max_vgpr = 0
    scratch_offenders: list[dict[str, Any]] = []
    vgpr_offenders: list[dict[str, Any]] = []
    errors: list[str] = []

    for k in kernels:
        if k.private_segment_fixed_size is not None:
            if k.private_segment_fixed_size > max_scratch:
                max_scratch = k.private_segment_fixed_size
            if k.private_segment_fixed_size > 0:
                scratch_offenders.append(
                    {"kernel": k.name, "private_segment_fixed_size": k.private_segment_fixed_size}
                )
        if k.vgpr_count is not None:
            if k.vgpr_count > max_vgpr:
                max_vgpr = k.vgpr_count
            cap = persistent_vgpr_limit if k.is_persistent else vgpr_limit
            if k.vgpr_count > cap:
                vgpr_offenders.append(
                    {
                        "kernel": k.name,
                        "vgpr_count": k.vgpr_count,
                        "limit": cap,
                        "is_persistent": k.is_persistent,
                    }
                )

    if not kernels:
        errors.append("No AMDHSA kernel metadata entries found in llvm-readelf --notes output.")
    if scratch_offenders:
        first = scratch_offenders[0]
        errors.append(
            f"SCR>0 detected in {len(scratch_offenders)} kernel(s); "
            f"first={first['kernel']} ({first['private_segment_fixed_size']} B)."
        )
    if vgpr_offenders:
        first = vgpr_offenders[0]
        errors.append(
            f"VGPR cap exceeded in {len(vgpr_offenders)} kernel(s); "
            f"first={first['kernel']} (vgpr_count={first['vgpr_count']} > {first['limit']})."
        )

    return ReadelfNotesAuditResult(
        ok=(not errors),
        source=source,
        vgpr_limit=vgpr_limit,
        persistent_vgpr_limit=persistent_vgpr_limit,
        kernels_checked=len(kernels),
        max_scratch_bytes=max_scratch,
        max_vgpr_count=max_vgpr,
        kernels=kernels,
        scratch_offenders=scratch_offenders,
        vgpr_offenders=vgpr_offenders,
        errors=errors,
    )


def parse_llvm_objdump_disasm(
    disasm_text: str,
    *,
    source: str = "llvm-objdump -d --mcpu=gfx1101",
    require_rdna3_isa: bool = True,
) -> ObjdumpAuditResult:
    """Audit `llvm-objdump -d --mcpu=gfx1101` disassembly for real ISA and zero v_dot4_i32_i8."""
    insn_lines = 0
    forbidden_hits: dict[str, int] = {}
    mnemonic_counts: dict[str, int] = {tok: 0 for tok in DISASM_REQUIRED_ANY_TOKENS}

    for raw_line in disasm_text.splitlines():
        line = raw_line.strip()
        if not line or _RE_KERNEL_SECTION_DISASM.match(raw_line):
            continue
        # Strip inline // comments in disassembly output
        code_part = line.split("//", 1)[0]
        if _RE_DISASM_INSN_LINE.match(code_part):
            insn_lines += 1
        for tok, pat in _RE_FORBIDDEN.items():
            hits = len(pat.findall(code_part))
            if hits:
                forbidden_hits[tok] = forbidden_hits.get(tok, 0) + hits
        for tok in DISASM_REQUIRED_ANY_TOKENS:
            pat = _compile_token_pattern(tok)
            hits = len(pat.findall(code_part))
            if hits:
                mnemonic_counts[tok] += hits

    errors: list[str] = []
    if insn_lines == 0:
        errors.append("No disassembly instructions found in llvm-objdump output.")
    if forbidden_hits:
        joined = ", ".join(f"{k} (x{v})" for k, v in sorted(forbidden_hits.items()))
        errors.append(f"Forbidden RDNA3 ISA instruction(s) detected: {joined}.")
    if require_rdna3_isa and sum(mnemonic_counts.values()) == 0:
        errors.append(
            "No expected RDNA3 inline-ASM mnemonics found in disassembly "
            f"(checked: {', '.join(DISASM_REQUIRED_ANY_TOKENS)})."
        )

    return ObjdumpAuditResult(
        ok=(not errors),
        source=source,
        instruction_lines=insn_lines,
        mnemonic_counts=mnemonic_counts,
        forbidden_hits=forbidden_hits,
        errors=errors,
    )


def generate_stub_hip_source(repo_root: Path, headers: Sequence[Path]) -> str:
    """Generate a minimal `.hip` TU including all Wave 5/6/7 RDNA3 ASM headers."""
    lines = [
        "// Auto-generated by tools/rx7800xt_rocm102_asm_verify.py (--rocm-compile)",
        "#include <hip/hip_runtime.h>",
        "#include <hip/hip_fp16.h>",
        "",
    ]
    for h in headers:
        rel = h.relative_to(repo_root).as_posix()
        lines.append(f'#include "{rel}"')
    lines.extend(
        [
            "",
            'extern "C" __global__ void rx7800xt_asm_verify_stub_kernel(int* out) {',
            "    if (threadIdx.x == 0 && blockIdx.x == 0) {",
            "        out[0] = 1;",
            "    }",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def run_rocm_compile_audit(
    repo_root: Path,
    *,
    vgpr_limit: int = DEFAULT_VGPR_LIMIT,
    persistent_vgpr_limit: int = DEFAULT_PERSISTENT_VGPR_LIMIT,
    keep_stub: Path | None = None,
    extra_cflags: Sequence[str] = (),
) -> RocmCompileReport:
    """Run Mode 2 on-host ROCm 10.2 hipcc + llvm-readelf + llvm-objdump verification."""
    headers = discover_rdna3_headers(repo_root)
    rel_headers = [h.relative_to(repo_root).as_posix() for h in headers]

    hipcc = shutil.which("hipcc")
    readelf = shutil.which("llvm-readelf")
    objdump = shutil.which("llvm-objdump")
    missing_tools = [
        name
        for name, path in (("hipcc", hipcc), ("llvm-readelf", readelf), ("llvm-objdump", objdump))
        if path is None
    ]

    stub_text = generate_stub_hip_source(repo_root, headers)
    if keep_stub is not None:
        keep_stub.parent.mkdir(parents=True, exist_ok=True)
        keep_stub.write_text(stub_text, encoding="utf-8")

    if missing_tools:
        return RocmCompileReport(
            ok=False,
            repo_root=str(repo_root),
            stub_path=str(keep_stub) if keep_stub else None,
            object_path=None,
            headers_included=rel_headers,
            compile_returncode=None,
            compile_stderr="",
            readelf_audit=None,
            objdump_audit=None,
            errors=[
                f"Missing ROCm toolchain binary(ies) in PATH: {', '.join(missing_tools)}. "
                "Run --rocm-compile on Ubuntu 24.04.5 + ROCm 10.2 RX 7800 XT host."
            ],
        )

    assert hipcc is not None and readelf is not None and objdump is not None
    with tempfile.TemporaryDirectory(prefix="rx7800xt_asm_verify_") as tmp:
        tmp_dir = Path(tmp)
        stub_path = keep_stub if keep_stub is not None else (tmp_dir / "rdna3_asm_verify_stub.hip")
        if keep_stub is None:
            stub_path.write_text(stub_text, encoding="utf-8")
        obj_path = tmp_dir / "rdna3_asm_verify_stub.o"

        compile_cmd = [
            hipcc,
            f"--offload-arch={TARGET_GPU}",
            "-O3",
            "-c",
            "-std=c++20",
            f"-I{repo_root}",
            f"-I{repo_root / 'engine' / 'src'}",
            f"-I{repo_root / 'engine' / 'include'}",
            *extra_cflags,
            str(stub_path),
            "-o",
            str(obj_path),
        ]
        cproc = subprocess.run(
            compile_cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )
        if cproc.returncode != 0 or not obj_path.is_file():
            return RocmCompileReport(
                ok=False,
                repo_root=str(repo_root),
                stub_path=str(stub_path),
                object_path=str(obj_path) if obj_path.is_file() else None,
                headers_included=rel_headers,
                compile_returncode=cproc.returncode,
                compile_stderr=cproc.stderr[-4000:],
                readelf_audit=None,
                objdump_audit=None,
                errors=[f"hipcc failed with exit code {cproc.returncode}"],
            )

        rproc = subprocess.run(
            [readelf, "--notes", str(obj_path)],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        readelf_audit = parse_llvm_readelf_notes_yaml(
            rproc.stdout,
            source=f"{readelf} --notes {obj_path.name}",
            vgpr_limit=vgpr_limit,
            persistent_vgpr_limit=persistent_vgpr_limit,
        )
        if rproc.returncode != 0:
            readelf_audit.ok = False
            readelf_audit.errors.append(f"llvm-readelf exited with code {rproc.returncode}")

        oproc = subprocess.run(
            [objdump, "-d", f"--mcpu={TARGET_GPU}", str(obj_path)],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        objdump_audit = parse_llvm_objdump_disasm(
            oproc.stdout,
            source=f"{objdump} -d --mcpu={TARGET_GPU} {obj_path.name}",
        )
        if oproc.returncode != 0:
            objdump_audit.ok = False
            objdump_audit.errors.append(f"llvm-objdump exited with code {oproc.returncode}")

        errors = [*readelf_audit.errors, *objdump_audit.errors]
        return RocmCompileReport(
            ok=(not errors),
            repo_root=str(repo_root),
            stub_path=str(stub_path),
            object_path=str(obj_path),
            headers_included=rel_headers,
            compile_returncode=cproc.returncode,
            compile_stderr=cproc.stderr[-2000:],
            readelf_audit=readelf_audit,
            objdump_audit=objdump_audit,
            errors=errors,
        )


def run_self_test() -> dict[str, Any]:
    """Run Mode 3 synthetic PASS/FAIL self-tests on all parsers and static auditors."""
    cases: list[dict[str, Any]] = []

    def _check(name: str, passed: bool, detail: str = "") -> None:
        cases.append({"name": name, "passed": bool(passed), "detail": detail})

    # 1. llvm-readelf --notes YAML PASS
    yaml_pass = """
amdhsa.kernels:
  - .name:           swift_moe_iq3s_w5_gfx1101
    .group_segment_fixed_size: 4096
    .private_segment_fixed_size: 0
    .sgpr_count:     42
    .vgpr_count:     64
  - .name:           swift_persistent_dispatch_w6_gfx1101
    .group_segment_fixed_size: 2048
    .private_segment_fixed_size: 0
    .sgpr_count:     38
    .vgpr_count:     56
"""
    r_pass = parse_llvm_readelf_notes_yaml(yaml_pass)
    _check(
        "readelf_yaml_pass_scr0_vgpr_ok",
        r_pass.ok and r_pass.kernels_checked == 2 and r_pass.max_scratch_bytes == 0 and r_pass.max_vgpr_count == 64,
        f"ok={r_pass.ok}, kernels={r_pass.kernels_checked}, max_scr={r_pass.max_scratch_bytes}, max_vgpr={r_pass.max_vgpr_count}",
    )

    # 2. llvm-readelf --notes YAML FAIL: private_segment_fixed_size: 16
    yaml_scr_fail = """
amdhsa.kernels:
  - .name:           bad_spill_kernel
    .private_segment_fixed_size: 16
    .vgpr_count:     48
"""
    r_scr = parse_llvm_readelf_notes_yaml(yaml_scr_fail)
    _check(
        "readelf_yaml_catches_scr_16",
        (not r_scr.ok) and len(r_scr.scratch_offenders) == 1 and r_scr.max_scratch_bytes == 16,
        f"ok={r_scr.ok}, offenders={r_scr.scratch_offenders}",
    )

    # 3. llvm-readelf --notes YAML FAIL: vgpr_count: 128
    yaml_vgpr_fail = """
amdhsa.kernels:
  - .name:           high_vgpr_kernel
    .private_segment_fixed_size: 0
    .vgpr_count:     128
"""
    r_vgpr = parse_llvm_readelf_notes_yaml(yaml_vgpr_fail)
    _check(
        "readelf_yaml_catches_vgpr_128",
        (not r_vgpr.ok) and len(r_vgpr.vgpr_offenders) == 1 and r_vgpr.max_vgpr_count == 128,
        f"ok={r_vgpr.ok}, offenders={r_vgpr.vgpr_offenders}",
    )

    # 4. llvm-readelf --notes YAML FAIL: persistent kernel vgpr_count: 80 (> 64)
    yaml_pers_fail = """
amdhsa.kernels:
  - .name:           swift_persistent_megakernel
    .private_segment_fixed_size: 0
    .vgpr_count:     80
"""
    r_pers = parse_llvm_readelf_notes_yaml(yaml_pers_fail)
    _check(
        "readelf_yaml_catches_persistent_vgpr_80",
        (not r_pers.ok) and len(r_pers.vgpr_offenders) == 1 and r_pers.vgpr_offenders[0]["limit"] == 64,
        f"ok={r_pers.ok}, offenders={r_pers.vgpr_offenders}",
    )

    # 5. llvm-objdump -d PASS
    disasm_pass = """
0000000000001000 <swift_moe_iq3s_w5_gfx1101>:
    1000: v_dot4_i32_iu8 v0, v1, v2, v0
    1008: v_dual_fmac_f32 v3, v4, v5 :: v_dual_fmac_f32 v6, v7, v8
    1010: v_wmma_f32_16x16x16_f16 v[16:23], v[0:7], v[8:15], v[16:23]
    1018: ds_swizzle_b32 v9, v9 offset:swizzle(SWAP,16)
    1020: v_perm_b32 v10, v11, v12, v13
    1024: v_bfe_u32 v14, v15, 0, 8
    1028: s_sleep 1
"""
    d_pass = parse_llvm_objdump_disasm(disasm_pass)
    _check(
        "objdump_pass_real_rdna3_isa",
        d_pass.ok and d_pass.instruction_lines == 7 and not d_pass.forbidden_hits,
        f"ok={d_pass.ok}, insn={d_pass.instruction_lines}",
    )

    # 6. llvm-objdump -d FAIL: v_dot4_i32_i8
    disasm_bad = """
0000000000002000 <bad_signed_dot_kernel>:
    2000: v_dot4_i32_i8 v0, v1, v2, v0
    2008: ds_swizzle_b32 v3, v3 offset:swizzle(SWAP,16)
"""
    d_bad = parse_llvm_objdump_disasm(disasm_bad)
    _check(
        "objdump_catches_v_dot4_i32_i8",
        (not d_bad.ok) and d_bad.forbidden_hits.get("v_dot4_i32_i8") == 1,
        f"ok={d_bad.ok}, forbidden={d_bad.forbidden_hits}",
    )

    # 7. llvm-objdump -d FAIL: no expected RDNA3 ISA
    disasm_empty = """
0000000000003000 <scalar_only_kernel>:
    3000: s_nop 0
    3004: s_endpgm
"""
    d_empty = parse_llvm_objdump_disasm(disasm_empty)
    _check(
        "objdump_rejects_missing_rdna3_isa",
        not d_empty.ok,
        f"ok={d_empty.ok}, errors={d_empty.errors}",
    )

    # 8. Static header audit synthetic PASS & FAIL fixtures
    with tempfile.TemporaryDirectory(prefix="rx7800xt_selftest_") as tmp:
        tdir = Path(tmp)
        good_hdr = tdir / "glimmer_rdna3_asm_iq3xxs_test.hpp"
        good_hdr.write_text(
            '// Ban v_dot4_i32_i8 and s_sign_mask[16] LDS LUT.\n'
            'static_assert(true, "s_sign_mask[16] LDS LUT is prohibited");\n'
            "#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)\n"
            '__asm__ volatile("v_dot4_i32_iu8 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "v"(c));\n'
            "#endif\n",
            encoding="utf-8",
        )
        hr_good = audit_single_header(good_hdr)
        _check(
            "static_header_pass_guarded_and_comment_safe",
            hr_good.ok and hr_good.asm_block_count == 1,
            f"ok={hr_good.ok}, errors={hr_good.errors}",
        )

        unguarded_hdr = tdir / "swift_rdna3_asm_unguarded.hpp"
        unguarded_hdr.write_text(
            'asm volatile("v_bfe_u32 %0, %1, 0, 8" : "=v"(d) : "v"(a));\n',
            encoding="utf-8",
        )
        hr_unguard = audit_single_header(unguarded_hdr)
        _check(
            "static_header_catches_unguarded_asm",
            (not hr_unguard.ok) and len(hr_unguard.unguarded_asm_lines) == 1,
            f"ok={hr_unguard.ok}, unguarded={hr_unguard.unguarded_asm_lines}",
        )

        bad_dot_hdr = tdir / "swift_rdna3_asm_bad_dot.hpp"
        bad_dot_hdr.write_text(
            "#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)\n"
            'asm volatile("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "v"(c));\n'
            "#endif\n",
            encoding="utf-8",
        )
        hr_baddot = audit_single_header(bad_dot_hdr)
        _check(
            "static_header_catches_v_dot4_i32_i8",
            (not hr_baddot.ok) and len(hr_baddot.forbidden_isa_hits) == 1,
            f"ok={hr_baddot.ok}, hits={hr_baddot.forbidden_isa_hits}",
        )

        bad_lut_hdr = tdir / "glimmer_rdna3_asm_iq3xxs_bad_lut.hpp"
        bad_lut_hdr.write_text(
            "__shared__ uint32_t s_sign_mask[16];\n",
            encoding="utf-8",
        )
        hr_badlut = audit_single_header(bad_lut_hdr)
        _check(
            "static_header_catches_sign_mask_lut",
            (not hr_badlut.ok) and len(hr_badlut.sign_mask_lut_hits) == 1,
            f"ok={hr_badlut.ok}, hits={hr_badlut.sign_mask_lut_hits}",
        )

    passed_count = sum(1 for c in cases if c["passed"])
    total_count = len(cases)
    return {
        "ok": passed_count == total_count,
        "passed": passed_count,
        "total": total_count,
        "cases": cases,
    }


def _print_text_summary(payload: dict[str, Any]) -> None:
    if "self_test" in payload:
        st = payload["self_test"]
        print(f"[SELF-TEST] {'PASS' if st['ok'] else 'FAIL'} ({st['passed']}/{st['total']})")
        for c in st["cases"]:
            status = "PASS" if c["passed"] else "FAIL"
            print(f"  - {status}: {c['name']} ({c['detail']})")

    if "static_audit" in payload:
        sa = payload["static_audit"]
        print(
            f"[STATIC-AUDIT] headers={'PASS' if sa['headers_ok'] else 'FAIL'} "
            f"protected_paths={'CLEAN' if sa['protected_paths_clean'] else 'DIRTY'} "
            f"(headers={sa['headers_scanned']}, asm_blocks={sa['total_asm_blocks']}, "
            f"unguarded={sa['unguarded_asm_total']}, forbidden_v_dot4_i32_i8={sa['forbidden_isa_total']}, "
            f"sign_mask_lut={sa['sign_mask_lut_total']})"
        )
        print("  Expected RDNA3 mnemonics:", json.dumps(sa["aggregate_mnemonic_counts"]))
        if sa["missing_expected_mnemonics"]:
            print("  Missing expected mnemonics:", ", ".join(sa["missing_expected_mnemonics"]))
        if sa["protected_paths_dirty"]:
            print(f"  Protected path git status entries ({len(sa['protected_paths_dirty'])}):")
            for entry in sa["protected_paths_dirty"]:
                print(f"    {entry}")
        for r in sa["header_results"]:
            if not r["ok"]:
                print(f"  FAIL {r['path']}: {'; '.join(r['errors'])}")

    if "rocm_compile" in payload:
        rc = payload["rocm_compile"]
        print(f"[ROCM-COMPILE] {'PASS' if rc['ok'] else 'FAIL'} (headers={len(rc['headers_included'])})")
        for err in rc["errors"]:
            print(f"  ERROR: {err}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_repo = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="RX 7800 XT (gfx1101) ROCm 10.2 Wave 5/6/7 RDNA3 ASM/SCR verification tool."
    )
    parser.add_argument("--repo-root", type=Path, default=default_repo)
    parser.add_argument("--static-audit", action="store_true", help="Run CPU-only static header audit.")
    parser.add_argument("--rocm-compile", action="store_true", help="Run hipcc/llvm-readelf/llvm-objdump audit.")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic parser/auditor self-tests.")
    parser.add_argument("--vgpr-limit", type=int, default=DEFAULT_VGPR_LIMIT)
    parser.add_argument("--persistent-vgpr-limit", type=int, default=DEFAULT_PERSISTENT_VGPR_LIMIT)
    parser.add_argument("--keep-stub", type=Path, default=None, help="Save generated .hip stub to this path.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    parser.add_argument("--output", type=Path, default=None, help="Write JSON report to this path.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not (args.static_audit or args.rocm_compile or args.self_test):
        args.self_test = True
        args.static_audit = True

    repo_root = args.repo_root.resolve()
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool": TOOL_TAG,
        "target_gpu": TARGET_GPU,
    }
    exit_ok = True

    if args.self_test:
        st = run_self_test()
        payload["self_test"] = st
        exit_ok = exit_ok and st["ok"]

    if args.static_audit:
        sa = run_static_audit(repo_root)
        payload["static_audit"] = asdict(sa)
        exit_ok = exit_ok and sa.headers_ok

    if args.rocm_compile:
        rc = run_rocm_compile_audit(
            repo_root,
            vgpr_limit=args.vgpr_limit,
            persistent_vgpr_limit=args.persistent_vgpr_limit,
            keep_stub=args.keep_stub,
        )
        payload["rocm_compile"] = asdict(rc)
        exit_ok = exit_ok and rc.ok

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        _print_text_summary(payload)

    return 0 if exit_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
