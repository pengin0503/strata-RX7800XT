#!/usr/bin/env python3
"""Track 10: Automated RDNA3 ELF/ASM SCR=0 B & VGPR Occupancy Static Auditor + CI Gate.

Target: RX 7800 XT (gfx1101, Wave32, vgpr_granule=16, lds_max=65536, SCR==0 B hard fail)
Also supports RDNA4 (gfx1200/gfx1201, Wave32, vgpr_granule=24) matching
engine/src/glimmer/rdna3_vgpr_audit.hpp exactly.

Pure Python 3.11+ standard library only (no PyYAML required).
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
from typing import Any, Sequence

# --- RDNA4 (gfx1200 / gfx1201) exact constants from engine/src/glimmer/rdna3_vgpr_audit.hpp ---
RDNA4_EFFECTIVE_VGPR_DWORDS_PER_SIMD: int = 47104
RDNA4_VGPR_GRANULE: int = 24
RDNA4_MAX_WAVES_PER_SIMD: int = 16
RDNA4_VGPR_16_WAVE_MAX: int = 96
RDNA4_VGPR_12_WAVE_MAX: int = 120
RDNA4_VGPR_10_WAVE_MAX: int = 144

# --- RDNA3 (gfx1101, RX 7800 XT) Wave32 constants from engine/src/glimmer/rdna3_vgpr_audit.hpp ---
RDNA3_VGPRS_PER_SIMD: int = 1536
RDNA3_VGPR_GRANULE: int = 16
RDNA3_MAX_WAVES_PER_SIMD: int = 16
RDNA3_VGPR_16_WAVE_MAX: int = 96

GFX1101_LDS_MAX_BYTES: int = 65536
GFX1101_SCRATCH_MAX_BYTES: int = 0  # Hard fail on SCR > 0 B
DEFAULT_NEAR_CLIFF_THRESHOLD: int = 8

_RE_VDOT4_I32_I8 = re.compile(r"\bv_dot4_i32_i8\b")
_RE_ASM_KERNEL_BEGIN = re.compile(r"^\s*\.amdhsa_kernel\s+(\S+)")
_RE_ASM_KERNEL_END = re.compile(r"^\s*\.end_amdhsa_kernel\b")
_RE_ASM_DIRECTIVE = re.compile(
    r"^\s*\.(amdhsa_private_segment_fixed_size|amdhsa_group_segment_fixed_size|"
    r"amdhsa_next_free_vgpr|amdhsa_next_free_sgpr)\s+(\d+)"
)
_RE_ASM_COMMENT = re.compile(r"(?://|;|#).*$")
_RE_ASM_TARGET = re.compile(r"^\s*\.amdgcn_target\s+\"([^\"]+)\"")
_RE_GFX_ARCH = re.compile(r"\b(gfx\d+)\b")
_RE_YAML_KV = re.compile(r"^([ \t]*)-\s*(.+)$|^([ \t]*)([A-Za-z0-9_.\-]+)\s*:\s*(.*)$")


def classify_rdna_vgpr_arch(arch: str) -> str:
    """Classify gfx arch string to 'gfx110x', 'gfx120x', or 'unknown'."""
    a = arch.strip().lower()
    if a.startswith("gfx110"):
        return "gfx110x"
    if a.startswith("gfx120"):
        return "gfx120x"
    return "unknown"


def rdna_vgpr_granule(arch: str) -> int:
    """Return VGPR allocation granule for the given gfx arch, or -1 if unknown."""
    cls = classify_rdna_vgpr_arch(arch)
    if cls == "gfx110x":
        return RDNA3_VGPR_GRANULE
    if cls == "gfx120x":
        return RDNA4_VGPR_GRANULE
    return -1


def rdna4_vgpr_waves_per_simd(num_regs: int) -> int:
    """Exact RDNA4 (gfx120*) waves/SIMD lookup matching rdna3_vgpr_audit.hpp."""
    if num_regs <= 0:
        return -1
    if num_regs <= RDNA4_VGPR_16_WAVE_MAX:
        return RDNA4_MAX_WAVES_PER_SIMD
    if num_regs <= RDNA4_VGPR_12_WAVE_MAX:
        return 12
    if num_regs <= RDNA4_VGPR_10_WAVE_MAX:
        return 10
    alloc = ((num_regs + RDNA4_VGPR_GRANULE - 1) // RDNA4_VGPR_GRANULE) * RDNA4_VGPR_GRANULE
    return max(1, RDNA4_EFFECTIVE_VGPR_DWORDS_PER_SIMD // (alloc * 32))


def rdna3_vgpr_waves_per_simd(num_regs: int) -> int:
    """Exact RDNA3 (gfx110*) Wave32 waves/SIMD lookup matching rdna3_vgpr_audit.hpp."""
    if num_regs <= 0:
        return -1
    if num_regs <= RDNA3_VGPR_16_WAVE_MAX:
        return RDNA3_MAX_WAVES_PER_SIMD
    alloc = ((num_regs + RDNA3_VGPR_GRANULE - 1) // RDNA3_VGPR_GRANULE) * RDNA3_VGPR_GRANULE
    if alloc > 256:
        return -1
    return max(1, min(RDNA3_MAX_WAVES_PER_SIMD, RDNA3_VGPRS_PER_SIMD // alloc))


def rdna_vgpr_waves_per_simd(arch: str, num_regs: int) -> int:
    """Arch-keyed estimated waves/SIMD from compiled kernel VGPR count."""
    cls = classify_rdna_vgpr_arch(arch)
    if cls == "gfx110x":
        return rdna3_vgpr_waves_per_simd(num_regs)
    if cls == "gfx120x":
        return rdna4_vgpr_waves_per_simd(num_regs)
    return -1


def rdna_next_vgpr_cliff(arch: str, num_regs: int) -> int:
    """Return VGPRs to trim to reach the next lower occupancy cliff, or 0."""
    if num_regs <= 0:
        return 0
    cls = classify_rdna_vgpr_arch(arch)
    if cls == "gfx120x":
        if num_regs <= RDNA4_VGPR_16_WAVE_MAX:
            return 0
        for b in (240, 216, 192, 168, 144, 120, 96):
            if num_regs > b:
                return num_regs - b
        return 0
    if cls == "gfx110x":
        if num_regs <= RDNA3_VGPR_16_WAVE_MAX:
            return 0
        cur_w = rdna3_vgpr_waves_per_simd(num_regs)
        for b in (240, 224, 208, 192, 176, 160, 144, 128, 112, 96):
            if num_regs > b and rdna3_vgpr_waves_per_simd(b) > cur_w:
                return num_regs - b
        return 0
    return 0


@dataclass
class VgprCliffAdvice:
    vgpr_granule: int = -1
    waves_per_simd: int = -1
    trim_vgprs: int = 0
    target_waves_per_simd: int = -1
    near_cliff: bool = False


def rdna_vgpr_audit(
    arch: str,
    num_regs: int,
    near_cliff_threshold: int = DEFAULT_NEAR_CLIFF_THRESHOLD,
) -> VgprCliffAdvice:
    """Compute VGPR occupancy cliff advice matching rdna3_vgpr_audit.hpp."""
    advice = VgprCliffAdvice(vgpr_granule=rdna_vgpr_granule(arch))
    advice.waves_per_simd = rdna_vgpr_waves_per_simd(arch, num_regs)
    if advice.waves_per_simd <= 0:
        return advice
    advice.trim_vgprs = rdna_next_vgpr_cliff(arch, num_regs)
    if advice.trim_vgprs > 0:
        advice.target_waves_per_simd = rdna_vgpr_waves_per_simd(arch, num_regs - advice.trim_vgprs)
        advice.near_cliff = (
            advice.trim_vgprs <= near_cliff_threshold
            and advice.target_waves_per_simd > advice.waves_per_simd
        )
    else:
        advice.target_waves_per_simd = advice.waves_per_simd
    return advice


@dataclass
class KernelRecord:
    name: str
    arch: str = "gfx1101"
    private_segment_fixed_size: int = 0
    group_segment_fixed_size: int = 0
    vgpr_count: int = 0
    sgpr_count: int = 0
    wavefront_size: int = 32
    source: str = "unknown"  # "elf_yaml" or "asm"
    vdot4_lines: list[int] = field(default_factory=list)


@dataclass
class KernelAuditResult:
    name: str
    arch: str
    source: str
    private_segment_fixed_size: int
    group_segment_fixed_size: int
    vgpr_count: int
    sgpr_count: int
    wavefront_size: int
    vgpr_granule: int
    waves_per_simd: int
    trim_vgprs: int
    target_waves_per_simd: int
    near_cliff: bool
    vdot4_count: int
    vdot4_lines: list[int]
    passed: bool
    violations: list[str]
    warnings: list[str]


def _parse_int(val: str, default: int = 0) -> int:
    try:
        return int(val.strip().strip("'\""))
    except ValueError:
        return default


def _strip_yaml_quotes(val: str) -> str:
    s = val.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        return s[1:-1]
    return s


def _extract_arch_from_text(text: str, default_arch: str = "gfx1101") -> str:
    m = _RE_GFX_ARCH.search(text)
    return m.group(1).lower() if m else default_arch


def parse_amdgpu_elf_notes_yaml(text: str, default_arch: str = "gfx1101") -> list[KernelRecord]:
    """Parse AMDGPU metadata YAML emitted by `llvm-readelf --notes` (amdhsa.kernels)."""
    kernels: list[KernelRecord] = []
    in_kernels = False
    kernels_indent = -1
    current: dict[str, Any] | None = None
    item_indent = -1
    detected_arch = default_arch

    for raw_line in text.splitlines():
        if not raw_line.strip() or raw_line.strip().startswith("#"):
            continue
        if raw_line.strip() == "...":
            if current is not None:
                kernels.append(_dict_to_kernel_record(current, detected_arch))
                current = None
            in_kernels = False
            continue

        # Detect architecture from note header or target string if present
        if "amdgcn-amd-amdhsa--" in raw_line:
            detected_arch = _extract_arch_from_text(raw_line, detected_arch)

        stripped = raw_line.lstrip(" \t")
        indent = len(raw_line) - len(stripped)

        if not in_kernels:
            if stripped.startswith("amdhsa.kernels:"):
                in_kernels = True
                kernels_indent = indent
            continue

        # Exiting amdhsa.kernels block
        if indent <= kernels_indent and not stripped.startswith("-"):
            if current is not None:
                kernels.append(_dict_to_kernel_record(current, detected_arch))
                current = None
            in_kernels = False
            continue

        # New kernel item in sequence (ignore nested lists such as .args:)
        if stripped.startswith("- ") and (item_indent == -1 or indent == item_indent):
            if current is not None:
                kernels.append(_dict_to_kernel_record(current, detected_arch))
            current = {}
            item_indent = indent
            rest = stripped[2:].strip()
            if ":" in rest:
                k, v = rest.split(":", 1)
                current[k.strip()] = _strip_yaml_quotes(v)
            continue

        if current is None:
            continue

        # Only capture direct fields of the kernel mapping (skip nested args lists)
        if ":" in stripped and indent > item_indent:
            k, v = stripped.split(":", 1)
            key = k.strip()
            if key in (
                ".name",
                ".symbol",
                ".private_segment_fixed_size",
                ".group_segment_fixed_size",
                ".vgpr_count",
                ".sgpr_count",
                ".wavefront_size",
                ".kernarg_segment_size",
                ".arch",
            ):
                current[key] = _strip_yaml_quotes(v)

    if current is not None:
        kernels.append(_dict_to_kernel_record(current, detected_arch))
    return kernels


def _dict_to_kernel_record(d: dict[str, Any], default_arch: str) -> KernelRecord:
    name = str(d.get(".name") or d.get(".symbol") or "<unnamed>")
    arch = str(d.get(".arch") or default_arch)
    return KernelRecord(
        name=name,
        arch=arch,
        private_segment_fixed_size=_parse_int(str(d.get(".private_segment_fixed_size", 0))),
        group_segment_fixed_size=_parse_int(str(d.get(".group_segment_fixed_size", 0))),
        vgpr_count=_parse_int(str(d.get(".vgpr_count", 0))),
        sgpr_count=_parse_int(str(d.get(".sgpr_count", 0))),
        wavefront_size=_parse_int(str(d.get(".wavefront_size", 32)), default=32),
        source="elf_yaml",
    )


def parse_amdgpu_asm(text: str, default_arch: str = "gfx1101") -> tuple[list[KernelRecord], list[int]]:
    """Parse AMDGPU `.s` assembly `.amdhsa_*` directives and scan for `v_dot4_i32_i8`."""
    kernels: list[KernelRecord] = []
    global_vdot4_lines: list[int] = []
    current_name: str | None = None
    current_attrs: dict[str, int] = {}
    detected_arch = default_arch
    current_label: str | None = None
    per_label_vdot4: dict[str, list[int]] = {}

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        clean = _RE_ASM_COMMENT.sub("", raw_line).strip()
        if not clean:
            continue

        m_target = _RE_ASM_TARGET.match(clean)
        if m_target:
            detected_arch = _extract_arch_from_text(m_target.group(1), detected_arch)
            continue

        # Track function/kernel labels to associate raw instructions when possible
        if clean.endswith(":") and not clean.startswith("."):
            current_label = clean[:-1].strip()
            continue

        if _RE_VDOT4_I32_I8.search(clean):
            global_vdot4_lines.append(lineno)
            if current_label:
                per_label_vdot4.setdefault(current_label, []).append(lineno)

        m_begin = _RE_ASM_KERNEL_BEGIN.match(clean)
        if m_begin:
            current_name = m_begin.group(1)
            current_attrs = {}
            continue

        if _RE_ASM_KERNEL_END.match(clean):
            if current_name is not None:
                vdot4_hits = per_label_vdot4.get(current_name, [])
                kernels.append(
                    KernelRecord(
                        name=current_name,
                        arch=detected_arch,
                        private_segment_fixed_size=current_attrs.get("amdhsa_private_segment_fixed_size", 0),
                        group_segment_fixed_size=current_attrs.get("amdhsa_group_segment_fixed_size", 0),
                        vgpr_count=current_attrs.get("amdhsa_next_free_vgpr", 0),
                        sgpr_count=current_attrs.get("amdhsa_next_free_sgpr", 0),
                        wavefront_size=32,
                        source="asm",
                        vdot4_lines=list(vdot4_hits),
                    )
                )
                current_name = None
                current_attrs = {}
            continue

        if current_name is not None:
            m_dir = _RE_ASM_DIRECTIVE.match(clean)
            if m_dir:
                current_attrs[m_dir.group(1)] = int(m_dir.group(2))

    # If v_dot4_i32_i8 appeared outside a matched kernel label, attach to first kernel or synthesize
    matched_lines = {ln for k in kernels for ln in k.vdot4_lines}
    unmatched = [ln for ln in global_vdot4_lines if ln not in matched_lines]
    if unmatched:
        if kernels:
            # Attach unmatched hits to a synthetic module-level record so nothing is dropped
            kernels.append(
                KernelRecord(
                    name="<module_raw_isa>",
                    arch=detected_arch,
                    private_segment_fixed_size=0,
                    group_segment_fixed_size=0,
                    vgpr_count=0,
                    sgpr_count=0,
                    wavefront_size=32,
                    source="asm",
                    vdot4_lines=unmatched,
                )
            )
        else:
            kernels.append(
                KernelRecord(
                    name="<module_raw_isa>",
                    arch=detected_arch,
                    source="asm",
                    vdot4_lines=unmatched,
                )
            )

    return kernels, global_vdot4_lines


def audit_kernel(
    rec: KernelRecord,
    *,
    lds_max_bytes: int = GFX1101_LDS_MAX_BYTES,
    scratch_max_bytes: int = GFX1101_SCRATCH_MAX_BYTES,
    near_cliff_threshold: int = DEFAULT_NEAR_CLIFF_THRESHOLD,
) -> KernelAuditResult:
    """Audit a single kernel record against RDNA3/gfx1101 invariants."""
    violations: list[str] = []
    warnings: list[str] = []
    advice = rdna_vgpr_audit(rec.arch, rec.vgpr_count, near_cliff_threshold=near_cliff_threshold)

    if rec.private_segment_fixed_size > scratch_max_bytes:
        violations.append(
            f"SCR_SPILL: private_segment_fixed_size={rec.private_segment_fixed_size} B > {scratch_max_bytes} B"
        )
    if rec.group_segment_fixed_size > lds_max_bytes:
        violations.append(
            f"LDS_OVERFLOW: group_segment_fixed_size={rec.group_segment_fixed_size} B > {lds_max_bytes} B"
        )
    if rec.vdot4_lines:
        violations.append(
            f"FORBIDDEN_VDOT4_I32_I8: {len(rec.vdot4_lines)} hit(s) at line(s) {rec.vdot4_lines}"
        )
    if rec.name != "<module_raw_isa>" and advice.vgpr_granule > 0 and rec.vgpr_count > 0:
        if advice.waves_per_simd <= 0:
            violations.append(
                f"VGPR_EXCEEDS_MAX: vgpr_count={rec.vgpr_count} unsupported on {rec.arch}"
            )
        elif advice.near_cliff:
            warnings.append(
                f"NEAR_VGPR_CLIFF: trim {advice.trim_vgprs} VGPR(s) "
                f"({rec.vgpr_count}->{rec.vgpr_count - advice.trim_vgprs}) "
                f"for {advice.waves_per_simd}->{advice.target_waves_per_simd} waves/SIMD"
            )

    return KernelAuditResult(
        name=rec.name,
        arch=rec.arch,
        source=rec.source,
        private_segment_fixed_size=rec.private_segment_fixed_size,
        group_segment_fixed_size=rec.group_segment_fixed_size,
        vgpr_count=rec.vgpr_count,
        sgpr_count=rec.sgpr_count,
        wavefront_size=rec.wavefront_size,
        vgpr_granule=advice.vgpr_granule,
        waves_per_simd=advice.waves_per_simd,
        trim_vgprs=advice.trim_vgprs,
        target_waves_per_simd=advice.target_waves_per_simd,
        near_cliff=advice.near_cliff,
        vdot4_count=len(rec.vdot4_lines),
        vdot4_lines=rec.vdot4_lines,
        passed=(len(violations) == 0),
        violations=violations,
        warnings=warnings,
    )


def build_report(
    results: Sequence[KernelAuditResult],
    *,
    mode: str,
    target: str,
    arch: str,
) -> dict[str, Any]:
    passed_count = sum(1 for r in results if r.passed)
    failed_count = len(results) - passed_count
    total_violations = sum(len(r.violations) for r in results)
    total_warnings = sum(len(r.warnings) for r in results)
    return {
        "schema_version": "1.0",
        "tool": "rdna3_elf_scr_audit",
        "mode": mode,
        "target": target,
        "arch": arch,
        "status": "PASS" if failed_count == 0 else "FAIL",
        "ok": failed_count == 0,
        "kernels_audited": len(results),
        "kernels_passed": passed_count,
        "kernels_failed": failed_count,
        "total_violations": total_violations,
        "total_warnings": total_warnings,
        "kernels": [asdict(r) for r in results],
    }


def scan_elf(elf_path: Path, arch: str = "gfx1101") -> dict[str, Any]:
    """Invoke `llvm-readelf --notes` on an AMDGPU ELF binary and audit all kernels."""
    readelf = shutil.which("llvm-readelf") or "/opt/rocm/llvm/bin/llvm-readelf"
    proc = subprocess.run(
        [readelf, "--notes", str(elf_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {
            "schema_version": "1.0",
            "tool": "rdna3_elf_scr_audit",
            "mode": "scan-elf",
            "target": str(elf_path),
            "arch": arch,
            "status": "FAIL",
            "ok": False,
            "error": f"llvm-readelf exited {proc.returncode}: {proc.stderr.strip()}",
            "kernels_audited": 0,
            "kernels_passed": 0,
            "kernels_failed": 0,
            "kernels": [],
        }
    records = parse_amdgpu_elf_notes_yaml(proc.stdout, default_arch=arch)
    results = [audit_kernel(r) for r in records]
    return build_report(results, mode="scan-elf", target=str(elf_path), arch=arch)


def scan_asm(asm_path: Path, arch: str = "gfx1101") -> dict[str, Any]:
    """Parse an AMDGPU `.s` assembly file and audit all kernels + raw ISA."""
    text = asm_path.read_text(encoding="utf-8", errors="replace")
    records, _ = parse_amdgpu_asm(text, default_arch=arch)
    results = [audit_kernel(r) for r in records]
    return build_report(results, mode="scan-asm", target=str(asm_path), arch=arch)


def run_self_test() -> dict[str, Any]:
    """Run built-in verification suite covering all Track 10 invariants."""
    checks: list[dict[str, Any]] = []

    def check(name: str, cond: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(cond), "detail": detail})

    # 1. Valid gfx1101 kernel via AMDGPU ELF metadata YAML (SCR=0 B, LDS<=65536, VGPR=96)
    valid_yaml = """\
amdhsa.kernels:
  - .args:
      - .offset: 0
        .size: 8
    .group_segment_fixed_size: 32768
    .kernarg_segment_size: 64
    .name: glimmer_dflash2_valid_gfx1101
    .private_segment_fixed_size: 0
    .sgpr_count: 64
    .symbol: glimmer_dflash2_valid_gfx1101.kd
    .vgpr_count: 96
    .wavefront_size: 32
...
"""
    yk_valid = parse_amdgpu_elf_notes_yaml(valid_yaml, default_arch="gfx1101")
    ya_valid = audit_kernel(yk_valid[0]) if yk_valid else None
    check(
        "valid_gfx1101_elf_yaml_scr_0",
        ya_valid is not None
        and ya_valid.passed
        and ya_valid.private_segment_fixed_size == 0
        and ya_valid.vgpr_granule == 16
        and ya_valid.waves_per_simd == 16,
        f"parsed={len(yk_valid)}, passed={ya_valid.passed if ya_valid else False}, "
        f"waves={ya_valid.waves_per_simd if ya_valid else -1}, granule={ya_valid.vgpr_granule if ya_valid else -1}",
    )

    # 2. Failing SCR > 0 B spill detection (ELF YAML)
    spill_yaml = """\
amdhsa.kernels:
  - .group_segment_fixed_size: 16384
    .name: glimmer_spilling_kernel
    .private_segment_fixed_size: 64
    .sgpr_count: 48
    .vgpr_count: 128
    .wavefront_size: 32
...
"""
    yk_spill = parse_amdgpu_elf_notes_yaml(spill_yaml, default_arch="gfx1101")
    ya_spill = audit_kernel(yk_spill[0]) if yk_spill else None
    check(
        "fail_scr_spill_gt_0",
        ya_spill is not None
        and not ya_spill.passed
        and any("SCR_SPILL" in v for v in ya_spill.violations),
        f"passed={ya_spill.passed if ya_spill else None}, violations={ya_spill.violations if ya_spill else []}",
    )

    # 3. Failing LDS > 65536 B detection (ASM)
    lds_asm = """\
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx1101"
glimmer_lds_overflow:
\ts_endpgm
\t.amdhsa_kernel glimmer_lds_overflow
\t\t.amdhsa_group_segment_fixed_size 65552
\t\t.amdhsa_private_segment_fixed_size 0
\t\t.amdhsa_next_free_vgpr 64
\t\t.amdhsa_next_free_sgpr 32
\t.end_amdhsa_kernel
"""
    ak_lds, _ = parse_amdgpu_asm(lds_asm, default_arch="gfx1101")
    aa_lds = audit_kernel(ak_lds[0]) if ak_lds else None
    check(
        "fail_lds_gt_65536",
        aa_lds is not None
        and not aa_lds.passed
        and any("LDS_OVERFLOW" in v for v in aa_lds.violations),
        f"passed={aa_lds.passed if aa_lds else None}, violations={aa_lds.violations if aa_lds else []}",
    )

    # 4. Failing v_dot4_i32_i8 raw instruction detection (ASM)
    vdot4_asm = """\
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx1101"
glimmer_bad_vdot4:
\tv_dot4_i32_i8 v0, v1, v2, v3
\ts_endpgm
\t.amdhsa_kernel glimmer_bad_vdot4
\t\t.amdhsa_group_segment_fixed_size 0
\t\t.amdhsa_private_segment_fixed_size 0
\t\t.amdhsa_next_free_vgpr 64
\t\t.amdhsa_next_free_sgpr 32
\t.end_amdhsa_kernel
"""
    ak_vdot, vdot_lines = parse_amdgpu_asm(vdot4_asm, default_arch="gfx1101")
    aa_vdot = audit_kernel(ak_vdot[0]) if ak_vdot else None
    check(
        "fail_vdot4_i32_i8_detection",
        aa_vdot is not None
        and not aa_vdot.passed
        and len(vdot_lines) == 1
        and any("FORBIDDEN_VDOT4_I32_I8" in v for v in aa_vdot.violations),
        f"passed={aa_vdot.passed if aa_vdot else None}, vdot_lines={vdot_lines}, "
        f"violations={aa_vdot.violations if aa_vdot else []}",
    )

    # 5. gfx1101 vs gfx1201 granule & occupancy cliff difference (16 vs 24)
    g11 = rdna_vgpr_granule("gfx1101")
    g12 = rdna_vgpr_granule("gfx1201")
    w11_128 = rdna_vgpr_waves_per_simd("gfx1101", 128)
    w12_128 = rdna_vgpr_waves_per_simd("gfx1201", 128)
    w11_192 = rdna_vgpr_waves_per_simd("gfx1101", 192)
    w12_192 = rdna_vgpr_waves_per_simd("gfx1201", 192)
    adv11_100 = rdna_vgpr_audit("gfx1101", 100)
    adv12_100 = rdna_vgpr_audit("gfx1201", 100)
    check(
        "gfx1101_vs_gfx1201_granule_16_vs_24",
        g11 == 16
        and g12 == 24
        and w11_128 == 12
        and w12_128 == 10
        and w11_192 == 8
        and w12_192 == 7
        and adv11_100.near_cliff
        and adv11_100.trim_vgprs == 4
        and adv12_100.near_cliff
        and adv12_100.trim_vgprs == 4,
        f"granule=({g11},{g12}), w@128=({w11_128},{w12_128}), w@192=({w11_192},{w12_192}), "
        f"trim@100=({adv11_100.trim_vgprs},{adv12_100.trim_vgprs})",
    )

    all_passed = all(c["passed"] for c in checks)
    return {
        "schema_version": "1.0",
        "tool": "rdna3_elf_scr_audit",
        "mode": "self-test",
        "status": "PASS" if all_passed else "FAIL",
        "ok": all_passed,
        "checks_total": len(checks),
        "checks_passed": sum(1 for c in checks if c["passed"]),
        "checks_failed": sum(1 for c in checks if not c["passed"]),
        "checks": checks,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="RDNA3 (gfx1101) ELF/ASM SCR=0 B & VGPR Occupancy Static Auditor"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true", help="Run built-in self-test suite")
    group.add_argument("--scan-elf", type=Path, help="Scan AMDGPU ELF binary via llvm-readelf --notes")
    group.add_argument("--scan-asm", type=Path, help="Scan AMDGPU .s assembly file")
    parser.add_argument("--arch", default="gfx1101", help="Default target gfx architecture (default: gfx1101)")
    args = parser.parse_args(argv)

    if args.self_test:
        report = run_self_test()
    elif args.scan_elf is not None:
        report = scan_elf(args.scan_elf, arch=args.arch)
    else:
        report = scan_asm(args.scan_asm, arch=args.arch)

    print(json.dumps(report, indent=2))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
