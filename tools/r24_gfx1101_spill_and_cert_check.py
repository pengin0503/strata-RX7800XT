#!/usr/bin/env python3
"""R24 GPU-MCU CI/Build Gates for AMD Radeon RX 7800 XT (gfx1101, RDNA3).

Standard-library-only CLI and library implementing two verification gates:
  1. `check-notes` (`spill=0` ELF/HSACO Note Checker):
     Parses `llvm-readelf --notes` (AMDGPU PAL/HSA YAML metadata `amdhsa.kernels`)
     for `.hsaco` / `.hip.o` binaries or raw YAML text and strictly enforces:
       - .vgpr_spill_count == 0
       - .sgpr_spill_count == 0
       - .private_segment_fixed_size == 0
       - .uses_dynamic_stack == false
       - .group_segment_fixed_size <= 65536  (RDNA3 64 KiB CTA-LDS cap)
       - .wavefront_size == 32               (Wave32 on gfx1101)

  2. `verify-plan` (GPU-MCU Safety Certificate Verifier):
     Validates a JSON execution plan against gfx1101 hardware & track contracts:
       - 30 WGP / 60 CU mask pairing & exclusive/shared invariants
       - Kernarg slot stride >= 416 B and args+meta <= 384 B when chaining enabled
       - LDS total <= 65,536 B (CTA) and shared-WGP total <= 131,072 B (WGP)
       - Plan PC bounds (valid jump targets, `kNodeEnd` reachable, no unbounded
         infinite loop without `loop_continue_flag` bound)
       - Track A/B isolation (no Track B opcodes allowed when `track == "A"`)
     Outputs a deterministic `r24.gpu_mcu.cert.v1` JSON certificate with
     pass/fail reasons and SHA-256 plan digest.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# gfx1101 (RX 7800 XT, RDNA3) Hardware & Contract Constants
# ---------------------------------------------------------------------------

TARGET_ARCH = "gfx1101"
GFX1101_WGP_COUNT = 30
GFX1101_CU_COUNT = 60
GFX1101_WGP_FULL_MASK = (1 << GFX1101_WGP_COUNT) - 1  # 0x3FFFFFFF
GFX1101_CU_FULL_MASK = (1 << GFX1101_CU_COUNT) - 1  # 0x0FFFFFFFFFFFFFFF
GFX1101_CTA_LDS_MAX_BYTES = 65536  # 64 KiB per CTA
GFX1101_WGP_LDS_MAX_BYTES = 131072  # 128 KiB per WGP (2 CUs)
GFX1101_WAVEFRONT_SIZE = 32

KERNARG_CHAIN_MIN_STRIDE_BYTES = 416
KERNARG_CHAIN_MAX_ARGS_META_BYTES = 384

CERT_SCHEMA_VERSION = "r24.gpu_mcu.cert.v1"

REQUIRED_KERNEL_FIELDS = (
    ".vgpr_spill_count",
    ".sgpr_spill_count",
    ".private_segment_fixed_size",
    ".uses_dynamic_stack",
    ".group_segment_fixed_size",
    ".wavefront_size",
)

# Opcodes strictly disallowed in Track A (deterministic spill=0 GPU-MCU track)
TRACK_B_OPCODES: Set[str] = {
    "kNodeHostCallback",
    "kNodeDynamicAlloc",
    "kNodeExternalRpc",
    "kNodeTrackBExec",
    "kNodeAsyncHostSync",
    "kNodeDynamicDispatch",
    "kNodeSpeculativeBranch",
    "kNodeHostFence",
}

TERMINAL_OPCODES: Set[str] = {
    "kNodeEnd",
}

UNCONDITIONAL_JUMP_OPCODES: Set[str] = {
    "kNodeJump",
    "kNodeGoto",
}


# ---------------------------------------------------------------------------
# Gate 1: spill=0 ELF/HSACO Note Checker
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class KernelMetadata:
    """Parsed scalar fields for a single entry under `amdhsa.kernels`."""

    name: str
    symbol: Optional[str]
    fields: Dict[str, Any]


@dataclasses.dataclass(frozen=True)
class KernelCheckResult:
    """Verification outcome for one kernel."""

    name: str
    symbol: Optional[str]
    passed: bool
    reasons: List[str]
    metrics: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "symbol": self.symbol,
            "passed": self.passed,
            "reasons": list(self.reasons),
            "metrics": dict(self.metrics),
        }


@dataclasses.dataclass(frozen=True)
class NotesCheckReport:
    """Aggregate verification outcome for an ELF/HSACO note dump."""

    target: Optional[str]
    passed: bool
    kernels: List[KernelCheckResult]
    reasons: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "r24.gfx1101.spill_check.v1",
            "expected_target": TARGET_ARCH,
            "detected_target": self.target,
            "status": "PASS" if self.passed else "FAIL",
            "passed": self.passed,
            "kernel_count": len(self.kernels),
            "reasons": list(self.reasons),
            "kernels": [k.to_dict() for k in self.kernels],
        }


def _parse_yaml_scalar(raw: str) -> Any:
    """Parse a YAML scalar value using stdlib only."""
    val = raw.strip()
    # Strip trailing inline comments if unquoted
    if val and val[0] not in ("'", '"'):
        comment_idx = val.find(" #")
        if comment_idx != -1:
            val = val[:comment_idx].strip()

    if not val or val in ("~", "null", "Null", "NULL"):
        return None
    if (val.startswith("'") and val.endswith("'") and len(val) >= 2) or (
        val.startswith('"') and val.endswith('"') and len(val) >= 2
    ):
        return val[1:-1]

    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False

    # Hex or decimal integer
    if re.fullmatch(r"[+-]?0[xX][0-9a-fA-F]+", val):
        return int(val, 16)
    if re.fullmatch(r"[+-]?[0-9]+", val):
        return int(val, 10)

    return val


def _split_key_value(segment: str) -> Optional[Tuple[str, str]]:
    """Split a YAML `key: value` line segment without breaking on colons inside quotes."""
    in_single = False
    in_double = False
    for idx, ch in enumerate(segment):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ":" and not in_single and not in_double:
            # Must be followed by end-of-line or whitespace
            if idx + 1 == len(segment) or segment[idx + 1] in (" ", "\t"):
                key = segment[:idx].strip().strip("'\"")
                rest = segment[idx + 1 :].strip()
                return key, rest
    return None


def parse_amdhsa_notes(text: str) -> Tuple[Optional[str], List[KernelMetadata]]:
    """Parse `amdhsa.target` and `amdhsa.kernels` entries from `llvm-readelf --notes` or raw YAML.

    Handles both raw YAML metadata and indented output from `llvm-readelf --notes`,
    including multiple YAML documents and nested `.args:` lists inside kernels.
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    detected_target: Optional[str] = None
    kernels: List[KernelMetadata] = []

    i = 0
    n = len(lines)
    while i < n:
        raw_line = lines[i]
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue

        indent = len(raw_line) - len(raw_line.lstrip(" "))

        # Capture amdhsa.target anywhere at document root level
        if stripped.startswith("amdhsa.target:"):
            kv = _split_key_value(stripped)
            if kv is not None and kv[1]:
                detected_target = str(_parse_yaml_scalar(kv[1]))
            i += 1
            continue

        if stripped.startswith("amdhsa.kernels:"):
            base_indent = indent
            i += 1
            item_indent: Optional[int] = None
            current_fields: Optional[Dict[str, Any]] = None
            nested_block_indent: Optional[int] = None

            while i < n:
                line = lines[i]
                st = line.strip()
                if not st or st.startswith("#"):
                    i += 1
                    continue

                cur_indent = len(line) - len(line.lstrip(" "))

                # End of amdhsa.kernels block
                if st in ("...", "---"):
                    break
                if cur_indent < base_indent:
                    break
                if cur_indent == base_indent and not st.startswith("- "):
                    break

                # Determine sequence item indent from the first `- ` under amdhsa.kernels
                if item_indent is None:
                    if st.startswith("- ") or st == "-":
                        item_indent = cur_indent
                    else:
                        # Unexpected non-sequence content
                        break

                # New kernel item
                if cur_indent == item_indent and (st.startswith("- ") or st == "-"):
                    if current_fields is not None:
                        kernels.append(_build_kernel_metadata(current_fields, len(kernels)))
                    current_fields = {}
                    nested_block_indent = None

                    after_dash = st[2:].strip() if st.startswith("- ") else ""
                    if after_dash:
                        kv = _split_key_value(after_dash)
                        if kv is not None:
                            key, raw_val = kv
                            if raw_val == "":
                                # Nested mapping/list (e.g., `.args:`)
                                nested_block_indent = item_indent + 2
                            else:
                                current_fields[key] = _parse_yaml_scalar(raw_val)
                    i += 1
                    continue

                # Inside a nested block (e.g., `.args:` entries) -> skip until dedented
                if nested_block_indent is not None:
                    if cur_indent > nested_block_indent:
                        i += 1
                        continue
                    # Dedented back to kernel key level
                    nested_block_indent = None

                # Kernel-level field (`cur_indent > item_indent`)
                if current_fields is not None and cur_indent > item_indent:
                    kv = _split_key_value(st)
                    if kv is not None:
                        key, raw_val = kv
                        if raw_val == "":
                            nested_block_indent = cur_indent
                        else:
                            current_fields[key] = _parse_yaml_scalar(raw_val)
                i += 1

            if current_fields is not None:
                kernels.append(_build_kernel_metadata(current_fields, len(kernels)))
            continue

        i += 1

    return detected_target, kernels


def _build_kernel_metadata(fields: Dict[str, Any], index: int) -> KernelMetadata:
    name = str(fields.get(".name") or fields.get(".symbol") or f"<unnamed_kernel_{index}>")
    symbol = str(fields[".symbol"]) if ".symbol" in fields and fields[".symbol"] is not None else None
    return KernelMetadata(name=name, symbol=symbol, fields=dict(fields))


def check_amdhsa_notes_text(
    text: str,
    *,
    max_cta_lds_bytes: int = GFX1101_CTA_LDS_MAX_BYTES,
    required_wavefront_size: int = GFX1101_WAVEFRONT_SIZE,
    require_gfx1101_target: bool = False,
) -> NotesCheckReport:
    """Validate parsed AMDGPU HSA kernel metadata against gfx1101 spill=0 & LDS/Wave32 rules."""
    detected_target, kernels = parse_amdhsa_notes(text)
    top_reasons: List[str] = []
    kernel_results: List[KernelCheckResult] = []

    if require_gfx1101_target:
        if not detected_target or TARGET_ARCH not in detected_target:
            top_reasons.append(
                f"amdhsa.target mismatch: expected '{TARGET_ARCH}', got {detected_target!r}"
            )
    elif detected_target is not None and TARGET_ARCH not in detected_target:
        top_reasons.append(
            f"amdhsa.target mismatch: expected '{TARGET_ARCH}', got {detected_target!r}"
        )

    if not kernels:
        top_reasons.append("no amdhsa.kernels entries found in notes metadata")

    for k in kernels:
        k_reasons: List[str] = []
        f = k.fields

        # Verify presence of all required fields
        for req in REQUIRED_KERNEL_FIELDS:
            if req not in f or f[req] is None:
                k_reasons.append(f"{k.name}: missing required metadata field {req}")

        vgpr_spill = f.get(".vgpr_spill_count")
        if vgpr_spill is not None:
            if not isinstance(vgpr_spill, int) or isinstance(vgpr_spill, bool) or vgpr_spill != 0:
                k_reasons.append(
                    f"{k.name}: .vgpr_spill_count must be 0, got {vgpr_spill!r}"
                )

        sgpr_spill = f.get(".sgpr_spill_count")
        if sgpr_spill is not None:
            if not isinstance(sgpr_spill, int) or isinstance(sgpr_spill, bool) or sgpr_spill != 0:
                k_reasons.append(
                    f"{k.name}: .sgpr_spill_count must be 0, got {sgpr_spill!r}"
                )

        priv_seg = f.get(".private_segment_fixed_size")
        if priv_seg is not None:
            if not isinstance(priv_seg, int) or isinstance(priv_seg, bool) or priv_seg != 0:
                k_reasons.append(
                    f"{k.name}: .private_segment_fixed_size must be 0, got {priv_seg!r}"
                )

        dyn_stack = f.get(".uses_dynamic_stack")
        if dyn_stack is not None:
            if not isinstance(dyn_stack, bool) or dyn_stack is not False:
                k_reasons.append(
                    f"{k.name}: .uses_dynamic_stack must be false, got {dyn_stack!r}"
                )

        lds_size = f.get(".group_segment_fixed_size")
        if lds_size is not None:
            if (
                not isinstance(lds_size, int)
                or isinstance(lds_size, bool)
                or lds_size < 0
                or lds_size > max_cta_lds_bytes
            ):
                k_reasons.append(
                    f"{k.name}: .group_segment_fixed_size ({lds_size!r}) exceeds "
                    f"gfx1101 CTA-LDS cap ({max_cta_lds_bytes} B)"
                )

        wave_size = f.get(".wavefront_size")
        if wave_size is not None:
            if (
                not isinstance(wave_size, int)
                or isinstance(wave_size, bool)
                or wave_size != required_wavefront_size
            ):
                k_reasons.append(
                    f"{k.name}: .wavefront_size must be {required_wavefront_size} (Wave32), "
                    f"got {wave_size!r}"
                )

        metrics = {field: f.get(field) for field in REQUIRED_KERNEL_FIELDS}
        for optional_field in (".vgpr_count", ".sgpr_count", ".kernarg_segment_size"):
            if optional_field in f:
                metrics[optional_field] = f[optional_field]

        kernel_results.append(
            KernelCheckResult(
                name=k.name,
                symbol=k.symbol,
                passed=len(k_reasons) == 0,
                reasons=k_reasons,
                metrics=metrics,
            )
        )
        top_reasons.extend(k_reasons)

    overall_passed = len(top_reasons) == 0 and len(kernel_results) > 0
    return NotesCheckReport(
        target=detected_target,
        passed=overall_passed,
        kernels=kernel_results,
        reasons=top_reasons,
    )


def find_llvm_readelf(explicit_path: Optional[str] = None) -> Optional[str]:
    """Locate `llvm-readelf` on Linux/ROCm hosts."""
    if explicit_path:
        p = Path(explicit_path)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
        found = shutil.which(explicit_path)
        if found:
            return found
        return None

    rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")
    candidates = [
        os.path.join(rocm_path, "llvm", "bin", "llvm-readelf"),
        "/opt/rocm/llvm/bin/llvm-readelf",
        "/opt/rocm-10.2/llvm/bin/llvm-readelf",
    ]
    for cand in candidates:
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand

    for tool_name in ("llvm-readelf", "amd-llvm-readelf", "readelf"):
        found = shutil.which(tool_name)
        if found:
            return found
    return None


def inspect_hsaco_file(
    binary_path: str | Path,
    *,
    llvm_readelf_path: Optional[str] = None,
    require_gfx1101_target: bool = False,
) -> NotesCheckReport:
    """Run `llvm-readelf --notes` on a `.hsaco` / `.hip.o` file and verify its kernels."""
    path = Path(binary_path)
    if not path.is_file():
        raise FileNotFoundError(f"HSACO/object binary not found: {path}")

    tool = find_llvm_readelf(llvm_readelf_path)
    if not tool:
        raise FileNotFoundError(
            "llvm-readelf not found in ROCM_PATH/llvm/bin, /opt/rocm/llvm/bin, or PATH"
        )

    proc = subprocess.run(
        [tool, "--notes", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{tool} --notes {path} failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )

    return check_amdhsa_notes_text(
        proc.stdout,
        require_gfx1101_target=require_gfx1101_target,
    )


# ---------------------------------------------------------------------------
# Gate 2: GPU-MCU Safety Certificate Verifier (`verify-plan`)
# ---------------------------------------------------------------------------


def _parse_bitmask(value: Any, field_name: str, errors: List[str]) -> Optional[int]:
    """Parse an integer or hex string bitmask."""
    if value is None:
        return None
    if isinstance(value, bool):
        errors.append(f"{field_name}: must be an integer or hex string, got bool")
        return None
    if isinstance(value, int):
        if value < 0:
            errors.append(f"{field_name}: bitmask must be non-negative, got {value}")
            return None
        return value
    if isinstance(value, str):
        s = value.strip()
        try:
            parsed = int(s, 0)
        except ValueError:
            errors.append(f"{field_name}: invalid bitmask string {value!r}")
            return None
        if parsed < 0:
            errors.append(f"{field_name}: bitmask must be non-negative, got {value!r}")
            return None
        return parsed
    errors.append(f"{field_name}: unsupported bitmask type {type(value).__name__}")
    return None


def wgp_mask_to_cu_mask(wgp_mask: int) -> int:
    """Expand a 30-bit WGP mask into its paired 60-bit CU mask (WGP w -> CUs 2w, 2w+1)."""
    cu_mask = 0
    for w in range(GFX1101_WGP_COUNT):
        if (wgp_mask >> w) & 1:
            cu_mask |= 0b11 << (2 * w)
    return cu_mask


def canonical_plan_digest(plan: Dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest of a JSON execution plan."""
    canonical = json.dumps(plan, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _check_wgp_cu_masks(plan: Dict[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    reasons: List[str] = []
    topo = plan.get("topology") or plan.get("wgp_cu_topology") or plan

    wgp_mask = _parse_bitmask(topo.get("wgp_mask"), "wgp_mask", reasons)
    cu_mask = _parse_bitmask(topo.get("cu_mask"), "cu_mask", reasons)
    excl_wgp = _parse_bitmask(topo.get("exclusive_wgp_mask"), "exclusive_wgp_mask", reasons)
    shared_wgp = _parse_bitmask(topo.get("shared_wgp_mask"), "shared_wgp_mask", reasons)

    if wgp_mask is None:
        reasons.append("wgp_mask: required 30-bit WGP mask is missing")
    else:
        if wgp_mask == 0:
            reasons.append("wgp_mask: must enable at least 1 WGP")
        if wgp_mask & ~GFX1101_WGP_FULL_MASK:
            reasons.append(
                f"wgp_mask: 0x{wgp_mask:x} exceeds 30-WGP gfx1101 range (max 0x{GFX1101_WGP_FULL_MASK:x})"
            )

    if cu_mask is None:
        reasons.append("cu_mask: required 60-bit CU mask is missing")
    else:
        if cu_mask == 0:
            reasons.append("cu_mask: must enable at least 2 paired CUs")
        if cu_mask & ~GFX1101_CU_FULL_MASK:
            reasons.append(
                f"cu_mask: 0x{cu_mask:x} exceeds 60-CU gfx1101 range (max 0x{GFX1101_CU_FULL_MASK:x})"
            )

    if wgp_mask is not None and cu_mask is not None:
        expected_cu = wgp_mask_to_cu_mask(wgp_mask & GFX1101_WGP_FULL_MASK)
        if cu_mask != expected_cu:
            # Identify unpaired or mismatched WGPs for clear diagnostics
            bad_wgps: List[int] = []
            for w in range(GFX1101_WGP_COUNT):
                w_on = (wgp_mask >> w) & 1
                cu_pair = (cu_mask >> (2 * w)) & 0b11
                if (w_on and cu_pair != 0b11) or (not w_on and cu_pair != 0b00):
                    bad_wgps.append(w)
            reasons.append(
                f"wgp/cu pairing mismatch: expected cu_mask=0x{expected_cu:x} for "
                f"wgp_mask=0x{wgp_mask:x}, got 0x{cu_mask:x} (mismatched WGPs: {bad_wgps[:8]})"
            )

    # Exclusive / Shared WGP mask invariants
    if excl_wgp is not None and (excl_wgp & ~GFX1101_WGP_FULL_MASK):
        reasons.append(
            f"exclusive_wgp_mask: 0x{excl_wgp:x} exceeds 30-WGP gfx1101 range"
        )
    if shared_wgp is not None and (shared_wgp & ~GFX1101_WGP_FULL_MASK):
        reasons.append(
            f"shared_wgp_mask: 0x{shared_wgp:x} exceeds 30-WGP gfx1101 range"
        )

    if excl_wgp is not None and shared_wgp is not None:
        overlap = excl_wgp & shared_wgp
        if overlap:
            reasons.append(
                f"exclusive/shared WGP overlap detected: overlap mask 0x{overlap:x}"
            )
        if wgp_mask is not None:
            union = excl_wgp | shared_wgp
            if union != wgp_mask:
                reasons.append(
                    f"exclusive_wgp_mask | shared_wgp_mask (0x{union:x}) must equal "
                    f"wgp_mask (0x{wgp_mask:x})"
                )
    elif wgp_mask is not None:
        if excl_wgp is not None and (excl_wgp & ~wgp_mask):
            reasons.append(
                f"exclusive_wgp_mask (0x{excl_wgp:x}) contains WGPs outside wgp_mask (0x{wgp_mask:x})"
            )
        if shared_wgp is not None and (shared_wgp & ~wgp_mask):
            reasons.append(
                f"shared_wgp_mask (0x{shared_wgp:x}) contains WGPs outside wgp_mask (0x{wgp_mask:x})"
            )

    # Optional explicit partitions list: [{name, mode: "exclusive"|"shared", wgp_mask, cu_mask?}]
    partitions = topo.get("partitions")
    if partitions is not None:
        if not isinstance(partitions, list):
            reasons.append("topology.partitions must be a list")
        else:
            seen_exclusive = 0
            seen_shared = 0
            for idx, part in enumerate(partitions):
                if not isinstance(part, dict):
                    reasons.append(f"topology.partitions[{idx}] must be an object")
                    continue
                pname = str(part.get("name", f"partition_{idx}"))
                mode = part.get("mode")
                if mode not in ("exclusive", "shared"):
                    reasons.append(
                        f"partition '{pname}': mode must be 'exclusive' or 'shared', got {mode!r}"
                    )
                    continue
                p_wgp = _parse_bitmask(part.get("wgp_mask"), f"partition '{pname}'.wgp_mask", reasons)
                if p_wgp is None:
                    reasons.append(f"partition '{pname}': missing wgp_mask")
                    continue
                if p_wgp & ~GFX1101_WGP_FULL_MASK:
                    reasons.append(f"partition '{pname}': wgp_mask 0x{p_wgp:x} exceeds 30-WGP range")
                if wgp_mask is not None and (p_wgp & ~wgp_mask):
                    reasons.append(
                        f"partition '{pname}': wgp_mask 0x{p_wgp:x} exceeds plan wgp_mask 0x{wgp_mask:x}"
                    )
                if "cu_mask" in part:
                    p_cu = _parse_bitmask(part.get("cu_mask"), f"partition '{pname}'.cu_mask", reasons)
                    if p_cu is not None and p_cu != wgp_mask_to_cu_mask(p_wgp & GFX1101_WGP_FULL_MASK):
                        reasons.append(
                            f"partition '{pname}': cu_mask 0x{p_cu:x} does not match paired wgp_mask 0x{p_wgp:x}"
                        )
                if mode == "exclusive":
                    if p_wgp & seen_exclusive:
                        reasons.append(
                            f"partition '{pname}': exclusive WGP overlap 0x{p_wgp & seen_exclusive:x}"
                        )
                    if p_wgp & seen_shared:
                        reasons.append(
                            f"partition '{pname}': exclusive WGP overlaps shared partition 0x{p_wgp & seen_shared:x}"
                        )
                    seen_exclusive |= p_wgp
                else:
                    if p_wgp & seen_exclusive:
                        reasons.append(
                            f"partition '{pname}': shared WGP overlaps exclusive partition 0x{p_wgp & seen_exclusive:x}"
                        )
                    seen_shared |= p_wgp

    summary = {
        "wgp_count": bin(wgp_mask).count("1") if wgp_mask is not None else 0,
        "cu_count": bin(cu_mask).count("1") if cu_mask is not None else 0,
    }
    return reasons, summary


def _check_kernarg_chaining(plan: Dict[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    reasons: List[str] = []
    ka = plan.get("kernarg")
    if ka is None:
        ka = {}
    if not isinstance(ka, dict):
        return ["kernarg: must be an object"], {"chaining_enabled": False}

    chaining = bool(ka.get("chaining_enabled", False))
    slot_stride = ka.get("slot_stride_bytes")
    args_bytes = ka.get("args_bytes")
    meta_bytes = ka.get("meta_bytes")
    args_plus_meta = ka.get("args_plus_meta_bytes")

    if args_plus_meta is None and (args_bytes is not None or meta_bytes is not None):
        if isinstance(args_bytes, int) and not isinstance(args_bytes, bool) and isinstance(
            meta_bytes, int
        ) and not isinstance(meta_bytes, bool):
            if args_bytes < 0 or meta_bytes < 0:
                reasons.append(
                    f"kernarg: args_bytes ({args_bytes}) and meta_bytes ({meta_bytes}) must be >= 0"
                )
            args_plus_meta = args_bytes + meta_bytes
        else:
            reasons.append("kernarg: args_bytes and meta_bytes must both be non-negative integers")

    if chaining:
        if not isinstance(slot_stride, int) or isinstance(slot_stride, bool):
            reasons.append(
                f"kernarg: slot_stride_bytes is required (>= {KERNARG_CHAIN_MIN_STRIDE_BYTES} B) "
                "when chaining_enabled is true"
            )
        elif slot_stride < KERNARG_CHAIN_MIN_STRIDE_BYTES:
            reasons.append(
                f"kernarg: slot_stride_bytes ({slot_stride} B) < minimum "
                f"{KERNARG_CHAIN_MIN_STRIDE_BYTES} B for chaining"
            )

        if not isinstance(args_plus_meta, int) or isinstance(args_plus_meta, bool):
            reasons.append(
                f"kernarg: args_bytes + meta_bytes (or args_plus_meta_bytes) is required "
                f"(<= {KERNARG_CHAIN_MAX_ARGS_META_BYTES} B) when chaining_enabled is true"
            )
        else:
            if args_plus_meta < 0:
                reasons.append(f"kernarg: args+meta ({args_plus_meta} B) must be >= 0")
            elif args_plus_meta > KERNARG_CHAIN_MAX_ARGS_META_BYTES:
                reasons.append(
                    f"kernarg: args+meta ({args_plus_meta} B) exceeds maximum "
                    f"{KERNARG_CHAIN_MAX_ARGS_META_BYTES} B when chaining is enabled"
                )
            if (
                isinstance(slot_stride, int)
                and not isinstance(slot_stride, bool)
                and args_plus_meta > slot_stride
            ):
                reasons.append(
                    f"kernarg: args+meta ({args_plus_meta} B) exceeds slot_stride_bytes ({slot_stride} B)"
                )
    else:
        if slot_stride is not None and (
            not isinstance(slot_stride, int) or isinstance(slot_stride, bool) or slot_stride < 0
        ):
            reasons.append(f"kernarg: slot_stride_bytes must be a non-negative integer, got {slot_stride!r}")
        if args_plus_meta is not None and (
            not isinstance(args_plus_meta, int) or isinstance(args_plus_meta, bool) or args_plus_meta < 0
        ):
            reasons.append(f"kernarg: args+meta must be a non-negative integer, got {args_plus_meta!r}")

    return reasons, {
        "chaining_enabled": chaining,
        "slot_stride_bytes": slot_stride,
        "args_plus_meta_bytes": args_plus_meta,
    }


def _check_lds_limits(plan: Dict[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    reasons: List[str] = []
    lds = plan.get("lds")
    if lds is None:
        lds = {}
    if not isinstance(lds, dict):
        return ["lds: must be an object"], {"cta_lds_bytes": None, "wgp_shared_lds_bytes": None}

    cta_lds = lds.get("cta_lds_bytes", lds.get("cta_total_bytes", 0))
    wgp_lds = lds.get("wgp_shared_lds_bytes", lds.get("shared_wgp_total_bytes", cta_lds))
    ctas_per_wgp = lds.get("ctas_per_wgp")

    if not isinstance(cta_lds, int) or isinstance(cta_lds, bool) or cta_lds < 0:
        reasons.append(f"lds: cta_lds_bytes must be a non-negative integer, got {cta_lds!r}")
    elif cta_lds > GFX1101_CTA_LDS_MAX_BYTES:
        reasons.append(
            f"lds: CTA LDS total ({cta_lds} B) exceeds gfx1101 64 KiB cap ({GFX1101_CTA_LDS_MAX_BYTES} B)"
        )

    if not isinstance(wgp_lds, int) or isinstance(wgp_lds, bool) or wgp_lds < 0:
        reasons.append(
            f"lds: wgp_shared_lds_bytes must be a non-negative integer, got {wgp_lds!r}"
        )
    elif wgp_lds > GFX1101_WGP_LDS_MAX_BYTES:
        reasons.append(
            f"lds: shared-WGP LDS total ({wgp_lds} B) exceeds gfx1101 128 KiB WGP cap "
            f"({GFX1101_WGP_LDS_MAX_BYTES} B)"
        )

    if ctas_per_wgp is not None:
        if not isinstance(ctas_per_wgp, int) or isinstance(ctas_per_wgp, bool) or ctas_per_wgp <= 0:
            reasons.append(f"lds: ctas_per_wgp must be a positive integer, got {ctas_per_wgp!r}")
        elif isinstance(cta_lds, int) and not isinstance(cta_lds, bool) and cta_lds >= 0:
            implied_wgp = cta_lds * ctas_per_wgp
            if implied_wgp > GFX1101_WGP_LDS_MAX_BYTES:
                reasons.append(
                    f"lds: cta_lds_bytes * ctas_per_wgp ({cta_lds} * {ctas_per_wgp} = {implied_wgp} B) "
                    f"exceeds gfx1101 128 KiB WGP cap ({GFX1101_WGP_LDS_MAX_BYTES} B)"
                )

    # Also check per-node LDS declarations if present
    nodes = plan.get("nodes")
    if isinstance(nodes, list):
        for idx, node in enumerate(nodes):
            if not isinstance(node, dict):
                continue
            node_lds = node.get("lds_bytes", node.get("cta_lds_bytes"))
            if node_lds is not None:
                if not isinstance(node_lds, int) or isinstance(node_lds, bool) or node_lds < 0:
                    reasons.append(f"node[{idx}]: lds_bytes must be a non-negative integer")
                elif node_lds > GFX1101_CTA_LDS_MAX_BYTES:
                    reasons.append(
                        f"node[{idx}]: lds_bytes ({node_lds} B) exceeds gfx1101 64 KiB CTA-LDS cap"
                    )

    return reasons, {
        "cta_lds_bytes": cta_lds,
        "wgp_shared_lds_bytes": wgp_lds,
    }


def _has_valid_loop_bound(node: Dict[str, Any]) -> bool:
    """Return True if a node carries a valid `loop_continue_flag` bound."""
    flag = node.get("loop_continue_flag")
    flag_ok = (isinstance(flag, bool) and flag is True) or (
        isinstance(flag, str) and len(flag.strip()) > 0
    )
    if not flag_ok:
        return False
    if "max_iterations" in node and node["max_iterations"] is not None:
        mi = node["max_iterations"]
        if not isinstance(mi, int) or isinstance(mi, bool) or mi <= 0:
            return False
    return True


def _check_pc_bounds_and_cfg(plan: Dict[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    reasons: List[str] = []
    nodes = plan.get("nodes")
    if not isinstance(nodes, list) or len(nodes) == 0:
        return ["nodes: execution plan must contain a non-empty list of nodes"], {"node_count": 0}

    n = len(nodes)
    entry_pc = plan.get("entry_pc", 0)
    if not isinstance(entry_pc, int) or isinstance(entry_pc, bool) or not (0 <= entry_pc < n):
        reasons.append(f"entry_pc: {entry_pc!r} is out of bounds for {n} nodes")
        return reasons, {"node_count": n}

    adj: Dict[int, List[int]] = {i: [] for i in range(n)}
    end_pcs: Set[int] = set()
    bounded_loop_nodes: Set[int] = set()

    for idx, node in enumerate(nodes):
        if not isinstance(node, dict):
            reasons.append(f"node[{idx}]: must be an object")
            continue

        if "pc" in node:
            if not isinstance(node["pc"], int) or isinstance(node["pc"], bool) or node["pc"] != idx:
                reasons.append(f"node[{idx}]: explicit pc ({node['pc']!r}) must match index {idx}")

        opcode = node.get("opcode")
        if not isinstance(opcode, str) or not opcode.strip():
            reasons.append(f"node[{idx}]: missing or invalid opcode")
            continue

        if _has_valid_loop_bound(node):
            bounded_loop_nodes.add(idx)

        if opcode in TERMINAL_OPCODES:
            end_pcs.add(idx)
            # Terminal nodes should not jump out of bounds if targets are specified
            for key in ("next_pc", "jump_target", "target_pc", "branch_target"):
                if key in node and node[key] is not None:
                    reasons.append(f"node[{idx}] ({opcode}): terminal node must not define {key}")
            continue

        targets: List[int] = []
        explicit_flow = False

        for key in ("jump_target", "target_pc", "branch_target"):
            if key in node and node[key] is not None:
                explicit_flow = True
                t = node[key]
                if not isinstance(t, int) or isinstance(t, bool) or not (0 <= t < n):
                    reasons.append(f"node[{idx}] ({opcode}): {key}={t!r} out of PC bounds [0, {n - 1}]")
                else:
                    targets.append(t)

        if "jump_targets" in node and node["jump_targets"] is not None:
            explicit_flow = True
            jt = node["jump_targets"]
            if not isinstance(jt, list):
                reasons.append(f"node[{idx}] ({opcode}): jump_targets must be a list")
            else:
                for t in jt:
                    if not isinstance(t, int) or isinstance(t, bool) or not (0 <= t < n):
                        reasons.append(
                            f"node[{idx}] ({opcode}): jump_targets entry {t!r} out of PC bounds [0, {n - 1}]"
                        )
                    else:
                        targets.append(t)

        if "next_pc" in node:
            explicit_flow = True
            np_val = node["next_pc"]
            if np_val is not None:
                if not isinstance(np_val, int) or isinstance(np_val, bool) or not (0 <= np_val < n):
                    reasons.append(
                        f"node[{idx}] ({opcode}): next_pc={np_val!r} out of PC bounds [0, {n - 1}]"
                    )
                else:
                    targets.append(np_val)
        elif opcode not in UNCONDITIONAL_JUMP_OPCODES:
            # Default sequential fallthrough
            if idx + 1 < n:
                targets.append(idx + 1)
            elif not explicit_flow:
                reasons.append(
                    f"node[{idx}] ({opcode}): falls off end of plan (pc={idx + 1} >= {n}) without kNodeEnd"
                )

        # Deduplicate while preserving order
        seen_t: Set[int] = set()
        for t in targets:
            if t not in seen_t:
                adj[idx].append(t)
                seen_t.add(t)

    # 1. Reachability from entry_pc
    reachable: Set[int] = set()
    q: deque[int] = deque([entry_pc])
    reachable.add(entry_pc)
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in reachable:
                reachable.add(v)
                q.append(v)

    reachable_ends = reachable & end_pcs
    if not reachable_ends:
        reasons.append("cfg: kNodeEnd is not reachable from entry_pc")

    # 2. Reverse reachability from kNodeEnd (ensure no inescapable infinite trap loop)
    rev_adj: Dict[int, List[int]] = {i: [] for i in range(n)}
    for u in reachable:
        for v in adj[u]:
            if v in reachable:
                rev_adj[v].append(u)

    can_reach_end: Set[int] = set(reachable_ends)
    rq: deque[int] = deque(reachable_ends)
    while rq:
        u = rq.popleft()
        for p in rev_adj[u]:
            if p not in can_reach_end:
                can_reach_end.add(p)
                rq.append(p)

    trapped_nodes = sorted(reachable - can_reach_end)
    if trapped_nodes and reachable_ends:
        reasons.append(
            f"cfg: reachable node(s) {trapped_nodes} cannot reach kNodeEnd (inescapable loop or dead-end)"
        )

    # 3. Unbounded cycle detection:
    # Remove edges originating from nodes with a valid `loop_continue_flag` bound.
    # Any remaining cycle in the reachable subgraph is an unbounded infinite loop.
    unbounded_adj: Dict[int, List[int]] = {
        u: ([] if u in bounded_loop_nodes else [v for v in adj[u] if v in reachable])
        for u in reachable
    }
    color: Dict[int, int] = {u: 0 for u in reachable}  # 0=unvisited, 1=visiting, 2=done
    cycle_nodes: Set[int] = set()

    def _dfs_cycle(u: int, stack: List[int]) -> None:
        color[u] = 1
        stack.append(u)
        for v in unbounded_adj[u]:
            if color[v] == 1:
                idx_in_stack = stack.index(v)
                cycle_nodes.update(stack[idx_in_stack:])
            elif color[v] == 0:
                _dfs_cycle(v, stack)
        stack.pop()
        color[u] = 2

    for u in sorted(reachable):
        if color[u] == 0:
            _dfs_cycle(u, [])

    if cycle_nodes:
        reasons.append(
            f"cfg: unbounded loop detected across PCs {sorted(cycle_nodes)} "
            "without a valid loop_continue_flag bound"
        )

    return reasons, {
        "node_count": n,
        "reachable_node_count": len(reachable),
        "knode_end_reachable": bool(reachable_ends),
    }


def _is_track_b_node(node: Dict[str, Any]) -> bool:
    opcode = str(node.get("opcode", ""))
    if opcode in TRACK_B_OPCODES:
        return True
    if opcode.startswith("kNodeTrackB") or opcode.lower().startswith("track_b:"):
        return True
    node_track = node.get("track")
    if isinstance(node_track, str) and node_track.strip().upper() == "B":
        return True
    return False


def _check_track_isolation(plan: Dict[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    reasons: List[str] = []
    track_raw = plan.get("track")
    if not isinstance(track_raw, str) or track_raw.strip().upper() not in ("A", "B"):
        reasons.append(f"track: must be 'A' or 'B', got {track_raw!r}")
        return reasons, {"track": track_raw}

    track = track_raw.strip().upper()
    nodes = plan.get("nodes")
    if track == "A" and isinstance(nodes, list):
        for idx, node in enumerate(nodes):
            if not isinstance(node, dict):
                continue
            if _is_track_b_node(node):
                reasons.append(
                    f"track_isolation: node[{idx}] uses Track B opcode/tag "
                    f"'{node.get('opcode')}' which is forbidden when track == 'A'"
                )

    return reasons, {"track": track}


def verify_execution_plan(plan: Dict[str, Any]) -> Dict[str, Any]:
    """Validate a JSON execution plan and return a deterministic `r24.gpu_mcu.cert.v1` dict."""
    if not isinstance(plan, dict):
        raise TypeError("Execution plan must be a JSON object (dict)")

    digest = canonical_plan_digest(plan)

    wgp_reasons, wgp_summary = _check_wgp_cu_masks(plan)
    ka_reasons, ka_summary = _check_kernarg_chaining(plan)
    lds_reasons, lds_summary = _check_lds_limits(plan)
    pc_reasons, pc_summary = _check_pc_bounds_and_cfg(plan)
    track_reasons, track_summary = _check_track_isolation(plan)

    checks = {
        "wgp_cu_masks": {
            "passed": len(wgp_reasons) == 0,
            "reasons": wgp_reasons,
        },
        "kernarg_chaining": {
            "passed": len(ka_reasons) == 0,
            "reasons": ka_reasons,
        },
        "lds_limits": {
            "passed": len(lds_reasons) == 0,
            "reasons": lds_reasons,
        },
        "pc_bounds": {
            "passed": len(pc_reasons) == 0,
            "reasons": pc_reasons,
        },
        "track_isolation": {
            "passed": len(track_reasons) == 0,
            "reasons": track_reasons,
        },
    }

    all_reasons = wgp_reasons + ka_reasons + lds_reasons + pc_reasons + track_reasons
    passed = len(all_reasons) == 0

    certificate: Dict[str, Any] = {
        "schema": CERT_SCHEMA_VERSION,
        "target": TARGET_ARCH,
        "plan_id": str(plan.get("plan_id", "")),
        "plan_sha256": digest,
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "summary": {
            "track": track_summary["track"],
            "wgp_count": wgp_summary["wgp_count"],
            "cu_count": wgp_summary["cu_count"],
            "chaining_enabled": ka_summary["chaining_enabled"],
            "cta_lds_bytes": lds_summary["cta_lds_bytes"],
            "wgp_shared_lds_bytes": lds_summary["wgp_shared_lds_bytes"],
            "node_count": pc_summary["node_count"],
        },
        "checks": checks,
        "reasons": all_reasons,
    }
    return certificate


def serialize_certificate(cert: Dict[str, Any]) -> str:
    """Serialize certificate deterministically with sorted keys and 2-space indent."""
    return json.dumps(cert, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="r24_gfx1101_spill_and_cert_check.py",
        description="R24 gfx1101 GPU-MCU spill=0 ELF/HSACO note checker & safety certificate verifier.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Subcommand 1: check-notes
    p_notes = sub.add_parser(
        "check-notes",
        help="Verify spill=0, private_segment=0, dynamic_stack=false, LDS<=64KiB, Wave32 on HSACO/notes.",
    )
    src = p_notes.add_mutually_exclusive_group(required=True)
    src.add_argument("--hsaco", help="Path to .hsaco or .hip.o binary to inspect via llvm-readelf --notes.")
    src.add_argument("--notes-file", help="Path to raw llvm-readelf --notes or YAML metadata file ('-' for stdin).")
    p_notes.add_argument("--llvm-readelf", default=None, help="Explicit path to llvm-readelf binary.")
    p_notes.add_argument(
        "--require-gfx1101-target",
        action="store_true",
        help="Fail if amdhsa.target is absent or does not contain gfx1101.",
    )
    p_notes.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report.")

    # Subcommand 2: verify-plan
    p_plan = sub.add_parser(
        "verify-plan",
        help="Verify a GPU-MCU JSON execution plan and emit an r24.gpu_mcu.cert.v1 certificate.",
    )
    p_plan.add_argument("--plan", required=True, help="Path to JSON execution plan ('-' for stdin).")
    p_plan.add_argument("--out", default=None, help="Optional output path for the JSON certificate.")
    p_plan.add_argument("--quiet", action="store_true", help="Suppress stdout output (useful with --out).")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "check-notes":
        try:
            if args.hsaco:
                report = inspect_hsaco_file(
                    args.hsaco,
                    llvm_readelf_path=args.llvm_readelf,
                    require_gfx1101_target=args.require_gfx1101_target,
                )
            else:
                if args.notes_file == "-":
                    raw_text = sys.stdin.read()
                else:
                    raw_text = Path(args.notes_file).read_text(encoding="utf-8")
                report = check_amdhsa_notes_text(
                    raw_text,
                    require_gfx1101_target=args.require_gfx1101_target,
                )
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

        if args.as_json:
            print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        else:
            status = "PASS" if report.passed else "FAIL"
            print(f"[{status}] gfx1101 spill=0 & metadata check ({len(report.kernels)} kernel(s))")
            for reason in report.reasons:
                print(f"  - {reason}")
        return 0 if report.passed else 1

    if args.command == "verify-plan":
        try:
            if args.plan == "-":
                plan_data = json.load(sys.stdin)
            else:
                plan_data = json.loads(Path(args.plan).read_text(encoding="utf-8"))
            cert = verify_execution_plan(plan_data)
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

        rendered = serialize_certificate(cert)
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(rendered, encoding="utf-8")
        if not args.quiet:
            sys.stdout.write(rendered)
        return 0 if cert["passed"] else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
