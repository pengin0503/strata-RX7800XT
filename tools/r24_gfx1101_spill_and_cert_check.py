#!/usr/bin/env python3
"""R24 GPU-MCU CI/Build Gates for AMD Radeon RX 7800 XT (gfx1101, RDNA3).

Implements two verification gates:
  1. `check-notes`: parses `llvm-readelf --notes` / AMDGPU HSA YAML (`amdhsa.kernels`)
     and enforces spill=0, private_segment=0, dynamic_stack=false, LDS<=64KiB, Wave32.
  2. `verify-plan`: validates a JSON execution plan against gfx1101 WGP/CU masks,
     kernarg chaining, LDS limits, PC/CFG bounds, and Track A/B isolation, emitting
     a deterministic `r24.gpu_mcu.cert.v1` JSON certificate.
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

TARGET_ARCH = "gfx1101"
GFX1101_WGP_COUNT = 30
GFX1101_CU_COUNT = 60
GFX1101_WGP_FULL_MASK = (1 << GFX1101_WGP_COUNT) - 1
GFX1101_CU_FULL_MASK = (1 << GFX1101_CU_COUNT) - 1
GFX1101_CTA_LDS_MAX_BYTES = 65536
GFX1101_WGP_LDS_MAX_BYTES = 131072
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

TRACK_B_OPCODES: Set[str] = {
    "kNodeHostCallback", "kNodeDynamicAlloc", "kNodeExternalRpc", "kNodeTrackBExec",
    "kNodeAsyncHostSync", "kNodeDynamicDispatch", "kNodeSpeculativeBranch", "kNodeHostFence",
}
TERMINAL_OPCODES: Set[str] = {"kNodeEnd"}
UNCONDITIONAL_JUMP_OPCODES: Set[str] = {"kNodeJump", "kNodeGoto"}


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


@dataclasses.dataclass(frozen=True)
class KernelMetadata:
    name: str
    symbol: Optional[str]
    fields: Dict[str, Any]


@dataclasses.dataclass(frozen=True)
class KernelCheckResult:
    name: str
    symbol: Optional[str]
    passed: bool
    reasons: List[str]
    metrics: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name, "symbol": self.symbol, "passed": self.passed,
            "reasons": list(self.reasons), "metrics": dict(self.metrics),
        }


@dataclasses.dataclass(frozen=True)
class NotesCheckReport:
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
    val = raw.strip()
    if val and val[0] not in ("'", '"'):
        comment_idx = val.find(" #")
        if comment_idx != -1:
            val = val[:comment_idx].strip()
    if not val or val in ("~", "null", "Null", "NULL"):
        return None
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        return val[1:-1]
    low = val.lower()
    if low in ("true", "false"):
        return low == "true"
    if re.fullmatch(r"[+-]?0[xX][0-9a-fA-F]+", val):
        return int(val, 16)
    if re.fullmatch(r"[+-]?[0-9]+", val):
        return int(val, 10)
    return val


def _split_key_value(segment: str) -> Optional[Tuple[str, str]]:
    in_single = in_double = False
    for idx, ch in enumerate(segment):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ":" and not in_single and not in_double:
            if idx + 1 == len(segment) or segment[idx + 1] in (" ", "\t"):
                return segment[:idx].strip().strip("'\""), segment[idx + 1 :].strip()
    return None


def _build_kernel_metadata(fields: Dict[str, Any], index: int) -> KernelMetadata:
    name = str(fields.get(".name") or fields.get(".symbol") or f"<unnamed_kernel_{index}>")
    sym = fields.get(".symbol")
    return KernelMetadata(name=name, symbol=str(sym) if sym is not None else None, fields=dict(fields))


def parse_amdhsa_notes(text: str) -> Tuple[Optional[str], List[KernelMetadata]]:
    """Parse `amdhsa.target` and `amdhsa.kernels` entries from `llvm-readelf --notes` or raw YAML."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    detected_target: Optional[str] = None
    kernels: List[KernelMetadata] = []
    i, n = 0, len(lines)

    while i < n:
        raw_line = lines[i]
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue

        indent = len(raw_line) - len(raw_line.lstrip(" "))
        if stripped.startswith("amdhsa.target:"):
            kv = _split_key_value(stripped)
            if kv and kv[1]:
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
                if st in ("...", "---") or cur_indent < base_indent or (
                    cur_indent == base_indent and not st.startswith("- ")
                ):
                    break

                is_dash = st.startswith("- ") or st == "-"
                if item_indent is None:
                    if not is_dash:
                        break
                    item_indent = cur_indent

                if cur_indent == item_indent and is_dash:
                    if current_fields is not None:
                        kernels.append(_build_kernel_metadata(current_fields, len(kernels)))
                    current_fields, nested_block_indent = {}, None
                    after_dash = st[2:].strip() if st.startswith("- ") else ""
                    kv = _split_key_value(after_dash) if after_dash else None
                    if kv:
                        if kv[1] == "":
                            nested_block_indent = item_indent + 2
                        else:
                            current_fields[kv[0]] = _parse_yaml_scalar(kv[1])
                    i += 1
                    continue

                if nested_block_indent is not None:
                    if cur_indent > nested_block_indent:
                        i += 1
                        continue
                    nested_block_indent = None

                if current_fields is not None and cur_indent > item_indent:
                    kv = _split_key_value(st)
                    if kv:
                        if kv[1] == "":
                            nested_block_indent = cur_indent
                        else:
                            current_fields[kv[0]] = _parse_yaml_scalar(kv[1])
                i += 1

            if current_fields is not None:
                kernels.append(_build_kernel_metadata(current_fields, len(kernels)))
            continue
        i += 1

    return detected_target, kernels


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

    if (require_gfx1101_target and (not detected_target or TARGET_ARCH not in detected_target)) or (
        detected_target is not None and TARGET_ARCH not in detected_target
    ):
        top_reasons.append(f"amdhsa.target mismatch: expected '{TARGET_ARCH}', got {detected_target!r}")
    if not kernels:
        top_reasons.append("no amdhsa.kernels entries found in notes metadata")

    for k in kernels:
        k_reasons: List[str] = []
        f = k.fields
        for req in REQUIRED_KERNEL_FIELDS:
            if f.get(req) is None:
                k_reasons.append(f"{k.name}: missing required metadata field {req}")

        for zero_field in (".vgpr_spill_count", ".sgpr_spill_count", ".private_segment_fixed_size"):
            val = f.get(zero_field)
            if val is not None and (not _is_int(val) or val != 0):
                k_reasons.append(f"{k.name}: {zero_field} must be 0, got {val!r}")

        dyn_stack = f.get(".uses_dynamic_stack")
        if dyn_stack is not None and (not isinstance(dyn_stack, bool) or dyn_stack is not False):
            k_reasons.append(f"{k.name}: .uses_dynamic_stack must be false, got {dyn_stack!r}")

        lds_size = f.get(".group_segment_fixed_size")
        if lds_size is not None and (not _is_int(lds_size) or not (0 <= lds_size <= max_cta_lds_bytes)):
            k_reasons.append(
                f"{k.name}: .group_segment_fixed_size ({lds_size!r}) exceeds "
                f"gfx1101 CTA-LDS cap ({max_cta_lds_bytes} B)"
            )

        wave_size = f.get(".wavefront_size")
        if wave_size is not None and (not _is_int(wave_size) or wave_size != required_wavefront_size):
            k_reasons.append(
                f"{k.name}: .wavefront_size must be {required_wavefront_size} (Wave32), got {wave_size!r}"
            )

        metrics = {field: f.get(field) for field in REQUIRED_KERNEL_FIELDS}
        for opt in (".vgpr_count", ".sgpr_count", ".kernarg_segment_size"):
            if opt in f:
                metrics[opt] = f[opt]

        kernel_results.append(KernelCheckResult(k.name, k.symbol, not k_reasons, k_reasons, metrics))
        top_reasons.extend(k_reasons)

    return NotesCheckReport(detected_target, not top_reasons and bool(kernel_results), kernel_results, top_reasons)


def find_llvm_readelf(explicit_path: Optional[str] = None) -> Optional[str]:
    """Locate `llvm-readelf` on Linux/ROCm hosts."""
    if explicit_path:
        p = Path(explicit_path)
        return str(p) if (p.is_file() and os.access(p, os.X_OK)) else shutil.which(explicit_path)

    rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")
    for cand in (
        os.path.join(rocm_path, "llvm", "bin", "llvm-readelf"),
        "/opt/rocm/llvm/bin/llvm-readelf",
        "/opt/rocm-10.2/llvm/bin/llvm-readelf",
    ):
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
        raise FileNotFoundError("llvm-readelf not found in ROCM_PATH/llvm/bin, /opt/rocm/llvm/bin, or PATH")
    proc = subprocess.run([tool, "--notes", str(path)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{tool} --notes {path} failed (rc={proc.returncode}): {proc.stderr.strip()}")
    return check_amdhsa_notes_text(proc.stdout, require_gfx1101_target=require_gfx1101_target)


def _parse_bitmask(value: Any, field_name: str, errors: List[str]) -> Optional[int]:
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
        try:
            parsed = int(value.strip(), 0)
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
            reasons.append(f"wgp_mask: 0x{wgp_mask:x} exceeds 30-WGP gfx1101 range (max 0x{GFX1101_WGP_FULL_MASK:x})")

    if cu_mask is None:
        reasons.append("cu_mask: required 60-bit CU mask is missing")
    else:
        if cu_mask == 0:
            reasons.append("cu_mask: must enable at least 2 paired CUs")
        if cu_mask & ~GFX1101_CU_FULL_MASK:
            reasons.append(f"cu_mask: 0x{cu_mask:x} exceeds 60-CU gfx1101 range (max 0x{GFX1101_CU_FULL_MASK:x})")

    if wgp_mask is not None and cu_mask is not None:
        expected_cu = wgp_mask_to_cu_mask(wgp_mask & GFX1101_WGP_FULL_MASK)
        if cu_mask != expected_cu:
            bad_wgps = [
                w for w in range(GFX1101_WGP_COUNT)
                if (((wgp_mask >> w) & 1) and ((cu_mask >> (2 * w)) & 0b11) != 0b11)
                or (not ((wgp_mask >> w) & 1) and ((cu_mask >> (2 * w)) & 0b11) != 0b00)
            ]
            reasons.append(
                f"wgp/cu pairing mismatch: expected cu_mask=0x{expected_cu:x} for "
                f"wgp_mask=0x{wgp_mask:x}, got 0x{cu_mask:x} (mismatched WGPs: {bad_wgps[:8]})"
            )

    for label, mask in (("exclusive_wgp_mask", excl_wgp), ("shared_wgp_mask", shared_wgp)):
        if mask is not None and (mask & ~GFX1101_WGP_FULL_MASK):
            reasons.append(f"{label}: 0x{mask:x} exceeds 30-WGP gfx1101 range")

    if excl_wgp is not None and shared_wgp is not None:
        if excl_wgp & shared_wgp:
            reasons.append(f"exclusive/shared WGP overlap detected: overlap mask 0x{excl_wgp & shared_wgp:x}")
        if wgp_mask is not None and (excl_wgp | shared_wgp) != wgp_mask:
            reasons.append(
                f"exclusive_wgp_mask | shared_wgp_mask (0x{excl_wgp | shared_wgp:x}) must equal "
                f"wgp_mask (0x{wgp_mask:x})"
            )
    elif wgp_mask is not None:
        for label, mask in (("exclusive_wgp_mask", excl_wgp), ("shared_wgp_mask", shared_wgp)):
            if mask is not None and (mask & ~wgp_mask):
                reasons.append(f"{label} (0x{mask:x}) contains WGPs outside wgp_mask (0x{wgp_mask:x})")

    partitions = topo.get("partitions")
    if partitions is not None:
        if not isinstance(partitions, list):
            reasons.append("topology.partitions must be a list")
        else:
            seen_exclusive = seen_shared = 0
            for idx, part in enumerate(partitions):
                if not isinstance(part, dict):
                    reasons.append(f"topology.partitions[{idx}] must be an object")
                    continue
                pname = str(part.get("name", f"partition_{idx}"))
                mode = part.get("mode")
                if mode not in ("exclusive", "shared"):
                    reasons.append(f"partition '{pname}': mode must be 'exclusive' or 'shared', got {mode!r}")
                    continue
                p_wgp = _parse_bitmask(part.get("wgp_mask"), f"partition '{pname}'.wgp_mask", reasons)
                if p_wgp is None:
                    reasons.append(f"partition '{pname}': missing wgp_mask")
                    continue
                if p_wgp & ~GFX1101_WGP_FULL_MASK:
                    reasons.append(f"partition '{pname}': wgp_mask 0x{p_wgp:x} exceeds 30-WGP range")
                if wgp_mask is not None and (p_wgp & ~wgp_mask):
                    reasons.append(f"partition '{pname}': wgp_mask 0x{p_wgp:x} exceeds plan wgp_mask 0x{wgp_mask:x}")
                if "cu_mask" in part:
                    p_cu = _parse_bitmask(part.get("cu_mask"), f"partition '{pname}'.cu_mask", reasons)
                    if p_cu is not None and p_cu != wgp_mask_to_cu_mask(p_wgp & GFX1101_WGP_FULL_MASK):
                        reasons.append(
                            f"partition '{pname}': cu_mask 0x{p_cu:x} does not match paired wgp_mask 0x{p_wgp:x}"
                        )
                if mode == "exclusive":
                    if p_wgp & seen_exclusive:
                        reasons.append(f"partition '{pname}': exclusive WGP overlap 0x{p_wgp & seen_exclusive:x}")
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

    return reasons, {
        "wgp_count": bin(wgp_mask).count("1") if wgp_mask is not None else 0,
        "cu_count": bin(cu_mask).count("1") if cu_mask is not None else 0,
    }


def _check_kernarg_chaining(plan: Dict[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    reasons: List[str] = []
    ka = plan.get("kernarg")
    if ka is None:
        ka = {}
    if not isinstance(ka, dict):
        return ["kernarg: must be an object"], {"chaining_enabled": False}

    chaining = bool(ka.get("chaining_enabled", False))
    slot_stride = ka.get("slot_stride_bytes")
    args_bytes, meta_bytes = ka.get("args_bytes"), ka.get("meta_bytes")
    args_plus_meta = ka.get("args_plus_meta_bytes")

    if args_plus_meta is None and (args_bytes is not None or meta_bytes is not None):
        if _is_int(args_bytes) and _is_int(meta_bytes):
            if args_bytes < 0 or meta_bytes < 0:
                reasons.append(f"kernarg: args_bytes ({args_bytes}) and meta_bytes ({meta_bytes}) must be >= 0")
            args_plus_meta = args_bytes + meta_bytes
        else:
            reasons.append("kernarg: args_bytes and meta_bytes must both be non-negative integers")

    if chaining:
        if not _is_int(slot_stride):
            reasons.append(
                f"kernarg: slot_stride_bytes is required (>= {KERNARG_CHAIN_MIN_STRIDE_BYTES} B) "
                "when chaining_enabled is true"
            )
        elif slot_stride < KERNARG_CHAIN_MIN_STRIDE_BYTES:
            reasons.append(
                f"kernarg: slot_stride_bytes ({slot_stride} B) < minimum "
                f"{KERNARG_CHAIN_MIN_STRIDE_BYTES} B for chaining"
            )
        if not _is_int(args_plus_meta):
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
            if _is_int(slot_stride) and args_plus_meta > slot_stride:
                reasons.append(f"kernarg: args+meta ({args_plus_meta} B) exceeds slot_stride_bytes ({slot_stride} B)")
    else:
        for label, val in (("slot_stride_bytes", slot_stride), ("args+meta", args_plus_meta)):
            if val is not None and (not _is_int(val) or val < 0):
                reasons.append(f"kernarg: {label} must be a non-negative integer, got {val!r}")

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

    if not _is_int(cta_lds) or cta_lds < 0:
        reasons.append(f"lds: cta_lds_bytes must be a non-negative integer, got {cta_lds!r}")
    elif cta_lds > GFX1101_CTA_LDS_MAX_BYTES:
        reasons.append(f"lds: CTA LDS total ({cta_lds} B) exceeds gfx1101 64 KiB cap ({GFX1101_CTA_LDS_MAX_BYTES} B)")

    if not _is_int(wgp_lds) or wgp_lds < 0:
        reasons.append(f"lds: wgp_shared_lds_bytes must be a non-negative integer, got {wgp_lds!r}")
    elif wgp_lds > GFX1101_WGP_LDS_MAX_BYTES:
        reasons.append(
            f"lds: shared-WGP LDS total ({wgp_lds} B) exceeds gfx1101 128 KiB WGP cap ({GFX1101_WGP_LDS_MAX_BYTES} B)"
        )

    if ctas_per_wgp is not None:
        if not _is_int(ctas_per_wgp) or ctas_per_wgp <= 0:
            reasons.append(f"lds: ctas_per_wgp must be a positive integer, got {ctas_per_wgp!r}")
        elif _is_int(cta_lds) and cta_lds >= 0 and cta_lds * ctas_per_wgp > GFX1101_WGP_LDS_MAX_BYTES:
            implied = cta_lds * ctas_per_wgp
            reasons.append(
                f"lds: cta_lds_bytes * ctas_per_wgp ({cta_lds} * {ctas_per_wgp} = {implied} B) "
                f"exceeds gfx1101 128 KiB WGP cap ({GFX1101_WGP_LDS_MAX_BYTES} B)"
            )

    nodes = plan.get("nodes")
    if isinstance(nodes, list):
        for idx, node in enumerate(nodes):
            if not isinstance(node, dict):
                continue
            node_lds = node.get("lds_bytes", node.get("cta_lds_bytes"))
            if node_lds is not None:
                if not _is_int(node_lds) or node_lds < 0:
                    reasons.append(f"node[{idx}]: lds_bytes must be a non-negative integer")
                elif node_lds > GFX1101_CTA_LDS_MAX_BYTES:
                    reasons.append(f"node[{idx}]: lds_bytes ({node_lds} B) exceeds gfx1101 64 KiB CTA-LDS cap")

    return reasons, {"cta_lds_bytes": cta_lds, "wgp_shared_lds_bytes": wgp_lds}


def _has_valid_loop_bound(node: Dict[str, Any]) -> bool:
    flag = node.get("loop_continue_flag")
    if not ((isinstance(flag, bool) and flag is True) or (isinstance(flag, str) and bool(flag.strip()))):
        return False
    mi = node.get("max_iterations")
    return mi is None or (_is_int(mi) and mi > 0)


def _bfs(starts: Iterable[int], graph: Dict[int, List[int]]) -> Set[int]:
    visited: Set[int] = set(starts)
    q: deque[int] = deque(starts)
    while q:
        u = q.popleft()
        for v in graph[u]:
            if v not in visited:
                visited.add(v)
                q.append(v)
    return visited


def _check_pc_bounds_and_cfg(plan: Dict[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    reasons: List[str] = []
    nodes = plan.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        return ["nodes: execution plan must contain a non-empty list of nodes"], {"node_count": 0}

    n = len(nodes)
    entry_pc = plan.get("entry_pc", 0)
    if not _is_int(entry_pc) or not (0 <= entry_pc < n):
        return [f"entry_pc: {entry_pc!r} is out of bounds for {n} nodes"], {"node_count": n}

    adj: Dict[int, List[int]] = {i: [] for i in range(n)}
    end_pcs: Set[int] = set()
    bounded_loop_nodes: Set[int] = set()

    for idx, node in enumerate(nodes):
        if not isinstance(node, dict):
            reasons.append(f"node[{idx}]: must be an object")
            continue
        if "pc" in node and (not _is_int(node["pc"]) or node["pc"] != idx):
            reasons.append(f"node[{idx}]: explicit pc ({node['pc']!r}) must match index {idx}")

        opcode = node.get("opcode")
        if not isinstance(opcode, str) or not opcode.strip():
            reasons.append(f"node[{idx}]: missing or invalid opcode")
            continue
        if _has_valid_loop_bound(node):
            bounded_loop_nodes.add(idx)

        if opcode in TERMINAL_OPCODES:
            end_pcs.add(idx)
            for key in ("next_pc", "jump_target", "target_pc", "branch_target"):
                if node.get(key) is not None:
                    reasons.append(f"node[{idx}] ({opcode}): terminal node must not define {key}")
            continue

        targets: List[int] = []
        explicit_flow = False

        def _add_target(t: Any, label: str) -> None:
            if not _is_int(t) or not (0 <= t < n):
                reasons.append(f"node[{idx}] ({opcode}): {label} out of PC bounds [0, {n - 1}]")
            else:
                targets.append(t)

        for key in ("jump_target", "target_pc", "branch_target"):
            if node.get(key) is not None:
                explicit_flow = True
                _add_target(node[key], f"{key}={node[key]!r}")

        if node.get("jump_targets") is not None:
            explicit_flow = True
            jt = node["jump_targets"]
            if not isinstance(jt, list):
                reasons.append(f"node[{idx}] ({opcode}): jump_targets must be a list")
            else:
                for t in jt:
                    _add_target(t, f"jump_targets entry {t!r}")

        if "next_pc" in node:
            explicit_flow = True
            if node["next_pc"] is not None:
                _add_target(node["next_pc"], f"next_pc={node['next_pc']!r}")
        elif opcode not in UNCONDITIONAL_JUMP_OPCODES:
            if idx + 1 < n:
                targets.append(idx + 1)
            elif not explicit_flow:
                reasons.append(
                    f"node[{idx}] ({opcode}): falls off end of plan (pc={idx + 1} >= {n}) without kNodeEnd"
                )

        adj[idx] = list(dict.fromkeys(targets))

    reachable = _bfs([entry_pc], adj)
    reachable_ends = reachable & end_pcs
    if not reachable_ends:
        reasons.append("cfg: kNodeEnd is not reachable from entry_pc")

    rev_adj: Dict[int, List[int]] = {i: [] for i in range(n)}
    for u in reachable:
        for v in adj[u]:
            if v in reachable:
                rev_adj[v].append(u)
    trapped_nodes = sorted(reachable - _bfs(reachable_ends, rev_adj))
    if trapped_nodes and reachable_ends:
        reasons.append(
            f"cfg: reachable node(s) {trapped_nodes} cannot reach kNodeEnd (inescapable loop or dead-end)"
        )

    unbounded_adj = {
        u: ([] if u in bounded_loop_nodes else [v for v in adj[u] if v in reachable])
        for u in reachable
    }
    color = {u: 0 for u in reachable}
    cycle_nodes: Set[int] = set()

    def _dfs_cycle(u: int, stack: List[int]) -> None:
        color[u] = 1
        stack.append(u)
        for v in unbounded_adj[u]:
            if color[v] == 1:
                cycle_nodes.update(stack[stack.index(v) :])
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
    node_track = node.get("track")
    return (
        opcode in TRACK_B_OPCODES
        or opcode.startswith("kNodeTrackB")
        or opcode.lower().startswith("track_b:")
        or (isinstance(node_track, str) and node_track.strip().upper() == "B")
    )


def _check_track_isolation(plan: Dict[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    reasons: List[str] = []
    track_raw = plan.get("track")
    if not isinstance(track_raw, str) or track_raw.strip().upper() not in ("A", "B"):
        return [f"track: must be 'A' or 'B', got {track_raw!r}"], {"track": track_raw}

    track = track_raw.strip().upper()
    nodes = plan.get("nodes")
    if track == "A" and isinstance(nodes, list):
        for idx, node in enumerate(nodes):
            if isinstance(node, dict) and _is_track_b_node(node):
                reasons.append(
                    f"track_isolation: node[{idx}] uses Track B opcode/tag "
                    f"'{node.get('opcode')}' which is forbidden when track == 'A'"
                )
    return reasons, {"track": track}


def verify_execution_plan(plan: Dict[str, Any]) -> Dict[str, Any]:
    """Validate a JSON execution plan and return a deterministic `r24.gpu_mcu.cert.v1` dict."""
    if not isinstance(plan, dict):
        raise TypeError("Execution plan must be a JSON object (dict)")

    results = [
        ("wgp_cu_masks", _check_wgp_cu_masks(plan)),
        ("kernarg_chaining", _check_kernarg_chaining(plan)),
        ("lds_limits", _check_lds_limits(plan)),
        ("pc_bounds", _check_pc_bounds_and_cfg(plan)),
        ("track_isolation", _check_track_isolation(plan)),
    ]
    checks = {name: {"passed": not rs, "reasons": rs} for name, (rs, _) in results}
    summaries = {name: summ for name, (_, summ) in results}
    all_reasons = [r for _, (rs, _) in results for r in rs]
    passed = not all_reasons

    return {
        "schema": CERT_SCHEMA_VERSION,
        "target": TARGET_ARCH,
        "plan_id": str(plan.get("plan_id", "")),
        "plan_sha256": canonical_plan_digest(plan),
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "summary": {
            "track": summaries["track_isolation"]["track"],
            "wgp_count": summaries["wgp_cu_masks"]["wgp_count"],
            "cu_count": summaries["wgp_cu_masks"]["cu_count"],
            "chaining_enabled": summaries["kernarg_chaining"]["chaining_enabled"],
            "cta_lds_bytes": summaries["lds_limits"]["cta_lds_bytes"],
            "wgp_shared_lds_bytes": summaries["lds_limits"]["wgp_shared_lds_bytes"],
            "node_count": summaries["pc_bounds"]["node_count"],
        },
        "checks": checks,
        "reasons": all_reasons,
    }


def serialize_certificate(cert: Dict[str, Any]) -> str:
    """Serialize certificate deterministically with sorted keys and 2-space indent."""
    return json.dumps(cert, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="r24_gfx1101_spill_and_cert_check.py",
        description="R24 gfx1101 GPU-MCU spill=0 ELF/HSACO note checker & safety certificate verifier.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_notes = sub.add_parser(
        "check-notes",
        help="Verify spill=0, private_segment=0, dynamic_stack=false, LDS<=64KiB, Wave32 on HSACO/notes.",
    )
    src = p_notes.add_mutually_exclusive_group(required=True)
    src.add_argument("--hsaco", help="Path to .hsaco or .hip.o binary to inspect via llvm-readelf --notes.")
    src.add_argument("--notes-file", help="Path to raw llvm-readelf --notes or YAML metadata file ('-' for stdin).")
    p_notes.add_argument("--llvm-readelf", default=None, help="Explicit path to llvm-readelf binary.")
    p_notes.add_argument("--require-gfx1101-target", action="store_true",
                         help="Fail if amdhsa.target is absent or does not contain gfx1101.")
    p_notes.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report.")

    p_plan = sub.add_parser(
        "verify-plan",
        help="Verify a GPU-MCU JSON execution plan and emit an r24.gpu_mcu.cert.v1 certificate.",
    )
    p_plan.add_argument("--plan", required=True, help="Path to JSON execution plan ('-' for stdin).")
    p_plan.add_argument("--out", default=None, help="Optional output path for the JSON certificate.")
    p_plan.add_argument("--quiet", action="store_true", help="Suppress stdout output (useful with --out).")
    return parser


def _read_input_text(path_or_dash: str) -> str:
    return sys.stdin.read() if path_or_dash == "-" else Path(path_or_dash).read_text(encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.command == "check-notes":
        try:
            if args.hsaco:
                report = inspect_hsaco_file(
                    args.hsaco,
                    llvm_readelf_path=args.llvm_readelf,
                    require_gfx1101_target=args.require_gfx1101_target,
                )
            else:
                report = check_amdhsa_notes_text(
                    _read_input_text(args.notes_file),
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
            cert = verify_execution_plan(json.loads(_read_input_text(args.plan)))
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
