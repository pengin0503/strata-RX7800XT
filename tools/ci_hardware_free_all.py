#!/usr/bin/env python3
"""Unified Hardware-Free CI Verification Orchestrator for RX 7800 XT (gfx1101).

Single-command hardware-free CI runner that orchestrates and summarizes:
  1. HIP & Universal Core prototype gate (`tools/verify_hip_prototypes.py --include-hpp --forbid-new-tier-b --check-syntax`, plus `--require-all-9 --enforce-tiers` under `--strict`)
  2. RDNA 3 roofline static audit (`tools/audit_rdna3_roofline.py`)
  3. 512K 0-SSD VRAM/RAM packer invariant check (`tools/vram_ram_packer_512k.py`)
  4. Sub-200B Frontier Pareto quality gate (`tools/frontier_200b_benchmark_gate.py`)
  5. Speculative CurveK/SAM invariant check (`tools/spec_curvek_sam.py`)
  6. Untouched directory check (`engine/src/split/`, `engine/src/inkling2/`)
  7. Universal RX 7800 XT packer unittests (`tools/test_universal_rx7800xt_packer.py`)
  8. Day-0 universal eval harness unittests (`tools/test_day0_universal_eval_harness.py`)
  9. Optional full Python unittest suite (`tests/test_*.py`, skipped with `--quick`)
  10. Optional full Node ESM test suite (`tests/*.test.mjs`, skipped with `--quick`)

Exit codes:
  0 - All executed gates passed (and no required gate was missing or failed).
  1 - One or more gates failed, were missing, or violated strict constraints.

Pure Python 3.11+ standard library only.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Mapping, Sequence

SCHEMA_VERSION: str = "1.0"

FORBIDDEN_UNTOUCHED_DIRS: tuple[str, ...] = (
    "engine/src/split/",
    "engine/src/inkling2/",
)

WDDM_VRAM_CAP_MIB: float = 14848.0
HEAVY_PROFILE_MIN_FREE_RAM_GIB: float = 8.5
EXPECTED_MTP_REF: str = "e45bb952"
EXPECTED_WARM_STATE_LUT_BYTES: int = 448

DEFAULT_GATE_TIMEOUT_SEC: int = 120
DEFAULT_TEST_TIMEOUT_SEC: int = 300
MAX_SUBPROCESS_OUTPUT_BYTES: int = 4 * 1024 * 1024


@dataclass
class GateResult:
    id: str
    name: str
    required: bool
    status: str  # "PASS", "FAIL", "SKIPPED"
    ok: bool
    error_code: str | None = None
    returncode: int | None = None
    elapsed_ms: float = 0.0
    command: list[str] = field(default_factory=list)
    message: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def _read_stream_bounded(stream: Any, limit: int, out_buf: list[bytes]) -> None:
    if stream is None:
        return
    collected = bytearray()
    truncated = False
    try:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            if len(collected) < limit:
                remaining = limit - len(collected)
                collected.extend(chunk[:remaining])
                if len(chunk) > remaining:
                    truncated = True
            else:
                truncated = True
    except OSError:
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass
    if truncated:
        collected.extend(b"\n...[truncated]...\n")
    out_buf.append(bytes(collected))


def _terminate_process_group(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    if os.name != "nt":
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except OSError:
            try:
                proc.terminate()
            except OSError:
                pass
        try:
            proc.wait(timeout=3.0)
            return
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass
    else:
        try:
            proc.terminate()
            proc.wait(timeout=3.0)
            return
        except (OSError, subprocess.TimeoutExpired):
            pass
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        pass


def _run_subprocess(
    cmd: Sequence[str],
    *,
    cwd: Path,
    timeout_sec: int,
    max_output_bytes: int = MAX_SUBPROCESS_OUTPUT_BYTES,
) -> tuple[int | None, str, str, float, str | None]:
    """Execute a subprocess with process-group cleanup and bounded UTF-8 capture."""
    t0 = time.perf_counter()
    try:
        proc = subprocess.Popen(
            list(cmd),
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=(os.name != "nt"),
        )
    except FileNotFoundError as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return 127, "", str(exc), elapsed_ms, "RUNTIME_NOT_FOUND"
    except OSError as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return 126, "", str(exc), elapsed_ms, "EXEC_ERROR"

    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    t_out = threading.Thread(
        target=_read_stream_bounded, args=(proc.stdout, max_output_bytes, out_chunks), daemon=True
    )
    t_err = threading.Thread(
        target=_read_stream_bounded, args=(proc.stderr, max_output_bytes, err_chunks), daemon=True
    )
    t_out.start()
    t_err.start()

    timed_out = False
    try:
        proc.wait(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        timed_out = True
        _terminate_process_group(proc)
    finally:
        if proc.poll() is None:
            _terminate_process_group(proc)
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    out = (out_chunks[0] if out_chunks else b"").decode("utf-8", errors="replace")
    err = (err_chunks[0] if err_chunks else b"").decode("utf-8", errors="replace")
    if timed_out:
        return 124, out, err or f"Timed out after {timeout_sec}s", elapsed_ms, "TIMEOUT"
    return proc.returncode, out, err, elapsed_ms, None


def _missing_gate(
    gate_id: str,
    name: str,
    script_path: Path,
    *,
    required: bool = True,
) -> GateResult:
    msg = f"Required gate script not found: {script_path}"
    return GateResult(
        id=gate_id,
        name=name,
        required=required,
        status="FAIL",
        ok=False,
        error_code="MISSING_GATE_SCRIPT",
        returncode=127,
        elapsed_ms=0.0,
        command=[],
        message=msg,
        metrics={"expected_script": str(script_path)},
        errors=[msg],
    )


def _parse_json_stdout(stdout: str) -> tuple[dict[str, Any] | None, str | None]:
    text = stdout.strip()
    if not text:
        return None, "Empty stdout (expected JSON payload)"
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON output: {exc}"
    if not isinstance(data, dict):
        return None, f"Expected JSON object, got {type(data).__name__}"
    return data, None


def _summarize_failure_tail(stderr: str, stdout: str, max_lines: int = 4) -> str:
    combined = (stderr.strip() or stdout.strip()).splitlines()
    if not combined:
        return "No diagnostic output"
    return " | ".join(line.strip() for line in combined[-max_lines:] if line.strip())


def _extract_unittest_failures(stderr: str, stdout: str, max_items: int = 20) -> list[str]:
    """Extract FAIL/ERROR test headers and their root exception lines from unittest output."""
    text = f"{stderr}\n{stdout}"
    blocks = re.split(r"(?m)^={40,}\s*$", text)
    items: list[str] = []
    for block in blocks:
        lines = [ln.rstrip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        header = lines[0].strip()
        if not (header.startswith("FAIL: ") or header.startswith("ERROR: ")):
            continue
        detail = ""
        for ln in reversed(lines[1:]):
            s = ln.strip()
            if s.startswith("---") or s.startswith("Ran ") or s.startswith("FAILED"):
                continue
            detail = s
            break
        entry = f"{header} :: {detail}" if detail else header
        items.append(entry[:300])
        if len(items) >= max_items:
            break
    return items


def _parse_unittest_counts(stderr: str) -> dict[str, int]:
    counts: dict[str, int] = {"tests_ran": 0, "failures": 0, "errors": 0, "skipped": 0}
    ran_match = re.search(r"Ran\s+(\d+)\s+test", stderr)
    if ran_match:
        counts["tests_ran"] = int(ran_match.group(1))
    for key in ("failures", "errors", "skipped"):
        m = re.search(rf"\b{key}=(\d+)", stderr)
        if m:
            counts[key] = int(m.group(1))
    return counts


def run_hip_prototypes_gate(
    repo_root: Path,
    *,
    strict: bool = False,
    timeout_sec: int = DEFAULT_GATE_TIMEOUT_SEC,
) -> GateResult:
    gate_id = "hip_prototypes"
    name = "HIP Prototype Unified Gate"
    script = repo_root / "tools" / "verify_hip_prototypes.py"
    if not script.is_file():
        return _missing_gate(gate_id, name, script)

    proto_dir = repo_root / "tools" / "patches" / "hip_prototypes"
    cmd = [
        sys.executable,
        str(script),
        "--dir",
        str(proto_dir),
        "--include-hpp",
        "--forbid-new-tier-b",
        "--check-syntax",
        "--json",
    ]
    if strict:
        cmd.extend(["--require-all-9", "--enforce-tiers"])

    rc, stdout, stderr, elapsed_ms, err_code = _run_subprocess(
        cmd, cwd=repo_root, timeout_sec=timeout_sec
    )
    if err_code is not None:
        return GateResult(
            id=gate_id,
            name=name,
            required=True,
            status="FAIL",
            ok=False,
            error_code=err_code,
            returncode=rc,
            elapsed_ms=elapsed_ms,
            command=cmd,
            message=f"Execution failed ({err_code}): {stderr.strip()}",
            errors=[stderr.strip() or err_code],
        )

    payload, parse_err = _parse_json_stdout(stdout)
    if parse_err is not None or payload is None:
        return GateResult(
            id=gate_id,
            name=name,
            required=True,
            status="FAIL",
            ok=False,
            error_code="INVALID_JSON",
            returncode=rc,
            elapsed_ms=elapsed_ms,
            command=cmd,
            message=parse_err or "Invalid JSON",
            errors=[parse_err or "Invalid JSON", _summarize_failure_tail(stderr, stdout)],
        )

    files_checked = int(payload.get("files_checked", 0))
    passed_files = int(payload.get("passed_files", 0))
    failed_files = int(payload.get("failed_files", 0))
    p0 = int(payload.get("p0_findings", 0))
    p1 = int(payload.get("p1_findings", 0))
    p2 = int(payload.get("p2_findings", 0))
    status_str = str(payload.get("status", "FAIL"))
    raw_tier_counts = payload.get("tier_counts")
    tier_counts: dict[str, int] = (
        {
            "S": int(raw_tier_counts.get("S", 0)),
            "A": int(raw_tier_counts.get("A", 0)),
            "B": int(raw_tier_counts.get("B", 0)),
            "UNSPECIFIED": int(raw_tier_counts.get("UNSPECIFIED", 0)),
        }
        if isinstance(raw_tier_counts, Mapping)
        else {}
    )

    errors: list[str] = []
    if rc != 0:
        errors.append(f"verify_hip_prototypes.py exited with code {rc}")
    if status_str != "PASS":
        errors.append(f"Gate status is {status_str!r} (expected 'PASS')")
    if failed_files > 0:
        errors.append(f"{failed_files} prototype file(s) failed verification")
    if p0 > 0:
        errors.append(f"{p0} P0 gfx1101 hazard(s) detected")
    if strict and p1 > 0:
        errors.append(f"Strict mode violation: {p1} P1 finding(s) detected")
    for dv in payload.get("directory_violations", []):
        if isinstance(dv, Mapping):
            errors.append(f"{dv.get('code', 'DIR_ERR')}: {dv.get('message', '')}")

    tier_suffix = (
        f", tiers=S:{tier_counts['S']}/A:{tier_counts['A']}/B:{tier_counts['B']}"
        if tier_counts
        else ""
    )
    ok = len(errors) == 0
    return GateResult(
        id=gate_id,
        name=name,
        required=True,
        status="PASS" if ok else "FAIL",
        ok=ok,
        error_code=None if ok else ("NONZERO_EXIT" if rc != 0 else "INVARIANT_FAILED"),
        returncode=rc,
        elapsed_ms=elapsed_ms,
        command=cmd,
        message=(
            f"{passed_files}/{files_checked} prototypes PASS "
            f"(P0={p0}, P1={p1}, P2={p2}{tier_suffix}, syntax=ON)"
            if ok
            else "; ".join(errors[:3])
        ),
        metrics={
            "files_checked": files_checked,
            "passed_files": passed_files,
            "failed_files": failed_files,
            "p0_findings": p0,
            "p1_findings": p1,
            "p2_findings": p2,
            "tier_counts": tier_counts,
            "include_hpp": bool(payload.get("include_hpp", True)),
            "forbid_new_tier_b": bool(payload.get("forbid_new_tier_b", True)),
            "enforce_tiers": bool(payload.get("enforce_tiers", strict)),
            "check_syntax": bool(payload.get("check_syntax", False)),
        },
        errors=errors,
    )


def run_rdna3_roofline_gate(
    repo_root: Path,
    *,
    strict: bool = False,
    timeout_sec: int = DEFAULT_GATE_TIMEOUT_SEC,
) -> GateResult:
    gate_id = "rdna3_roofline"
    name = "RDNA 3 Roofline Static Audit"
    script = repo_root / "tools" / "audit_rdna3_roofline.py"
    if not script.is_file():
        return _missing_gate(gate_id, name, script)

    audit_target = repo_root / "tools" / "patches" / "hip_prototypes"
    if not audit_target.exists():
        audit_target = repo_root / "tools" / "patches"
    if not audit_target.exists():
        audit_target = repo_root / "tools"

    fail_on = "P1" if strict else "P0"
    cmd = [
        sys.executable,
        str(script),
        "--ctx",
        "all",
        "--audit",
        str(audit_target),
        "--fail-on",
        fail_on,
        "--json",
    ]

    rc, stdout, stderr, elapsed_ms, err_code = _run_subprocess(
        cmd, cwd=repo_root, timeout_sec=timeout_sec
    )
    if err_code is not None:
        return GateResult(
            id=gate_id,
            name=name,
            required=True,
            status="FAIL",
            ok=False,
            error_code=err_code,
            returncode=rc,
            elapsed_ms=elapsed_ms,
            command=cmd,
            message=f"Execution failed ({err_code}): {stderr.strip()}",
            errors=[stderr.strip() or err_code],
        )

    payload, parse_err = _parse_json_stdout(stdout)
    if parse_err is not None or payload is None:
        return GateResult(
            id=gate_id,
            name=name,
            required=True,
            status="FAIL",
            ok=False,
            error_code="INVALID_JSON",
            returncode=rc,
            elapsed_ms=elapsed_ms,
            command=cmd,
            message=parse_err or "Invalid JSON",
            errors=[parse_err or "Invalid JSON", _summarize_failure_tail(stderr, stdout)],
        )

    hw = payload.get("hardware", {}) if isinstance(payload.get("hardware"), Mapping) else {}
    arch = str(hw.get("arch", ""))
    contexts = payload.get("contexts", {}) if isinstance(payload.get("contexts"), Mapping) else {}
    static_audit = (
        payload.get("static_audit", {}) if isinstance(payload.get("static_audit"), Mapping) else {}
    )
    counts = (
        static_audit.get("counts", {}) if isinstance(static_audit.get("counts"), Mapping) else {}
    )
    p0 = int(counts.get("P0", 0))
    p1 = int(counts.get("P1", 0))
    p2 = int(counts.get("P2", 0))
    files_scanned = int(static_audit.get("files_scanned", 0))

    errors: list[str] = []
    if rc != 0:
        errors.append(f"audit_rdna3_roofline.py exited with code {rc}")
    if arch != "gfx1101":
        errors.append(f"Unexpected target arch {arch!r} (expected 'gfx1101')")
    for ctx_key in ("32K", "256K", "512K"):
        if ctx_key not in contexts:
            errors.append(f"Missing roofline context {ctx_key!r}")
    if p0 > 0:
        errors.append(f"{p0} P0 roofline/ISA hazard(s) detected")
    if strict and p1 > 0:
        errors.append(f"Strict mode violation: {p1} P1 finding(s) detected")

    ok = len(errors) == 0
    return GateResult(
        id=gate_id,
        name=name,
        required=True,
        status="PASS" if ok else "FAIL",
        ok=ok,
        error_code=None if ok else ("NONZERO_EXIT" if rc != 0 else "INVARIANT_FAILED"),
        returncode=rc,
        elapsed_ms=elapsed_ms,
        command=cmd,
        message=(
            f"arch={arch}, contexts={sorted(contexts.keys())}, "
            f"files_scanned={files_scanned}, P0={p0}, P1={p1}, P2={p2}"
            if ok
            else "; ".join(errors[:3])
        ),
        metrics={
            "arch": arch,
            "contexts": sorted(contexts.keys()),
            "files_scanned": files_scanned,
            "p0_findings": p0,
            "p1_findings": p1,
            "p2_findings": p2,
            "fail_on": fail_on,
        },
        errors=errors,
    )


def run_vram_ram_packer_gate(
    repo_root: Path,
    *,
    strict: bool = False,
    timeout_sec: int = DEFAULT_GATE_TIMEOUT_SEC,
) -> GateResult:
    gate_id = "vram_ram_packer_512k"
    name = "512K 0-SSD VRAM/RAM Packer Invariant Check"
    script = repo_root / "tools" / "vram_ram_packer_512k.py"
    if not script.is_file():
        return _missing_gate(gate_id, name, script)

    cmd = [
        sys.executable,
        str(script),
        "--ctx",
        "512",
        "--profile",
        "multitask_heavy",
        "--json",
    ]

    rc, stdout, stderr, elapsed_ms, err_code = _run_subprocess(
        cmd, cwd=repo_root, timeout_sec=timeout_sec
    )
    if err_code is not None:
        return GateResult(
            id=gate_id,
            name=name,
            required=True,
            status="FAIL",
            ok=False,
            error_code=err_code,
            returncode=rc,
            elapsed_ms=elapsed_ms,
            command=cmd,
            message=f"Execution failed ({err_code}): {stderr.strip()}",
            errors=[stderr.strip() or err_code],
        )

    payload, parse_err = _parse_json_stdout(stdout)
    if parse_err is not None or payload is None:
        return GateResult(
            id=gate_id,
            name=name,
            required=True,
            status="FAIL",
            ok=False,
            error_code="INVALID_JSON",
            returncode=rc,
            elapsed_ms=elapsed_ms,
            command=cmd,
            message=parse_err or "Invalid JSON",
            errors=[parse_err or "Invalid JSON", _summarize_failure_tail(stderr, stdout)],
        )

    summary = payload.get("summary", {}) if isinstance(payload.get("summary"), Mapping) else {}
    hw = (
        payload.get("target_hardware", {})
        if isinstance(payload.get("target_hardware"), Mapping)
        else {}
    )
    rec = payload.get("recommended") if isinstance(payload.get("recommended"), Mapping) else None

    errors: list[str] = []
    if rc != 0:
        errors.append(f"vram_ram_packer_512k.py exited with code {rc}")
    if not bool(payload.get("ok", False)):
        errors.append("Packer reported ok=False (no feasible 512K 0-SSD configuration)")
    if not bool(hw.get("strict_zero_ssd", False)):
        errors.append("target_hardware.strict_zero_ssd is not True")

    metrics: dict[str, Any] = {
        "evaluated_candidates": int(summary.get("evaluated_candidates", 0)),
        "feasible_candidates": int(summary.get("feasible_candidates", 0)),
        "strict_zero_ssd": bool(hw.get("strict_zero_ssd", False)),
    }

    if rec is None:
        errors.append("No recommended 512K configuration returned")
    else:
        vram = rec.get("vram", {}) if isinstance(rec.get("vram"), Mapping) else {}
        ram = rec.get("ram", {}) if isinstance(rec.get("ram"), Mapping) else {}
        moe = rec.get("moe_pin", {}) if isinstance(rec.get("moe_pin"), Mapping) else {}
        cfg = rec.get("config", {}) if isinstance(rec.get("config"), Mapping) else {}

        total_vram_mib = float(vram.get("total_vram_mib", 0.0))
        free_ram_gib = float(ram.get("free_ram_gib", 0.0))
        residency_pct = float(moe.get("residency_pct", 0.0))

        if not bool(rec.get("feasible", False)):
            errors.append("Recommended configuration is not feasible")
        if not bool(rec.get("zero_ssd_ok", False)):
            errors.append("Recommended configuration failed zero_ssd_ok")
        if total_vram_mib > WDDM_VRAM_CAP_MIB + 1e-6:
            errors.append(
                f"Recommended VRAM {total_vram_mib:.2f} MiB exceeds {WDDM_VRAM_CAP_MIB:.0f} MiB cap"
            )
        if free_ram_gib + 1e-6 < HEAVY_PROFILE_MIN_FREE_RAM_GIB:
            errors.append(
                f"Recommended free RAM {free_ram_gib:.2f} GiB < {HEAVY_PROFILE_MIN_FREE_RAM_GIB:.2f} GiB"
            )
        if strict and residency_pct < 90.0:
            errors.append(f"Strict mode violation: MoE VRAM residency {residency_pct:.2f}% < 90%")

        metrics.update(
            {
                "recommended_model_quant": cfg.get("model_quant"),
                "recommended_ple_quant": cfg.get("ple_quant"),
                "recommended_kv_format": cfg.get("kv_format"),
                "total_vram_mib": total_vram_mib,
                "free_ram_gib": free_ram_gib,
                "moe_residency_pct": residency_pct,
            }
        )

    ok = len(errors) == 0
    return GateResult(
        id=gate_id,
        name=name,
        required=True,
        status="PASS" if ok else "FAIL",
        ok=ok,
        error_code=None if ok else ("NONZERO_EXIT" if rc != 0 else "INVARIANT_FAILED"),
        returncode=rc,
        elapsed_ms=elapsed_ms,
        command=cmd,
        message=(
            f"512K 0-SSD PASS: {metrics.get('recommended_model_quant')}+PLE "
            f"{metrics.get('recommended_ple_quant')}+{metrics.get('recommended_kv_format')} "
            f"({metrics.get('total_vram_mib', 0):.1f} MiB VRAM, "
            f"{metrics.get('free_ram_gib', 0):.2f} GiB free RAM, "
            f"{metrics.get('feasible_candidates')}/{metrics.get('evaluated_candidates')} feasible)"
            if ok
            else "; ".join(errors[:3])
        ),
        metrics=metrics,
        errors=errors,
    )


def run_frontier_200b_gate(
    repo_root: Path,
    *,
    strict: bool = False,
    timeout_sec: int = DEFAULT_GATE_TIMEOUT_SEC,
) -> GateResult:
    gate_id = "frontier_200b_gate"
    name = "Sub-200B Frontier Pareto Quality Gate"
    script = repo_root / "tools" / "frontier_200b_benchmark_gate.py"
    if not script.is_file():
        return _missing_gate(gate_id, name, script)

    cmd = [sys.executable, str(script), "--mode", "full"]
    if strict:
        cmd.append("--require-dominate-all")

    rc, stdout, stderr, elapsed_ms, err_code = _run_subprocess(
        cmd, cwd=repo_root, timeout_sec=timeout_sec
    )
    if err_code is not None:
        return GateResult(
            id=gate_id,
            name=name,
            required=True,
            status="FAIL",
            ok=False,
            error_code=err_code,
            returncode=rc,
            elapsed_ms=elapsed_ms,
            command=cmd,
            message=f"Execution failed ({err_code}): {stderr.strip()}",
            errors=[stderr.strip() or err_code],
        )

    payload, parse_err = _parse_json_stdout(stdout)
    if parse_err is not None or payload is None:
        return GateResult(
            id=gate_id,
            name=name,
            required=True,
            status="FAIL",
            ok=False,
            error_code="INVALID_JSON",
            returncode=rc,
            elapsed_ms=elapsed_ms,
            command=cmd,
            message=parse_err or "Invalid JSON",
            errors=[parse_err or "Invalid JSON", _summarize_failure_tail(stderr, stdout)],
        )

    pareto = payload.get("pareto", {}) if isinstance(payload.get("pareto"), Mapping) else {}
    thinking = (
        payload.get("thinking_reduction_gate", {})
        if isinstance(payload.get("thinking_reduction_gate"), Mapping)
        else {}
    )

    errors: list[str] = []
    if rc != 0:
        errors.append(f"frontier_200b_benchmark_gate.py exited with code {rc}")
    if not bool(payload.get("passed", False)):
        errors.append("Frontier 200B full gate reported passed=False")
    if not bool(pareto.get("passed", False)):
        errors.append("Pareto superiority check failed")
    if not bool(pareto.get("candidate_on_pareto_frontier", False)):
        errors.append("Candidate is not on the 6-axis Pareto frontier")
    if not bool(thinking.get("passed", False)):
        errors.append("Thinking-token reduction regression gate failed")

    reduction_ratio = float(thinking.get("thinking_reduction_ratio", 0.0))
    if reduction_ratio < 0.50 - 1e-9:
        errors.append(f"Thinking reduction ratio {reduction_ratio:.4f} < 0.50")

    strictly_dom = pareto.get("strictly_dominates", [])
    strictly_dom_count = len(strictly_dom) if isinstance(strictly_dom, list) else 0
    speedup = float(thinking.get("effective_intelligence_speedup", 0.0))

    ok = len(errors) == 0
    return GateResult(
        id=gate_id,
        name=name,
        required=True,
        status="PASS" if ok else "FAIL",
        ok=ok,
        error_code=None if ok else ("NONZERO_EXIT" if rc != 0 else "INVARIANT_FAILED"),
        returncode=rc,
        elapsed_ms=elapsed_ms,
        command=cmd,
        message=(
            f"Pareto PASS ({pareto.get('candidate_name')}, dominates {strictly_dom_count} competitors, "
            f"thinking_cut={reduction_ratio * 100:.1f}%, EIT_speedup={speedup:.2f}x)"
            if ok
            else "; ".join(errors[:3])
        ),
        metrics={
            "candidate_name": pareto.get("candidate_name"),
            "candidate_on_pareto_frontier": bool(pareto.get("candidate_on_pareto_frontier", False)),
            "strictly_dominates_count": strictly_dom_count,
            "thinking_reduction_ratio": reduction_ratio,
            "effective_intelligence_speedup": speedup,
            "require_dominate_all": strict,
        },
        errors=errors,
    )


def run_spec_curvek_sam_gate(
    repo_root: Path,
    *,
    strict: bool = False,
    timeout_sec: int = DEFAULT_GATE_TIMEOUT_SEC,
) -> GateResult:
    gate_id = "spec_curvek_sam"
    name = "Speculative CurveK/SAM Invariant Check"
    script = repo_root / "tools" / "spec_curvek_sam.py"
    if not script.is_file():
        return _missing_gate(gate_id, name, script)

    cmd = [sys.executable, str(script)]
    rc, stdout, stderr, elapsed_ms, err_code = _run_subprocess(
        cmd, cwd=repo_root, timeout_sec=timeout_sec
    )
    if err_code is not None:
        return GateResult(
            id=gate_id,
            name=name,
            required=True,
            status="FAIL",
            ok=False,
            error_code=err_code,
            returncode=rc,
            elapsed_ms=elapsed_ms,
            command=cmd,
            message=f"Execution failed ({err_code}): {stderr.strip()}",
            errors=[stderr.strip() or err_code],
        )

    payload, parse_err = _parse_json_stdout(stdout)
    if parse_err is not None or payload is None:
        return GateResult(
            id=gate_id,
            name=name,
            required=True,
            status="FAIL",
            ok=False,
            error_code="INVALID_JSON",
            returncode=rc,
            elapsed_ms=elapsed_ms,
            command=cmd,
            message=parse_err or "Invalid JSON",
            errors=[parse_err or "Invalid JSON", _summarize_failure_tail(stderr, stdout)],
        )

    mtp_ref = str(payload.get("mtp_ref", ""))
    fr_spec_mib = float(payload.get("fr_spec_48k_mib", 0.0))
    mall_mib = float(payload.get("mall_budget_mib", 0.0))
    lut_bytes = int(payload.get("warm_state_lut_bytes", 0))
    sam_budget_mib = float(payload.get("auto_sam_budget_mib", 0.0))
    sam_init_bytes = int(payload.get("auto_sam_initial_bytes", 0))
    phases = payload.get("phase_decisions", {})

    errors: list[str] = []
    if rc != 0:
        errors.append(f"spec_curvek_sam.py exited with code {rc}")
    if mtp_ref != EXPECTED_MTP_REF:
        errors.append(f"mtp_ref={mtp_ref!r} != expected {EXPECTED_MTP_REF!r}")
    if mall_mib <= 0 or fr_spec_mib <= 0 or fr_spec_mib >= mall_mib:
        errors.append(
            f"FR-Spec 48K ({fr_spec_mib:.2f} MiB) must fit strictly inside MALL ({mall_mib:.0f} MiB)"
        )
    if lut_bytes != EXPECTED_WARM_STATE_LUT_BYTES:
        errors.append(
            f"warm_state_lut_bytes={lut_bytes} != expected {EXPECTED_WARM_STATE_LUT_BYTES}"
        )
    if sam_budget_mib <= 0 or sam_init_bytes > int(sam_budget_mib * 1024 * 1024):
        errors.append(
            f"Auto-SAM initial bytes ({sam_init_bytes}) exceed budget ({sam_budget_mib:.0f} MiB)"
        )
    if not isinstance(phases, Mapping) or not phases:
        errors.append("Missing or empty phase_decisions")
    else:
        for phase_name, dec in phases.items():
            if not isinstance(dec, Mapping):
                errors.append(f"Invalid decision for phase {phase_name!r}")
                continue
            k_opt = int(dec.get("k_opt", -1))
            v_width = int(dec.get("verify_width", -1))
            tps = float(dec.get("tokens_per_s", 0.0))
            if not (0 <= k_opt <= 5):
                errors.append(f"Phase {phase_name}: k_opt={k_opt} out of [0..5]")
            if v_width != k_opt + 1:
                errors.append(f"Phase {phase_name}: verify_width={v_width} != k_opt+1 ({k_opt + 1})")
            if tps <= 0.0:
                errors.append(f"Phase {phase_name}: tokens_per_s={tps} must be > 0")
            if strict and k_opt == 0:
                errors.append(f"Strict mode violation: phase {phase_name} selected k_opt=0")

    ok = len(errors) == 0
    phases_count = len(phases) if isinstance(phases, Mapping) else 0
    return GateResult(
        id=gate_id,
        name=name,
        required=True,
        status="PASS" if ok else "FAIL",
        ok=ok,
        error_code=None if ok else ("NONZERO_EXIT" if rc != 0 else "INVARIANT_FAILED"),
        returncode=rc,
        elapsed_ms=elapsed_ms,
        command=cmd,
        message=(
            f"MTP={mtp_ref}, FR-Spec={fr_spec_mib:.2f}/{mall_mib:.0f} MiB MALL, "
            f"LUT={lut_bytes} B, SAM={sam_init_bytes} B, {phases_count} phases PASS"
            if ok
            else "; ".join(errors[:3])
        ),
        metrics={
            "mtp_ref": mtp_ref,
            "fr_spec_48k_mib": fr_spec_mib,
            "mall_budget_mib": mall_mib,
            "warm_state_lut_bytes": lut_bytes,
            "auto_sam_budget_mib": sam_budget_mib,
            "auto_sam_initial_bytes": sam_init_bytes,
            "phases_checked": phases_count,
        },
        errors=errors,
    )


def _extract_patch_touched_paths(patch_text: str) -> list[str]:
    """Extract normalized POSIX paths referenced by a unified diff patch."""
    touched: list[str] = []
    for line in patch_text.splitlines():
        if line.startswith(("--- ", "+++ ")):
            raw = line[4:].split("\t", 1)[0].strip()
            if raw != "/dev/null":
                touched.append(re.sub(r"^(?:a/|b/|\./)+", "", raw))
        elif line.startswith("diff --git "):
            parts = line.split()
            for tok in parts[2:4]:
                touched.append(re.sub(r"^(?:a/|b/|\./)+", "", tok))
        elif line.startswith(("rename from ", "rename to ", "copy from ", "copy to ")):
            raw = line.split(" ", 2)[2].strip()
            touched.append(re.sub(r"^(?:a/|b/|\./)+", "", raw))
    return sorted(set(touched))


def run_untouched_dirs_gate(
    repo_root: Path,
    *,
    strict: bool = False,
    timeout_sec: int = 30,
) -> GateResult:
    """Verify `engine/src/split/` and `engine/src/inkling2/` remain untouched."""
    gate_id = "untouched_dirs"
    name = "Untouched Directory Check (engine/src/split/, engine/src/inkling2/)"
    t0 = time.perf_counter()
    errors: list[str] = []
    is_git_repo = (repo_root / ".git").exists()
    git_checked = False
    patches_scanned = 0

    if is_git_repo:
        # In a git checkout, verify zero modified/untracked files under forbidden dirs
        targets = [d.rstrip("/") for d in FORBIDDEN_UNTOUCHED_DIRS]
        rc, stdout, stderr, _, err_code = _run_subprocess(
            ["git", "status", "--porcelain", "--", *targets],
            cwd=repo_root,
            timeout_sec=timeout_sec,
        )
        if err_code is None and rc == 0:
            git_checked = True
            dirty_lines = [ln for ln in stdout.splitlines() if ln.strip()]
            for ln in dirty_lines:
                errors.append(f"Git working tree touches forbidden path: {ln.strip()}")
        elif strict:
            errors.append(f"git status check failed: {stderr.strip() or err_code}")

        ref_rc, _, _, _, ref_err = _run_subprocess(
            ["git", "rev-parse", "--verify", "--quiet", "origin/rx7800xt-opt"],
            cwd=repo_root,
            timeout_sec=timeout_sec,
        )
        if ref_err is None and ref_rc == 0:
            diff_rc, diff_out, diff_err, _, diff_err_code = _run_subprocess(
                ["git", "diff", "--name-only", "origin/rx7800xt-opt...HEAD", "--", *targets],
                cwd=repo_root,
                timeout_sec=timeout_sec,
            )
            if diff_err_code is None and diff_rc == 0:
                git_checked = True
                for ln in diff_out.splitlines():
                    if ln.strip():
                        errors.append(
                            f"Git diff origin/rx7800xt-opt..HEAD touches forbidden path: {ln.strip()}"
                        )
            elif strict:
                errors.append(f"git diff check failed: {diff_err.strip() or diff_err_code}")
    else:
        # In an overlay/staged directory, forbidden directories must not exist at all
        for forbidden in FORBIDDEN_UNTOUCHED_DIRS:
            target = repo_root / forbidden.rstrip("/")
            if target.exists():
                errors.append(
                    f"Zero-touch violation: forbidden directory '{forbidden}' exists in overlay"
                )

    # Always inspect tools/patches/*.patch for any reference to forbidden directories
    patches_dir = repo_root / "tools" / "patches"
    if patches_dir.is_dir():
        for patch_file in sorted(patches_dir.glob("*.patch")):
            patches_scanned += 1
            try:
                patch_text = patch_file.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                errors.append(f"Unable to read patch {patch_file.name}: {exc}")
                continue
            for rel_target in _extract_patch_touched_paths(patch_text):
                norm = rel_target.lstrip("./")
                if ".." in PurePosixPath(norm).parts:
                    errors.append(f"{patch_file.name}: path traversal in '{norm}'")
                for forbidden in FORBIDDEN_UNTOUCHED_DIRS:
                    if norm == forbidden.rstrip("/") or norm.startswith(forbidden):
                        errors.append(
                            f"{patch_file.name}: touches forbidden path '{norm}' (zero-touch rule: {forbidden})"
                        )
    elif strict:
        errors.append(f"Strict mode violation: patches directory missing ({patches_dir})")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    ok = len(errors) == 0
    return GateResult(
        id=gate_id,
        name=name,
        required=True,
        status="PASS" if ok else "FAIL",
        ok=ok,
        error_code=None if ok else "UNTOUCHED_DIR_VIOLATION",
        returncode=0 if ok else 1,
        elapsed_ms=elapsed_ms,
        command=[],
        message=(
            f"0 violations across {list(FORBIDDEN_UNTOUCHED_DIRS)} "
            f"(mode={'git' if git_checked else 'overlay'}, patches_scanned={patches_scanned})"
            if ok
            else "; ".join(errors[:3])
        ),
        metrics={
            "forbidden_dirs": list(FORBIDDEN_UNTOUCHED_DIRS),
            "check_mode": "git" if git_checked else "overlay",
            "patches_scanned": patches_scanned,
            "violation_count": len(errors),
        },
        errors=errors,
    )


def _run_tool_unittest_file_gate(
    repo_root: Path,
    *,
    gate_id: str,
    name: str,
    rel_test_path: str,
    strict: bool = False,
    timeout_sec: int = DEFAULT_GATE_TIMEOUT_SEC,
) -> GateResult:
    """Run a single hardware-free unittest file under `tools/`, skipping in non-strict mode if absent."""
    test_script = repo_root / rel_test_path
    if not test_script.is_file():
        if strict:
            msg = f"Required test script not found: {test_script}"
            return GateResult(
                id=gate_id,
                name=name,
                required=True,
                status="FAIL",
                ok=False,
                error_code="MISSING_TEST_SUITE",
                returncode=1,
                elapsed_ms=0.0,
                command=[],
                message=msg,
                metrics={"test_file": str(test_script), "tests_ran": 0},
                errors=[msg],
            )
        return GateResult(
            id=gate_id,
            name=name,
            required=False,
            status="SKIPPED",
            ok=True,
            error_code=None,
            returncode=0,
            elapsed_ms=0.0,
            command=[],
            message=f"Test script not found (skipped in non-strict mode): {rel_test_path}",
            metrics={"test_file": str(test_script), "tests_ran": 0, "skipped_reason": "absent"},
        )

    cmd = [
        sys.executable,
        "-m",
        "unittest",
        "discover",
        "-s",
        str(test_script.parent),
        "-p",
        test_script.name,
    ]
    rc, stdout, stderr, elapsed_ms, err_code = _run_subprocess(
        cmd, cwd=repo_root, timeout_sec=timeout_sec
    )
    if err_code is not None:
        return GateResult(
            id=gate_id,
            name=name,
            required=True,
            status="FAIL",
            ok=False,
            error_code=err_code,
            returncode=rc,
            elapsed_ms=elapsed_ms,
            command=cmd,
            message=f"Execution failed ({err_code}): {stderr.strip()}",
            metrics={"test_file": str(test_script), "tests_ran": 0},
            errors=[stderr.strip() or err_code],
        )

    counts = _parse_unittest_counts(stderr)
    tests_ran = counts["tests_ran"]
    ok = rc == 0
    failed_items = [] if ok else _extract_unittest_failures(stderr, stdout)
    tail_summary = _summarize_failure_tail(stderr, stdout)
    failure_summary = "; ".join(failed_items[:3]) if failed_items else tail_summary
    return GateResult(
        id=gate_id,
        name=name,
        required=True,
        status="PASS" if ok else "FAIL",
        ok=ok,
        error_code=None if ok else "NONZERO_EXIT",
        returncode=rc,
        elapsed_ms=elapsed_ms,
        command=cmd,
        message=(
            f"Ran {tests_ran} unittest(s) in {rel_test_path}: PASS"
            if ok
            else f"{rel_test_path} failed (rc={rc}): {failure_summary}"
        ),
        metrics={
            "test_file": str(test_script),
            "tests_ran": tests_ran,
            "failures": counts["failures"],
            "errors": counts["errors"],
            "skipped": counts["skipped"],
            "failed_tests": failed_items,
        },
        errors=[] if ok else (failed_items + [tail_summary]),
    )


def run_universal_packer_tests_gate(
    repo_root: Path,
    *,
    strict: bool = False,
    timeout_sec: int = DEFAULT_GATE_TIMEOUT_SEC,
) -> GateResult:
    return _run_tool_unittest_file_gate(
        repo_root,
        gate_id="universal_packer_tests",
        name="Universal RX 7800 XT Packer Unittests",
        rel_test_path="tools/test_universal_rx7800xt_packer.py",
        strict=strict,
        timeout_sec=timeout_sec,
    )


def run_day0_eval_harness_tests_gate(
    repo_root: Path,
    *,
    strict: bool = False,
    timeout_sec: int = DEFAULT_GATE_TIMEOUT_SEC,
) -> GateResult:
    return _run_tool_unittest_file_gate(
        repo_root,
        gate_id="day0_eval_harness_tests",
        name="Day-0 Universal Eval Harness Unittests",
        rel_test_path="tools/test_day0_universal_eval_harness.py",
        strict=strict,
        timeout_sec=timeout_sec,
    )


def run_python_unittests_gate(
    repo_root: Path,
    *,
    quick: bool = False,
    strict: bool = False,
    timeout_sec: int = DEFAULT_TEST_TIMEOUT_SEC,
) -> GateResult:
    gate_id = "python_unittests"
    name = "Python Unittest Suite"
    if quick:
        return GateResult(
            id=gate_id,
            name=name,
            required=False,
            status="SKIPPED",
            ok=True,
            error_code=None,
            returncode=None,
            elapsed_ms=0.0,
            command=[],
            message="Skipped (--quick)",
            metrics={"skipped_reason": "quick"},
        )

    tests_dir = repo_root / "tests"
    test_files = sorted(tests_dir.glob("test_*.py")) if tests_dir.is_dir() else []
    if not test_files:
        if strict:
            msg = f"No Python test_*.py files found under {tests_dir}"
            return GateResult(
                id=gate_id,
                name=name,
                required=True,
                status="FAIL",
                ok=False,
                error_code="MISSING_TEST_SUITE",
                returncode=1,
                elapsed_ms=0.0,
                command=[],
                message=msg,
                metrics={"test_files": 0},
                errors=[msg],
            )
        return GateResult(
            id=gate_id,
            name=name,
            required=False,
            status="SKIPPED",
            ok=True,
            error_code=None,
            returncode=0,
            elapsed_ms=0.0,
            command=[],
            message=f"No Python test_*.py files found under {tests_dir}",
            metrics={"test_files": 0},
        )

    cmd = [
        sys.executable,
        "-m",
        "unittest",
        "discover",
        "-s",
        str(tests_dir),
        "-p",
        "test_*.py",
    ]
    rc, stdout, stderr, elapsed_ms, err_code = _run_subprocess(
        cmd, cwd=repo_root, timeout_sec=timeout_sec
    )
    if err_code is not None:
        return GateResult(
            id=gate_id,
            name=name,
            required=True,
            status="FAIL",
            ok=False,
            error_code=err_code,
            returncode=rc,
            elapsed_ms=elapsed_ms,
            command=cmd,
            message=f"Execution failed ({err_code}): {stderr.strip()}",
            metrics={"test_files": len(test_files)},
            errors=[stderr.strip() or err_code],
        )

    # Parse unittest "Ran N tests in ..." summary and extract failing test names from stderr
    counts = _parse_unittest_counts(stderr)
    tests_ran = counts["tests_ran"]
    ok = rc == 0
    failed_items = [] if ok else _extract_unittest_failures(stderr, stdout)
    tail_summary = _summarize_failure_tail(stderr, stdout)
    failure_summary = "; ".join(failed_items[:3]) if failed_items else tail_summary
    return GateResult(
        id=gate_id,
        name=name,
        required=True,
        status="PASS" if ok else "FAIL",
        ok=ok,
        error_code=None if ok else "NONZERO_EXIT",
        returncode=rc,
        elapsed_ms=elapsed_ms,
        command=cmd,
        message=(
            f"Ran {tests_ran} Python unittest(s) across {len(test_files)} file(s): PASS"
            if ok
            else f"Python unittests failed (rc={rc}, failures={counts['failures']}, errors={counts['errors']}): {failure_summary}"
        ),
        metrics={
            "test_files": len(test_files),
            "tests_ran": tests_ran,
            "failures": counts["failures"],
            "errors": counts["errors"],
            "skipped": counts["skipped"],
            "failed_tests": failed_items,
        },
        errors=[] if ok else (failed_items + [tail_summary]),
    )


def run_node_esm_tests_gate(
    repo_root: Path,
    *,
    quick: bool = False,
    strict: bool = False,
    timeout_sec: int = DEFAULT_TEST_TIMEOUT_SEC,
) -> GateResult:
    gate_id = "node_esm_tests"
    name = "Node ESM Test Suite"
    if quick:
        return GateResult(
            id=gate_id,
            name=name,
            required=False,
            status="SKIPPED",
            ok=True,
            error_code=None,
            returncode=None,
            elapsed_ms=0.0,
            command=[],
            message="Skipped (--quick)",
            metrics={"skipped_reason": "quick"},
        )

    tests_dir = repo_root / "tests"
    mjs_files = sorted(tests_dir.glob("*.test.mjs")) if tests_dir.is_dir() else []
    if not mjs_files:
        if strict:
            msg = f"No Node *.test.mjs files found under {tests_dir}"
            return GateResult(
                id=gate_id,
                name=name,
                required=True,
                status="FAIL",
                ok=False,
                error_code="MISSING_TEST_SUITE",
                returncode=1,
                elapsed_ms=0.0,
                command=[],
                message=msg,
                metrics={"test_files": 0},
                errors=[msg],
            )
        return GateResult(
            id=gate_id,
            name=name,
            required=False,
            status="SKIPPED",
            ok=True,
            error_code=None,
            returncode=0,
            elapsed_ms=0.0,
            command=[],
            message=f"No Node *.test.mjs files found under {tests_dir}",
            metrics={"test_files": 0},
        )

    node_bin = shutil.which("node")
    if node_bin is None:
        msg = "Node.js executable ('node') not found on PATH"
        return GateResult(
            id=gate_id,
            name=name,
            required=True,
            status="FAIL",
            ok=False,
            error_code="RUNTIME_NOT_FOUND",
            returncode=127,
            elapsed_ms=0.0,
            command=[],
            message=msg,
            metrics={"test_files": len(mjs_files)},
            errors=[msg],
        )

    cmd = [node_bin, "--test", *[str(p) for p in mjs_files]]
    rc, stdout, stderr, elapsed_ms, err_code = _run_subprocess(
        cmd, cwd=repo_root, timeout_sec=timeout_sec
    )
    if err_code is not None:
        return GateResult(
            id=gate_id,
            name=name,
            required=True,
            status="FAIL",
            ok=False,
            error_code=err_code,
            returncode=rc,
            elapsed_ms=elapsed_ms,
            command=cmd,
            message=f"Execution failed ({err_code}): {stderr.strip()}",
            metrics={"test_files": len(mjs_files)},
            errors=[stderr.strip() or err_code],
        )

    ok = rc == 0
    return GateResult(
        id=gate_id,
        name=name,
        required=True,
        status="PASS" if ok else "FAIL",
        ok=ok,
        error_code=None if ok else "NONZERO_EXIT",
        returncode=rc,
        elapsed_ms=elapsed_ms,
        command=cmd,
        message=(
            f"Ran {len(mjs_files)} Node ESM test file(s): PASS"
            if ok
            else f"Node ESM tests failed (rc={rc}): {_summarize_failure_tail(stderr, stdout)}"
        ),
        metrics={"test_files": len(mjs_files)},
        errors=[] if ok else [_summarize_failure_tail(stderr, stdout)],
    )


def run_all_gates(
    repo_root: Path,
    *,
    quick: bool = False,
    strict: bool = False,
    gate_timeout_sec: int = DEFAULT_GATE_TIMEOUT_SEC,
    test_timeout_sec: int = DEFAULT_TEST_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Execute all hardware-free CI verification gates and build a structured report."""
    resolved_root = repo_root.resolve()
    t0 = time.perf_counter()

    gates: list[GateResult] = [
        run_hip_prototypes_gate(resolved_root, strict=strict, timeout_sec=gate_timeout_sec),
        run_rdna3_roofline_gate(resolved_root, strict=strict, timeout_sec=gate_timeout_sec),
        run_vram_ram_packer_gate(resolved_root, strict=strict, timeout_sec=gate_timeout_sec),
        run_frontier_200b_gate(resolved_root, strict=strict, timeout_sec=gate_timeout_sec),
        run_spec_curvek_sam_gate(resolved_root, strict=strict, timeout_sec=gate_timeout_sec),
        run_untouched_dirs_gate(resolved_root, strict=strict),
        run_universal_packer_tests_gate(resolved_root, strict=strict, timeout_sec=gate_timeout_sec),
        run_day0_eval_harness_tests_gate(
            resolved_root, strict=strict, timeout_sec=gate_timeout_sec
        ),
        run_python_unittests_gate(
            resolved_root, quick=quick, strict=strict, timeout_sec=test_timeout_sec
        ),
        run_node_esm_tests_gate(
            resolved_root, quick=quick, strict=strict, timeout_sec=test_timeout_sec
        ),
    ]

    total_elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    passed = sum(1 for g in gates if g.status == "PASS")
    failed = sum(1 for g in gates if g.status == "FAIL")
    skipped = sum(1 for g in gates if g.status == "SKIPPED")
    missing_gates = sum(1 for g in gates if g.error_code == "MISSING_GATE_SCRIPT")

    overall_ok = (failed == 0) and all(g.ok for g in gates)
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "PASS" if overall_ok else "FAIL",
        "ok": overall_ok,
        "repo_root": str(resolved_root),
        "mode": {
            "quick": quick,
            "strict": strict,
        },
        "elapsed_ms": total_elapsed_ms,
        "summary": {
            "total": len(gates),
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
            "missing_gates": missing_gates,
        },
        "gates": [asdict(g) for g in gates],
    }


def format_human_report(report: Mapping[str, Any]) -> str:
    s = report["summary"]
    mode = report["mode"]
    lines = [
        "=== RX 7800 XT (gfx1101) Unified Hardware-Free CI Verification ===",
        (
            f"Repo: {report['repo_root']} | Status: {report['status']} | "
            f"Mode: quick={'ON' if mode['quick'] else 'OFF'}, strict={'ON' if mode['strict'] else 'OFF'} | "
            f"Elapsed: {report['elapsed_ms']:.1f} ms"
        ),
        (
            f"Summary: {s['passed']} PASS, {s['failed']} FAIL, {s['skipped']} SKIPPED "
            f"(total={s['total']}, missing_gates={s['missing_gates']})"
        ),
    ]
    for g in report.get("gates", []):
        tag = g["status"]
        ms = g.get("elapsed_ms", 0.0)
        lines.append(f"  [{tag:7s}] {g['id']:24s} ({ms:7.1f} ms) - {g['message']}")
        if tag == "FAIL":
            errs = g.get("errors", [])
            max_show = 15
            for err in errs[:max_show]:
                lines.append(f"            -> {err}")
            if len(errs) > max_show:
                lines.append(f"            -> ... (+{len(errs) - max_show} more)")
    return "\n".join(lines)


def _write_json_out(path: Path, report: Mapping[str, Any]) -> None:
    """Atomically persist structured JSON CI report to `path`, creating parent dirs if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def build_arg_parser() -> argparse.ArgumentParser:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        prog="ci_hardware_free_all.py",
        description="Unified hardware-free CI verification orchestrator for RX 7800 XT (gfx1101).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=default_root,
        help=f"Path to repository root (default: {default_root})",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON summary",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write the structured JSON CI report to PATH",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Skip full Python unittest and Node ESM test suites",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help=(
            "Enable strict enforcement (require all 9 HIP prototypes, enforce Tier S/A/B "
            "metadata, fail on P1, require dominate-all, require Round 32 tool unittests)"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    repo_root: Path = args.repo_root
    if not repo_root.exists() or not repo_root.is_dir():
        err_report = {
            "schema_version": SCHEMA_VERSION,
            "status": "FAIL",
            "ok": False,
            "repo_root": str(repo_root),
            "mode": {"quick": args.quick, "strict": args.strict},
            "elapsed_ms": 0.0,
            "summary": {"total": 0, "passed": 0, "failed": 1, "skipped": 0, "missing_gates": 0},
            "gates": [],
            "error": f"Repository root does not exist or is not a directory: {repo_root}",
        }
        if args.json_out is not None:
            _write_json_out(args.json_out, err_report)
        if args.as_json:
            print(json.dumps(err_report, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(f"Error: {err_report['error']}", file=sys.stderr)
        return 1

    report = run_all_gates(repo_root, quick=args.quick, strict=args.strict)
    if args.json_out is not None:
        _write_json_out(args.json_out, report)
    if args.as_json:
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(format_human_report(report))
    any_failed = any(
        (not g.get("ok", False)) or g.get("status") == "FAIL"
        for g in report.get("gates", [])
    )
    return 0 if (report["ok"] and not any_failed) else 1


if __name__ == "__main__":
    raise SystemExit(main())
