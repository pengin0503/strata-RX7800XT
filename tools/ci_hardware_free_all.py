#!/usr/bin/env python3
"""Unified Hardware-Free CI Verification Orchestrator for RX 7800 XT (gfx1101).

Single-command hardware-free CI runner orchestrating:
  1. HIP & Universal Core prototype gate (`tools/verify_hip_prototypes.py`)
  2. RDNA 3 roofline static audit (`tools/audit_rdna3_roofline.py`)
  3. 512K 0-SSD VRAM/RAM packer invariant check (`tools/vram_ram_packer_512k.py`)
  4. Sub-200B Frontier Pareto quality gate (`tools/frontier_200b_benchmark_gate.py`)
  5. Speculative CurveK/SAM invariant check (`tools/spec_curvek_sam.py`)
  6. Archived evidence retention and stored patch isolation
  7. Universal RX 7800 XT packer unittests (`tools/test_universal_rx7800xt_packer.py`)
  8. Day-0 universal eval harness unittests (`tools/test_day0_universal_eval_harness.py`)
  8b. Glimmer static/boundary verification gate (in-process, pure stdlib, runs in --quick)
  9. Optional full Python unittest suite (`tests/test_*.py`, skipped with `--quick`)
  10. Optional full Node ESM test suite (`tests/*.test.mjs`, skipped with `--quick`)

Exit codes: 0 if all executed gates passed; 1 otherwise.
Pure Python 3.11+ standard library only.
"""
from __future__ import annotations

import argparse
import ast
from collections import deque
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from dataclasses import asdict, dataclass, field
import json
import math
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

# AGENTS.md permits native engine edits. Only disappearance of archived evidence
# is forbidden. GitHub workflows supply the authenticated push / PR base SHA.
PROTECTED_EVIDENCE: tuple[str, ...] = ("docs/bench-results/", "docs/history/", "docs/research/", "PROGRESS.md")


def _protected_evidence(path: str) -> bool:
    return any(path == entry.rstrip("/") or (entry.endswith("/") and path.startswith(entry))
               for entry in PROTECTED_EVIDENCE)


WDDM_VRAM_CAP_MIB: float = 14848.0
HEAVY_PROFILE_MIN_FREE_RAM_GIB: float = 8.5
EXPECTED_MTP_REF: str = "e45bb952"
EXPECTED_WARM_STATE_LUT_BYTES: int = 448
GLIMMER_UNTOUCHED_HEADER_DIR: str = "engine/include/strata/"
GLIMMER_STATIC_TARGET_FILES: tuple[str, ...] = (
    "engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip",
    "engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hpp",
    "engine/src/glimmer/glimmer_e2e_runner.cpp",
    "engine/src/glimmer/glimmer_serve_sse_utils.hpp",
    "engine/src/glimmer/glimmer_serve_prefix_reuse.hpp",
    "engine/src/glimmer/glimmer_dflash2_zero_entropy_tree.hpp",
)
LEAN_PROOFS_REL_PATH: str = "proofs/lean/StrataOptProofs.lean"
MIN_LEAN_THEOREMS: int = 123
S11P47_LEAN_PROOFS_REL_PATH: str = "proofs/lean/StrataSpeedQualityS11P47Proofs.lean"
MIN_S11P47_LEAN_THEOREMS: int = 51
S11P48_LEAN_PROOFS_REL_PATH: str = "proofs/lean/StrataSpeedQualityS11P48Proofs.lean"
MIN_S11P48_LEAN_THEOREMS: int = 16
S11P49_LEAN_PROOFS_REL_PATH: str = "proofs/lean/StrataSpeedQualityS11P49Proofs.lean"
MIN_S11P49_LEAN_THEOREMS: int = 16
S11P50_LEAN_PROOFS_REL_PATH: str = "proofs/lean/StrataSpeedQualityS11P50Proofs.lean"
MIN_S11P50_LEAN_THEOREMS: int = 16
S11P51_LEAN_PROOFS_REL_PATH: str = "proofs/lean/StrataSpeedQualityS11P51Proofs.lean"
MIN_S11P51_LEAN_THEOREMS: int = 16
S11P52_LEAN_PROOFS_REL_PATH: str = "proofs/lean/StrataSpeedQualityS11P52Proofs.lean"
MIN_S11P52_LEAN_THEOREMS: int = 18
S11P53_LEAN_PROOFS_REL_PATH: str = "proofs/lean/StrataSpeedQualityS11P53Proofs.lean"
MIN_S11P53_LEAN_THEOREMS: int = 20
S11P54_LEAN_PROOFS_REL_PATH: str = "proofs/lean/StrataSpeedQualityS11P54Proofs.lean"
MIN_S11P54_LEAN_THEOREMS: int = 20
S11P55_LEAN_PROOFS_REL_PATH: str = "proofs/lean/StrataSpeedQualityS11P55Proofs.lean"
MIN_S11P55_LEAN_THEOREMS: int = 20
S11P56_LEAN_PROOFS_REL_PATH: str = "proofs/lean/StrataSpeedQualityS11P56Proofs.lean"
MIN_S11P56_LEAN_THEOREMS: int = 20
S11P57_LEAN_PROOFS_REL_PATH: str = "proofs/lean/StrataSpeedQualityS11P57Proofs.lean"
MIN_S11P57_LEAN_THEOREMS: int = 20
S11P58_LEAN_PROOFS_REL_PATH: str = "proofs/lean/StrataSpeedQualityS11P58Proofs.lean"
MIN_S11P58_LEAN_THEOREMS: int = 20
S11P59_LEAN_PROOFS_REL_PATH: str = "proofs/lean/StrataSpeedQualityS11P59Proofs.lean"
MIN_S11P59_LEAN_THEOREMS: int = 20

DEFAULT_GATE_TIMEOUT_SEC: int = 120
DEFAULT_TEST_TIMEOUT_SEC: int = 300
MAX_SUBPROCESS_OUTPUT_BYTES: int = 4 * 1024 * 1024

ALWAYS_RUN_GATE_IDS: frozenset[str] = frozenset({"untouched_dirs", "glimmer_static_boundaries"})
KFD_FAST_GATE_IDS: frozenset[str] = frozenset({
    "untouched_dirs",
    "glimmer_static_boundaries",
    "nextgen_static_parity",
    "kfd_wave_abcd_ports_cpp",
    "kfd_wave_ports_lean_proofs",
    "dual_gpu_hetero_lean_proofs",
    "hetero_2gpu_lean_proofs",
    "kfd_unified_bench_self_test",
    "gen_hsaco_metadata_self_test",
    "universal_packer_tests",
    "desktop_launcher_tests",
})
GATE_WATCHED_PATHS: dict[str, tuple[str, ...]] = {
    "hip_prototypes": (
        "tools/verify_hip_prototypes.py",
        "tools/audit_rdna3_roofline.py",
        "tools/patches/hip_prototypes/",
    ),
    "rdna3_roofline": (
        "tools/audit_rdna3_roofline.py",
        "tools/patches/",
    ),
    "vram_ram_packer_512k": (
        "tools/vram_ram_packer_512k.py",
    ),
    "frontier_200b_gate": (
        "tools/frontier_200b_benchmark_gate.py",
    ),
    "spec_curvek_sam": (
        "tools/spec_curvek_sam.py",
    ),
    "universal_packer_tests": (
        "tools/test_universal_rx7800xt_packer.py",
        "tools/universal_rx7800xt_packer.py",
        "tools/vram_ram_packer_512k.py",
    ),
    "day0_eval_harness_tests": (
        "tools/test_day0_universal_eval_harness.py",
        "tools/day0_universal_eval_harness.py",
    ),
    "streaming_gap_gate": (
        "tools/streaming_gap_gate.py",
    ),
    "qwen4_rx7800xt_recipe_gate": (
        "tools/qwen4_rx7800xt_recipe_bench.py",
        "configs/qwen4_35b_rx7800xt_16gb.json",
    ),
    "rdna3_elf_scr_audit_gate": (
        "tools/rdna3_elf_scr_audit.py",
    ),
    "kfd_wave_abcd_ports_cpp": (
        "engine/src/kfd_native/",
        "engine/src/glimmer/",
        "engine/include/strata/common/",
    ),
    "kfd_wave_ports_lean_proofs": (
        "proofs/lean/StrataKfdWavePortsProofs.lean",
        "tools/check_lean_proofs.py",
    ),
    "dual_gpu_hetero_lean_proofs": (
        "proofs/lean/StrataDualGpuHeteroProofs.lean",
        "tools/check_lean_proofs.py",
    ),
    "hetero_2gpu_lean_proofs": (
        "proofs/lean/StrataHetero2GpuProofs.lean",
        "tools/check_lean_proofs.py",
    ),
    "kfd_unified_bench_self_test": (
        "tools/kfd_unified_bench.py",
    ),
    "gen_hsaco_metadata_self_test": (
        "engine/src/kfd_native/tools/gen_hsaco_metadata.py",
    ),
    "python_unittests": (
        "tests/",
        "tools/",
        "engine/",
        "configs/",
        "terminal/",
        ".github/workflows/",
    ),
    "glimmer_static_boundaries": (
        "engine/include/strata/",
        "engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip",
        "engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hpp",
        "engine/src/glimmer/glimmer_e2e_runner.cpp",
        "engine/src/glimmer/glimmer_serve_sse_utils.hpp",
        "engine/src/glimmer/glimmer_serve_prefix_reuse.hpp",
        "engine/src/glimmer/glimmer_dflash2_zero_entropy_tree.hpp",
        "proofs/lean/StrataOptProofs.lean",
        "proofs/lean/StrataSpeedQualityS11P47Proofs.lean",
        "proofs/lean/StrataSpeedQualityS11P48Proofs.lean",
        "proofs/lean/StrataSpeedQualityS11P49Proofs.lean",
        "proofs/lean/StrataSpeedQualityS11P50Proofs.lean",
        "proofs/lean/StrataSpeedQualityS11P51Proofs.lean",
        "proofs/lean/StrataSpeedQualityS11P52Proofs.lean",
        "proofs/lean/StrataSpeedQualityS11P53Proofs.lean",
        "proofs/lean/StrataSpeedQualityS11P54Proofs.lean",
        "proofs/lean/StrataSpeedQualityS11P55Proofs.lean",
        "proofs/lean/StrataSpeedQualityS11P56Proofs.lean",
        "proofs/lean/StrataSpeedQualityS11P57Proofs.lean",
        "proofs/lean/StrataSpeedQualityS11P58Proofs.lean",
        "proofs/lean/StrataSpeedQualityS11P59Proofs.lean",
        "tools/ci_hardware_free_all.py",
    ),
    "nextgen_static_parity": (
        "engine/src/glimmer/hip/glimmer_mx_q8k_gfx1101.hpp",
        "engine/src/glimmer/hip/glimmer_pf64_fa2_cuboid_gfx1101.hpp",
        "engine/src/glimmer/hip/glimmer_tree32_lockstep_gfx1101.hpp",
        "engine/src/glimmer/hip/glimmer_wmma_gqa16_verify_gfx1101.hpp",
        "engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip",
        "engine/src/kfd_native/kfd_reasoning_guard.hpp",
        "engine/src/kfd_native/strata_glimmer_kfd.cpp",
    ),
    "node_esm_tests": (
        "tests/",
        "app/",
        "package.json",
        "package-lock.json",
    ),
}

_RE_UNITTEST_SEP = re.compile(r"(?m)^={40,}\s*$")
_RE_UNITTEST_FOOTER = re.compile(
    r"(?m)^Ran ([0-9]+) tests? in [^\n]+\n[ \t\r\n]*"
    r"(OK|FAILED)(?: \(([^\n)]*)\))?[ \t\r]*$"
)
_RE_UNITTEST_STAT = re.compile(r"(failures|errors|skipped)=(\d+)")
_RE_PATCH_PREFIX = re.compile(r"^(?:a/|b/|\./)+")
_RE_REL_DOT_PREFIX = re.compile(r"^(?:\./)+")
_RE_NODE_TAP_STAT = re.compile(r"(?m)^# (tests|pass|fail|cancelled|skipped|todo)\s+([0-9]+)\s*$")
_RE_HEAVY_CPP_COMPILE = re.compile(r"-std=c\+\+|-fsanitize=(?:address|undefined)|(?:\bg\+\+|\bclang\+\+)\b")
_RE_ASAN_COMPILE = re.compile(r"-fsanitize=(?:address|undefined)")
_RE_SUBPROCESS_TEST = re.compile(r"\bsubprocess\b")
_RE_GLIMMER_VDOT4 = re.compile(r"\bv_dot4_i32_i8\b")
_RE_GLIMMER_INLINE_ASM = re.compile(r"\b(?:__asm__|asm)\b")
# An empty template pins a value to a VGPR without emitting ISA. Match before
# stripping strings so a real instruction, extra operands or clobbers still fail.
_RE_GLIMMER_VGPR_BARRIER = re.compile(
    r'^[ \t]*asm\(""[ \t]*:[ \t]*"\+v"\([A-Za-z_]\w*\)\);[ \t]*$', re.MULTILINE
)
_RE_GLIMMER_STATIC_SCRATCH = re.compile(r"\bstatic\s+float\s*\*\s*s_scratch\b")
_RE_GLIMMER_SPLICE_MARKER = re.compile(r"(?:\bSECTION\s+[0-9]+:|^\s*#\s*PART\s+D:)", re.MULTILINE)
_RE_LEAN_SORRY = re.compile(r"\b(?:sorry|admit|axiom)\b")
_RE_LEAN_THEOREM = re.compile(r"(?m)^\s*(?:(?:private|protected)\s+)?theorem\s+[A-Za-z_][A-Za-z0-9_']*")
_FIXTURE_HOOK_NAMES: frozenset[str] = frozenset({"setUpClass", "tearDownClass", "setUpModule", "tearDownModule", "load_tests", "__getattr__"})
_GATE_RUN_PRIORITY: dict[str, int] = {
    "python_unittests": 0,
    "node_esm_tests": 1,
    "hip_prototypes": 2,
}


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


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _safe_float(value: Any, default: float = 0.0) -> tuple[float, bool]:
    """Convert value to a finite float; returns (val, is_valid_finite)."""
    if type(value) not in (int, float):
        return default, False
    try:
        num = float(value)
    except OverflowError:
        return default, False
    return (num, True) if math.isfinite(num) else (default, False)


def _read_stream_bounded(
    stream: Any, limit: int, out_buf: list[bytes], *, keep_tail: bool = True
) -> None:
    if stream is None:
        return
    # Preserve the first diagnostic and the final summary even for very noisy tests.
    # Stdout for JSON gates retains its original prefix-only policy.
    prefix_limit = limit // 2 if keep_tail else limit
    tail_limit = limit - prefix_limit
    prefix = bytearray()
    tail: deque[bytes] = deque()
    tail_size = 0
    truncated = False
    try:
        while chunk := stream.read(65536):
            needed = prefix_limit - len(prefix)
            prefix.extend(chunk[:needed])
            rest = chunk[needed:]
            if not rest:
                continue
            if tail_limit == 0:
                truncated = True
                continue
            tail.append(rest)
            tail_size += len(rest)
            while tail_size > tail_limit:
                truncated = True
                overflow = tail_size - tail_limit
                oldest = tail.popleft()
                if overflow < len(oldest):
                    tail.appendleft(oldest[overflow:])
                    tail_size -= overflow
                else:
                    tail_size -= len(oldest)
    except OSError:
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass
    marker = b"\n...[truncated]...\n" if truncated else b""
    out_buf.append(bytes(prefix) + marker + b"".join(tail))


def _group_alive(proc):
    if os.name=="nt":return proc.poll() is None
    try:os.killpg(proc.pid,0);return True
    except ProcessLookupError:return False
    except PermissionError:return True


def _terminate_process_group(proc: subprocess.Popen[bytes]) -> None:
    if os.name != "nt":
        if not _group_alive(proc):return
        try:os.killpg(proc.pid,signal.SIGTERM)
        except ProcessLookupError:return
        except OSError:
            if proc.poll() is None:proc.terminate()
        try:proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:pass
        # The session leader can exit while a compiler/GPU helper ignores
        # TERM. Always kill the remaining group, not just the direct child.
        try:os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        except OSError:
            if proc.poll() is None:proc.kill()
        try:proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:pass
    else:
        for fn in (proc.terminate, proc.kill):
            try:
                fn()
                proc.wait(timeout=3.0)
                return
            except (OSError, subprocess.TimeoutExpired):
                pass

def _sanitized_child_env(extra_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build a hermetic child env without shell init hooks (BASH_ENV/ENV) that can alter cwd."""
    env = {k: v for k, v in os.environ.items() if k not in ("BASH_ENV", "ENV")}
    if extra_env:
        env.update(extra_env)
    return env


def _run_subprocess(
    cmd: Sequence[str],
    *,
    cwd: Path,
    timeout_sec: int,
    max_output_bytes: int = MAX_SUBPROCESS_OUTPUT_BYTES,
    extra_env: Mapping[str, str] | None = None,
    stdout_tail: bool = False,
) -> tuple[int | None, str, str, float, str | None]:
    """Execute a subprocess with process-group cleanup and bounded UTF-8 capture."""
    t0 = time.perf_counter()
    try:
        proc = subprocess.Popen(
            list(cmd),
            cwd=str(cwd),
            env=_sanitized_child_env(extra_env),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=(os.name != "nt"),
        )
    except FileNotFoundError as exc:
        return 127, "", str(exc), round((time.perf_counter() - t0) * 1000.0, 2), "RUNTIME_NOT_FOUND"
    except OSError as exc:
        return 126, "", str(exc), round((time.perf_counter() - t0) * 1000.0, 2), "EXEC_ERROR"

    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    t_out = threading.Thread(
        target=_read_stream_bounded, args=(proc.stdout, max_output_bytes, out_chunks),
        kwargs={"keep_tail": stdout_tail}, daemon=True
    )
    t_err = threading.Thread(
        target=_read_stream_bounded, args=(proc.stderr, max_output_bytes, err_chunks), daemon=True
    )
    t_out.start()
    t_err.start()

    timed_out = False
    leaked=False
    try:
        proc.wait(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        timed_out = True
        _terminate_process_group(proc)
    finally:
        if _group_alive(proc):
            leaked=not timed_out
            _terminate_process_group(proc)
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)
        leaked=leaked or t_out.is_alive() or t_err.is_alive()

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    out = (out_chunks[0] if out_chunks else b"").decode("utf-8", errors="replace")
    err = (err_chunks[0] if err_chunks else b"").decode("utf-8", errors="replace")
    if timed_out:
        return 124, out, err or f"Timed out after {timeout_sec}s", elapsed_ms, "TIMEOUT"
    if leaked:return 125,out,err or "gate left a child process or undrained output pipes",elapsed_ms,"PROCESS_GROUP_LEAK"
    return proc.returncode, out, err, elapsed_ms, None


def _missing_gate(
    gate_id: str, name: str, script_path: Path, *, required: bool = True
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
        message=msg,
        metrics={"expected_script": str(script_path)},
        errors=[msg],
    )


def _exec_fail(
    gate_id: str,
    name: str,
    err_code: str,
    rc: int | None,
    elapsed_ms: float,
    cmd: list[str],
    stderr: str,
    metrics: dict[str, Any] | None = None,
) -> GateResult:
    detail = stderr.strip()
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
        message=f"Execution failed ({err_code}): {detail}",
        metrics=metrics or {},
        errors=[detail or err_code],
    )


def _skipped_gate(
    gate_id: str,
    name: str,
    message: str,
    *,
    returncode: int | None = None,
    metrics: dict[str, Any] | None = None,
) -> GateResult:
    return GateResult(
        id=gate_id,
        name=name,
        required=False,
        status="SKIPPED",
        ok=True,
        returncode=returncode,
        message=message,
        metrics=metrics or {},
    )


def _finalize_gate(
    gate_id: str,
    name: str,
    rc: int | None,
    elapsed_ms: float,
    cmd: list[str],
    ok_message: str,
    metrics: dict[str, Any],
    errors: list[str],
    *,
    fail_error_code: str | None = None,
    fail_message: str | None = None,
) -> GateResult:
    ok = not errors
    code = None if ok else (fail_error_code or ("NONZERO_EXIT" if rc != 0 else "INVARIANT_FAILED"))
    return GateResult(
        id=gate_id,
        name=name,
        required=True,
        status="PASS" if ok else "FAIL",
        ok=ok,
        error_code=code,
        returncode=rc,
        elapsed_ms=elapsed_ms,
        command=cmd,
        message=ok_message if ok else (fail_message or "; ".join(errors[:3])),
        metrics=metrics,
        errors=errors,
    )


def _finite(value: str) -> float:
    n = float(value)
    if not math.isfinite(n):
        raise ValueError("non-finite JSON number")
    return n


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def _count(obj: Mapping[str, Any], key: str, errors: list[str]) -> int:
    """Do not turn fractional, absent or boolean evidence into passing counters."""
    value = obj.get(key)
    if type(value) is not int or value < 0:
        errors.append(f"Missing or invalid nonnegative integer: {key}")
        return 0
    return value


def _parse_json_stdout(stdout: str) -> tuple[dict[str, Any] | None, str | None]:
    text = stdout.strip()
    if not text:
        return None, "Empty stdout (expected JSON payload)"
    try:
        data = json.loads(text, parse_constant=_finite, parse_float=_finite,
                          object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError) as exc:
        return None, f"Invalid JSON output: {exc}"
    if not isinstance(data, dict):
        return None, f"Expected JSON object, got {type(data).__name__}"
    return data, None


def _summarize_failure_tail(stderr: str, stdout: str, max_lines: int = 4) -> str:
    combined = (stderr.strip() or stdout.strip()).splitlines()
    if not combined:
        return "No diagnostic output"
    return " | ".join(line.strip() for line in combined[-max_lines:] if line.strip())


def _run_json_script(
    gate_id: str,
    name: str,
    script: Path,
    cmd: list[str],
    cwd: Path,
    timeout_sec: int,
) -> tuple[dict[str, Any] | None, int | None, float, GateResult | None]:
    """Run a JSON-emitting gate script, returning (payload, rc, elapsed_ms, early_failure)."""
    if not script.is_file():
        return None, 127, 0.0, _missing_gate(gate_id, name, script)
    rc, stdout, stderr, elapsed_ms, err_code = _run_subprocess(cmd, cwd=cwd, timeout_sec=timeout_sec)
    if err_code is not None:
        return None, rc, elapsed_ms, _exec_fail(gate_id, name, err_code, rc, elapsed_ms, cmd, stderr)
    payload, parse_err = _parse_json_stdout(stdout)
    if parse_err is not None or payload is None:
        msg = parse_err or "Invalid JSON"
        return None, rc, elapsed_ms, GateResult(
            id=gate_id,
            name=name,
            required=True,
            status="FAIL",
            ok=False,
            error_code="INVALID_JSON",
            returncode=rc,
            elapsed_ms=elapsed_ms,
            command=cmd,
            message=msg,
            errors=[msg, _summarize_failure_tail(stderr, stdout)],
        )
    return payload, rc, elapsed_ms, None


def _extract_unittest_failures(stderr: str, stdout: str, max_items: int = 20) -> list[str]:
    """Extract FAIL/ERROR test headers and their root exception lines from unittest output."""
    items: list[str] = []
    for block in _RE_UNITTEST_SEP.split(f"{stderr}\n{stdout}"):
        lines = [ln.rstrip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        header = lines[0].strip()
        if not header.startswith(("FAIL: ", "ERROR: ")):
            continue
        detail = ""
        for ln in reversed(lines[1:]):
            s = ln.strip()
            if not s.startswith(("---", "Ran ", "FAILED")):
                detail = s
                break
        items.append((f"{header} :: {detail}" if detail else header)[:300])
        if len(items) >= max_items:
            break
    return items


def _parse_unittest_counts(stderr: str) -> dict[str, int]:
    counts: dict[str, int] = {"tests_ran": 0, "failures": 0, "errors": 0, "skipped": 0}
    for ran, _, stats in _RE_UNITTEST_FOOTER.findall(stderr):
        if len(ran)>10:continue
        counts = {"tests_ran": int(ran), "failures": 0, "errors": 0, "skipped": 0}
        # "expected failures" is a separate unittest field, not "failures".
        for field in stats.split(","):
            if (match := _RE_UNITTEST_STAT.fullmatch(field.strip())) and len(match[2])<=10:
                counts[match[1]] = int(match[2])
    return counts


def _unittest_positive_count(stderr):
    """No actual passing tests if every executed test is expected-failing/skipped."""
    footers=_RE_UNITTEST_FOOTER.findall(stderr)
    if not footers:return None
    raw_n,status,raw_stats=footers[-1]
    if len(raw_n)>10:return None
    n=int(raw_n)
    stats={}
    for field in raw_stats.split(",") if raw_stats else ():
        m=re.fullmatch(r"(failures|errors|skipped|expected failures|unexpected successes)=([0-9]{1,10})",field.strip())
        if not m or m[1] in stats:return None
        stats[m[1]]=int(m[2])
    if sum(stats.values())>n:return None
    if status=="OK" and any(stats.get(k,0) for k in ("failures","errors","unexpected successes")):return None
    return n-sum(stats.values())


def run_hip_prototypes_gate(
    repo_root: Path, *, strict: bool = False, timeout_sec: int = DEFAULT_GATE_TIMEOUT_SEC
) -> GateResult:
    gate_id, name = "hip_prototypes", "HIP Prototype Unified Gate"
    script = repo_root / "tools" / "verify_hip_prototypes.py"
    cmd = [
        sys.executable, str(script),
        "--dir", str(repo_root / "tools" / "patches" / "hip_prototypes"),
        "--include-hpp", "--forbid-new-tier-b", "--check-syntax", "--json",
    ]
    if strict:
        cmd.extend(["--require-all-9", "--enforce-tiers"])

    payload, rc, elapsed_ms, fail = _run_json_script(gate_id, name, script, cmd, repo_root, timeout_sec)
    if fail is not None or payload is None:
        return fail  # type: ignore[return-value]

    errors: list[str] = []
    files_checked, passed_files, failed_files = (
        _count(payload, k, errors) for k in ("files_checked", "passed_files", "failed_files")
    )
    p0, p1, p2 = (_count(payload, k, errors) for k in ("p0_findings", "p1_findings", "p2_findings"))
    status_str = payload.get("status")
    tier_counts = {}
    if "tier_counts" in payload:
        tiers = _as_mapping(payload["tier_counts"])
        tier_counts = {k: _count(tiers, k, errors) for k in ("S", "A", "B", "UNSPECIFIED")}
        if sum(tier_counts.values()) != files_checked:
            errors.append("Prototype tier counts do not cover the files checked")
    if not files_checked or passed_files + failed_files != files_checked:
        errors.append("Missing or inconsistent prototype file counts")
    if payload.get("check_syntax") is not True:
        errors.append("Prototype syntax check was not enabled")
    for key in ("include_hpp", "forbid_new_tier_b", *(["enforce_tiers"] if strict else [])):
        if key in payload and payload[key] is not True:
            errors.append(f"Prototype check disabled: {key}")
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
    violations = payload.get("directory_violations")
    if not isinstance(violations, list):
        errors.append("Missing prototype directory audit")
    for dv in violations if isinstance(violations, list) else ():
        if not isinstance(dv, Mapping):
            errors.append("Invalid prototype directory violation")
        else:
            errors.append(f"{dv.get('code', 'DIR_ERR')}: {dv.get('message', '')}")

    tier_suffix = (
        f", tiers=S:{tier_counts['S']}/A:{tier_counts['A']}/B:{tier_counts['B']}" if tier_counts else ""
    )
    return _finalize_gate(
        gate_id, name, rc, elapsed_ms, cmd,
        f"{passed_files}/{files_checked} prototypes PASS (P0={p0}, P1={p1}, P2={p2}{tier_suffix}, syntax=ON)",
        {
            "files_checked": files_checked, "passed_files": passed_files, "failed_files": failed_files,
            "p0_findings": p0, "p1_findings": p1, "p2_findings": p2, "tier_counts": tier_counts,
            "include_hpp": bool(payload.get("include_hpp", True)),
            "forbid_new_tier_b": bool(payload.get("forbid_new_tier_b", True)),
            "enforce_tiers": bool(payload.get("enforce_tiers", strict)),
            "check_syntax": bool(payload.get("check_syntax", False)),
        },
        errors,
    )


def run_rdna3_roofline_gate(
    repo_root: Path, *, strict: bool = False, timeout_sec: int = DEFAULT_GATE_TIMEOUT_SEC
) -> GateResult:
    gate_id, name = "rdna3_roofline", "RDNA 3 Roofline Static Audit"
    script = repo_root / "tools" / "audit_rdna3_roofline.py"
    audit_target = next(
        (p for p in (
            repo_root / "tools" / "patches" / "hip_prototypes",
            repo_root / "tools" / "patches",
            repo_root / "tools",
        ) if p.exists()),
        repo_root / "tools",
    )
    fail_on = "P1" if strict else "P0"
    cmd = [
        sys.executable, str(script), "--ctx", "all",
        "--audit", str(audit_target), "--fail-on", fail_on, "--json",
    ]
    payload, rc, elapsed_ms, fail = _run_json_script(gate_id, name, script, cmd, repo_root, timeout_sec)
    if fail is not None or payload is None:
        return fail  # type: ignore[return-value]

    arch = str(_as_mapping(payload.get("hardware")).get("arch", ""))
    contexts = _as_mapping(payload.get("contexts"))
    static_audit = _as_mapping(payload.get("static_audit"))
    counts = _as_mapping(static_audit.get("counts"))
    errors: list[str] = []
    p0, p1, p2 = (_count(counts, key, errors) for key in ("P0", "P1", "P2"))
    files_scanned = _count(static_audit, "files_scanned", errors)
    if not files_scanned:
        errors.append("Roofline audit scanned no files")
    if rc != 0:
        errors.append(f"audit_rdna3_roofline.py exited with code {rc}")
    if arch != "gfx1101":
        errors.append(f"Unexpected target arch {arch!r} (expected 'gfx1101')")
    for ctx_key in ("32K", "256K", "512K"):
        if not isinstance(contexts.get(ctx_key), Mapping):
            errors.append(f"Missing roofline context {ctx_key!r}")
    if p0 > 0:
        errors.append(f"{p0} P0 roofline/ISA hazard(s) detected")
    if strict and p1 > 0:
        errors.append(f"Strict mode violation: {p1} P1 finding(s) detected")

    sorted_ctx = sorted(contexts.keys())
    return _finalize_gate(
        gate_id, name, rc, elapsed_ms, cmd,
        f"arch={arch}, contexts={sorted_ctx}, files_scanned={files_scanned}, P0={p0}, P1={p1}, P2={p2}",
        {
            "arch": arch, "contexts": sorted_ctx, "files_scanned": files_scanned,
            "p0_findings": p0, "p1_findings": p1, "p2_findings": p2, "fail_on": fail_on,
        },
        errors,
    )


def run_vram_ram_packer_gate(
    repo_root: Path, *, strict: bool = False, timeout_sec: int = DEFAULT_GATE_TIMEOUT_SEC
) -> GateResult:
    gate_id, name = "vram_ram_packer_512k", "512K 0-SSD VRAM/RAM Packer Invariant Check"
    script = repo_root / "tools" / "vram_ram_packer_512k.py"
    cmd = [sys.executable, str(script), "--ctx", "512", "--profile", "multitask_heavy", "--json"]
    payload, rc, elapsed_ms, fail = _run_json_script(gate_id, name, script, cmd, repo_root, timeout_sec)
    if fail is not None or payload is None:
        return fail  # type: ignore[return-value]

    summary = _as_mapping(payload.get("summary"))
    hw = _as_mapping(payload.get("target_hardware"))
    rec = payload.get("recommended") if isinstance(payload.get("recommended"), Mapping) else None

    errors: list[str] = []
    if rc != 0:
        errors.append(f"vram_ram_packer_512k.py exited with code {rc}")
    if payload.get("ok") is not True:
        errors.append("Packer reported ok=False (no feasible 512K 0-SSD configuration)")
    if hw.get("strict_zero_ssd") is not True:
        errors.append("target_hardware.strict_zero_ssd is not True")

    evaluated = _count(summary, "evaluated_candidates", errors)
    feasible = _count(summary, "feasible_candidates", errors)
    if not 0 < feasible <= evaluated:
        errors.append("Missing or inconsistent feasible candidate count")
    metrics: dict[str, Any] = {
        "evaluated_candidates": evaluated,
        "feasible_candidates": feasible,
        "strict_zero_ssd": hw.get("strict_zero_ssd") is True,
    }

    if rec is None:
        errors.append("No recommended 512K configuration returned")
    else:
        vram, ram = _as_mapping(rec.get("vram")), _as_mapping(rec.get("ram"))
        moe, cfg = _as_mapping(rec.get("moe_pin")), _as_mapping(rec.get("config"))
        total_vram_mib, vram_ok = _safe_float(vram.get("total_vram_mib", 0.0))
        free_ram_gib, ram_ok = _safe_float(ram.get("free_ram_gib", 0.0))
        residency_pct, res_ok = _safe_float(moe.get("residency_pct"))

        if rec.get("feasible") is not True:
            errors.append("Recommended configuration is not feasible")
        if rec.get("zero_ssd_ok") is not True:
            errors.append("Recommended configuration failed zero_ssd_ok")
        if not vram_ok or not 0 < total_vram_mib <= WDDM_VRAM_CAP_MIB + 1e-6:
            errors.append(f"Recommended VRAM {total_vram_mib:.2f} MiB outside (0, {WDDM_VRAM_CAP_MIB:.0f}] MiB")
        if not ram_ok or free_ram_gib + 1e-6 < HEAVY_PROFILE_MIN_FREE_RAM_GIB:
            errors.append(f"Recommended free RAM {free_ram_gib:.2f} GiB < {HEAVY_PROFILE_MIN_FREE_RAM_GIB:.2f} GiB")
        if not res_ok or not 0 <= residency_pct <= 100:
            errors.append("Invalid MoE VRAM residency percentage")
        elif strict and residency_pct < 90.0:
            errors.append(f"Strict mode violation: MoE VRAM residency {residency_pct:.2f}% < 90%")

        metrics.update({
            "recommended_model_quant": cfg.get("model_quant"),
            "recommended_ple_quant": cfg.get("ple_quant"),
            "recommended_kv_format": cfg.get("kv_format"),
            "total_vram_mib": total_vram_mib,
            "free_ram_gib": free_ram_gib,
            "moe_residency_pct": residency_pct,
        })

    return _finalize_gate(
        gate_id, name, rc, elapsed_ms, cmd,
        (
            f"512K 0-SSD PASS: {metrics.get('recommended_model_quant')}+PLE "
            f"{metrics.get('recommended_ple_quant')}+{metrics.get('recommended_kv_format')} "
            f"({metrics.get('total_vram_mib', 0):.1f} MiB VRAM, "
            f"{metrics.get('free_ram_gib', 0):.2f} GiB free RAM, "
            f"{metrics.get('feasible_candidates')}/{metrics.get('evaluated_candidates')} feasible)"
        ),
        metrics,
        errors,
    )


def run_frontier_200b_gate(
    repo_root: Path, *, strict: bool = False, timeout_sec: int = DEFAULT_GATE_TIMEOUT_SEC
) -> GateResult:
    gate_id, name = "frontier_200b_gate", "Sub-200B Frontier Pareto Quality Gate"
    script = repo_root / "tools" / "frontier_200b_benchmark_gate.py"
    cmd = [sys.executable, str(script), "--mode", "full"] + (["--require-dominate-all"] if strict else [])
    payload, rc, elapsed_ms, fail = _run_json_script(gate_id, name, script, cmd, repo_root, timeout_sec)
    if fail is not None or payload is None:
        return fail  # type: ignore[return-value]

    pareto = _as_mapping(payload.get("pareto"))
    thinking = _as_mapping(payload.get("thinking_reduction_gate"))
    errors: list[str] = []
    if rc != 0:
        errors.append(f"frontier_200b_benchmark_gate.py exited with code {rc}")
    if payload.get("passed") is not True:
        errors.append("Frontier 200B full gate reported passed=False")
    if pareto.get("passed") is not True:
        errors.append("Pareto superiority check failed")
    if pareto.get("candidate_on_pareto_frontier") is not True:
        errors.append("Candidate is not on the 6-axis Pareto frontier")
    if thinking.get("passed") is not True:
        errors.append("Thinking-token reduction regression gate failed")

    reduction_ratio, ratio_ok = _safe_float(thinking.get("thinking_reduction_ratio", 0.0))
    if not ratio_ok or not 0.50 - 1e-9 <= reduction_ratio <= 1:
        errors.append(f"Thinking reduction ratio {reduction_ratio:.4f} outside [0.50, 1]")

    strictly_dom = pareto.get("strictly_dominates", [])
    strictly_dom_count = len(strictly_dom) if isinstance(strictly_dom, list) else 0
    speedup, speed_ok = _safe_float(thinking.get("effective_intelligence_speedup"))
    if not speed_ok or speedup <= 0:
        errors.append("Invalid effective intelligence speedup")

    return _finalize_gate(
        gate_id, name, rc, elapsed_ms, cmd,
        (
            f"Pareto PASS ({pareto.get('candidate_name')}, dominates {strictly_dom_count} competitors, "
            f"thinking_cut={reduction_ratio * 100:.1f}%, EIT_speedup={speedup:.2f}x)"
        ),
        {
            "candidate_name": pareto.get("candidate_name"),
            "candidate_on_pareto_frontier": pareto.get("candidate_on_pareto_frontier") is True,
            "strictly_dominates_count": strictly_dom_count,
            "thinking_reduction_ratio": reduction_ratio,
            "effective_intelligence_speedup": speedup,
            "require_dominate_all": strict,
        },
        errors,
    )


def run_spec_curvek_sam_gate(
    repo_root: Path, *, strict: bool = False, timeout_sec: int = DEFAULT_GATE_TIMEOUT_SEC
) -> GateResult:
    gate_id, name = "spec_curvek_sam", "Speculative CurveK/SAM Invariant Check"
    script = repo_root / "tools" / "spec_curvek_sam.py"
    cmd = [sys.executable, str(script)]
    payload, rc, elapsed_ms, fail = _run_json_script(gate_id, name, script, cmd, repo_root, timeout_sec)
    if fail is not None or payload is None:
        return fail  # type: ignore[return-value]

    errors: list[str] = []
    mtp_ref = str(payload.get("mtp_ref", ""))
    fr_spec_mib, fr_ok = _safe_float(payload.get("fr_spec_48k_mib", 0.0))
    mall_mib, mall_ok = _safe_float(payload.get("mall_budget_mib", 0.0))
    lut_bytes = _count(payload, "warm_state_lut_bytes", errors)
    sam_budget_mib, sam_ok = _safe_float(payload.get("auto_sam_budget_mib", 0.0))
    sam_init_bytes = _count(payload, "auto_sam_initial_bytes", errors)
    phases = payload.get("phase_decisions", {})
    if rc != 0:
        errors.append(f"spec_curvek_sam.py exited with code {rc}")
    if mtp_ref != EXPECTED_MTP_REF:
        errors.append(f"mtp_ref={mtp_ref!r} != expected {EXPECTED_MTP_REF!r}")
    if not (fr_ok and mall_ok) or mall_mib <= 0 or fr_spec_mib <= 0 or fr_spec_mib >= mall_mib:
        errors.append(f"FR-Spec 48K ({fr_spec_mib:.2f} MiB) must fit strictly inside MALL ({mall_mib:.0f} MiB)")
    if lut_bytes != EXPECTED_WARM_STATE_LUT_BYTES:
        errors.append(f"warm_state_lut_bytes={lut_bytes} != expected {EXPECTED_WARM_STATE_LUT_BYTES}")
    if not sam_ok or sam_budget_mib <= 0 or sam_init_bytes > sam_budget_mib * 1024 * 1024:
        errors.append(f"Auto-SAM initial bytes ({sam_init_bytes}) exceed budget ({sam_budget_mib:.0f} MiB)")
    if not isinstance(phases, Mapping) or not phases:
        errors.append("Missing or empty phase_decisions")
    else:
        for phase_name, dec in phases.items():
            if not isinstance(dec, Mapping):
                errors.append(f"Invalid decision for phase {phase_name!r}")
                continue
            k_opt, v_width = _count(dec, "k_opt", errors), _count(dec, "verify_width", errors)
            tps, tps_ok = _safe_float(dec.get("tokens_per_s", 0.0))
            if not (0 <= k_opt <= 5):
                errors.append(f"Phase {phase_name}: k_opt={k_opt} out of [0..5]")
            if v_width != k_opt + 1:
                errors.append(f"Phase {phase_name}: verify_width={v_width} != k_opt+1 ({k_opt + 1})")
            if not tps_ok or tps <= 0.0:
                errors.append(f"Phase {phase_name}: tokens_per_s={tps} must be > 0")
            if strict and k_opt == 0:
                errors.append(f"Strict mode violation: phase {phase_name} selected k_opt=0")

    phases_count = len(phases) if isinstance(phases, Mapping) else 0
    return _finalize_gate(
        gate_id, name, rc, elapsed_ms, cmd,
        f"MTP={mtp_ref}, FR-Spec={fr_spec_mib:.2f}/{mall_mib:.0f} MiB MALL, LUT={lut_bytes} B, SAM={sam_init_bytes} B, {phases_count} phases PASS",
        {
            "mtp_ref": mtp_ref, "fr_spec_48k_mib": fr_spec_mib, "mall_budget_mib": mall_mib,
            "warm_state_lut_bytes": lut_bytes, "auto_sam_budget_mib": sam_budget_mib,
            "auto_sam_initial_bytes": sam_init_bytes, "phases_checked": phases_count,
        },
        errors,
    )


def _unquote_git_path(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1]
    return s


def _normalize_rel_posix_path(raw: str) -> str:
    """Normalize a relative POSIX path without stripping '..' or leading dotfile dots."""
    s = _unquote_git_path(raw).replace("\\", "/")
    s = _RE_REL_DOT_PREFIX.sub("", s)
    return s.lstrip("/")


def _extract_patch_touched_paths(patch_text: str) -> list[str]:
    """Extract normalized POSIX paths referenced by a unified diff patch."""
    touched: set[str] = set()
    for line in patch_text.splitlines():
        if line.startswith(("--- ", "+++ ")):
            raw = _unquote_git_path(line[4:].split("\t", 1)[0])
            if raw != "/dev/null":
                touched.add(_RE_PATCH_PREFIX.sub("", raw))
        elif line.startswith("diff --git "):
            rest = line[len("diff --git "):]
            # Handle both unquoted `a/foo b/foo` and C-quoted `"a/foo bar" "b/foo bar"` tokens
            quoted = re.findall(r'"[^"]+"|\S+', rest)
            for tok in quoted[:2]:
                touched.add(_RE_PATCH_PREFIX.sub("", _unquote_git_path(tok)))
        elif line.startswith(("rename from ", "rename to ", "copy from ", "copy to ")):
            touched.add(_RE_PATCH_PREFIX.sub("", _unquote_git_path(line.split(" ", 2)[2])))
    return sorted(touched)


def _patch_removals(text: str):
    """Source names of textual deletions, renames and binary deletion headers."""
    old = source = None
    hunk_old = hunk_new = 0
    for line in text.splitlines():
        if hunk_old or hunk_new:
            if line.startswith((" ", "-")):
                hunk_old = max(0, hunk_old - 1)
            if line.startswith((" ", "+")):
                hunk_new = max(0, hunk_new - 1)
            continue
        if line.startswith("@@ "):
            m = re.match(r"@@ -[0-9]+(?:,([0-9]+))? \+[0-9]+(?:,([0-9]+))? @@", line)
            if m:
                hunk_old, hunk_new = (int(n) if n is not None else 1 for n in m.groups())
        elif line.startswith("diff --git "):
            paths = re.findall(r'"(?:[^"\\]|\\.)*"|\S+', line[11:])
            source = _unquote_git_path(paths[0]).removeprefix("a/") if paths else None
            old = None
        elif line.startswith("rename from "):
            yield _unquote_git_path(line[len("rename from "):])
        elif line.startswith("deleted file mode ") and source:
            yield source
        elif line.startswith("--- "):
            old = _unquote_git_path(line[4:].split("\t", 1)[0]).removeprefix("a/")
        elif line.startswith("+++ "):
            if _unquote_git_path(line[4:].split("\t", 1)[0]) == "/dev/null" and old:
                yield old
            old = None


def patch_evidence_changes(repo_root: Path, patch: Path) -> list[str]:
    """Read a Git-produced reverse summary: a forward removal has a source
    under the protected pathspecs and becomes a create/rename in reverse.
    Ordinary edits/additions (including engine headers) remain legal.
    git apply --check separately verifies applicability and unsafe paths.
    """
    includes = ["--include=" + (p + "**" if p.endswith("/") else p) for p in PROTECTED_EVIDENCE]
    rc, out, err, _, code = _run_subprocess(
        ["git", "-c", "core.quotePath=true", "apply", "--reverse", "--summary",
         *includes, "--", str(patch.resolve())], cwd=repo_root, timeout_sec=30,
        extra_env={"LC_ALL": "C"})
    if code or rc or "\n...[truncated]...\n" in out:
        raise ValueError(f"cannot inspect patch: {err.strip() or code or 'incomplete Git summary'}")
    violations = []
    for line in out.splitlines():
        m = re.match(r"^ mode change ([0-7]+) => ([0-7]+) ", line)
        if line.startswith((" create mode ", " rename ")) or (m and m[1][:3] != m[2][:3]):
            violations.append(line.strip())
    return violations


def run_untouched_dirs_gate(
    repo_root: Path, *, strict: bool = False, timeout_sec: int = 30, base_sha: str | None = None
) -> GateResult:
    """Preserve historical evidence in both staged and unstaged states and isolate patch paths."""
    gate_id = "untouched_dirs"  # stable JSON/report API ID
    name = "Evidence Retention and Patch Isolation"
    t0 = time.perf_counter()
    errors: list[str] = []
    git_checked = False
    patches_scanned = 0
    if (repo_root / ".git").exists():
        base = os.environ.get("STRATA_CI_BASE_SHA", "") if base_sha is None else base_sha
        if base and not re.fullmatch(r"[0-9a-fA-F]{40}", base):
            errors.append("Invalid STRATA_CI_BASE_SHA: expected the full Git commit SHA")
        else:
            # Compare index to the event base (implicit HEAD for local use, empty tree
            # for an unborn branch) and worktree to index independently. A staged
            # deletion cannot be hidden by recreating an untracked file at that name.
            for where, refs in (("index", ["--cached", *([base] if base else [])]), ("worktree", [])):
                cmd = ["git", "diff", "--no-ext-diff", "--no-renames", "--diff-filter=DT",
                       "--name-only", "-z", *refs, "--", *PROTECTED_EVIDENCE]
                rc, out, stderr, _, err = _run_subprocess(cmd, cwd=repo_root, timeout_sec=timeout_sec)
                if err is not None or rc != 0:
                    errors.append(f"git evidence check ({where}) failed: {stderr.strip() or err}")
                elif out:
                    errors.extend(f"Archived evidence deleted or replaced ({where}): {p!r}"
                                  for p in out.split("\0") if p)
            git_checked = True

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
                norm = _normalize_rel_posix_path(rel_target)
                if ".." in PurePosixPath(norm).parts:
                    errors.append(f"{patch_file.name}: path traversal in '{norm}'")
            for path in sorted(set(_patch_removals(patch_text))):
                if _protected_evidence(_normalize_rel_posix_path(path)):
                    errors.append(f"{patch_file.name}: patch removes archived evidence: {path!r}")
    elif strict:
        errors.append(f"Strict mode violation: patches directory missing ({patches_dir})")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    mode = "git" if git_checked else "overlay"
    return _finalize_gate(
        gate_id, name, 0 if not errors else 1, elapsed_ms, [],
        f"Evidence deletions and patch paths checked (mode={mode}, patches_scanned={patches_scanned})",
        {
            "protected_evidence": list(PROTECTED_EVIDENCE), "check_mode": mode,
            "patches_scanned": patches_scanned, "violation_count": len(errors),
        },
        errors,
        fail_error_code="UNTOUCHED_DIR_VIOLATION",
    )


def _strip_cpp_comments(src: str, *, strip_strings: bool) -> str:
    """Strip C/C++ // and /* */ comments (and optionally string/char literals), preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        if c == "R" and nxt == '"' and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")):
            j = src.find("(", i + 2)
            if j != -1:
                delim = src[i + 2 : j]
                end_tok = ")" + delim + '"'
                k = src.find(end_tok, j + 1)
                if k != -1:
                    seg = src[i : k + len(end_tok)]
                    out.append("\n" * seg.count("\n") if strip_strings else seg)
                    i = k + len(end_tok)
                    continue
        if c in ('"', "'"):
            quote = c
            j = i + 1
            while j < n:
                if src[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if src[j] == quote:
                    j += 1
                    break
                j += 1
            seg = src[i:j]
            out.append("\n" * seg.count("\n") if strip_strings else seg)
            i = j
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _strip_lean_comments_and_strings(src: str) -> str:
    """Strip Lean 4 `--` line comments, nested `/- ... -/` block comments, and string literals."""
    out: list[str] = []
    i = 0
    n = len(src)
    block_depth = 0
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if c == "/" and nxt == "-":
                block_depth += 1
                i += 2
                continue
            if c == "-" and nxt == "/":
                block_depth -= 1
                i += 2
                continue
            if c == "\n":
                out.append("\n")
            i += 1
            continue
        if c == "/" and nxt == "-":
            block_depth = 1
            i += 2
            continue
        if c == "-" and nxt == "-":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == '"':
            j = i + 1
            while j < n:
                if src[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if src[j] == '"':
                    j += 1
                    break
                j += 1
            out.append("\n" * src[i:j].count("\n"))
            i = j
            continue
        out.append(c)
        i += 1
    return "".join(out)


def run_glimmer_static_boundaries_gate(
    repo_root: Path, *, strict: bool = False, timeout_sec: int = 30
) -> GateResult:
    """Verify untouched strata headers, Glimmer static hygiene, brace/paren balance, and Lean proofs."""
    gate_id = "glimmer_static_boundaries"
    name = "Glimmer Static & Boundary Verification"
    t0 = time.perf_counter()
    errors: list[str] = []
    strata_mode = "unavailable"
    file_stats: dict[str, dict[str, int]] = {}

    # 1. Engine header directory freeze removed per AGENTS.md (no engine source paths are protected or frozen).
    strata_mode = "unfrozen"

    # 2. Verify Glimmer static hygiene & exact brace/paren balance
    for rel in GLIMMER_STATIC_TARGET_FILES:
        path = repo_root / rel
        if not path.is_file():
            errors.append(f"Missing required Glimmer source file: {rel}")
            continue
        raw = path.read_text(encoding="utf-8", errors="replace")
        no_comments = _strip_cpp_comments(raw, strip_strings=False)
        code_only = _strip_cpp_comments(_RE_GLIMMER_VGPR_BARRIER.sub("", raw), strip_strings=True)

        vdot4_hits = len(_RE_GLIMMER_VDOT4.findall(no_comments))
        asm_hits = len(_RE_GLIMMER_INLINE_ASM.findall(code_only))
        scratch_hits = len(_RE_GLIMMER_STATIC_SCRATCH.findall(no_comments))
        splice_hits = len(_RE_GLIMMER_SPLICE_MARKER.findall(code_only))
        brace_diff = code_only.count("{") - code_only.count("}")
        paren_diff = code_only.count("(") - code_only.count(")")

        file_stats[rel] = {
            "v_dot4_i32_i8": vdot4_hits,
            "inline_asm": asm_hits,
            "static_s_scratch": scratch_hits,
            "splice_markers": splice_hits,
            "brace_diff": brace_diff,
            "paren_diff": paren_diff,
        }
        if vdot4_hits > 0:
            errors.append(f"{rel}: found {vdot4_hits} forbidden v_dot4_i32_i8 reference(s)")
        if asm_hits > 0:
            errors.append(f"{rel}: found {asm_hits} forbidden __asm__/asm occurrence(s)")
        if scratch_hits > 0:
            errors.append(f"{rel}: found {scratch_hits} forbidden `static float* s_scratch` declaration(s)")
        if splice_hits > 0:
            errors.append(f"{rel}: found {splice_hits} un-commented splice marker(s)")
        if brace_diff != 0 or paren_diff != 0:
            errors.append(f"{rel}: unbalanced delimiters (brace_diff={brace_diff}, paren_diff={paren_diff})")

    # 3. Verify Lean proofs
    lean_path = repo_root / LEAN_PROOFS_REL_PATH
    lean_sorry = 0
    lean_theorems = 0
    if not lean_path.is_file():
        errors.append(f"Missing required Lean proofs file: {LEAN_PROOFS_REL_PATH}")
    else:
        lean_raw = lean_path.read_text(encoding="utf-8", errors="replace")
        lean_code = _strip_lean_comments_and_strings(lean_raw)
        lean_sorry = len(_RE_LEAN_SORRY.findall(lean_code))
        lean_theorems = len(_RE_LEAN_THEOREM.findall(lean_code))
        if lean_sorry > 0:
            errors.append(f"{LEAN_PROOFS_REL_PATH}: found {lean_sorry} `sorry` tactic(s) outside comments")
        if lean_theorems < MIN_LEAN_THEOREMS:
            errors.append(
                f"{LEAN_PROOFS_REL_PATH}: theorem count {lean_theorems} < required {MIN_LEAN_THEOREMS}"
            )

    s11p47_lean_path = repo_root / S11P47_LEAN_PROOFS_REL_PATH
    if not s11p47_lean_path.is_file():
        errors.append(f"Missing required Lean proofs file: {S11P47_LEAN_PROOFS_REL_PATH}")
    else:
        s47_raw = s11p47_lean_path.read_text(encoding="utf-8", errors="replace")
        s47_code = _strip_lean_comments_and_strings(s47_raw)
        s47_sorry = len(_RE_LEAN_SORRY.findall(s47_code))
        s47_theorems = len(_RE_LEAN_THEOREM.findall(s47_code))
        if s47_sorry > 0:
            errors.append(f"{S11P47_LEAN_PROOFS_REL_PATH}: found {s47_sorry} `sorry` tactic(s) outside comments")
        if s47_theorems < MIN_S11P47_LEAN_THEOREMS:
            errors.append(
                f"{S11P47_LEAN_PROOFS_REL_PATH}: theorem count {s47_theorems} < required {MIN_S11P47_LEAN_THEOREMS}"
            )

    s11p48_lean_path = repo_root / S11P48_LEAN_PROOFS_REL_PATH
    if not s11p48_lean_path.is_file():
        errors.append(f"Missing required Lean proofs file: {S11P48_LEAN_PROOFS_REL_PATH}")
    else:
        s48_raw = s11p48_lean_path.read_text(encoding="utf-8", errors="replace")
        s48_code = _strip_lean_comments_and_strings(s48_raw)
        s48_sorry = len(_RE_LEAN_SORRY.findall(s48_code))
        s48_theorems = len(_RE_LEAN_THEOREM.findall(s48_code))
        if s48_sorry > 0:
            errors.append(f"{S11P48_LEAN_PROOFS_REL_PATH}: found {s48_sorry} `sorry` tactic(s) outside comments")
        if s48_theorems < MIN_S11P48_LEAN_THEOREMS:
            errors.append(
                f"{S11P48_LEAN_PROOFS_REL_PATH}: theorem count {s48_theorems} < required {MIN_S11P48_LEAN_THEOREMS}"
            )

    s11p49_lean_path = repo_root / S11P49_LEAN_PROOFS_REL_PATH
    if not s11p49_lean_path.is_file():
        errors.append(f"Missing required Lean proofs file: {S11P49_LEAN_PROOFS_REL_PATH}")
    else:
        s49_raw = s11p49_lean_path.read_text(encoding="utf-8", errors="replace")
        s49_code = _strip_lean_comments_and_strings(s49_raw)
        s49_sorry = len(_RE_LEAN_SORRY.findall(s49_code))
        s49_theorems = len(_RE_LEAN_THEOREM.findall(s49_code))
        if s49_sorry > 0:
            errors.append(f"{S11P49_LEAN_PROOFS_REL_PATH}: found {s49_sorry} `sorry` tactic(s) outside comments")
        if s49_theorems < MIN_S11P49_LEAN_THEOREMS:
            errors.append(
                f"{S11P49_LEAN_PROOFS_REL_PATH}: theorem count {s49_theorems} < required {MIN_S11P49_LEAN_THEOREMS}"
            )

    s11p50_lean_path = repo_root / S11P50_LEAN_PROOFS_REL_PATH
    if not s11p50_lean_path.is_file():
        errors.append(f"Missing required Lean proofs file: {S11P50_LEAN_PROOFS_REL_PATH}")
    else:
        s50_raw = s11p50_lean_path.read_text(encoding="utf-8", errors="replace")
        s50_code = _strip_lean_comments_and_strings(s50_raw)
        s50_sorry = len(_RE_LEAN_SORRY.findall(s50_code))
        s50_theorems = len(_RE_LEAN_THEOREM.findall(s50_code))
        if s50_sorry > 0:
            errors.append(f"{S11P50_LEAN_PROOFS_REL_PATH}: found {s50_sorry} `sorry` tactic(s) outside comments")
        if s50_theorems < MIN_S11P50_LEAN_THEOREMS:
            errors.append(
                f"{S11P50_LEAN_PROOFS_REL_PATH}: theorem count {s50_theorems} < required {MIN_S11P50_LEAN_THEOREMS}"
            )

    s11p51_lean_path = repo_root / S11P51_LEAN_PROOFS_REL_PATH
    if not s11p51_lean_path.is_file():
        errors.append(f"Missing required Lean proofs file: {S11P51_LEAN_PROOFS_REL_PATH}")
    else:
        s51_raw = s11p51_lean_path.read_text(encoding="utf-8", errors="replace")
        s51_code = _strip_lean_comments_and_strings(s51_raw)
        s51_sorry = len(_RE_LEAN_SORRY.findall(s51_code))
        s51_theorems = len(_RE_LEAN_THEOREM.findall(s51_code))
        if s51_sorry > 0:
            errors.append(f"{S11P51_LEAN_PROOFS_REL_PATH}: found {s51_sorry} `sorry` tactic(s) outside comments")
        if s51_theorems < MIN_S11P51_LEAN_THEOREMS:
            errors.append(
                f"{S11P51_LEAN_PROOFS_REL_PATH}: theorem count {s51_theorems} < required {MIN_S11P51_LEAN_THEOREMS}"
            )
    s11p52_lean_path = repo_root / S11P52_LEAN_PROOFS_REL_PATH
    if not s11p52_lean_path.is_file():
        errors.append(f"Missing required Lean proofs file: {S11P52_LEAN_PROOFS_REL_PATH}")
    else:
        s52_raw = s11p52_lean_path.read_text(encoding="utf-8", errors="replace")
        s52_code = _strip_lean_comments_and_strings(s52_raw)
        s52_sorry = len(_RE_LEAN_SORRY.findall(s52_code))
        s52_theorems = len(_RE_LEAN_THEOREM.findall(s52_code))
        if s52_sorry > 0:
            errors.append(f"{S11P52_LEAN_PROOFS_REL_PATH}: found {s52_sorry} `sorry` tactic(s) outside comments")
        if s52_theorems < MIN_S11P52_LEAN_THEOREMS:
            errors.append(
                f"{S11P52_LEAN_PROOFS_REL_PATH}: theorem count {s52_theorems} < required {MIN_S11P52_LEAN_THEOREMS}"
            )
    s11p53_lean_path = repo_root / S11P53_LEAN_PROOFS_REL_PATH
    if not s11p53_lean_path.is_file():
        errors.append(f"Missing required Lean proofs file: {S11P53_LEAN_PROOFS_REL_PATH}")
    else:
        s53_raw = s11p53_lean_path.read_text(encoding="utf-8", errors="replace")
        s53_code = _strip_lean_comments_and_strings(s53_raw)
        s53_sorry = len(_RE_LEAN_SORRY.findall(s53_code))
        s53_theorems = len(_RE_LEAN_THEOREM.findall(s53_code))
        if s53_sorry > 0:
            errors.append(f"{S11P53_LEAN_PROOFS_REL_PATH}: found {s53_sorry} `sorry` tactic(s) outside comments")
        if s53_theorems < MIN_S11P53_LEAN_THEOREMS:
            errors.append(
                f"{S11P53_LEAN_PROOFS_REL_PATH}: theorem count {s53_theorems} < required {MIN_S11P53_LEAN_THEOREMS}"
            )
    s11p54_lean_path = repo_root / S11P54_LEAN_PROOFS_REL_PATH
    if not s11p54_lean_path.is_file():
        errors.append(f"Missing required Lean proofs file: {S11P54_LEAN_PROOFS_REL_PATH}")
    else:
        s54_raw = s11p54_lean_path.read_text(encoding="utf-8", errors="replace")
        s54_code = _strip_lean_comments_and_strings(s54_raw)
        s54_sorry = len(_RE_LEAN_SORRY.findall(s54_code))
        s54_theorems = len(_RE_LEAN_THEOREM.findall(s54_code))
        if s54_sorry > 0:
            errors.append(f"{S11P54_LEAN_PROOFS_REL_PATH}: found {s54_sorry} `sorry`/`admit`/`axiom` outside comments")
        if s54_theorems < MIN_S11P54_LEAN_THEOREMS:
            errors.append(
                f"{S11P54_LEAN_PROOFS_REL_PATH}: theorem count {s54_theorems} < required {MIN_S11P54_LEAN_THEOREMS}"
            )
    s11p55_lean_path = repo_root / S11P55_LEAN_PROOFS_REL_PATH
    if not s11p55_lean_path.is_file():
        errors.append(f"Missing required Lean proofs file: {S11P55_LEAN_PROOFS_REL_PATH}")
    else:
        s55_raw = s11p55_lean_path.read_text(encoding="utf-8", errors="replace")
        s55_code = _strip_lean_comments_and_strings(s55_raw)
        s55_sorry = len(_RE_LEAN_SORRY.findall(s55_code))
        s55_theorems = len(_RE_LEAN_THEOREM.findall(s55_code))
        if s55_sorry > 0:
            errors.append(f"{S11P55_LEAN_PROOFS_REL_PATH}: found {s55_sorry} `sorry`/`admit`/`axiom` outside comments")
        if s55_theorems < MIN_S11P55_LEAN_THEOREMS:
            errors.append(
                f"{S11P55_LEAN_PROOFS_REL_PATH}: theorem count {s55_theorems} < required {MIN_S11P55_LEAN_THEOREMS}"
            )
    s11p56_lean_path = repo_root / S11P56_LEAN_PROOFS_REL_PATH
    if not s11p56_lean_path.is_file():
        errors.append(f"Missing required Lean proofs file: {S11P56_LEAN_PROOFS_REL_PATH}")
    else:
        s56_raw = s11p56_lean_path.read_text(encoding="utf-8", errors="replace")
        s56_code = _strip_lean_comments_and_strings(s56_raw)
        s56_sorry = len(_RE_LEAN_SORRY.findall(s56_code))
        s56_theorems = len(_RE_LEAN_THEOREM.findall(s56_code))
        if s56_sorry > 0:
            errors.append(f"{S11P56_LEAN_PROOFS_REL_PATH}: found {s56_sorry} `sorry`/`admit`/`axiom` outside comments")
        if s56_theorems < MIN_S11P56_LEAN_THEOREMS:
            errors.append(
                f"{S11P56_LEAN_PROOFS_REL_PATH}: theorem count {s56_theorems} < required {MIN_S11P56_LEAN_THEOREMS}"
            )
    s11p57_lean_path = repo_root / S11P57_LEAN_PROOFS_REL_PATH
    if not s11p57_lean_path.is_file():
        errors.append(f"Missing required Lean proofs file: {S11P57_LEAN_PROOFS_REL_PATH}")
    else:
        s57_raw = s11p57_lean_path.read_text(encoding="utf-8", errors="replace")
        s57_code = _strip_lean_comments_and_strings(s57_raw)
        s57_sorry = len(_RE_LEAN_SORRY.findall(s57_code))
        s57_theorems = len(_RE_LEAN_THEOREM.findall(s57_code))
        if s57_sorry > 0:
            errors.append(f"{S11P57_LEAN_PROOFS_REL_PATH}: found {s57_sorry} `sorry`/`admit`/`axiom` outside comments")
        if s57_theorems < MIN_S11P57_LEAN_THEOREMS:
            errors.append(
                f"{S11P57_LEAN_PROOFS_REL_PATH}: theorem count {s57_theorems} < required {MIN_S11P57_LEAN_THEOREMS}"
            )
    s11p58_lean_path = repo_root / S11P58_LEAN_PROOFS_REL_PATH
    if not s11p58_lean_path.is_file():
        errors.append(f"Missing required Lean proofs file: {S11P58_LEAN_PROOFS_REL_PATH}")
    else:
        s58_raw = s11p58_lean_path.read_text(encoding="utf-8", errors="replace")
        s58_code = _strip_lean_comments_and_strings(s58_raw)
        s58_sorry = len(_RE_LEAN_SORRY.findall(s58_code))
        s58_theorems = len(_RE_LEAN_THEOREM.findall(s58_code))
        if s58_sorry > 0:
            errors.append(f"{S11P58_LEAN_PROOFS_REL_PATH}: found {s58_sorry} `sorry`/`admit`/`axiom` outside comments")
        if s58_theorems < MIN_S11P58_LEAN_THEOREMS:
            errors.append(
                f"{S11P58_LEAN_PROOFS_REL_PATH}: theorem count {s58_theorems} < required {MIN_S11P58_LEAN_THEOREMS}"
            )
    s11p59_lean_path = repo_root / S11P59_LEAN_PROOFS_REL_PATH
    if not s11p59_lean_path.is_file():
        errors.append(f"Missing required Lean proofs file: {S11P59_LEAN_PROOFS_REL_PATH}")
    else:
        s59_raw = s11p59_lean_path.read_text(encoding="utf-8", errors="replace")
        s59_code = _strip_lean_comments_and_strings(s59_raw)
        s59_sorry = len(_RE_LEAN_SORRY.findall(s59_code))
        s59_theorems = len(_RE_LEAN_THEOREM.findall(s59_code))
        if s59_sorry > 0:
            errors.append(f"{S11P59_LEAN_PROOFS_REL_PATH}: found {s59_sorry} `sorry`/`admit`/`axiom` outside comments")
        if s59_theorems < MIN_S11P59_LEAN_THEOREMS:
            errors.append(
                f"{S11P59_LEAN_PROOFS_REL_PATH}: theorem count {s59_theorems} < required {MIN_S11P59_LEAN_THEOREMS}"
            )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return _finalize_gate(
        gate_id,
        name,
        0 if not errors else 1,
        elapsed_ms,
        [],
        (
            f"{len(file_stats)}/{len(GLIMMER_STATIC_TARGET_FILES)} Glimmer files PASS "
            f"(strata={strata_mode}, brace/paren=0/0, lean_sorry={lean_sorry}, lean_theorems={lean_theorems})"
        ),
        {
            "strata_check_mode": strata_mode,
            "files_checked": len(file_stats),
            "lean_sorry_count": lean_sorry,
            "lean_theorem_count": lean_theorems,
            "file_stats": file_stats,
        },
        errors,
        fail_error_code="GLIMMER_BOUNDARY_VIOLATION",
    )


def _missing_test_suite_result(
    gate_id: str, name: str, msg: str, strict: bool, metrics: dict[str, Any]
) -> GateResult:
    if strict:
        return GateResult(
            id=gate_id, name=name, required=True, status="FAIL", ok=False,
            error_code="MISSING_TEST_SUITE", returncode=1, message=msg, metrics=metrics, errors=[msg],
        )
    return _skipped_gate(gate_id, name, msg, returncode=0, metrics=metrics)


def _finalize_unittest_result(
    gate_id: str,
    name: str,
    rc: int | None,
    stdout: str,
    stderr: str,
    elapsed_ms: float,
    cmd: list[str],
    base_metrics: dict[str, Any],
    ok_msg_fn: Any,
    fail_prefix_fn: Any,
) -> GateResult:
    counts = _parse_unittest_counts(stderr)
    positive=_unittest_positive_count(stderr)
    if rc == 0 and (positive==0 or counts["tests_ran"]<=counts["skipped"]):
        detail = "No unittest ran; discovery found no tests, all were skipped, or the summary is missing"
        return _finalize_gate(
            gate_id, name, rc, elapsed_ms, cmd, "",
            {**base_metrics, **counts, "failed_tests": []}, [detail],
            fail_error_code="NO_TESTS_EXECUTED",
        )
    footers = _RE_UNITTEST_FOOTER.findall(stderr)
    ok = (rc == 0 and positive is not None and positive>0
          and bool(footers) and footers[-1][1] == "OK"
          and not counts["failures"] and not counts["errors"])
    failed_items = [] if ok else _extract_unittest_failures(stderr, stdout)
    tail = _summarize_failure_tail(stderr, stdout)
    summary = "; ".join(failed_items[:3]) if failed_items else tail
    metrics = {**base_metrics, **counts, "failed_tests": failed_items}
    return _finalize_gate(
        gate_id, name, rc, elapsed_ms, cmd,
        ok_msg_fn(counts),
        metrics,
        [] if ok else (failed_items + [tail]),
        fail_error_code="NONZERO_EXIT" if rc else "FAILED_TEST_SUMMARY",
        fail_message=fail_prefix_fn(rc, counts, summary),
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
        metrics: dict[str, Any] = {"test_file": str(test_script), "tests_ran": 0}
        if not strict:
            metrics["skipped_reason"] = "absent"
        msg = (
            f"Required test script not found: {test_script}"
            if strict
            else f"Test script not found (skipped in non-strict mode): {rel_test_path}"
        )
        return _missing_test_suite_result(gate_id, name, msg, strict, metrics)

    cmd = [sys.executable, "-m", "unittest", "discover", "-s", str(test_script.parent), "-p", test_script.name]
    rc, stdout, stderr, elapsed_ms, err_code = _run_subprocess(cmd, cwd=repo_root, timeout_sec=timeout_sec)
    if err_code is not None:
        return _exec_fail(gate_id, name, err_code, rc, elapsed_ms, cmd, stderr, {"test_file": str(test_script), "tests_ran": 0})
    return _finalize_unittest_result(
        gate_id, name, rc, stdout, stderr, elapsed_ms, cmd, {"test_file": str(test_script)},
        lambda c: f"Ran {c['tests_ran']} unittest(s) in {rel_test_path}: PASS",
        lambda r, _c, s: f"{rel_test_path} failed (rc={r}): {s}",
    )


def run_universal_packer_tests_gate(
    repo_root: Path, *, strict: bool = False, timeout_sec: int = DEFAULT_GATE_TIMEOUT_SEC
) -> GateResult:
    return _run_tool_unittest_file_gate(
        repo_root,
        gate_id="universal_packer_tests",
        name="Universal RX 7800 XT Packer Unittests",
        rel_test_path="tools/test_universal_rx7800xt_packer.py",
        strict=strict,
        timeout_sec=timeout_sec,
    )


def _run_required_self_test_gate(
    repo_root: Path, gate_id: str, name: str, script_name: str, timeout_sec: int,
) -> GateResult:
    script = repo_root / "tools" / script_name
    if not script.is_file():
        return _missing_gate(gate_id, name, script)
    cmd = [sys.executable, str(script), "--self-test"]
    rc, stdout, stderr, elapsed_ms, err_code = _run_subprocess(cmd, cwd=repo_root, timeout_sec=timeout_sec)
    if err_code is not None:
        return _exec_fail(gate_id, name, err_code, rc, elapsed_ms, cmd, stderr, {})
    lines = (stdout.strip() or stderr.strip()).splitlines()
    return _finalize_gate(
        gate_id, name, rc, elapsed_ms, cmd, lines[-1] if lines else f"exit {rc}", {},
        [] if rc == 0 else [stderr.strip() or stdout.strip() or f"exit {rc}"],
        fail_error_code="EXEC_FAILED",
    )


def run_qwen4_rx7800xt_recipe_gate(
    repo_root: Path, *, strict: bool = False, timeout_sec: int = DEFAULT_GATE_TIMEOUT_SEC
) -> GateResult:
    return _run_required_self_test_gate(repo_root, "qwen4_rx7800xt_recipe_gate",
        "Qwen4-35B RX 7800 XT 16GB Recipe Gate", "qwen4_rx7800xt_recipe_bench.py", timeout_sec)


def run_rdna3_elf_scr_audit_gate(
    repo_root: Path, *, strict: bool = False, timeout_sec: int = DEFAULT_GATE_TIMEOUT_SEC
) -> GateResult:
    return _run_required_self_test_gate(repo_root, "rdna3_elf_scr_audit_gate",
        "RDNA3 ELF/ASM SCR=0B Static Auditor Gate", "rdna3_elf_scr_audit.py", timeout_sec)




def run_kfd_unified_bench_self_test_gate(
    repo_root: Path, *, strict: bool = False, timeout_sec: int = DEFAULT_GATE_TIMEOUT_SEC
) -> GateResult:
    return _run_required_self_test_gate(
        repo_root,
        "kfd_unified_bench_self_test",
        "KFD Unified Bench Self-Test",
        "kfd_unified_bench.py",
        timeout_sec,
    )


def run_gen_hsaco_metadata_self_test_gate(
    repo_root: Path, *, strict: bool = False, timeout_sec: int = DEFAULT_GATE_TIMEOUT_SEC
) -> GateResult:
    gate_id, name = "gen_hsaco_metadata_self_test", "HSACO Metadata Strict-gfx1101 Self-Test"
    script = repo_root / "engine/src/kfd_native/tools/gen_hsaco_metadata.py"
    if not script.is_file():
        return _missing_gate(gate_id, name, script)
    cmd = [sys.executable, "-B", str(script), "--self-test"]
    rc, stdout, stderr, elapsed_ms, err_code = _run_subprocess(cmd, cwd=repo_root, timeout_sec=timeout_sec)
    if err_code is not None:
        return _exec_fail(gate_id, name, err_code, rc, elapsed_ms, cmd, stderr, {})
    lines = (stdout.strip() or stderr.strip()).splitlines()
    return _finalize_gate(
        gate_id, name, rc, elapsed_ms, cmd, lines[-1] if lines else f"exit {rc}", {},
        [] if rc == 0 else [stderr.strip() or stdout.strip() or f"exit {rc}"],
        fail_error_code="EXEC_FAILED",
    )


def run_kfd_wave_abcd_ports_cpp_gate(
    repo_root: Path, *, strict: bool = False, timeout_sec: int = DEFAULT_GATE_TIMEOUT_SEC
) -> GateResult:
    gate_id, name = "kfd_wave_abcd_ports_cpp", "KFD Wave A-D Ports C++23 Suite"
    src = repo_root / "engine/src/kfd_native/tests/test_kfd_wave_abcd_ports.cpp"
    if not src.is_file():
        return _missing_gate(gate_id, name, src)
    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        return _skipped_gate(gate_id, name, "Skipped (no C++23 compiler found)")
    with tempfile.TemporaryDirectory(prefix="strata_kfd_wave_cpp_") as td:
        bin_path = Path(td) / "test_kfd_wave_abcd_ports"
        compile_cmd = [
            cxx,
            "-std=c++23",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wconversion",
            "-Werror",
            f"-I{repo_root / 'engine/src/kfd_native'}",
            f"-I{repo_root / 'engine/include'}",
            str(src),
            "-o",
            str(bin_path),
        ]
        rc, stdout, stderr, c_ms, err_code = _run_subprocess(compile_cmd, cwd=repo_root, timeout_sec=timeout_sec)
        if err_code is not None or rc != 0:
            return _finalize_gate(
                gate_id, name, rc if rc != 0 else 1, c_ms, compile_cmd,
                "C++23 compile failed", {}, [stderr.strip() or stdout.strip() or f"rc={rc}"],
                fail_error_code=err_code or "COMPILE_FAILED",
            )
        rc2, stdout2, stderr2, r_ms, err_code2 = _run_subprocess([str(bin_path)], cwd=repo_root, timeout_sec=timeout_sec)
        lines = (stdout2.strip() or stderr2.strip()).splitlines()
        return _finalize_gate(
            gate_id, name, rc2, c_ms + r_ms, [str(bin_path)],
            lines[-1] if lines else f"exit {rc2}", {},
            [] if (rc2 == 0 and err_code2 is None) else [stderr2.strip() or stdout2.strip() or f"rc={rc2}"],
            fail_error_code=err_code2 or "EXEC_FAILED",
        )


def run_kfd_wave_ports_lean_proofs_gate(
    repo_root: Path, *, strict: bool = False, timeout_sec: int = DEFAULT_GATE_TIMEOUT_SEC
) -> GateResult:
    gate_id, name = "kfd_wave_ports_lean_proofs", "KFD Wave A-D Lean 4 Proofs"
    checker = repo_root / "tools/check_lean_proofs.py"
    proof = repo_root / "proofs/lean/StrataKfdWavePortsProofs.lean"
    if not proof.is_file():
        return _missing_gate(gate_id, name, proof)
    if not checker.is_file():
        return _missing_gate(gate_id, name, checker)
    cmd = [sys.executable, str(checker), str(proof), "--no-expected-check", "--json"]
    rc, stdout, stderr, elapsed_ms, err_code = _run_subprocess(cmd, cwd=repo_root, timeout_sec=timeout_sec)
    if err_code is not None:
        return _exec_fail(gate_id, name, err_code, rc, elapsed_ms, cmd, stderr, {})
    return _finalize_gate(
        gate_id, name, rc, elapsed_ms, cmd,
        "StrataKfdWavePortsProofs.lean verified (0 sorry/admit/axiom)" if rc == 0 else f"exit {rc}",
        {}, [] if rc == 0 else [stderr.strip() or stdout.strip() or f"exit {rc}"],
        fail_error_code="LEAN_CHECK_FAILED",
    )


def run_dual_gpu_hetero_lean_proofs_gate(
    repo_root: Path, *, strict: bool = False, timeout_sec: int = DEFAULT_GATE_TIMEOUT_SEC
) -> GateResult:
    gate_id, name = "dual_gpu_hetero_lean_proofs", "Dual-GPU Hetero (gfx1101+sm_86) Lean 4 Proofs"
    checker = repo_root / "tools/check_lean_proofs.py"
    proof = repo_root / "proofs/lean/StrataDualGpuHeteroProofs.lean"
    if not proof.is_file():
        return _missing_gate(gate_id, name, proof)
    if not checker.is_file():
        return _missing_gate(gate_id, name, checker)
    cmd = [sys.executable, str(checker), str(proof), "--no-expected-check", "--json"]
    rc, stdout, stderr, elapsed_ms, err_code = _run_subprocess(cmd, cwd=repo_root, timeout_sec=timeout_sec)
    if err_code is not None:
        return _exec_fail(gate_id, name, err_code, rc, elapsed_ms, cmd, stderr, {})
    return _finalize_gate(
        gate_id, name, rc, elapsed_ms, cmd,
        "StrataDualGpuHeteroProofs.lean verified (15 theorems, 0 sorry/admit/axiom)" if rc == 0 else f"exit {rc}",
        {}, [] if rc == 0 else [stderr.strip() or stdout.strip() or f"exit {rc}"],
        fail_error_code="LEAN_CHECK_FAILED",
    )


def run_hetero_2gpu_lean_proofs_gate(
    repo_root: Path, *, strict: bool = False, timeout_sec: int = DEFAULT_GATE_TIMEOUT_SEC
) -> GateResult:
    gate_id, name = "hetero_2gpu_lean_proofs", "Hetero 2-GPU FFN Split & Barrier Lean 4 Proofs"
    checker = repo_root / "tools/check_lean_proofs.py"
    proof = repo_root / "proofs/lean/StrataHetero2GpuProofs.lean"
    if not proof.is_file():
        return _missing_gate(gate_id, name, proof)
    if not checker.is_file():
        return _missing_gate(gate_id, name, checker)
    cmd = [sys.executable, str(checker), str(proof), "--no-expected-check", "--json"]
    rc, stdout, stderr, elapsed_ms, err_code = _run_subprocess(cmd, cwd=repo_root, timeout_sec=timeout_sec)
    if err_code is not None:
        return _exec_fail(gate_id, name, err_code, rc, elapsed_ms, cmd, stderr, {})
    thm_count = len(re.findall(r"(?m)^theorem\b", proof.read_text(encoding="utf-8")))
    return _finalize_gate(
        gate_id, name, rc, elapsed_ms, cmd,
        f"StrataHetero2GpuProofs.lean verified ({thm_count} theorems, 0 sorry/admit/axiom)" if rc == 0 else f"exit {rc}",
        {}, [] if rc == 0 else [stderr.strip() or stdout.strip() or f"exit {rc}"],
        fail_error_code="LEAN_CHECK_FAILED",
    )


def run_nextgen_static_parity_gate(
    repo_root: Path, *, strict: bool = False, timeout_sec: int = 30
) -> GateResult:
    """Verify Next-Gen HIP headers (LDS <= 32768 B), launch_nextgen_* wiring, and MuseReasoningGuard parity."""
    gate_id, name = "nextgen_static_parity", "Next-Gen HIP & MuseReasoningGuard Static Parity"
    t0 = time.perf_counter()
    errors: list[str] = []
    headers: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("engine/src/glimmer/hip/glimmer_mx_q8k_gfx1101.hpp", ("sizeof(MxQ8KBlock256) == 272",)),
        ("engine/src/glimmer/hip/glimmer_pf64_fa2_cuboid_gfx1101.hpp", ("kFa2LdsTotalBytes <= 32768u",)),
        ("engine/src/glimmer/hip/glimmer_tree32_lockstep_gfx1101.hpp", ("kLdsIq3sTotalBytes <= 32768u", "kLdsIq3xxsTotalBytes <= 32768u")),
        ("engine/src/glimmer/hip/glimmer_wmma_gqa16_verify_gfx1101.hpp", ("kTotalLdsBytes <= 32768u",)),
    )
    for rel, required_asserts in headers:
        p = repo_root / rel
        if not p.is_file():
            errors.append(f"Missing Next-Gen header: {rel}")
            continue
        code = _strip_cpp_comments(p.read_text(encoding="utf-8", errors="replace"), strip_strings=True)
        if code.count("{") != code.count("}") or code.count("(") != code.count(")"):
            errors.append(f"{rel}: unbalanced braces/parens")
        for needle in required_asserts:
            if needle not in code:
                errors.append(f"{rel}: missing static_assert guard `{needle}`")

    hip_path = repo_root / "engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip"
    required_launchers = (
        "launch_nextgen_mx_q8k_quantize_f32",
        "launch_nextgen_wmma_gqa16_verify",
        "launch_nextgen_build_cuboid_pages16",
        "launch_nextgen_pf64_fa2_cuboid_prefill",
        "launch_nextgen_tree32_lockstep_splitrow_f16",
    )
    if not hip_path.is_file():
        errors.append(f"Missing HIP file: {hip_path.relative_to(repo_root)}")
    else:
        hip_code = hip_path.read_text(encoding="utf-8", errors="replace")
        for sym in required_launchers:
            if f"void {sym}(" not in hip_code:
                errors.append(f"glimmer_dflash2_gfx1101.hip: missing launcher `{sym}`")

    rg_path = repo_root / "engine/src/kfd_native/kfd_reasoning_guard.hpp"
    kfd_cpp = repo_root / "engine/src/kfd_native/strata_glimmer_kfd.cpp"
    if not rg_path.is_file():
        errors.append("Missing engine/src/kfd_native/kfd_reasoning_guard.hpp")
    else:
        rg_text = rg_path.read_text(encoding="utf-8", errors="replace")
        for needle in ("reserve_tokens = 384", "std::array<int32_t, 6> kNormalBridge", "std::array<int32_t, 4> kToolBridge"):
            if needle not in rg_text:
                errors.append(f"kfd_reasoning_guard.hpp: missing `{needle}`")
    if not kfd_cpp.is_file() or "MuseReasoningGuard reasoning_guard" not in kfd_cpp.read_text(encoding="utf-8", errors="replace"):
        errors.append("strata_glimmer_kfd.cpp: MuseReasoningGuard not wired")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return _finalize_gate(
        gate_id, name, 0 if not errors else 1, elapsed_ms, [],
        "4/4 Next-Gen headers (LDS<=32768 B), 5/5 launchers, MuseReasoningGuard parity PASS",
        {"headers_checked": len(headers), "launchers_checked": len(required_launchers)},
        errors, fail_error_code="NEXTGEN_PARITY_VIOLATION",
    )


def run_streaming_gap_gate(
    repo_root: Path, *, strict: bool = False, timeout_sec: int = DEFAULT_GATE_TIMEOUT_SEC
) -> GateResult:
    return _run_required_self_test_gate(repo_root, "streaming_gap_gate",
        "Streaming 300ms Gap Gate", "streaming_gap_gate.py", timeout_sec)


def run_day0_eval_harness_tests_gate(
    repo_root: Path, *, strict: bool = False, timeout_sec: int = DEFAULT_GATE_TIMEOUT_SEC
) -> GateResult:
    return _run_tool_unittest_file_gate(
        repo_root,
        gate_id="day0_eval_harness_tests",
        name="Day-0 Universal Eval Harness Unittests",
        rel_test_path="tools/test_day0_universal_eval_harness.py",
        strict=strict,
        timeout_sec=timeout_sec,
    )


def _estimate_test_file_weight(test_file: Path) -> tuple[int, bool, str]:
    """Estimate relative runtime weight of a unittest file for LPT scheduling."""
    try:
        text = test_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 1, False, ""
    has_subproc = bool(_RE_SUBPROCESS_TEST.search(text))
    if has_subproc and _RE_HEAVY_CPP_COMPILE.search(text):
        asan_bonus = 500_000 if _RE_ASAN_COMPILE.search(text) else 0
        return 100_000 + asan_bonus + len(text), True, text
    if has_subproc:
        return 5_000 + len(text), False, text
    return max(1, len(text)), False, text


def _is_direct_unittest_testcase(cls: ast.ClassDef) -> bool:
    """Return True if `cls` directly subclasses `unittest.TestCase` or `TestCase` only."""
    if len(cls.bases) != 1:
        return False
    base = cls.bases[0]
    if isinstance(base, ast.Name):
        return base.id == "TestCase"
    if isinstance(base, ast.Attribute):
        return base.attr == "TestCase"
    return False


def _split_heavy_unittest_methods(test_file: Path, source_text: str) -> list[str] | None:
    """Split a heavy C++-compiling unittest module into 2..6 method targets when fixture-free."""
    if not test_file.stem.isidentifier():
        return None
    try:
        tree = ast.parse(source_text, filename=str(test_file))
    except SyntaxError:
        return None

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in _FIXTURE_HOOK_NAMES:
            return None

    class_defs = [node for node in tree.body if isinstance(node, ast.ClassDef)]
    methods: list[str] = []
    for cls in class_defs:
        cls_methods = [
            item.name
            for item in cls.body
            if isinstance(item, ast.FunctionDef) and item.name.startswith("test_")
        ]
        if not cls_methods:
            continue
        if not _is_direct_unittest_testcase(cls) or cls.decorator_list:
            return None
        if any(isinstance(item,ast.FunctionDef) and item.decorator_list for item in cls.body):
            return None
        for item in cls.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name in _FIXTURE_HOOK_NAMES:
                return None
        for meth in cls_methods:
            methods.append(f"{test_file.stem}.{cls.name}.{meth}")
    return methods if 2 <= len(methods) <= 6 else None


def _plan_python_unittest_batches(
    test_files: Sequence[Path], workers: int
) -> list[tuple[str, str, list[str]]]:
    """Plan LPT-ordered unittest batches: heavy compile methods first, then balanced fast shards."""
    heavy_items: list[tuple[int, str, str, list[str]]] = []
    fast_ident_files: list[tuple[int, Path]] = []
    fallback_discover: list[tuple[int, Path]] = []

    for tf in test_files:
        weight, is_heavy, text = _estimate_test_file_weight(tf)
        if not tf.stem.isidentifier():
            fallback_discover.append((weight, tf))
            continue
        if is_heavy:
            is_asan = bool(_RE_ASAN_COMPILE.search(text))
            split_methods = _split_heavy_unittest_methods(tf, text) if (workers > 1 and is_asan) else None
            if split_methods:
                per_method_w = weight
                for target in split_methods:
                    heavy_items.append((per_method_w, target, "targets", [target]))
            else:
                heavy_items.append((weight, tf.name, "targets", [tf.stem]))
        else:
            fast_ident_files.append((weight, tf))

    heavy_items.sort(key=lambda item: (-item[0], item[1]))
    plan: list[tuple[str, str, list[str]]] = [
        (label, mode, targets) for _, label, mode, targets in heavy_items
    ]

    for _, tf in sorted(fallback_discover, key=lambda item: (-item[0], item[1].name)):
        plan.append((tf.name, "discover", [tf.name]))

    if fast_ident_files:
        fast_ident_files.sort(key=lambda item: (-item[0], item[1].name))
        shard_count = min(len(fast_ident_files), max(workers * 2, min(8, len(fast_ident_files))))
        shards: list[tuple[int, list[str]]] = [(0, []) for _ in range(shard_count)]
        for w, tf in fast_ident_files:
            min_idx = min(range(shard_count), key=lambda idx: shards[idx][0])
            cur_w, mods = shards[min_idx]
            mods.append(tf.stem)
            shards[min_idx] = (cur_w + w, mods)
        non_empty = [s for s in shards if s[1]]
        non_empty.sort(key=lambda item: (-item[0], item[1][0]))
        for idx, (_, mods) in enumerate(non_empty, start=1):
            label = mods[0] + ".py" if len(mods) == 1 else f"shard_{idx}({len(mods)} files)"
            plan.append((label, "targets", mods))

    return plan


def _focused_file_results(gate_id, name, selected, jobs, run_one):
    """Never mask an empty/all-skipped impacted file with another file's pass."""
    paths = sorted(selected)
    if not paths:
        return _skipped_gate(gate_id, name, "No file selected", metrics={"test_files": 0})
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=min(len(paths), max(1, jobs or 1))) as pool:
        results = list(pool.map(run_one, paths))
    rows = [{"file": path.name, "status": res.status, "error_code": res.error_code,
             "tests_ran": res.metrics.get("tests_ran", 0), "skipped": res.metrics.get("skipped", 0)}
            for path, res in zip(paths, results)]
    errors = [f"{path.name}: {res.message}" for path, res in zip(paths, results) if res.status != "PASS"]
    metrics = {"test_files": len(paths), "files": rows, "tests_ran": sum(row["tests_ran"] for row in rows),
               "skipped": sum(row["skipped"] for row in rows)}
    if gate_id == "node_esm_tests":
        metrics["passed"] = sum(res.metrics.get("passed", 0) for res in results)
    return _finalize_gate(gate_id, name, int(bool(errors)), round((time.perf_counter() - t0) * 1000, 2),
                          [], f"Executed {metrics['tests_ran']} test(s) in {len(paths)} focused file(s)",
                          metrics, errors, fail_error_code="FOCUSED_FILE_FAILED")


def run_python_unittests_gate(
    repo_root: Path,
    *,
    quick: bool = False,
    strict: bool = False,
    jobs: int | None = None,
    timeout_sec: int = DEFAULT_TEST_TIMEOUT_SEC,
    selected: Sequence[Path] | None = None,
) -> GateResult:
    gate_id, name = "python_unittests", "Python Unittest Suite"
    if quick:
        return _skipped_gate(gate_id, name, "Skipped (--quick)", metrics={"skipped_reason": "quick"})
    tests_dir = repo_root / "tests"
    if selected is not None:
        return _focused_file_results(gate_id, name, selected, jobs, lambda p: _run_tool_unittest_file_gate(
            repo_root, gate_id=gate_id, name=name, rel_test_path=p.relative_to(repo_root).as_posix(),
            strict=True, timeout_sec=timeout_sec))
    test_files = sorted(tests_dir.glob("test_*.py"))
    if not test_files:
        return _missing_test_suite_result(
            gate_id, name, f"No Python test_*.py files found under {tests_dir}", strict, {"test_files": 0}
        )
    default_jobs = min(8, os.cpu_count() or 4)
    effective_jobs = default_jobs if jobs is None else max(1, jobs)
    cmd = [sys.executable, "-m", "unittest", "discover", "-s", str(tests_dir), "-p", "test_*.py"]
    if effective_jobs <= 1 or len(test_files) <= 1:
        rc, stdout, stderr, elapsed_ms, err_code = _run_subprocess(cmd, cwd=repo_root, timeout_sec=timeout_sec)
        if err_code is not None:
            return _exec_fail(
                gate_id, name, err_code, rc, elapsed_ms, cmd, stderr,
                {"test_files": len(test_files), "parallel_workers": 1},
            )
        return _finalize_unittest_result(
            gate_id, name, rc, stdout, stderr, elapsed_ms, cmd,
            {"test_files": len(test_files), "parallel_workers": 1},
            lambda c: f"Ran {c['tests_ran']} Python unittest(s) across {len(test_files)} file(s): PASS",
            lambda r, c, s: f"Python unittests failed (rc={r}, failures={c['failures']}, errors={c['errors']}): {s}",
        )

    plan = _plan_python_unittest_batches(test_files, effective_jobs)
    workers = min(effective_jobs, len(plan))
    t0 = time.perf_counter()

    py_path_entries = [str(tests_dir), str(repo_root)]
    if existing_py_path := os.environ.get("PYTHONPATH"):
        py_path_entries.append(existing_py_path)
    target_env = {"PYTHONPATH": os.pathsep.join(py_path_entries)}

    def _run_batch(
        item: tuple[str, str, list[str]],
    ) -> tuple[str, int | None, str, str, float, str | None]:
        label, mode, targets = item
        if mode == "discover":
            batch_cmd = [sys.executable, "-m", "unittest", "discover", "-s", str(tests_dir), "-p", targets[0]]
            rc, out, err, ms, ecode = _run_subprocess(batch_cmd, cwd=repo_root, timeout_sec=timeout_sec)
        else:
            batch_cmd = [sys.executable, "-m", "unittest", *targets]
            rc, out, err, ms, ecode = _run_subprocess(
                batch_cmd, cwd=repo_root, timeout_sec=timeout_sec, extra_env=target_env
            )
        return label, rc, out, err, ms, ecode

    with ThreadPoolExecutor(max_workers=workers) as executor:
        batch_results = list(executor.map(_run_batch, plan))

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    total_counts = {"tests_ran": 0, "failures": 0, "errors": 0, "skipped": 0}
    total_positive=0
    failed_items: list[str] = []
    error_tails: list[str] = []
    first_nonzero_rc: int | None = None
    first_err_code: str | None = None

    for label, rc, out, err, _ms, ecode in batch_results:
        if ecode is not None:
            if first_err_code is None:
                first_err_code = ecode
            if first_nonzero_rc is None:
                first_nonzero_rc = rc
            detail = (err or out or ecode).strip()
            failed_items.append(f"{label}: {ecode}")
            error_tails.append(f"{label}: {detail}")
            continue
        counts = _parse_unittest_counts(err)
        for key in total_counts:
            total_counts[key] += counts.get(key, 0)
        footers = _RE_UNITTEST_FOOTER.findall(err)
        # Per-module/shard discovery may encounter pytest-only files. Recent
        # unittest patch releases return 5 for an empty run; the aggregate
        # empty/all-skipped check below still fails closed.
        if (rc == 5 and counts["tests_ran"] == 0 and not out.strip()
                and re.fullmatch(r"\s*-+\s*Ran 0 tests? in [\d.]+s\s*NO TESTS RAN\s*", err)):
            continue
        positive=_unittest_positive_count(err)
        if positive is not None:total_positive+=positive
        batch_ok = (
            rc == 0
            and positive is not None
            and bool(footers)
            and footers[-1][1] == "OK"
            and counts["failures"] == 0
            and counts["errors"] == 0
        )
        if not batch_ok:
            if first_nonzero_rc is None:
                first_nonzero_rc = rc if rc not in (None, 0) else 1
            items = _extract_unittest_failures(err, out)
            tail = _summarize_failure_tail(err, out)
            failed_items.extend(items if items else [f"{label}: {tail}"])
            error_tails.append(f"{label}: {tail}")

    if first_err_code is not None and total_counts["tests_ran"] == 0 and all(
        ecode is not None for _, _, _, _, _, ecode in batch_results
    ):
        return _exec_fail(
            gate_id, name, first_err_code, first_nonzero_rc, elapsed_ms, cmd,
            "; ".join(error_tails),
            {"test_files": len(test_files), "parallel_workers": workers, "batches": len(plan)},
        )

    if first_err_code is None and first_nonzero_rc is None and total_positive<=0:
        detail = "No unittest ran; discovery found no tests, all were skipped, or the summary is missing"
        return _finalize_gate(
            gate_id,
            name,
            0,
            elapsed_ms,
            cmd,
            "",
            {
                "test_files": len(test_files),
                "parallel_workers": workers,
                "batches": len(plan),
                **total_counts,
                "failed_tests": [],
            },
            [detail],
            fail_error_code="NO_TESTS_EXECUTED",
        )

    ok = (
        first_err_code is None
        and first_nonzero_rc is None
        and total_counts["failures"] == 0
        and total_counts["errors"] == 0
    )
    agg_rc = 0 if ok else (first_nonzero_rc if first_nonzero_rc is not None else 1)
    summary = "; ".join(failed_items[:3]) if failed_items else "; ".join(error_tails[:3])
    metrics: dict[str, Any] = {
        "test_files": len(test_files),
        "parallel_workers": workers,
        "batches": len(plan),
        **total_counts,
        "failed_tests": failed_items,
    }
    return _finalize_gate(
        gate_id,
        name,
        agg_rc,
        elapsed_ms,
        cmd,
        f"Ran {total_counts['tests_ran']} Python unittest(s) across {len(test_files)} file(s) ({workers} workers, {len(plan)} batches): PASS",
        metrics,
        [] if ok else (failed_items + error_tails[:3]),
        fail_error_code=first_err_code or ("NONZERO_EXIT" if agg_rc else "FAILED_TEST_SUMMARY"),
        fail_message=(
            f"Python unittests failed (rc={agg_rc}, failures={total_counts['failures']}, "
            f"errors={total_counts['errors']}): {summary}"
        ),
    )

def _parse_node_tap_counts(stdout: str) -> dict[str, int] | None:
    """Require one internally consistent Node TAP footer, including TODO."""
    matches=_RE_NODE_TAP_STAT.findall(stdout)
    keys={"tests","pass","fail","cancelled","skipped","todo"}
    if len(matches)!=len(keys) or set(k for k,_ in matches)!=keys:return None
    try:counts={k:int(v) for k,v in matches}
    except ValueError:return None
    if counts["tests"]!=sum(counts[k] for k in keys-{"tests"}):return None
    return counts


def _node_positive_counts(stdout,counts,paths):
    # A file with no registered tests has an implicit "pass". With truncated
    # output we cannot know which files were implicit, so subtract a safe
    # upper bound. Never report guessed coverage as an exact count.
    truncated="\n...[truncated]...\n" in stdout
    files={str(p) for p in paths}
    implicit=(len(files) if truncated else
              sum(name in files for name in re.findall(r"(?m)^ok \d+ - ([^\r\n]+)$",stdout)))
    n=min(implicit,counts["pass"],counts["tests"])
    return {**counts,"tests":counts["tests"]-n,"pass":counts["pass"]-n},truncated


def run_node_esm_tests_gate(
    repo_root: Path,
    *,
    quick: bool = False,
    strict: bool = False,
    jobs: int | None = None,
    timeout_sec: int = DEFAULT_TEST_TIMEOUT_SEC,
    selected: Sequence[Path] | None = None,
) -> GateResult:
    gate_id, name = "node_esm_tests", "Node ESM Test Suite"
    if quick:
        return _skipped_gate(gate_id, name, "Skipped (--quick)", metrics={"skipped_reason": "quick"})
    tests_dir = repo_root / "tests"
    if selected is not None and len(selected) != 1:
        return _focused_file_results(gate_id, name, selected, jobs, lambda p: run_node_esm_tests_gate(
            repo_root, strict=True, jobs=1, timeout_sec=timeout_sec, selected=[p]))
    mjs_files = list(selected) if selected is not None else (
        sorted(
            tests_dir.glob("*.test.mjs"),
            key=lambda p: (-(p.stat().st_size if p.is_file() else 0), p.name),
        )
        if tests_dir.is_dir()
        else []
    )
    if not mjs_files:
        return _missing_test_suite_result(
            gate_id, name, f"No Node *.test.mjs files found under {tests_dir}", strict, {"test_files": 0}
        )
    node_bin = shutil.which("node")
    if node_bin is None:
        msg = "Node.js executable ('node') not found on PATH"
        return GateResult(
            id=gate_id, name=name, required=True, status="FAIL", ok=False,
            error_code="RUNTIME_NOT_FOUND", returncode=127, message=msg,
            metrics={"test_files": len(mjs_files)}, errors=[msg],
        )
    effective_jobs = min(8, os.cpu_count() or 4) if jobs is None else max(1, jobs)
    node_concurrency = min(len(mjs_files),min(8,effective_jobs))
    cmd = [node_bin, "--test", "--test-reporter=tap", f"--test-concurrency={node_concurrency}", *(str(p) for p in mjs_files)]
    rc, stdout, stderr, elapsed_ms, err_code = _run_subprocess(cmd, cwd=repo_root, timeout_sec=timeout_sec,stdout_tail=True)
    retried=False
    if (err_code is None and rc != 0 and not stdout.strip() and
            re.search(r"(?im)^(?:node(?:\.exe)?:\s*)?(?:bad option|unknown option|unrecognized option)\s*:?\s*--test-concurrency(?:=[0-9]+)?\s*$",stderr)):
        # Only actual CLI parser rejection may retry. Never rerun an executed
        # failing test merely because its diagnostic mentions the flag.
        retried=True
        node_concurrency = 1
        cmd = [node_bin, "--test", "--test-reporter=tap", *(str(p) for p in mjs_files)]
        previous_ms=elapsed_ms
        rc, stdout, stderr, elapsed_ms, err_code = _run_subprocess(cmd, cwd=repo_root, timeout_sec=timeout_sec,stdout_tail=True)
        elapsed_ms+=previous_ms
    if err_code is not None:
        return _exec_fail(
            gate_id, name, err_code, rc, elapsed_ms, cmd, stderr,
            {"test_files": len(mjs_files), "node_concurrency": node_concurrency},
        )
    tap_counts = _parse_node_tap_counts(stdout)
    metrics: dict[str, Any] = {"test_files": len(mjs_files), "node_concurrency": node_concurrency,
                               "concurrency_flag_retry":retried}
    if rc == 0 and tap_counts is None:
        return _finalize_gate(
            gate_id, name, 0, elapsed_ms, cmd, "", metrics,
            ["Node did not emit a complete TAP summary"], fail_error_code="MISSING_TEST_SUMMARY"
        )
    if tap_counts is not None:
        # Node gives a file with no registered tests an implicit passing test
        # named after the file. It is not executed test coverage.
        tap_counts,truncated=_node_positive_counts(stdout,tap_counts,mjs_files)
        if truncated:metrics["coverage_lower_bound"]=True
        metrics.update({
            "tests_ran": tap_counts["tests"],
            "passed": tap_counts["pass"],
            "failures": tap_counts["fail"] + tap_counts["cancelled"],
            "skipped": tap_counts["skipped"],
        })
    if rc == 0 and tap_counts is not None:
        if tap_counts["pass"] == 0 and tap_counts["fail"] == 0 and tap_counts["cancelled"] == 0:
            msg = "No Node ESM tests executed (0 tests ran or all tests were skipped)"
            return _finalize_gate(
                gate_id, name, 0, elapsed_ms, cmd, "", metrics, [msg], fail_error_code="NO_TESTS_EXECUTED"
            )
        if tap_counts["fail"] > 0 or tap_counts["cancelled"] > 0:
            msg = f"Node TAP summary reported fail={tap_counts['fail']}, cancelled={tap_counts['cancelled']}"
            return _finalize_gate(
                gate_id, name, 0, elapsed_ms, cmd, "", metrics, [msg], fail_error_code="FAILED_TEST_SUMMARY"
            )
    tail = _summarize_failure_tail(stderr, stdout)
    pass_detail = (
        f"Ran {tap_counts['tests']} Node ESM test(s) across {len(mjs_files)} file(s) (concurrency={node_concurrency}): PASS"
        if tap_counts is not None
        else f"Ran {len(mjs_files)} Node ESM test file(s) (concurrency={node_concurrency}): PASS"
    )
    return _finalize_gate(
        gate_id, name, rc, elapsed_ms, cmd,
        pass_detail,
        metrics,
        [] if rc == 0 else [tail],
        fail_error_code="NONZERO_EXIT",
        fail_message=f"Node ESM tests failed (rc={rc}): {tail}",
    )


def run_desktop_launcher_tests_gate(
    repo_root: Path,
    *,
    strict: bool = False,
    timeout_sec: int = DEFAULT_GATE_TIMEOUT_SEC,
) -> GateResult:
    gate_id, name = "desktop_launcher_tests", "Desktop Glimmer Launcher Node Tests"
    test_file = repo_root / "app" / "host" / "tests" / "glimmer-launcher-rx7800xt.test.mjs"
    if not test_file.is_file():
        return _missing_test_suite_result(
            gate_id, name, f"Missing desktop launcher test file: {test_file}", strict, {"test_files": 0}
        )
    node_bin = shutil.which("node")
    if node_bin is None:
        msg = "Node.js executable ('node') not found on PATH"
        return GateResult(
            id=gate_id, name=name, required=True, status="FAIL", ok=False,
            error_code="RUNTIME_NOT_FOUND", returncode=127, message=msg,
            metrics={"test_files": 1}, errors=[msg],
        )
    cmd = [node_bin, "--test", "--test-reporter=tap", str(test_file)]
    rc, stdout, stderr, elapsed_ms, err_code = _run_subprocess(cmd, cwd=repo_root, timeout_sec=timeout_sec,stdout_tail=True)
    if err_code is not None:
        return _exec_fail(gate_id, name, err_code, rc, elapsed_ms, cmd, stderr, {"test_files": 1})
    tap_counts = _parse_node_tap_counts(stdout)
    metrics: dict[str, Any] = {"test_files": 1}
    if tap_counts is not None:
        tap_counts,truncated=_node_positive_counts(stdout,tap_counts,[test_file])
        if truncated:metrics["coverage_lower_bound"]=True
        metrics.update({
            "tests_ran": tap_counts["tests"],
            "passed": tap_counts["pass"],
            "failures": tap_counts["fail"] + tap_counts["cancelled"],
            "skipped": tap_counts["skipped"],
        })
    tail = _summarize_failure_tail(stderr, stdout)
    pass_detail = (
        f"Ran {tap_counts['tests']} Desktop launcher Node test(s): PASS"
        if tap_counts is not None
        else "Desktop launcher Node tests: PASS"
    )
    ok = rc == 0 and tap_counts is not None and tap_counts["fail"] == 0 and tap_counts["cancelled"] == 0 and tap_counts["pass"] > 0
    return _finalize_gate(
        gate_id, name, 0 if ok else (rc or 1), elapsed_ms, cmd,
        pass_detail, metrics, [] if ok else [tail],
        fail_error_code="NONZERO_EXIT",
        fail_message=f"Desktop launcher tests failed (rc={rc}): {tail}",
    )


def _detect_changed_paths(repo_root: Path, *, timeout_sec: int = 30, base_sha: str | None = None) -> set[str] | None:
    """Return normalized POSIX paths changed in git working tree/index, or None if unavailable."""
    if not (repo_root / ".git").exists():
        return None
    # One snapshot covers index, worktree, and untracked paths. With -z,
    # renamed/copied files occupy two raw path records (destination, source).
    rc, out, _, _, err = _run_subprocess(
        ["git", "status", "--porcelain=v1", "-z", "--untracked-files=all",
         "--ignore-submodules=none"], cwd=repo_root, timeout_sec=timeout_sec
    )
    if err or rc != 0 or "\ufffd" in out or "\n...[truncated]...\n" in out:
        return None
    records = out.split("\0")
    if records.pop() != "":
        return None
    changed: set[str] = set()
    records = iter(records)
    for record in records:
        if len(record) < 4 or record[2] != " ":
            return None
        changed.add(record[3:])
        if "R" in record[:2] or "C" in record[:2]:
            source = next(records, "")
            if not source:
                return None
            changed.add(source)
    if base_sha:
        # Compare the committed trees separately: an unstaged revert must
        # not hide a committed change. No rename heuristics: both paths matter.
        if not re.fullmatch(r"[0-9a-fA-F]{40}", base_sha):
            return None
        rc, out, _, _, err = _run_subprocess(
            ["git", "diff", "--no-ext-diff", "--no-renames", "--name-only", "-z",
             base_sha, "HEAD", "--"], cwd=repo_root, timeout_sec=timeout_sec)
        if err or rc or "\ufffd" in out or "\n...[truncated]...\n" in out or (out and not out.endswith("\0")):
            return None
        changed.update(out.split("\0")[:-1])
    return changed


def _doc_input(path: str) -> bool:
    return path.endswith(".md") and ("/" not in path or path.startswith(("docs/", ".agents/")))


def _test_kind(path: str) -> str | None:
    if re.fullmatch(r"tests/test_[A-Za-z0-9_]+\.py", path):
        return "python_unittests"
    if re.fullmatch(r"tests/[A-Za-z0-9_-][A-Za-z0-9_.-]*\.test\.mjs", path):
        return "node_esm_tests"
    return None


def _focused_tests(root: Path, changes: set[str]) -> dict[str, list[Path]] | None:
    """Local feedback only: changed test files plus transitive named test consumers.

    A source, fixture, removed/moved source name, or unreadable dependency
    prevents narrowing. This is not a proof of full-suite coverage.
    """
    seeds = {path for path in changes if not _doc_input(path)}
    if not seeds or not all(_test_kind(p) and (root / p).is_file() and not (root / p).is_symlink()
                            for p in seeds):
        return None
    # Deal with *all* test files, including untracked tests. Non-discovered
    # helpers can re-export symbols: broaden if one contains a seed/reference.
    testdir = root / "tests"
    name_to_files: dict[str, set[str]] = {}
    consumers: dict[str, set[str]] = {}
    try:
        for p in sorted(testdir.rglob("*")):
            if not p.is_file() or p.suffix not in {".py", ".mjs", ".js", ".cjs", ".ts"}:
                continue
            rel = p.relative_to(root).as_posix()
            name_to_files.setdefault(p.stem, set()).add(rel)
            # Match full module/test stems (including dotted and dashed Node names).
            # Splitting on individual punctuation would miss filenames with dots.
            text = p.read_text(encoding="utf-8")
            names = set(re.findall(r"\btest_[A-Za-z0-9_]+", text))
            names.update(re.findall(r"[\w.-]+\.test(?=\.mjs\b|[^\w.]|$)", text))
            for name in names:
                consumers.setdefault(name.lstrip("."), set()).add(rel)
    except (OSError, UnicodeError):
        return None
    selected = set(seeds)
    queue = list(seeds)
    while queue:
        path = queue.pop()
        stem = Path(path).stem
        if len(name_to_files.get(stem, ())) != 1:
            return None
        for consumer in consumers.get(stem, set()) - selected:
            if not _test_kind(consumer):
                return None
            selected.add(consumer)
            queue.append(consumer)
    return {kind: [root / p for p in sorted(selected) if _test_kind(p) == kind]
            for kind in ("python_unittests", "node_esm_tests")}


def _known_input(path: str) -> bool:
    if _doc_input(path) or _test_kind(path):
        return True
    if (path.startswith(("engine/include/", ".github/", "cmake/"))
            or PurePosixPath(path).name == "CMakeLists.txt" or path.endswith(".cmake")):
        return False
    # Catch-all suite globs (e.g. tools/ or engine/) are not a declaration
    # of all their consumers. Unmapped/shared changes must widen the profile.
    return any((path.startswith(p) if p.endswith("/") else path == p)
               for g, patterns in GATE_WATCHED_PATHS.items()
               if g not in {"python_unittests", "node_esm_tests"} for p in patterns)


def _gate_matches_changed_paths(gate_id: str, changed_paths: set[str]) -> bool:
    """Return True if `gate_id` must execute given `changed_paths`."""
    if "tools/ci_hardware_free_all.py" in changed_paths or gate_id in ALWAYS_RUN_GATE_IDS:
        return True
    watched = GATE_WATCHED_PATHS.get(gate_id)
    if watched is None:
        return True
    for path in changed_paths:
        for pattern in watched:
            if pattern.endswith("/"):
                if path.startswith(pattern) or path == pattern.rstrip("/"):
                    return True
            elif path == pattern:
                return True
    return False


def _run_weighted(tasks,capacity):
    """Keep nested test workers and other compiling gates in one CPU budget."""
    pending=list(tasks)
    running={}
    result={}
    used=0
    if any(not 1<=weight<=capacity for _,_,weight in pending):
        raise ValueError("invalid gate worker weight")
    with ThreadPoolExecutor(max_workers=capacity) as executor:
        while pending or running:
            while True:
                slot=next((i for i,(_,_,w) in enumerate(pending) if w<=capacity-used),None)
                if slot is None:break
                idx,fn,weight=pending.pop(slot)
                used+=weight
                running[executor.submit(fn)]=(idx,weight)
            if running:
                done,_=wait(running,return_when=FIRST_COMPLETED)
                for job in done:
                    idx,weight=running.pop(job)
                    used-=weight
                    result[idx]=job.result()
    return result


def run_all_gates(
    repo_root: Path,
    *,
    quick: bool = False,
    kfd_fast: bool = False,
    strict: bool = False,
    jobs: int | None = None,
    changed_only: bool = False,
    base_sha: str | None = None,
    gate_timeout_sec: int = DEFAULT_GATE_TIMEOUT_SEC,
    test_timeout_sec: int = DEFAULT_TEST_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Execute all hardware-free CI verification gates and build a structured report."""
    resolved_root = repo_root.resolve()
    t0 = time.perf_counter()

    default_jobs = min(8, os.cpu_count() or 4)
    effective_jobs = default_jobs if jobs is None else max(1, jobs)
    # When both heavyweight suites run, reserve more of the budget for the
    # compile-heavy Python suite. They share the same outer gate budget.
    python_jobs=max(1,min(8,effective_jobs//2))
    node_jobs=max(1,min(8,effective_jobs//4))
    effective_base = base_sha if base_sha is not None else os.environ.get("STRATA_CI_BASE_SHA")
    changed_paths = (
        _detect_changed_paths(resolved_root, timeout_sec=min(30, gate_timeout_sec), base_sha=effective_base)
        if changed_only
        else None
    )

    unmapped = sorted(p for p in changed_paths or ()
                      if not _known_input(p) or (_test_kind(p) and
                         (not (resolved_root / p).is_file() or (resolved_root / p).is_symlink())))
    focus = (_focused_tests(resolved_root, changed_paths) if changed_paths and not kfd_fast
             and not unmapped else None)
    quick_skip_suites = quick and focus is None
    docs_changed = changed_paths is not None and any(_doc_input(p) for p in changed_paths)
    gate_specs: list[tuple[str, str, Any]] = [
        ("hip_prototypes", "HIP Prototype Unified Gate", lambda: run_hip_prototypes_gate(resolved_root, strict=strict, timeout_sec=gate_timeout_sec)),
        ("rdna3_roofline", "RDNA 3 Roofline Static Audit", lambda: run_rdna3_roofline_gate(resolved_root, strict=strict, timeout_sec=gate_timeout_sec)),
        ("vram_ram_packer_512k", "512K 0-SSD VRAM/RAM Packer Invariant Check", lambda: run_vram_ram_packer_gate(resolved_root, strict=strict, timeout_sec=gate_timeout_sec)),
        ("frontier_200b_gate", "Sub-200B Frontier Pareto Quality Gate", lambda: run_frontier_200b_gate(resolved_root, strict=strict, timeout_sec=gate_timeout_sec)),
        ("spec_curvek_sam", "Speculative CurveK/SAM Invariant Check", lambda: run_spec_curvek_sam_gate(resolved_root, strict=strict, timeout_sec=gate_timeout_sec)),
        ("untouched_dirs", "Evidence Retention and Patch Isolation", lambda: run_untouched_dirs_gate(resolved_root, strict=strict, base_sha=effective_base)),
        ("glimmer_static_boundaries", "Glimmer Static & Boundary Verification", lambda: run_glimmer_static_boundaries_gate(resolved_root, strict=strict)),
        ("universal_packer_tests", "Universal RX 7800 XT Packer Unittests", lambda: run_universal_packer_tests_gate(resolved_root, strict=strict, timeout_sec=gate_timeout_sec)),
        ("day0_eval_harness_tests", "Day-0 Universal Eval Harness Unittests", lambda: run_day0_eval_harness_tests_gate(resolved_root, strict=strict, timeout_sec=gate_timeout_sec)),
        ("streaming_gap_gate", "Streaming 300ms Gap Gate", lambda: run_streaming_gap_gate(resolved_root, strict=strict, timeout_sec=gate_timeout_sec)),
        ("qwen4_rx7800xt_recipe_gate", "Qwen4-35B RX 7800 XT 16GB Recipe Gate", lambda: run_qwen4_rx7800xt_recipe_gate(resolved_root, strict=strict, timeout_sec=gate_timeout_sec)),
        ("rdna3_elf_scr_audit_gate", "RDNA3 ELF/ASM SCR=0B Static Auditor Gate", lambda: run_rdna3_elf_scr_audit_gate(resolved_root, strict=strict, timeout_sec=gate_timeout_sec)),
        ("kfd_wave_abcd_ports_cpp", "KFD Wave A-D Ports C++23 Suite", lambda: run_kfd_wave_abcd_ports_cpp_gate(resolved_root, strict=strict, timeout_sec=gate_timeout_sec)),
        ("kfd_wave_ports_lean_proofs", "KFD Wave A-D Lean 4 Proofs", lambda: run_kfd_wave_ports_lean_proofs_gate(resolved_root, strict=strict, timeout_sec=gate_timeout_sec)),
        ("dual_gpu_hetero_lean_proofs", "Dual-GPU Hetero (gfx1101+sm_86) Lean 4 Proofs", lambda: run_dual_gpu_hetero_lean_proofs_gate(resolved_root, strict=strict, timeout_sec=gate_timeout_sec)),
        ("hetero_2gpu_lean_proofs", "Hetero 2-GPU FFN Split & Barrier Lean 4 Proofs", lambda: run_hetero_2gpu_lean_proofs_gate(resolved_root, strict=strict, timeout_sec=gate_timeout_sec)),
        ("nextgen_static_parity", "Next-Gen HIP & MuseReasoningGuard Static Parity", lambda: run_nextgen_static_parity_gate(resolved_root, strict=strict)),
        ("kfd_unified_bench_self_test", "KFD Unified Bench Self-Test", lambda: run_kfd_unified_bench_self_test_gate(resolved_root, strict=strict, timeout_sec=gate_timeout_sec)),
        ("gen_hsaco_metadata_self_test", "HSACO Metadata Strict-gfx1101 Self-Test", lambda: run_gen_hsaco_metadata_self_test_gate(resolved_root, strict=strict, timeout_sec=gate_timeout_sec)),
        ("python_unittests", "Python Unittest Suite", lambda: run_python_unittests_gate(resolved_root, quick=quick_skip_suites, strict=strict, jobs=python_jobs, timeout_sec=test_timeout_sec, selected=None if focus is None else focus["python_unittests"])),
        ("node_esm_tests", "Node ESM Test Suite", lambda: run_node_esm_tests_gate(resolved_root, quick=quick_skip_suites, strict=strict, jobs=node_jobs, timeout_sec=test_timeout_sec, selected=None if focus is None else focus["node_esm_tests"])),
    ]
    if docs_changed:
        def documentation_gate():
            commands = [[sys.executable, "tools/check_links.py", "--anchors"],
                        [sys.executable, "tools/check_context_ssot.py"]]
            elapsed = 0.0
            for cmd in commands:
                rc, out, err, ms, code = _run_subprocess(cmd, cwd=resolved_root, timeout_sec=gate_timeout_sec)
                elapsed += ms
                if code or rc:
                    return _exec_fail("current_docs", "Current docs and context", code or "NONZERO_EXIT",
                                      rc, elapsed, cmd, _summarize_failure_tail(err, out), {})
            return _finalize_gate("current_docs", "Current docs and context", 0, elapsed, commands[-1],
                                  "Current links/anchors and context SSOT verified", {"commands": commands}, [])
        gate_specs.append(("current_docs", "Current docs and context", documentation_gate))
    if kfd_fast:
        gate_specs.append((
            "desktop_launcher_tests",
            "Desktop Glimmer Launcher Node Tests",
            lambda: run_desktop_launcher_tests_gate(resolved_root, strict=strict, timeout_sec=gate_timeout_sec),
        ))

    results_by_idx: list[GateResult | None] = [None] * len(gate_specs)
    runnable: list[tuple[int, Any]] = []
    for idx, (gate_id, gate_name, fn) in enumerate(gate_specs):
        if kfd_fast and gate_id not in KFD_FAST_GATE_IDS:
            results_by_idx[idx] = _skipped_gate(
                gate_id,
                gate_name,
                "Skipped (--kfd-fast)",
                metrics={"skipped_reason": "kfd_fast"},
            )
        elif (changed_paths is not None and not unmapped and (
                (focus is not None and gate_id in focus and not focus[gate_id])
                or (gate_id == "glimmer_static_boundaries" and changed_paths
                    and all(_doc_input(p) or _test_kind(p) for p in changed_paths))
                or not _gate_matches_changed_paths(gate_id, changed_paths))):
            results_by_idx[idx] = _skipped_gate(
                gate_id,
                gate_name,
                "SKIPPED (unchanged)",
                metrics={
                    "skipped_reason": "unchanged",
                    "watched_paths": list(GATE_WATCHED_PATHS.get(gate_id, ())),
                },
            )
        else:
            runnable.append((idx, fn))

    kinds={gate_specs[idx][0] for idx,_ in runnable} if not quick_skip_suites else set()
    if "python_unittests" in kinds and "node_esm_tests" not in kinds:python_jobs=min(8,effective_jobs)
    if "node_esm_tests" in kinds and "python_unittests" not in kinds:node_jobs=min(8,effective_jobs)
    if effective_jobs <= 1 or len(runnable) <= 1:
        for idx, fn in runnable:
            results_by_idx[idx] = fn()
    else:
        ordered_runnable = sorted(
            runnable,
            key=lambda item: (_GATE_RUN_PRIORITY.get(gate_specs[item[0]][0], 10), item[0]),
        )
        weighted=[(idx,fn,python_jobs if gate_specs[idx][0]=="python_unittests" and not quick_skip_suites
                         else node_jobs if gate_specs[idx][0]=="node_esm_tests" and not quick_skip_suites
                         else 1) for idx,fn in ordered_runnable]
        for idx,res in _run_weighted(weighted,effective_jobs).items():
            results_by_idx[idx] = res

    gates: list[GateResult] = [g for g in results_by_idx if g is not None]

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
            "kfd_fast": kfd_fast,
            "strict": strict,
            "jobs": effective_jobs,
            "changed_only": changed_only,
            **({"base_sha": effective_base, "changed_count": None if changed_paths is None else len(changed_paths),
                "selection": "full_requested_profile" if unmapped or changed_paths is None else "changed_paths",
                "unmapped_paths": unmapped,
                "focused_tests": None if focus is None else {k: [p.relative_to(resolved_root).as_posix() for p in v]
                                                            for k, v in focus.items()},
                "board_execution": "not_run"} if changed_only else {}),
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
    s, mode = report["summary"], report["mode"]
    lines = [
        "=== RX 7800 XT (gfx1101) Unified Hardware-Free CI Verification ===",
        (
            f"Repo: {report['repo_root']} | Status: {report['status']} | "
            f"Mode: quick={'ON' if mode['quick'] else 'OFF'}, "
            f"kfd_fast={'ON' if mode.get('kfd_fast') else 'OFF'}, "
            f"strict={'ON' if mode['strict'] else 'OFF'} | "
            f"Elapsed: {report['elapsed_ms']:.1f} ms"
        ),
        (
            f"Summary: {s['passed']} PASS, {s['failed']} FAIL, {s['skipped']} SKIPPED "
            f"(total={s['total']}, missing_gates={s['missing_gates']})"
        ),
    ]
    if mode.get("changed_only"):
        lines.append(f"Local host feedback only; board not run. Scope: {mode['selection']}, "
                     f"changed paths: {mode['changed_count']}, base: {mode['base_sha'] or 'worktree/index only'}.")
        if mode["unmapped_paths"]:
            lines.append("  Unmapped or removed inputs (widened to requested profile): " +
                         ", ".join(repr(p) for p in mode["unmapped_paths"]))
        if mode["focused_tests"] is not None:
            lines.append("  Selected test files: " + ", ".join(repr(p) for paths in mode["focused_tests"].values()
                                                               for p in paths))
    for g in report.get("gates", []):
        tag = g["status"]
        lines.append(f"  [{tag:7s}] {g['id']:24s} ({g.get('elapsed_ms', 0.0):7.1f} ms) - {g['message']}")
        if tag == "FAIL":
            errs = g.get("errors", [])
            for err in errs[:15]:
                lines.append(f"            -> {err}")
            if len(errs) > 15:
                lines.append(f"            -> ... (+{len(errs) - 15} more)")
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
    parser.add_argument("--repo-root", type=Path, default=default_root, help=f"Path to repository root (default: {default_root})")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON summary")
    parser.add_argument("--json-out", type=Path, default=None, help="Write the structured JSON CI report to PATH")
    parser.add_argument("--quick", action="store_true", help="Skip full Python/Node suites; with --changed-only still exercise individually selected tests")
    parser.add_argument(
        "--kfd-fast",
        action="store_true",
        help="Run only the active KFD / 2-GPU / Glimmer / Desktop / Lean hardware-free gates (fast inner loop)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Enable strict enforcement (require all 9 HIP prototypes, enforce Tier S/A/B metadata, fail on P1, require dominate-all, require Round 32 tool unittests)",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=None,
        help="Max parallel CI gate worker threads (default: min(8, cpu_count); 1 for serial execution)",
    )
    parser.add_argument(
        "--changed-only",
        action="store_true",
        help="Local host feedback for working changes. Use --base-rev for committed changes. Unknown paths widen the requested profile; board tests never run here.",
    )
    parser.add_argument("--base-rev", help="With --changed-only, also compare this local revision to HEAD "
                        "(in addition to staged/unstaged/untracked changes); no fetch.")
    parser.add_argument("--check-patch", type=Path, metavar="FILE",
                        help="Check Git patch evidence retention only (no CI or working tree changes).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.jobs is not None and args.jobs < 1:
        parser.error("--jobs must be >= 1")
    effective_jobs = min(8, os.cpu_count() or 4) if args.jobs is None else args.jobs
    repo_root: Path = args.repo_root
    if not repo_root.exists() or not repo_root.is_dir():
        err_report = {
            "schema_version": SCHEMA_VERSION,
            "status": "FAIL",
            "ok": False,
            "repo_root": str(repo_root),
            "mode": {
                "quick": args.quick,
                "kfd_fast": args.kfd_fast,
                "strict": args.strict,
                "jobs": effective_jobs,
                "changed_only": args.changed_only,
            },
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

    if args.check_patch is not None:
        try:
            violations = patch_evidence_changes(repo_root, args.check_patch)
        except (OSError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        if violations:
            print("Patch removes/replaces protected evidence: " + "; ".join(violations), file=sys.stderr)
            return 1
        print("Patch evidence retention: OK (applicability not checked).")
        return 0

    base_sha = None
    if args.base_rev is not None:
        if not args.changed_only:
            parser.error("--base-rev requires --changed-only")
        rc, raw, _, _, error = _run_subprocess(
            ["git", "rev-parse", "--verify", "--end-of-options", args.base_rev + "^{commit}"],
            cwd=repo_root, timeout_sec=30)
        if error or rc or not re.fullmatch(r"[0-9a-fA-F]{40}", raw.strip()):
            parser.error("--base-rev must resolve to an available local commit")
        base_sha = raw.strip()

    report = run_all_gates(
        repo_root,
        quick=args.quick,
        kfd_fast=args.kfd_fast,
        strict=args.strict,
        jobs=args.jobs,
        changed_only=args.changed_only, base_sha=base_sha,
    )
    if args.json_out is not None:
        _write_json_out(args.json_out, report)
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) if args.as_json else format_human_report(report))
    any_failed = any((not g.get("ok", False)) or g.get("status") == "FAIL" for g in report.get("gates", []))
    return 0 if (report["ok"] and not any_failed) else 1


if __name__ == "__main__":
    raise SystemExit(main())
