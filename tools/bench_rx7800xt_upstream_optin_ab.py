#!/usr/bin/env python3
"""Paired A/B Benchmark Harness for RX 7800 XT Opt-In Upstream Optimizations.

Verifies the newly ported opt-in AMD Radeon RX 7800 XT (gfx1101, Ubuntu 24.04.5 LTS,
ROCm 10.2) upstream optimizations in a single 1-command paired A/B run:
  - STRATA_HIP_MMVQ_IL=1
  - STRATA_PCIE_FAST_LINK=1
  - Combo: STRATA_HIP_MMVQ_IL=1 STRATA_PCIE_FAST_LINK=1
  - STRATA_Q8_INPLACE=1 (PR #9013)
  - STRATA_HIP_BF16_SHORT_W32=1 (llama.cpp PR #34392)
  - STRATA_HIP_MMVQ_IL_RDNA3=1 (llama.cpp PR #34732)
  - Optional Wave32 kernel build (-DSTRATA_HIP_WAVE32_KERNELS=ON via --wave32-engine)

Hard gates enforced on every arm and run:
  1. Bit-exact output parity (SHA-256 hash identical across baseline runs and all arms).
  2. Strict 0-SSD invariant (/proc/vmstat pswpin_delta == 0 and pswpout_delta == 0).

Pure Python standard library only. Supports 100% hardware-free --dry-run plan generation.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

SCHEMA_VERSION = "1.0.0"

# Target hardware profile metadata
TARGET_PLATFORM = {
    "os": "Ubuntu 24.04.5 LTS",
    "gpu": "AMD Radeon RX 7800 XT",
    "arch": "gfx1101",
    "rocm": "10.2",
    "cmake_wave32_flag": "-DSTRATA_HIP_WAVE32_KERNELS=ON",
}

# Environment variables controlled by this A/B harness
CONTROLLED_ENV_KEYS: Tuple[str, ...] = (
    "STRATA_HIP_MMVQ_IL",
    "STRATA_PCIE_FAST_LINK",
    "STRATA_Q8_INPLACE",
    "STRATA_HIP_BF16_SHORT_W32",
    "STRATA_HIP_MMVQ_IL_RDNA3",
)
# Forbidden env vars stripped from subprocesses to preserve strict 0-SSD
FORBIDDEN_ENV_KEYS: Tuple[str, ...] = ("STRATA_DRIVE_TEMP",)

DEFAULT_ENGINE_REL = Path("build-rocm102-gfx1101/strata-mix")
DEFAULT_OUT_JSON = Path("bench-results/rx7800xt_upstream_optin_ab.json")
DEFAULT_RUNS = 3
DEFAULT_MAX_TOKENS = 64
DEFAULT_SEED = 42
DEFAULT_IDS = "1,2,3"
DEFAULT_TIMEOUT_S = 600.0
DEFAULT_MIN_GAIN_PCT = 0.5
DEFAULT_MAX_REGRESSION_PCT = -1.0

VERDICT_BASELINE = "BASELINE"
VERDICT_PROMOTE = "PROMOTE"
VERDICT_HOLD = "HOLD"
VERDICT_ROLLBACK = "ROLLBACK"
VERDICT_REJECT = "REJECT"

# Regexes for parsing metrics from Strata engine output
_MIX_PREFILL_RE = re.compile(
    r"^Prefill\s*:\s*(\d+)\s+toks\s+in\s+(\d+(?:\.\d+)?)\s+ms\s+\((\d+(?:\.\d+)?)\s+ms/tok,\s+(\d+(?:\.\d+)?)\s+tok/s\)",
    re.MULTILINE,
)
_MIX_DECODE_RE = re.compile(
    r"^Decode\s*:\s*(\d+)\s+toks\s+\((\d+)\s+steps\)\s+in\s+(\d+(?:\.\d+)?)\s+ms\s+\((\d+(?:\.\d+)?)\s+ms/tok,\s+(\d+(?:\.\d+)?)\s+tok/s\)",
    re.MULTILINE,
)
_GENERIC_DECODE_RE = re.compile(
    r"(?:decode|eval)\s*[:=].*?(\d+(?:\.\d+)?)\s*(?:tok/s|tokens?\s+per\s+second)",
    re.IGNORECASE,
)
_GENERIC_PREFILL_RE = re.compile(
    r"(?:prefill|prompt\s+eval)\s*[:=].*?(\d+(?:\.\d+)?)\s*(?:tok/s|tokens?\s+per\s+second)",
    re.IGNORECASE,
)
_EXPLICIT_SHA256_RE = re.compile(
    r"^(?:OUTPUT_SHA256|output_sha256)\s*[:=]\s*([0-9a-fA-F]{64})\s*$",
    re.MULTILINE,
)


@dataclass(frozen=True)
class ArmSpec:
    """Definition of a single A/B benchmark arm."""

    name: str
    description: str
    env_overrides: Dict[str, str]
    engine_path: str
    wave32_kernels_build: bool = False
    is_baseline: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class VmstatSnapshot:
    """Counters read from /proc/vmstat."""

    pswpin: int
    pswpout: int
    pgmajfault: int = 0

    def to_dict(self) -> Dict[str, int]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class VmstatDelta:
    """Delta of /proc/vmstat counters across a single benchmark run."""

    pswpin_delta: int
    pswpout_delta: int
    pgmajfault_delta: int = 0

    @property
    def zero_ssd_ok(self) -> bool:
        return self.pswpin_delta == 0 and self.pswpout_delta == 0

    def to_dict(self) -> Dict[str, Any]:
        out = dataclasses.asdict(self)
        out["zero_ssd_ok"] = self.zero_ssd_ok
        return out


@dataclass(frozen=True)
class RunObservation:
    """Measured result of a single execution of an arm."""

    arm_name: str
    run_index: int
    returncode: int
    wall_ms: float
    decode_tok_s: Optional[float]
    prefill_tok_s: Optional[float]
    output_sha256: str
    vmstat: VmstatDelta
    command: Tuple[str, ...]
    env_overrides: Dict[str, str]
    stderr_tail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "arm_name": self.arm_name,
            "run_index": self.run_index,
            "returncode": self.returncode,
            "wall_ms": round(self.wall_ms, 3),
            "decode_tok_s": self.decode_tok_s,
            "prefill_tok_s": self.prefill_tok_s,
            "output_sha256": self.output_sha256,
            "vmstat": self.vmstat.to_dict(),
            "command": list(self.command),
            "env_overrides": dict(self.env_overrides),
            "stderr_tail": self.stderr_tail,
        }


@dataclass(frozen=True)
class ArmSummary:
    """Aggregated median metrics and gate verdicts for one arm."""

    arm: ArmSpec
    runs_completed: int
    all_runs_ok: bool
    decode_tok_s_samples: Tuple[float, ...]
    decode_tok_s_median: Optional[float]
    decode_tok_s_min: Optional[float]
    decode_tok_s_max: Optional[float]
    decode_tok_s_delta: Optional[float]
    decode_tok_s_delta_pct: Optional[float]
    prefill_tok_s_median: Optional[float]
    prefill_tok_s_delta: Optional[float]
    prefill_tok_s_delta_pct: Optional[float]
    output_sha256: Optional[str]
    unique_output_hashes: Tuple[str, ...]
    bit_exact_ok: bool
    pswpin_delta_total: int
    pswpout_delta_total: int
    pgmajfault_delta_total: int
    zero_ssd_ok: bool
    verdict: str
    gate_failures: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "arm": self.arm.to_dict(),
            "runs_completed": self.runs_completed,
            "all_runs_ok": self.all_runs_ok,
            "decode_tok_s_samples": list(self.decode_tok_s_samples),
            "decode_tok_s_median": self.decode_tok_s_median,
            "decode_tok_s_min": self.decode_tok_s_min,
            "decode_tok_s_max": self.decode_tok_s_max,
            "decode_tok_s_delta": self.decode_tok_s_delta,
            "decode_tok_s_delta_pct": self.decode_tok_s_delta_pct,
            "prefill_tok_s_median": self.prefill_tok_s_median,
            "prefill_tok_s_delta": self.prefill_tok_s_delta,
            "prefill_tok_s_delta_pct": self.prefill_tok_s_delta_pct,
            "output_sha256": self.output_sha256,
            "unique_output_hashes": list(self.unique_output_hashes),
            "bit_exact_ok": self.bit_exact_ok,
            "pswpin_delta_total": self.pswpin_delta_total,
            "pswpout_delta_total": self.pswpout_delta_total,
            "pgmajfault_delta_total": self.pgmajfault_delta_total,
            "zero_ssd_ok": self.zero_ssd_ok,
            "verdict": self.verdict,
            "gate_failures": list(self.gate_failures),
        }


def read_vmstat(vmstat_path: Path = Path("/proc/vmstat")) -> VmstatSnapshot:
    """Parse pswpin, pswpout, and optional pgmajfault from /proc/vmstat."""
    raw = vmstat_path.read_text(encoding="utf-8")
    values: Dict[str, int] = {}
    for line in raw.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] in ("pswpin", "pswpout", "pgmajfault"):
            key = parts[0]
            if key in values:
                raise ValueError(f"Duplicate {key!r} counter in {vmstat_path}")
            val = int(parts[1])
            if val < 0:
                raise ValueError(f"Negative {key!r} counter ({val}) in {vmstat_path}")
            values[key] = val
    if "pswpin" not in values or "pswpout" not in values:
        raise ValueError(f"Missing required pswpin/pswpout counters in {vmstat_path}")
    return VmstatSnapshot(
        pswpin=values["pswpin"],
        pswpout=values["pswpout"],
        pgmajfault=values.get("pgmajfault", 0),
    )


def compute_vmstat_delta(before: VmstatSnapshot, after: VmstatSnapshot) -> VmstatDelta:
    """Compute non-negative vmstat deltas between two snapshots."""
    d_in = after.pswpin - before.pswpin
    d_out = after.pswpout - before.pswpout
    d_maj = after.pgmajfault - before.pgmajfault
    if d_in < 0 or d_out < 0 or d_maj < 0:
        raise ValueError(
            f"Negative vmstat delta detected: pswpin={d_in}, pswpout={d_out}, pgmajfault={d_maj}"
        )
    return VmstatDelta(pswpin_delta=d_in, pswpout_delta=d_out, pgmajfault_delta=d_maj)


def parse_engine_metrics(stdout: str, stderr: str = "") -> Dict[str, Optional[float]]:
    """Extract decode_tok_s and prefill_tok_s from Strata engine output.

    Supports strata-mix `--- METRICS ---` blocks as well as generic tok/s lines.
    """
    combined = f"{stdout}\n{stderr}" if stderr else stdout
    decode_tok_s: Optional[float] = None
    prefill_tok_s: Optional[float] = None

    _, marker, tail = combined.rpartition("--- METRICS ---")
    search_text = tail if marker else combined

    dec_m = _MIX_DECODE_RE.search(search_text)
    if dec_m:
        decode_tok_s = float(dec_m.group(5))
    else:
        gen_dec = _GENERIC_DECODE_RE.search(search_text)
        if gen_dec:
            decode_tok_s = float(gen_dec.group(1))

    pf_m = _MIX_PREFILL_RE.search(search_text)
    if pf_m:
        prefill_tok_s = float(pf_m.group(4))
    else:
        gen_pf = _GENERIC_PREFILL_RE.search(search_text)
        if gen_pf:
            prefill_tok_s = float(gen_pf.group(1))

    if decode_tok_s is not None and not math.isfinite(decode_tok_s):
        decode_tok_s = None
    if prefill_tok_s is not None and not math.isfinite(prefill_tok_s):
        prefill_tok_s = None

    return {
        "decode_tok_s": decode_tok_s,
        "prefill_tok_s": prefill_tok_s,
    }


def extract_deterministic_output(stdout: str) -> str:
    """Strip timing/telemetry block so bit-exact hashing covers only model output."""
    if "--- METRICS ---" in stdout:
        head, _, _ = stdout.partition("--- METRICS ---")
        return head.strip()
    filtered_lines: List[str] = []
    for line in stdout.splitlines():
        stripped = line.strip()
        if _MIX_PREFILL_RE.match(stripped) or _MIX_DECODE_RE.match(stripped):
            continue
        if _GENERIC_DECODE_RE.search(stripped) or _GENERIC_PREFILL_RE.search(stripped):
            continue
        filtered_lines.append(line)
    return "\n".join(filtered_lines).strip()


def compute_output_sha256(stdout: str) -> str:
    """Compute SHA-256 hex digest of deterministic model output.

    If the engine emits an explicit `OUTPUT_SHA256=<64-hex>` line, use it directly.
    Otherwise hash the normalized deterministic output payload.
    """
    explicit = _EXPLICIT_SHA256_RE.search(stdout)
    if explicit:
        return explicit.group(1).lower()
    payload = extract_deterministic_output(stdout)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _base_env_overrides(**overrides: str) -> Dict[str, str]:
    env = {key: "0" for key in CONTROLLED_ENV_KEYS}
    env.update(overrides)
    return env


def build_arm_specs(engine: str, wave32_engine: Optional[str] = None) -> List[ArmSpec]:
    """Build the ordered list of A/B arms to benchmark against baseline."""
    arms: List[ArmSpec] = [
        ArmSpec(
            name="baseline",
            description=(
                "Baseline (STRATA_HIP_MMVQ_IL=0, STRATA_PCIE_FAST_LINK=0, "
                "STRATA_Q8_INPLACE=0, STRATA_HIP_BF16_SHORT_W32=0, STRATA_HIP_MMVQ_IL_RDNA3=0)"
            ),
            env_overrides=_base_env_overrides(),
            engine_path=engine,
            wave32_kernels_build=False,
            is_baseline=True,
        ),
        ArmSpec(
            name="mmvq_il",
            description="Opt-in interleaved MMVQ kernel (STRATA_HIP_MMVQ_IL=1)",
            env_overrides=_base_env_overrides(STRATA_HIP_MMVQ_IL="1"),
            engine_path=engine,
            wave32_kernels_build=False,
        ),
        ArmSpec(
            name="pcie_fast_link",
            description="Opt-in PCIe fast-link host/device transfer path (STRATA_PCIE_FAST_LINK=1)",
            env_overrides=_base_env_overrides(STRATA_PCIE_FAST_LINK="1"),
            engine_path=engine,
            wave32_kernels_build=False,
        ),
        ArmSpec(
            name="combo_mmvq_il_pcie_fast_link",
            description="Combined opt-in (STRATA_HIP_MMVQ_IL=1 + STRATA_PCIE_FAST_LINK=1)",
            env_overrides=_base_env_overrides(
                STRATA_HIP_MMVQ_IL="1",
                STRATA_PCIE_FAST_LINK="1",
            ),
            engine_path=engine,
            wave32_kernels_build=False,
        ),
        ArmSpec(
            name="q8_inplace",
            description="Opt-in in-place dense Q8_0 packing (STRATA_Q8_INPLACE=1, PR #9013)",
            env_overrides=_base_env_overrides(STRATA_Q8_INPLACE="1"),
            engine_path=engine,
            wave32_kernels_build=False,
        ),
        ArmSpec(
            name="bf16_short_w32",
            description=(
                "Opt-in Wave32 short-row BF16 GEMV kernel "
                "(STRATA_HIP_BF16_SHORT_W32=1, llama.cpp PR #34392)"
            ),
            env_overrides=_base_env_overrides(STRATA_HIP_BF16_SHORT_W32="1"),
            engine_path=engine,
            wave32_kernels_build=False,
        ),
        ArmSpec(
            name="mmvq_il_rdna3",
            description=(
                "Opt-in RDNA3 2-rows/block interleaved MMVQ "
                "(STRATA_HIP_MMVQ_IL_RDNA3=1, llama.cpp PR #34732)"
            ),
            env_overrides=_base_env_overrides(STRATA_HIP_MMVQ_IL_RDNA3="1"),
            engine_path=engine,
            wave32_kernels_build=False,
        ),
    ]

    if wave32_engine:
        arms.append(
            ArmSpec(
                name="wave32_kernels",
                description="Wave32 build (-DSTRATA_HIP_WAVE32_KERNELS=ON) with baseline runtime flags",
                env_overrides=_base_env_overrides(),
                engine_path=wave32_engine,
                wave32_kernels_build=True,
            )
        )
        arms.append(
            ArmSpec(
                name="wave32_kernels_combo",
                description="Wave32 build (-DSTRATA_HIP_WAVE32_KERNELS=ON) + STRATA_HIP_MMVQ_IL=1 + STRATA_PCIE_FAST_LINK=1",
                env_overrides=_base_env_overrides(
                    STRATA_HIP_MMVQ_IL="1",
                    STRATA_PCIE_FAST_LINK="1",
                ),
                engine_path=wave32_engine,
                wave32_kernels_build=True,
            )
        )

    return arms


def build_engine_command(
    engine_path: str,
    model_path: str,
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    ids: Optional[str] = DEFAULT_IDS,
    ids_file: Optional[str] = None,
    prompt: Optional[str] = None,
    extra_args: Sequence[str] = (),
) -> Tuple[str, ...]:
    """Construct the deterministic engine command line."""
    engine_name = Path(engine_path).name.lower()
    is_mix = "mix" in engine_name or model_path.lower().endswith(".mix")
    cmd: List[str] = [engine_path]
    if is_mix:
        cmd.extend(["--mix", model_path])
        if ids_file:
            cmd.extend(["--ids-file", ids_file])
        elif ids:
            cmd.extend(["--ids", ids])
        cmd.extend(["--max-tokens", str(max_tokens)])
    else:
        cmd.extend(["--model", model_path, "--max-tokens", str(max_tokens)])
        if prompt is not None:
            cmd.extend(["--prompt", prompt])
        elif ids_file:
            cmd.extend(["--ids-file", ids_file])
        elif ids:
            cmd.extend(["--ids", ids])
    if extra_args:
        cmd.extend(extra_args)
    return tuple(cmd)


def build_paired_schedule(
    arms: Sequence[ArmSpec],
    runs: int,
    model_path: str,
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    ids: Optional[str] = DEFAULT_IDS,
    ids_file: Optional[str] = None,
    prompt: Optional[str] = None,
    extra_args: Sequence[str] = (),
) -> List[Dict[str, Any]]:
    """Build an interleaved paired execution schedule (run 1: all arms, run 2: all arms, ...)."""
    if runs < 1:
        raise ValueError(f"runs must be >= 1, got {runs}")
    schedule: List[Dict[str, Any]] = []
    step_id = 0
    for run_index in range(1, runs + 1):
        for arm in arms:
            step_id += 1
            cmd = build_engine_command(
                arm.engine_path,
                model_path,
                max_tokens=max_tokens,
                ids=ids,
                ids_file=ids_file,
                prompt=prompt,
                extra_args=extra_args,
            )
            schedule.append(
                {
                    "step": step_id,
                    "run_index": run_index,
                    "arm_name": arm.name,
                    "engine": arm.engine_path,
                    "wave32_kernels_build": arm.wave32_kernels_build,
                    "env_overrides": dict(arm.env_overrides),
                    "command": list(cmd),
                }
            )
    return schedule


def _pct_delta(candidate: Optional[float], baseline: Optional[float]) -> Optional[float]:
    if candidate is None or baseline is None or baseline <= 0.0:
        return None
    return round(((candidate - baseline) / baseline) * 100.0, 4)


def _abs_delta(candidate: Optional[float], baseline: Optional[float]) -> Optional[float]:
    if candidate is None or baseline is None:
        return None
    return round(candidate - baseline, 4)


def aggregate_ab_results(
    arms: Sequence[ArmSpec],
    observations: Sequence[RunObservation],
    *,
    min_gain_pct: float = DEFAULT_MIN_GAIN_PCT,
    max_regression_pct: float = DEFAULT_MAX_REGRESSION_PCT,
) -> Dict[str, Any]:
    """Aggregate paired run observations, compute median tok/s deltas, and evaluate hard gates."""
    by_arm: Dict[str, List[RunObservation]] = {arm.name: [] for arm in arms}
    for obs in observations:
        if obs.arm_name not in by_arm:
            raise ValueError(f"Observation references unknown arm: {obs.arm_name!r}")
        by_arm[obs.arm_name].append(obs)

    baseline_arms = [a for a in arms if a.is_baseline]
    if len(baseline_arms) != 1:
        raise ValueError("Exactly one baseline arm is required.")
    baseline_arm = baseline_arms[0]
    base_obs = by_arm[baseline_arm.name]

    base_decode_vals = [o.decode_tok_s for o in base_obs if o.decode_tok_s is not None]
    base_prefill_vals = [o.prefill_tok_s for o in base_obs if o.prefill_tok_s is not None]
    base_decode_median = round(statistics.median(base_decode_vals), 4) if base_decode_vals else None
    base_prefill_median = round(statistics.median(base_prefill_vals), 4) if base_prefill_vals else None

    base_hashes = tuple(dict.fromkeys(o.output_sha256 for o in base_obs if o.output_sha256))
    baseline_ref_hash = base_hashes[0] if len(base_hashes) == 1 else None

    summaries: List[ArmSummary] = []
    for arm in arms:
        obs_list = by_arm[arm.name]
        gate_failures: List[str] = []

        all_runs_ok = bool(obs_list) and all(o.returncode == 0 for o in obs_list)
        if not obs_list:
            gate_failures.append("NO_RUNS_RECORDED")
        elif not all_runs_ok:
            bad_codes = [o.returncode for o in obs_list if o.returncode != 0]
            gate_failures.append(f"NONZERO_EXIT_CODE:{bad_codes}")

        decode_vals = tuple(o.decode_tok_s for o in obs_list if o.decode_tok_s is not None)
        prefill_vals = tuple(o.prefill_tok_s for o in obs_list if o.prefill_tok_s is not None)
        decode_median = round(statistics.median(decode_vals), 4) if decode_vals else None
        decode_min = round(min(decode_vals), 4) if decode_vals else None
        decode_max = round(max(decode_vals), 4) if decode_vals else None
        prefill_median = round(statistics.median(prefill_vals), 4) if prefill_vals else None

        if decode_median is None:
            gate_failures.append("MISSING_DECODE_TOK_S")

        unique_hashes = tuple(dict.fromkeys(o.output_sha256 for o in obs_list if o.output_sha256))
        arm_hash = unique_hashes[0] if len(unique_hashes) == 1 else None

        if arm.is_baseline:
            if len(unique_hashes) != 1:
                bit_exact_ok = False
                gate_failures.append(f"BASELINE_NON_DETERMINISTIC:hashes={list(unique_hashes)}")
            else:
                bit_exact_ok = True
        else:
            if baseline_ref_hash is None:
                bit_exact_ok = False
                gate_failures.append("BASELINE_HASH_UNAVAILABLE")
            elif len(unique_hashes) != 1:
                bit_exact_ok = False
                gate_failures.append(f"ARM_NON_DETERMINISTIC:hashes={list(unique_hashes)}")
            elif unique_hashes[0] != baseline_ref_hash:
                bit_exact_ok = False
                gate_failures.append(
                    f"BIT_EXACT_MISMATCH:expected={baseline_ref_hash},got={unique_hashes[0]}"
                )
            else:
                bit_exact_ok = True

        pswpin_total = sum(o.vmstat.pswpin_delta for o in obs_list)
        pswpout_total = sum(o.vmstat.pswpout_delta for o in obs_list)
        pgmajfault_total = sum(o.vmstat.pgmajfault_delta for o in obs_list)
        zero_ssd_ok = bool(obs_list) and all(o.vmstat.zero_ssd_ok for o in obs_list)
        if not zero_ssd_ok:
            gate_failures.append(
                f"ZERO_SSD_VIOLATION:pswpin_delta={pswpin_total},pswpout_delta={pswpout_total}"
            )

        if arm.is_baseline:
            decode_delta = 0.0 if decode_median is not None else None
            decode_delta_pct = 0.0 if decode_median is not None else None
            prefill_delta = 0.0 if prefill_median is not None else None
            prefill_delta_pct = 0.0 if prefill_median is not None else None
        else:
            decode_delta = _abs_delta(decode_median, base_decode_median)
            decode_delta_pct = _pct_delta(decode_median, base_decode_median)
            prefill_delta = _abs_delta(prefill_median, base_prefill_median)
            prefill_delta_pct = _pct_delta(prefill_median, base_prefill_median)

        if gate_failures:
            verdict = VERDICT_REJECT
        elif arm.is_baseline:
            verdict = VERDICT_BASELINE
        elif decode_delta_pct is None:
            verdict = VERDICT_REJECT
            gate_failures.append("MISSING_BASELINE_COMPARISON")
        elif decode_delta_pct >= min_gain_pct:
            verdict = VERDICT_PROMOTE
        elif decode_delta_pct <= max_regression_pct:
            verdict = VERDICT_ROLLBACK
        else:
            verdict = VERDICT_HOLD

        summaries.append(
            ArmSummary(
                arm=arm,
                runs_completed=len(obs_list),
                all_runs_ok=all_runs_ok,
                decode_tok_s_samples=decode_vals,
                decode_tok_s_median=decode_median,
                decode_tok_s_min=decode_min,
                decode_tok_s_max=decode_max,
                decode_tok_s_delta=decode_delta,
                decode_tok_s_delta_pct=decode_delta_pct,
                prefill_tok_s_median=prefill_median,
                prefill_tok_s_delta=prefill_delta,
                prefill_tok_s_delta_pct=prefill_delta_pct,
                output_sha256=arm_hash,
                unique_output_hashes=unique_hashes,
                bit_exact_ok=bit_exact_ok,
                pswpin_delta_total=pswpin_total,
                pswpout_delta_total=pswpout_total,
                pgmajfault_delta_total=pgmajfault_total,
                zero_ssd_ok=zero_ssd_ok,
                verdict=verdict,
                gate_failures=tuple(gate_failures),
            )
        )

    all_bit_exact = all(s.bit_exact_ok for s in summaries)
    all_zero_ssd = all(s.zero_ssd_ok for s in summaries)
    all_runs_succeeded = all(s.all_runs_ok for s in summaries)
    all_gates_passed = all_bit_exact and all_zero_ssd and all_runs_succeeded and all(
        s.verdict != VERDICT_REJECT for s in summaries
    )

    return {
        "baseline_output_sha256": baseline_ref_hash,
        "baseline_decode_tok_s_median": base_decode_median,
        "baseline_prefill_tok_s_median": base_prefill_median,
        "all_bit_exact": all_bit_exact,
        "all_zero_ssd": all_zero_ssd,
        "all_gates_passed": all_gates_passed,
        "arms": [s.to_dict() for s in summaries],
    }


def _default_subprocess_runner(
    command: Sequence[str],
    env: Mapping[str, str],
    timeout_s: float,
) -> Tuple[int, str, str, float]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        list(command),
        env=dict(env),
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return proc.returncode, proc.stdout, proc.stderr, elapsed_ms


def execute_paired_ab(
    arms: Sequence[ArmSpec],
    *,
    model_path: str,
    runs: int = DEFAULT_RUNS,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    ids: Optional[str] = DEFAULT_IDS,
    ids_file: Optional[str] = None,
    prompt: Optional[str] = None,
    extra_args: Sequence[str] = (),
    timeout_s: float = DEFAULT_TIMEOUT_S,
    vmstat_path: Path = Path("/proc/vmstat"),
    runner: Optional[Callable[[Sequence[str], Mapping[str, str], float], Tuple[int, str, str, float]]] = None,
    vmstat_reader: Optional[Callable[[Path], VmstatSnapshot]] = None,
) -> List[RunObservation]:
    """Execute the paired A/B schedule and return per-run observations."""
    exec_fn = runner or _default_subprocess_runner
    read_vm = vmstat_reader or read_vmstat

    observations: List[RunObservation] = []
    for run_index in range(1, runs + 1):
        for arm in arms:
            cmd = build_engine_command(
                arm.engine_path,
                model_path,
                max_tokens=max_tokens,
                ids=ids,
                ids_file=ids_file,
                prompt=prompt,
                extra_args=extra_args,
            )
            env = dict(os.environ)
            for forbidden in FORBIDDEN_ENV_KEYS:
                env.pop(forbidden, None)
            env.update(arm.env_overrides)

            vm_before = read_vm(vmstat_path)
            rc, stdout, stderr, wall_ms = exec_fn(cmd, env, timeout_s)
            vm_after = read_vm(vmstat_path)
            vm_delta = compute_vmstat_delta(vm_before, vm_after)

            metrics = parse_engine_metrics(stdout, stderr)
            out_hash = compute_output_sha256(stdout) if rc == 0 else ""
            stderr_tail = "\n".join(stderr.splitlines()[-10:]) if stderr else ""

            observations.append(
                RunObservation(
                    arm_name=arm.name,
                    run_index=run_index,
                    returncode=rc,
                    wall_ms=wall_ms,
                    decode_tok_s=metrics["decode_tok_s"],
                    prefill_tok_s=metrics["prefill_tok_s"],
                    output_sha256=out_hash,
                    vmstat=vm_delta,
                    command=cmd,
                    env_overrides=dict(arm.env_overrides),
                    stderr_tail=stderr_tail,
                )
            )
    return observations


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Write JSON atomically via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def build_dry_run_report(
    arms: Sequence[ArmSpec],
    *,
    model_path: str,
    engine_path: str,
    wave32_engine_path: Optional[str],
    runs: int,
    max_tokens: int,
    ids: Optional[str],
    ids_file: Optional[str],
    prompt: Optional[str],
    extra_args: Sequence[str],
    vmstat_path: Path,
) -> Dict[str, Any]:
    """Produce a complete hardware-free dry-run plan report."""
    schedule = build_paired_schedule(
        arms,
        runs=runs,
        model_path=model_path,
        max_tokens=max_tokens,
        ids=ids,
        ids_file=ids_file,
        prompt=prompt,
        extra_args=extra_args,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "dry_run",
        "platform": dict(TARGET_PLATFORM),
        "config": {
            "model": model_path,
            "engine": engine_path,
            "wave32_engine": wave32_engine_path,
            "runs": runs,
            "max_tokens": max_tokens,
            "ids": ids,
            "ids_file": ids_file,
            "prompt": prompt,
            "extra_args": list(extra_args),
            "vmstat_path": str(vmstat_path),
            "cmake_wave32_flag": "-DSTRATA_HIP_WAVE32_KERNELS=ON",
        },
        "gates": {
            "bit_exact_sha256": True,
            "zero_ssd_pswpin_delta": 0,
            "zero_ssd_pswpout_delta": 0,
            "forbidden_env_stripped": list(FORBIDDEN_ENV_KEYS),
        },
        "arms": [a.to_dict() for a in arms],
        "paired_schedule": schedule,
        "total_invocations": len(schedule),
    }


def _print_summary_table(report: Mapping[str, Any]) -> None:
    if report.get("mode") == "dry_run":
        print(
            f"[DRY-RUN] RX 7800 XT Opt-In Upstream A/B Plan | "
            f"arms={len(report['arms'])} | runs={report['config']['runs']} | "
            f"total_invocations={report['total_invocations']}"
        )
        print(f"  CMake Wave32 build flag : {report['config']['cmake_wave32_flag']}")
        for step in report["paired_schedule"]:
            env_str = " ".join(f"{k}={v}" for k, v in step["env_overrides"].items())
            cmd_str = " ".join(step["command"])
            print(
                f"  [{step['step']:02d}] run={step['run_index']} arm={step['arm_name']:<28} "
                f"env {env_str} {cmd_str}"
            )
        return

    agg = report["summary"]
    print(
        f"[RESULT] RX 7800 XT Opt-In Upstream A/B | "
        f"all_gates_passed={agg['all_gates_passed']} | "
        f"all_bit_exact={agg['all_bit_exact']} | "
        f"all_zero_ssd={agg['all_zero_ssd']}"
    )
    for arm_row in agg["arms"]:
        name = arm_row["arm"]["name"]
        med = arm_row["decode_tok_s_median"]
        delta_pct = arm_row["decode_tok_s_delta_pct"]
        med_str = f"{med:.2f}" if med is not None else "N/A"
        dp_str = f"{delta_pct:+.2f}%" if delta_pct is not None else "N/A"
        print(
            f"  {name:<28} | median={med_str:>8} tok/s ({dp_str:>8}) | "
            f"bit_exact={str(arm_row['bit_exact_ok']):<5} | "
            f"0-SSD={str(arm_row['zero_ssd_ok']):<5} "
            f"(in={arm_row['pswpin_delta_total']},out={arm_row['pswpout_delta_total']}) | "
            f"verdict={arm_row['verdict']}"
        )
        if arm_row["gate_failures"]:
            print(f"    gate_failures: {', '.join(arm_row['gate_failures'])}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Paired A/B benchmark harness for RX 7800 XT (gfx1101, ROCm 10.2) opt-in upstream "
            "optimizations (STRATA_HIP_MMVQ_IL=1, STRATA_PCIE_FAST_LINK=1, "
            "STRATA_Q8_INPLACE=1, STRATA_HIP_BF16_SHORT_W32=1, "
            "STRATA_HIP_MMVQ_IL_RDNA3=1, -DSTRATA_HIP_WAVE32_KERNELS=ON) "
            "with bit-exact SHA-256 and 0-SSD gating."
        )
    )
    parser.add_argument(
        "--model",
        default="",
        help="Path to model file (.mix or .gguf). Required unless --dry-run is set.",
    )
    parser.add_argument(
        "--engine",
        default=str(DEFAULT_ENGINE_REL),
        help=f"Path to Strata engine binary (default: {DEFAULT_ENGINE_REL}).",
    )
    parser.add_argument(
        "--wave32-engine",
        default=None,
        help=(
            "Optional path to a second Strata engine binary built with "
            "-DSTRATA_HIP_WAVE32_KERNELS=ON to include Wave32 binary A/B arms."
        ),
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=DEFAULT_RUNS,
        help=f"Number of paired repetitions per arm (default: {DEFAULT_RUNS}).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Max tokens to generate per run (default: {DEFAULT_MAX_TOKENS}).",
    )
    parser.add_argument(
        "--ids",
        default=DEFAULT_IDS,
        help=f"Comma-separated prompt token IDs for deterministic greedy run (default: {DEFAULT_IDS}).",
    )
    parser.add_argument(
        "--ids-file",
        default=None,
        help="Optional file containing prompt token IDs (overrides --ids).",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Optional text prompt (used for non-mix engines when provided).",
    )
    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="Additional argument passed through to the engine binary (repeatable).",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help=f"Per-run subprocess timeout in seconds (default: {DEFAULT_TIMEOUT_S}).",
    )
    parser.add_argument(
        "--vmstat-path",
        type=Path,
        default=Path("/proc/vmstat"),
        help="Path to vmstat counter file (default: /proc/vmstat).",
    )
    parser.add_argument(
        "--min-gain-pct",
        type=float,
        default=DEFAULT_MIN_GAIN_PCT,
        help=f"Minimum median decode tok/s gain %% for PROMOTE verdict (default: {DEFAULT_MIN_GAIN_PCT}).",
    )
    parser.add_argument(
        "--max-regression-pct",
        type=float,
        default=DEFAULT_MAX_REGRESSION_PCT,
        help=f"Regression %% threshold for ROLLBACK verdict (default: {DEFAULT_MAX_REGRESSION_PCT}).",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_OUT_JSON,
        help=f"Output JSON report path (default: {DEFAULT_OUT_JSON}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print and write the paired A/B plan without executing engine binaries or reading /proc/vmstat.",
    )
    return parser


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    runner: Optional[Callable[[Sequence[str], Mapping[str, str], float], Tuple[int, str, str, float]]] = None,
    vmstat_reader: Optional[Callable[[Path], VmstatSnapshot]] = None,
) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.runs < 1:
        parser.error("--runs must be >= 1")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be >= 1")

    model_path = args.model or ("/path/to/model.mix" if args.dry_run else "")
    if not args.dry_run and not model_path:
        parser.error("--model is required when --dry-run is not set")

    arms = build_arm_specs(args.engine, wave32_engine=args.wave32_engine)

    if args.dry_run:
        report = build_dry_run_report(
            arms,
            model_path=model_path,
            engine_path=args.engine,
            wave32_engine_path=args.wave32_engine,
            runs=args.runs,
            max_tokens=args.max_tokens,
            ids=args.ids,
            ids_file=args.ids_file,
            prompt=args.prompt,
            extra_args=args.extra_arg,
            vmstat_path=args.vmstat_path,
        )
        if args.out_json:
            write_json_atomic(args.out_json, report)
        _print_summary_table(report)
        return 0

    observations = execute_paired_ab(
        arms,
        model_path=model_path,
        runs=args.runs,
        max_tokens=args.max_tokens,
        ids=args.ids,
        ids_file=args.ids_file,
        prompt=args.prompt,
        extra_args=args.extra_arg,
        timeout_s=args.timeout_s,
        vmstat_path=args.vmstat_path,
        runner=runner,
        vmstat_reader=vmstat_reader,
    )
    summary = aggregate_ab_results(
        arms,
        observations,
        min_gain_pct=args.min_gain_pct,
        max_regression_pct=args.max_regression_pct,
    )
    report = {
        "schema_version": SCHEMA_VERSION,
        "mode": "execute",
        "platform": dict(TARGET_PLATFORM),
        "config": {
            "model": model_path,
            "engine": args.engine,
            "wave32_engine": args.wave32_engine,
            "runs": args.runs,
            "max_tokens": args.max_tokens,
            "ids": args.ids,
            "ids_file": args.ids_file,
            "prompt": args.prompt,
            "extra_args": list(args.extra_arg),
            "vmstat_path": str(args.vmstat_path),
            "cmake_wave32_flag": "-DSTRATA_HIP_WAVE32_KERNELS=ON",
        },
        "summary": summary,
        "observations": [o.to_dict() for o in observations],
    }
    if args.out_json:
        write_json_atomic(args.out_json, report)
    _print_summary_table(report)
    return 0 if summary["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
