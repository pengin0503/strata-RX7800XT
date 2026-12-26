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
  - STRATA_SUFFIX_PREFILL_OVERLAP=1 (R44)
  - STRATA_QSA_VERIFY_FUSED=1 (R47)
  - STRATA_SPEC_SAMPLING_COUPLING=1 (R47)
  - STRATA_TURBOQUANT_KV=1 (R47)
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

TARGET_PLATFORM = {
    "os": "Ubuntu 24.04.5 LTS",
    "gpu": "AMD Radeon RX 7800 XT",
    "arch": "gfx1101",
    "rocm": "10.2",
    "cmake_wave32_flag": "-DSTRATA_HIP_WAVE32_KERNELS=ON",
}

CONTROLLED_ENV_KEYS: Tuple[str, ...] = (
    "STRATA_HIP_MMVQ_IL",
    "STRATA_PCIE_FAST_LINK",
    "STRATA_Q8_INPLACE",
    "STRATA_HIP_BF16_SHORT_W32",
    "STRATA_HIP_MMVQ_IL_RDNA3",
    "STRATA_SUFFIX_PREFILL_OVERLAP",
    "STRATA_QSA_VERIFY_FUSED",
    "STRATA_SPEC_SAMPLING_COUPLING",
    "STRATA_TURBOQUANT_KV",
)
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
DEFAULT_PRUNE_REGRESS_PCT = 1.5
DEFAULT_SCREEN_MIN_GAIN_PCT = 0.0

SPRINT_RUNS = 1
SPRINT_MAX_TOKENS = 32
SPRINT_TIMEOUT_S = 60.0

PRESET_ARMS: Dict[str, Optional[Tuple[str, ...]]] = {
    "all": None,
    "sprint": (
        "baseline",
        "qsa_verify_fused",
        "spec_sampling_coupling",
        "q8_inplace",
    ),
    "r47": (
        "baseline",
        "suffix_prefill_overlap",
        "qsa_verify_fused",
        "spec_sampling_coupling",
        "turboquant_kv",
    ),
}

VERDICT_BASELINE = "BASELINE"
VERDICT_PROMOTE = "PROMOTE"
VERDICT_HOLD = "HOLD"
VERDICT_ROLLBACK = "ROLLBACK"
VERDICT_REJECT = "REJECT"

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

# (name, description, env_overrides_tuple, is_baseline)
_DEFAULT_ARM_TABLE: Tuple[Tuple[str, str, Tuple[Tuple[str, str], ...], bool], ...] = (
    (
        "baseline",
        "Baseline (" + ", ".join(f"{k}=0" for k in CONTROLLED_ENV_KEYS) + ")",
        (),
        True,
    ),
    ("mmvq_il", "Opt-in interleaved MMVQ kernel (STRATA_HIP_MMVQ_IL=1)", (("STRATA_HIP_MMVQ_IL", "1"),), False),
    ("pcie_fast_link", "Opt-in PCIe fast-link host/device transfer path (STRATA_PCIE_FAST_LINK=1)", (("STRATA_PCIE_FAST_LINK", "1"),), False),
    ("combo_mmvq_il_pcie_fast_link", "Combined opt-in (STRATA_HIP_MMVQ_IL=1 + STRATA_PCIE_FAST_LINK=1)", (("STRATA_HIP_MMVQ_IL", "1"), ("STRATA_PCIE_FAST_LINK", "1")), False),
    ("q8_inplace", "Opt-in in-place dense Q8_0 packing (STRATA_Q8_INPLACE=1, PR #9013)", (("STRATA_Q8_INPLACE", "1"),), False),
    ("bf16_short_w32", "Opt-in Wave32 short-row BF16 GEMV kernel (STRATA_HIP_BF16_SHORT_W32=1, llama.cpp PR #34392)", (("STRATA_HIP_BF16_SHORT_W32", "1"),), False),
    ("mmvq_il_rdna3", "Opt-in RDNA3 2-rows/block interleaved MMVQ (STRATA_HIP_MMVQ_IL_RDNA3=1, llama.cpp PR #34732)", (("STRATA_HIP_MMVQ_IL_RDNA3", "1"),), False),
    ("suffix_prefill_overlap", "Opt-in chunked suffix-drafter prompt-prefix overlap (STRATA_SUFFIX_PREFILL_OVERLAP=1, R44)", (("STRATA_SUFFIX_PREFILL_OVERLAP", "1"),), False),
    ("qsa_verify_fused", "Opt-in fused QSA speculative verify kernel (STRATA_QSA_VERIFY_FUSED=1, R47)", (("STRATA_QSA_VERIFY_FUSED", "1"),), False),
    ("spec_sampling_coupling", "Opt-in speculative sampling coupling (STRATA_SPEC_SAMPLING_COUPLING=1, R47)", (("STRATA_SPEC_SAMPLING_COUPLING", "1"),), False),
    ("turboquant_kv", "Opt-in TurboQuant polar/QJL compressed KV cache (STRATA_TURBOQUANT_KV=1, R47)", (("STRATA_TURBOQUANT_KV", "1"),), False),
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
    pruned_early: bool = False
    prune_reason: Optional[str] = None
    resumed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        out = dataclasses.asdict(self)
        out["decode_tok_s_samples"] = list(self.decode_tok_s_samples)
        out["unique_output_hashes"] = list(self.unique_output_hashes)
        out["gate_failures"] = list(self.gate_failures)
        return out


# ---------------------------------------------------------------------------
# Shared I/O, hashing, cache, gate classification, and formatting helpers
# (reused by rx7800xt_single_gpu_sprint.py and rx7800xt_first_boot_ab.py)
# ---------------------------------------------------------------------------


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


def load_json_dict(path: Path, *, encoding: str = "utf-8") -> Optional[Dict[str, Any]]:
    """Load a JSON object from disk, returning None if missing or invalid."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding=encoding))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def classify_delta_verdict(
    delta_pct: Optional[float],
    *,
    min_gain_pct: float = DEFAULT_MIN_GAIN_PCT,
    max_regression_pct: float = DEFAULT_MAX_REGRESSION_PCT,
    has_hard_failure: bool = False,
    has_soft_failure: bool = False,
    is_baseline: bool = False,
    hard_verdict: str = VERDICT_REJECT,
    strict_regression: bool = False,
) -> str:
    """Shared A/B gate verdict classifier across RX 7800 XT benchmark drivers."""
    if has_hard_failure:
        return hard_verdict
    if is_baseline:
        return VERDICT_BASELINE
    if delta_pct is None:
        return hard_verdict
    regressed = delta_pct < max_regression_pct if strict_regression else delta_pct <= max_regression_pct
    if regressed:
        return VERDICT_ROLLBACK
    if has_soft_failure or delta_pct < min_gain_pct:
        return VERDICT_HOLD
    return VERDICT_PROMOTE


def format_ab_verdict_table(report: Mapping[str, Any]) -> List[str]:
    """Format a compact A/B verdict table from an upstream opt-in A/B JSON report."""
    summary = report.get("summary")
    if not isinstance(summary, Mapping):
        return []
    arms = summary.get("arms")
    if not isinstance(arms, list) or not arms:
        return []

    lines: List[str] = [
        "",
        "A/B Verdict Table:",
        (
            f"  Gates: all_gates_passed={summary.get('all_gates_passed')} | "
            f"all_bit_exact={summary.get('all_bit_exact')} | "
            f"all_zero_ssd={summary.get('all_zero_ssd')}"
        ),
        (
            f"  {'Arm':<28} | {'Decode tok/s':>12} | {'Delta %':>8} | "
            f"{'BitExact':<8} | {'0-SSD':<5} | Verdict"
        ),
        "  " + "-" * 84,
    ]
    for row in arms:
        if not isinstance(row, Mapping):
            continue
        arm_info = row.get("arm")
        name = arm_info.get("name", "unknown") if isinstance(arm_info, Mapping) else str(row.get("name", "unknown"))
        med = row.get("decode_tok_s_median")
        delta_pct = row.get("decode_tok_s_delta_pct")
        med_str = f"{med:.2f}" if isinstance(med, (int, float)) else "N/A"
        delta_str = f"{delta_pct:+.2f}%" if isinstance(delta_pct, (int, float)) else "N/A"
        lines.append(
            f"  {name:<28} | {med_str:>12} | {delta_str:>8} | "
            f"{str(row.get('bit_exact_ok', 'N/A')):<8} | {str(row.get('zero_ssd_ok', 'N/A')):<5} | "
            f"{row.get('verdict', 'UNKNOWN')}"
        )
        failures = row.get("gate_failures")
        if isinstance(failures, list) and failures:
            lines.append(f"    gate_failures: {', '.join(str(f) for f in failures)}")
    return lines


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file, or a stable missing-path token."""
    if not path.is_file():
        return f"missing:{path}"
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_path_stat_sig(path: Path) -> str:
    """Return a compact stat signature (resolved path, size, mtime_ns) for cache keying."""
    if not path.is_file():
        return f"missing:{path}"
    st = path.stat()
    return f"{path.resolve()}:{st.st_size}:{st.st_mtime_ns}"


def build_baseline_cache_key(
    *,
    engine_path: str,
    model_path: str,
    ids: Optional[str],
    max_tokens: int,
    ids_file: Optional[str] = None,
    prompt: Optional[str] = None,
    extra_args: Sequence[str] = (),
) -> Tuple[str, Dict[str, Any]]:
    """Build deterministic baseline cache key from (engine_sha256, model_path_stat, ids, max_tokens)."""
    key_fields: Dict[str, Any] = {
        "engine_sha256": compute_file_sha256(Path(engine_path)),
        "model_path_stat": compute_path_stat_sig(Path(model_path)),
        "ids": ids,
        "max_tokens": int(max_tokens),
    }
    if ids_file is not None:
        key_fields["ids_file"] = compute_path_stat_sig(Path(ids_file))
    if prompt is not None:
        key_fields["prompt"] = prompt
    if extra_args:
        key_fields["extra_args"] = list(extra_args)
    key_digest = hashlib.sha256(json.dumps(key_fields, sort_keys=True).encode("utf-8")).hexdigest()
    return key_digest, key_fields


def load_baseline_cache_entry(cache_path: Path, key_digest: str) -> Optional[Dict[str, Any]]:
    """Load a verified baseline cache entry matching key_digest, or None on miss/corruption."""
    payload = load_json_dict(cache_path)
    if not payload:
        return None
    entries = payload.get("entries")
    if not isinstance(entries, Mapping):
        return None
    entry = entries.get(key_digest)
    if not isinstance(entry, Mapping):
        return None
    out_hash = entry.get("output_sha256")
    med = entry.get("decode_tok_s_median")
    if not isinstance(out_hash, str) or not out_hash:
        return None
    if not isinstance(med, (int, float)) or not math.isfinite(float(med)) or float(med) <= 0.0:
        return None
    return dict(entry)


def save_baseline_cache_entry(
    cache_path: Path,
    key_digest: str,
    key_fields: Mapping[str, Any],
    *,
    output_sha256: str,
    decode_tok_s_median: float,
    prefill_tok_s_median: Optional[float],
    runs_completed: int,
) -> None:
    """Persist a verified baseline entry atomically into cache_path."""
    payload = load_json_dict(cache_path) or {}
    entries = payload.get("entries")
    entries_dict: Dict[str, Any] = dict(entries) if isinstance(entries, Mapping) else {}
    entries_dict[key_digest] = {
        "key": dict(key_fields),
        "output_sha256": output_sha256,
        "decode_tok_s_median": decode_tok_s_median,
        "prefill_tok_s_median": prefill_tok_s_median,
        "runs_completed": int(runs_completed),
        "cached_at": round(time.time(), 3),
    }
    write_json_atomic(
        cache_path,
        {
            "schema_version": SCHEMA_VERSION,
            "entries": entries_dict,
        },
    )


def baseline_observation_from_cache(
    arm: ArmSpec,
    entry: Mapping[str, Any],
    command: Sequence[str],
) -> RunObservation:
    """Materialize a verified RunObservation from a cached baseline entry."""
    prefill = entry.get("prefill_tok_s_median")
    return RunObservation(
        arm_name=arm.name,
        run_index=1,
        returncode=0,
        wall_ms=0.0,
        decode_tok_s=float(entry["decode_tok_s_median"]),
        prefill_tok_s=float(prefill) if isinstance(prefill, (int, float)) else None,
        output_sha256=str(entry["output_sha256"]),
        vmstat=VmstatDelta(pswpin_delta=0, pswpout_delta=0, pgmajfault_delta=0),
        command=tuple(command),
        env_overrides=dict(arm.env_overrides),
        stderr_tail="",
    )


# ---------------------------------------------------------------------------
# Vmstat & engine output parsing
# ---------------------------------------------------------------------------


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
    """Extract decode_tok_s and prefill_tok_s from Strata engine output."""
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

    return {"decode_tok_s": decode_tok_s, "prefill_tok_s": prefill_tok_s}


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
    """Compute SHA-256 hex digest of deterministic model output."""
    explicit = _EXPLICIT_SHA256_RE.search(stdout)
    if explicit:
        return explicit.group(1).lower()
    return hashlib.sha256(extract_deterministic_output(stdout).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Arm definitions, selection, resume, and schedule building
# ---------------------------------------------------------------------------


def _base_env_overrides(**overrides: str) -> Dict[str, str]:
    env = {key: "0" for key in CONTROLLED_ENV_KEYS}
    env.update(overrides)
    return env


def build_arm_specs(engine: str, wave32_engine: Optional[str] = None) -> List[ArmSpec]:
    """Build the ordered list of A/B arms to benchmark against baseline."""
    arms = [
        ArmSpec(
            name=name,
            description=desc,
            env_overrides=_base_env_overrides(**dict(overrides)),
            engine_path=engine,
            wave32_kernels_build=False,
            is_baseline=is_base,
        )
        for name, desc, overrides, is_base in _DEFAULT_ARM_TABLE
    ]
    if wave32_engine:
        arms.extend(
            (
                ArmSpec(
                    name="wave32_kernels",
                    description="Wave32 build (-DSTRATA_HIP_WAVE32_KERNELS=ON) with baseline runtime flags",
                    env_overrides=_base_env_overrides(),
                    engine_path=wave32_engine,
                    wave32_kernels_build=True,
                ),
                ArmSpec(
                    name="wave32_kernels_combo",
                    description="Wave32 build (-DSTRATA_HIP_WAVE32_KERNELS=ON) + STRATA_HIP_MMVQ_IL=1 + STRATA_PCIE_FAST_LINK=1",
                    env_overrides=_base_env_overrides(STRATA_HIP_MMVQ_IL="1", STRATA_PCIE_FAST_LINK="1"),
                    engine_path=wave32_engine,
                    wave32_kernels_build=True,
                ),
            )
        )
    return arms


def select_arm_specs(
    all_arms: Sequence[ArmSpec],
    *,
    preset_arms: str = "all",
    arms_csv: Optional[str] = None,
) -> List[ArmSpec]:
    """Filter build_arm_specs output by --arms CSV or --preset-arms preset (always preserving baseline)."""
    arms_by_name: Dict[str, ArmSpec] = {a.name: a for a in all_arms}
    baseline_arms = [a for a in all_arms if a.is_baseline]
    if len(baseline_arms) != 1:
        raise ValueError("Exactly one baseline arm is required.")
    baseline_name = baseline_arms[0].name

    if arms_csv is not None and arms_csv.strip():
        requested = [tok.strip() for tok in arms_csv.split(",") if tok.strip()]
        unknown = [name for name in requested if name not in arms_by_name]
        if unknown:
            valid = ", ".join(arms_by_name.keys())
            raise ValueError(f"Unknown arm name(s): {', '.join(unknown)}. Valid arms: {valid}")
        ordered_names = list(dict.fromkeys([baseline_name, *requested]))
        return [arms_by_name[name] for name in ordered_names]

    if preset_arms not in PRESET_ARMS:
        valid_presets = ", ".join(PRESET_ARMS.keys())
        raise ValueError(f"Unknown preset_arms {preset_arms!r}. Valid presets: {valid_presets}")

    preset_names = PRESET_ARMS[preset_arms]
    if preset_names is None:
        return list(all_arms)
    return [arms_by_name[name] for name in preset_names if name in arms_by_name]


def _observation_from_dict(raw: Mapping[str, Any]) -> RunObservation:
    vm_raw = raw.get("vmstat") or {}
    return RunObservation(
        arm_name=str(raw["arm_name"]),
        run_index=int(raw["run_index"]),
        returncode=int(raw["returncode"]),
        wall_ms=float(raw.get("wall_ms", 0.0)),
        decode_tok_s=float(raw["decode_tok_s"]) if raw.get("decode_tok_s") is not None else None,
        prefill_tok_s=float(raw["prefill_tok_s"]) if raw.get("prefill_tok_s") is not None else None,
        output_sha256=str(raw.get("output_sha256", "")),
        vmstat=VmstatDelta(
            pswpin_delta=int(vm_raw.get("pswpin_delta", 0)),
            pswpout_delta=int(vm_raw.get("pswpout_delta", 0)),
            pgmajfault_delta=int(vm_raw.get("pgmajfault_delta", 0)),
        ),
        command=tuple(str(c) for c in (raw.get("command") or ())),
        env_overrides={str(k): str(v) for k, v in (raw.get("env_overrides") or {}).items()},
        stderr_tail=str(raw.get("stderr_tail", "")),
    )


def load_resumable_observations(
    resume_path: Path,
    arms: Sequence[ArmSpec],
    *,
    required_runs: int,
    allow_pruned: bool = False,
) -> Tuple[Dict[str, List[RunObservation]], Dict[str, str]]:
    """Load already-completed arms with matching env_overrides from a prior JSON report."""
    payload = json.loads(resume_path.read_text(encoding="utf-8"))
    raw_obs = payload.get("observations") or []

    prior_pruned: Dict[str, str] = {}
    for arm_row in (payload.get("summary") or {}).get("arms") or []:
        arm_name = (arm_row.get("arm") or {}).get("name")
        if arm_name and arm_row.get("pruned_early"):
            prior_pruned[str(arm_name)] = str(arm_row.get("prune_reason") or "RESUMED_PRUNED_EARLY")

    resumed_obs: Dict[str, List[RunObservation]] = {}
    resumed_pruned: Dict[str, str] = {}
    for arm in arms:
        expected_env = dict(arm.env_overrides)
        matched = [
            _observation_from_dict(item)
            for item in raw_obs
            if item.get("arm_name") == arm.name
            and {str(k): str(v) for k, v in (item.get("env_overrides") or {}).items()} == expected_env
        ]
        matched.sort(key=lambda o: o.run_index)
        if len(matched) >= required_runs:
            resumed_obs[arm.name] = matched[:required_runs]
        elif allow_pruned and arm.name in prior_pruned and matched:
            resumed_obs[arm.name] = matched
            resumed_pruned[arm.name] = prior_pruned[arm.name]

    return resumed_obs, resumed_pruned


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
    is_mix = "mix" in Path(engine_path).name.lower() or model_path.lower().endswith((".mix", ".mix1"))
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
    skip_arms: Sequence[str] = (),
) -> List[Dict[str, Any]]:
    """Build an interleaved paired execution schedule (run 1: all arms, run 2: all arms, ...)."""
    if runs < 1:
        raise ValueError(f"runs must be >= 1, got {runs}")
    skip_set = set(skip_arms)
    schedule: List[Dict[str, Any]] = []
    step_id = 0
    for run_index in range(1, runs + 1):
        for arm in arms:
            if arm.name in skip_set:
                continue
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


# ---------------------------------------------------------------------------
# Aggregation, early pruning, adaptive 2-stage screening, and execution
# ---------------------------------------------------------------------------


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
    pruned_arms: Optional[Mapping[str, str]] = None,
    resumed_arms: Optional[Sequence[str]] = None,
    baseline_cache_hit: bool = False,
) -> Dict[str, Any]:
    """Aggregate paired run observations, compute median tok/s deltas, and evaluate hard gates."""
    pruned_map: Dict[str, str] = dict(pruned_arms) if pruned_arms else {}
    resumed_set = set(resumed_arms or ())
    by_arm: Dict[str, List[RunObservation]] = {arm.name: [] for arm in arms}
    for obs in observations:
        if obs.arm_name not in by_arm:
            raise ValueError(f"Observation references unknown arm: {obs.arm_name!r}")
        by_arm[obs.arm_name].append(obs)

    baseline_arms = [a for a in arms if a.is_baseline]
    if len(baseline_arms) != 1:
        raise ValueError("Exactly one baseline arm is required.")
    base_obs = by_arm[baseline_arms[0].name]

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
            gate_failures.append(f"NONZERO_EXIT_CODE:{[o.returncode for o in obs_list if o.returncode != 0]}")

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
            bit_exact_ok = len(unique_hashes) == 1
            if not bit_exact_ok:
                gate_failures.append(f"BASELINE_NON_DETERMINISTIC:hashes={list(unique_hashes)}")
        elif baseline_ref_hash is None:
            bit_exact_ok = False
            gate_failures.append("BASELINE_HASH_UNAVAILABLE")
        elif len(unique_hashes) != 1:
            bit_exact_ok = False
            gate_failures.append(f"ARM_NON_DETERMINISTIC:hashes={list(unique_hashes)}")
        elif unique_hashes[0] != baseline_ref_hash:
            bit_exact_ok = False
            gate_failures.append(f"BIT_EXACT_MISMATCH:expected={baseline_ref_hash},got={unique_hashes[0]}")
        else:
            bit_exact_ok = True

        pswpin_total = sum(o.vmstat.pswpin_delta for o in obs_list)
        pswpout_total = sum(o.vmstat.pswpout_delta for o in obs_list)
        pgmajfault_total = sum(o.vmstat.pgmajfault_delta for o in obs_list)
        zero_ssd_ok = bool(obs_list) and all(o.vmstat.zero_ssd_ok for o in obs_list)
        if not zero_ssd_ok:
            gate_failures.append(f"ZERO_SSD_VIOLATION:pswpin_delta={pswpin_total},pswpout_delta={pswpout_total}")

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

        if not gate_failures and not arm.is_baseline and decode_delta_pct is None:
            gate_failures.append("MISSING_BASELINE_COMPARISON")

        verdict = classify_delta_verdict(
            decode_delta_pct,
            min_gain_pct=min_gain_pct,
            max_regression_pct=max_regression_pct,
            has_hard_failure=bool(gate_failures),
            is_baseline=arm.is_baseline,
            hard_verdict=VERDICT_REJECT,
        )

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
                pruned_early=arm.name in pruned_map,
                prune_reason=pruned_map.get(arm.name),
                resumed=arm.name in resumed_set,
            )
        )

    all_bit_exact = all(s.bit_exact_ok for s in summaries)
    all_zero_ssd = all(s.zero_ssd_ok for s in summaries)
    all_gates_passed = (
        all_bit_exact
        and all_zero_ssd
        and all(s.all_runs_ok for s in summaries)
        and all(s.verdict != VERDICT_REJECT for s in summaries)
    )

    return {
        "baseline_output_sha256": baseline_ref_hash,
        "baseline_decode_tok_s_median": base_decode_median,
        "baseline_prefill_tok_s_median": base_prefill_median,
        "baseline_cache_hit": baseline_cache_hit,
        "all_bit_exact": all_bit_exact,
        "all_zero_ssd": all_zero_ssd,
        "all_gates_passed": all_gates_passed,
        "pruned_arms": dict(pruned_map),
        "resumed_arms": sorted(resumed_set),
        "arms": [s.to_dict() for s in summaries],
    }


def _default_subprocess_runner(
    command: Sequence[str],
    env: Mapping[str, str],
    timeout_s: float,
) -> Tuple[int, str, str, float]:
    t0 = time.perf_counter()
    proc = subprocess.run(list(command), env=dict(env), capture_output=True, text=True, timeout=timeout_s)
    return proc.returncode, proc.stdout, proc.stderr, (time.perf_counter() - t0) * 1000.0


def _evaluate_early_prune_reason(
    obs: RunObservation,
    *,
    baseline_ref_hash: Optional[str],
    baseline_ref_decode: Optional[float],
    prune_regress_pct: float,
    early_prune: bool = True,
    adaptive_screen: bool = False,
    screen_min_gain_pct: float = DEFAULT_SCREEN_MIN_GAIN_PCT,
) -> Optional[str]:
    """Return a non-empty prune reason if run 1 of a candidate arm should be pruned early."""
    reasons: List[str] = []
    if obs.returncode != 0:
        reasons.append(f"NONZERO_EXIT_CODE:{obs.returncode}")
    if not obs.vmstat.zero_ssd_ok:
        reasons.append(
            f"ZERO_SSD_VIOLATION:pswpin={obs.vmstat.pswpin_delta},pswpout={obs.vmstat.pswpout_delta}"
        )
    if baseline_ref_hash is not None and obs.output_sha256 != baseline_ref_hash:
        reasons.append("BIT_EXACT_MISMATCH")
    if obs.decode_tok_s is None:
        reasons.append("MISSING_DECODE_TOK_S")
    elif baseline_ref_decode is not None and baseline_ref_decode > 0.0:
        delta_pct = ((obs.decode_tok_s - baseline_ref_decode) / baseline_ref_decode) * 100.0
        if early_prune and delta_pct < -abs(prune_regress_pct):
            reasons.append(f"DECODE_REGRESSION:{delta_pct:.2f}%<-{abs(prune_regress_pct):.2f}%")
        elif adaptive_screen and delta_pct < screen_min_gain_pct:
            reasons.append(f"SCREEN_NO_POSITIVE_SIGNAL:{delta_pct:.2f}%<{screen_min_gain_pct:.2f}%")
    return ";".join(reasons) if reasons else None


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
    early_prune: bool = False,
    prune_regress_pct: float = DEFAULT_PRUNE_REGRESS_PCT,
    adaptive_screen: bool = False,
    screen_min_gain_pct: float = DEFAULT_SCREEN_MIN_GAIN_PCT,
    resumed_observations: Optional[Mapping[str, Sequence[RunObservation]]] = None,
    pruned_arms_out: Optional[Dict[str, str]] = None,
) -> List[RunObservation]:
    """Execute the paired A/B schedule (with optional 2-stage adaptive screening) and return observations."""
    exec_fn = runner or _default_subprocess_runner
    read_vm = vmstat_reader or read_vmstat
    resumed_map = resumed_observations or {}

    pruned_arms: Dict[str, str] = {}
    baseline_ref_hash: Optional[str] = None
    baseline_ref_decode: Optional[float] = None

    for arm in arms:
        if arm.is_baseline and arm.name in resumed_map:
            base_res = resumed_map[arm.name]
            base_hashes = tuple(dict.fromkeys(o.output_sha256 for o in base_res if o.output_sha256))
            if len(base_hashes) == 1:
                baseline_ref_hash = base_hashes[0]
            base_dec = [o.decode_tok_s for o in base_res if o.decode_tok_s is not None]
            if base_dec:
                baseline_ref_decode = statistics.median(base_dec)
            break

    observations: List[RunObservation] = []
    for run_index in range(1, runs + 1):
        for arm in arms:
            if arm.name in resumed_map:
                prior_list = resumed_map[arm.name]
                if run_index - 1 < len(prior_list):
                    observations.append(prior_list[run_index - 1])
                continue
            if arm.name in pruned_arms:
                continue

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

            obs = RunObservation(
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
            observations.append(obs)

            if arm.is_baseline and run_index == 1:
                if obs.returncode == 0 and obs.output_sha256:
                    baseline_ref_hash = obs.output_sha256
                if obs.decode_tok_s is not None:
                    baseline_ref_decode = obs.decode_tok_s
            elif not arm.is_baseline and (early_prune or adaptive_screen) and runs > 1 and run_index == 1:
                reason = _evaluate_early_prune_reason(
                    obs,
                    baseline_ref_hash=baseline_ref_hash,
                    baseline_ref_decode=baseline_ref_decode,
                    prune_regress_pct=prune_regress_pct,
                    early_prune=early_prune,
                    adaptive_screen=adaptive_screen,
                    screen_min_gain_pct=screen_min_gain_pct,
                )
                if reason is not None:
                    pruned_arms[arm.name] = reason

    if pruned_arms_out is not None:
        pruned_arms_out.update(pruned_arms)
    return observations


def _build_report_config(
    *,
    model_path: str,
    engine_path: str,
    wave32_engine_path: Optional[str],
    runs: int,
    max_tokens: int,
    timeout_s: float,
    sprint: bool,
    preset_arms: str,
    arms_filter: Optional[str],
    early_prune: bool,
    prune_regress_pct: float,
    adaptive_screen: bool,
    screen_min_gain_pct: float,
    resume_path: Optional[str],
    baseline_cache_path: Optional[str],
    ids: Optional[str],
    ids_file: Optional[str],
    prompt: Optional[str],
    extra_args: Sequence[str],
    vmstat_path: Path,
) -> Dict[str, Any]:
    return {
        "model": model_path,
        "engine": engine_path,
        "wave32_engine": wave32_engine_path,
        "runs": runs,
        "max_tokens": max_tokens,
        "timeout_s": timeout_s,
        "sprint": sprint,
        "preset_arms": preset_arms,
        "arms_filter": arms_filter,
        "early_prune": early_prune,
        "prune_regress_pct": prune_regress_pct,
        "adaptive_screen": adaptive_screen,
        "screen_min_gain_pct": screen_min_gain_pct,
        "resume": resume_path,
        "baseline_cache": baseline_cache_path,
        "ids": ids,
        "ids_file": ids_file,
        "prompt": prompt,
        "extra_args": list(extra_args),
        "vmstat_path": str(vmstat_path),
        "cmake_wave32_flag": TARGET_PLATFORM["cmake_wave32_flag"],
    }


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
    timeout_s: float = DEFAULT_TIMEOUT_S,
    sprint: bool = False,
    preset_arms: str = "all",
    arms_filter: Optional[str] = None,
    early_prune: bool = False,
    prune_regress_pct: float = DEFAULT_PRUNE_REGRESS_PCT,
    adaptive_screen: bool = False,
    screen_min_gain_pct: float = DEFAULT_SCREEN_MIN_GAIN_PCT,
    resume_path: Optional[str] = None,
    resumed_arms: Sequence[str] = (),
    baseline_cache_path: Optional[str] = None,
    baseline_cache_hit: bool = False,
    skip_arms: Sequence[str] = (),
) -> Dict[str, Any]:
    """Produce a complete hardware-free dry-run plan report."""
    effective_skip = list(dict.fromkeys([*resumed_arms, *skip_arms]))
    schedule = build_paired_schedule(
        arms,
        runs=runs,
        model_path=model_path,
        max_tokens=max_tokens,
        ids=ids,
        ids_file=ids_file,
        prompt=prompt,
        extra_args=extra_args,
        skip_arms=effective_skip,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "dry_run",
        "platform": dict(TARGET_PLATFORM),
        "config": _build_report_config(
            model_path=model_path,
            engine_path=engine_path,
            wave32_engine_path=wave32_engine_path,
            runs=runs,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            sprint=sprint,
            preset_arms=preset_arms,
            arms_filter=arms_filter,
            early_prune=early_prune,
            prune_regress_pct=prune_regress_pct,
            adaptive_screen=adaptive_screen,
            screen_min_gain_pct=screen_min_gain_pct,
            resume_path=resume_path,
            baseline_cache_path=baseline_cache_path,
            ids=ids,
            ids_file=ids_file,
            prompt=prompt,
            extra_args=extra_args,
            vmstat_path=vmstat_path,
        ),
        "gates": {
            "bit_exact_sha256": True,
            "zero_ssd_pswpin_delta": 0,
            "zero_ssd_pswpout_delta": 0,
            "forbidden_env_stripped": list(FORBIDDEN_ENV_KEYS),
        },
        "arms": [a.to_dict() for a in arms],
        "resumed_arms": list(resumed_arms),
        "baseline_cache_hit": baseline_cache_hit,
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
            print(f"  [{step['step']:02d}] run={step['run_index']} arm={step['arm_name']:<28} env {env_str} {cmd_str}")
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
        tags = [
            tag
            for cond, tag in (
                (arm_row.get("pruned_early"), "PRUNED_EARLY"),
                (arm_row.get("resumed"), "RESUMED"),
                (arm_row["arm"].get("is_baseline") and agg.get("baseline_cache_hit"), "CACHED"),
            )
            if cond
        ]
        tag_str = f" [{' '.join(tags)}]" if tags else ""
        print(
            f"  {name:<28} | median={med_str:>8} tok/s ({dp_str:>8}) | "
            f"bit_exact={str(arm_row['bit_exact_ok']):<5} | "
            f"0-SSD={str(arm_row['zero_ssd_ok']):<5} "
            f"(in={arm_row['pswpin_delta_total']},out={arm_row['pswpout_delta_total']}) | "
            f"verdict={arm_row['verdict']}{tag_str}"
        )
        if arm_row.get("prune_reason"):
            print(f"    prune_reason: {arm_row['prune_reason']}")
        if arm_row["gate_failures"]:
            print(f"    gate_failures: {', '.join(arm_row['gate_failures'])}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Paired A/B benchmark harness for RX 7800 XT (gfx1101, ROCm 10.2) opt-in upstream "
            "optimizations with bit-exact SHA-256 and 0-SSD gating."
        )
    )
    parser.add_argument("--model", default="", help="Path to model file (.mix or .gguf). Required unless --dry-run is set.")
    parser.add_argument("--engine", default=str(DEFAULT_ENGINE_REL), help=f"Path to Strata engine binary (default: {DEFAULT_ENGINE_REL}).")
    parser.add_argument("--wave32-engine", default=None, help="Optional second Strata engine built with -DSTRATA_HIP_WAVE32_KERNELS=ON.")
    parser.add_argument("--runs", type=int, default=None, help=f"Paired repetitions per arm (default: {DEFAULT_RUNS}, or {SPRINT_RUNS} with --sprint).")
    parser.add_argument("--max-tokens", type=int, default=None, help=f"Max tokens per run (default: {DEFAULT_MAX_TOKENS}, or {SPRINT_MAX_TOKENS} with --sprint).")
    parser.add_argument("--ids", default=DEFAULT_IDS, help=f"Comma-separated prompt token IDs (default: {DEFAULT_IDS}).")
    parser.add_argument("--ids-file", default=None, help="Optional file containing prompt token IDs (overrides --ids).")
    parser.add_argument("--prompt", default=None, help="Optional text prompt (used for non-mix engines when provided).")
    parser.add_argument("--extra-arg", action="append", default=[], help="Additional argument passed through to the engine binary (repeatable).")
    parser.add_argument("--timeout-s", type=float, default=None, help=f"Per-run subprocess timeout in seconds (default: {DEFAULT_TIMEOUT_S}, or {SPRINT_TIMEOUT_S} with --sprint).")
    parser.add_argument("--vmstat-path", type=Path, default=Path("/proc/vmstat"), help="Path to vmstat counter file (default: /proc/vmstat).")
    parser.add_argument("--min-gain-pct", type=float, default=DEFAULT_MIN_GAIN_PCT, help=f"Minimum median decode tok/s gain %% for PROMOTE verdict (default: {DEFAULT_MIN_GAIN_PCT}).")
    parser.add_argument("--max-regression-pct", type=float, default=DEFAULT_MAX_REGRESSION_PCT, help=f"Regression %% threshold for ROLLBACK verdict (default: {DEFAULT_MAX_REGRESSION_PCT}).")
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON, help=f"Output JSON report path (default: {DEFAULT_OUT_JSON}).")
    parser.add_argument("--dry-run", action="store_true", help="Print and write the paired A/B plan without executing engine binaries.")
    parser.add_argument("--sprint", action="store_true", help=f"1/10th physical-machine time mode: runs={SPRINT_RUNS}, max_tokens={SPRINT_MAX_TOKENS}, timeout_s={SPRINT_TIMEOUT_S}, enables --early-prune and --adaptive-screen, defaults --preset-arms to sprint.")
    parser.add_argument("--preset-arms", choices=tuple(PRESET_ARMS.keys()), default=None, help="Predefined arm subset: all (11 arms), sprint (4 arms), or r47 (5 arms).")
    parser.add_argument("--arms", default=None, help="Comma-separated list of arm names (baseline always included; overrides --preset-arms).")
    parser.add_argument("--early-prune", action="store_true", help="When runs > 1, skip remaining runs for candidate arms failing gates or regressing beyond --prune-regress-pct on run 1.")
    parser.add_argument("--prune-regress-pct", type=float, default=DEFAULT_PRUNE_REGRESS_PCT, help=f"Decode tok/s regression %% threshold for --early-prune (default: {DEFAULT_PRUNE_REGRESS_PCT}).")
    parser.add_argument("--adaptive-screen", action="store_true", help="2-stage adaptive screening: run 1 screening pass per candidate arm and prune arms failing gates or < --screen-min-gain-pct before confirmation runs 2..N (enabled by default in --sprint).")
    parser.add_argument("--screen-min-gain-pct", type=float, default=DEFAULT_SCREEN_MIN_GAIN_PCT, help=f"Minimum run-1 decode tok/s gain %% required to advance to confirmation runs 2..N in --adaptive-screen (default: {DEFAULT_SCREEN_MIN_GAIN_PCT}).")
    parser.add_argument("--baseline-cache", type=Path, default=None, help="Path to JSON cache storing verified baseline hash + median tok/s keyed by (engine_sha256, model_path_stat, ids, max_tokens).")
    parser.add_argument("--resume", type=Path, default=None, help="Path to a prior JSON report; skip re-running already-completed arms whose env matches.")
    return parser


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    runner: Optional[Callable[[Sequence[str], Mapping[str, str], float], Tuple[int, str, str, float]]] = None,
    vmstat_reader: Optional[Callable[[Path], VmstatSnapshot]] = None,
) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    sprint_mode = bool(args.sprint)
    runs = args.runs if args.runs is not None else (SPRINT_RUNS if sprint_mode else DEFAULT_RUNS)
    max_tokens = args.max_tokens if args.max_tokens is not None else (SPRINT_MAX_TOKENS if sprint_mode else DEFAULT_MAX_TOKENS)
    timeout_s = args.timeout_s if args.timeout_s is not None else (SPRINT_TIMEOUT_S if sprint_mode else DEFAULT_TIMEOUT_S)
    early_prune = bool(args.early_prune or sprint_mode)
    adaptive_screen = bool(args.adaptive_screen or sprint_mode)
    preset_arms = (
        args.preset_arms
        if args.preset_arms is not None
        else ("sprint" if (sprint_mode and not args.arms) else "all")
    )

    if runs < 1:
        parser.error("--runs must be >= 1")
    if max_tokens < 1:
        parser.error("--max-tokens must be >= 1")
    if timeout_s <= 0:
        parser.error("--timeout-s must be > 0")
    if args.prune_regress_pct < 0:
        parser.error("--prune-regress-pct must be >= 0")

    model_path = args.model or ("/path/to/model.mix" if args.dry_run else "")
    if not args.dry_run and not model_path:
        parser.error("--model is required when --dry-run is not set")

    all_arms = build_arm_specs(args.engine, wave32_engine=args.wave32_engine)
    try:
        arms = select_arm_specs(all_arms, preset_arms=preset_arms, arms_csv=args.arms)
    except ValueError as exc:
        parser.error(str(exc))

    resumed_obs: Dict[str, List[RunObservation]] = {}
    pruned_arms: Dict[str, str] = {}
    if args.resume is not None:
        if not args.resume.is_file():
            parser.error(f"--resume file not found: {args.resume}")
        resumed_obs, resumed_pruned = load_resumable_observations(
            args.resume,
            arms,
            required_runs=runs,
            allow_pruned=(early_prune or adaptive_screen),
        )
        pruned_arms.update(resumed_pruned)

    resumed_arm_names = sorted(resumed_obs.keys())

    # Optional verified baseline cache lookup
    baseline_arm = next(a for a in arms if a.is_baseline)
    baseline_cache_hit = False
    cache_key_digest: Optional[str] = None
    cache_key_fields: Optional[Dict[str, Any]] = None
    exec_preloaded_obs: Dict[str, List[RunObservation]] = dict(resumed_obs)

    if args.baseline_cache is not None:
        cache_key_digest, cache_key_fields = build_baseline_cache_key(
            engine_path=baseline_arm.engine_path,
            model_path=model_path,
            ids=args.ids,
            max_tokens=max_tokens,
            ids_file=args.ids_file,
            prompt=args.prompt,
            extra_args=args.extra_arg,
        )
        if baseline_arm.name not in exec_preloaded_obs:
            cached_entry = load_baseline_cache_entry(args.baseline_cache, cache_key_digest)
            if cached_entry is not None:
                baseline_cache_hit = True
                base_cmd = build_engine_command(
                    baseline_arm.engine_path,
                    model_path,
                    max_tokens=max_tokens,
                    ids=args.ids,
                    ids_file=args.ids_file,
                    prompt=args.prompt,
                    extra_args=args.extra_arg,
                )
                exec_preloaded_obs[baseline_arm.name] = [
                    baseline_observation_from_cache(baseline_arm, cached_entry, base_cmd)
                ]

    if args.dry_run:
        report = build_dry_run_report(
            arms,
            model_path=model_path,
            engine_path=args.engine,
            wave32_engine_path=args.wave32_engine,
            runs=runs,
            max_tokens=max_tokens,
            ids=args.ids,
            ids_file=args.ids_file,
            prompt=args.prompt,
            extra_args=args.extra_arg,
            vmstat_path=args.vmstat_path,
            timeout_s=timeout_s,
            sprint=sprint_mode,
            preset_arms=preset_arms,
            arms_filter=args.arms,
            early_prune=early_prune,
            prune_regress_pct=args.prune_regress_pct,
            adaptive_screen=adaptive_screen,
            screen_min_gain_pct=args.screen_min_gain_pct,
            resume_path=str(args.resume) if args.resume else None,
            resumed_arms=resumed_arm_names,
            baseline_cache_path=str(args.baseline_cache) if args.baseline_cache else None,
            baseline_cache_hit=baseline_cache_hit,
            skip_arms=(baseline_arm.name,) if baseline_cache_hit else (),
        )
        if args.out_json:
            write_json_atomic(args.out_json, report)
        _print_summary_table(report)
        return 0

    observations = execute_paired_ab(
        arms,
        model_path=model_path,
        runs=runs,
        max_tokens=max_tokens,
        ids=args.ids,
        ids_file=args.ids_file,
        prompt=args.prompt,
        extra_args=args.extra_arg,
        timeout_s=timeout_s,
        vmstat_path=args.vmstat_path,
        runner=runner,
        vmstat_reader=vmstat_reader,
        early_prune=early_prune,
        prune_regress_pct=args.prune_regress_pct,
        adaptive_screen=adaptive_screen,
        screen_min_gain_pct=args.screen_min_gain_pct,
        resumed_observations=exec_preloaded_obs,
        pruned_arms_out=pruned_arms,
    )
    summary = aggregate_ab_results(
        arms,
        observations,
        min_gain_pct=args.min_gain_pct,
        max_regression_pct=args.max_regression_pct,
        pruned_arms=pruned_arms,
        resumed_arms=resumed_arm_names,
        baseline_cache_hit=baseline_cache_hit,
    )

    # Save verified baseline to cache on miss
    if (
        args.baseline_cache is not None
        and not baseline_cache_hit
        and cache_key_digest is not None
        and cache_key_fields is not None
    ):
        base_row = next((r for r in summary["arms"] if r["arm"]["is_baseline"]), None)
        if (
            base_row is not None
            and base_row["verdict"] == VERDICT_BASELINE
            and base_row["bit_exact_ok"]
            and base_row["zero_ssd_ok"]
            and base_row["all_runs_ok"]
            and base_row["output_sha256"]
            and base_row["decode_tok_s_median"] is not None
        ):
            save_baseline_cache_entry(
                args.baseline_cache,
                cache_key_digest,
                cache_key_fields,
                output_sha256=base_row["output_sha256"],
                decode_tok_s_median=float(base_row["decode_tok_s_median"]),
                prefill_tok_s_median=base_row["prefill_tok_s_median"],
                runs_completed=int(base_row["runs_completed"]),
            )

    report = {
        "schema_version": SCHEMA_VERSION,
        "mode": "execute",
        "platform": dict(TARGET_PLATFORM),
        "config": _build_report_config(
            model_path=model_path,
            engine_path=args.engine,
            wave32_engine_path=args.wave32_engine,
            runs=runs,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            sprint=sprint_mode,
            preset_arms=preset_arms,
            arms_filter=args.arms,
            early_prune=early_prune,
            prune_regress_pct=args.prune_regress_pct,
            adaptive_screen=adaptive_screen,
            screen_min_gain_pct=args.screen_min_gain_pct,
            resume_path=str(args.resume) if args.resume else None,
            baseline_cache_path=str(args.baseline_cache) if args.baseline_cache else None,
            ids=args.ids,
            ids_file=args.ids_file,
            prompt=args.prompt,
            extra_args=args.extra_arg,
            vmstat_path=args.vmstat_path,
        ),
        "summary": summary,
        "observations": [o.to_dict() for o in observations],
    }
    if args.out_json:
        write_json_atomic(args.out_json, report)
    _print_summary_table(report)
    return 0 if summary["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
