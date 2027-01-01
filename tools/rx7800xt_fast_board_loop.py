#!/usr/bin/env python3
"""Repeatable RX 7800 XT (gfx1101) Fast Board Validation Loop Runner.

Implements the 4-stage board validation loop from docs/NEXT_ACTION.md:
  Stage 1 — Preflight:
    Captures exact provenance (git_commit, git_dirty, binary_sha256, model_id,
    model_sha256, drafter_id, prompt_ids, context_len, flags, rocm_version),
    verifies GPU idle / VRAM headroom and strict 0-swap (SwapUsed == 0 unless
    --allow-swap-for-debug), and fails fast on invalid setup or profiler-in-timing.
  Stage 2 — Focused Smoke (Early Stop):
    Runs a short focused smoke test with live background sysfs/proc telemetry
    sampling and immediately aborts (early_stop_reason) on non-zero exit,
    NaN/Inf logits, exact-token mismatch, or swap/VRAM spill.
  Stage 3 — Controlled Paired A/B (Cold vs Warm Separated, Profiler Excluded):
    Executes interleaved paired A/B (A1, B1, A2, B2, ...) separating
    cold_load_warmup_s from warm_steady_tok_s / warm_steady_ms, computing paired
    deltas and confidence intervals. Strictly forbids rocprof/rocprofv3 and
    intrusive profiling flags/env vars during timing runs (profiling is only
    permitted in a separate --profile-stage pass).
  Stage 4 — Structured Report & Telemetry:
    Emits JSON + concise Markdown report measuring every phase separately
    (preflight_s, load_warmup_s, smoke_s, ab_s, profile_s, report_s,
    edit_to_first_valid_result_s, live GPU/thermal/power/clock/VRAM/GTT/RAM/RSS
    telemetry, and parsed Strata inference metrics).

Release Gate Preservation (--mode smoke|ab|qualify):
  - smoke and ab are always marked release_gate_eligible=false (screening only).
  - qualify exercises the checklist in simulation only. Real qualification
    remains with the standalone KLD, Needle, long-context and zero-swap gates.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import datetime as _dt
import hashlib
import json
import math
import re
import os
from pathlib import Path
import shlex
import signal
import stat
import tempfile
import statistics
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from artifact_fingerprint import DEFAULT_CACHE, HEAD_BYTES, ArtifactGroup, Fingerprint, fingerprint_many, gguf_artifact_paths, group_from_verified_parts, stat_identity, open_regular
import rx7800xt_telemetry_common as tc  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[1]
DISPLAY_CAP_MIB = 15360
HEADLESS_CAP_MIB = 15872
MODEL_HEAD_HASH_BYTES = HEAD_BYTES  # compatibility field; not an artifact identity
LAST_BUILD_META_FILENAME = ".strata_last_build_meta.json"

# Profiler executables and CLI flags forbidden during timing runs.
# NOTE: bare "--stats" is intentionally NOT forbidden (e.g. `strata --stats`
# prints lightweight decode/prefill summary lines with negligible overhead).
FORBIDDEN_PROFILER_TOKENS = (
    "rocprof",
    "rocprofv2",
    "rocprofv3",
    "omnitrace",
    "roctracer",
    "rocprofiler",
    "--hip-trace",
    "--sys-trace",
    "--kernel-trace",
    "--hsa-trace",
    "--stage-timing",
    "--rocprof",
)

# Profiler / intrusive per-op timing env vars forbidden during timed runs
# (permitted in the separate --profile-stage pass).
FORBIDDEN_PROFILER_ENV_VARS = (
    "HSA_TOOLS_LIB",
    "ROCP_METRICS",
    "ROCPROFILER_LOG",
    "ROCPROF_COUNTER_COLLECTION",
    "OMNITRACE_CONFIG_FILE",
    "STRATA_COMMIT_TIMING",
    "STRATA_DRAFT_TIMING",
    "STRATA_MTP_PROFILE",
    "STRATA_IO_STATS",
    "STRATA_ROUTE_STATS",
    "STRATA_VERIFY_PROFILE",
    "STRATA_Q4_PROFILE",
)

# Backwards-compatible alias
FORBIDDEN_PROFILER_ENV_KEYS = FORBIDDEN_PROFILER_ENV_VARS

HAZARDOUS_ENV_KEYS = (
    "HSA_OVERRIDE_GFX_VERSION",
    "GPU_MAX_HW_QUEUES",
    "STRATA_DRIVE_TEMP",
)

# Student-t critical values (two-tailed 95% CI) for df=1..30
_T_CRIT_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    25: 2.060, 30: 2.042,
}


class BoardLoopError(RuntimeError):
    """Base error for board validation loop failures."""


class PreflightError(BoardLoopError):
    """Raised when Stage 1 preflight invariants fail."""


class ProfilerInTimingError(BoardLoopError):
    """Raised when profiler flags/tools are mixed into a timing stage."""


# Backwards-compatible SSOT aliases delegating to rx7800xt_telemetry_common
SwapSnapshot = tc.SwapAndFaultSnapshot
read_swap_snapshot = tc.read_swap_and_fault_snapshot
parse_strata_output = tc.parse_strata_inference_metrics


@dataclass
class GpuSnapshot:
    gpu_busy_pct: float = 0.0
    vram_total_mib: float = 16368.0
    vram_used_mib: float = 256.0
    vram_free_mib: float = 16112.0
    gtt_used_mib: float = 0.0
    source: str = "sysfs"


@dataclass
class RunExecutionResult:
    label: str
    arm: str  # "smoke", "A", "B", "qualify_kld", "qualify_needle_32k", "qualify_long_ctx", "profile"
    returncode: int
    wall_s: float
    cold_load_warmup_s: float
    warm_steady_tok_s: float
    warm_steady_ms: float
    stdout: str = ""
    stderr: str = ""
    tokens: List[int] = field(default_factory=list)
    token_hash: str = ""
    has_nan_or_inf: bool = False
    vram_spill: bool = False
    peak_vram_mib: float = 0.0
    free_vram_mib: float = 0.0
    gpu_busy_pct: float = 0.0
    kld: Optional[float] = None
    needle_passed: Optional[int] = None
    needle_total: Optional[int] = None
    swap_pre: Optional[SwapSnapshot] = None
    swap_post: Optional[SwapSnapshot] = None
    command: List[str] = field(default_factory=list)

    # Live hardware telemetry (sampled via BackgroundTelemetrySampler during execution)
    telemetry_samples: int = 0
    gpu_busy_mean_pct: float = 0.0
    gpu_busy_p95_pct: float = 0.0
    gpu_busy_max_pct: float = 0.0
    vram_peak_mib: float = 0.0
    vram_min_free_mib: float = 0.0
    gtt_peak_mib: float = 0.0
    gtt_delta_mib: float = 0.0
    edge_temp_max_c: Optional[float] = None
    junction_temp_max_c: Optional[float] = None
    mem_temp_max_c: Optional[float] = None
    power_mean_w: Optional[float] = None
    power_max_w: Optional[float] = None
    sclk_mean_mhz: Optional[float] = None
    sclk_min_mhz: Optional[int] = None
    mclk_mean_mhz: Optional[float] = None
    fan_max_rpm: Optional[int] = None
    ram_avail_min_mib: float = 0.0
    pgmajfault_delta: int = 0
    process_max_rss_mib: float = 0.0
    thermal_throttle_suspected: bool = False
    power_profile: Optional[str] = None
    live_swap_peak_kb: int = 0
    live_swap_delta_in: int = 0
    live_swap_delta_out: int = 0
    live_swap_observed: bool = True

    # Parsed Strata inference metrics (all 5 engines)
    ttft_ms: Optional[float] = None
    prefill_tok_s: Optional[float] = None
    decode_tok_s: float = 0.0
    tpot_ms: Optional[float] = None
    mtp_accept_rate: Optional[float] = None
    spec_accept_len: Optional[float] = None
    hip_graph_hits: Optional[int] = None
    hip_graph_captures: Optional[int] = None
    hip_graph_flushes: Optional[int] = None
    expert_cache_hit_rate: Optional[float] = None
    kv_vram_hit_pct: Optional[float] = None
    tokens_generated: Optional[int] = None

    @property
    def swap_delta_in(self) -> int:
        delta_snap = 0
        if self.swap_pre is not None and self.swap_post is not None:
            delta_snap = max(0, self.swap_post.pswpin - self.swap_pre.pswpin)
        return max(delta_snap, self.live_swap_delta_in)

    @property
    def swap_delta_out(self) -> int:
        delta_snap = 0
        if self.swap_pre is not None and self.swap_post is not None:
            delta_snap = max(0, self.swap_post.pswpout - self.swap_pre.pswpout)
        return max(delta_snap, self.live_swap_delta_out)

    @property
    def swap_evidence_valid(self) -> bool:
        if not self.live_swap_observed:
            return False
        a,b=self.swap_pre,self.swap_post
        if any(s is not None and not s.observed for s in (a,b)):
            return False
        return a is None or b is None or (b.pswpin>=a.pswpin and b.pswpout>=a.pswpout)

    @property
    def had_swap_activity(self) -> bool:
        return self.swap_delta_in > 0 or self.swap_delta_out > 0 or self.live_swap_peak_kb > 0 or any(
            s is not None and s.swap_used_kb>0 for s in (self.swap_pre,self.swap_post))


# ---------------------------------------------------------------------------
# System / Provenance Probes
# ---------------------------------------------------------------------------

def probe_git_provenance(repo_root: Path) -> Tuple[str, bool]:
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        commit = "unknown"
    try:
        status = subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        dirty = bool(status)
    except Exception:
        dirty = True  # failed status is not evidence of a clean checkout
    return commit, dirty


def probe_rocm_version(rocm_path: str = "/opt/rocm") -> str:
    candidates = [
        Path(rocm_path) / ".info" / "version",
    ]
    for path in candidates:
        try:
            if path.is_file():
                val = path.read_text(encoding="utf-8", errors="ignore").strip().splitlines()
                if val:
                    return val[0].strip()
        except OSError:
            continue
    return "unknown"


def read_gpu_snapshot(drm_root: Path = Path("/sys/class/drm")) -> GpuSnapshot:
    """Delegate AMDGPU busy%/VRAM/GTT snapshot to rx7800xt_telemetry_common."""
    sample = tc.read_gpu_telemetry_sample(drm_root=drm_root, use_rocm_smi_fallback=False)
    required = (sample.gpu_busy_percent, sample.vram_total_mib, sample.vram_used_mib, sample.vram_free_mib)
    if (sample.source == "unavailable" or any(x is None or not math.isfinite(x) or x < 0 for x in required)
            or sample.gpu_busy_percent > 100 or sample.vram_total_mib <= 0
            or max(sample.vram_used_mib, sample.vram_free_mib) > sample.vram_total_mib):
        return GpuSnapshot(source="unavailable", vram_total_mib=0., vram_used_mib=0., vram_free_mib=0.)
    return GpuSnapshot(
        gpu_busy_pct=sample.gpu_busy_percent if sample.gpu_busy_percent is not None else 0.0,
        vram_total_mib=sample.vram_total_mib if sample.vram_total_mib is not None else 0.0,
        vram_used_mib=sample.vram_used_mib if sample.vram_used_mib is not None else 0.0,
        vram_free_mib=sample.vram_free_mib if sample.vram_free_mib is not None else 0.0,
        gtt_used_mib=sample.gtt_used_mib if sample.gtt_used_mib is not None else 0.0,
        source=sample.card or sample.source,
    )


def _gpu_snapshot_to_sample(snap: GpuSnapshot) -> tc.GpuTelemetrySample:
    """Adapt a legacy GpuSnapshot probe into a GpuTelemetrySample for live sampling."""
    return tc.GpuTelemetrySample(
        timestamp_s=time.monotonic(),
        source="sysfs" if snap.source != "unavailable" else "unavailable",
        card=snap.source,
        gpu_busy_percent=snap.gpu_busy_pct,
        vram_total_mib=snap.vram_total_mib,
        vram_used_mib=snap.vram_used_mib,
        vram_free_mib=snap.vram_free_mib,
        gtt_used_mib=snap.gtt_used_mib,
    )


def _newest_dirty_git_mtime(repo_root: Path, max_epoch: float) -> Optional[float]:
    """Use NUL-delimited Git paths (including rename, Unicode and newlines)."""
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--porcelain=v1", "-z", "--untracked-files=all"],
            stderr=subprocess.DEVNULL,timeout=5)
    except Exception:
        return None
    newest=None
    records=iter(out.split(b"\0"))
    for row in records:
        if len(row)<4:continue
        status=row[:2]
        # -z renames are destination first, followed by original as a
        # separate NUL record. Do not interpret the original as a status.
        if b"R" in status or b"C" in status:next(records,None)
        p=repo_root/os.fsdecode(row[3:])
        try:
            st=p.stat()
            if stat.S_ISREG(st.st_mode) and st.st_mtime<=max_epoch and (newest is None or st.st_mtime>newest):
                newest=st.st_mtime
        except OSError:continue
    return newest


def _is_valid_past_epoch(val: Any, max_epoch: float) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    try:fval = float(val)
    except (OverflowError,ValueError):return False
    return math.isfinite(fval) and 0.0 < fval <= max_epoch


def resolve_edit_timestamp(cfg: "LoopConfig", loop_start_wall: float) -> Tuple[Optional[float], str]:
    """Resolve edit/build start timestamp for edit_to_first_valid_result_s.

    Priority:
      1. Explicit --edit-timestamp CLI flag (if finite and <= loop_start_wall)
      2. <build_dir>/.strata_last_build_meta.json (`build_started_epoch`)
      3. Newest dirty git file mtime in repo_root
      4. None (falls back to loop_start_mono)
    """
    if cfg.edit_timestamp is not None and _is_valid_past_epoch(cfg.edit_timestamp, loop_start_wall):
        return (float(cfg.edit_timestamp), "cli_flag")

    # Only use metadata from the actual binary's build directory. An explicit
    # different directory is not a trustworthy timestamp source.
    try:
        binary = Path(cfg.binary).resolve(strict=True)
        build_dir = Path(cfg.build_dir).resolve() if cfg.build_dir else binary.parent
        if (not cfg.build_dir and not (build_dir/LAST_BUILD_META_FILENAME).is_file()
                and build_dir.name in ("bin","src","Release")):
            build_dir=build_dir.parent
        artifact = binary.stat()
        meta_path = build_dir / LAST_BUILD_META_FILENAME
        if not binary.is_relative_to(build_dir):raise ValueError("binary outside build")
        with open_regular(meta_path) as fd:
            before=stat_identity(os.fstat(fd.fileno()))
            raw=fd.read(1024*1024+1)
            if len(raw)>1024*1024 or before!=stat_identity(os.fstat(fd.fileno())) or before!=stat_identity(meta_path.stat()):
                raise ValueError("build handoff metadata changed or oversized")
        if meta:=json.loads(raw):
            started = meta.get("build_started_epoch")
            finished = meta.get("build_finished_epoch")
            relative=str(binary.relative_to(build_dir))
            matches=any(entry.get("path")==relative and entry.get("identity")==list(stat_identity(artifact))
                        for entry in meta.get("target_binary_artifacts",{}).values()
                        if isinstance(entry,dict))
            if (_is_valid_past_epoch(started, loop_start_wall)
                    and _is_valid_past_epoch(finished, loop_start_wall)
                    and started <= finished and artifact.st_mtime <= finished and matches):
                return (float(started), f"build_meta:{meta_path}")
    except (OSError, ValueError, AttributeError, RuntimeError):
        pass

    dirty_mtime = _newest_dirty_git_mtime(cfg.repo_root, loop_start_wall)
    if dirty_mtime is not None:
        return (dirty_mtime, "git_dirty_mtime")

    return (None, "loop_start")


# ---------------------------------------------------------------------------
# Profiler Exclusion Validator
# ---------------------------------------------------------------------------

def validate_no_profiler_in_timing(
    argv_groups: Sequence[Sequence[str]],
    env: Optional[Dict[str, str]] = None,
) -> None:
    """Strictly forbid rocprof/rocprofv3, --stage-timing, or profiler env vars during timing runs."""
    for group in argv_groups:
        for raw_token in group:
            token = raw_token.strip()
            lower = token.lower()
            base = os.path.basename(lower)
            for forbidden in FORBIDDEN_PROFILER_TOKENS:
                if (
                    lower == forbidden
                    or base == forbidden
                    or lower.startswith(forbidden + "=")
                    or (forbidden.startswith("--") and forbidden in lower)
                    or (not forbidden.startswith("--") and base.startswith(forbidden))
                ):
                    raise ProfilerInTimingError(
                        f"Profiler/trace token '{raw_token}' is strictly forbidden during timing runs. "
                        f"Use --profile-stage for a separate non-timed diagnostic pass."
                    )
    if env:
        from qualification_environment import validate_execution_environment
        try:
            validate_execution_environment(env,timed=True)
        except ValueError as exc:
            raise ProfilerInTimingError(str(exc)) from exc
        for key, val in env.items():
            val_str = str(val).strip() if val is not None else ""
            if not val_str or val_str.lower() in ("0", "false", "off"):
                continue
            if key in FORBIDDEN_PROFILER_ENV_VARS:
                raise ProfilerInTimingError(
                    f"Profiler environment variable '{key}={val}' is strictly forbidden during timing runs. "
                    f"Use --profile-stage for a separate non-timed diagnostic pass."
                )
            val_low = val_str.lower()
            if any(tok in val_low for tok in ("rocprof", "roctracer", "rocprofiler", "omnitrace")):
                raise ProfilerInTimingError(
                    f"Profiler value in '{key}={val}' is strictly forbidden during timing runs."
                )


# ---------------------------------------------------------------------------
# Early-Stop Evaluation
# ---------------------------------------------------------------------------

def evaluate_early_stop(
    result: RunExecutionResult,
    *,
    expected_tokens: Optional[Sequence[int]] = None,
    expected_token_hash: Optional[str] = None,
    allow_swap_for_debug: bool = False,
    vram_cap_mib: int = DISPLAY_CAP_MIB,
) -> Optional[str]:
    """Return a concise early_stop_reason string if the run is invalid, else None."""
    if result.returncode != 0:
        return f"nonzero_exit:{result.returncode}"
    if result.has_nan_or_inf:
        return "nan_or_inf_logits"
    if not allow_swap_for_debug:
        if result.had_swap_activity:
            return f"swap_spill:pswpin=+{result.swap_delta_in},pswpout=+{result.swap_delta_out}"
        if result.swap_post is not None and result.swap_post.swap_used_kb > 0:
            return f"swap_spill:swap_used_kb={result.swap_post.swap_used_kb}"
        if not result.swap_evidence_valid:
            return "swap_evidence_unavailable_or_reset"
    if result.vram_spill or result.free_vram_mib < 0:
        return "vram_spill"
    peak_vram = max(result.peak_vram_mib, result.vram_peak_mib)
    if peak_vram > 0 and peak_vram > float(vram_cap_mib):
        return f"vram_spill:peak={peak_vram:.1f}MiB>cap={vram_cap_mib}MiB"
    if expected_token_hash and not result.token_hash:
        return "missing_output_token_hash"
    if expected_tokens and not result.tokens:
        return "missing_output_token_ids"
    if expected_token_hash and result.token_hash != expected_token_hash:
        return f"exact_token_mismatch:hash={result.token_hash}!=expected={expected_token_hash}"
    if expected_tokens and list(result.tokens) != list(expected_tokens):
        return "exact_token_mismatch:token_ids_differ"
    return None


# ---------------------------------------------------------------------------
# Statistical Summary for Paired A/B
# ---------------------------------------------------------------------------

def _t_critical_95(df: int) -> float:
    if df <= 0:
        return 0.0
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    if df > 30:
        return 1.96
    keys = sorted(_T_CRIT_95.keys())
    for lo, hi in zip(keys, keys[1:]):
        if lo < df < hi:
            frac = (df - lo) / (hi - lo)
            return _T_CRIT_95[lo] + frac * (_T_CRIT_95[hi] - _T_CRIT_95[lo])
    return 1.96


def _token_parity(ra: RunExecutionResult, rb: RunExecutionResult) -> Optional[bool]:
    evidence = []
    if ra.tokens and rb.tokens:
        evidence.append(ra.tokens == rb.tokens)
    if ra.token_hash and rb.token_hash:
        evidence.append(ra.token_hash == rb.token_hash)
    return all(evidence) if evidence else None


def _native_timing_evidence(result: RunExecutionResult, prompt: Sequence[int], count: int) -> Optional[str]:
    if not result.tokens:
        return "missing_output_token_ids"
    if len(result.tokens) != count or result.tokens_generated != count:
        return "unexpected_output_token_count"
    # Exact canonical prompt receipts typically have one space per ID. Fast
    # compare bounded blocks, falling back to whitespace-token streaming for
    # noncanonical spacing. Never allocate two context-sized token-string lists.
    text=result.stdout
    linebreaks="\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"
    first=None;cursor=0
    while (start:=text.find("prompt ",cursor))>=0:
        cursor=start+7
        if start and text[start-1] not in linebreaks:continue
        if first is not None:return "missing_or_different_prompt_receipt"
        first=start
    if first is None:return "missing_or_different_prompt_receipt"
    start=first
    boundary=re.compile(r"[\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029]").search(text,start)
    end=boundary.start() if boundary else len(text)
    pos=start
    canonical=text.startswith("prompt :",pos,end)
    if canonical:
        pos+=8
        for off in range(0,len(prompt),4096):
            piece=" "+" ".join(map(str,prompt[off:off+4096]))
            if not text.startswith(piece,pos,end):
                canonical=False;break
            pos+=len(piece)
    if not canonical or pos!=end:
        tokens=re.compile(r"\S+").finditer(text,start,end)
        for expected in ("prompt",":"):
            m=next(tokens,None)
            if m is None or m.group()!=expected:return "missing_or_different_prompt_receipt"
        for number in prompt:
            m=next(tokens,None)
            if m is None or m.group()!=str(number):return "missing_or_different_prompt_receipt"
        if next(tokens,None) is not None:return "missing_or_different_prompt_receipt"
    if not math.isfinite(result.warm_steady_tok_s) or result.warm_steady_tok_s <= 0:
        return "missing_or_invalid_decode_rate"
    return None


def compute_paired_ab_summary(
    arm_a: Sequence[RunExecutionResult],
    arm_b: Sequence[RunExecutionResult],
) -> Dict[str, Any]:
    if len(arm_a) != len(arm_b) or not arm_a:
        raise ValueError("Paired A/B requires non-empty equal-length A and B sequences.")

    a_tok = [r.warm_steady_tok_s for r in arm_a]
    b_tok = [r.warm_steady_tok_s for r in arm_b]
    a_ms = [r.warm_steady_ms for r in arm_a]
    b_ms = [r.warm_steady_ms for r in arm_b]
    a_cold = [r.cold_load_warmup_s for r in arm_a]
    b_cold = [r.cold_load_warmup_s for r in arm_b]

    pair_deltas_tok = [b - a for a, b in zip(a_tok, b_tok)]
    pair_deltas_pct = [((b - a) / a * 100.0) if a > 0 else 0.0 for a, b in zip(a_tok, b_tok)]
    pair_deltas_ms = [b - a for a, b in zip(a_ms, b_ms)]

    n = len(pair_deltas_tok)
    mean_delta_tok = statistics.mean(pair_deltas_tok)
    median_delta_tok = statistics.median(pair_deltas_tok)
    mean_delta_pct = statistics.mean(pair_deltas_pct)
    median_delta_pct = statistics.median(pair_deltas_pct)
    median_delta_ms = statistics.median(pair_deltas_ms)

    ci95_delta_tok: Optional[List[float]] = None
    if n >= 2:
        sd = statistics.stdev(pair_deltas_tok)
        se = sd / math.sqrt(n)
        tcrit = _t_critical_95(n - 1)
        margin = tcrit * se
        ci95_delta_tok = [round(mean_delta_tok - margin, 4), round(mean_delta_tok + margin, 4)]

    pairs = []
    for idx, (ra, rb) in enumerate(zip(arm_a, arm_b), start=1):
        dt = rb.warm_steady_tok_s - ra.warm_steady_tok_s
        dp = (dt / ra.warm_steady_tok_s * 100.0) if ra.warm_steady_tok_s > 0 else 0.0
        pairs.append({
            "round": idx,
            "a_label": ra.label,
            "b_label": rb.label,
            "a_cold_load_warmup_s": round(ra.cold_load_warmup_s, 4),
            "b_cold_load_warmup_s": round(rb.cold_load_warmup_s, 4),
            "a_warm_steady_tok_s": round(ra.warm_steady_tok_s, 4),
            "b_warm_steady_tok_s": round(rb.warm_steady_tok_s, 4),
            "a_warm_steady_ms": round(ra.warm_steady_ms, 4),
            "b_warm_steady_ms": round(rb.warm_steady_ms, 4),
            "delta_tok_s": round(dt, 4),
            "delta_pct": round(dp, 4),
            "delta_ms": round(rb.warm_steady_ms - ra.warm_steady_ms, 4),
            "a_gpu_busy_mean_pct": round(ra.gpu_busy_mean_pct or ra.gpu_busy_pct, 2),
            "b_gpu_busy_mean_pct": round(rb.gpu_busy_mean_pct or rb.gpu_busy_pct, 2),
            "a_vram_peak_mib": round(max(ra.vram_peak_mib, ra.peak_vram_mib), 2),
            "b_vram_peak_mib": round(max(rb.vram_peak_mib, rb.peak_vram_mib), 2),
            "exact_token_match": _token_parity(ra, rb),
        })

    return {
        "rounds": n,
        "schedule_order": [x for pair in zip([r.label for r in arm_a], [r.label for r in arm_b]) for x in pair],
        "cold_metrics": {
            "a_cold_load_warmup_s_median": round(statistics.median(a_cold), 4),
            "b_cold_load_warmup_s_median": round(statistics.median(b_cold), 4),
            "a_cold_load_warmup_s_values": [round(x, 4) for x in a_cold],
            "b_cold_load_warmup_s_values": [round(x, 4) for x in b_cold],
        },
        "warm_metrics": {
            "a_warm_steady_tok_s_median": round(statistics.median(a_tok), 4),
            "b_warm_steady_tok_s_median": round(statistics.median(b_tok), 4),
            "a_warm_steady_tok_s_mean": round(statistics.mean(a_tok), 4),
            "b_warm_steady_tok_s_mean": round(statistics.mean(b_tok), 4),
            "a_warm_steady_ms_median": round(statistics.median(a_ms), 4),
            "b_warm_steady_ms_median": round(statistics.median(b_ms), 4),
            "paired_delta_tok_s_median": round(median_delta_tok, 4),
            "paired_delta_tok_s_mean": round(mean_delta_tok, 4),
            "paired_delta_pct_median": round(median_delta_pct, 4),
            "paired_delta_pct_mean": round(mean_delta_pct, 4),
            "paired_delta_ms_median": round(median_delta_ms, 4),
            "ci95_delta_tok_s": ci95_delta_tok,
            "all_pairs_improved": all(d > 0 for d in pair_deltas_tok),
        },
        "pairs": pairs,
    }


# ---------------------------------------------------------------------------
# Pluggable Runners (Subprocess with Live Popen Sampler / Mock)
# ---------------------------------------------------------------------------

class BaseRunner:
    def run_step(
        self,
        *,
        label: str,
        arm: str,
        cmd: List[str],
        env: Dict[str, str],
        is_timed: bool,
    ) -> RunExecutionResult:
        raise NotImplementedError


class SubprocessRunner(BaseRunner):
    def __init__(
        self,
        *,
        swap_probe: Callable[[], SwapSnapshot] = read_swap_snapshot,
        gpu_probe: Callable[[], GpuSnapshot] = read_gpu_snapshot,
        timeout_s: int = 1800,
        live_telemetry: bool = True,
        telemetry_interval_s: float = 0.2,
        live_gpu_probe: Optional[Callable[[], tc.GpuTelemetrySample]] = None,
        live_swap_probe: Optional[Callable[[], tc.SwapAndFaultSnapshot]] = None,
        rss_probe: Optional[Callable[[int], Tuple[float, float]]] = None,
        drm_root: Path = Path("/sys/class/drm"),
    ) -> None:
        self._swap_probe = swap_probe
        self._gpu_probe = gpu_probe
        self._timeout_s = timeout_s
        self._live_telemetry = live_telemetry
        self._telemetry_interval_s = telemetry_interval_s
        self._drm_root = drm_root
        self._rss_probe = rss_probe

        if live_gpu_probe is not None:
            self._live_gpu_probe: Optional[Callable[[], tc.GpuTelemetrySample]] = live_gpu_probe
        elif gpu_probe is not read_gpu_snapshot:
            self._live_gpu_probe = lambda: _gpu_snapshot_to_sample(gpu_probe())
        else:
            self._live_gpu_probe = None

        self._live_swap_probe = live_swap_probe or swap_probe

    def run_step(
        self,
        *,
        label: str,
        arm: str,
        cmd: List[str],
        env: Dict[str, str],
        is_timed: bool,
    ) -> RunExecutionResult:
        if is_timed:
            validate_no_profiler_in_timing([cmd], env)
        swap_pre = self._swap_probe()
        t0 = time.monotonic()

        sampler: Optional[tc.BackgroundTelemetrySampler] = None
        live_summary: Optional[tc.LiveTelemetrySummary] = None
        stdout = ""
        stderr = ""
        returncode = -1

        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )

        def kill_owned_group() -> None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        try:
            if self._live_telemetry:
                sampler = tc.BackgroundTelemetrySampler(
                    interval_s=self._telemetry_interval_s,
                    drm_root=self._drm_root,
                    gpu_probe=self._live_gpu_probe,
                    swap_probe=self._live_swap_probe,
                    rss_probe=self._rss_probe,
                    use_rocm_smi_fallback=False,
                )
                sampler.start(pid=proc.pid)
            try:
                stdout, stderr = proc.communicate(timeout=self._timeout_s)
                returncode = proc.returncode if proc.returncode is not None else 0
            except subprocess.TimeoutExpired:
                kill_owned_group()
                try:
                    out_tail, err_tail = proc.communicate(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.wait(timeout=5.0)
                    out_tail, err_tail = "", ""
                stdout = out_tail or ""
                stderr = (err_tail or "") + f"\n[fast_board_loop] process timed out after {self._timeout_s}s"
                returncode = 124
        except BaseException:
            # A descendant may still hold the GPU or a pipe after the leader
            # exited; cancellation must kill the owned group regardless.
            kill_owned_group()
            raise
        finally:
            try:
                if proc.poll() is None:
                    kill_owned_group()
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        pass
                for stream in (proc.stdout, proc.stderr):
                    if stream is not None and not stream.closed:
                        try:
                            stream.close()
                        except OSError:
                            pass
            finally:
                if sampler is not None:
                    live_summary = sampler.stop()

        wall_s = time.monotonic() - t0
        swap_post = self._swap_probe()
        parsed = parse_strata_output(stdout, stderr)

        # Merge live hardware telemetry with stdout-parsed fallbacks (no dead 0% metrics!)
        if live_summary is not None:
            gpu_busy_mean = live_summary.gpu_busy_mean_pct
            gpu_busy_p95 = live_summary.gpu_busy_p95_pct
            gpu_busy_max = live_summary.gpu_busy_max_pct
            vram_peak = max(parsed["peak_vram_mib"], live_summary.vram_peak_mib)
            free_vram = parsed["free_vram_mib"] if parsed["free_vram_mib"] != 0 else live_summary.vram_min_free_mib
            gpu_busy_scalar = gpu_busy_mean
        else:
            gpu_post = self._gpu_probe()
            gpu_busy_mean = gpu_post.gpu_busy_pct
            gpu_busy_p95 = gpu_post.gpu_busy_pct
            gpu_busy_max = gpu_post.gpu_busy_pct
            vram_peak = max(parsed["peak_vram_mib"], gpu_post.vram_used_mib)
            free_vram = parsed["free_vram_mib"] if parsed["free_vram_mib"] != 0 else gpu_post.vram_free_mib
            gpu_busy_scalar = gpu_post.gpu_busy_pct

        return RunExecutionResult(
            label=label,
            arm=arm,
            returncode=returncode,
            wall_s=wall_s,
            cold_load_warmup_s=parsed["cold_load_warmup_s"],
            warm_steady_tok_s=parsed["warm_steady_tok_s"],
            warm_steady_ms=parsed["warm_steady_ms"],
            stdout=stdout,
            stderr=stderr,
            tokens=parsed["tokens"],
            token_hash=parsed["token_hash"],
            has_nan_or_inf=parsed["has_nan_or_inf"],
            vram_spill=parsed["vram_spill"],
            peak_vram_mib=vram_peak,
            free_vram_mib=free_vram,
            gpu_busy_pct=gpu_busy_scalar,
            kld=parsed["kld"],
            needle_passed=parsed["needle_passed"],
            needle_total=parsed["needle_total"],
            swap_pre=swap_pre,
            swap_post=swap_post,
            command=list(cmd),
            # Live hardware telemetry
            telemetry_samples=live_summary.sample_count if live_summary is not None else 0,
            gpu_busy_mean_pct=gpu_busy_mean,
            gpu_busy_p95_pct=gpu_busy_p95,
            gpu_busy_max_pct=gpu_busy_max,
            vram_peak_mib=vram_peak,
            vram_min_free_mib=live_summary.vram_min_free_mib if live_summary is not None else free_vram,
            gtt_peak_mib=live_summary.gtt_peak_mib if live_summary is not None else 0.0,
            gtt_delta_mib=live_summary.gtt_delta_mib if live_summary is not None else 0.0,
            edge_temp_max_c=live_summary.edge_temp_max_c if live_summary is not None else None,
            junction_temp_max_c=live_summary.junction_temp_max_c if live_summary is not None else None,
            mem_temp_max_c=live_summary.mem_temp_max_c if live_summary is not None else None,
            power_mean_w=live_summary.power_mean_w if live_summary is not None else None,
            power_max_w=live_summary.power_max_w if live_summary is not None else None,
            sclk_mean_mhz=live_summary.sclk_mean_mhz if live_summary is not None else None,
            sclk_min_mhz=live_summary.sclk_min_mhz if live_summary is not None else None,
            mclk_mean_mhz=live_summary.mclk_mean_mhz if live_summary is not None else None,
            fan_max_rpm=live_summary.fan_max_rpm if live_summary is not None else None,
            ram_avail_min_mib=live_summary.ram_avail_min_mib if live_summary is not None else 0.0,
            pgmajfault_delta=live_summary.pgmajfault_delta if live_summary is not None else max(
                0, swap_post.pgmajfault - swap_pre.pgmajfault
            ),
            process_max_rss_mib=live_summary.process_max_rss_mib if live_summary is not None else 0.0,
            thermal_throttle_suspected=live_summary.thermal_throttle_suspected if live_summary is not None else False,
            power_profile=live_summary.power_profile if live_summary is not None else None,
            live_swap_peak_kb=live_summary.swap_peak_kb if live_summary is not None else 0,
            live_swap_delta_in=live_summary.swap_delta_in if live_summary is not None else 0,
            live_swap_delta_out=live_summary.swap_delta_out if live_summary is not None else 0,
            live_swap_observed=live_summary.swap_observed if live_summary is not None else True,
            # Parsed inference metrics
            ttft_ms=parsed["ttft_ms"],
            prefill_tok_s=parsed["prefill_tok_s"],
            decode_tok_s=parsed["decode_tok_s"],
            tpot_ms=parsed["tpot_ms"],
            mtp_accept_rate=parsed["mtp_accept_rate"],
            spec_accept_len=parsed["spec_accept_len"],
            hip_graph_hits=parsed["hip_graph_hits"],
            hip_graph_captures=parsed["hip_graph_captures"],
            hip_graph_flushes=parsed["hip_graph_flushes"],
            expert_cache_hit_rate=parsed["expert_cache_hit_rate"],
            kv_vram_hit_pct=parsed["kv_vram_hit_pct"],
            tokens_generated=parsed["tokens_generated"],
        )


class MockRunner(BaseRunner):
    """Deterministic hardware-free runner for state-machine & CI testing."""

    def __init__(self, scenario: str = "ok") -> None:
        self.scenario = scenario
        self.call_history: List[Tuple[str, str, List[str]]] = []

    def _hw_kwargs(self, busy: float, vram_peak: float, vram_free: float) -> Dict[str, Any]:
        return dict(
            telemetry_samples=8,
            gpu_busy_pct=busy,
            gpu_busy_mean_pct=busy,
            gpu_busy_p95_pct=min(100.0, busy + 1.5),
            gpu_busy_max_pct=min(100.0, busy + 2.0),
            peak_vram_mib=vram_peak,
            vram_peak_mib=vram_peak,
            free_vram_mib=vram_free,
            vram_min_free_mib=vram_free,
            gtt_peak_mib=320.0,
            gtt_delta_mib=18.0,
            edge_temp_max_c=64.0,
            junction_temp_max_c=80.5,
            mem_temp_max_c=74.0,
            power_mean_w=206.5,
            power_max_w=214.0,
            sclk_mean_mhz=2430.0,
            sclk_min_mhz=2390,
            mclk_mean_mhz=1218.0,
            fan_max_rpm=1820,
            ram_avail_min_mib=21500.0,
            pgmajfault_delta=0,
            process_max_rss_mib=3200.0,
            thermal_throttle_suspected=False,
            power_profile="COMPUTE",
        )

    def run_step(
        self,
        *,
        label: str,
        arm: str,
        cmd: List[str],
        env: Dict[str, str],
        is_timed: bool,
    ) -> RunExecutionResult:
        if is_timed:
            validate_no_profiler_in_timing([cmd], env)
        self.call_history.append((label, arm, list(cmd)))

        swap_pre = SwapSnapshot(swap_total_kb=0, swap_free_kb=0, swap_used_kb=0, pswpin=0, pswpout=0)
        swap_post = SwapSnapshot(swap_total_kb=0, swap_free_kb=0, swap_used_kb=0, pswpin=0, pswpout=0)

        if arm == "smoke":
            if self.scenario == "early_stop_exit":
                return RunExecutionResult(
                    label=label, arm=arm, returncode=139, wall_s=0.12,
                    cold_load_warmup_s=0.05, warm_steady_tok_s=0.0, warm_steady_ms=0.0,
                    stderr="Segmentation fault", swap_pre=swap_pre, swap_post=swap_post, command=list(cmd),
                )
            if self.scenario == "early_stop_nan":
                return RunExecutionResult(
                    label=label, arm=arm, returncode=0, wall_s=0.20,
                    cold_load_warmup_s=0.08, warm_steady_tok_s=110.0, warm_steady_ms=9.09,
                    has_nan_or_inf=True, stderr="WARNING: NaN logit detected",
                    swap_pre=swap_pre, swap_post=swap_post, command=list(cmd),
                )
            if self.scenario == "early_stop_mismatch":
                return RunExecutionResult(
                    label=label, arm=arm, returncode=0, wall_s=0.22,
                    cold_load_warmup_s=0.09, warm_steady_tok_s=118.0, warm_steady_ms=8.47,
                    tokens=[101, 202, 999], token_hash="deadbeef0000",
                    swap_pre=swap_pre, swap_post=swap_post, command=list(cmd),
                )
            if self.scenario == "early_stop_swap":
                swap_post = SwapSnapshot(swap_total_kb=1048576, swap_free_kb=1040000, swap_used_kb=8576, pswpin=0, pswpout=42)
                return RunExecutionResult(
                    label=label, arm=arm, returncode=0, wall_s=0.25,
                    cold_load_warmup_s=0.10, warm_steady_tok_s=105.0, warm_steady_ms=9.52,
                    tokens=[101, 202, 303], token_hash="a1b2c3d4e5f6",
                    swap_pre=swap_pre, swap_post=swap_post, command=list(cmd),
                )
            if self.scenario == "early_stop_vram":
                return RunExecutionResult(
                    label=label, arm=arm, returncode=0, wall_s=0.21,
                    cold_load_warmup_s=0.09, warm_steady_tok_s=95.0, warm_steady_ms=10.52,
                    vram_spill=True, peak_vram_mib=16200.0, vram_peak_mib=16200.0, free_vram_mib=-128.0,
                    swap_pre=swap_pre, swap_post=swap_post, command=list(cmd),
                )
            return RunExecutionResult(
                label=label, arm=arm, returncode=0, wall_s=0.35,
                cold_load_warmup_s=0.18, warm_steady_tok_s=118.5, warm_steady_ms=8.44,
                decode_tok_s=118.5, prefill_tok_s=4500.0, ttft_ms=112.0, tpot_ms=8.44,
                mtp_accept_rate=0.72, spec_accept_len=3.40, hip_graph_hits=64, tokens_generated=64,
                tokens=[101, 202, 303], token_hash="a1b2c3d4e5f6",
                swap_pre=swap_pre, swap_post=swap_post, command=list(cmd),
                **self._hw_kwargs(96.0, 13650.0, 1710.0),
            )

        if arm == "A":
            idx = sum(1 for _, a, _ in self.call_history if a == "A")
            tok = 220.0 + (idx - 1) * 0.2
            tpot = round(1000.0 / tok, 4)
            return RunExecutionResult(
                label=label, arm=arm, returncode=0, wall_s=1.40,
                cold_load_warmup_s=0.52, warm_steady_tok_s=tok, warm_steady_ms=tpot,
                decode_tok_s=tok, prefill_tok_s=4780.0, ttft_ms=108.0, tpot_ms=tpot,
                mtp_accept_rate=0.74, spec_accept_len=3.52, hip_graph_hits=128, tokens_generated=128,
                tokens=[101, 202, 303], token_hash="a1b2c3d4e5f6",
                swap_pre=swap_pre, swap_post=swap_post, command=list(cmd),
                **self._hw_kwargs(97.0, 13800.0, 1560.0),
            )

        if arm == "B":
            idx = sum(1 for _, a, _ in self.call_history if a == "B")
            tok = 232.0 + (idx - 1) * 0.25
            tpot = round(1000.0 / tok, 4)
            return RunExecutionResult(
                label=label, arm=arm, returncode=0, wall_s=1.35,
                cold_load_warmup_s=0.51, warm_steady_tok_s=tok, warm_steady_ms=tpot,
                decode_tok_s=tok, prefill_tok_s=4860.0, ttft_ms=104.0, tpot_ms=tpot,
                mtp_accept_rate=0.76, spec_accept_len=3.64, hip_graph_hits=128, tokens_generated=128,
                tokens=[101, 202, 303], token_hash="a1b2c3d4e5f6",
                swap_pre=swap_pre, swap_post=swap_post, command=list(cmd),
                **self._hw_kwargs(98.0, 13780.0, 1580.0),
            )

        if arm == "qualify_kld":
            kld_val = 0.015 if self.scenario == "qualify_fail_kld" else 0.0004
            return RunExecutionResult(
                label=label, arm=arm, returncode=0, wall_s=0.40,
                cold_load_warmup_s=0.10, warm_steady_tok_s=118.0, warm_steady_ms=8.47,
                decode_tok_s=118.0, tpot_ms=8.47,
                kld=kld_val, tokens=[101, 202, 303], token_hash="a1b2c3d4e5f6",
                swap_pre=swap_pre, swap_post=swap_post, command=list(cmd),
                **self._hw_kwargs(94.0, 13700.0, 1660.0),
            )

        if arm == "qualify_needle_32k":
            passed = 2 if self.scenario == "qualify_fail_needle" else 3
            return RunExecutionResult(
                label=label, arm=arm, returncode=0, wall_s=0.55,
                cold_load_warmup_s=0.12, warm_steady_tok_s=143.9, warm_steady_ms=6.95,
                decode_tok_s=143.9, tpot_ms=6.95,
                needle_passed=passed, needle_total=3,
                swap_pre=swap_pre, swap_post=swap_post, command=list(cmd),
                **self._hw_kwargs(95.0, 13900.0, 1460.0),
            )

        if arm == "qualify_long_ctx":
            return RunExecutionResult(
                label=label, arm=arm, returncode=0, wall_s=0.60,
                cold_load_warmup_s=0.15, warm_steady_tok_s=137.7, warm_steady_ms=7.26,
                decode_tok_s=137.7, tpot_ms=7.26,
                swap_pre=swap_pre, swap_post=swap_post, command=list(cmd),
                **self._hw_kwargs(96.0, 14100.0, 1260.0),
            )

        if arm == "profile":
            return RunExecutionResult(
                label=label, arm=arm, returncode=0, wall_s=0.45,
                cold_load_warmup_s=0.0, warm_steady_tok_s=0.0, warm_steady_ms=0.0,
                stdout="rocprofv3 trace saved",
                swap_pre=swap_pre, swap_post=swap_post, command=list(cmd),
                **self._hw_kwargs(92.0, 13800.0, 1560.0),
            )

        raise ValueError(f"Unknown mock arm: {arm}")


# ---------------------------------------------------------------------------
# Main State Machine
# ---------------------------------------------------------------------------

@dataclass
class LoopConfig:
    mode: str = "ab"  # "smoke" | "ab" | "qualify"
    binary: str = ""
    build_dir: str = ""
    model: str = ""
    model_id: str = ""
    drafter: str = ""
    drafter_id: str = ""
    prompt_ids: List[str] = field(default_factory=lambda: ["ja.ids", "code.ids"])
    tokens_file: str = ""
    max_new: int = 128
    context_len: int = 8192
    rounds: int = 3
    reverse_order: bool = False
    topology: str = "display"
    rocm_path: str = "/opt/rocm"
    out_dir: str = ""
    base_flags: List[str] = field(default_factory=list)
    cand_flags: List[str] = field(default_factory=list)
    extra_args: List[str] = field(default_factory=list)
    base_env: Dict[str, str] = field(default_factory=dict)
    cand_env: Dict[str, str] = field(default_factory=dict)
    expected_token_hash: str = ""
    expected_tokens: List[int] = field(default_factory=list)
    require_exact_match: bool = True
    kld_max: float = 0.006
    needle_required: int = 3
    max_idle_gpu_pct: float = 15.0
    min_vram_free_mib: float = 12000.0
    allow_swap_for_debug: bool = False
    profile_stage: bool = False
    profiler_cmd: List[str] = field(default_factory=lambda: ["rocprofv3", "--hip-trace", "--"])
    live_telemetry: bool = True
    telemetry_interval_s: float = 0.2
    no_sha_cache: bool = False
    dry_run: bool = False
    mock_runner: bool = False
    mock_scenario: str = "ok"
    edit_timestamp: Optional[float] = None
    hands_on_steps: int = 1
    compare_old_loop_s: Optional[float] = None
    repo_root: Path = REPO_ROOT

    def __post_init__(self) -> None:
        if not self.binary:
            self.binary = str((Path(self.build_dir) if self.build_dir else
                               self.repo_root / "build-rx7800xt-fast") / "strata")

    @property
    def vram_cap_mib(self) -> int:
        return HEADLESS_CAP_MIB if self.topology == "headless" else DISPLAY_CAP_MIB


def _build_arm_cmd(
    cfg: LoopConfig,
    arm_flags: Sequence[str],
    extra_override: Sequence[str] = (),
) -> List[str]:
    cmd = [cfg.binary]
    if cfg.mock_runner:
        # Legacy mock protocol, never issued to the native CLI.
        if cfg.model:
            cmd.extend(["-m", cfg.model])
        if cfg.drafter:
            cmd.extend(["--drafter", cfg.drafter])
        return cmd + ["--ctx", str(cfg.context_len)] + list(arm_flags) + cfg.extra_args + list(extra_override)
    smoke = list(extra_override) == ["--smoke"]
    cmd.extend(["--native", cfg.model, "--tokens-file", cfg.tokens_file,
                "--max-context", str(cfg.context_len), "--max-new", str(min(8, cfg.max_new) if smoke else cfg.max_new)])
    if cfg.drafter:
        cmd.extend(["--draft", "dflash2", "--draft-model", cfg.drafter, "--draft-fallback", "none"])
    return cmd + list(arm_flags) + cfg.extra_args


def _build_clean_env(base_os_env: Dict[str, str], overrides: Dict[str, str], vram_cap_mib: int) -> Dict[str, str]:
    forbidden = set(overrides).intersection(HAZARDOUS_ENV_KEYS)
    if overrides.get("STRATA_HIP_SAFE_CAP_MIB", str(vram_cap_mib)) != str(vram_cap_mib):
        forbidden.add("STRATA_HIP_SAFE_CAP_MIB")
    if forbidden:
        raise PreflightError(f"arm may not override board safety controls: {', '.join(sorted(forbidden))}")
    env = {k: v for k, v in base_os_env.items() if k not in HAZARDOUS_ENV_KEYS}
    env["STRATA_HIP_SAFE_CAP_MIB"] = str(vram_cap_mib)
    env.update(overrides)
    return env


def _aggregate_run_telemetry(
    runs: Sequence[RunExecutionResult],
    *,
    live_enabled: bool,
    interval_s: float,
    gpu_active_ratio: float,
    hands_on_steps: int,
    swap_delta_in: int,
    swap_delta_out: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Aggregate live hardware telemetry and parsed inference metrics across all executed runs."""
    busy_means = [r.gpu_busy_mean_pct if r.gpu_busy_mean_pct > 0 else r.gpu_busy_pct for r in runs if (r.gpu_busy_mean_pct > 0 or r.gpu_busy_pct > 0)]
    busy_p95s = [r.gpu_busy_p95_pct for r in runs if r.gpu_busy_p95_pct > 0]
    busy_maxs = [r.gpu_busy_max_pct for r in runs if r.gpu_busy_max_pct > 0]
    vram_peaks = [max(r.vram_peak_mib, r.peak_vram_mib) for r in runs if max(r.vram_peak_mib, r.peak_vram_mib) > 0]
    vram_min_frees = [r.vram_min_free_mib for r in runs if r.vram_min_free_mib > 0]
    gtt_peaks = [r.gtt_peak_mib for r in runs if r.gtt_peak_mib > 0]
    gtt_deltas = [r.gtt_delta_mib for r in runs]
    edge_temps = [r.edge_temp_max_c for r in runs if r.edge_temp_max_c is not None]
    junc_temps = [r.junction_temp_max_c for r in runs if r.junction_temp_max_c is not None]
    mem_temps = [r.mem_temp_max_c for r in runs if r.mem_temp_max_c is not None]
    pwr_means = [r.power_mean_w for r in runs if r.power_mean_w is not None]
    pwr_maxs = [r.power_max_w for r in runs if r.power_max_w is not None]
    sclk_means = [r.sclk_mean_mhz for r in runs if r.sclk_mean_mhz is not None]
    sclk_mins = [r.sclk_min_mhz for r in runs if r.sclk_min_mhz is not None]
    mclk_means = [r.mclk_mean_mhz for r in runs if r.mclk_mean_mhz is not None]
    fan_maxs = [r.fan_max_rpm for r in runs if r.fan_max_rpm is not None]
    ram_mins = [r.ram_avail_min_mib for r in runs if r.ram_avail_min_mib > 0]
    rss_maxs = [r.process_max_rss_mib for r in runs if r.process_max_rss_mib > 0]
    profiles = [r.power_profile for r in runs if r.power_profile]

    gpu_occ = round(statistics.mean(busy_means), 2) if busy_means else 0.0

    hw_telemetry: Dict[str, Any] = {
        "live_telemetry_enabled": live_enabled,
        "telemetry_interval_s": interval_s,
        "telemetry_sample_count": sum(r.telemetry_samples for r in runs),
        "gpu_occupancy_pct": gpu_occ,
        "gpu_active_ratio": gpu_active_ratio,
        "gpu_busy_mean_pct": gpu_occ,
        "gpu_busy_p95_pct": round(max(busy_p95s), 2) if busy_p95s else gpu_occ,
        "gpu_busy_max_pct": round(max(busy_maxs), 2) if busy_maxs else gpu_occ,
        "vram_peak_mib": round(max(vram_peaks), 2) if vram_peaks else 0.0,
        "vram_min_free_mib": round(min(vram_min_frees), 2) if vram_min_frees else 0.0,
        "gtt_peak_mib": round(max(gtt_peaks), 2) if gtt_peaks else 0.0,
        "gtt_delta_mib": round(max(gtt_deltas), 2) if gtt_deltas else 0.0,
        "edge_temp_max_c": round(max(edge_temps), 1) if edge_temps else None,
        "junction_temp_max_c": round(max(junc_temps), 1) if junc_temps else None,
        "mem_temp_max_c": round(max(mem_temps), 1) if mem_temps else None,
        "power_mean_w": round(statistics.mean(pwr_means), 2) if pwr_means else None,
        "power_max_w": round(max(pwr_maxs), 2) if pwr_maxs else None,
        "sclk_mean_mhz": round(statistics.mean(sclk_means), 1) if sclk_means else None,
        "sclk_min_mhz": min(sclk_mins) if sclk_mins else None,
        "mclk_mean_mhz": round(statistics.mean(mclk_means), 1) if mclk_means else None,
        "fan_max_rpm": max(fan_maxs) if fan_maxs else None,
        "ram_avail_min_mib": round(min(ram_mins), 2) if ram_mins else 0.0,
        "pgmajfault_delta": sum(r.pgmajfault_delta for r in runs),
        "process_max_rss_mib": round(max(rss_maxs), 2) if rss_maxs else 0.0,
        "thermal_throttle_suspected": any(r.thermal_throttle_suspected for r in runs),
        "power_profile": profiles[-1] if profiles else None,
        "hands_on_steps": hands_on_steps,
        "swap_delta_in": max(swap_delta_in, sum(r.live_swap_delta_in for r in runs)),
        "swap_delta_out": max(swap_delta_out, sum(r.live_swap_delta_out for r in runs)),
    }

    # Inference metrics (median across timed runs where present)
    ttfts = [r.ttft_ms for r in runs if r.ttft_ms is not None]
    prefills = [r.prefill_tok_s for r in runs if r.prefill_tok_s is not None]
    decodes = [r.decode_tok_s if r.decode_tok_s > 0 else r.warm_steady_tok_s for r in runs if (r.decode_tok_s > 0 or r.warm_steady_tok_s > 0)]
    tpots = [r.tpot_ms for r in runs if r.tpot_ms is not None]
    accs = [r.mtp_accept_rate for r in runs if r.mtp_accept_rate is not None]
    spec_lens = [r.spec_accept_len for r in runs if r.spec_accept_len is not None]
    graph_hits = [r.hip_graph_hits for r in runs if r.hip_graph_hits is not None]
    graph_caps = [r.hip_graph_captures for r in runs if r.hip_graph_captures is not None]
    graph_flushes = [r.hip_graph_flushes for r in runs if r.hip_graph_flushes is not None]
    exp_hits = [r.expert_cache_hit_rate for r in runs if r.expert_cache_hit_rate is not None]
    kv_hits = [r.kv_vram_hit_pct for r in runs if r.kv_vram_hit_pct is not None]
    tok_gens = [r.tokens_generated for r in runs if r.tokens_generated is not None]

    inf_telemetry: Dict[str, Any] = {
        "ttft_ms": round(statistics.median(ttfts), 4) if ttfts else None,
        "prefill_tok_s": round(statistics.median(prefills), 2) if prefills else None,
        "decode_tok_s": round(statistics.median(decodes), 2) if decodes else 0.0,
        "tpot_ms": round(statistics.median(tpots), 4) if tpots else None,
        "mtp_accept_rate": round(statistics.median(accs), 4) if accs else None,
        "spec_accept_len": round(statistics.median(spec_lens), 4) if spec_lens else None,
        "hip_graph_hits": sum(graph_hits) if graph_hits else None,
        "hip_graph_captures": sum(graph_caps) if graph_caps else None,
        "hip_graph_flushes": sum(graph_flushes) if graph_flushes else None,
        "expert_cache_hit_rate": round(statistics.median(exp_hits), 4) if exp_hits else None,
        "kv_vram_hit_pct": round(statistics.median(kv_hits), 2) if kv_hits else None,
        "tokens_generated": sum(tok_gens) if tok_gens else None,
    }
    return hw_telemetry, inf_telemetry


def run_board_loop(
    cfg: LoopConfig,
    *,
    runner: Optional[BaseRunner] = None,
    swap_probe: Callable[[], SwapSnapshot] = read_swap_snapshot,
    gpu_probe: Callable[[], GpuSnapshot] = read_gpu_snapshot,
    os_env: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Execute the 4-stage RX 7800 XT fast board validation loop and write reports."""
    if cfg.mode not in ("smoke", "ab", "qualify"):
        raise ValueError(f"Invalid --mode {cfg.mode!r}; expected smoke|ab|qualify")
    if cfg.rounds < 1:
        raise ValueError(f"--rounds must be >= 1 (got {cfg.rounds})")

    for name, value, lo, hi in (
        ("max-idle-gpu-pct", cfg.max_idle_gpu_pct, 0, 100),
        ("min-vram-free-mib", cfg.min_vram_free_mib, 0, math.inf),
        ("kld-max", cfg.kld_max, 0, math.inf),
        ("telemetry-interval-s", cfg.telemetry_interval_s, 0, math.inf),
    ):
        if not math.isfinite(value) or not lo <= value <= hi or (name == "telemetry-interval-s" and not value):
            raise PreflightError(f"invalid --{name}: {value}")
    if cfg.profile_stage and not cfg.profiler_cmd:
        raise PreflightError("--profile-stage requires a profiler command")

    native = not cfg.mock_runner
    prompt_tokens: List[int] = []
    prompt_sha: Optional[str] = None
    prompt_fp: Optional[Fingerprint] = None
    if native:
        if cfg.mode == "qualify":
            raise PreflightError("native qualify is not wired: use the standalone KLD, 32K Needle and long-context gates")
        if not cfg.model or not cfg.tokens_file or cfg.max_new <= 0:
            raise PreflightError("native screening requires --model, --tokens-file and positive --max-new")
        for arg in cfg.base_flags + cfg.cand_flags + cfg.extra_args:
            if arg in {"--native", "--pack", "--tokens", "--tokens-file", "--max-context", "--max-new",
                        "--draft", "--draft-model", "--draft-fallback", "--serve", "--stop-eos", "--help", "-h"}:
                raise PreflightError(f"{arg} may not override the native screening workload")
        try:
            prompt_path = Path(cfg.tokens_file)
            with open_regular(prompt_path) as prompt_fd:
                prompt_stamp = stat_identity(os.fstat(prompt_fd.fileno()))
                prompt_data = prompt_fd.read()
                if (prompt_stamp != stat_identity(os.fstat(prompt_fd.fileno()))
                        or prompt_stamp != stat_identity(prompt_path.stat())):
                    raise OSError("prompt changed while reading")
            fields = re.findall(rb"[^, \t\r\n\v\f]+", prompt_data)
            if any(not t.isdigit() for t in fields):
                raise ValueError("nondecimal token ID")
            prompt_tokens = [int(t) for t in fields]
        except (OSError, ValueError) as exc:
            raise PreflightError(f"invalid --tokens-file: {exc}") from exc
        if not prompt_tokens or any(t < 0 or t > 2147483647 for t in prompt_tokens):
            raise PreflightError("invalid or empty --tokens-file")
        if len(prompt_tokens) + cfg.max_new > cfg.context_len:
            raise PreflightError("context must fit the prompt and all generated tokens")
        if cfg.drafter and not Path(cfg.drafter).is_file():
            raise PreflightError(f"DFlash2 pack not found: {cfg.drafter}")
        prompt_sha = hashlib.sha256(prompt_data).hexdigest()
        prompt_fp = Fingerprint(prompt_sha, hashlib.sha256(prompt_data[:HEAD_BYTES]).hexdigest(),
                                prompt_stamp, False)

    loop_start_wall = time.time()
    loop_start_mono = time.monotonic()
    first_valid_mono: Optional[float] = None

    active_os_env = dict(os.environ) if os_env is None else dict(os_env)

    # ------------------------------------------------------------------
    # Stage 1 — Preflight
    # ------------------------------------------------------------------
    t_pre0 = time.monotonic()

    # Strictly forbid profiler flags/env in timing runs BEFORE anything else.
    base_env = _build_clean_env(active_os_env, cfg.base_env, cfg.vram_cap_mib)
    cand_env = _build_clean_env(active_os_env, cfg.cand_env, cfg.vram_cap_mib)
    for flags, env in ((cfg.base_flags, base_env), (cfg.cand_flags, cand_env)):
        validate_no_profiler_in_timing([flags, cfg.extra_args], env)

    git_commit, git_dirty = probe_git_provenance(cfg.repo_root)
    rocm_version = probe_rocm_version(cfg.rocm_path)
    binary_path = Path(cfg.binary) if cfg.binary else None
    model_path = Path(cfg.model) if cfg.model else None
    drafter_path = Path(cfg.drafter) if cfg.drafter else None

    provenance: Dict[str, Any] = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "binary_path": cfg.binary,
        "binary_sha256": None,
        "model_id": cfg.model_id or (model_path.name if model_path and cfg.model else "unspecified"),
        "model_path": cfg.model,
        "model_sha256_head": None,
        "model_sha256": None,
        "drafter_id": cfg.drafter_id or (drafter_path.name if drafter_path and cfg.drafter else "none"),
        "drafter_path": cfg.drafter,
        "drafter_sha256_head": None,
        "drafter_sha256": None,
        "prompt_ids": [cfg.tokens_file] if native else list(cfg.prompt_ids),
        "tokens_file_sha256": prompt_sha,
        "max_new": cfg.max_new if native else None,
        "context_len": cfg.context_len,
        "topology": cfg.topology,
        "vram_cap_mib": cfg.vram_cap_mib,
        "flags": {
            "base_flags": list(cfg.base_flags),
            "cand_flags": list(cfg.cand_flags),
            "extra_args": list(cfg.extra_args),
            "base_env": dict(cfg.base_env),
            "cand_env": dict(cfg.cand_env),
        },
        "rocm_version": rocm_version,
    }

    swap_pre = swap_probe()
    gpu_pre = gpu_probe()
    preflight_checks: List[Dict[str, Any]] = []
    preflight_errors: List[str] = []

    # 1a. 0-swap check
    if not swap_pre.observed:
        msg="0-swap evidence unavailable in preflight"
        permitted=cfg.mock_runner or cfg.dry_run or cfg.allow_swap_for_debug
        preflight_checks.append({"check":"zero_swap","status":"WARN" if permitted else "FAIL","detail":msg})
        if not permitted:preflight_errors.append(msg)
    elif swap_pre.swap_used_kb > 0:
        if cfg.allow_swap_for_debug:
            preflight_checks.append({
                "check": "zero_swap",
                "status": "WARN",
                "detail": f"SwapUsed={swap_pre.swap_used_kb} KiB allowed via --allow-swap-for-debug (not release-eligible)",
            })
        else:
            msg = f"0-swap violated in preflight: SwapUsed={swap_pre.swap_used_kb} KiB (pass --allow-swap-for-debug only for local debugging)"
            preflight_checks.append({"check": "zero_swap", "status": "FAIL", "detail": msg})
            preflight_errors.append(msg)
    else:
        preflight_checks.append({
            "check": "zero_swap",
            "status": "PASS",
            "detail": f"SwapUsed=0 KiB (pswpin={swap_pre.pswpin}, pswpout={swap_pre.pswpout})",
        })

    # 1b. GPU idle & VRAM headroom check
    if gpu_pre.source == "unavailable" and (cfg.dry_run or cfg.mock_runner):
        preflight_checks.append({
            "check": "gpu_idle_and_vram",
            "status": "WARN",
            "detail": "GPU sysfs unavailable (permitted in --dry-run/--mock-runner)",
        })
    elif gpu_pre.source == "unavailable":
        msg = "RX 7800 XT GPU sysfs metrics unavailable; cannot verify idle/VRAM headroom"
        preflight_checks.append({"check": "gpu_idle_and_vram", "status": "FAIL", "detail": msg})
        preflight_errors.append(msg)
    else:
        if gpu_pre.gpu_busy_pct > cfg.max_idle_gpu_pct:
            msg = f"GPU not idle: busy={gpu_pre.gpu_busy_pct:.1f}% > max {cfg.max_idle_gpu_pct:.1f}%"
            preflight_checks.append({"check": "gpu_idle", "status": "FAIL", "detail": msg})
            preflight_errors.append(msg)
        else:
            preflight_checks.append({
                "check": "gpu_idle",
                "status": "PASS",
                "detail": f"busy={gpu_pre.gpu_busy_pct:.1f}% <= {cfg.max_idle_gpu_pct:.1f}%",
            })
        if gpu_pre.vram_free_mib < cfg.min_vram_free_mib:
            msg = f"Insufficient free VRAM: {gpu_pre.vram_free_mib:.1f} MiB < min {cfg.min_vram_free_mib:.1f} MiB"
            preflight_checks.append({"check": "vram_headroom", "status": "FAIL", "detail": msg})
            preflight_errors.append(msg)
        else:
            preflight_checks.append({
                "check": "vram_headroom",
                "status": "PASS",
                "detail": f"free={gpu_pre.vram_free_mib:.1f} MiB >= {cfg.min_vram_free_mib:.1f} MiB",
            })

    # 1c. Binary & model existence check (real hardware mode only)
    if not cfg.dry_run and not cfg.mock_runner:
        if not binary_path or not binary_path.is_file() or not os.access(binary_path, os.X_OK):
            msg = f"Binary not found or not executable: {cfg.binary}"
            preflight_checks.append({"check": "binary_exists", "status": "FAIL", "detail": msg})
            preflight_errors.append(msg)
        else:
            preflight_checks.append({"check": "binary_exists", "status": "PASS", "detail": str(binary_path)})
        if cfg.model and (not model_path or not model_path.is_file()):
            msg = f"Model file not found: {cfg.model}"
            preflight_checks.append({"check": "model_exists", "status": "FAIL", "detail": msg})
            preflight_errors.append(msg)

    if preflight_errors:
        raise PreflightError("; ".join(preflight_errors))

    # Only touch large artifacts after cheap preflight. A plan is not a measurement.
    artifacts: dict[str, ArtifactGroup] = {}
    if not cfg.dry_run:
        memo: dict = {}
        if prompt_fp is not None:
            artifacts["tokens_file"] = ArtifactGroup(prompt_fp.sha256,
                                                     ((Path(cfg.tokens_file), prompt_fp),))
            memo[prompt_fp.identity] = prompt_fp
        groups = {}
        for name,path in (("binary",binary_path),("model",model_path),("drafter",drafter_path)):
            if path is None or (cfg.mock_runner and not path.is_file()):
                continue
            groups[name] = gguf_artifact_paths(path) if name in ("model","drafter") else (path,)
        paths=tuple(dict.fromkeys(p for group in groups.values() for p in group))
        try:
            by_path=dict(zip(paths,fingerprint_many(paths,memo=memo,cache_path=None if cfg.no_sha_cache else DEFAULT_CACHE)))
            for name,group in groups.items():
                artifacts[name]=group_from_verified_parts((p,by_path[p]) for p in group)
        except OSError as exc:
            raise PreflightError(f"cannot verify artifact set: {exc}") from exc
        for name in groups:
            fp=artifacts[name]
            provenance[name+"_sha256"]=fp.sha256
            if name!="binary":
                provenance[name+"_sha256_head"]=fp.head_sha256
            if name in ("model","drafter"):
                provenance[name+"_shards"]=fp.manifest()
                provenance[name+"_digest_schema"]="sha256" if len(fp.parts)==1 else "strata-gguf-shards-v1"
    provenance["artifact_digest_cache_hits"] = {name: fp.cache_hit for name, fp in artifacts.items()}

    def changed_artifact() -> Optional[str]:
        for name, fp in artifacts.items():
            if not fp.still_current():
                return f"artifact_changed_during_run:{name}"
        return None

    changed = changed_artifact()
    if changed:
        raise PreflightError(changed)
    preflight_s = time.monotonic() - t_pre0

    # Reserve the report destination before taking board time. Independent
    # invocations in the same second must never overwrite one another.
    try:
        if cfg.out_dir:
            out_dir = Path(cfg.out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
        else:
            root = cfg.repo_root / "bench-results" / "fast_board_loop"
            root.mkdir(parents=True, exist_ok=True)
            prefix = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ-")
            out_dir = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
    except OSError as exc:
        raise PreflightError(f"cannot prepare board report directory: {exc}") from exc

    # Select runner
    if runner is None:
        if cfg.mock_runner:
            runner = MockRunner(scenario=cfg.mock_scenario)
        else:
            runner = SubprocessRunner(
                swap_probe=swap_probe,
                gpu_probe=gpu_probe,
                live_telemetry=cfg.live_telemetry,
                telemetry_interval_s=cfg.telemetry_interval_s,
            )

    # Each completed observation survives Ctrl-C, a subsequent timeout or
    # process loss. Keep it diagnostic: partial rows never constitute an A/B
    # pair, qualification, or permission to reuse timings in a new campaign.
    progress_path=None
    def progress(event, **payload):
        if progress_path is None:
            return
        with progress_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(event=event,release_gate_eligible=False,**payload))+"\n")
            stream.flush()
            os.fsync(stream.fileno())

    if not cfg.dry_run:
        fd, filename = tempfile.mkstemp(prefix="board-progress-",suffix=".jsonl",dir=out_dir)
        os.close(fd)
        progress_path=Path(filename)
        progress("started", mock_runner=cfg.mock_runner, mode=cfg.mode, provenance=provenance)

    def record_step(**kwargs):
        result=runner.run_step(**kwargs)
        # Avoid copying the full generated token array and logs on every arm.
        compact={key:getattr(result,key) for key in (
            "label","arm","returncode","wall_s","cold_load_warmup_s",
            "warm_steady_tok_s","warm_steady_ms","prefill_tok_s","decode_tok_s",
            "token_hash","tokens_generated","peak_vram_mib","has_nan_or_inf",
            "vram_spill","command","kld","needle_passed","needle_total")}
        compact.update(token_count=len(result.tokens),swap_delta_in=result.swap_delta_in,
                       swap_delta_out=result.swap_delta_out,swap_evidence_valid=result.swap_evidence_valid,
                       stderr_tail=result.stderr[-4096:],stdout_tail=result.stdout[-4096:])
        progress("observation",result=compact,timed=kwargs["is_timed"])
        return result

    # Phase timing & stage accumulators
    load_warmup_s = 0.0
    smoke_s = 0.0
    ab_s = 0.0
    profile_s = 0.0
    gpu_active_s = 0.0

    early_stop_reason: Optional[str] = None
    smoke_result: Optional[RunExecutionResult] = None
    ab_attempts: List[RunExecutionResult] = []
    arm_a_results: List[RunExecutionResult] = []
    arm_b_results: List[RunExecutionResult] = []
    qualify_results: List[RunExecutionResult] = []
    ab_summary: Optional[Dict[str, Any]] = None
    profile_result: Optional[RunExecutionResult] = None
    qualify_checklist: Dict[str, Any] = {}
    dry_run_plan: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Dry-run plan generation (no GPU execution)
    # ------------------------------------------------------------------
    if cfg.dry_run:
        dry_run_plan.append({
            "stage": "smoke",
            "cmd": _build_arm_cmd(cfg, cfg.cand_flags, ["--smoke"]),
        })
        if cfg.mode in ("ab", "qualify"):
            for r in range(1, cfg.rounds + 1):
                pair = [
                    {"stage": "ab", "label": f"A{r}", "arm": "A", "cmd": _build_arm_cmd(cfg, cfg.base_flags)},
                    {"stage": "ab", "label": f"B{r}", "arm": "B", "cmd": _build_arm_cmd(cfg, cfg.cand_flags)},
                ]
                if cfg.reverse_order:
                    pair.reverse()
                dry_run_plan.extend(pair)
        if cfg.mode == "qualify":
            dry_run_plan.extend([
                {"stage": "qualify_kld", "cmd": _build_arm_cmd(cfg, cfg.cand_flags, ["--kld-check"])},
                {"stage": "qualify_needle_32k", "cmd": _build_arm_cmd(cfg, cfg.cand_flags, ["--needle-32k"])},
                {"stage": "qualify_long_ctx", "cmd": _build_arm_cmd(cfg, cfg.cand_flags, ["--long-ctx"])},
            ])
        if cfg.profile_stage:
            dry_run_plan.append({
                "stage": "profile",
                "cmd": list(cfg.profiler_cmd) + _build_arm_cmd(cfg, cfg.cand_flags),
            })
    else:
        # --------------------------------------------------------------
        # Stage 2 — Focused Smoke (Early Stop)
        # --------------------------------------------------------------
        t_smoke0 = time.monotonic()
        smoke_cmd = _build_arm_cmd(cfg, cfg.cand_flags, ["--smoke"])
        changed = changed_artifact()
        if changed:
            raise PreflightError(changed)
        smoke_result = record_step(
            label="smoke",
            arm="smoke",
            cmd=smoke_cmd,
            env=cand_env,
            is_timed=True,
        )
        smoke_wall = time.monotonic() - t_smoke0
        load_warmup_s += smoke_result.cold_load_warmup_s
        smoke_s = max(0.0, smoke_wall - smoke_result.cold_load_warmup_s)
        gpu_active_s += smoke_result.wall_s

        early_stop_reason = evaluate_early_stop(
            smoke_result,
            expected_tokens=cfg.expected_tokens or None,
            expected_token_hash=cfg.expected_token_hash or None,
            allow_swap_for_debug=cfg.allow_swap_for_debug,
            vram_cap_mib=cfg.vram_cap_mib,
        )
        if early_stop_reason is None and native:
            early_stop_reason = _native_timing_evidence(smoke_result, prompt_tokens, min(8, cfg.max_new))
        early_stop_reason = changed_artifact() or early_stop_reason
        if early_stop_reason is None:
            first_valid_mono = time.monotonic()

        # --------------------------------------------------------------
        # Stage 3 — Controlled Paired A/B (Interleaved A, B, A, B, ...)
        # --------------------------------------------------------------
        if early_stop_reason is None and cfg.mode in ("ab", "qualify"):
            t_ab0 = time.monotonic()
            ab_cold_accum = 0.0
            for r in range(1, cfg.rounds + 1):
                schedule = [
                    (f"A{r}", "A", _build_arm_cmd(cfg, cfg.base_flags), base_env),
                    (f"B{r}", "B", _build_arm_cmd(cfg, cfg.cand_flags), cand_env),
                ]
                if cfg.reverse_order:
                    schedule.reverse()

                round_results: Dict[str, RunExecutionResult] = {}
                for label, arm, cmd, env in schedule:
                    early_stop_reason = changed_artifact()
                    if early_stop_reason:
                        break
                    res = record_step(
                        label=label,
                        arm=arm,
                        cmd=cmd,
                        env=env,
                        is_timed=True,
                    )
                    ab_attempts.append(res)
                    ab_cold_accum += res.cold_load_warmup_s
                    gpu_active_s += res.wall_s
                    reason = evaluate_early_stop(
                        res,
                        allow_swap_for_debug=cfg.allow_swap_for_debug,
                        vram_cap_mib=cfg.vram_cap_mib,
                    )
                    if reason is None and native:
                        reason = _native_timing_evidence(res, prompt_tokens, cfg.max_new)
                    early_stop_reason = changed_artifact()
                    if early_stop_reason:
                        break
                    if reason is not None:
                        early_stop_reason = f"{label}:{reason}"
                        break
                    round_results[arm] = res

                if early_stop_reason is not None:
                    break

                # Check exact-token parity between A and B when required
                ra = round_results["A"]
                rb = round_results["B"]
                if cfg.require_exact_match:
                    parity = _token_parity(ra, rb)
                    if parity is not True:
                        reason = "exact_token_mismatch" if parity is False else "missing_comparable_output_tokens"
                        early_stop_reason = f"round_{r}:{reason}"
                        break
                arm_a_results.append(ra)
                arm_b_results.append(rb)

            ab_wall = time.monotonic() - t_ab0
            load_warmup_s += ab_cold_accum
            ab_s = max(0.0, ab_wall - ab_cold_accum)
            if early_stop_reason is None and arm_a_results and arm_b_results:
                ab_summary = compute_paired_ab_summary(arm_a_results, arm_b_results)
                ab_summary["schedule_order"] = [r.label for r in ab_attempts]

        # --------------------------------------------------------------
        # Full Qualification Checklist (--mode qualify ONLY)
        # --------------------------------------------------------------
        if early_stop_reason is None and cfg.mode == "qualify":
            kld_res = record_step(
                label="qualify_kld",
                arm="qualify_kld",
                cmd=_build_arm_cmd(cfg, cfg.cand_flags, ["--kld-check"]),
                env=cand_env,
                is_timed=True,
            )
            needle_res = record_step(
                label="qualify_needle_32k",
                arm="qualify_needle_32k",
                cmd=_build_arm_cmd(cfg, cfg.cand_flags, ["--needle-32k"]),
                env=cand_env,
                is_timed=True,
            )
            long_res = record_step(
                label="qualify_long_ctx",
                arm="qualify_long_ctx",
                cmd=_build_arm_cmd(cfg, cfg.cand_flags, ["--long-ctx"]),
                env=cand_env,
                is_timed=True,
            )
            qualify_results = [kld_res, needle_res, long_res]
            for qr in qualify_results:
                gpu_active_s += qr.wall_s

            paired_ab_ok = ab_summary is not None and ab_summary["rounds"] >= 1
            kld_ok = (
                kld_res.returncode == 0
                and not kld_res.has_nan_or_inf
                and (kld_res.kld is not None and kld_res.kld <= cfg.kld_max)
            )
            needle_ok = (
                needle_res.returncode == 0
                and needle_res.needle_passed is not None
                and needle_res.needle_total is not None
                and needle_res.needle_passed >= cfg.needle_required
                and needle_res.needle_passed == needle_res.needle_total
            )
            long_ctx_ok = (
                long_res.returncode == 0
                and not long_res.has_nan_or_inf
                and not long_res.vram_spill
            )
            swap_post_all = swap_probe()
            zero_swap_ok = (
                not cfg.allow_swap_for_debug
                and swap_pre.zero_ssd_ok and swap_post_all.zero_ssd_ok
                and swap_post_all.pswpin==swap_pre.pswpin and swap_post_all.pswpout==swap_pre.pswpout
                and not any(
                    r.had_swap_activity or not r.swap_evidence_valid
                    for r in ([smoke_result] if smoke_result else [])
                    + arm_a_results + arm_b_results + qualify_results
                )
            )
            qualify_checklist = {
                "paired_ab": {"pass": paired_ab_ok, "rounds": ab_summary["rounds"] if ab_summary else 0},
                "exact_token_or_kld": {
                    "pass": kld_ok,
                    "kld": kld_res.kld,
                    "kld_max": cfg.kld_max,
                },
                "needle_32k": {
                    "pass": needle_ok,
                    "passed": needle_res.needle_passed,
                    "total": needle_res.needle_total,
                    "required": cfg.needle_required,
                },
                "long_context": {
                    "pass": long_ctx_ok,
                    "warm_steady_tok_s": long_res.warm_steady_tok_s,
                    "free_vram_mib": long_res.free_vram_mib,
                },
                "zero_swap": {
                    "pass": zero_swap_ok,
                    "swap_used_kb_pre": swap_pre.swap_used_kb,
                    "swap_used_kb_post": swap_post_all.swap_used_kb,
                },
            }

        # --------------------------------------------------------------
        # Separate Non-Timed Profiling Stage (--profile-stage ONLY)
        # --------------------------------------------------------------
        if early_stop_reason is None and cfg.profile_stage:
            t_prof0 = time.monotonic()
            prof_cmd = list(cfg.profiler_cmd) + _build_arm_cmd(cfg, cfg.cand_flags)
            profile_result = record_step(
                label="profile",
                arm="profile",
                cmd=prof_cmd,
                env=cand_env,
                is_timed=False,
            )
            profile_s = time.monotonic() - t_prof0

    # ------------------------------------------------------------------
    # Stage 4 — Structured Report & Telemetry
    # ------------------------------------------------------------------
    t_rep0 = time.monotonic()
    swap_end = swap_probe()

    if not cfg.dry_run and not cfg.allow_swap_for_debug and not early_stop_reason and (
        swap_end.swap_used_kb > 0 or swap_end.pswpin != swap_pre.pswpin or swap_end.pswpout != swap_pre.pswpout
    ):
        early_stop_reason = "swap_activity_across_board_loop"
    changed = changed_artifact()
    if changed or (early_stop_reason or "").startswith("artifact_changed_during_run:"):
        early_stop_reason = changed or early_stop_reason
        ab_summary = None
        first_valid_mono = None
    if cfg.dry_run:
        status = "DRY_RUN"
        release_gate_eligible = False
    elif early_stop_reason is not None:
        status = "EARLY_STOP"
        release_gate_eligible = False
    elif profile_result is not None and profile_result.returncode:
        status = "PROFILE_FAIL"
        release_gate_eligible = False
    elif cfg.mode == "qualify":
        all_gates_ok = bool(qualify_checklist) and all(
            bool(v["pass"]) for v in qualify_checklist.values()
        )
        status = "PASS" if all_gates_ok else "QUALIFY_FAIL"
        release_gate_eligible = False  # all current qualify runs are simulations
    else:
        status = "PASS"
        release_gate_eligible = False  # smoke and ab are screening only!

    total_pre_report_s = time.monotonic() - loop_start_mono
    resolved_edit_ts, edit_ts_source = resolve_edit_timestamp(cfg, loop_start_wall)
    if first_valid_mono is not None:
        if resolved_edit_ts is not None and resolved_edit_ts <= loop_start_wall:
            edit_to_first_valid_s: Optional[float] = round(
                (loop_start_wall - resolved_edit_ts) + (first_valid_mono - loop_start_mono), 4
            )
        else:
            edit_to_first_valid_s = round(first_valid_mono - loop_start_mono, 4)
    else:
        edit_to_first_valid_s = None

    gpu_active_ratio = (
        round(min(1.0, gpu_active_s / total_pre_report_s), 4)
        if total_pre_report_s > 0
        else 0.0
    )

    executed_timed_runs: List[RunExecutionResult] = (
        ([smoke_result] if smoke_result is not None else [])
        + ab_attempts
        + qualify_results
    )
    hw_telemetry, inf_telemetry = _aggregate_run_telemetry(
        executed_timed_runs,
        live_enabled=cfg.live_telemetry,
        interval_s=cfg.telemetry_interval_s,
        gpu_active_ratio=gpu_active_ratio,
        hands_on_steps=cfg.hands_on_steps,
        swap_delta_in=max(0, swap_end.pswpin - swap_pre.pswpin),
        swap_delta_out=max(0, swap_end.pswpout - swap_pre.pswpout),
    )

    loop_comparison: Optional[Dict[str, Any]] = None
    if cfg.compare_old_loop_s is not None and cfg.compare_old_loop_s > 0:
        saved_s = cfg.compare_old_loop_s - total_pre_report_s
        loop_comparison = {
            "old_loop_s": round(cfg.compare_old_loop_s, 4),
            "new_loop_s": round(total_pre_report_s, 4),
            "time_saved_s": round(saved_s, 4),
            "speedup_pct": round((saved_s / cfg.compare_old_loop_s) * 100.0, 2),
            "note": "Compare only with identical input and validation scope; dropped coverage is not a speedup.",
        }

    report: Dict[str, Any] = {
        "schema_version": "rx7800xt_fast_board_loop.v2",
        "mode": cfg.mode,
        "dry_run": cfg.dry_run,
        "status": status,
        "screening_only": cfg.mode != "qualify",
        "release_gate_eligible": release_gate_eligible,
        "early_stop_reason": early_stop_reason,
        "provenance": provenance,
        "preflight": {
            "checks": preflight_checks,
            "swap_pre": asdict(swap_pre),
            "gpu_pre": asdict(gpu_pre),
        },
        "smoke": asdict(smoke_result) if smoke_result is not None else None,
        "ab": ab_summary,
        "ab_attempts": [{"label": r.label, "arm": r.arm, "returncode": r.returncode,
                         "wall_s": r.wall_s, "command": r.command,
                         "stderr_tail": r.stderr[-2048:] if r.returncode else ""} for r in ab_attempts],
        "release_gate_checklist": qualify_checklist if cfg.mode == "qualify" else None,
        "profile": {
            "executed": profile_result is not None,
            "returncode": profile_result.returncode if profile_result else None,
            "command": profile_result.command if profile_result else [],
        },
        "dry_run_plan": dry_run_plan if cfg.dry_run else None,
        "timings": {
            "preflight_s": round(preflight_s, 4),
            "load_warmup_s": round(load_warmup_s, 4),
            "smoke_s": round(smoke_s, 4),
            "ab_s": round(ab_s, 4),
            "profile_s": round(profile_s, 4),
            "report_s": 0.0,  # filled right after serialization
            "total_s": 0.0,
            "edit_to_first_valid_result_s": edit_to_first_valid_s,
            "edit_timestamp_source": edit_ts_source,
        },
        "telemetry": hw_telemetry,
        "inference_telemetry": inf_telemetry,
        "loop_comparison": loop_comparison,
    }

    json_path = out_dir / "fast_board_loop_report.json"
    md_path = out_dir / "fast_board_loop_report.md"

    report["timings"]["report_s"] = round(time.monotonic() - t_rep0, 4)
    report["timings"]["total_s"] = round(time.monotonic() - loop_start_mono, 4)
    report["artifacts"] = {"json": str(json_path), "markdown": str(md_path)}
    if progress_path is not None:
        report["artifacts"]["progress"]=str(progress_path)

    json_path.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    progress("finished",status=status,early_stop_reason=early_stop_reason,report=str(json_path))
    return report


def _fmt_opt(val: Any, suffix: str = "", fmt: str = ".2f") -> str:
    if val is None:
        return "n/a"
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, int):
        return f"{val}{suffix}"
    if isinstance(val, float):
        return f"{val:{fmt}}{suffix}"
    return f"{val}{suffix}"


def render_markdown_report(report: Dict[str, Any]) -> str:
    prov = report["provenance"]
    tim = report["timings"]
    tel = report["telemetry"]
    inf = report.get("inference_telemetry") or {}

    lines = [
        f"# RX 7800 XT Fast Board Validation Report ({report['mode']})",
        "",
        f"- **Status**: `{report['status']}` | **Release Gate Eligible**: `{report['release_gate_eligible']}`"
        + (f" | **Early Stop**: `{report['early_stop_reason']}`" if report.get("early_stop_reason") else ""),
        f"- **Provenance**: commit `{prov['git_commit'][:12]}` (dirty=`{prov['git_dirty']}`), "
        f"ROCm `{prov['rocm_version']}`, model `{prov['model_id']}`, drafter `{prov['drafter_id']}`, "
        f"ctx `{prov['context_len']}`, prompts `{','.join(prov['prompt_ids'])}`",
        f"- **Hashes**: binary `{prov['binary_sha256'] or 'n/a'}`, model_head `{prov['model_sha256_head'] or 'n/a'}`",
        "",
        "## Phase Timings",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| preflight_s | {tim['preflight_s']:.4f} s |",
        f"| load_warmup_s (cold) | {tim['load_warmup_s']:.4f} s |",
        f"| smoke_s | {tim['smoke_s']:.4f} s |",
        f"| ab_s | {tim['ab_s']:.4f} s |",
        f"| profile_s | {tim['profile_s']:.4f} s |",
        f"| report_s | {tim['report_s']:.4f} s |",
        f"| edit_to_first_valid_result_s | {tim['edit_to_first_valid_result_s'] if tim['edit_to_first_valid_result_s'] is not None else 'n/a'} ({tim.get('edit_timestamp_source', 'n/a')}) |",
        f"| hands_on_steps | {tel['hands_on_steps']} |",
        "",
        "## Live Hardware Telemetry",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| live_telemetry_enabled | {tel.get('live_telemetry_enabled', True)} (samples={tel.get('telemetry_sample_count', 0)}, interval={tel.get('telemetry_interval_s', 0.2)}s) |",
        f"| gpu_occupancy_pct | {tel['gpu_occupancy_pct']:.2f}% |",
        f"| gpu_active_ratio | {tel['gpu_active_ratio']:.4f} |",
        f"| gpu_busy (mean / p95 / max) | {tel.get('gpu_busy_mean_pct', 0.0):.2f}% / {tel.get('gpu_busy_p95_pct', 0.0):.2f}% / {tel.get('gpu_busy_max_pct', 0.0):.2f}% |",
        f"| vram_peak_mib / vram_min_free_mib | {tel.get('vram_peak_mib', 0.0):.1f} MiB / {tel.get('vram_min_free_mib', 0.0):.1f} MiB |",
        f"| gtt_peak_mib / gtt_delta_mib | {tel.get('gtt_peak_mib', 0.0):.1f} MiB / {tel.get('gtt_delta_mib', 0.0):+.1f} MiB |",
        f"| temp_max (edge / junction / mem) | {_fmt_opt(tel.get('edge_temp_max_c'), ' C', '.1f')} / {_fmt_opt(tel.get('junction_temp_max_c'), ' C', '.1f')} / {_fmt_opt(tel.get('mem_temp_max_c'), ' C', '.1f')} |",
        f"| power (mean / max) | {_fmt_opt(tel.get('power_mean_w'), ' W', '.1f')} / {_fmt_opt(tel.get('power_max_w'), ' W', '.1f')} |",
        f"| clocks (sclk mean / min, mclk mean) | {_fmt_opt(tel.get('sclk_mean_mhz'), ' MHz', '.0f')} / {_fmt_opt(tel.get('sclk_min_mhz'), ' MHz')} | {_fmt_opt(tel.get('mclk_mean_mhz'), ' MHz', '.0f')} |",
        f"| fan_max_rpm / power_profile | {_fmt_opt(tel.get('fan_max_rpm'), ' RPM')} / {tel.get('power_profile') or 'n/a'} |",
        f"| ram_avail_min_mib / process_max_rss_mib | {tel.get('ram_avail_min_mib', 0.0):.1f} MiB / {tel.get('process_max_rss_mib', 0.0):.1f} MiB |",
        f"| swap_delta (in / out) / pgmajfault_delta | {tel.get('swap_delta_in', 0)} / {tel.get('swap_delta_out', 0)} / {tel.get('pgmajfault_delta', 0)} |",
        f"| thermal_throttle_suspected | {tel.get('thermal_throttle_suspected', False)} |",
        "",
        "## Inference Metrics",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| decode_tok_s | {_fmt_opt(inf.get('decode_tok_s'), ' tok/s', '.2f')} |",
        f"| prefill_tok_s | {_fmt_opt(inf.get('prefill_tok_s'), ' tok/s', '.2f')} |",
        f"| ttft_ms | {_fmt_opt(inf.get('ttft_ms'), ' ms', '.2f')} |",
        f"| tpot_ms | {_fmt_opt(inf.get('tpot_ms'), ' ms', '.3f')} |",
        f"| mtp_accept_rate | {_fmt_opt(inf.get('mtp_accept_rate'), '', '.4f')} |",
        f"| spec_accept_len | {_fmt_opt(inf.get('spec_accept_len'), ' tok/round', '.2f')} |",
        f"| hip_graph_hits | {_fmt_opt(inf.get('hip_graph_hits'))} |",
        f"| tokens_generated | {_fmt_opt(inf.get('tokens_generated'))} |",
        "",
    ]

    if report.get("ab"):
        ab = report["ab"]
        cm = ab["cold_metrics"]
        wm = ab["warm_metrics"]
        lines.extend([
            "## Controlled Paired A/B (Cold vs Warm Separated)",
            "",
            f"- **Schedule**: `{' -> '.join(ab['schedule_order'])}` ({ab['rounds']} rounds)",
            f"- **Cold Load+Warmup Median**: A `{cm['a_cold_load_warmup_s_median']:.4f} s` vs B `{cm['b_cold_load_warmup_s_median']:.4f} s`",
            f"- **Warm Steady Throughput Median**: A `{wm['a_warm_steady_tok_s_median']:.2f} tok/s` vs B `{wm['b_warm_steady_tok_s_median']:.2f} tok/s` "
            f"(delta `{wm['paired_delta_tok_s_median']:+.2f} tok/s` / `{wm['paired_delta_pct_median']:+.2f}%`, "
            f"CI95 `{wm['ci95_delta_tok_s']}`)",
            f"- **Warm Steady Latency Median**: A `{wm['a_warm_steady_ms_median']:.3f} ms` vs B `{wm['b_warm_steady_ms_median']:.3f} ms` "
            f"(delta `{wm['paired_delta_ms_median']:+.3f} ms`)",
            "",
        ])

    if report.get("release_gate_checklist"):
        lines.extend(["## Release Qualification Gates", ""])
        for gate_name, gate_info in report["release_gate_checklist"].items():
            mark = "PASS" if gate_info["pass"] else "FAIL"
            lines.append(f"- `{gate_name}`: **{mark}** ({json.dumps(gate_info)})")
        lines.append("")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_kv_list(items: Sequence[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Repeatable RX 7800 XT (gfx1101) Fast Board Validation Loop Runner",
    )
    p.add_argument("--mode", choices=("smoke", "ab", "qualify"), default="ab")
    p.add_argument("--binary", default="", help="Defaults to <build-dir>/strata (build-rx7800xt-fast by default)")
    p.add_argument("--build-dir", default="", help="Build directory for .strata_last_build_meta.json lookup")
    p.add_argument("--model", default="")
    p.add_argument("--model-id", default="")
    p.add_argument("--drafter", default="")
    p.add_argument("--drafter-id", default="")
    p.add_argument("--prompt-ids", default="ja.ids,code.ids", help="Comma-separated prompt IDs")
    p.add_argument("--tokens-file", default="", help="Actual native prompt token file (one case per run)")
    p.add_argument("--max-new", type=int, default=128, help="Native A/B generation length; smoke uses at most 8")
    p.add_argument("--context-len", type=int, default=8192)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--reverse-order", action="store_true")
    p.add_argument("--topology", choices=("display", "headless"), default="display")
    p.add_argument("--rocm-path", default=os.environ.get("ROCM_PATH", "/opt/rocm"))
    p.add_argument("--out-dir", default="")
    p.add_argument("--base-flags", default="", help="Shell-quoted flags for arm A (baseline)")
    p.add_argument("--cand-flags", default="", help="Shell-quoted flags for arm B (candidate)")
    p.add_argument("--extra-args", default="", help="Shell-quoted common flags for both arms")
    p.add_argument("--base-env", action="append", default=[], help="KEY=VALUE env override for arm A")
    p.add_argument("--cand-env", action="append", default=[], help="KEY=VALUE env override for arm B")
    p.add_argument("--expected-token-hash", default="")
    p.add_argument("--expected-tokens", default="", help="Comma-separated expected token IDs for smoke")
    p.add_argument("--no-require-exact-match", action="store_true")
    p.add_argument("--kld-max", type=float, default=0.006)
    p.add_argument("--needle-required", type=int, default=3)
    p.add_argument("--max-idle-gpu-pct", type=float, default=15.0)
    p.add_argument("--min-vram-free-mib", type=float, default=12000.0)
    p.add_argument("--allow-swap-for-debug", action="store_true")
    p.add_argument("--profile-stage", action="store_true", help="Run a separate non-timed profiler stage after timing")
    p.add_argument("--profiler-cmd", default="rocprofv3 --hip-trace --")
    p.add_argument(
        "--telemetry-interval-s",
        type=float,
        default=0.2,
        help="Background sysfs/proc telemetry sampling interval in seconds (default: 0.2)",
    )
    p.add_argument(
        "--no-live-telemetry",
        action="store_true",
        help="Disable background sysfs/proc telemetry sampling during subprocess execution",
    )
    p.add_argument("--no-sha-cache", action="store_true", help="Rehash full artifacts even if local file identity is unchanged")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--mock-runner", action="store_true")
    p.add_argument("--mock-scenario", default="ok")
    p.add_argument("--edit-timestamp", type=float, default=None)
    p.add_argument("--hands-on-steps", type=int, default=1)
    p.add_argument("--compare-old-loop-s", type=float, default=None)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    prompt_ids = [s.strip() for s in args.prompt_ids.split(",") if s.strip()]
    expected_tokens = [int(s.strip()) for s in args.expected_tokens.split(",") if s.strip()]

    cfg = LoopConfig(
        mode=args.mode,
        binary=args.binary,
        build_dir=args.build_dir,
        model=args.model,
        model_id=args.model_id,
        drafter=args.drafter,
        drafter_id=args.drafter_id,
        prompt_ids=prompt_ids,
        tokens_file=args.tokens_file,
        max_new=args.max_new,
        context_len=args.context_len,
        rounds=args.rounds,
        reverse_order=args.reverse_order,
        topology=args.topology,
        rocm_path=args.rocm_path,
        out_dir=args.out_dir,
        base_flags=shlex.split(args.base_flags),
        cand_flags=shlex.split(args.cand_flags),
        extra_args=shlex.split(args.extra_args),
        base_env=_parse_kv_list(args.base_env),
        cand_env=_parse_kv_list(args.cand_env),
        expected_token_hash=args.expected_token_hash,
        expected_tokens=expected_tokens,
        require_exact_match=not args.no_require_exact_match,
        kld_max=args.kld_max,
        needle_required=args.needle_required,
        max_idle_gpu_pct=args.max_idle_gpu_pct,
        min_vram_free_mib=args.min_vram_free_mib,
        allow_swap_for_debug=args.allow_swap_for_debug,
        profile_stage=args.profile_stage,
        profiler_cmd=shlex.split(args.profiler_cmd),
        live_telemetry=not args.no_live_telemetry,
        telemetry_interval_s=args.telemetry_interval_s,
        dry_run=args.dry_run,
        no_sha_cache=args.no_sha_cache,
        mock_runner=args.mock_runner,
        mock_scenario=args.mock_scenario,
        edit_timestamp=args.edit_timestamp,
        hands_on_steps=args.hands_on_steps,
        compare_old_loop_s=args.compare_old_loop_s,
    )

    try:
        report = run_board_loop(cfg)
    except (BoardLoopError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(
        f"[{report['status']}] mode={report['mode']} "
        f"release_gate_eligible={report['release_gate_eligible']} "
        f"report={report['artifacts']['json']}"
    )
    if report["status"] in ("EARLY_STOP", "QUALIFY_FAIL", "PROFILE_FAIL"):
        return 1
    return 0


if __name__ == "__main__":
    from kfd_quick_search import interrupt_on_term
    signal.signal(signal.SIGTERM, interrupt_on_term)
    raise SystemExit(main())
