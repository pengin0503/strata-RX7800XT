#!/usr/bin/env python3
"""
Strata Real-Time 0-SSD Swap / Direct-Reclaim Guard & User-Space Watchdog
(Phase 9, Item 5 — shared by BOTH strata-nemochonk and Qwen4 servers).

Uses Linux eBPF tracepoint:vmscan:* (via bpftrace / strata_zero_ssd_vmscan.bpf.c)
when privileged (CAP_BPF / root) and available, and automatically falls back to
sub-millisecond /proc/vmstat + /proc/pressure/memory (Linux PSI) polling when
unprivileged.

Python 3 standard library only.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass, field
from enum import Enum
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence


# Linux capability bit indices (linux/capability.h)
CAP_SYS_ADMIN_BIT = 21
CAP_BPF_BIT = 39

# Default eBPF source path relative to repository root
DEFAULT_BPF_SOURCE = Path(__file__).resolve().parent / "ebpf" / "strata_zero_ssd_vmscan.bpf.c"

# bpftrace one-liner attaching to the exact same 3 vmscan tracepoints as the C program
BPFTRACE_VMSCAN_SCRIPT = (
    "BEGIN { @direct_reclaim = 0; @writepage = 0; @kswapd_wake = 0; } "
    "tracepoint:vmscan:mm_vmscan_direct_reclaim_begin { @direct_reclaim += 1; } "
    "tracepoint:vmscan:mm_vmscan_writepage { @writepage += 1; } "
    "tracepoint:vmscan:mm_vmscan_kswapd_wake { @kswapd_wake += 1; } "
    "interval:ms:%d { "
    "printf(\"STRATA_BPF direct_reclaim=%%lld writepage=%%lld kswapd_wake=%%lld\\n\", "
    "@direct_reclaim, @writepage, @kswapd_wake); "
    "@direct_reclaim = 0; @writepage = 0; @kswapd_wake = 0; "
    "}"
)


class ActionVerdict(str, Enum):
    """Real-time 0-SSD guard action verdicts."""

    GREEN = "kGreen"
    THROTTLE_BATCH = "kThrottleBatch"
    ABORT_ZERO_SSD_VIOLATION = "kAbortZeroSsdViolation"


@dataclass(frozen=True)
class VmstatSample:
    """Subset of /proc/vmstat counters relevant to 0-SSD swap/reclaim enforcement."""

    pswpin: int = 0
    pswpout: int = 0
    pgmajfault: int = 0
    allocstall_direct: int = 0
    pgsteal_direct: int = 0


@dataclass(frozen=True)
class MemoryPsiSample:
    """Parsed /proc/pressure/memory (Linux PSI) metrics."""

    some_avg10: float = 0.0
    some_avg60: float = 0.0
    some_avg300: float = 0.0
    some_total_us: int = 0
    full_avg10: float = 0.0
    full_avg60: float = 0.0
    full_avg300: float = 0.0
    full_total_us: int = 0
    available: bool = True


@dataclass(frozen=True)
class EbpfVmscanDelta:
    """Delta counts captured from tracepoint:vmscan:* (or 0 in procfs-only mode)."""

    direct_reclaim_begin: int = 0
    writepage: int = 0
    kswapd_wake: int = 0


@dataclass(frozen=True)
class GuardThresholds:
    """Thresholds controlling verdict transitions."""

    psi_some_avg10_warn: float = 1.0
    psi_full_avg10_warn: float = 1.0
    pgmajfault_delta_warn: int = 16


@dataclass(frozen=True)
class BackendCapabilities:
    """Detected host eBPF / procfs monitoring capabilities."""

    selected_backend: str  # "ebpf_tracepoint" or "procfs_psi_fallback"
    has_cap_bpf: bool
    is_root: bool
    bpftrace_path: Optional[str]
    bpftool_path: Optional[str]
    bpf_source_exists: bool
    proc_vmstat_exists: bool
    proc_psi_exists: bool
    reason: str


@dataclass(frozen=True)
class GuardEvaluation:
    """Single-tick evaluation output from ZeroSsdGuard."""

    tick: int
    timestamp_ns: int
    verdict: str
    previous_verdict: str
    transition: str
    backend: str
    server_profile: str
    pswpin_delta: int
    pswpout_delta: int
    pgmajfault_delta: int
    direct_reclaim_delta: int
    writepage_delta: int
    kswapd_wake_delta: int
    psi_some_avg10: float
    psi_full_avg10: float
    reasons: List[str] = field(default_factory=list)
    recommendations: Dict[str, str] = field(default_factory=dict)


_PSI_LINE_RE = re.compile(
    r"^(some|full)\s+"
    r"avg10=([0-9.]+)\s+"
    r"avg60=([0-9.]+)\s+"
    r"avg300=([0-9.]+)\s+"
    r"total=(\d+)"
)

_BPFTRACE_LINE_RE = re.compile(
    r"STRATA_BPF\s+direct_reclaim=(\d+)\s+writepage=(\d+)\s+kswapd_wake=(\d+)"
)


def parse_proc_vmstat(text: str) -> VmstatSample:
    """Parse /proc/vmstat text into a VmstatSample."""
    values: Dict[str, int] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        key = parts[0]
        try:
            values[key] = int(parts[1])
        except ValueError:
            continue

    allocstall = (
        values.get("allocstall_normal", 0)
        + values.get("allocstall_movable", 0)
        + values.get("allocstall_dma", 0)
        + values.get("allocstall_dma32", 0)
        + values.get("allocstall", 0)
    )
    pgsteal_direct = (
        values.get("pgsteal_direct", 0)
        + values.get("pgsteal_direct_dma", 0)
        + values.get("pgsteal_direct_dma32", 0)
        + values.get("pgsteal_direct_normal", 0)
        + values.get("pgsteal_direct_movable", 0)
    )

    return VmstatSample(
        pswpin=values.get("pswpin", 0),
        pswpout=values.get("pswpout", 0),
        pgmajfault=values.get("pgmajfault", 0),
        allocstall_direct=allocstall,
        pgsteal_direct=pgsteal_direct,
    )


def parse_proc_pressure_memory(text: str) -> MemoryPsiSample:
    """Parse /proc/pressure/memory (Linux PSI) text into a MemoryPsiSample."""
    if not text or not text.strip():
        return MemoryPsiSample(available=False)

    some_vals = (0.0, 0.0, 0.0, 0)
    full_vals = (0.0, 0.0, 0.0, 0)
    matched_any = False

    for raw_line in text.splitlines():
        match = _PSI_LINE_RE.match(raw_line.strip())
        if not match:
            continue
        matched_any = True
        kind = match.group(1)
        parsed = (
            float(match.group(2)),
            float(match.group(3)),
            float(match.group(4)),
            int(match.group(5)),
        )
        if kind == "some":
            some_vals = parsed
        elif kind == "full":
            full_vals = parsed

    return MemoryPsiSample(
        some_avg10=some_vals[0],
        some_avg60=some_vals[1],
        some_avg300=some_vals[2],
        some_total_us=some_vals[3],
        full_avg10=full_vals[0],
        full_avg60=full_vals[1],
        full_avg300=full_vals[2],
        full_total_us=full_vals[3],
        available=matched_any,
    )


def parse_cap_eff_has_bpf(status_text: str) -> bool:
    """Check whether /proc/self/status CapEff grants CAP_BPF or CAP_SYS_ADMIN."""
    for raw_line in status_text.splitlines():
        if raw_line.startswith("CapEff:"):
            parts = raw_line.split(":", 1)
            if len(parts) != 2:
                return False
            hex_mask = parts[1].strip()
            try:
                mask = int(hex_mask, 16)
            except ValueError:
                return False
            has_bpf = bool(mask & (1 << CAP_BPF_BIT))
            has_sys_admin = bool(mask & (1 << CAP_SYS_ADMIN_BIT))
            return has_bpf or has_sys_admin
    return False


def parse_bpftrace_line(line: str) -> Optional[EbpfVmscanDelta]:
    """Parse a single STRATA_BPF telemetry line emitted by bpftrace."""
    match = _BPFTRACE_LINE_RE.search(line)
    if not match:
        return None
    return EbpfVmscanDelta(
        direct_reclaim_begin=int(match.group(1)),
        writepage=int(match.group(2)),
        kswapd_wake=int(match.group(3)),
    )


def read_proc_vmstat(path: Path = Path("/proc/vmstat")) -> VmstatSample:
    """Read and parse /proc/vmstat from disk."""
    try:
        return parse_proc_vmstat(path.read_text(encoding="utf-8"))
    except OSError:
        return VmstatSample()


def read_proc_pressure_memory(
    path: Path = Path("/proc/pressure/memory"),
) -> MemoryPsiSample:
    """Read and parse /proc/pressure/memory from disk."""
    try:
        return parse_proc_pressure_memory(path.read_text(encoding="utf-8"))
    except OSError:
        return MemoryPsiSample(available=False)


def detect_backend(
    *,
    status_path: Path = Path("/proc/self/status"),
    vmstat_path: Path = Path("/proc/vmstat"),
    psi_path: Path = Path("/proc/pressure/memory"),
    bpf_source_path: Path = DEFAULT_BPF_SOURCE,
    euid: Optional[int] = None,
    bpftrace_bin: Optional[str] = None,
    bpftool_bin: Optional[str] = None,
) -> BackendCapabilities:
    """Detect whether privileged eBPF tracepoint:vmscan is available or fall back to procfs."""
    actual_euid = os.geteuid() if euid is None and hasattr(os, "geteuid") else (euid or 0)
    is_root = actual_euid == 0

    has_cap_bpf = is_root
    if not has_cap_bpf and status_path.exists():
        try:
            has_cap_bpf = parse_cap_eff_has_bpf(status_path.read_text(encoding="utf-8"))
        except OSError:
            has_cap_bpf = False

    resolved_bpftrace = bpftrace_bin if bpftrace_bin is not None else shutil.which("bpftrace")
    resolved_bpftool = bpftool_bin if bpftool_bin is not None else shutil.which("bpftool")
    bpf_source_exists = bpf_source_path.exists()
    proc_vmstat_exists = vmstat_path.exists()
    proc_psi_exists = psi_path.exists()

    if has_cap_bpf and resolved_bpftrace:
        return BackendCapabilities(
            selected_backend="ebpf_tracepoint",
            has_cap_bpf=has_cap_bpf,
            is_root=is_root,
            bpftrace_path=resolved_bpftrace,
            bpftool_path=resolved_bpftool,
            bpf_source_exists=bpf_source_exists,
            proc_vmstat_exists=proc_vmstat_exists,
            proc_psi_exists=proc_psi_exists,
            reason="CAP_BPF/root privileges and bpftrace available; using tracepoint:vmscan:*",
        )

    if not has_cap_bpf:
        reason = "Unprivileged process (no CAP_BPF/root); falling back to /proc/vmstat + /proc/pressure/memory"
    else:
        reason = "bpftrace binary not found; falling back to /proc/vmstat + /proc/pressure/memory"

    return BackendCapabilities(
        selected_backend="procfs_psi_fallback",
        has_cap_bpf=has_cap_bpf,
        is_root=is_root,
        bpftrace_path=resolved_bpftrace,
        bpftool_path=resolved_bpftool,
        bpf_source_exists=bpf_source_exists,
        proc_vmstat_exists=proc_vmstat_exists,
        proc_psi_exists=proc_psi_exists,
        reason=reason,
    )


def build_server_recommendations(
    verdict: ActionVerdict,
    server_profile: str = "both",
) -> Dict[str, str]:
    """Build actionable host-RAM / batch / prefetch recommendations for NemoChonk and Qwen4."""
    profiles: Sequence[str]
    if server_profile == "both":
        profiles = ("strata-nemochonk", "qwen4")
    elif server_profile == "nemochonk":
        profiles = ("strata-nemochonk",)
    else:
        profiles = ("qwen4",)

    recs: Dict[str, str] = {}
    for target in profiles:
        if verdict == ActionVerdict.GREEN:
            if target == "strata-nemochonk":
                recs[target] = "Nominal: keep configured MoE prefetch depth and decode batch size."
            else:
                recs[target] = "Nominal: keep configured KV cache budget and prefill chunk size."
        elif verdict == ActionVerdict.THROTTLE_BATCH:
            if target == "strata-nemochonk":
                recs[target] = (
                    "Pre-swap pressure detected: halve MoE expert prefetch depth and cap "
                    "decode batch size to prevent host-RAM direct reclaim from spilling to SSD."
                )
            else:
                recs[target] = (
                    "Pre-swap pressure detected: halve Qwen4 prefill chunk/batch size and "
                    "pause speculative KV prefix prefetch until PSI drops below 1.0%."
                )
        else:
            if target == "strata-nemochonk":
                recs[target] = (
                    "0-SSD VIOLATION: abort/drain in-flight strata-nemochonk decode, drop "
                    "non-pinned host expert caches, and reduce host RAM footprint immediately."
                )
            else:
                recs[target] = (
                    "0-SSD VIOLATION: abort/drain in-flight Qwen4 requests, evict cold KV "
                    "blocks from host RAM, and prevent further SSD swapout writes."
                )
    return recs


class ZeroSsdGuard:
    """Stateful real-time evaluator computing 0-SSD verdicts and transitions."""

    def __init__(
        self,
        *,
        backend: str = "procfs_psi_fallback",
        server_profile: str = "both",
        thresholds: Optional[GuardThresholds] = None,
    ) -> None:
        self.backend = backend
        self.server_profile = server_profile
        self.thresholds = thresholds or GuardThresholds()
        self._prev_vmstat: Optional[VmstatSample] = None
        self._last_verdict: ActionVerdict = ActionVerdict.GREEN
        self._tick: int = 0

    @property
    def last_verdict(self) -> ActionVerdict:
        return self._last_verdict

    def evaluate(
        self,
        vmstat: VmstatSample,
        psi: MemoryPsiSample,
        ebpf_delta: Optional[EbpfVmscanDelta] = None,
        timestamp_ns: Optional[int] = None,
    ) -> GuardEvaluation:
        """Compute delta metrics and ActionVerdict from the latest sample."""
        self._tick += 1
        ts = timestamp_ns if timestamp_ns is not None else time.time_ns()
        ebpf = ebpf_delta or EbpfVmscanDelta()

        if self._prev_vmstat is None:
            pswpin_delta = 0
            pswpout_delta = 0
            pgmajfault_delta = 0
            allocstall_delta = 0
            pgsteal_direct_delta = 0
        else:
            pswpin_delta = max(0, vmstat.pswpin - self._prev_vmstat.pswpin)
            pswpout_delta = max(0, vmstat.pswpout - self._prev_vmstat.pswpout)
            pgmajfault_delta = max(0, vmstat.pgmajfault - self._prev_vmstat.pgmajfault)
            allocstall_delta = max(
                0, vmstat.allocstall_direct - self._prev_vmstat.allocstall_direct
            )
            pgsteal_direct_delta = max(
                0, vmstat.pgsteal_direct - self._prev_vmstat.pgsteal_direct
            )
        self._prev_vmstat = vmstat

        direct_reclaim_delta = ebpf.direct_reclaim_begin + allocstall_delta
        writepage_delta = ebpf.writepage
        kswapd_wake_delta = ebpf.kswapd_wake

        reasons: List[str] = []
        verdict = ActionVerdict.GREEN

        # 1. Hard 0-SSD violation check: swapout or vmscan writepage
        if pswpout_delta > 0 or writepage_delta > 0:
            verdict = ActionVerdict.ABORT_ZERO_SSD_VIOLATION
            if pswpout_delta > 0:
                reasons.append(f"pswpout_delta={pswpout_delta} (> 0)")
            if writepage_delta > 0:
                reasons.append(f"mm_vmscan_writepage_delta={writepage_delta} (> 0)")

        # 2. Pre-swap reclaim / PSI pressure warning
        throttle_reasons: List[str] = []
        if psi.available and psi.some_avg10 >= self.thresholds.psi_some_avg10_warn:
            throttle_reasons.append(
                f"psi_some_avg10={psi.some_avg10:.2f}% (>= {self.thresholds.psi_some_avg10_warn:.2f}%)"
            )
        if psi.available and psi.full_avg10 >= self.thresholds.psi_full_avg10_warn:
            throttle_reasons.append(
                f"psi_full_avg10={psi.full_avg10:.2f}% (>= {self.thresholds.psi_full_avg10_warn:.2f}%)"
            )
        if direct_reclaim_delta > 0:
            throttle_reasons.append(f"direct_reclaim_delta={direct_reclaim_delta} (> 0)")
        if kswapd_wake_delta > 0:
            throttle_reasons.append(f"kswapd_wake_delta={kswapd_wake_delta} (> 0)")
        if pgsteal_direct_delta > 0:
            throttle_reasons.append(f"pgsteal_direct_delta={pgsteal_direct_delta} (> 0)")
        if pswpin_delta > 0:
            throttle_reasons.append(f"pswpin_delta={pswpin_delta} (> 0)")
        if pgmajfault_delta >= self.thresholds.pgmajfault_delta_warn:
            throttle_reasons.append(
                f"pgmajfault_delta={pgmajfault_delta} (>= {self.thresholds.pgmajfault_delta_warn})"
            )

        if verdict != ActionVerdict.ABORT_ZERO_SSD_VIOLATION and throttle_reasons:
            verdict = ActionVerdict.THROTTLE_BATCH
            reasons.extend(throttle_reasons)
        elif verdict == ActionVerdict.ABORT_ZERO_SSD_VIOLATION and throttle_reasons:
            reasons.extend(throttle_reasons)
        elif not reasons:
            reasons.append("0 swapout, 0 writepage, PSI < 1.0%, 0 direct reclaim")

        prev_verdict = self._last_verdict
        transition = f"{prev_verdict.value}->{verdict.value}"
        self._last_verdict = verdict

        return GuardEvaluation(
            tick=self._tick,
            timestamp_ns=ts,
            verdict=verdict.value,
            previous_verdict=prev_verdict.value,
            transition=transition,
            backend=self.backend,
            server_profile=self.server_profile,
            pswpin_delta=pswpin_delta,
            pswpout_delta=pswpout_delta,
            pgmajfault_delta=pgmajfault_delta,
            direct_reclaim_delta=direct_reclaim_delta,
            writepage_delta=writepage_delta,
            kswapd_wake_delta=kswapd_wake_delta,
            psi_some_avg10=psi.some_avg10,
            psi_full_avg10=psi.full_avg10,
            reasons=reasons,
            recommendations=build_server_recommendations(verdict, self.server_profile),
        )


def run_mock_simulation(
    server_profile: str = "both",
    thresholds: Optional[GuardThresholds] = None,
) -> Dict[str, Any]:
    """
    Simulate the full 3-stage 0-SSD guard lifecycle:
      1. Clean run (kGreen)
      2. Direct-reclaim + PSI pre-swap warning (kThrottleBatch)
      3. Swapout / writepage violation (kAbortZeroSsdViolation)
    """
    caps = detect_backend()
    guard = ZeroSsdGuard(
        backend=f"mock({caps.selected_backend})",
        server_profile=server_profile,
        thresholds=thresholds,
    )

    base_ts = 1_700_000_000_000_000_000
    scenarios = [
        (
            "clean_run",
            VmstatSample(pswpin=0, pswpout=0, pgmajfault=10, allocstall_direct=0),
            MemoryPsiSample(some_avg10=0.12, full_avg10=0.00, available=True),
            EbpfVmscanDelta(direct_reclaim_begin=0, writepage=0, kswapd_wake=0),
            base_ts,
        ),
        (
            "direct_reclaim_preswap_warning",
            VmstatSample(pswpin=0, pswpout=0, pgmajfault=14, allocstall_direct=2),
            MemoryPsiSample(some_avg10=2.45, full_avg10=0.40, available=True),
            EbpfVmscanDelta(direct_reclaim_begin=3, writepage=0, kswapd_wake=1),
            base_ts + 250_000_000,
        ),
        (
            "zero_ssd_swap_violation",
            VmstatSample(pswpin=0, pswpout=16, pgmajfault=22, allocstall_direct=5),
            MemoryPsiSample(some_avg10=6.80, full_avg10=2.15, available=True),
            EbpfVmscanDelta(direct_reclaim_begin=6, writepage=4, kswapd_wake=2),
            base_ts + 500_000_000,
        ),
    ]

    events: List[Dict[str, Any]] = []
    for stage_name, vmstat, psi, ebpf_delta, ts in scenarios:
        evaluation = guard.evaluate(vmstat, psi, ebpf_delta=ebpf_delta, timestamp_ns=ts)
        record = asdict(evaluation)
        record["stage"] = stage_name
        events.append(record)

    return {
        "mode": "mock",
        "server_profile": server_profile,
        "bpf_source": str(DEFAULT_BPF_SOURCE),
        "capabilities": asdict(caps),
        "verdict_sequence": [ev["verdict"] for ev in events],
        "events": events,
    }


def run_live_polling(
    *,
    server_profile: str = "both",
    interval_ms: float = 250.0,
    samples: int = 1,
    thresholds: Optional[GuardThresholds] = None,
) -> Dict[str, Any]:
    """Run live 0-SSD guard polling using eBPF (if privileged) or procfs+PSI fallback."""
    caps = detect_backend()
    guard = ZeroSsdGuard(
        backend=caps.selected_backend,
        server_profile=server_profile,
        thresholds=thresholds,
    )

    events: List[Dict[str, Any]] = []
    interval_sec = max(0.001, interval_ms / 1000.0)

    # Seed baseline vmstat before sampling deltas
    baseline_vmstat = read_proc_vmstat()
    baseline_psi = read_proc_pressure_memory()
    guard.evaluate(baseline_vmstat, baseline_psi)

    event_buf: Any = deque(maxlen=1000) if samples <= 0 else events
    bpf_proc: Optional[subprocess.Popen[str]] = None
    if caps.selected_backend == "ebpf_tracepoint" and caps.bpftrace_path:
        script = BPFTRACE_VMSCAN_SCRIPT % max(10, int(interval_ms))
        try:
            bpf_proc = subprocess.Popen(
                [caps.bpftrace_path, "-e", script],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        except OSError:
            bpf_proc = None
            guard.backend = "procfs_psi_fallback"

    try:
        taken = 0
        while samples <= 0 or taken < samples:
            ebpf_delta = EbpfVmscanDelta()
            if bpf_proc is not None and bpf_proc.stdout is not None:
                line = bpf_proc.stdout.readline()
                if line == "":
                    # bpftrace exited (EOF) -> fall back cleanly to /proc/vmstat + PSI
                    if bpf_proc.stderr is not None:
                        _ = bpf_proc.stderr.read()
                    bpf_proc.wait()
                    bpf_proc = None
                    guard.backend = "procfs_psi_fallback"
                    time.sleep(interval_sec)
                else:
                    parsed = parse_bpftrace_line(line)
                    if parsed is None:
                        # Ignore bpftrace startup banner ("Attaching 4 probes...") without consuming a sample
                        continue
                    ebpf_delta = parsed
            else:
                time.sleep(interval_sec)

            vmstat = read_proc_vmstat()
            psi = read_proc_pressure_memory()
            ev = guard.evaluate(vmstat, psi, ebpf_delta=ebpf_delta)
            event_buf.append(asdict(ev))
            taken += 1
    except KeyboardInterrupt:
        pass
    finally:
        if bpf_proc is not None:
            bpf_proc.terminate()
            try:
                bpf_proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                bpf_proc.kill()

    event_list = list(event_buf)
    return {
        "mode": "live",
        "server_profile": server_profile,
        "bpf_source": str(DEFAULT_BPF_SOURCE),
        "capabilities": asdict(caps),
        "verdict_sequence": [ev["verdict"] for ev in event_list],
        "events": event_list,
    }


def format_report_text(report: Dict[str, Any]) -> str:
    """Format a compact human-readable report for terminal output."""
    caps = report["capabilities"]
    lines = [
        f"[strata-zero-ssd-guard] mode={report['mode']} "
        f"profile={report['server_profile']} "
        f"backend={caps['selected_backend']}",
        f"  capability: {caps['reason']}",
    ]
    for ev in report["events"]:
        stage = f" stage={ev['stage']}" if "stage" in ev else ""
        lines.append(
            f"  tick={ev['tick']}{stage} verdict={ev['verdict']} "
            f"transition={ev['transition']} "
            f"pswpout_delta={ev['pswpout_delta']} "
            f"writepage_delta={ev['writepage_delta']} "
            f"direct_reclaim_delta={ev['direct_reclaim_delta']} "
            f"psi_some_avg10={ev['psi_some_avg10']:.2f}% "
            f"psi_full_avg10={ev['psi_full_avg10']:.2f}%"
        )
        for reason in ev["reasons"]:
            lines.append(f"    reason: {reason}")
        for srv, rec in ev["recommendations"].items():
            lines.append(f"    action[{srv}]: {rec}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Strata Real-Time 0-SSD Swap/Reclaim Guard (eBPF tracepoint:vmscan + "
            "/proc/vmstat & PSI fallback) for strata-nemochonk and Qwen4."
        )
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run 3-stage mock simulation (kGreen -> kThrottleBatch -> kAbortZeroSsdViolation).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write structured JSON telemetry report to this file path (CI friendly).",
    )
    parser.add_argument(
        "--server-profile",
        choices=("both", "nemochonk", "qwen4"),
        default="both",
        help="Target inference server profile(s) for throttle/abort recommendations.",
    )
    parser.add_argument(
        "--interval-ms",
        type=float,
        default=250.0,
        help="Polling interval in milliseconds for live mode (default: 250.0).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=1,
        help="Number of live samples to collect (0 = run continuously until SIGINT).",
    )
    parser.add_argument(
        "--psi-some-warn",
        type=float,
        default=1.0,
        help="PSI memory some avg10%% threshold for kThrottleBatch (default: 1.0).",
    )
    parser.add_argument(
        "--psi-full-warn",
        type=float,
        default=1.0,
        help="PSI memory full avg10%% threshold for kThrottleBatch (default: 1.0).",
    )
    parser.add_argument(
        "--fail-on-violation",
        action="store_true",
        help="Exit with code 2 in live mode if kAbortZeroSsdViolation is observed.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    thresholds = GuardThresholds(
        psi_some_avg10_warn=args.psi_some_warn,
        psi_full_avg10_warn=args.psi_full_warn,
    )

    if args.mock:
        report = run_mock_simulation(
            server_profile=args.server_profile,
            thresholds=thresholds,
        )
    else:
        report = run_live_polling(
            server_profile=args.server_profile,
            interval_ms=args.interval_ms,
            samples=args.samples,
            thresholds=thresholds,
        )

    print(format_report_text(report))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if (
        not args.mock
        and args.fail_on_violation
        and ActionVerdict.ABORT_ZERO_SSD_VIOLATION.value in report["verdict_sequence"]
    ):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
