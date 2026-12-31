#!/usr/bin/env python3
"""ROCm rocprofv3 verify-window profiler and hotspot bucketer for Strata (Qwen 4).

Replaces Windows 11's opaque ``wait for rings`` (~11.86-12.01 ms/round across
40 layers, MTP <= 3.0 ms/round) with a structured ``rocprofv3`` kernel breakdown
on Ubuntu 24.04.5 LTS + ROCm 10.2 (gfx1101 / RX 7800 XT).

Python 3.11+ standard library only (zero third-party dependencies).
"""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal, InvalidOperation
import heapq
import functools
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

HIP_SAFE_CAP_ENV = "STRATA_HIP_SAFE_CAP_MIB"
HIP_SAFE_CAP_HEADLESS_MIB = 15872
HIP_SAFE_CAP_DISPLAY_MIB = 15360

WIN11_ANCHOR_LOW_MS = 11.86
WIN11_ANCHOR_HIGH_MS = 12.01
MTP_BUDGET_MS = 3.0
DEFAULT_RUN_TIMEOUT_S = 600.0

BUCKETS: tuple[str, ...] = (
    "GDN",
    "QSA",
    "MoE",
    "lm_head_LoRA",
    "MTP",
    "Other",
)

_BUCKET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "MTP",
        re.compile(
            r"(?:^|[_\W])(?:mtp|multi[_\-]?token|speculative|draft[_\-]?head|"
            r"verify[_\-]?(?:window|draft|tree)|enorm|hnorm)(?:$|[_\W])|"
            r"mtp_|_mtp",
            re.IGNORECASE,
        ),
    ),
    (
        "lm_head_LoRA",
        re.compile(
            r"lm[_\-]?head|lora|vocab[_\-]?proj|unembed|output[_\-]?logits|"
            r"logits[_\-]?proj",
            re.IGNORECASE,
        ),
    ),
    (
        "GDN",
        re.compile(
            r"(?:^|[_\W])(?:gdn|deltanet|delta[_\-]?net|gated[_\-]?delta|"
            r"delta[_\-]?rule|short[_\-]?conv|conv1d|ssm|chunk[_\-]?delta|"
            r"recurrent[_\-]?delta)(?:$|[_\W])|gdn_|_gdn",
            re.IGNORECASE,
        ),
    ),
    (
        "QSA",
        re.compile(
            r"(?:^|[_\W])(?:qsa|flash[_\-]?attn\w*|paged[_\-]?attn\w*|"
            r"paged[_\-]?attention|sdpa|gqa|gq[_\-]?attn|softmax[_\-]?attn|"
            r"attention|attn|rope|rotary|kv[_\-]?cache|qk[_\-]?norm)(?:$|[_\W])|"
            r"qsa_|_qsa",
            re.IGNORECASE,
        ),
    ),
    (
        "MoE",
        re.compile(
            r"(?:^|[_\W])(?:moe|fused[_\-]?moe|grouped[_\-]?gemm|expert\w*|"
            r"shared[_\-]?expert|router|routing|top[_\-]?k|swiglu|silu[_\-]?mul|"
            r"gate[_\-]?proj|up[_\-]?proj|down[_\-]?proj|scatter[_\-]?moe|"
            r"gather[_\-]?moe)(?:$|[_\W])|moe_|_moe",
            re.IGNORECASE,
        ),
    ),
)

_NAME_COL_CANDIDATES: tuple[str, ...] = (
    "name",
    "kernelname",
    "kernel",
    "functionname",
    "demangledname",
)

_DURATION_COL_CANDIDATES: tuple[tuple[str, float], ...] = (
    ("totaldurationns", 1.0),
    ("durationns", 1.0),
    ("totalduration", 1.0),
    ("duration", 1.0),
    ("totalns", 1.0),
    ("totaldurationus", 1_000.0),
    ("durationus", 1_000.0),
    ("totaldurationms", 1_000_000.0),
    ("durationms", 1_000_000.0),
    ("totaldurations", 1_000_000_000.0),
    ("durations", 1_000_000_000.0),
)

_CALLS_COL_CANDIDATES: tuple[str, ...] = (
    "calls",
    "count",
    "invocations",
    "numcalls",
    "dispatches",
)

_SCRATCH_SIZE_COL_CANDIDATES: tuple[str, ...] = (
    "allocationsize",
    "scratchsize",
    "sizebytes",
    "bytes",
    "size",
)

_SCRATCH_OP_COL_CANDIDATES: tuple[str, ...] = (
    "operation",
    "op",
    "kind",
    "event",
)


@dataclass(frozen=True)
class HipCapStatus:
    """Validation status for STRATA_HIP_SAFE_CAP_MIB."""

    mode: str
    recommended_mib: int
    configured_mib: int | None
    effective_mib: int
    ok: bool
    warning: str | None = None


@dataclass(frozen=True)
class BucketStats:
    """Aggregated timing and call metrics for a single Strata kernel bucket."""

    bucket: str
    total_ns: int
    ms_per_round: float
    pct_of_round: float
    calls: int


@dataclass(frozen=True)
class ScratchReport:
    """Result of checking a rocprofv3 scratch_memory_trace.csv file."""

    path: str
    events: int
    nonzero_events: int
    total_bytes: int
    max_bytes: int
    spill_pass: bool


_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_DECIMAL_NUMBER = re.compile(r"[+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")


def _normalize_col(name: str) -> str:
    """Normalize a CSV header name by stripping non-alphanumerics and lowercasing."""
    return _NON_ALNUM_RE.sub("", name.strip().lower())


def _is_blank_row(row: Mapping[Any, Any]) -> bool:
    for v in row.values():
        if isinstance(v, str) and v.strip():
            return False
        if isinstance(v, list) and any(isinstance(item, str) and item.strip() for item in v):
            return False
    return True


def detect_display_mode(
    mode: str = "auto",
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve 'headless' vs 'display' mode from explicit flag or environment."""
    if mode in ("headless", "display"):
        return mode
    source = os.environ if env is None else env
    if source.get("DISPLAY") or source.get("WAYLAND_DISPLAY"):
        return "display"
    return "headless"


def check_hip_safe_cap(
    mode: str = "auto",
    env: Mapping[str, str] | None = None,
) -> HipCapStatus:
    """Validate STRATA_HIP_SAFE_CAP_MIB against headless (15872) / display (15360) caps."""
    source = os.environ if env is None else env
    resolved_mode = detect_display_mode(mode=mode, env=source)
    recommended = (
        HIP_SAFE_CAP_DISPLAY_MIB
        if resolved_mode == "display"
        else HIP_SAFE_CAP_HEADLESS_MIB
    )
    raw = source.get(HIP_SAFE_CAP_ENV)
    if raw is None or raw.strip() == "":
        return HipCapStatus(
            mode=resolved_mode,
            recommended_mib=recommended,
            configured_mib=None,
            effective_mib=recommended,
            ok=True,
            warning=(
                f"{HIP_SAFE_CAP_ENV} is unset; defaulting to {recommended} MiB "
                f"({resolved_mode} safe cap)."
            ),
        )
    try:
        configured = int(raw.strip())
    except ValueError:
        return HipCapStatus(
            mode=resolved_mode,
            recommended_mib=recommended,
            configured_mib=None,
            effective_mib=recommended,
            ok=False,
            warning=(
                f"{HIP_SAFE_CAP_ENV}={raw!r} is not a valid integer; "
                f"recommended {resolved_mode} cap is {recommended} MiB."
            ),
        )

    if configured <= 0:
        return HipCapStatus(
            mode=resolved_mode,
            recommended_mib=recommended,
            configured_mib=configured,
            effective_mib=recommended,
            ok=False,
            warning=(
                f"{HIP_SAFE_CAP_ENV}={configured} must be positive; "
                f"recommended {resolved_mode} cap is {recommended} MiB."
            ),
        )

    if configured > recommended:
        return HipCapStatus(
            mode=resolved_mode,
            recommended_mib=recommended,
            configured_mib=configured,
            effective_mib=configured,
            ok=False,
            warning=(
                f"{HIP_SAFE_CAP_ENV}={configured} MiB exceeds {resolved_mode} "
                f"safe cap of {recommended} MiB (risk of VRAM/TTM spill)."
            ),
        )

    return HipCapStatus(
        mode=resolved_mode,
        recommended_mib=recommended,
        configured_mib=configured,
        effective_mib=configured,
        ok=True,
        warning=None,
    )


def build_rocprofv3_argv(
    out_dir: str | Path,
    command: str | Sequence[str],
    rocprof_bin: str = "rocprofv3",
    output_file: str | None = None,
) -> list[str]:
    """Build the argv list for rocprofv3 verify-window profiling."""
    if isinstance(command, str):
        target_argv = shlex.split(command)
    else:
        target_argv = list(command)

    if not target_argv:
        raise ValueError("Target --command must not be empty.")

    argv = [
        rocprof_bin,
        "--kernel-trace",
        "--hip-trace",
        "--scratch-memory-trace",
        "--stats",
        "--output-format",
        "csv",
        "pftrace",
        "--output-directory",
        str(out_dir),
    ]
    if output_file:
        argv.extend(["--output-file", output_file])
    argv.append("--")
    argv.extend(target_argv)
    return argv


def format_rocprofv3_shell_cmd(
    out_dir: str | Path,
    command: str | Sequence[str],
    hip_cap_mib: int | None = None,
    rocprof_bin: str = "rocprofv3",
    output_file: str | None = None,
) -> str:
    """Format a shell-ready rocprofv3 command string."""
    argv = build_rocprofv3_argv(
        out_dir=out_dir,
        command=command,
        rocprof_bin=rocprof_bin,
        output_file=output_file,
    )
    cmd_str = shlex.join(argv)
    if hip_cap_mib is not None:
        return f"{HIP_SAFE_CAP_ENV}={hip_cap_mib} {cmd_str}"
    return cmd_str


@functools.lru_cache(maxsize=4096)
def classify_kernel(kernel_name: str) -> str:
    """Classify a ROCm kernel name into one of the 6 Strata Qwen 4 buckets."""
    cleaned = kernel_name.strip()
    for bucket, pattern in _BUCKET_PATTERNS:
        if pattern.search(cleaned):
            return bucket
    return "Other"


def _find_column(
    norm_to_orig: Mapping[str, str],
    candidates: Sequence[str],
) -> str | None:
    for cand in candidates:
        if cand in norm_to_orig:
            return norm_to_orig[cand]
    return None


def _find_duration_column(
    norm_to_orig: Mapping[str, str],
) -> tuple[str, float]:
    for cand, mult in _DURATION_COL_CANDIDATES:
        if cand in norm_to_orig:
            return norm_to_orig[cand], mult
    # Do not mistake Average/Min/Max duration for aggregate duration.
    # Accept unknown spelling only if the normalized column is explicitly total.
    for norm, orig in norm_to_orig.items():
        if norm.startswith("totalduration"):
            for suffix,mult in (("ns",1),("us",1000),("ms",1000000),("s",1000000000)):
                if norm == "totalduration" + suffix:
                    return orig,mult
    raise ValueError(
        "Could not locate a duration column (e.g. TotalDurationNs, "
        f"TotalDuration, DurationNs) in CSV headers: {list(norm_to_orig.values())}"
    )


def _strict_scaled_int(raw: str, multiplier: int = 1, *, count: bool = False) -> int:
    """Use the integer fast path; only decimal units require conversion.

    Counter fields are integral, finite and nonnegative. Never turn a missing
    or malformed entry into a zero-duration or zero-scratch observation.
    """
    text = raw.strip()
    if "," in text:
        if not re.fullmatch(r"[+]?[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?", text):
            raise ValueError(f"invalid grouped number {raw!r}")
        text = text.replace(",", "")
    if text.startswith("-"):
        raise ValueError(f"negative number {raw!r}")
    if not text.removeprefix("+").isascii() or not text.removeprefix("+").isdecimal():
        if not _DECIMAL_NUMBER.fullmatch(text):
            raise ValueError(f"invalid number {raw!r}")
        try:
            decimal = Decimal(text)
            if not decimal.is_finite() or decimal < 0:
                raise ValueError(f"invalid number {raw!r}")
            # Convert exactly via ratio instead of Decimal's default precision
            # (or binary64, which drops integer nanoseconds past 2**53).
            numerator, denominator = decimal.as_integer_ratio()
            whole, fraction = divmod(numerator * multiplier, denominator)
            if count and fraction:
                raise ValueError(f"non-integral count {raw!r}")
            return whole + int(fraction * 2 > denominator or fraction * 2 == denominator and whole % 2 == 1)
        except (InvalidOperation, OverflowError) as exc:
            raise ValueError(f"invalid number {raw!r}") from exc
    return int(text) * multiplier


def _normalized_columns(fieldnames):
    columns = {}
    for name in fieldnames:
        normalized = _normalize_col(name)
        if not normalized:
            continue
        if normalized in columns:
            raise ValueError(f"ambiguous duplicate CSV header {name!r}")
        columns[normalized] = name
    return columns


def _cell(row, idx, context):
    if idx >= len(row) or not row[idx].strip():
        raise ValueError(f"missing {context} at CSV row")
    return row[idx]


def parse_scratch_csv(path: str | Path) -> ScratchReport:
    """Parse a rocprofv3 *_scratch_memory_trace.csv and verify the 0 B spill invariant."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Scratch trace CSV not found: {csv_path}")

    events = 0
    nonzero_events = 0
    total_bytes = 0
    max_bytes = 0

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        fieldnames = next(reader, None)
        if not fieldnames:
            raise ValueError(f"missing scratch trace header: {csv_path}")
        norm_to_orig = _normalized_columns(fieldnames)
        name_to_idx = {h: i for i, h in enumerate(fieldnames) if h}
        size_col = _find_column(norm_to_orig, _SCRATCH_SIZE_COL_CANDIDATES)
        op_col = _find_column(norm_to_orig, _SCRATCH_OP_COL_CANDIDATES)
        if size_col is None:
            raise ValueError("missing allocation size column in scratch trace")
        size_idx = name_to_idx[size_col]
        op_idx = name_to_idx[op_col] if op_col is not None else -1

        for row in reader:
            if not row or not any(cell.strip() for cell in row):
                continue
            events += 1
            if len(row) != len(fieldnames):
                raise ValueError(f"malformed scratch row {reader.line_num}")
            op_text = _cell(row,op_idx,"scratch operation").strip().upper() if op_idx >= 0 else ""
            is_free_only = "FREE" in op_text and "ALLOC" not in op_text

            if is_free_only:
                continue
            alloc_bytes = _strict_scaled_int(_cell(row,size_idx,"allocation size"), count=True)
            if alloc_bytes > 0:
                nonzero_events += 1
                total_bytes += alloc_bytes
                max_bytes = max(max_bytes, alloc_bytes)

    spill_pass = (nonzero_events == 0) and (total_bytes == 0)
    return ScratchReport(
        path=str(csv_path),
        events=events,
        nonzero_events=nonzero_events,
        total_bytes=total_bytes,
        max_bytes=max_bytes,
        spill_pass=spill_pass,
    )


def parse_kernel_stats_csv(
    path: str | Path,
    rounds: int = 1,
    scratch_csv: str | Path | None = None,
) -> dict[str, Any]:
    """Parse a rocprofv3 *_kernel_stats.csv and bucket hotspots per round."""
    if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
        raise ValueError(f"--rounds must be >= 1, got {rounds}")

    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Kernel stats CSV not found: {csv_path}")

    bucket_ns: dict[str, int] = {b: 0 for b in BUCKETS}
    bucket_calls: dict[str, int] = {b: 0 for b in BUCKETS}
    kernel_rows = 0
    kernels: dict[str, list[Any]] = {}

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        fieldnames = next(reader, None)
        if not fieldnames:
            raise ValueError(f"CSV file has no header row: {csv_path}")

        norm_to_orig = _normalized_columns(fieldnames)
        name_to_idx = {h: i for i, h in enumerate(fieldnames) if h}
        name_col = _find_column(norm_to_orig, _NAME_COL_CANDIDATES)
        if name_col is None:
            raise ValueError(
                "Could not locate a kernel name column (e.g. Name, KernelName) "
                f"in CSV headers: {list(fieldnames)}"
            )
        dur_col, dur_mult_to_ns = _find_duration_column(norm_to_orig)
        calls_col = _find_column(norm_to_orig, _CALLS_COL_CANDIDATES)
        name_idx = name_to_idx[name_col]
        dur_idx = name_to_idx[dur_col]
        calls_idx = name_to_idx[calls_col] if calls_col is not None else -1

        for row in reader:
            if not row or not any(cell.strip() for cell in row):
                continue
            if len(row) != len(fieldnames):
                raise ValueError(f"malformed kernel row {reader.line_num}")
            kname = _cell(row,name_idx,"kernel name").strip()
            dur_ns = _strict_scaled_int(_cell(row,dur_idx,"duration"), int(dur_mult_to_ns))
            calls = _strict_scaled_int(_cell(row,calls_idx,"calls"), count=True) if calls_idx >= 0 else 1
            if calls == 0 and dur_ns > 0:
                raise ValueError(f"positive duration with zero calls at row {reader.line_num}")
            # Classify each distinct kernel exactly once, retaining useful
            # per-symbol hotspots even when an architecture has new names.
            stats = kernels.get(kname)
            if stats is None:
                stats = kernels[kname] = [classify_kernel(kname), 0, 0]
            bucket = stats[0]
            stats[1] += dur_ns
            stats[2] += calls
            bucket_ns[bucket] += dur_ns
            bucket_calls[bucket] += calls
            kernel_rows += 1

    total_ns = sum(bucket_ns.values())
    total_calls = sum(bucket_calls.values())
    if not kernel_rows or not total_calls or not total_ns:
        raise ValueError(f"no positive-duration dispatched kernel evidence in {csv_path}")
    total_ms_per_round = (total_ns / 1_000_000.0) / rounds

    buckets_summary: dict[str, dict[str, Any]] = {}
    for b in BUCKETS:
        b_ns = bucket_ns[b]
        b_ms = (b_ns / 1_000_000.0) / rounds
        b_pct = (100.0 * b_ns / total_ns) if total_ns > 0 else 0.0
        stats = BucketStats(
            bucket=b,
            total_ns=b_ns,
            ms_per_round=round(b_ms, 6),
            pct_of_round=round(b_pct, 4),
            calls=bucket_calls[b],
        )
        buckets_summary[b] = asdict(stats)

    mtp_ms = buckets_summary["MTP"]["ms_per_round"]
    mtp_pass = buckets_summary["MTP"]["total_ns"] <= int(MTP_BUDGET_MS * 1_000_000) * rounds

    scratch_report: ScratchReport | None = None
    if scratch_csv is not None:
        scratch_report = parse_scratch_csv(scratch_csv)

    # Display the biggest symbols without sorting the whole symbol table.
    top = heapq.nsmallest(20, kernels.items(), key=lambda item: (-item[1][1], item[0]))
    return {
        "source_csv": str(csv_path),
        "timing_semantics": "aggregate kernel duration (not wall time; concurrent dispatches may overlap)",
        "unique_kernels": len(kernels),
        "top_kernels": [dict(name=name, bucket=entry[0], total_ns=entry[1], calls=entry[2],
                             ms_per_round=round(entry[1] / 1_000_000 / rounds, 6)) for name,entry in top],
        "rounds": rounds,
        "kernel_rows": kernel_rows,
        "total_ns": total_ns,
        "total_ms_per_round": round(total_ms_per_round, 6),
        "total_calls": total_calls,
        "buckets": buckets_summary,
        "win11_anchor": {
            "comparison_scope": "diagnostic aggregate duration, not a wall-clock speed comparison",
            "low_ms": WIN11_ANCHOR_LOW_MS,
            "high_ms": WIN11_ANCHOR_HIGH_MS,
            "delta_vs_low_ms": round(total_ms_per_round - WIN11_ANCHOR_LOW_MS, 6),
            "delta_vs_high_ms": round(total_ms_per_round - WIN11_ANCHOR_HIGH_MS, 6),
            "faster_than_anchor_high": total_ms_per_round <= WIN11_ANCHOR_HIGH_MS,
        },
        "mtp_budget_ms": MTP_BUDGET_MS,
        "mtp_ms_per_round": mtp_ms,
        "mtp_pass": mtp_pass,
        "scratch_csv": str(scratch_csv) if scratch_csv is not None else None,
        "scratch_spill_pass": (
            scratch_report.spill_pass if scratch_report is not None else None
        ),
        "scratch_total_bytes": (
            scratch_report.total_bytes if scratch_report is not None else None
        ),
        "scratch_max_bytes": (
            scratch_report.max_bytes if scratch_report is not None else None
        ),
        "scratch_events": (
            scratch_report.events if scratch_report is not None else None
        ),
    }


def format_markdown_report(report: Mapping[str, Any]) -> str:
    """Render the parsed verify-window report as a Markdown table + invariant summary."""
    lines: list[str] = [
        "### ROCm Verify-Window Kernel Breakdown (`rocprofv3`)",
        "",
        "| Bucket | ms/round | % of round | Calls |",
        "| --- | ---: | ---: | ---: |",
    ]
    buckets = report["buckets"]
    for name in BUCKETS:
        b = buckets[name]
        lines.append(
            f"| {name} | {b['ms_per_round']:.3f} | {b['pct_of_round']:.2f}% | {b['calls']} |"
        )

    total_pct = sum(buckets[name]["pct_of_round"] for name in BUCKETS)
    lines.append(
        f"| **Total** | **{report['total_ms_per_round']:.3f}** | "
        f"**{total_pct:.2f}%** | **{report['total_calls']}** |"
    )
    lines.append("")

    if "timing_semantics" in report:
        lines.append(f"- Timing: {report['timing_semantics']}. Historical anchor and budget comparisons are diagnostic only.")
    top = report.get("top_kernels", [])
    if top:
        lines.extend(["", "| Kernel | Bucket | ms/round | Calls |", "| --- | --- | ---: | ---: |"])
        for item in top:
            name = item["name"].replace("|", "\\|").replace("\n", " ").replace("\r", " ")
            lines.append(f"| {name} | {item['bucket']} | {item['ms_per_round']:.3f} | {item['calls']} |")
        lines.append("")
    anchor = report["win11_anchor"]
    delta_low = anchor["delta_vs_low_ms"]
    delta_high = anchor["delta_vs_high_ms"]
    lines.append(
        f"- **Win11 Anchor (`{anchor['low_ms']:.2f}–{anchor['high_ms']:.2f} ms/round`, "
        f"40 layers)**: current `{report['total_ms_per_round']:.3f} ms/round` "
        f"(delta `{delta_low:+.3f} ms` vs low, `{delta_high:+.3f} ms` vs high; "
        f"rounds={report['rounds']})"
    )

    mtp_status = "PASS" if report["mtp_pass"] else "FAIL"
    lines.append(
        f"- **MTP Budget (`<= {report['mtp_budget_ms']:.1f} ms/round`)**: "
        f"`{report['mtp_ms_per_round']:.3f} ms/round` -> **{mtp_status}**"
    )

    scratch_pass = report["scratch_spill_pass"]
    if scratch_pass is None:
        lines.append(
            "- **Flat-Scratch Spill (`0 B` invariant)**: N/A (`--scratch-csv` not provided)"
        )
    else:
        scratch_status = "PASS" if scratch_pass else "FAIL"
        lines.append(
            f"- **Flat-Scratch Spill (`0 B` invariant)**: "
            f"`{report['scratch_total_bytes']} B` across {report['scratch_events']} event(s) "
            f"(max `{report['scratch_max_bytes']} B`) -> **{scratch_status}**"
        )

    return "\n".join(lines)


def _trace_snapshot(directory: Path) -> dict[Path, tuple[int, ...]]:
    """Only report output produced by this invocation, not older traces."""
    result = {}
    for pattern in ("*_kernel_stats.csv", "*_scratch_memory_trace.csv"):
        for p in directory.glob(pattern):
            try:
                st = p.stat()
                if p.is_file():
                    result[p] = (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)
            except OSError:
                continue
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rocm_verify_window_profiler.py",
        description=(
            "Generate/run rocprofv3 verify-window traces and bucket kernel hotspots "
            "for Strata Qwen 4 on Ubuntu 24.04.5 LTS + ROCm 10.2 (gfx1101)."
        ),
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--print-cmd",
        action="store_true",
        help="Print the rocprofv3 command targeting --out-dir and --command.",
    )
    mode_group.add_argument(
        "--run",
        action="store_true",
        help="Execute rocprofv3 in a unique child of --out-dir, then parse that invocation's output.",
    )
    mode_group.add_argument(
        "--parse-csv",
        metavar="PATH",
        help="Parse an existing rocprofv3 *_kernel_stats.csv file.",
    )

    parser.add_argument(
        "--out-dir",
        default="artifacts/rocm_verify_window",
        help="Output directory for rocprofv3 traces (default: %(default)s).",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        help="Optional output filename prefix for rocprofv3 (--output-file).",
    )
    parser.add_argument(
        "--command",
        default="./build/strata_verify_bench --rounds 10",
        help="Target workload command to profile under rocprofv3 (default: %(default)s).",
    )
    parser.add_argument(
        "--rocprof-bin",
        default="rocprofv3",
        help="Path or binary name for rocprofv3 (default: %(default)s).",
    )
    parser.add_argument(
        "--display-mode",
        choices=("auto", "headless", "display"),
        default="auto",
        help=(
            "VRAM cap mode for STRATA_HIP_SAFE_CAP_MIB check: "
            "headless=15872 MiB, display=15360 MiB (default: auto)."
        ),
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=1,
        help="Number of verify-window rounds covered by the CSV (default: 1).",
    )
    parser.add_argument(
        "--scratch-csv",
        metavar="PATH",
        default=None,
        help="Optional *_scratch_memory_trace.csv to enforce the 0 B flat-scratch spill invariant.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_RUN_TIMEOUT_S,
        help="Timeout in seconds for --run rocprofv3 execution (default: %(default)s).",
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit structured JSON output instead of Markdown/text.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.print_cmd:
        cap = check_hip_safe_cap(mode=args.display_mode)
        if cap.warning:
            print(f"[WARN] {cap.warning}", file=sys.stderr)
        cmd_argv = build_rocprofv3_argv(
            out_dir=args.out_dir,
            command=args.command,
            rocprof_bin=args.rocprof_bin,
            output_file=args.output_file,
        )
        shell_cmd = f"{HIP_SAFE_CAP_ENV}={cap.effective_mib} {shlex.join(cmd_argv)}"
        if args.as_json:
            payload = {
                "command": shell_cmd,
                "argv": cmd_argv,
                "out_dir": str(args.out_dir),
                "hip_safe_cap": asdict(cap),
            }
            print(json.dumps(payload, indent=2))
        else:
            print(shell_cmd)
        return 0

    if args.run:
        cap = check_hip_safe_cap(mode=args.display_mode)
        if cap.warning:
            print(f"[WARN] {cap.warning}", file=sys.stderr)
        out_root = Path(args.out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        # The profiler owns its output directory. Two jobs sharing an output
        # root cannot make one job consume the other's trace or replace it.
        out_path = Path(tempfile.mkdtemp(prefix="run-", dir=out_root))
        cmd_argv = build_rocprofv3_argv(
            out_dir=out_path,
            command=args.command,
            rocprof_bin=args.rocprof_bin,
            output_file=args.output_file,
        )
        run_env = os.environ.copy()
        run_env.setdefault(HIP_SAFE_CAP_ENV, str(cap.effective_mib))
        timeout_s = (
            args.timeout
            if (
                not isinstance(args.timeout, bool)
                and isinstance(args.timeout, (int, float))
                and math.isfinite(args.timeout)
                and args.timeout > 0
            )
            else DEFAULT_RUN_TIMEOUT_S
        )
        before = _trace_snapshot(out_path)
        try:
            proc = subprocess.run(cmd_argv, env=run_env, timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired:
            print(f"[ERR] rocprofv3 timed out after {timeout_s:g}s", file=sys.stderr)
            return 124
        if proc.returncode != 0:
            return proc.returncode

        updated = {p for p, identity in _trace_snapshot(out_path).items() if before.get(p) != identity}
        kernel_files = [p for p in updated if p.name.endswith("_kernel_stats.csv")]
        if len(kernel_files) != 1:
            print(f"[ERR] expected one fresh kernel stats CSV, found {len(kernel_files)}; parse a specific file for multiprocess traces", file=sys.stderr)
            return 1
        kernel_csv = kernel_files[0]
        paired_scratch = kernel_csv.with_name(kernel_csv.name.removesuffix("_kernel_stats.csv") + "_scratch_memory_trace.csv")
        scratch_csv = Path(args.scratch_csv) if args.scratch_csv else paired_scratch if paired_scratch in updated else None
        report = parse_kernel_stats_csv(
            path=kernel_csv,
            rounds=args.rounds,
            scratch_csv=scratch_csv,
        )
    else:
        report = parse_kernel_stats_csv(
            path=args.parse_csv,
            rounds=args.rounds,
            scratch_csv=args.scratch_csv,
        )

    print(json.dumps(report, indent=2) if args.as_json else format_markdown_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
