#!/usr/bin/env python3
"""M1-M16 rocpd Compact Summarizer (<= 400 tokens / <= 1600 chars).

Python 3 stdlib CLI and library that reads a `rocprofv3` `rocpd` SQLite DB
(or CSV export), extracts Top-3 kernels by duration, computes L2 hit rate,
effective memory bandwidth vs. the RX 7800 XT 624 GB/s ceiling, HIP launch
density, host dispatch gap, and HIP sync stall time, detects the RDNA 3 AUTO
zero-read PMC trap, and emits compact JSON aligned with BENCHMARK_RECORD_SCHEMA
v1.4.0 (`overhead_tier: "tier1_on_demand_diagnostic"`).

For ROCm 10.2 public views, --tokens is the actual generated token count.
Absent evidence is null, not zero. A kernel gap is time uncovered by kernels
in one process/device span (other work, e.g. DMA, may overlap it). The legacy
hip_sync_stall_ms field sums blocking API durations, not GPU idle time.
No profiler attribution from a kernel name alone.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import heapq
import json
import math
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote as _url_quote

SCHEMA_VERSION = "1.4.0"
OVERHEAD_TIER = "tier1_on_demand_diagnostic"
TARGET_GPU = "RX 7800 XT"
RX_7800_XT_BW_CEILING_GBS = 624.0
MAX_JSON_CHARS = 1600

ZERO_READ_WARNING = (
    "RDNA3 AUTO zero-read trap (GL2C_HIT==0 & GL2C_MISS==0): "
    "set power_dpm_force_performance_level=profile_standard (STABLE_STD)."
)

HIP_LAUNCH_APIS = (
    "hiplaunchkernel",
    "hipmodulelaunchkernel",
    "hipextmodulelaunchkernel",
    "hiplaunchcooperativekernel",
    "hiplaunchkernelgdl",
)

# Exact launch names from the ROCm 10.2 HIP runtime/extension headers.
# Classic traces use the broader legacy heuristic. In particular, neither
# hipLaunchHostFunc nor graph-management calls submit a device kernel.
DEVICE_SUBMISSIONS = frozenset({
    "hipLaunchKernel", "hipLaunchKernelExC", "hipLaunchByPtr", "hipDrvLaunchKernelEx",
    "hipModuleLaunchKernel", "hipExtLaunchKernel", "hipExtModuleLaunchKernel",
    "hipHccModuleLaunchKernel", "hipLaunchCooperativeKernel", "hipGraphLaunch",
    "hipModuleLaunchCooperativeKernel", "hipModuleLaunchCooperativeKernelMultiDevice",
    "hipLaunchCooperativeKernelMultiDevice", "hipExtLaunchMultiKernelMultiDevice",
})

HIP_SYNC_APIS = (
    "hipdevicesynchronize",
    "hipstreamsynchronize",
    "hipeventsynchronize",
    "hipctxsynchronize",
    "hipstreamwaitevent",
)

_SYNC_VIEW_NAMES = frozenset({
    "hipDeviceSynchronize",
    "hipStreamSynchronize",
    "hipEventSynchronize",
    "hipCtxSynchronize",
})


def _merge_intervals_ns(intervals: Sequence[Tuple[int, int]]) -> int:
    """Return total union length (ns) of [start, end] intervals."""
    valid = [(s, e) for s, e in intervals if e > s]
    if not valid:
        return 0
    valid.sort(key=lambda x: x[0])
    total = 0
    cur_s, cur_e = valid[0]
    for s, e in valid[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def _merge_intervals_span_ns(intervals: List[Tuple[int, int]]) -> Tuple[int, int]:
    """Return (span_ns, active_ns) in a single sort + pass over valid (start < end) intervals."""
    if not intervals:
        return 0, 0
    intervals.sort()
    cur_s, cur_e = intervals[0]
    span_start = cur_s
    span_end = cur_e
    total = 0
    for s, e in intervals[1:]:
        if e > span_end:
            span_end = e
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return max(0, span_end - span_start), total


def _is_hip_launch(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in HIP_LAUNCH_APIS) or (
        "hip" in low and "launch" in low
    )


def _is_hip_sync(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in HIP_SYNC_APIS) or (
        "hip" in low and "synchronize" in low
    )


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "" or isinstance(val, bool):
        return default
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return default
    return f if math.isfinite(f) else default


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or val == "" or isinstance(val, bool):
        return default
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        try:
            return int(val)
        except ValueError:
            pass
    try:
        f = float(val)
        if not math.isfinite(f):
            return default
        return int(f)
    except (TypeError, ValueError, OverflowError):
        return default


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    with contextlib.closing(
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type IN ('table','view') AND name = ?",
            (name,),
        )
    ) as cur:
        return cur.fetchone() is not None


def _quote_ident(ident: str) -> str:
    return f'"{ident.replace(chr(34), chr(34) * 2)}"'


def _table_columns(conn: sqlite3.Connection, name: str) -> Dict[str, str]:
    with contextlib.closing(conn.execute(f"PRAGMA table_info({_quote_ident(name)})")) as cur:
        return {row[1].lower(): row[1] for row in cur.fetchall()}


def _pick_col(cols: Dict[str, str], candidates: Sequence[str]) -> Optional[str]:
    for cand in candidates:
        if cand.lower() in cols:
            return cols[cand.lower()]
    return None


def _load_string_map(conn: sqlite3.Connection) -> Dict[int, str]:
    for tbl in ("rocpd_string", "strings", "string"):
        if _table_exists(conn, tbl):
            cols = _table_columns(conn, tbl)
            id_col = _pick_col(cols, ("id", "string_id"))
            val_col = _pick_col(cols, ("string", "value", "name"))
            if id_col and val_col:
                with contextlib.closing(
                    conn.execute(f"SELECT {_quote_ident(id_col)}, {_quote_ident(val_col)} FROM {_quote_ident(tbl)}")
                ) as cur:
                    out: Dict[int, str] = {}
                    for r in cur:
                        if r[0] is not None:
                            try:
                                out[int(r[0])] = str(r[1])
                            except (TypeError, ValueError):
                                continue
                    return out
    return {}


def _open_sqlite_readonly(db_path: Path) -> sqlite3.Connection:
    """Open SQLite DB read-only with busy timeout, avoiding accidental DB creation."""
    uri = f"file:{_url_quote(db_path.resolve().as_posix(), safe='/:')}?mode=ro"
    return sqlite3.connect(uri, uri=True, timeout=5.0)


_PMC_SQL_LIST = "('GL2C_HIT','GL2C_MISS','FETCH_SIZE','WRITE_SIZE')"
_SQL_TRIM_WS = "' ' || char(9, 10, 11, 12, 13)"


def _extract_trace_views(conn: sqlite3.Connection) -> Dict[str, Any]:
    """ROCm 10.2 public views already join strings/symbols using the capture GUID.

    Do not merge multiple process/device clocks, infer HIP launches from
    kernel counts (graphs!), or fabricate counters for a trace-only capture.
    """
    agg: Dict[str, List[int]] = {}
    total_kernel_ns = 0
    intervals: List[Tuple[int, int]] = []
    kernel_count = 0
    # Per-event bit masks share membership and duplicate detection across all
    # four PMC keys. Trace-only captures need no event-ID index at all.
    has_pmc = _table_exists(conn, "pmc_events")
    event_masks = {} if has_pmc else None
    scopes = set()
    bad_time = False
    with contextlib.closing(
        conn.execute('SELECT guid,pid,agent_abs_index,event_id,name,start,"end" FROM kernels')
    ) as kcur:
        for guid, pid, agent, event, name, start, end in kcur:
            scopes.add((guid, pid, agent))
            if event_masks is not None:
                event_masks.setdefault(event, 0)
            if (type(start) is not int or type(end) is not int
                    or start < 0 or end <= start):
                bad_time = True
                continue
            dur_ns = end - start
            kname = str(name or "unknown_kernel")
            entry = agg.get(kname)
            if entry is None:
                agg[kname] = [dur_ns, 1]
            else:
                entry[0] += dur_ns
                entry[1] += 1
            total_kernel_ns += dur_ns
            intervals.append((start, end))
            kernel_count += 1
    scope0 = next(iter(scopes)) if len(scopes) == 1 else None
    one_scope = scope0 is not None and None not in scope0
    timed = one_scope and not bad_time and kernel_count > 0

    hip_calls = launches = sync_ns = 0
    hip_scopes = set()
    bad_sync = False
    with contextlib.closing(
        conn.execute(
            "SELECT guid, pid, name, COUNT(*), "
            "SUM(CASE WHEN typeof(duration) = 'integer' AND duration >= 0 THEN duration ELSE 0 END), "
            "SUM(CASE WHEN typeof(duration) != 'integer' OR duration < 0 THEN 1 ELSE 0 END) "
            "FROM regions "
            "WHERE upper(category) LIKE 'HIP_RUNTIME_API%' "
            "OR upper(category) LIKE 'HIP_COMPILER_API%' "
            "GROUP BY guid, pid, name"
        )
    ) as rcur:
        for guid, pid, name, cnt, dur_sum, bad_cnt in rcur:
            hip_scopes.add((guid, pid))
            hip_calls += cnt
            name = str(name).removesuffix("_spt")
            if name in DEVICE_SUBMISSIONS:
                launches += cnt
            # A stream wait only enqueues a dependency. Synchronous API time
            # is a host-side sum; it can overlap execution or another thread.
            if name in _SYNC_VIEW_NAMES:
                if bad_cnt:
                    bad_sync = True
                else:
                    sync_ns += dur_sum
    paired = timed and launches > 0 and hip_scopes == {scope[:2] for scope in scopes}

    pmc = dict.fromkeys(("GL2C_HIT", "GL2C_MISS", "FETCH_SIZE", "WRITE_SIZE"), 0.0)
    counts = dict.fromkeys(pmc, 0)
    key_masks = {key: 1 << i for i,key in enumerate(pmc)}
    invalid = set()
    if timed and event_masks is not None:
        scope_guid = scope0[0]
        _isfinite = math.isfinite
        with contextlib.closing(
            conn.execute(
                f"SELECT upper(trim(counter_name, {_SQL_TRIM_WS})) AS k, guid, event_id, counter_value "
                f"FROM pmc_events WHERE k IN {_PMC_SQL_LIST}"
            )
        ) as pcur:
            for key, guid, event, raw in pcur:
                mask = event_masks.get(event)
                bit = key_masks[key]
                if guid != scope_guid or event is None or mask is None or mask & bit:
                    invalid.add(key)
                    continue
                t_raw = type(raw)
                if t_raw is float:
                    if not _isfinite(raw) or raw < 0.0:
                        invalid.add(key)
                        continue
                    value = raw
                elif t_raw is int:
                    if raw < 0:
                        invalid.add(key)
                        continue
                    value = float(raw)
                else:
                    value = _safe_float(raw, math.nan)
                    if not _isfinite(value) or value < 0.0:
                        invalid.add(key)
                        continue
                event_masks[event] = mask | bit
                counts[key] += 1
                pmc[key] += value
    covered = {k for k in pmc if timed and event_masks is not None and len(event_masks) == kernel_count
               and counts[k] == kernel_count and k not in invalid and math.isfinite(pmc[k])}
    return {
        "agg": agg, "total_kernel_ns": total_kernel_ns, "intervals": intervals,
        "kernel_count": kernel_count,
        "pmc_totals": pmc, "hip_launches": launches, "hip_sync_ns": sync_ns,
        "trace": {"hip_calls": hip_calls, "kernels": kernel_count, "timed": timed,
                  "paired": paired, "sync_timed": paired and not bad_sync,
                  "l2": {"GL2C_HIT", "GL2C_MISS"} <= covered,
                  "bw": {"FETCH_SIZE", "WRITE_SIZE"} <= covered,
                  "verifier_to_sampler": "UNMEASURED"},
    }


def _extract_from_sqlite(
    db_path: Path,
) -> Dict[str, Any]:
    """Extract kernel dispatches, PMC counters, and HIP API records from rocpd SQLite."""
    with contextlib.closing(_open_sqlite_readonly(db_path)) as conn:
        # Keep kernel, API and PMC queries in the same SQLite read snapshot.
        conn.execute("BEGIN")
        if (_table_exists(conn, "kernels") and _table_exists(conn, "regions")
                and {"guid", "pid", "agent_abs_index", "event_id"} <= _table_columns(conn, "kernels").keys()):
            return _extract_trace_views(conn)
        str_map = _load_string_map(conn)

        # 1. Kernel dispatches
        agg: Dict[str, List[int]] = {}
        total_kernel_ns = 0
        intervals: List[Tuple[int, int]] = []
        kernel_count = 0
        kernel_tbl = None
        for cand in ("rocpd_kernel_dispatch", "kernel_dispatch", "rocpd_op", "kernels"):
            if _table_exists(conn, cand):
                kernel_tbl = cand
                break

        pmc_totals: Dict[str, float] = {
            "GL2C_HIT": 0.0,
            "GL2C_MISS": 0.0,
            "FETCH_SIZE": 0.0,
            "WRITE_SIZE": 0.0,
        }

        if kernel_tbl:
            cols = _table_columns(conn, kernel_tbl)
            name_col = _pick_col(cols, ("kernel_name", "name", "op_name"))
            name_id_col = _pick_col(cols, ("kernel_id", "name_id", "string_id"))
            start_col = _pick_col(cols, ("start", "start_ns", "start_timestamp", "begin_ns"))
            end_col = _pick_col(cols, ("end", "end_ns", "end_timestamp"))
            dur_col = _pick_col(cols, ("duration_ns", "duration", "dur_ns"))

            pmc_col_map: Dict[str, Optional[str]] = {
                k: _pick_col(cols, (k, k.lower())) for k in pmc_totals
            }

            select_parts: List[str] = []
            keys: List[str] = []
            for key, col in (
                ("name", name_col),
                ("name_id", name_id_col),
                ("start", start_col),
                ("end", end_col),
                ("dur", dur_col),
            ):
                if col:
                    select_parts.append(col)
                    keys.append(key)
            for k, col in pmc_col_map.items():
                if col:
                    select_parts.append(col)
                    keys.append(k)

            if select_parts:
                idx = {k: i for i, k in enumerate(keys)}
                i_name = idx.get("name")
                i_nid = idx.get("name_id")
                i_start = idx.get("start")
                i_end = idx.get("end")
                i_dur = idx.get("dur")
                pmc_idx = [(k, idx[k]) for k in pmc_totals if k in idx]
                with contextlib.closing(
                    conn.execute(f"SELECT {', '.join(_quote_ident(c) for c in select_parts)} FROM {_quote_ident(kernel_tbl)}")
                ) as cur:
                    for row in cur:
                        kname = row[i_name] if i_name is not None else None
                        if not kname and i_nid is not None and row[i_nid] is not None:
                            nid = _safe_int(row[i_nid], -1)
                            kname = str_map.get(nid, f"kernel_{row[i_nid]}")
                        kname = str(kname or "unknown_kernel")
                        start_ns = _safe_int(row[i_start], 0) if i_start is not None else 0
                        end_ns = _safe_int(row[i_end], 0) if i_end is not None else 0
                        if i_dur is not None and row[i_dur] is not None:
                            dur_ns = max(0, _safe_int(row[i_dur], 0))
                        else:
                            dur_ns = max(0, end_ns - start_ns)
                        eff_end = end_ns if end_ns > start_ns else start_ns + dur_ns
                        entry = agg.get(kname)
                        if entry is None:
                            agg[kname] = [dur_ns, 1]
                        else:
                            entry[0] += dur_ns
                            entry[1] += 1
                        total_kernel_ns += dur_ns
                        if eff_end > start_ns:
                            intervals.append((start_ns, eff_end))
                        kernel_count += 1
                        for k, pi in pmc_idx:
                            val = row[pi]
                            if val is not None:
                                vf = _safe_float(val, 0.0)
                                if vf > 0.0:
                                    pmc_totals[k] += vf

        # 2. Separate PMC event table (standard rocpd_pmc_event / pmc_events)
        pmc_tbl = None
        for cand in ("rocpd_pmc_event", "pmc_events", "rocpd_pmc", "counters"):
            if _table_exists(conn, cand):
                pmc_tbl = cand
                break

        if pmc_tbl:
            cols = _table_columns(conn, pmc_tbl)
            cname_col = _pick_col(cols, ("counter_name", "name", "pmc_name", "metric"))
            cname_id_col = _pick_col(cols, ("counter_id", "pmc_id", "name_id"))
            val_col = _pick_col(cols, ("counter_value", "value", "val"))
            if val_col and (cname_col or cname_id_col):
                # Optional counter info lookup table
                pmc_info_map: Dict[int, str] = {}
                for info_tbl in ("rocpd_pmc_info", "pmc_info", "rocpd_counter_info"):
                    if _table_exists(conn, info_tbl):
                        icols = _table_columns(conn, info_tbl)
                        iid = _pick_col(icols, ("id", "counter_id", "pmc_id"))
                        iname = _pick_col(icols, ("name", "counter_name", "symbol"))
                        if iid and iname:
                            with contextlib.closing(
                                conn.execute(f"SELECT {_quote_ident(iid)}, {_quote_ident(iname)} FROM {_quote_ident(info_tbl)}")
                            ) as icur:
                                for r in icur:
                                    if r[0] is not None:
                                        try:
                                            pmc_info_map[int(r[0])] = str(r[1])
                                        except (TypeError, ValueError):
                                            continue
                            break

                sel = [cname_col or cname_id_col, val_col]
                pmc_sql = f"SELECT {_quote_ident(sel[0])}, {_quote_ident(sel[1])} FROM {_quote_ident(pmc_tbl)}"
                if cname_col:
                    pmc_sql += f" WHERE upper(trim({_quote_ident(cname_col)}, {_SQL_TRIM_WS})) IN {_PMC_SQL_LIST}"
                with contextlib.closing(conn.execute(pmc_sql)) as pcur:
                    for r in pcur:
                        if cname_col:
                            cname = str(r[0])
                        else:
                            if r[0] is None:
                                continue
                            try:
                                cid = int(r[0])
                            except (TypeError, ValueError):
                                continue
                            cname = pmc_info_map.get(cid) or str_map.get(cid, "")
                        cname_up = cname.strip().upper()
                        if cname_up in pmc_totals:
                            vf = _safe_float(r[1], 0.0)
                            if vf > 0.0:
                                pmc_totals[cname_up] += vf

        # 3. HIP API table
        hip_launches = 0
        hip_sync_ns = 0
        hip_tbl = None
        for cand in ("rocpd_hip_api", "hip_api", "rocpd_api", "api_trace"):
            if _table_exists(conn, cand):
                hip_tbl = cand
                break

        if hip_tbl:
            cols = _table_columns(conn, hip_tbl)
            aname_col = _pick_col(cols, ("api_name", "name", "function", "op_name"))
            aname_id_col = _pick_col(cols, ("name_id", "api_id", "string_id"))
            start_col = _pick_col(cols, ("start", "start_ns", "start_timestamp"))
            end_col = _pick_col(cols, ("end", "end_ns", "end_timestamp"))
            dur_col = _pick_col(cols, ("duration_ns", "duration", "dur_ns"))

            sel_parts: List[str] = []
            keys = []
            for key, col in (
                ("name", aname_col),
                ("name_id", aname_id_col),
                ("start", start_col),
                ("end", end_col),
                ("dur", dur_col),
            ):
                if col:
                    sel_parts.append(col)
                    keys.append(key)

            if sel_parts:
                idx = {k: i for i, k in enumerate(keys)}
                i_name = idx.get("name")
                i_nid = idx.get("name_id")
                i_start = idx.get("start")
                i_end = idx.get("end")
                i_dur = idx.get("dur")
                with contextlib.closing(
                    conn.execute(f"SELECT {', '.join(_quote_ident(c) for c in sel_parts)} FROM {_quote_ident(hip_tbl)}")
                ) as hcur:
                    for row in hcur:
                        aname = row[i_name] if i_name is not None else None
                        if not aname and i_nid is not None and row[i_nid] is not None:
                            aname = str_map.get(_safe_int(row[i_nid], -1), "")
                        aname = str(aname or "")
                        if _is_hip_launch(aname):
                            hip_launches += 1
                        if _is_hip_sync(aname):
                            if i_dur is not None and row[i_dur] is not None:
                                dur_ns = max(0, _safe_int(row[i_dur], 0))
                            else:
                                s_ns = _safe_int(row[i_start], 0) if i_start is not None else 0
                                e_ns = _safe_int(row[i_end], 0) if i_end is not None else 0
                                dur_ns = max(0, e_ns - s_ns)
                            hip_sync_ns += dur_ns

        # Optional metadata table for tokens count
        db_tokens: Optional[int] = None
        for meta_tbl in ("rocpd_metadata", "metadata", "run_metadata"):
            if _table_exists(conn, meta_tbl):
                cols = _table_columns(conn, meta_tbl)
                kcol = _pick_col(cols, ("key", "name"))
                vcol = _pick_col(cols, ("value", "val"))
                if kcol and vcol:
                    with contextlib.closing(
                        conn.execute(f"SELECT {_quote_ident(kcol)}, {_quote_ident(vcol)} FROM {_quote_ident(meta_tbl)}")
                    ) as mcur:
                        for k, v in mcur:
                            if str(k).lower() in ("tokens", "num_tokens", "generated_tokens"):
                                t = _safe_int(v, 0)
                                if t > 0:
                                    db_tokens = t
                                break

        return {
            "agg": agg,
            "total_kernel_ns": total_kernel_ns,
            "intervals": intervals,
            "kernel_count": kernel_count,
            "pmc_totals": pmc_totals,
            "hip_launches": hip_launches if hip_launches > 0 else kernel_count,
            "hip_sync_ns": hip_sync_ns,
            "db_tokens": db_tokens,
        }


def _csv_first(row: Dict[str, Any], cols: Sequence[str]) -> Optional[str]:
    for c in cols:
        v = row.get(c)
        if v:
            return v
    return None


def _csv_hip_sync_ns(
    row: Dict[str, Any],
    dur_cols: Sequence[str],
    start_cols: Sequence[str],
    end_cols: Sequence[str],
) -> int:
    dur_raw = _csv_first(row, dur_cols)
    if dur_raw is not None:
        return max(0, _safe_int(dur_raw, 0))
    s = _safe_int(_csv_first(row, start_cols), 0)
    e = _safe_int(_csv_first(row, end_cols), 0)
    return max(0, e - s)


def _row_first(row: Sequence[str], indices: Sequence[int]) -> Optional[str]:
    n = len(row)
    for i in indices:
        if i < n:
            v = row[i]
            if v:
                return v
    return None


def _row_hip_sync_ns(
    row: Sequence[str],
    dur_idxs: Sequence[int],
    start_idxs: Sequence[int],
    end_idxs: Sequence[int],
) -> int:
    dur_raw = _row_first(row, dur_idxs)
    if dur_raw is not None:
        return max(0, _safe_int(dur_raw, 0))
    s = _safe_int(_row_first(row, start_idxs), 0)
    e = _safe_int(_row_first(row, end_idxs), 0)
    return max(0, e - s)


def _extract_from_csv(
    csv_path: Path,
    hip_csv_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Extract kernel dispatches, PMC counters, and optional HIP API records from CSV."""
    agg: Dict[str, List[int]] = {}
    total_kernel_ns = 0
    intervals: List[Tuple[int, int]] = []
    kernel_count = 0
    pmc_totals: Dict[str, float] = {
        "GL2C_HIT": 0.0,
        "GL2C_MISS": 0.0,
        "FETCH_SIZE": 0.0,
        "WRITE_SIZE": 0.0,
    }
    hip_launches = 0
    hip_sync_ns = 0

    def _resolve_idx(col_map: Dict[str, int], *groups: Sequence[str]) -> List[Tuple[int, ...]]:
        return [tuple(col_map[c] for c in g if c in col_map) for g in groups]

    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header is not None:
            col_map = {h.strip().lower(): i for i, h in enumerate(header) if h is not None}
            (
                ev_idxs, api_idxs, kname_idx_strict, kname_idxs,
                start_idxs, end_idxs, dur_idxs, hip_dur_idxs, hip_start_idxs, hip_end_idxs,
            ) = _resolve_idx(
                col_map,
                ("event_type", "type"),
                ("api_name", "hip_api"),
                ("kernel_name",),
                ("kernel_name", "kernelname", "name"),
                ("start_ns", "start_timestamp", "start"),
                ("end_ns", "end_timestamp", "end"),
                ("duration_ns", "durationns", "duration"),
                ("duration_ns", "duration", "dur_ns"),
                ("start_ns", "start_timestamp"),
                ("end_ns", "end_timestamp"),
            )
            pmc_idxs = [(k, col_map[k.lower()]) for k in pmc_totals if k.lower() in col_map]

            for row in reader:
                if not row:
                    continue
                event_type = (_row_first(row, ev_idxs) or "").lower()
                api_name = _row_first(row, api_idxs) or ""
                if event_type == "hip_api" or (api_name and not _row_first(row, kname_idx_strict)):
                    if _is_hip_launch(api_name):
                        hip_launches += 1
                    if _is_hip_sync(api_name):
                        hip_sync_ns += _row_hip_sync_ns(row, hip_dur_idxs, hip_start_idxs, hip_end_idxs)
                    continue

                kname = _row_first(row, kname_idxs) or "unknown_kernel"
                start_ns = _safe_int(_row_first(row, start_idxs), 0)
                end_ns = _safe_int(_row_first(row, end_idxs), 0)
                dur_raw = _row_first(row, dur_idxs)
                dur_ns = max(0, _safe_int(dur_raw, 0)) if dur_raw is not None else max(0, end_ns - start_ns)
                eff_end = end_ns if end_ns > start_ns else start_ns + dur_ns

                entry = agg.get(kname)
                if entry is None:
                    agg[kname] = [dur_ns, 1]
                else:
                    entry[0] += dur_ns
                    entry[1] += 1
                total_kernel_ns += dur_ns
                if eff_end > start_ns:
                    intervals.append((start_ns, eff_end))
                kernel_count += 1
                n = len(row)
                for k, ci in pmc_idxs:
                    if ci < n:
                        raw_v = row[ci]
                        if raw_v:
                            vf = _safe_float(raw_v, 0.0)
                            if vf > 0.0:
                                pmc_totals[k] += vf

    if hip_csv_path and hip_csv_path.is_file():
        with hip_csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader, None)
            if header is not None:
                col_map = {h.strip().lower(): i for i, h in enumerate(header) if h is not None}
                api_idxs, hip_dur_idxs, hip_start_idxs, hip_end_idxs = _resolve_idx(
                    col_map,
                    ("api_name", "name", "function"),
                    ("duration_ns", "duration", "dur_ns"),
                    ("start_ns", "start_timestamp"),
                    ("end_ns", "end_timestamp"),
                )
                for row in reader:
                    if not row:
                        continue
                    aname = _row_first(row, api_idxs) or ""
                    if _is_hip_launch(aname):
                        hip_launches += 1
                    if _is_hip_sync(aname):
                        hip_sync_ns += _row_hip_sync_ns(row, hip_dur_idxs, hip_start_idxs, hip_end_idxs)

    return {
        "agg": agg,
        "total_kernel_ns": total_kernel_ns,
        "intervals": intervals,
        "kernel_count": kernel_count,
        "pmc_totals": pmc_totals,
        "hip_launches": hip_launches if hip_launches > 0 else kernel_count,
        "hip_sync_ns": hip_sync_ns,
        "db_tokens": None,
    }


def _truncate_name(name: str, max_len: int) -> str:
    if len(name) <= max_len:
        return name
    if max_len <= 3:
        return name[:max_len]
    return name[: max_len - 3] + "..."


def _enforce_budget(payload: Dict[str, Any], max_chars: int = MAX_JSON_CHARS) -> str:
    """Serialize payload compactly and guarantee length <= max_chars."""
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(serialized) <= max_chars:
        return serialized

    # Progressively tighten top-3 kernel names if mangled C++ names exceed budget
    for cap in (96, 64, 48, 32, 20, 12, 8):
        for k in payload.get("top3_kernels", []):
            k["name"] = _truncate_name(str(k.get("name", "")), cap)
        serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        if len(serialized) <= max_chars:
            return serialized

    # Final fallback: drop optional fields and trim warnings if still over budget
    payload.pop("target_gpu", None)
    if isinstance(payload.get("warnings"), list):
        payload["warnings"] = [_truncate_name(str(w), 64) for w in payload["warnings"][:2]]
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(serialized) > max_chars:
        raise ValueError(
            f"Compact summary exceeds {max_chars} char budget ({len(serialized)} chars)"
        )
    return serialized


def summarize_rocpd(
    input_path: str | Path,
    *,
    tokens: Optional[int] = None,
    hip_csv_path: Optional[str | Path] = None,
    max_chars: int = MAX_JSON_CHARS,
) -> Dict[str, Any]:
    """Summarize a rocprofv3 rocpd SQLite DB or CSV export into a compact dict."""
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars <= 0:
        raise ValueError(f"max_chars must be a positive integer, got {max_chars!r}")
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    if path.suffix.lower() == ".csv":
        extracted = _extract_from_csv(
            path, Path(hip_csv_path) if hip_csv_path else None
        )
    else:
        extracted = _extract_from_sqlite(path)

    pmc: Dict[str, float] = extracted["pmc_totals"]
    hip_launches: int = extracted["hip_launches"]
    hip_sync_ns: int = extracted["hip_sync_ns"]
    if tokens is not None:
        if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens <= 0:
            raise ValueError("tokens must be a positive integer")
        effective_tokens = tokens
    else:
        effective_tokens = extracted.get("db_tokens") or 1
        if effective_tokens <= 0:
            raise ValueError("tokens must be a positive integer")

    # Use pre-aggregated streaming structures when available
    if "agg" in extracted:
        agg: Dict[str, List[int]] = extracted["agg"]
        total_kernel_ns: int = extracted["total_kernel_ns"]
        intervals: List[Tuple[int, int]] = extracted["intervals"]
    else:
        agg = {}
        total_kernel_ns = 0
        intervals = []
        for k in extracted.get("kernels", ()):
            dur_ns = max(0, int(k["duration_ns"]))
            total_kernel_ns += dur_ns
            entry = agg.get(k["name"])
            if entry is None:
                agg[k["name"]] = [dur_ns, 1]
            else:
                entry[0] += dur_ns
                entry[1] += 1
            s, e = int(k["start_ns"]), int(k["end_ns"])
            if e > s:
                intervals.append((s, e))

    top3 = []
    for kname, stats in heapq.nlargest(3, agg.items(), key=lambda kv: kv[1][0]):
        share = (
            round(100.0 * stats[0] / total_kernel_ns, 2)
            if total_kernel_ns > 0
            else 0.0
        )
        top3.append(
            {
                "name": _truncate_name(kname, 80),
                "dur_ms": round(stats[0] / 1e6, 4),
                "calls": stats[1],
                "share_pct": share,
            }
        )

    # PMC metrics
    gl2c_hit = pmc["GL2C_HIT"]
    gl2c_miss = pmc["GL2C_MISS"]
    fetch_size = pmc["FETCH_SIZE"]
    write_size = pmc["WRITE_SIZE"]

    trace = extracted.get("trace")
    zero_read_trap = (gl2c_hit == 0.0 and gl2c_miss == 0.0 and (trace is None or trace["l2"]))
    l2_total = gl2c_hit + gl2c_miss
    if math.isfinite(l2_total) and l2_total > 0.0:
        raw_l2 = 100.0 * gl2c_hit / l2_total
        l2_hit_rate_pct: Optional[float] = round(raw_l2, 2) if math.isfinite(raw_l2) else 0.0
    else:
        l2_hit_rate_pct = 0.0

    # effective_bw_gbs = (FETCH_SIZE + WRITE_SIZE) * 1024 / duration_ns
    # (FETCH_SIZE + WRITE_SIZE are in KiB; bytes / ns == GB/s)
    if total_kernel_ns > 0 and math.isfinite(fetch_size + write_size):
        raw_bw = ((fetch_size + write_size) * 1024.0) / float(total_kernel_ns)
        effective_bw_gbs = round(raw_bw, 2) if math.isfinite(raw_bw) else 0.0
    else:
        effective_bw_gbs = 0.0

    raw_util = (100.0 * effective_bw_gbs / RX_7800_XT_BW_CEILING_GBS) if RX_7800_XT_BW_CEILING_GBS > 0 else 0.0
    bw_util_pct = round(raw_util, 2) if math.isfinite(raw_util) else 0.0

    # Host dispatch gap across active GPU span
    if intervals:
        span_ns, active_ns = _merge_intervals_span_ns(intervals)
        host_dispatch_gap_pct = (
            round(100.0 * max(0, span_ns - active_ns) / span_ns, 2)
            if span_ns > 0
            else 0.0
        )
    else:
        span_ns = active_ns = 0
        host_dispatch_gap_pct = 0.0

    total_hip_launches_per_tok = round(hip_launches / float(effective_tokens), 2)
    hip_sync_stall_ms = round(hip_sync_ns / 1e6, 4)

    warnings: List[str] = []
    if zero_read_trap:
        warnings.append(ZERO_READ_WARNING)

    payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "overhead_tier": OVERHEAD_TIER,
        "target_gpu": TARGET_GPU,
        "bw_ceiling_gbs": RX_7800_XT_BW_CEILING_GBS,
        "metrics": {
            "L2_hit_rate_pct": l2_hit_rate_pct,
            "effective_bw_gbs": effective_bw_gbs,
            "bw_util_pct": bw_util_pct,
            "total_hip_launches_per_tok": total_hip_launches_per_tok,
            "host_dispatch_gap_pct": host_dispatch_gap_pct,
            "hip_sync_stall_ms": hip_sync_stall_ms,
        },
        "top3_kernels": top3,
        "zero_read_trap": zero_read_trap,
        "warnings": warnings,
    }

    if trace is not None:
        m = payload["metrics"]
        trace["kernel_gap_ns"] = None
        if trace["timed"] and intervals:
            trace["kernel_gap_ns"] = span_ns - active_ns
        else:
            m["host_dispatch_gap_pct"] = None
        if not trace["l2"] or zero_read_trap:
            m["L2_hit_rate_pct"] = None
        if not trace["bw"]:
            m["effective_bw_gbs"] = m["bw_util_pct"] = None
        if not trace["paired"] or tokens is None:
            m["total_hip_launches_per_tok"] = None
        if not trace["sync_timed"]:
            m["hip_sync_stall_ms"] = None
        trace["scope"] = "Kernel gaps = uncovered span, not host attribution; sync = summed blocking API time."
        payload["trace"] = trace
        payload["status"] = "MEASURED" if None not in m.values() else "UNMEASURED"
        if payload["status"] == "UNMEASURED" and not zero_read_trap:
            warnings.append("Incomplete trace; null = unmeasured.")

    # Validate & enforce compact JSON budget
    _enforce_budget(payload, max_chars=max_chars)
    return payload


def summarize_rocpd_json(
    input_path: str | Path,
    *,
    tokens: Optional[int] = None,
    hip_csv_path: Optional[str | Path] = None,
    max_chars: int = MAX_JSON_CHARS,
) -> str:
    """Return compact JSON string guaranteed <= max_chars (default 1600)."""
    payload = summarize_rocpd(
        input_path,
        tokens=tokens,
        hip_csv_path=hip_csv_path,
        max_chars=max_chars,
    )
    return _enforce_budget(payload, max_chars=max_chars)


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="M1-M16 rocpd Compact Summarizer (<= 400 tokens / <= 1600 chars)"
    )
    p.add_argument("input_path", help="Path to rocprofv3 rocpd SQLite DB or CSV export")
    p.add_argument(
        "--tokens",
        type=int,
        default=None,
        help="Generated token count for total_hip_launches_per_tok (default: DB metadata or 1)",
    )
    p.add_argument(
        "--hip-csv",
        default=None,
        help="Optional companion HIP API CSV export when input_path is a kernel CSV",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    try:
        out = summarize_rocpd_json(
            args.input_path,
            tokens=args.tokens,
            hip_csv_path=args.hip_csv,
        )
    except (FileNotFoundError, sqlite3.DatabaseError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
