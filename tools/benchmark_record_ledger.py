#!/usr/bin/env python3
"""Benchmark Record Schema v1.4.0 Unified Ledger & Cross-Gate Auditor.

Stdlib-only Python 3 CLI and library for ingesting, deduplicating (SHA-256),
cross-auditing (KLD, 0-SSD, HC_Q8=0, KV_FP8=0, M9 >= 100 tok/s & no-stacking,
Needle 3/3 PASS, rocpd zero-read trap), power efficiency comparison, and
compact JSON / Markdown rendering.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

if os.name == "nt":
    import msvcrt
else:
    import fcntl

SCHEMA_NAME = "BENCHMARK_RECORD_SCHEMA"
SCHEMA_VERSION = "1.4.0"
MAX_DELTA_KLD = 0.01
M9_MIN_TOK_S = 100.0
ELECTRICITY_JPY_PER_KWH = 31.0
MAX_COMPACT_JSON_CHARS = 1600

KIND_TRACK1 = "track1_ab"
KIND_ROCPD = "rocpd"
KIND_M9 = "m9_lora"
KIND_NEEDLE = "needle_512k"
VALID_KINDS = (KIND_TRACK1, KIND_ROCPD, KIND_M9, KIND_NEEDLE)
VALID_VERDICTS = ("ACCEPT", "REJECT", "DEAD_END", "BLOCKED")

_ADAPTER_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_ROCPD_ZERO_READ_RE = re.compile(r"zero[-_]read|profile_standard|stable_std", re.IGNORECASE)
_ROCPD_REQUIRED_METRICS = (
    "L2_hit_rate_pct", "effective_bw_gbs", "bw_util_pct",
    "total_hip_launches_per_tok", "host_dispatch_gap_pct", "hip_sync_stall_ms",
)
_VMSTAT_ZERO_SSD_KEYS = (
    ("pswpin", "pswpin_delta"),
    ("pswpout", "pswpout_delta"),
    ("pgmajfault", "pgmajfault_delta"),
)


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _dump_compact_ascii(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _as_dict(val: Any) -> Dict[str, Any]:
    return val if isinstance(val, dict) else {}


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    fd_owned = True
    try:
        fh = os.fdopen(fd, "w", encoding="utf-8")
        fd_owned = False
        with fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def compute_record_sha256(kind: str, record: Dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 digest over (kind, canonical JSON record)."""
    return hashlib.sha256(_canonical_json({"kind": kind, "record": record}).encode("utf-8")).hexdigest()


def _as_int_zero(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value == 0
    if isinstance(value, float):
        return math.isfinite(value) and value == 0.0
    if isinstance(value, str):
        return value.strip() == "0"
    return False


def _is_env_unset(env: Dict[str, Any], key: str) -> bool:
    return key not in env or env[key] is None or (isinstance(env[key], str) and env[key] == "")


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _safe_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return int(val) if (math.isfinite(val) and val.is_integer()) else None
    if isinstance(val, str):
        s = val.strip()
        if s:
            try:
                return int(s)
            except ValueError:
                return None
    return None


def _normalize_adapter_name(name: str) -> str:
    return _ADAPTER_NON_ALNUM_RE.sub("", name.strip().lower())


def compute_efficiency(
    tok_per_s: Optional[float],
    avg_power_w: Optional[float],
    jpy_per_kwh: float = ELECTRICITY_JPY_PER_KWH,
) -> Dict[str, Optional[float]]:
    """Compute tok/J and JPY per 1M tokens at the configured electricity rate."""
    tps, watts, rate = _safe_float(tok_per_s), _safe_float(avg_power_w), _safe_float(jpy_per_kwh)
    if tps is None or watts is None or tps <= 0.0 or watts <= 0.0:
        return {"tok_j": None, "jpy_per_1m_tok": None}
    tok_j = tps / watts
    # 1 kWh = 3.6e6 J -> JPY per 1M tok = (1e6 / tok_j) / 3.6e6 * jpy_per_kwh
    jpy_val = round((rate / 3.6) / tok_j, 2) if (rate is not None and rate >= 0.0) else None
    return {"tok_j": round(tok_j, 4), "jpy_per_1m_tok": jpy_val}


def _resolve_eff(
    tok_s: Optional[float],
    power_w: Optional[float],
    fallback_tok_j: Optional[float],
    jpy_per_kwh: float,
    rate: Optional[float],
) -> Dict[str, Optional[float]]:
    eff = compute_efficiency(tok_s, power_w, jpy_per_kwh=jpy_per_kwh)
    raw_tj = _safe_float(fallback_tok_j)
    if eff["tok_j"] is None and raw_tj is not None and raw_tj > 0.0:
        jpy_val = round((rate / 3.6) / raw_tj, 2) if (rate is not None and rate >= 0.0) else None
        return {"tok_j": round(raw_tj, 4), "jpy_per_1m_tok": jpy_val}
    return eff


def compare_power_efficiency(
    cand_tok_s: Optional[float],
    cand_power_w: Optional[float],
    base_tok_s: Optional[float],
    base_power_w: Optional[float],
    *,
    cand_tok_j: Optional[float] = None,
    base_tok_j: Optional[float] = None,
    jpy_per_kwh: float = ELECTRICITY_JPY_PER_KWH,
) -> Dict[str, Any]:
    """Compute candidate vs baseline power efficiency (tok/J and JPY/1M tok)."""
    rate = _safe_float(jpy_per_kwh)
    cand_eff = _resolve_eff(cand_tok_s, cand_power_w, cand_tok_j, jpy_per_kwh, rate)
    base_eff = _resolve_eff(base_tok_s, base_power_w, base_tok_j, jpy_per_kwh, rate)

    tok_j_delta_pct = (
        round(100.0 * (cand_eff["tok_j"] - base_eff["tok_j"]) / base_eff["tok_j"], 2)
        if cand_eff["tok_j"] is not None and base_eff["tok_j"] is not None and base_eff["tok_j"] > 0.0
        else None
    )
    jpy_1m_delta = (
        round(cand_eff["jpy_per_1m_tok"] - base_eff["jpy_per_1m_tok"], 2)
        if cand_eff["jpy_per_1m_tok"] is not None and base_eff["jpy_per_1m_tok"] is not None
        else None
    )
    return {
        "jpy_kwh": rate,
        "tok_j": cand_eff["tok_j"],
        "jpy_1m": cand_eff["jpy_per_1m_tok"],
        "base_tok_j": base_eff["tok_j"],
        "base_jpy_1m": base_eff["jpy_per_1m_tok"],
        "tok_j_delta_pct": tok_j_delta_pct,
        "jpy_1m_delta": jpy_1m_delta,
    }


def detect_record_kind(record: Dict[str, Any]) -> str:
    """Auto-detect producer kind for a benchmark JSON record."""
    if not isinstance(record, dict):
        raise ValueError("Record must be a JSON object.")
    metrics = record.get("metrics")
    gates = record.get("gates")

    if (
        str(record.get("spec", "")).startswith("m9_ja_lora")
        or ("adapter" in record and isinstance(gates, dict) and "tok_s_ge_100" in gates)
        or (isinstance(metrics, dict) and "leakage_per_1k_ja_chars" in metrics)
    ):
        return KIND_M9

    if (
        record.get("overhead_tier") == "tier1_on_demand_diagnostic"
        or "top3_kernels" in record
        or "zero_read_trap" in record
        or (isinstance(metrics, dict) and "L2_hit_rate_pct" in metrics)
    ):
        return KIND_ROCPD

    if "needles" in record and "verification" in record and ("ctx_tokens_target" in record or "needle_depths" in record):
        return KIND_NEEDLE

    if (
        record.get("track") == "track1"
        or (record.get("schema") == SCHEMA_NAME and ("arms" in record or "gates" in record))
        or ("arm" in record and any(k in record for k in ("delta_kld", "vmstat", "needle_256k_q4_0", "env")))
    ):
        return KIND_TRACK1

    raise ValueError("Unable to auto-detect record kind; specify --kind explicitly.")


def validate_record(record: Dict[str, Any], kind: Optional[str] = None) -> str:
    """Validate minimal structural invariants for the record and return its kind."""
    if not isinstance(record, dict):
        raise ValueError("Record must be a JSON object.")
    resolved = kind or detect_record_kind(record)
    if resolved not in VALID_KINDS:
        raise ValueError(f"Unsupported record kind '{resolved}'; expected one of {VALID_KINDS}.")

    if resolved == KIND_TRACK1:
        has_suite = isinstance(record.get("arms"), list)
        has_eval = isinstance(record.get("gates"), dict) and isinstance(record.get("metrics"), dict)
        has_raw = "arm" in record and any(k in record for k in ("delta_kld", "vmstat", "env", "needle_256k_q4_0"))
        if not (has_suite or has_eval or has_raw):
            raise ValueError("Invalid track1_ab record: missing arms, gates/metrics, or raw arm fields.")
    elif resolved == KIND_ROCPD:
        if not isinstance(record.get("metrics"), dict):
            raise ValueError("Invalid rocpd record: missing 'metrics' object.")
        if "zero_read_trap" not in record and "warnings" not in record:
            raise ValueError("Invalid rocpd record: missing 'zero_read_trap' or 'warnings'.")
    elif resolved == KIND_M9:
        if not isinstance(record.get("metrics"), dict) or not isinstance(record.get("gates"), dict):
            raise ValueError("Invalid m9_lora record: missing 'metrics' or 'gates'.")
        if "verdict" not in record:
            raise ValueError("Invalid m9_lora record: missing 'verdict'.")
    elif resolved == KIND_NEEDLE:
        ver = record.get("verification")
        if not isinstance(ver, dict) or "passed" not in ver or "total" not in ver:
            raise ValueError("Invalid needle_512k record: missing 'verification.{passed,total}'.")

    return resolved


def _rocpd_incomplete(record: Dict[str, Any]) -> bool:
    if record.get("status") == "UNMEASURED":
        return True
    if "trace" not in record:
        return False  # legacy summary
    metrics = _as_dict(record.get("metrics"))
    return record.get("status") != "MEASURED" or any(_safe_float(metrics.get(k)) is None for k in _ROCPD_REQUIRED_METRICS)


def _is_rocpd_zero_read(record: Dict[str, Any]) -> bool:
    """Detect RDNA 3 AUTO zero-read trap flag or profile_standard/STABLE_STD warning."""
    if bool(record.get("zero_read_trap", False)):
        return True
    warnings = record.get("warnings")
    return isinstance(warnings, list) and any(_ROCPD_ZERO_READ_RE.search(str(w)) for w in warnings)


def _extract_entry_summary(kind: str, record: Dict[str, Any]) -> Dict[str, Any]:
    """Build a compact summary dict for ledger storage and Markdown rendering."""
    if kind == KIND_TRACK1:
        if isinstance(record.get("arms"), list):
            arms = record["arms"]
            return {
                "verdict": record.get("verdict", "UNKNOWN"),
                "arms": len(arms),
                "max_dkld": max(
                    (dk for a in arms if isinstance(a, dict) and (dk := _safe_float(a.get("dkld"))) is not None),
                    default=None,
                ),
            }
        m = _as_dict(record.get("metrics"))
        return {
            "arm": record.get("arm", "unknown"),
            "verdict": record.get("verdict", "RAW"),
            "dkld": m.get("delta_kld", record.get("delta_kld")),
            "tok_s": m.get("tok_s", record.get("tok_per_s")),
            "tok_j": m.get("tok_j"),
            "needle": m.get("needle"),
        }

    if kind == KIND_ROCPD:
        m = _as_dict(record.get("metrics"))
        zero_read = _is_rocpd_zero_read(record)
        return {
            "verdict": ("BLOCKED" if zero_read else "UNMEASURED" if _rocpd_incomplete(record) else "OK"),
            "l2_hit_pct": m.get("L2_hit_rate_pct"),
            "bw_gbs": m.get("effective_bw_gbs"),
            "zero_read_trap": bool(zero_read),
        }

    if kind == KIND_M9:
        m = _as_dict(record.get("metrics"))
        return {
            "adapter": record.get("adapter", "unknown"),
            "verdict": record.get("verdict", "UNKNOWN"),
            "tok_s": m.get("throughput_tok_s"),
            "leakage_1k": m.get("leakage_per_1k_ja_chars"),
            "json_pct": m.get("json_parse_rate_pct"),
            "think_loops": m.get("think_loop_incidents"),
        }

    if kind == KIND_NEEDLE:
        v = _as_dict(record.get("verification"))
        return {
            "verdict": v.get("status", "UNKNOWN"),
            "ctx": record.get("ctx_tokens_target"),
            "passed": v.get("passed"),
            "total": v.get("total"),
            "smoke": bool(record.get("smoke", False)),
        }

    return {}


def _default_run_id(kind: str, record: Dict[str, Any]) -> str:
    if record.get("run_id"):
        return str(record["run_id"])
    if kind == KIND_TRACK1 and record.get("arm"):
        return str(record["arm"])
    if kind == KIND_M9 and record.get("adapter"):
        return str(record["adapter"])
    if kind == KIND_NEEDLE and record.get("seed") is not None:
        return f"needle_seed{record['seed']}"
    return "default"


def _lock_ledger(fh, *, exclusive: bool) -> None:
    if os.name == "nt":
        # Lock a single byte on Windows; close releases it. The POSIX path
        # can use shared readers and an exclusive writer on the entire file.
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK if exclusive else msvcrt.LK_RLCK, 1)
    else:
        fcntl.flock(fh, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)


def _ledger_rows(fh, path: Path) -> Iterator[Dict[str, Any]]:
    for lineno, line in enumerate(fh, start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSONL at {path}:{lineno}: {exc}") from exc
        if not isinstance(item, dict):
            raise ValueError(f"Expected JSON object at {path}:{lineno}.")
        yield item


def read_ledger(ledger_path: str | Path, *, run_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Read a consistent ledger snapshot; discard unrelated runs as they stream."""
    path = Path(ledger_path)
    try:
        fh = path.open("r", encoding="utf-8")
    except FileNotFoundError:
        return []
    with fh:
        _lock_ledger(fh, exclusive=False)
        return [row for row in _ledger_rows(fh, path) if run_id is None or row.get("run_id") == run_id]


def ingest_records(
    ledger_path: str | Path,
    records: Iterable[Dict[str, Any]],
    *,
    kind: Optional[str] = None,
    run_id: Optional[str] = None,
    timestamp_utc: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Prevalidate a batch, scan once, serialize concurrent writers, fsync once.

    Keep only digest/run-id metadata from the historical ledger. Holding the
    same file lock across lookup and append prevents concurrent duplicate rows.
    Input validation errors cannot leave a partly validated batch appended.
    """
    prepared = []
    for record in records:
        resolved_kind = validate_record(record, kind=kind)
        digest = compute_record_sha256(resolved_kind, record)
        entry = {
            "schema": SCHEMA_NAME, "schema_version": SCHEMA_VERSION,
            "timestamp_utc": timestamp_utc or _utc_now_iso(),
            "run_id": run_id or _default_run_id(resolved_kind, record),
            "kind": resolved_kind, "sha256": digest,
            "summary": _extract_entry_summary(resolved_kind, record), "record": record,
        }
        # Retain only publication metadata and serialized bytes; no second
        # reference to all parsed records is needed while scanning history.
        line = _canonical_json(entry) + "\n"
        prepared.append((digest, resolved_kind, entry["run_id"], line))
    if not prepared:
        return []
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    reports = []
    with path.open("a+", encoding="utf-8", newline="") as fh:
        _lock_ledger(fh, exclusive=True)
        # Binary end-byte check on the same descriptor works for UTF-8 and
        # never reopens the path between validation and the append.
        size = os.fstat(fh.fileno()).st_size
        needs_leading_nl = False
        if size:
            os.lseek(fh.fileno(), size - 1, os.SEEK_SET)
            needs_leading_nl = os.read(fh.fileno(), 1) != b"\n"
        fh.seek(0)
        existing = {}
        count = 0
        for row in _ledger_rows(fh, path):
            count += 1
            digest = row.get("sha256")
            if isinstance(digest, str):
                existing.setdefault(digest, row.get("run_id"))
        fh.seek(0, os.SEEK_END)
        pending = []
        for digest, resolved_kind, entry_run_id, line in prepared:
            duplicate = digest in existing
            if not duplicate:
                existing[digest] = entry_run_id
                pending.append(line)
                count += 1
            reports.append({
                "schema": SCHEMA_NAME, "schema_version": SCHEMA_VERSION, "action": "ingest",
                "appended": not duplicate, "duplicate": duplicate, "kind": resolved_kind,
                "run_id": existing[digest], "sha256": digest, "ledger_entries": count,
            })
        if pending:
            if needs_leading_nl:
                fh.write("\n")
            fh.writelines(pending)
            fh.flush()
            os.fsync(fh.fileno())
    return reports


def ingest_record(
    ledger_path: str | Path,
    record: Dict[str, Any],
    *,
    kind: Optional[str] = None,
    run_id: Optional[str] = None,
    timestamp_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Backward-compatible single-record entry point."""
    return ingest_records(ledger_path, [record], kind=kind, run_id=run_id,
                          timestamp_utc=timestamp_utc)[0]


def _audit_track1_record(
    record: Dict[str, Any],
    *,
    max_delta_kld: float,
    reject_reasons: List[str],
    block_reasons: List[str],
    dead_end_reasons: List[str],
    gate_flags: Dict[str, bool],
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float], Optional[float], Optional[float]]:
    """Audit a Track 1 record (raw, evaluated single-arm, or evaluated suite)."""
    cand_tok_s = cand_power_w = cand_tok_j = base_tok_s = base_power_w = base_tok_j = None

    # Case A: Evaluated suite from track1_ab_evaluator.py
    if isinstance(record.get("arms"), list):
        arms = record["arms"]
        if not arms:
            gate_flags["kld_ok"] = False
            block_reasons.append("track1_empty_arms")
        for arm in arms:
            if not isinstance(arm, dict):
                continue
            arm_name = str(arm.get("arm", "unknown"))
            arm_verdict = str(arm.get("verdict", "")).upper()
            dkld = _safe_float(arm.get("dkld"))
            if dkld is None:
                gate_flags["kld_ok"] = False
                block_reasons.append(f"{arm_name}:missing_dkld")
            elif dkld > max_delta_kld:
                gate_flags["kld_ok"] = False
                reject_reasons.append(f"{arm_name}:dkld={dkld:.5f}>{max_delta_kld}")

            needle_str = arm.get("needle")
            if needle_str is not None and str(needle_str) != "3/3":
                gate_flags["needle_ok"] = False
                (block_reasons if str(needle_str).lower() == "n/a" else reject_reasons).append(
                    f"{arm_name}:needle_na" if str(needle_str).lower() == "n/a" else f"{arm_name}:needle={needle_str}"
                )

            if arm_verdict == "REJECT":
                reject_reasons.append(f"{arm_name}:track1_reject")
            elif arm_verdict == "BLOCKED":
                block_reasons.append(f"{arm_name}:track1_blocked")
            elif arm_verdict == "DEAD_END":
                dead_end_reasons.append(f"{arm_name}:track1_dead_end")

            low_name = arm_name.lower()
            ts, tj = _safe_float(arm.get("tok_s")), _safe_float(arm.get("tok_j"))
            if "arm0" in low_name or "baseline" in low_name:
                base_tok_s, base_tok_j = ts, tj
            elif ts is not None and (cand_tok_s is None or ts > cand_tok_s):
                cand_tok_s, cand_tok_j = ts, tj

        suite_verdict = str(record.get("verdict", "")).upper()
        for v_name, bucket, tag in (
            ("REJECT", reject_reasons, "track1_suite_reject"),
            ("BLOCKED", block_reasons, "track1_suite_blocked"),
            ("DEAD_END", dead_end_reasons, "track1_suite_dead_end"),
        ):
            if suite_verdict == v_name and not bucket:
                bucket.append(tag)
        return cand_tok_s, cand_power_w, cand_tok_j, base_tok_s, base_power_w, base_tok_j

    # Case B: Evaluated single-arm output from track1_ab_evaluator.py
    if isinstance(record.get("gates"), dict) and isinstance(record.get("metrics"), dict):
        gates, metrics = record["gates"], record["metrics"]
        dkld = _safe_float(metrics.get("delta_kld"))
        if dkld is None:
            gate_flags["kld_ok"] = False
            block_reasons.append("missing_delta_kld")
        elif dkld > max_delta_kld:
            gate_flags["kld_ok"] = False
            reject_reasons.append(f"delta_kld={dkld:.5f}>{max_delta_kld}")

        for g_key, flag_key, reason in (
            ("hard_locks_ok", "hard_locks_ok", "hard_locks_failed"),
            ("zero_ssd_ok", "zero_ssd_ok", "zero_ssd_failed"),
            ("needle_256k_q4_0_ok", "needle_ok", "track1_needle_failed"),
        ):
            if gates.get(g_key) is False:
                gate_flags[flag_key] = False
                reject_reasons.append(reason)

        verdict = str(record.get("verdict", "")).upper()
        for v_name, bucket, default_tag in (
            ("REJECT", reject_reasons, "track1_reject"),
            ("BLOCKED", block_reasons, "track1_blocked"),
            ("DEAD_END", dead_end_reasons, "track1_dead_end"),
        ):
            if verdict == v_name and not bucket:
                bucket.extend(str(r) for r in (record.get("reasons") or [default_tag]))

        return (
            _safe_float(metrics.get("tok_s")),
            _safe_float(metrics.get("avg_w")),
            _safe_float(metrics.get("tok_j")),
            base_tok_s, base_power_w, base_tok_j,
        )

    # Case C: Raw Track 1 arm record
    env, vmstat, ref = _as_dict(record.get("env")), _as_dict(record.get("vmstat")), _as_dict(record.get("reference"))
    for env_key, reason in (("STRATA_HC_Q8", "STRATA_HC_Q8_not_0"), ("STRATA_KV_FP8", "STRATA_KV_FP8_not_0")):
        if not _as_int_zero(env.get(env_key)):
            gate_flags["hard_locks_ok"] = False
            reject_reasons.append(reason)
    if not _is_env_unset(env, "STRATA_DRIVE_TEMP"):
        gate_flags["hard_locks_ok"] = False
        gate_flags["zero_ssd_ok"] = False
        reject_reasons.append("STRATA_DRIVE_TEMP_must_be_unset")

    for short_name, delta_name in _VMSTAT_ZERO_SSD_KEYS:
        val = vmstat.get(delta_name, vmstat.get(short_name, record.get(delta_name, record.get(short_name))))
        if val is None:
            gate_flags["zero_ssd_ok"] = False
            block_reasons.append(f"missing_{delta_name}")
        elif not _as_int_zero(val):
            gate_flags["zero_ssd_ok"] = False
            reject_reasons.append(f"zero_ssd_violation:{short_name}={val}")

    dkld = _safe_float(record.get("delta_kld"))
    if dkld is None:
        c_kld, r_kld = _safe_float(record.get("candidate_kld")), _safe_float(record.get("reference_kld"))
        if c_kld is not None and r_kld is not None and math.isfinite(c_kld - r_kld):
            dkld = c_kld - r_kld
    if dkld is None:
        gate_flags["kld_ok"] = False
        block_reasons.append("missing_delta_kld")
    elif dkld > max_delta_kld:
        gate_flags["kld_ok"] = False
        reject_reasons.append(f"delta_kld={dkld:.5f}>{max_delta_kld}")

    needle = record.get("needle_256k_q4_0")
    if isinstance(needle, dict):
        raw_pass, raw_tot = needle.get("passed"), needle.get("total")
        n_pass, n_tot = _safe_int(raw_pass), _safe_int(raw_tot)
        if raw_pass is None or raw_tot is None:
            gate_flags["needle_ok"] = False
            block_reasons.append("incomplete_track1_needle")
        elif n_pass is None or n_tot is None:
            gate_flags["needle_ok"] = False
            reject_reasons.append(f"invalid_track1_needle:{raw_pass}/{raw_tot}")
        elif n_tot < 3 or n_pass < 3 or n_pass != n_tot:
            gate_flags["needle_ok"] = False
            reject_reasons.append(f"track1_needle={n_pass}/{n_tot}")

    return (
        _safe_float(record.get("tok_per_s")),
        _safe_float(record.get("avg_power_w")),
        cand_tok_j,
        _safe_float(ref.get("tok_per_s", record.get("baseline_tok_per_s"))),
        _safe_float(ref.get("avg_power_w", record.get("baseline_avg_power_w"))),
        base_tok_j,
    )


def audit_bundle(
    items: Sequence[Tuple[str, Dict[str, Any]]],
    *,
    run_id: str = "bundle",
    max_delta_kld: float = MAX_DELTA_KLD,
    m9_min_tok_s: float = M9_MIN_TOK_S,
    jpy_per_kwh: float = ELECTRICITY_JPY_PER_KWH,
    baseline_tok_s: Optional[float] = None,
    baseline_power_w: Optional[float] = None,
    profiling_claim: bool = True,
) -> Dict[str, Any]:
    """Cross-audit a bundle of (kind, record) tuples against v1.4.0 hard gates."""
    if not (math.isfinite(max_delta_kld) and math.isfinite(m9_min_tok_s)):
        raise ValueError("max_delta_kld and m9_min_tok_s must be finite")

    gate_flags: Dict[str, bool] = {
        "kld_ok": True, "hard_locks_ok": True, "zero_ssd_ok": True,
        "m9_ok": True, "needle_ok": True, "rocpd_ok": True,
    }
    if not items:
        return {
            "schema": SCHEMA_NAME, "schema_version": SCHEMA_VERSION, "run_id": run_id,
            "verdict": "BLOCKED", "reasons": ["empty_bundle"],
            "gates": {k: False for k in gate_flags}, "kinds": [],
            "power": compare_power_efficiency(None, None, baseline_tok_s, baseline_power_w, jpy_per_kwh=jpy_per_kwh),
        }

    reject_reasons: List[str] = []
    block_reasons: List[str] = []
    dead_end_reasons: List[str] = []
    kinds_seen: List[str] = []
    cand_tok_s = cand_power_w = cand_tok_j = inferred_base_tok_j = None
    inferred_base_tok_s = _safe_float(baseline_tok_s)
    inferred_base_power_w = _safe_float(baseline_power_w)

    for raw_kind, record in items:
        kind = validate_record(record, kind=raw_kind)
        if kind not in kinds_seen:
            kinds_seen.append(kind)

        if kind == KIND_TRACK1:
            cts, cpw, ctj, bts, bpw, btj = _audit_track1_record(
                record, max_delta_kld=max_delta_kld, reject_reasons=reject_reasons,
                block_reasons=block_reasons, dead_end_reasons=dead_end_reasons, gate_flags=gate_flags,
            )
            if cts is not None:
                cand_tok_s = cts
            if cpw is not None:
                cand_power_w = cpw
            if ctj is not None:
                cand_tok_j = ctj
            if inferred_base_tok_s is None and bts is not None:
                inferred_base_tok_s = bts
            if inferred_base_power_w is None and bpw is not None:
                inferred_base_power_w = bpw
            if inferred_base_tok_j is None and btj is not None:
                inferred_base_tok_j = btj

        elif kind == KIND_M9:
            metrics, gates = _as_dict(record.get("metrics")), _as_dict(record.get("gates"))
            tok_s = _safe_float(metrics.get("throughput_tok_s"))
            no_stack = gates.get("no_stacking_ok")
            adapters = record.get("adapters")
            if isinstance(adapters, list):
                if len({_normalize_adapter_name(str(a)) for a in adapters if str(a).strip()}) > 1:
                    no_stack = False

            if tok_s is None:
                gate_flags["m9_ok"] = False
                block_reasons.append("m9_missing_tok_s")
            elif tok_s < m9_min_tok_s or gates.get("tok_s_ge_100") is False:
                gate_flags["m9_ok"] = False
                reject_reasons.append(f"m9_tok_s={tok_s:.2f}<{m9_min_tok_s:g}")

            if no_stack is not True:
                gate_flags["m9_ok"] = False
                reject_reasons.append("m9_no_stacking_violation")

            if str(record.get("verdict", "")).upper() != "KEEP_ENABLED":
                gate_flags["m9_ok"] = False
                fr = record.get("fail_reasons") or ["m9_fallback"]
                reject_reasons.append(f"m9:{fr[0]}")

            if cand_tok_s is None and tok_s is not None:
                cand_tok_s = tok_s

        elif kind == KIND_NEEDLE:
            ver = _as_dict(record.get("verification"))
            raw_passed, raw_total = ver.get("passed"), ver.get("total")
            passed, total = _safe_int(raw_passed), _safe_int(raw_total)
            status = str(ver.get("status", ""))
            if raw_passed is None or raw_total is None:
                gate_flags["needle_ok"] = False
                block_reasons.append("needle_incomplete")
            elif passed is None or total is None:
                gate_flags["needle_ok"] = False
                reject_reasons.append(f"needle_invalid:{raw_passed}/{raw_total}")
            elif passed != 3 or total != 3 or status != "3/3 PASS":
                gate_flags["needle_ok"] = False
                reject_reasons.append(f"needle_failed:{status or f'{passed}/{total}'}")

        elif kind == KIND_ROCPD:
            if _is_rocpd_zero_read(record):
                gate_flags["rocpd_ok"] = False
                if profiling_claim:
                    block_reasons.append("rocpd_zero_read_trap_STABLE_STD_required")
            elif _rocpd_incomplete(record):
                gate_flags["rocpd_ok"] = False
                if profiling_claim:
                    block_reasons.append("rocpd_incomplete_trace")

    reject_reasons = list(dict.fromkeys(reject_reasons))
    block_reasons = list(dict.fromkeys(block_reasons))
    dead_end_reasons = list(dict.fromkeys(dead_end_reasons))

    # Verdict precedence: REJECT > BLOCKED > DEAD_END > ACCEPT
    if reject_reasons:
        verdict, reasons = "REJECT", reject_reasons + block_reasons
    elif block_reasons:
        verdict, reasons = "BLOCKED", block_reasons
    elif dead_end_reasons:
        verdict, reasons = "DEAD_END", dead_end_reasons
    else:
        verdict, reasons = "ACCEPT", ["all_cross_gates_passed"]

    return {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "verdict": verdict,
        "reasons": reasons[:6],
        "gates": gate_flags,
        "kinds": kinds_seen,
        "records_audited": len(items),
        "power": compare_power_efficiency(
            cand_tok_s, cand_power_w, inferred_base_tok_s, inferred_base_power_w,
            cand_tok_j=cand_tok_j, base_tok_j=inferred_base_tok_j, jpy_per_kwh=jpy_per_kwh,
        ),
    }


def format_compact_json(payload: Dict[str, Any], max_chars: int = MAX_COMPACT_JSON_CHARS) -> str:
    """Serialize payload as compact JSON strictly <= max_chars (default 1600)."""
    encoded = _dump_compact_ascii(payload)
    if len(encoded) <= max_chars:
        return encoded

    trimmed = dict(payload)
    if isinstance(trimmed.get("reasons"), list):
        trimmed["reasons"] = [str(r)[:48] for r in trimmed["reasons"][:3]]
    encoded = _dump_compact_ascii(trimmed)
    if len(encoded) <= max_chars:
        return encoded

    if isinstance(trimmed.get("power"), dict):
        p = trimmed["power"]
        trimmed["power"] = {k: p.get(k) for k in ("tok_j", "jpy_1m", "tok_j_delta_pct")}
    encoded = _dump_compact_ascii(trimmed)
    if len(encoded) <= max_chars:
        return encoded

    minimal = {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "run_id": str(trimmed.get("run_id", "bundle"))[:32],
        "verdict": trimmed.get("verdict", "BLOCKED"),
        "reasons": [str(r)[:40] for r in (trimmed.get("reasons") or [])[:2]],
    }
    encoded = _dump_compact_ascii(minimal)
    if len(encoded) <= max_chars:
        return encoded

    encoded = _dump_compact_ascii({"verdict": trimmed.get("verdict", "BLOCKED")})
    if len(encoded) <= max_chars:
        return encoded
    raise ValueError(f"Cannot serialize valid compact JSON within max_chars={max_chars} (minimum {len(encoded)} chars)")


def _format_summary_cell(kind: str, summary: Dict[str, Any]) -> str:
    if kind == KIND_TRACK1:
        parts = []
        if summary.get("arms") is not None:
            parts.append(f"arms={summary['arms']}")
        if summary.get("max_dkld") is not None:
            parts.append(f"max_dkld={summary['max_dkld']}")
        elif summary.get("dkld") is not None:
            parts.append(f"dkld={summary['dkld']}")
        if summary.get("tok_s") is not None:
            parts.append(f"tok/s={summary['tok_s']}")
        if summary.get("tok_j") is not None:
            parts.append(f"tok/J={summary['tok_j']}")
        return ", ".join(parts) or "-"
    if kind == KIND_ROCPD:
        return f"L2={summary.get('l2_hit_pct')}%, BW={summary.get('bw_gbs')} GB/s, zero_read={summary.get('zero_read_trap')}"
    if kind == KIND_M9:
        return (
            f"adapter={summary.get('adapter')}, tok/s={summary.get('tok_s')}, "
            f"leak={summary.get('leakage_1k')}/1k, json={summary.get('json_pct')}%"
        )
    if kind == KIND_NEEDLE:
        return f"ctx={summary.get('ctx')}, score={summary.get('passed')}/{summary.get('total')}"
    return "-"


def render_markdown_ledger(
    entries: Sequence[Dict[str, Any]],
    *,
    audit_result: Optional[Dict[str, Any]] = None,
) -> str:
    """Render ledger entries as a clean Markdown table."""
    def _esc(val: Any) -> str:
        return str(val).replace("\r", " ").replace("\n", " ").replace("|", "\\|")

    lines = [
        f"# Benchmark Record Ledger ({SCHEMA_NAME} v{SCHEMA_VERSION})",
        "",
        "| Timestamp (UTC) | Run ID | Kind | Verdict | Key Metrics | SHA-256 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for e in entries:
        summary = _as_dict(e.get("summary"))
        kind_raw = str(e.get("kind", "-"))
        lines.append(
            f"| {_esc(e.get('timestamp_utc', '-'))} | {_esc(e.get('run_id', '-'))} | {_esc(kind_raw)} | "
            f"{_esc(summary.get('verdict', '-'))} | {_esc(_format_summary_cell(kind_raw, summary))} | "
            f"`{_esc(str(e.get('sha256', ''))[:12])}` |"
        )
    if not entries:
        lines.append("| - | - | - | - | *(empty ledger)* | - |")

    if audit_result is not None:
        p = _as_dict(audit_result.get("power"))
        lines.extend([
            "",
            f"**Cross-Gate Audit (`{audit_result.get('run_id', 'bundle')}`)**: "
            f"`{audit_result.get('verdict')}` "
            f"(tok/J: `{p.get('tok_j')}`, JPY/1M tok @ {p.get('jpy_kwh')} JPY/kWh: `{p.get('jpy_1m')}`, "
            f"vs baseline tok/J: `{p.get('tok_j_delta_pct')}%`)",
        ])
    return "\n".join(lines) + "\n"


def _build_smoke_records() -> List[Tuple[str, Dict[str, Any]]]:
    """Build synthetic v1.4.0 records covering all 4 producers for --smoke / --dry-run."""
    return [
        (KIND_TRACK1, {
            "arm": "arm1_smoke_dpp",
            "reference": {"mode": "exact", "all_off": True, "tok_per_s": 50.0, "avg_power_w": 200.0},
            "env": {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0"},
            "vmstat": {"pswpin_delta": 0, "pswpout_delta": 0, "pgmajfault_delta": 0},
            "delta_kld": 0.0035, "tok_per_s": 56.0, "avg_power_w": 200.0,
            "needle_256k_q4_0": {"context_len": 262144, "kv_type": "q4_0", "passed": 3, "total": 3},
        }),
        (KIND_ROCPD, {
            "schema_version": SCHEMA_VERSION, "overhead_tier": "tier1_on_demand_diagnostic",
            "target_gpu": "RX 7800 XT", "bw_ceiling_gbs": 624.0,
            "metrics": {
                "L2_hit_rate_pct": 78.5, "effective_bw_gbs": 412.0, "bw_util_pct": 66.03,
                "total_hip_launches_per_tok": 42.0, "host_dispatch_gap_pct": 3.1, "hip_sync_stall_ms": 0.25,
            },
            "top3_kernels": [{"name": "flash_attn_rdna3_dpp", "dur_ms": 4.2, "calls": 32, "share_pct": 52.0}],
            "zero_read_trap": False, "warnings": [],
        }),
        (KIND_M9, {
            "spec": "m9_ja_lora_6axis_v1", "schema_version": SCHEMA_VERSION, "adapter": "LPFchan_ja_v1",
            "axes": 6, "prompts_evaluated": 12,
            "metrics": {
                "leakage_per_1k_ja_chars": 0.0, "json_parse_rate_pct": 100.0,
                "think_loop_incidents": 0, "throughput_tok_s": 112.4,
            },
            "gates": {"tok_s_ge_100": True, "no_stacking_ok": True},
            "verdict": "KEEP_ENABLED", "fail_reasons": [],
        }),
        (KIND_NEEDLE, {
            "ctx_tokens_target": 524288, "estimated_tokens": 524288, "seed": 42, "smoke": True,
            "prompt_chars": 12000, "prompt_sha256": "0" * 64,
            "needle_depths": {"jp_proper_noun": 0.15, "en_numeric_passcode": 0.5, "code_identifier": 0.85},
            "needles": {
                "jp_proper_noun": "蒼穹観測所・霧島第七棟",
                "en_numeric_passcode": "STRATA-1234-5678",
                "code_identifier": "mix_yarn_cold_kv_gate_4242",
            },
            "verification": {
                "status": "3/3 PASS", "passed": 3, "total": 3,
                "matched": {"jp_proper_noun": True, "en_numeric_passcode": True, "code_identifier": True},
            },
        }),
    ]


def run_smoke_self_check() -> Dict[str, Any]:
    """Run end-to-end hardware-free self-check across ingest, dedup, audit, and render-md."""
    records = _build_smoke_records()
    with tempfile.TemporaryDirectory() as tmpdir:
        ledger_path = Path(tmpdir) / "smoke_ledger.jsonl"
        for expected_kind, rec in records:
            detected = detect_record_kind(rec)
            if detected != expected_kind:
                raise RuntimeError(f"Auto-detect mismatch: expected {expected_kind}, got {detected}")
            r1 = ingest_record(ledger_path, rec, run_id="smoke_run", timestamp_utc="2026-12-10T00:00:00Z")
            r2 = ingest_record(ledger_path, rec, run_id="smoke_run", timestamp_utc="2026-12-10T00:00:00Z")
            if not r1["appended"] or r2["appended"] or not r2["duplicate"]:
                raise RuntimeError("SHA-256 deduplication self-check failed.")

        entries = read_ledger(ledger_path)
        if len(entries) != 4:
            raise RuntimeError(f"Expected 4 ledger entries, got {len(entries)}")

        audit_res = audit_bundle([(e["kind"], e["record"]) for e in entries], run_id="smoke_run")
        if audit_res["verdict"] != "ACCEPT":
            raise RuntimeError(f"Smoke audit expected ACCEPT, got {audit_res['verdict']}: {audit_res['reasons']}")

        md = render_markdown_ledger(entries, audit_result=audit_res)
        if "| Timestamp (UTC) |" not in md or "smoke_run" not in md:
            raise RuntimeError("Markdown rendering self-check failed.")

        compact = format_compact_json(audit_res)
        if len(compact) > MAX_COMPACT_JSON_CHARS:
            raise RuntimeError(f"Compact JSON exceeded {MAX_COMPACT_JSON_CHARS} chars: {len(compact)}")
    return audit_res


def _load_json_file(path_str: str) -> Dict[str, Any]:
    data = json.load(sys.stdin) if path_str == "-" else json.loads(Path(path_str).read_text(encoding="utf-8", errors="replace"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path_str}")
    return data


def _load_ledger_entries(ledger_path: str, run_id: Optional[str]) -> List[Dict[str, Any]]:
    return read_ledger(ledger_path, run_id=run_id or None)


def _entries_to_bundle(entries: Sequence[Dict[str, Any]]) -> List[Tuple[str, Dict[str, Any]]]:
    bundle: List[Tuple[str, Dict[str, Any]]] = []
    for e in entries:
        if "kind" not in e or not isinstance(e.get("record"), dict):
            raise ValueError("Malformed ledger entry: missing 'kind' or 'record' object.")
        bundle.append((str(e["kind"]), e["record"]))
    return bundle


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark Record Schema v1.4.0 Unified Ledger & Cross-Gate Auditor.")
    parser.add_argument("--smoke", action="store_true", help="Run built-in hardware-free self-check and emit compact JSON summary.")
    parser.add_argument("--dry-run", action="store_true", help="Alias for --smoke self-check mode.")
    sub = parser.add_subparsers(dest="command")

    p_ing = sub.add_parser("ingest", help="Validate and append a JSON record into a JSONL ledger.")
    p_ing.add_argument("--ledger", required=True, help="Path to JSONL ledger file.")
    p_ing.add_argument("--input", "-i", required=True, action="append", help="Path to JSON record (repeat for a batch; '-' for stdin once).")
    p_ing.add_argument("--kind", choices=list(VALID_KINDS), default=None, help="Explicit record kind.")
    p_ing.add_argument("--run-id", default=None, help="Run identifier for grouping bundles.")
    p_ing.add_argument("--timestamp", default=None, help="Optional UTC ISO-8601 timestamp override.")

    p_aud = sub.add_parser("audit", help="Cross-audit a run bundle from ledger and/or JSON files.")
    p_aud.add_argument("--ledger", default=None, help="Optional JSONL ledger path.")
    p_aud.add_argument("--run-id", default=None, help="Filter ledger entries by run_id.")
    p_aud.add_argument("--input", "-i", nargs="*", default=[], help="Additional JSON record file paths.")
    p_aud.add_argument("--kind", choices=list(VALID_KINDS), default=None, help="Explicit kind for --input files.")
    p_aud.add_argument("--max-delta-kld", type=float, default=MAX_DELTA_KLD)
    p_aud.add_argument("--m9-min-tok-s", type=float, default=M9_MIN_TOK_S)
    p_aud.add_argument("--jpy-per-kwh", type=float, default=ELECTRICITY_JPY_PER_KWH)
    p_aud.add_argument("--baseline-tok-s", type=float, default=None)
    p_aud.add_argument("--baseline-power-w", type=float, default=None)
    p_aud.add_argument("--no-profiling-claim", action="store_true",
                       help="Do not treat rocpd zero-read trap as BLOCKED when no profiling claim depends on it.")
    p_aud.add_argument("--fail-on-reject", action="store_true", default=False,
                       help="Exit non-zero when the audit verdict is not ACCEPT (e.g., REJECT/BLOCKED/DEAD_END).")
    p_aud.add_argument("--output", "-o", default=None, help="Optional output file path.")

    p_md = sub.add_parser("render-md", help="Render a JSONL ledger as a Markdown table.")
    p_md.add_argument("--ledger", required=True, help="Path to JSONL ledger file.")
    p_md.add_argument("--run-id", default=None, help="Optional run_id filter.")
    p_md.add_argument("--with-audit", action="store_true", help="Include cross-gate audit footer.")
    p_md.add_argument("--output", "-o", default=None, help="Optional output file path.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.smoke or args.dry_run:
        print(format_compact_json(run_smoke_self_check()))
        return 0

    if args.command == "ingest":
        if args.input.count("-") > 1:
            parser.error("stdin can be read only once")
        results = ingest_records(
            args.ledger, (_load_json_file(p) for p in args.input),
            kind=args.kind, run_id=args.run_id, timestamp_utc=args.timestamp,
        )
        if len(results) == 1:
            print(format_compact_json(results[0]))
        else:
            print(_canonical_json({"records": results, "appended": sum(r["appended"] for r in results)}))
        return 0

    if args.command == "audit":
        bundle = _entries_to_bundle(_load_ledger_entries(args.ledger, args.run_id)) if args.ledger else []
        for inp in args.input:
            rec = _load_json_file(inp)
            bundle.append((validate_record(rec, kind=args.kind), rec))
        res = audit_bundle(
            bundle, run_id=args.run_id or "bundle", max_delta_kld=args.max_delta_kld,
            m9_min_tok_s=args.m9_min_tok_s, jpy_per_kwh=args.jpy_per_kwh,
            baseline_tok_s=args.baseline_tok_s, baseline_power_w=args.baseline_power_w,
            profiling_claim=not args.no_profiling_claim,
        )
        compact = format_compact_json(res)
        if args.output:
            _atomic_write_text(Path(args.output), compact + "\n")
        else:
            print(compact)
        return 1 if (args.fail_on_reject and res.get("verdict") != "ACCEPT") else 0

    if args.command == "render-md":
        entries = _load_ledger_entries(args.ledger, args.run_id)
        audit_res = audit_bundle(_entries_to_bundle(entries), run_id=args.run_id or "ledger") if (args.with_audit and entries) else None
        md = render_markdown_ledger(entries, audit_result=audit_res)
        if args.output:
            _atomic_write_text(Path(args.output), md)
        else:
            print(md, end="")
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
