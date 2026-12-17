#!/usr/bin/env python3
"""Track 1 single-shot cumulative delta-KLD & Zero-Code A/B evaluator.

Evaluates Track 1 A/B benchmark runs against BENCHMARK_RECORD_SCHEMA v1.4.0
and emits compact JSON (<= 400 tokens / <= 1600 chars) with verdict in:
["ACCEPT", "REJECT", "DEAD_END", "BLOCKED"].
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

SCHEMA_NAME = "BENCHMARK_RECORD_SCHEMA"
SCHEMA_VERSION = "1.4.0"
MAX_DELTA_KLD = 0.01
ELECTRICITY_JPY_PER_KWH = 31.0
MAX_COMPACT_JSON_CHARS = 1600
VALID_VERDICTS = ("ACCEPT", "REJECT", "DEAD_END", "BLOCKED")
REQUIRED_NEEDLE_CONTEXT = 262144
REQUIRED_NEEDLE_KV = "q4_0"
REQUIRED_NEEDLE_PASS = 3
REQUIRED_NEEDLE_TOTAL = 3


def _safe_finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def _safe_int_value(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if math.isfinite(value) and value.is_integer() else None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            return int(s)
        except ValueError:
            return None
    return None


def compute_efficiency(
    tok_per_s: float | None,
    avg_power_w: float | None,
    jpy_per_kwh: float = ELECTRICITY_JPY_PER_KWH,
) -> dict[str, float | None]:
    """Compute tok/J and JPY per 1M tokens at the configured electricity rate."""
    tok_f = _safe_finite_float(tok_per_s)
    pwr_f = _safe_finite_float(avg_power_w)
    jpy_f = _safe_finite_float(jpy_per_kwh)
    if tok_f is None or pwr_f is None or jpy_f is None:
        return {"tok_j": None, "jpy_per_1m_tok": None}
    if tok_f <= 0.0 or pwr_f <= 0.0 or jpy_f <= 0.0:
        return {"tok_j": None, "jpy_per_1m_tok": None}

    tok_j = tok_f / pwr_f
    # 1 kWh = 3.6e6 J -> cost per 1M tokens = (1e6 / tok_j) / 3.6e6 * jpy_per_kwh
    jpy_per_1m_tok = (jpy_f / 3.6) / tok_j
    return {
        "tok_j": round(tok_j, 4),
        "jpy_per_1m_tok": round(jpy_per_1m_tok, 2),
    }


def _as_int_zero_check(value: Any) -> bool:
    """Return True iff value represents integer 0 (e.g. 0 or '0')."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value == 0
    if isinstance(value, str):
        return value.strip() == "0"
    return False


def _is_env_unset(env: dict[str, Any], key: str) -> bool:
    """Return True iff key is absent or None in env."""
    return key not in env or env[key] is None


def _is_hsa_interrupt_disabled(env: dict[str, Any]) -> bool:
    """Return True if HSA_ENABLE_INTERRUPT is explicitly set to 0."""
    return "HSA_ENABLE_INTERRUPT" in env and _as_int_zero_check(env["HSA_ENABLE_INTERRUPT"])


def _extract_delta_kld(record: dict[str, Any]) -> float | None:
    if record.get("delta_kld") is not None:
        return _safe_finite_float(record["delta_kld"])
    cand = _safe_finite_float(record.get("candidate_kld"))
    ref = _safe_finite_float(record.get("reference_kld"))
    if cand is not None and ref is not None:
        diff = cand - ref
        return diff if math.isfinite(diff) else None
    return None


def evaluate_record(
    record: dict[str, Any],
    *,
    max_delta_kld: float = MAX_DELTA_KLD,
    jpy_per_kwh: float = ELECTRICITY_JPY_PER_KWH,
) -> dict[str, Any]:
    """Evaluate a single Track 1 A/B benchmark record against v1.4.0 gates."""
    reject_reasons: list[str] = []
    block_reasons: list[str] = []
    dead_end_reasons: list[str] = []

    if not isinstance(record, dict):
        record = {}
    raw_env = record.get("env")
    env = raw_env if isinstance(raw_env, dict) else {}
    raw_vmstat = record.get("vmstat")
    vmstat = raw_vmstat if isinstance(raw_vmstat, dict) else {}
    needle = record.get("needle_256k_q4_0")
    raw_ref = record.get("reference")
    reference = raw_ref if isinstance(raw_ref, dict) else {}
    is_baseline_arm = bool(record.get("is_baseline_arm", False))

    # 1. Fixed all-OFF exact reference check
    ref_mode = reference.get("mode", record.get("reference_mode"))
    ref_all_off = reference.get("all_off", record.get("reference_all_off"))
    if ref_mode != "exact" or ref_all_off is not True:
        block_reasons.append("missing_fixed_all_off_exact_reference")

    # 2. Hard locks: STRATA_HC_Q8=0, STRATA_KV_FP8=0, STRATA_DRIVE_TEMP unset
    hard_locks_ok = True
    if not _as_int_zero_check(env.get("STRATA_HC_Q8")):
        hard_locks_ok = False
        reject_reasons.append("hard_lock_STRATA_HC_Q8_not_0")
    if not _as_int_zero_check(env.get("STRATA_KV_FP8")):
        hard_locks_ok = False
        reject_reasons.append("hard_lock_STRATA_KV_FP8_not_0")
    if not _is_env_unset(env, "STRATA_DRIVE_TEMP"):
        hard_locks_ok = False
        reject_reasons.append("hard_lock_STRATA_DRIVE_TEMP_must_be_unset")

    # 3. 0-SSD paging/fault hard locks
    zero_ssd_ok = True
    for field in ("pswpin_delta", "pswpout_delta", "pgmajfault_delta"):
        val = vmstat.get(field, record.get(field))
        if val is None:
            zero_ssd_ok = False
            block_reasons.append(f"missing_{field}")
        elif not _as_int_zero_check(val):
            zero_ssd_ok = False
            reject_reasons.append(f"zero_ssd_violation_{field}={val}")

    # 4. Provisional cumulative delta_kld <= 0.01 vs fixed all-OFF exact reference
    eff_max_kld = _safe_finite_float(max_delta_kld)
    if eff_max_kld is None or eff_max_kld < 0.0:
        eff_max_kld = MAX_DELTA_KLD
    delta_kld = _extract_delta_kld(record)
    kld_ok = True
    if delta_kld is None or not math.isfinite(delta_kld):
        kld_ok = False
        block_reasons.append("missing_cumulative_delta_kld")
    elif delta_kld > eff_max_kld:
        kld_ok = False
        reject_reasons.append(f"cumulative_delta_kld={delta_kld:.5f}>{eff_max_kld}")

    # 5. 256K --kv q4_0 Needle 3/3 requirement (blocks 4K KLD extrapolation)
    needle_ok = True
    needle_summary = "n/a"
    if record.get("extrapolated_from_4k") is True:
        needle_ok = False
        block_reasons.append("4k_kld_extrapolation_blocked")
    elif not isinstance(needle, dict):
        needle_ok = False
        block_reasons.append("missing_256k_q4_0_needle")
    else:
        n_ctx = _safe_int_value(needle.get("context_len", 0))
        n_kv = str(needle.get("kv_type", "")).lower()
        n_pass = _safe_int_value(needle.get("passed"))
        n_total = _safe_int_value(needle.get("total"))
        needle_summary = f"{n_pass}/{n_total}"
        if needle.get("extrapolated_from_4k") is True:
            needle_ok = False
            block_reasons.append("4k_kld_extrapolation_blocked")
        elif n_ctx is None or n_ctx < REQUIRED_NEEDLE_CONTEXT:
            needle_ok = False
            block_reasons.append(f"needle_ctx_{n_ctx}_blocks_4k_extrapolation")
        elif n_kv != REQUIRED_NEEDLE_KV:
            needle_ok = False
            reject_reasons.append(f"needle_kv_{n_kv}_not_q4_0")
        elif n_pass is None or n_total is None:
            needle_ok = False
            block_reasons.append("incomplete_256k_q4_0_needle")
        elif n_total < REQUIRED_NEEDLE_TOTAL or n_pass < REQUIRED_NEEDLE_PASS or n_pass != n_total:
            needle_ok = False
            reject_reasons.append(f"needle_256k_q4_0_failed={n_pass}/{n_total}")

    # 6. Efficiency & HSA_ENABLE_INTERRUPT=0 check (tok/s AND tok/J @ 31 JPY/kWh)
    raw_tok_s = record.get("tok_per_s")
    raw_avg_w = record.get("avg_power_w")
    tok_s = _safe_finite_float(raw_tok_s)
    avg_w = _safe_finite_float(raw_avg_w)
    if raw_tok_s is not None and (tok_s is None or tok_s <= 0.0):
        block_reasons.append("invalid_tok_per_s")
        tok_s = None
    if raw_avg_w is not None and (avg_w is None or avg_w <= 0.0):
        block_reasons.append("invalid_avg_power_w")
        avg_w = None

    eff = compute_efficiency(tok_s, avg_w, jpy_per_kwh=jpy_per_kwh)
    tok_j = eff["tok_j"]
    jpy_1m = eff["jpy_per_1m_tok"]

    base_tok_s = _safe_finite_float(reference.get("tok_per_s", record.get("baseline_tok_per_s")))
    base_avg_w = _safe_finite_float(reference.get("avg_power_w", record.get("baseline_avg_power_w")))
    base_eff = compute_efficiency(base_tok_s, base_avg_w, jpy_per_kwh=jpy_per_kwh)
    base_tok_j = base_eff["tok_j"]

    hsa_int_0 = _is_hsa_interrupt_disabled(env)
    hsa_eff_ok = True
    if hsa_int_0:
        if tok_s is None or tok_j is None:
            hsa_eff_ok = False
            block_reasons.append("missing_power_or_tok_s_for_HSA_ENABLE_INTERRUPT_0")
        elif base_tok_s is None or base_tok_j is None:
            hsa_eff_ok = False
            block_reasons.append("missing_baseline_eff_for_HSA_ENABLE_INTERRUPT_0")
        else:
            if float(tok_s) < float(base_tok_s):
                hsa_eff_ok = False
                reject_reasons.append("hsa_int0_tok_s_regression")
            if float(tok_j) < float(base_tok_j):
                hsa_eff_ok = False
                reject_reasons.append("hsa_int0_tok_j_regression")

    # 7. Dead-end check for non-baseline arms when all hard gates pass
    if (
        not is_baseline_arm
        and not reject_reasons
        and not block_reasons
        and tok_s is not None
        and base_tok_s is not None
    ):
        tok_s_gain = float(tok_s) - float(base_tok_s)
        tok_j_gain = (
            (float(tok_j) - float(base_tok_j))
            if (tok_j is not None and base_tok_j is not None)
            else 0.0
        )
        if tok_s_gain <= 0.0 and tok_j_gain <= 0.0:
            dead_end_reasons.append("no_tok_s_or_tok_j_gain")

    # Verdict precedence: REJECT > BLOCKED > DEAD_END > ACCEPT
    if reject_reasons:
        verdict = "REJECT"
        reasons = reject_reasons + block_reasons
    elif block_reasons:
        verdict = "BLOCKED"
        reasons = block_reasons
    elif dead_end_reasons:
        verdict = "DEAD_END"
        reasons = dead_end_reasons
    else:
        verdict = "ACCEPT"
        reasons = ["all_gates_passed"]

    result: dict[str, Any] = {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "track": "track1",
        "arm": str(record.get("arm", "unknown")),
        "verdict": verdict,
        "reasons": reasons[:6],
        "gates": {
            "kld_ok": kld_ok,
            "hard_locks_ok": hard_locks_ok,
            "zero_ssd_ok": zero_ssd_ok,
            "needle_256k_q4_0_ok": needle_ok,
            "hsa_int0_eff_ok": hsa_eff_ok,
        },
        "metrics": {
            "delta_kld": round(delta_kld, 6) if (delta_kld is not None and math.isfinite(delta_kld)) else None,
            "tok_s": round(tok_s, 2) if tok_s is not None else None,
            "avg_w": round(avg_w, 1) if avg_w is not None else None,
            "tok_j": tok_j,
            "jpy_1m": jpy_1m,
            "jpy_kwh": (
                _eff_jpy
                if ((_eff_jpy := _safe_finite_float(jpy_per_kwh)) is not None and _eff_jpy > 0.0)
                else ELECTRICITY_JPY_PER_KWH
            ),
            "needle": needle_summary,
        },
    }
    return result


def evaluate_suite(
    records: list[dict[str, Any]],
    *,
    max_delta_kld: float = MAX_DELTA_KLD,
    jpy_per_kwh: float = ELECTRICITY_JPY_PER_KWH,
) -> dict[str, Any]:
    """Evaluate a list of Track 1 arms and aggregate into a compact v1.4.0 summary."""
    eff_jpy_kwh = (
        jpy_per_kwh
        if (_safe_finite_float(jpy_per_kwh) is not None and jpy_per_kwh > 0.0)
        else ELECTRICITY_JPY_PER_KWH
    )
    if not records:
        return {
            "schema": SCHEMA_NAME,
            "schema_version": SCHEMA_VERSION,
            "track": "track1",
            "verdict": "BLOCKED",
            "reasons": ["empty_arm_list"],
            "jpy_kwh": eff_jpy_kwh,
            "arms": [],
        }

    evaluated = [
        evaluate_record(r, max_delta_kld=max_delta_kld, jpy_per_kwh=jpy_per_kwh)
        for r in records
    ]
    verdicts = [e["verdict"] for e in evaluated]
    if "REJECT" in verdicts:
        overall = "REJECT"
    elif "BLOCKED" in verdicts:
        overall = "BLOCKED"
    elif all(v == "DEAD_END" for v in verdicts):
        overall = "DEAD_END"
    else:
        overall = "ACCEPT"

    reasons: list[str] = []
    for e in evaluated:
        if e["verdict"] != "ACCEPT":
            for rsn in e["reasons"]:
                tag = f"{e['arm']}:{rsn}"
                if tag not in reasons:
                    reasons.append(tag)
    if not reasons:
        reasons = ["all_arms_passed"]

    compact_arms = [
        {
            "arm": e["arm"],
            "verdict": e["verdict"],
            "dkld": e["metrics"]["delta_kld"],
            "tok_s": e["metrics"]["tok_s"],
            "tok_j": e["metrics"]["tok_j"],
            "jpy_1m": e["metrics"]["jpy_1m"],
            "needle": e["metrics"]["needle"],
        }
        for e in evaluated
    ]

    return {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "track": "track1",
        "verdict": overall,
        "reasons": reasons[:6],
        "jpy_kwh": eff_jpy_kwh,
        "arms": compact_arms,
    }


def format_compact_json(
    payload: dict[str, Any],
    max_chars: int = MAX_COMPACT_JSON_CHARS,
) -> str:
    """Serialize payload as compact valid JSON strictly <= max_chars (<= 400 tokens)."""
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    if len(encoded) <= max_chars:
        return encoded

    trimmed = dict(payload)
    if "reasons" in trimmed and isinstance(trimmed["reasons"], list):
        trimmed["reasons"] = [str(r)[:48] for r in trimmed["reasons"][:3]]
    encoded = json.dumps(trimmed, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    if len(encoded) <= max_chars:
        return encoded

    if "arms" in trimmed and isinstance(trimmed["arms"], list):
        trimmed["arms"] = [
            {"arm": str(a.get("arm", ""))[:24], "verdict": a.get("verdict")}
            for a in trimmed["arms"]
            if isinstance(a, dict)
        ]
    encoded = json.dumps(trimmed, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    if len(encoded) <= max_chars:
        return encoded

    base_reasons = trimmed.get("reasons") if isinstance(trimmed.get("reasons"), list) else []
    for n_reasons, r_len in ((2, 48), (1, 32), (0, 0)):
        minimal = {
            "schema": SCHEMA_NAME,
            "schema_version": SCHEMA_VERSION,
            "track": "track1",
            "verdict": str(trimmed.get("verdict", "BLOCKED"))[:16],
            "reasons": [str(r)[:r_len] for r in base_reasons[:n_reasons]],
        }
        encoded = json.dumps(minimal, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
        if len(encoded) <= max_chars:
            return encoded

    tiny = {"verdict": str(trimmed.get("verdict", "BLOCKED"))[:16]}
    encoded = json.dumps(tiny, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    if len(encoded) <= max_chars:
        return encoded
    raise ValueError(f"max_chars={max_chars} is too small to encode valid JSON")


def _build_dry_run_payload() -> list[dict[str, Any]]:
    base_ref = {"mode": "exact", "all_off": True, "tok_per_s": 50.0, "avg_power_w": 200.0}
    base_env = {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0"}
    zero_vm = {"pswpin_delta": 0, "pswpout_delta": 0, "pgmajfault_delta": 0}
    needle_ok = {"context_len": 262144, "kv_type": "q4_0", "passed": 3, "total": 3}
    return [
        {
            "arm": "arm0_exact",
            "is_baseline_arm": True,
            "reference": base_ref,
            "env": base_env,
            "vmstat": zero_vm,
            "delta_kld": 0.0,
            "tok_per_s": 50.0,
            "avg_power_w": 200.0,
            "needle_256k_q4_0": needle_ok,
        },
        {
            "arm": "arm1_cum_kld",
            "reference": base_ref,
            "env": {**base_env, "STRATA_ATTN_RDNA3_DPP": "1"},
            "vmstat": zero_vm,
            "delta_kld": 0.0042,
            "tok_per_s": 54.0,
            "avg_power_w": 205.0,
            "needle_256k_q4_0": needle_ok,
        },
        {
            "arm": "arm2_rdna3_dpp",
            "reference": base_ref,
            "env": {**base_env, "STRATA_ATTN_RDNA3_DPP": "1"},
            "vmstat": zero_vm,
            "delta_kld": 0.0018,
            "tok_per_s": 53.2,
            "avg_power_w": 204.0,
            "needle_256k_q4_0": needle_ok,
        },
        {
            "arm": "arm3_compute_rocm",
            "reference": base_ref,
            "env": {
                **base_env,
                "HIP_VISIBLE_DEVICES": "0",
                "ROCR_VISIBLE_DEVICES": "0",
                "HIP_FORCE_DEV_KERNARG": "1",
                "HSA_NO_SCRATCH_RECLAIM": "1",
                "HSA_ENABLE_SDMA": "0",
                "HSA_ENABLE_INTERRUPT": "0",
            },
            "vmstat": zero_vm,
            "delta_kld": 0.0015,
            "tok_per_s": 56.5,
            "avg_power_w": 212.0,
            "needle_256k_q4_0": needle_ok,
        },
        {
            "arm": "arm4_256k_needle",
            "reference": base_ref,
            "env": base_env,
            "vmstat": zero_vm,
            "delta_kld": 0.0031,
            "tok_per_s": 51.0,
            "avg_power_w": 198.0,
            "needle_256k_q4_0": needle_ok,
        },
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Track 1 cumulative delta-KLD & Zero-Code A/B runs."
    )
    parser.add_argument(
        "--input",
        "-i",
        help="Path to JSON input file (single record dict or list of arm dicts), or '-' for stdin.",
    )
    parser.add_argument(
        "--output",
        "-o",
        help="Optional output path for compact JSON summary (default: stdout).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Evaluate a built-in synthetic Track 1 dry-run suite.",
    )
    parser.add_argument(
        "--max-delta-kld",
        type=float,
        default=MAX_DELTA_KLD,
        help=f"Provisional cumulative delta-KLD threshold (default: {MAX_DELTA_KLD}).",
    )
    parser.add_argument(
        "--jpy-per-kwh",
        type=float,
        default=ELECTRICITY_JPY_PER_KWH,
        help=f"Electricity tariff in JPY/kWh (default: {ELECTRICITY_JPY_PER_KWH}).",
    )
    args = parser.parse_args(argv)

    try:
        if args.dry_run and not args.input:
            data: Any = _build_dry_run_payload()
        elif args.input == "-":
            data = json.load(sys.stdin)
        elif args.input:
            data = json.loads(Path(args.input).read_text(encoding="utf-8"))
        else:
            parser.error("Provide --input <path|-> or --dry-run.")
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Error: failed to load JSON input: {exc}", file=sys.stderr)
        return 2

    if isinstance(data, list):
        summary = evaluate_suite(
            data, max_delta_kld=args.max_delta_kld, jpy_per_kwh=args.jpy_per_kwh
        )
    elif isinstance(data, dict) and isinstance(data.get("arms"), list):
        summary = evaluate_suite(
            data["arms"], max_delta_kld=args.max_delta_kld, jpy_per_kwh=args.jpy_per_kwh
        )
    elif isinstance(data, dict):
        summary = evaluate_record(
            data, max_delta_kld=args.max_delta_kld, jpy_per_kwh=args.jpy_per_kwh
        )
    else:
        raise SystemExit("Unsupported JSON payload: expected object or list of arm objects.")

    compact = format_compact_json(summary)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".track1_ab_", suffix=".tmp", dir=str(out_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(compact + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, out_path)
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
    else:
        print(compact)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
