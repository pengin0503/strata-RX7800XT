#!/usr/bin/env python3
"""Ubuntu 24.04.5 LTS + ROCm 10.2 (RX 7800 XT) 1-Variable A/B Auto-Judge CLI.

Evaluates JSONL output from tools/UBUNTU-ROCM102-AB-MATRIX-RUNNER.sh (or any
matching benchmark JSONL) against RX 7800 XT hard invariants:
  - Strict 0-SSD (pswpin_delta == pswpout_delta == pgmajfault_delta == 0)
  - Quality gate (single delta_kld <= 0.005, cumulative <= 0.006, needle == 3/3)
  - Power-efficiency gate (Red-Team P2 #10: tok/J guard for interrupt_off)
  - Speedup ranking vs baseline
Exit 3 means evidence is incomplete; timing-only runs cannot authorize adoption.
Both arms require measured peak_ram_mib, peak_vram_mib, decode_ms_per_token,
stable (boolean), delta_kld, needle_pass and all three integer VM deltas.
All cases need matching model, prompt, flags and prefill/decode counts;
neither phase may regress to obtain ADOPT through a gain in the other.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import pathlib
import re
import sys
from typing import Any

SINGLE_KLD_LIMIT = 0.005
CUMULATIVE_KLD_LIMIT = 0.006
_NUM_RE = r"(\d+(?:\.\d+)?)"
_PREFILL_METRIC_RE = re.compile(rf"^Prefill\s*:\s*(\d+) toks in {_NUM_RE} ms \({_NUM_RE} ms/tok, {_NUM_RE} tok/s\)$", re.M)
_DECODE_METRIC_RE = re.compile(rf"^Decode\s*:\s*(\d+) toks \((\d+) steps\) in {_NUM_RE} ms \({_NUM_RE} ms/tok, {_NUM_RE} tok/s\)$", re.M)


@dataclasses.dataclass
class AbCaseJudgment:
    case: str
    verdict: str  # "BASELINE" | "ADOPT" | "HOLD" | "REJECT" | "UNMEASURED"
    decode_tok_s: float | None
    prefill_tok_s: float | None
    avg_power_w: float | None
    tok_per_joule: float | None
    decode_gain_pct: float | None
    prefill_gain_pct: float | None
    tok_per_joule_delta_pct: float | None
    zero_ssd_ok: bool
    quality_ok: bool
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return fval if math.isfinite(fval) else None


def parse_mix_metrics(log: str) -> dict[str, Any]:
    """Only parse the final strata-mix timing block, never generated text."""
    _, marker, tail = log.rpartition("--- METRICS ---")
    if not marker:
        return {}
    pf = _PREFILL_METRIC_RE.search(tail)
    dec = _DECODE_METRIC_RE.search(tail)
    result: dict[str, Any] = {}
    if pf and int(pf[1]) > 0:
        result.update(prefill_tokens=int(pf[1]), prefill_ms=_safe_float(pf[2]), prefill_tok_s=_safe_float(pf[4]))
    # The first generated token belongs to prefill. The engine clamps the
    # denominator to 1 for a single output token: that is not a decode sample.
    if dec and int(dec[1]) > 1 and int(dec[2]) == int(dec[1]) - 1:
        result.update(decode_steps=int(dec[2]), decode_ms=_safe_float(dec[3]),
                      decode_ms_per_token=_safe_float(dec[4]), decode_tok_s=_safe_float(dec[5]))
    return result


def _missing_evidence(rec: dict[str, Any]) -> list[str]:
    missing = []
    for key in ("case", "model"):
        if not isinstance(rec.get(key), str) or not rec[key].strip():
            missing.append(key)
    if not any(isinstance(rec.get(k), str) and rec[k].strip() for k in ("ids_file", "ids_inline")):
        missing.append("prompt")
    if not isinstance(rec.get("flags"), dict):
        missing.append("flags")
    for key in ("decode_steps", "prefill_tokens"):
        if type(rec.get(key)) is not int or rec[key] <= 0:
            missing.append(key)
    for key in ("decode_tok_s", "prefill_tok_s", "decode_ms_per_token", "peak_ram_mib", "peak_vram_mib"):
        if (_safe_float(rec.get(key)) or 0) <= 0:
            missing.append(key)
    for key in ("pswpin_delta", "pswpout_delta", "pgmajfault_delta"):
        if type(rec.get(key)) is not int:
            missing.append(key)
    if "zero_ssd_ok" in rec and not isinstance(rec["zero_ssd_ok"], bool):
        missing.append("zero_ssd_ok")
    if not isinstance(rec.get("stable"), bool):
        missing.append("stable")
    for key in ("delta_kld", "cumulative_delta_kld"):
        if key == "delta_kld" or key in rec:
            value = _safe_float(rec.get(key))
            if value is None or value < 0:
                missing.append(key)
    # mix_main prints both values rounded to two decimal places. Their
    # rounding intervals must contain a pair whose product is 1000.
    ms = _safe_float(rec.get("decode_ms_per_token"))
    rate = _safe_float(rec.get("decode_tok_s"))
    if ms and rate and not (ms - 0.005) * (rate - 0.005) <= 1000 <= (ms + 0.005) * (rate + 0.005):
        missing.append("consistent decode rate")
    if not rec.get("needle_pass"):
        missing.append("needle_pass")
    return missing


def _total_gpu_power(rec: dict[str, Any]) -> float | None:
    primary = _safe_float(rec.get("avg_power_w"))
    secondary = _safe_float(rec.get("secondary_gpu_power_w"))
    if primary is not None and secondary is not None and secondary > 0.0:
        return round(primary + secondary, 4)
    return primary


def _pct_delta(cur: float | None, base: float | None) -> float | None:
    if cur is None or base is None or not math.isfinite(cur) or not math.isfinite(base) or base <= 0.0:
        return None
    return (cur - base) / base * 100.0


def judge_records(
    records: list[dict[str, Any]],
    *,
    min_adopt_gain_pct: float = 1.0,
    max_tok_j_drop_pct: float = 5.0,
) -> list[AbCaseJudgment]:
    if not (math.isfinite(min_adopt_gain_pct) and min_adopt_gain_pct > 0
            and math.isfinite(max_tok_j_drop_pct) and max_tok_j_drop_pct >= 0):
        raise ValueError("Require finite positive gain and finite nonnegative tok/J tolerance.")
    if not records:
        return []

    baselines = [r for r in records if r.get("case") == "baseline"]
    base_rec = baselines[0] if len(baselines) == 1 else {}
    base_ready = not _missing_evidence(base_rec) and (
        base_rec["stable"] and base_rec.get("zero_ssd_ok", True)
        and all(base_rec[k] == 0 for k in ("pswpin_delta", "pswpout_delta", "pgmajfault_delta"))
        and base_rec["needle_pass"] == "3/3"
        and float(base_rec["delta_kld"]) <= SINGLE_KLD_LIMIT
        and float(base_rec.get("cumulative_delta_kld", 0)) <= CUMULATIVE_KLD_LIMIT
    )
    base_dec = _safe_float(base_rec.get("decode_tok_s"))
    base_pre = _safe_float(base_rec.get("prefill_tok_s"))
    base_pwr = _total_gpu_power(base_rec)
    base_tpj = (
        round(base_dec / base_pwr, 4)
        if (base_dec is not None and base_pwr is not None and base_pwr > 0.0)
        else None
    )

    out: list[AbCaseJudgment] = []
    for rec in records:
        name = str(rec.get("case", "unknown"))
        dec = _safe_float(rec.get("decode_tok_s"))
        pre = _safe_float(rec.get("prefill_tok_s"))
        pwr = _total_gpu_power(rec)
        tpj = (
            round(dec / pwr, 4)
            if (dec is not None and pwr is not None and pwr > 0.0)
            else None
        )

        missing = _missing_evidence(rec)
        deltas = [rec.get(k) for k in ("pswpin_delta", "pswpout_delta", "pgmajfault_delta")]
        spill = rec.get("zero_ssd_ok") is False or any(type(d) is int and d != 0 for d in deltas)
        zero_ssd_ok = not spill and all(type(d) is int for d in deltas) and "zero_ssd_ok" not in missing

        delta_kld = _safe_float(rec.get("delta_kld"))
        cum_kld = _safe_float(rec.get("cumulative_delta_kld"))
        needle = rec.get("needle_pass")

        reasons: list[str] = []
        quality_ok = True

        if spill:
            reasons.append(f"0-SSD_VIOLATION (pswpin, pswpout, pgmajfault)={deltas}")
        if rec.get("stable") is False:
            reasons.append("UNSTABLE")
        if delta_kld is not None and delta_kld > SINGLE_KLD_LIMIT:
            quality_ok = False
            reasons.append(f"SINGLE_KLD_EXCEEDED ({delta_kld:.6f} > {SINGLE_KLD_LIMIT})")
        if cum_kld is not None and cum_kld > CUMULATIVE_KLD_LIMIT:
            quality_ok = False
            reasons.append(
                f"CUMULATIVE_KLD_EXCEEDED ({cum_kld:.6f} > {CUMULATIVE_KLD_LIMIT})"
            )
        if needle and str(needle) != "3/3":
            quality_ok = False
            reasons.append(f"NEEDLE_REGRESSION ({needle} != 3/3)")

        dec_gain = _pct_delta(dec, base_dec)
        pre_gain = _pct_delta(pre, base_pre)
        tpj_delta = _pct_delta(tpj, base_tpj)

        if name != "baseline" and any(
            rec.get(key) != base_rec.get(key)
            for key in ("model", "ids_file", "ids_inline", "prefill_tokens", "decode_steps", "flags")
        ):
            missing.append("matched build inputs")
        if name == "interrupt_off" and tpj_delta is None:
            missing.append("power")
        if spill or not quality_ok or rec.get("stable") is False:
            verdict = "REJECT"
        elif missing or not base_ready:
            verdict = "UNMEASURED"
            reasons.append("missing/invalid: " + (", ".join(missing) if missing else "valid unique baseline"))
        elif name == "baseline":
            verdict = "BASELINE"
            reasons.append("reference exact baseline")
        else:
            best_gain = max(
                g for g in (dec_gain, pre_gain) if g is not None
            ) if (dec_gain is not None or pre_gain is not None) else None

            if (
                tpj_delta is not None
                and tpj_delta < -max_tok_j_drop_pct
                and (best_gain is None or best_gain < 2.0)
            ):
                verdict = "REJECT"
                reasons.append(
                    f"POWER_REGRESSION (tok/J {tpj_delta:+.2f}%, gain {best_gain if best_gain is not None else 0.0:+.2f}%)"
                )
            elif dec_gain < 0 or pre_gain < 0:
                verdict = "HOLD"
                reasons.append(f"phase regression (decode {dec_gain:+.2f}%, prefill {pre_gain:+.2f}%)")
            elif best_gain is not None and best_gain >= min_adopt_gain_pct:
                verdict = "ADOPT"
                reasons.append(f"speedup +{best_gain:.2f}% with 0-SSD & quality intact")
            else:
                verdict = "HOLD"
                reasons.append("within noise floor (< adopt threshold) or telemetry pending")

        out.append(
            AbCaseJudgment(
                case=name,
                verdict=verdict,
                decode_tok_s=dec,
                prefill_tok_s=pre,
                avg_power_w=pwr,
                tok_per_joule=tpj,
                decode_gain_pct=dec_gain,
                prefill_gain_pct=pre_gain,
                tok_per_joule_delta_pct=tpj_delta,
                zero_ssd_ok=zero_ssd_ok,
                quality_ok=quality_ok and needle == "3/3" and "delta_kld" not in missing and "cumulative_delta_kld" not in missing,
                reasons=reasons,
            )
        )
    return out


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, 1):
            s = raw_line.strip()
            if not s:
                continue
            try:
                item = json.loads(s)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{lineno}: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"Expected JSON object at {path}:{lineno}, got {type(item).__name__}")
            rows.append(item)
    return rows


def format_markdown(judgments: list[AbCaseJudgment]) -> str:
    lines = [
        "| Case | Verdict | Decode tok/s (Δ%) | Prefill tok/s (Δ%) | tok/J (Δ%) | 0-SSD | Reason |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for j in judgments:
        dec_s = (
            f"{j.decode_tok_s:.1f} ({j.decode_gain_pct:+.2f}%)"
            if j.decode_tok_s is not None and j.decode_gain_pct is not None
            else (f"{j.decode_tok_s:.1f}" if j.decode_tok_s is not None else "-")
        )
        pre_s = (
            f"{j.prefill_tok_s:.1f} ({j.prefill_gain_pct:+.2f}%)"
            if j.prefill_tok_s is not None and j.prefill_gain_pct is not None
            else (f"{j.prefill_tok_s:.1f}" if j.prefill_tok_s is not None else "-")
        )
        tpj_s = (
            f"{j.tok_per_joule:.3f} ({j.tok_per_joule_delta_pct:+.2f}%)"
            if j.tok_per_joule is not None and j.tok_per_joule_delta_pct is not None
            else (f"{j.tok_per_joule:.3f}" if j.tok_per_joule is not None else "-")
        )
        lines.append(
            f"| `{j.case}` | **{j.verdict}** | {dec_s} | {pre_s} | {tpj_s} | "
            f"{'OK' if j.zero_ssd_ok else 'FAIL'} | {'; '.join(j.reasons)} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Auto-judge Ubuntu ROCm 10.2 1-variable A/B JSONL results"
    )
    p.add_argument("jsonl_path", type=pathlib.Path, help="Path to summary.jsonl")
    p.add_argument("--json", action="store_true", help="Emit JSON output")
    p.add_argument("--min-gain-pct", type=float, default=1.0)
    args = p.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass

    records = load_jsonl(args.jsonl_path)
    judgments = judge_records(records, min_adopt_gain_pct=args.min_gain_pct)

    if args.json:
        print(json.dumps([j.to_dict() for j in judgments], indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(format_markdown(judgments))

    has_baseline_fail = any(j.case == "baseline" and j.verdict == "REJECT" for j in judgments)
    if has_baseline_fail:
        return 2
    return 3 if not judgments or any(j.verdict == "UNMEASURED" for j in judgments) else 0


if __name__ == "__main__":
    sys.exit(main())
