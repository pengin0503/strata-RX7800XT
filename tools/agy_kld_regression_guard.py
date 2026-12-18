#!/usr/bin/env python3
"""KLD, Needle and zero-swap regression guard for Strata."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class GuardResult:
    verdict: str  # PASS | WARN_PASS | REJECT
    reasons: list[str]
    kld: float | None
    needle_passed: int | None
    needle_total: int
    ppl_delta_pct: float | None
    swap_in_delta: int | None
    swap_out_delta: int | None
    os_tag: str
    context_len: str


def evaluate_record(
    *,
    kld: float | None,
    needle_passed: int | None,
    needle_total: int = 3,
    ppl_delta_pct: float | None = None,
    swap_in_delta: int | None = None,
    swap_out_delta: int | None = None,
    max_kld: float = 0.006,
    warn_kld: float = 0.004,
    max_ppl_delta_pct: float = 1.5,
    os_tag: str = "[Linux-ROCm10.2-headless]",
    context_len: str = "32k",
) -> GuardResult:
    reasons: list[str] = []
    rejected = False
    warned = False

    def _is_finite_num(val: Any) -> bool:
        return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)

    def _is_strict_int(val: Any) -> bool:
        return isinstance(val, int) and not isinstance(val, bool)

    if not (_is_finite_num(max_kld) and 0.0 <= max_kld <= 0.006 and _is_finite_num(warn_kld) and 0.0 <= warn_kld <= max_kld):
        rejected = True
        reasons.append(f"Invalid KLD thresholds: warn_kld={warn_kld!r}, max_kld={max_kld!r}")
    elif kld is None:
        rejected = True
        reasons.append("Missing measured KLD")
    else:
        if not _is_finite_num(kld) or kld < 0.0:
            rejected = True
            reasons.append(f"Invalid KLD value: {kld!r}")
        elif kld > max_kld:
            rejected = True
            reasons.append(f"KLD {kld:.6f} exceeds hard cap {max_kld:.6f}")
        elif kld > warn_kld:
            warned = True
            reasons.append(f"KLD {kld:.6f} in warn zone ({warn_kld:.6f}..{max_kld:.6f})")

    if (not _is_strict_int(needle_passed) or not _is_strict_int(needle_total)
            or needle_total < 3 or needle_passed < 0 or needle_passed != needle_total):
        rejected = True
        reasons.append(f"Needle parity failed: {needle_passed}/{needle_total}")

    if not _is_finite_num(max_ppl_delta_pct):
        rejected = True
        reasons.append(f"Invalid PPL threshold: max_ppl_delta_pct={max_ppl_delta_pct!r}")
    elif ppl_delta_pct is not None:
        if not _is_finite_num(ppl_delta_pct):
            rejected = True
            reasons.append(f"Invalid PPL delta: {ppl_delta_pct!r}")
        elif ppl_delta_pct > max_ppl_delta_pct:
            rejected = True
            reasons.append(f"PPL delta {ppl_delta_pct:.2f}% exceeds {max_ppl_delta_pct:.2f}%")

    if (not _is_strict_int(swap_in_delta) or not _is_strict_int(swap_out_delta)
            or swap_in_delta != 0 or swap_out_delta != 0):
        rejected = True
        reasons.append(f"0-SSD violated: swap_in={swap_in_delta}, swap_out={swap_out_delta}")

    if rejected:
        verdict = "REJECT"
    elif warned:
        verdict = "WARN_PASS"
    else:
        verdict = "PASS"
        reasons.append("All KLD, Needle, and 0-SSD gates passed")

    return GuardResult(
        verdict=verdict,
        reasons=reasons,
        kld=kld,
        needle_passed=needle_passed,
        needle_total=needle_total,
        ppl_delta_pct=ppl_delta_pct,
        swap_in_delta=swap_in_delta,
        swap_out_delta=swap_out_delta,
        os_tag=os_tag,
        context_len=context_len,
    )


def load_batch(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        data = json.loads(text)
        records = data if isinstance(data, list) else [data]
    if any(not isinstance(rec, dict) for rec in records):
        raise ValueError(f"Expected JSON object records in {path}")
    return records


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Strata KLD + Needle 3/3 + 0-SSD regression guard.")
    p.add_argument("--input", type=Path, help="JSON or JSONL batch of records to evaluate")
    p.add_argument("--kld", type=float, default=None)
    p.add_argument("--needle-passed", type=int, default=None)
    p.add_argument("--needle-total", type=int, default=3)
    p.add_argument("--ppl-delta-pct", type=float, default=None)
    p.add_argument("--swap-in-delta", type=int, default=None)
    p.add_argument("--swap-out-delta", type=int, default=None)
    p.add_argument("--max-kld", type=float, default=0.006)
    p.add_argument("--warn-kld", type=float, default=0.004)
    p.add_argument("--max-ppl-delta-pct", type=float, default=1.5)
    p.add_argument("--os-tag", default="[Linux-ROCm10.2-headless]")
    p.add_argument("--context-len", default="32k")
    p.add_argument("--format", choices=("markdown", "json"), default="markdown")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    results: list[GuardResult] = []

    def _opt_float(val: Any) -> Any:
        if val is None or isinstance(val, bool):
            return val
        try:
            return float(val)
        except (TypeError, ValueError):
            return val

    if args.input:
        try:
            batch = load_batch(args.input)
        except (OSError, ValueError) as exc:
            sys.stderr.write(f"error: failed to load input {args.input}: {exc}\n")
            return 2
        for rec in batch:
            results.append(
                evaluate_record(
                    kld=_opt_float(rec.get("kld")),
                    needle_passed=rec.get("needle_passed"),
                    needle_total=rec.get("needle_total", 3),
                    ppl_delta_pct=_opt_float(rec.get("ppl_delta_pct")),
                    swap_in_delta=rec.get("swap_in_delta"),
                    swap_out_delta=rec.get("swap_out_delta"),
                    max_kld=args.max_kld,
                    warn_kld=args.warn_kld,
                    max_ppl_delta_pct=args.max_ppl_delta_pct,
                    os_tag=str(rec.get("os_tag", args.os_tag)),
                    context_len=str(rec.get("context_len", args.context_len)),
                )
            )
    else:
        results.append(
            evaluate_record(
                kld=args.kld,
                needle_passed=args.needle_passed,
                needle_total=args.needle_total,
                ppl_delta_pct=args.ppl_delta_pct,
                swap_in_delta=args.swap_in_delta,
                swap_out_delta=args.swap_out_delta,
                max_kld=args.max_kld,
                warn_kld=args.warn_kld,
                max_ppl_delta_pct=args.max_ppl_delta_pct,
                os_tag=args.os_tag,
                context_len=args.context_len,
            )
        )

    if not results or any(r.verdict == "REJECT" for r in results):
        overall = "REJECT"
    elif any(r.verdict == "WARN_PASS" for r in results):
        overall = "WARN_PASS"
    else:
        overall = "PASS"

    def _json_safe(obj: Any) -> Any:
        if isinstance(obj, float) and not math.isfinite(obj):
            return str(obj)
        if isinstance(obj, dict):
            return {k: _json_safe(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_json_safe(v) for v in obj]
        return obj

    if args.format == "json":
        payload = {"verdict": overall, "records": [_json_safe(asdict(r)) for r in results]}
        sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    else:
        lines = [f"# Strata Quality Parity Guard — Verdict: {overall}", ""]
        lines.append("| OS Tag | Context | KLD | Needle | Swap Delta | Verdict | Reasons |")
        lines.append("| --- | --- | ---: | --- | ---: | --- | --- |")
        for r in results:
            if isinstance(r.kld, (int, float)) and not isinstance(r.kld, bool) and math.isfinite(r.kld):
                kld_s = f"{r.kld:.6f}"
            elif r.kld is not None:
                kld_s = str(r.kld)
            else:
                kld_s = "N/A"
            lines.append(
                f"| `{r.os_tag}` | {r.context_len} | {kld_s} | {r.needle_passed}/{r.needle_total} | "
                f"{(r.swap_in_delta, r.swap_out_delta)} | **{r.verdict}** | {'; '.join(r.reasons)} |"
            )
        sys.stdout.write("\n".join(lines) + "\n")

    return 2 if overall == "REJECT" else 0


if __name__ == "__main__":
    raise SystemExit(main())
