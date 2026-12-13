#!/usr/bin/env python3
"""Dual-OS A/B benchmark reporter: Ubuntu 24.04.5 LTS ROCm 10.2 vs Win11 WDDM ROCm 10.2.

Target hardware: AMD Radeon RX 7800 XT (gfx1101) — pengin0503/Strata (PR #24).
Enforces strict Dual-OS tag separation so verified Win11 2026-12-07 anchors are
never mutated or contaminated by Linux benchmark records.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

WIN11_OS_TAG = "[Win11-WDDM-ROCm10.2]"
LINUX_HEADLESS_TAG = "[Linux-ROCm10.2-headless]"
LINUX_DISPLAY_TAG = "[Linux-ROCm10.2-display]"
LINUX_UNTAGGED_LABEL = "[Linux-ROCm10.2-untagged]"
ALLOWED_LINUX_TAGS: frozenset[str] = frozenset({LINUX_HEADLESS_TAG, LINUX_DISPLAY_TAG})

WIN11_PROVENANCE: Mapping[str, str] = MappingProxyType(
    {
        "os_tag": WIN11_OS_TAG,
        "date": "2026-12-07",
        "gpu": "RX 7800 XT (gfx1101)",
        "env": "STRATA_HIP_SAFE_CAP_MIB=14848, STRATA_HIP_GRAPH=0",
        "ledger": "docs/RX7800XT_MEASURED_LEDGER.md",
    }
)


class TagValidationError(ValueError):
    """Raised when Dual-OS tag separation rules are violated (CLI exit 2)."""


class InputFormatError(ValueError):
    """Raised when input JSON/JSONL content is malformed."""


@dataclass(frozen=True)
class BaselineMetric:
    key: str
    value: float
    unit: str
    higher_is_better: bool
    note: str = ""


WIN11_BASELINE_ANCHORS: Mapping[str, BaselineMetric] = MappingProxyType(
    {
        "iq3_xxs_ja_nolora": BaselineMetric("iq3_xxs_ja_nolora", 126.42, "tok/s", True),
        "iq3_xxs_ja_lora": BaselineMetric("iq3_xxs_ja_lora", 109.73, "tok/s", True),
        "iq3_xxs_code_lora": BaselineMetric("iq3_xxs_code_lora", 161.03, "tok/s", True),
        "iq3_xxs_p16k_lora": BaselineMetric("iq3_xxs_p16k_lora", 3904.19, "tok/s", True),
        "iq3_xxs_post_p16k_decode": BaselineMetric("iq3_xxs_post_p16k_decode", 87.21, "tok/s", True),
        "ud_iq3_s_ja": BaselineMetric("ud_iq3_s_ja", 118.00, "tok/s", True),
        "ud_iq3_s_code": BaselineMetric("ud_iq3_s_code", 143.47, "tok/s", True),
        "ud_iq3_s_p16k": BaselineMetric("ud_iq3_s_p16k", 4152.00, "tok/s", True),
        "ud_iq3_s_96k": BaselineMetric("ud_iq3_s_96k", 3732.00, "tok/s", True, "needle 3/3"),
        "ud_iq3_s_192k": BaselineMetric("ud_iq3_s_192k", 3271.00, "tok/s", True, "needle 3/3"),
        "verify_window_ms": BaselineMetric(
            "verify_window_ms", 11.935, "ms/round", False, "anchor 11.86-12.01 ms/round, MTP 3.0 ms/round"
        ),
    }
)


@dataclass(frozen=True)
class LinuxObservation:
    metric: str
    value: float
    os_tag: str
    note: str = ""


@dataclass(frozen=True)
class ComparisonRow:
    metric: str
    unit: str
    higher_is_better: bool
    win11_value: float
    linux_value: float | None
    linux_os_tag: str | None
    delta_pct: float | None
    speedup: float | None
    win11_note: str
    linux_note: str


def build_dry_run_records() -> list[dict[str, Any]]:
    return [
        {"os_tag": LINUX_HEADLESS_TAG, "metric": "iq3_xxs_ja_nolora", "value": 136.50, "note": "dry-run sample"},
        {"os_tag": LINUX_HEADLESS_TAG, "metric": "iq3_xxs_ja_lora", "value": 119.40, "note": "dry-run sample"},
        {"os_tag": LINUX_HEADLESS_TAG, "metric": "iq3_xxs_code_lora", "value": 173.85, "note": "dry-run sample"},
        {"os_tag": LINUX_HEADLESS_TAG, "metric": "iq3_xxs_p16k_lora", "value": 4185.60, "note": "dry-run sample"},
        {"os_tag": LINUX_HEADLESS_TAG, "metric": "iq3_xxs_post_p16k_decode", "value": 95.10, "note": "dry-run sample"},
        {"os_tag": LINUX_HEADLESS_TAG, "metric": "ud_iq3_s_ja", "value": 127.80, "note": "dry-run sample"},
        {"os_tag": LINUX_HEADLESS_TAG, "metric": "ud_iq3_s_code", "value": 154.90, "note": "dry-run sample"},
        {"os_tag": LINUX_HEADLESS_TAG, "metric": "ud_iq3_s_p16k", "value": 4420.50, "note": "dry-run sample"},
        {"os_tag": LINUX_HEADLESS_TAG, "metric": "ud_iq3_s_96k", "value": 3995.00, "note": "needle 3/3 (dry-run)"},
        {"os_tag": LINUX_HEADLESS_TAG, "metric": "ud_iq3_s_192k", "value": 3510.25, "note": "needle 3/3 (dry-run)"},
        {"os_tag": LINUX_HEADLESS_TAG, "metric": "verify_window_ms", "value": 10.420, "note": "MTP 3.0 ms/round (dry-run)"},
    ]


def validate_linux_os_tag(raw_tag: Any, *, allow_untagged: bool = False, record_label: str = "record") -> str:
    if raw_tag is None or (isinstance(raw_tag, str) and not raw_tag.strip()):
        if allow_untagged:
            return LINUX_UNTAGGED_LABEL
        raise TagValidationError(f"{record_label}: missing OS tag. Expected {sorted(ALLOWED_LINUX_TAGS)}.")
    if not isinstance(raw_tag, str):
        raise TagValidationError(f"{record_label}: OS tag must be a string.")
    tag = raw_tag.strip()
    if tag == WIN11_OS_TAG:
        raise TagValidationError(f"{record_label}: rejected Win11 tag {WIN11_OS_TAG} on Linux side.")
    if tag not in ALLOWED_LINUX_TAGS:
        raise TagValidationError(f"{record_label}: invalid Linux OS tag {tag!r}.")
    return tag


def _extract_raw_tag(obj: Mapping[str, Any]) -> Any:
    for key in ("os_tag", "tag"):
        if key in obj:
            return obj[key]
    return None


def _coerce_positive_float(raw_value: Any, *, label: str) -> float:
    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
        raise InputFormatError(f"{label}: expected numeric value.")
    val = float(raw_value)
    if not math.isfinite(val) or val <= 0.0:
        raise InputFormatError(f"{label}: metric value must be finite and > 0.")
    return val


def normalize_records(
    raw_records: Sequence[Mapping[str, Any]],
    *,
    allow_untagged: bool = False,
) -> tuple[dict[str, LinuxObservation], list[str], dict[str, float]]:
    observations: dict[str, LinuxObservation] = {}
    observed_tags: set[str] = set()
    unmatched: dict[str, float] = {}
    for idx, record in enumerate(raw_records, start=1):
        if not isinstance(record, Mapping):
            raise InputFormatError(f"record #{idx}: expected JSON object.")
        label = f"record #{idx}"
        os_tag = validate_linux_os_tag(_extract_raw_tag(record), allow_untagged=allow_untagged, record_label=label)
        observed_tags.add(os_tag)
        if "metric" in record:
            key = str(record["metric"]).strip()
            val = _coerce_positive_float(record.get("value"), label=f"{label} ({key})")
            note = str(record.get("note", "") or "").strip()
            if key in WIN11_BASELINE_ANCHORS:
                observations[key] = LinuxObservation(key, val, os_tag, note)
            else:
                unmatched[key] = val
        elif "metrics" in record and isinstance(record["metrics"], Mapping):
            for k, entry in record["metrics"].items():
                key = str(k).strip()
                if isinstance(entry, Mapping):
                    val = _coerce_positive_float(entry.get("value"), label=f"{label} ({key})")
                    note = str(entry.get("note", "") or "").strip()
                else:
                    val = _coerce_positive_float(entry, label=f"{label} ({key})")
                    note = ""
                if key in WIN11_BASELINE_ANCHORS:
                    observations[key] = LinuxObservation(key, val, os_tag, note)
                else:
                    unmatched[key] = val
        else:
            raise InputFormatError(f"{label}: record must contain 'metric'+'value' or 'metrics'.")
    return observations, sorted(observed_tags), unmatched


def load_input_file(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise InputFormatError(f"Input file not found: {path}")
    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise InputFormatError(f"{path}: failed to read UTF-8 input: {exc}") from exc
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        records: list[dict[str, Any]] = []
        for lineno, line in enumerate(raw_text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise InputFormatError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
        if not records:
            raise InputFormatError(f"{path}: JSONL contains no records.")
        return records
    if suffix == ".json":
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise InputFormatError(f"{path}: invalid JSON: {exc}") from exc
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            if isinstance(parsed.get("records"), list):
                parent_tag = _extract_raw_tag(parsed)
                out = []
                for idx, item in enumerate(parsed["records"], start=1):
                    if not isinstance(item, Mapping):
                        raise InputFormatError(f"{path}: records[{idx}] must be a JSON object.")
                    merged = dict(item)
                    if _extract_raw_tag(merged) is None and parent_tag is not None:
                        merged["os_tag"] = parent_tag
                    out.append(merged)
                return out
            return [parsed]
        raise InputFormatError(f"{path}: JSON root must be object or array.")
    raise InputFormatError(f"Unsupported extension {suffix!r}; expected .json or .jsonl.")


def compute_delta_and_speedup(win11_value: float, linux_value: float, *, higher_is_better: bool) -> tuple[float, float]:
    if not (math.isfinite(win11_value) and math.isfinite(linux_value)) or win11_value <= 0.0 or linux_value <= 0.0:
        raise ValueError("win11_value and linux_value must be finite and > 0.")
    if higher_is_better:
        return ((linux_value - win11_value) / win11_value) * 100.0, linux_value / win11_value
    return ((win11_value - linux_value) / win11_value) * 100.0, win11_value / linux_value


def format_delta(delta_pct: float | None) -> str:
    if delta_pct is None:
        return "—"
    return "+0.00%" if abs(delta_pct) < 0.005 else f"{delta_pct:+.2f}%"


def format_speedup(speedup: float | None) -> str:
    return "—" if speedup is None else f"{speedup:.2f}x"


def build_comparison(observations: Mapping[str, LinuxObservation]) -> tuple[list[ComparisonRow], dict[str, Any]]:
    rows: list[ComparisonRow] = []
    speedups: list[float] = []
    faster = slower = ties = 0
    for key, anchor in WIN11_BASELINE_ANCHORS.items():
        obs = observations.get(key)
        if obs is None:
            rows.append(ComparisonRow(anchor.key, anchor.unit, anchor.higher_is_better, anchor.value, None, None, None, None, anchor.note, ""))
            continue
        delta_pct, speedup = compute_delta_and_speedup(anchor.value, obs.value, higher_is_better=anchor.higher_is_better)
        speedups.append(speedup)
        if abs(delta_pct) < 0.005:
            ties += 1
        elif delta_pct > 0:
            faster += 1
        else:
            slower += 1
        rows.append(ComparisonRow(anchor.key, anchor.unit, anchor.higher_is_better, anchor.value, obs.value, obs.os_tag, delta_pct, speedup, anchor.note, obs.note))
    geomean = math.exp(sum(math.log(s) for s in speedups) / len(speedups)) if speedups else None
    summary = {
        "total_anchors": len(WIN11_BASELINE_ANCHORS),
        "matched_metrics": len(speedups),
        "missing_metrics": len(WIN11_BASELINE_ANCHORS) - len(speedups),
        "linux_faster": faster,
        "linux_slower": slower,
        "ties": ties,
        "geomean_speedup": round(geomean, 4) if geomean is not None else None,
        "geomean_speedup_formatted": format_speedup(geomean),
    }
    return rows, summary


def render_markdown(rows: Sequence[ComparisonRow], summary: Mapping[str, Any], *, linux_tags: Sequence[str], source_label: str, dry_run: bool, report_date: str) -> str:
    tag_disp = ", ".join(linux_tags) if linux_tags else "none"
    suffix = " (DRY-RUN SAMPLE)" if dry_run else ""
    lines = [
        f"## Dual-OS A/B Comparison: {tag_disp} vs {WIN11_OS_TAG}{suffix}",
        "",
        f"- **Report Date**: `{report_date}`",
        f"- **Win11 Baseline Provenance**: `{WIN11_OS_TAG}` verified `2026-12-07` (`{WIN11_PROVENANCE['env']}`)",
        f"- **Linux Tag(s)**: `{tag_disp}` (source: `{source_label}`)",
        f"- **Geomean Speedup**: **{summary['geomean_speedup_formatted']}** ({summary['matched_metrics']}/{summary['total_anchors']} anchors)",
        "",
        f"| Metric | Unit | {WIN11_OS_TAG} (`2026-12-07`) | Linux Measured | Delta | Speedup | Notes |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in rows:
        dec = 3 if r.unit == "ms/round" else 2
        lin = f"{r.linux_value:.{dec}f} `{r.linux_os_tag}`" if r.linux_value is not None else "—"
        raw_notes = "; ".join(p for p in (f"Win11: {r.win11_note}" if r.win11_note else "", f"Linux: {r.linux_note}" if r.linux_note else "") if p) or "—"
        notes = raw_notes.replace("|", "\\|").replace("\r", " ").replace("\n", " ")
        lines.append(f"| `{r.metric}` | {r.unit} | {r.win11_value:.{dec}f} | {lin} | {format_delta(r.delta_pct)} | {format_speedup(r.speedup)} | {notes} |")
    return "\n".join(lines) + "\n"


def render_json(rows: Sequence[ComparisonRow], summary: Mapping[str, Any], *, linux_tags: Sequence[str], source_label: str, dry_run: bool, report_date: str, unmatched: Mapping[str, float]) -> str:
    payload = {
        "report_date": report_date,
        "dry_run": dry_run,
        "source": source_label,
        "win11_provenance": dict(WIN11_PROVENANCE),
        "linux_os_tags": list(linux_tags),
        "summary": dict(summary),
        "comparisons": [
            {
                "metric": r.metric,
                "unit": r.unit,
                "higher_is_better": r.higher_is_better,
                "win11_os_tag": WIN11_OS_TAG,
                "win11_date": "2026-12-07",
                "win11_value": r.win11_value,
                "linux_os_tag": r.linux_os_tag,
                "linux_value": r.linux_value,
                "delta_pct": round(r.delta_pct, 4) if r.delta_pct is not None else None,
                "speedup": round(r.speedup, 4) if r.speedup is not None else None,
            }
            for r in rows
        ],
        "unmatched_metrics": dict(unmatched),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compare Linux ROCm 10.2 vs Win11 2026-12-07 baseline anchors.")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--input", type=Path, help="Linux benchmark records (.jsonl or .json)")
    g.add_argument("--dry-run", action="store_true", help="Run with realistic sample Linux headless metrics")
    p.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p.add_argument("--allow-untagged", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        raw_records = build_dry_run_records() if args.dry_run else load_input_file(args.input)
        source_label = "dry-run" if args.dry_run else str(args.input)
        observations, tags, unmatched = normalize_records(raw_records, allow_untagged=args.allow_untagged)
        rows, summary = build_comparison(observations)
        today = date.today().isoformat()
        if args.format == "json":
            sys.stdout.write(render_json(rows, summary, linux_tags=tags, source_label=source_label, dry_run=args.dry_run, report_date=today, unmatched=unmatched))
        else:
            sys.stdout.write(render_markdown(rows, summary, linux_tags=tags, source_label=source_label, dry_run=args.dry_run, report_date=today))
        return 0
    except TagValidationError as exc:
        sys.stderr.write(f"[TAG ERROR] {exc}\n")
        return 2
    except InputFormatError as exc:
        sys.stderr.write(f"[INPUT ERROR] {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
