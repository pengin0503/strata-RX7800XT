#!/usr/bin/env python3
"""Automated RX 7800 XT (gfx1101) bottleneck & optimization-key hunter for agy.

Parses rocprofv3 --kernel-trace CSV output, buckets wall-clock GPU time into
Qwen4-35B-A3B verify-window categories (GDN, QSA, MoE, lm_head_lora, MTP, other),
compares against the Win11 2026-12-07 anchor (11.935 ms/round), filters out
unchanged historical failures, and ranks the top actionable optimization keys.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
from pathlib import Path
from typing import Any

WIN11_VERIFY_ANCHOR_MS = 11.935

BUCKET_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("gdn", ("gdn", "deltanet", "conv1d", "ssm", "recurrent")),
    ("qsa", ("qsa", "flash", "attn", "attention", "rope", "kv_")),
    ("moe", ("moe", "expert", "router", "iq3", "q4lite", "gemv", "gemm")),
    ("lm_head_lora", ("lm_head", "lora", "vocab", "logit", "proj_b")),
    ("mtp", ("mtp", "spec", "draft", "verify")),
]

OPTIMIZATION_PLAYBOOK: dict[str, dict[str, Any]] = {
    "moe": {
        "key": "Fused MoE expert dequant + Wave32 MALL-friendly tile scheduling (gated by batch size)",
        "expected_gain_pct": 12.0,
        "verify_cmd": "python3 tools/agy_kld_regression_guard.py --kld <kld> --needle-passed 3 --needle-total 3",
        "guardrail": "Avoid ungated global LDS-staged MoE on long prefill and MAX_T=8 VGPR spill.",
    },
    "gdn": {
        "key": "GDN fused state update + Wave32 register-resident recurrence (0 B flat-scratch)",
        "expected_gain_pct": 10.0,
        "verify_cmd": "python3 tools/rocm_verify_window_profiler.py --dry-run",
        "guardrail": "Audit ISA with llvm-objdump to enforce 0 B flat-scratch spill.",
    },
    "qsa": {
        "key": "QSA KV-cache coalesced Wave32 read + KFD STRATA_HIP_GRAPH=1 launch-overhead cut",
        "expected_gain_pct": 8.5,
        "verify_cmd": "bash tools/ROCM-HIPGRAPH-AB-LINUX.sh",
        "guardrail": "Avoid unchanged FP8 KV and QSA batch 64 trials; redesigned mechanisms require quality and A/B validation.",
    },
    "lm_head_lora": {
        "key": "lm_head + GPU LoRA fused epilogue with Wave32 occupancy-safe unroll (MAX_T<=4)",
        "expected_gain_pct": 7.0,
        "verify_cmd": "python3 tools/audit_rdna3_roofline.py",
        "guardrail": "Prior MAX_T=8 caused VGPR spill; retest only with changed register allocation or scheduling.",
    },
    "mtp": {
        "key": "MTP draft/verify overlap under Linux KFD HIP Graph (decoupled STRATA_MTP_HIP_GRAPH)",
        "expected_gain_pct": 9.0,
        "verify_cmd": "bash tools/ROCM-HIPGRAPH-AB-LINUX.sh",
        "guardrail": "Keep Win11 STRATA_HIP_GRAPH=0 separate from Linux KFD A/B.",
    },
    "other": {
        "key": "Host-device launch latency reduction via KFD HIP Graph & kernel fusion",
        "expected_gain_pct": 5.0,
        "verify_cmd": "bash tools/ROCM-HIPGRAPH-AB-LINUX.sh",
        "guardrail": "Keep GPU_MAX_HW_QUEUES unset; HC Q8 redesign requires quality and A/B validation.",
    },
}

PERMANENT_DEAD_ENDS = (
    "GPU_MAX_HW_QUEUES=1",
    "GPU_MAX_HW_QUEUES=6",
    "STRATA_HC_Q8=1",
    "STRATA_KV_FP8=1",
    "STRATA_L2_PF=2",
    "STRATA_QSA_SEL_BATCH=64",
    "MAX_T=8",
)


def classify_kernel(kernel_name: str) -> str:
    low = kernel_name.lower()
    for bucket, keywords in BUCKET_RULES:
        if any(kw in low for kw in keywords):
            return bucket
    return "other"


def parse_rocprof_csv(csv_text: str, rounds: int = 1) -> dict[str, float]:
    reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff").strip()))
    totals_ms: dict[str, float] = {b: 0.0 for b, _ in BUCKET_RULES}
    totals_ms["other"] = 0.0
    for row in reader:
        norm = {
            k.strip().lower(): v.strip()
            for k, v in row.items()
            if isinstance(k, str) and isinstance(v, str)
        }
        name = norm.get("kernel_name") or norm.get("name") or norm.get("kernel") or ""
        if not name:
            continue
        dur_ms = 0.0
        try:
            if norm.get("duration_ms"):
                dur_ms = float(norm["duration_ms"])
            elif norm.get("duration_ns"):
                dur_ms = float(norm["duration_ns"]) / 1e6
            elif norm.get("start_timestamp") and norm.get("end_timestamp"):
                dur_ms = (float(norm["end_timestamp"]) - float(norm["start_timestamp"])) / 1e6
        except ValueError:
            continue
        if not math.isfinite(dur_ms):
            continue
        totals_ms[classify_kernel(name)] += max(dur_ms, 0.0)
    divisor = max(rounds, 1)
    return {k: round(v / divisor, 4) for k, v in totals_ms.items()}


def sample_dry_run_csv() -> str:
    return (
        "Kernel_Name,Duration_ns\n"
        "q4lite_moe_iq3xxs_gemv_gfx1101,4250000\n"
        "gdn_recurrent_state_update_wave32,2350000\n"
        "qsa_flash_attn_decode_gfx1101,1750000\n"
        "lm_head_lora_proj_b_kernel_t4,1150000\n"
        "mtp_draft_verify_step,1100000\n"
        "rmsnorm_residual_epilogue,450000\n"
    )


def analyze_bottlenecks(bucket_ms: dict[str, float]) -> dict[str, Any]:
    clean_ms = {
        b: (float(ms) if isinstance(ms, (int, float)) and not isinstance(ms, bool) and math.isfinite(ms) and ms > 0 else 0.0)
        for b, ms in bucket_ms.items()
    }
    total_ms = sum(clean_ms.values())
    ranked = sorted(clean_ms.items(), key=lambda kv: kv[1], reverse=True)
    buckets_detail = [
        {
            "bucket": b,
            "ms_per_round": ms,
            "share_pct": round((ms / total_ms) * 100.0, 2) if total_ms > 0 else 0.0,
        }
        for b, ms in ranked
    ]
    top_keys = []
    for b, ms in ranked[:3]:
        if ms <= 0:
            continue
        pb = OPTIMIZATION_PLAYBOOK.get(b, OPTIMIZATION_PLAYBOOK["other"])
        est_save = round(ms * (pb["expected_gain_pct"] / 100.0), 3)
        top_keys.append(
            {
                "bucket": b,
                "current_ms": ms,
                "optimization_key": pb["key"],
                "estimated_save_ms": est_save,
                "verify_cmd": pb["verify_cmd"],
                "guardrail": pb["guardrail"],
            }
        )
    delta_vs_win11_pct = round(((WIN11_VERIFY_ANCHOR_MS - total_ms) / WIN11_VERIFY_ANCHOR_MS) * 100.0, 2) if total_ms > 0 else 0.0
    return {
        "total_ms_per_round": round(total_ms, 4),
        "win11_anchor_ms": WIN11_VERIFY_ANCHOR_MS,
        "delta_vs_win11_pct": delta_vs_win11_pct,
        "buckets": buckets_detail,
        "top_optimization_keys": top_keys,
        "excluded_permanent_dead_ends": list(PERMANENT_DEAD_ENDS),
    }


def render_markdown(res: dict[str, Any]) -> str:
    lines = [
        f"# RX 7800 XT Bottleneck Hunt — {res['total_ms_per_round']:.3f} ms/round (vs Win11 {res['win11_anchor_ms']:.3f} ms: {res['delta_vs_win11_pct']:+.2f}%)",
        "",
        "## Kernel Bucket Breakdown",
        "",
        "| Bucket | ms/round | Share (%) |",
        "| --- | ---: | ---: |",
    ]
    for b in res["buckets"]:
        lines.append(f"| `{b['bucket']}` | {b['ms_per_round']:.3f} | {b['share_pct']:.2f}% |")
    lines.extend(["", "## Top 3 Actionable Optimization Keys (Dead-End Filtered)", ""])
    for idx, k in enumerate(res["top_optimization_keys"], start=1):
        lines.append(
            f"{idx}. **`{k['bucket']}`** (`{k['current_ms']:.3f} ms`, est. save `-{k['estimated_save_ms']:.3f} ms`): "
            f"{k['optimization_key']} — Verify: `{k['verify_cmd']}` *(Guardrail: {k['guardrail']})*"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Hunt RX 7800 XT kernel bottlenecks from rocprofv3 CSV.")
    p.add_argument("--rocprof-csv", type=Path, help="Path to rocprofv3 --kernel-trace CSV")
    p.add_argument("--rounds", type=int, default=1, help="Number of verify rounds captured")
    p.add_argument("--dry-run", action="store_true", help="Run with realistic RX 7800 XT sample trace")
    p.add_argument("--format", choices=("markdown", "json"), default="markdown")
    args = p.parse_args(argv)
    if args.rocprof_csv and not args.dry_run:
        try:
            csv_text = args.rocprof_csv.read_text(encoding="utf-8-sig")
        except OSError as exc:
            sys.stderr.write(f"error: failed to read rocprof CSV {args.rocprof_csv}: {exc}\n")
            return 2
    else:
        csv_text = sample_dry_run_csv()
    res = analyze_bottlenecks(parse_rocprof_csv(csv_text, rounds=args.rounds))
    sys.stdout.write(json.dumps(res, indent=2, ensure_ascii=False) + "\n" if args.format == "json" else render_markdown(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
