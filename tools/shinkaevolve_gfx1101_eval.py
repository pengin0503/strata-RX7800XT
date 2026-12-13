#!/usr/bin/env python3
"""Phase Y: Closed-Loop 5-Stage HIP Kernel Evaluator for ShinkaEvolve / OpenEvolve on RX 7800 XT (gfx1101).

Implements the research-verified 5-stage fail-fast gate for overnight autonomous kernel evolution:
  Stage 1: hipcc -O3 --offload-arch=gfx1101 -mno-wavefrontsize64 -Rpass-analysis=kernel-resource-usage --save-temps
  Stage 2: Zero-Spill Audit (.vgpr_spill_count == 0, .sgpr_spill_count == 0, ScratchSize == 0) + Anti-Cheat AST filter
  Stage 3: Multi-shape numerical & KLD correctness gate (via user-supplied test harness binary)
  Stage 4: Cache-flushed serial microsecond benchmark (median + CV variance penalty)
  Stage 5: MAP-Elites behavioral descriptor output (vgpr_bin, lds_bin, fitness, diagnostics)

Designed for single-GPU time-division loops (run with max_evaluation_jobs=1 during GPU phase).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

FORBIDDEN_PATTERNS = [
    r"\brocblas_",
    r"\bhipblas",
    r"\bstd::thread\b",
    r"\bpthread_create\b",
    r"\b#pragma\s+omp\b",
]


def parse_amdhsa_metadata(work_dir: Path) -> list[dict[str, Any]]:
    kernels: list[dict[str, Any]] = []
    asm_files = list(work_dir.glob("*gfx1101*.s")) or list(work_dir.glob("*.s"))
    for asm in asm_files:
        text = asm.read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r"\.name:\s+([^\r\n]+)[\s\S]*?(?=\.name:|\Z)", text):
            blk = m.group(0)
            def _int(key: str) -> int:
                hit = re.search(rf"\.{key}:\s+(\d+)", blk)
                return int(hit.group(1)) if hit else 0
            kernels.append({
                "name": m.group(1).strip(),
                "vgpr": _int("vgpr_count"),
                "sgpr": _int("sgpr_count"),
                "vgpr_spill": _int("vgpr_spill_count"),
                "sgpr_spill": _int("sgpr_spill_count"),
                "lds_bytes": _int("group_segment_fixed_size"),
                "scratch_bytes": _int("private_segment_fixed_size"),
            })
    return kernels


def vgpr_bin(v: int) -> int:
    if v <= 32:
        return 0
    if v <= 64:
        return 1
    if v <= 96:
        return 2
    return 3


def lds_bin(b: int) -> int:
    if b == 0:
        return 0
    if b <= 16384:
        return 1
    if b <= 32768:
        return 2
    return 3


def evaluate_candidate(
    candidate_hip: Path,
    harness_cpp: Path | None,
    baseline_us: float,
    hipcc: str = "hipcc",
    max_vgpr: int = 128,
    max_lds: int = 65536,
    cv_penalty: float = 0.25,
) -> dict[str, Any]:
    if (isinstance(baseline_us, bool) or not isinstance(baseline_us, (int, float))
            or not math.isfinite(baseline_us) or baseline_us <= 0.0):
        return {
            "combined_score": 0.0,
            "stage": "invalid_config",
            "error": f"baseline_us must be finite and > 0, got {baseline_us!r}",
        }
    if (isinstance(cv_penalty, bool) or not isinstance(cv_penalty, (int, float))
            or not math.isfinite(cv_penalty) or cv_penalty < 0.0):
        return {
            "combined_score": 0.0,
            "stage": "invalid_config",
            "error": f"cv_penalty must be finite and >= 0, got {cv_penalty!r}",
        }

    src = candidate_hip.read_text(encoding="utf-8", errors="replace")

    for pat in FORBIDDEN_PATTERNS:
        if re.search(pat, src):
            return {
                "combined_score": 0.0,
                "stage": "anti_cheat",
                "error": f"Forbidden pattern detected: {pat}",
            }

    work_dir = Path(tempfile.mkdtemp(prefix="shinka_gfx1101_"))
    try:
        out_bin = work_dir / ("bench.exe" if os.name == "nt" else "bench")
        cmd = [
            hipcc,
            "-O3",
            "--offload-arch=gfx1101",
            "-mno-wavefrontsize64",
            "-Rpass-analysis=kernel-resource-usage",
            "--save-temps",
            str(candidate_hip.resolve()),
        ]
        if harness_cpp is not None:
            cmd.append(str(harness_cpp.resolve()))
            cmd.extend(["-o", str(out_bin)])
        else:
            cmd.extend(["-c", "-o", str(work_dir / "candidate.o")])

        env = os.environ.copy()
        env.setdefault("HIP_VISIBLE_DEVICES", "0")
        env["GPU_MAX_HW_QUEUES"] = "1"
        env["PAL_ALWAYS_RESIDENT"] = "1"
        env["HIP_FORCE_DEV_KERNARG"] = "1"

        try:
            proc = subprocess.run(
                cmd, cwd=work_dir, env=env, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=180,
            )
        except subprocess.TimeoutExpired:
            return {
                "combined_score": 0.0,
                "stage": "compile_timeout",
                "error": "hipcc compilation timed out after 180s",
            }
        except OSError as exc:
            return {
                "combined_score": 0.0,
                "stage": "compile",
                "error": f"Failed to invoke {hipcc}: {exc}",
            }

        if proc.returncode != 0:
            return {
                "combined_score": 0.0,
                "stage": "compile",
                "error": (proc.stderr or proc.stdout)[-4000:],
            }

        kernels = parse_amdhsa_metadata(work_dir)
        for k in kernels:
            if k["vgpr_spill"] > 0 or k["sgpr_spill"] > 0 or k["scratch_bytes"] > 0:
                return {
                    "combined_score": 0.0,
                    "stage": "zero_spill_audit",
                    "kernels": kernels,
                    "error": f"Spill/scratch violation in {k['name']}: {k}",
                }
            if k["vgpr"] > max_vgpr or k["lds_bytes"] > max_lds:
                return {
                    "combined_score": 0.0,
                    "stage": "resource_limit",
                    "kernels": kernels,
                    "error": f"Resource limit exceeded in {k['name']}: {k}",
                }

        peak_vgpr = max((k["vgpr"] for k in kernels), default=0)
        peak_lds = max((k["lds_bytes"] for k in kernels), default=0)

        if harness_cpp is None:
            return {
                "combined_score": 1.0,
                "stage": "compile_and_audit_only",
                "kernels": kernels,
                "map_elites": {"vgpr_bin": vgpr_bin(peak_vgpr), "lds_bin": lds_bin(peak_lds)},
            }

        try:
            run_proc = subprocess.run(
                [str(out_bin)], cwd=work_dir, env=env, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=120,
            )
        except subprocess.TimeoutExpired:
            return {
                "combined_score": 0.0,
                "stage": "runtime_timeout",
                "kernels": kernels,
                "error": "Benchmark harness timed out after 120s",
            }
        except OSError as exc:
            return {
                "combined_score": 0.0,
                "stage": "runtime_error",
                "kernels": kernels,
                "error": f"Failed to execute benchmark harness: {exc}",
            }

        if run_proc.returncode != 0:
            return {
                "combined_score": 0.0,
                "stage": "runtime_error",
                "kernels": kernels,
                "error": (run_proc.stderr or run_proc.stdout)[-2000:],
            }

        stdout_lines = [ln for ln in (run_proc.stdout or "").strip().splitlines() if ln.strip()]
        if not stdout_lines:
            return {
                "combined_score": 0.0,
                "stage": "metrics_parse",
                "kernels": kernels,
                "error": "Benchmark harness produced empty stdout",
            }
        try:
            metrics = json.loads(stdout_lines[-1])
        except (json.JSONDecodeError, TypeError) as exc:
            return {
                "combined_score": 0.0,
                "stage": "metrics_parse",
                "kernels": kernels,
                "error": f"Invalid JSON metrics line: {exc}",
            }
        if not isinstance(metrics, dict) or metrics.get("correct") is not True:
            return {
                "combined_score": 0.0,
                "stage": "correctness",
                "metrics": metrics,
                "kernels": kernels,
            }

        try:
            raw_median = metrics["median_us"]
            raw_cv = metrics.get("cv", 0.0)
            if isinstance(raw_median, bool) or isinstance(raw_cv, bool):
                raise TypeError("boolean metric value is not allowed")
            median_us = float(raw_median)
            cv = float(raw_cv)
        except (KeyError, TypeError, ValueError) as exc:
            return {
                "combined_score": 0.0,
                "stage": "metrics_invalid",
                "metrics": metrics,
                "kernels": kernels,
                "error": f"Missing or non-numeric timing metrics: {exc}",
            }
        if not (math.isfinite(median_us) and median_us > 0.0 and math.isfinite(cv) and cv >= 0.0):
            return {
                "combined_score": 0.0,
                "stage": "metrics_invalid",
                "metrics": metrics,
                "kernels": kernels,
                "error": f"Non-finite or invalid metrics: median_us={median_us}, cv={cv}",
            }

        speedup = baseline_us / max(median_us, 1e-3)
        fitness = max(0.0, speedup - cv_penalty * cv)

        return {
            "combined_score": round(fitness, 6),
            "speedup": round(speedup, 4),
            "median_us": median_us,
            "cv": cv,
            "metrics": metrics,
            "kernels": kernels,
            "map_elites": {"vgpr_bin": vgpr_bin(peak_vgpr), "lds_bin": lds_bin(peak_lds)},
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def main() -> None:
    p = argparse.ArgumentParser(description="5-stage gfx1101 HIP kernel evaluator for ShinkaEvolve/OpenEvolve")
    p.add_argument("candidate_hip", type=Path)
    p.add_argument("--harness-cpp", type=Path, default=None)
    p.add_argument("--baseline-us", type=float, default=100.0)
    p.add_argument("--hipcc", default="hipcc")
    args = p.parse_args()
    res = evaluate_candidate(args.candidate_hip, args.harness_cpp, args.baseline_us, args.hipcc)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
