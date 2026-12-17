#!/usr/bin/env python3
"""One-command physical-machine sprint orchestrator for single AMD Radeon RX 7800 XT.

Target hardware:
  - Single AMD Radeon RX 7800 XT (gfx1101)
  - Ubuntu 24.04.5 LTS / ROCm 10.2

Orchestrates the full verify -> sprint build -> 1/10th-time A/B benchmark loop:
  Stage 1 (CI)     : python3 tools/ci_hardware_free_all.py --changed-only
  Stage 2 (Build)  : cmake --preset <preset> -S engine
                     cmake --build --preset <preset>
                     (resolves engine/build/<preset>/strata)
  Stage 3 (Bench)  : python3 tools/bench_rx7800xt_upstream_optin_ab.py
                     --model ... --engine ... --sprint ...
  Stage 4 (Summary): compact wall-time breakdown per stage + A/B verdict table

Pure Python standard library only.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, TextIO, Tuple

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from bench_rx7800xt_upstream_optin_ab import (  # noqa: E402
    PRESET_ARMS,
    SCHEMA_VERSION,
    format_ab_verdict_table as _format_ab_verdict_table,
    load_json_dict as load_ab_report,
)

PRESET_MAP: Dict[str, str] = {
    "sprint": "hip-linux-gfx1101-zen5-sprint",
    "release": "hip-linux-gfx1101-zen5-release",
}

PRESET_ARMS_CHOICES: Tuple[str, ...] = tuple(k for k in ("sprint", "r47", "all") if k in PRESET_ARMS)
DEFAULT_PRESET = "sprint"
DEFAULT_PRESET_ARMS = "sprint"
DEFAULT_OUT_JSON = "/tmp/rx7800xt_sprint_ab.json"

STAGE_LABELS: Dict[str, str] = {
    "ci": "Stage 1: Hardware-Free CI (--changed-only)",
    "build_configure": "Stage 2a: CMake Configure",
    "build_compile": "Stage 2b: CMake Build",
    "bench": "Stage 3: 1/10th-Time Paired A/B Bench",
}

RunnerFn = Callable[[Sequence[str], Path], int]


@dataclass(frozen=True)
class StageStep:
    """Single executable command within the sprint pipeline."""

    stage_id: str
    label: str
    command: Tuple[str, ...]
    cwd: Path


@dataclass(frozen=True)
class StageResult:
    """Execution outcome and wall-time for one stage."""

    stage_id: str
    label: str
    status: str  # PASS | FAIL | SKIPPED | DRY_RUN
    returncode: Optional[int]
    elapsed_s: float
    command: Tuple[str, ...] = ()
    cwd: Optional[Path] = None


def default_repo_root() -> Path:
    """Return the repository root (parent of tools/)."""
    return Path(__file__).resolve().parent.parent


def resolve_cmake_preset(preset: str) -> str:
    """Map CLI --preset choice ('sprint' | 'release') to its CMake preset name."""
    if preset not in PRESET_MAP:
        valid = ", ".join(sorted(PRESET_MAP))
        raise ValueError(f"Unsupported preset {preset!r}; expected one of: {valid}")
    return PRESET_MAP[preset]


def resolve_engine_binary(cmake_preset: str) -> str:
    """Return the built Strata binary path for the given CMake preset."""
    return f"engine/build/{cmake_preset}/strata"


def resolve_resume_path(
    resume: Optional[str],
    auto_resume: bool,
    out_json: str,
) -> Tuple[Optional[str], bool]:
    """Resolve the --resume JSON path (explicit --resume wins over --auto-resume)."""
    if resume:
        return resume, False
    if auto_resume and out_json and Path(out_json).is_file():
        return out_json, True
    return None, False


def build_execution_plan(
    *,
    model: Optional[str],
    preset: str = DEFAULT_PRESET,
    skip_ci: bool = False,
    skip_build: bool = False,
    skip_bench: bool = False,
    preset_arms: str = DEFAULT_PRESET_ARMS,
    arms: Optional[str] = None,
    runs: Optional[int] = None,
    resume: Optional[str] = None,
    auto_resume: bool = False,
    baseline_cache: Optional[str] = None,
    screen_min_gain_pct: Optional[float] = None,
    out_json: str = DEFAULT_OUT_JSON,
    engine_override: Optional[str] = None,
    repo_root: Optional[Path] = None,
    python_executable: Optional[str] = None,
) -> Tuple[List[StageStep], List[str], Dict[str, Any]]:
    """Build the ordered execution plan for all non-skipped stages."""
    root = (repo_root or default_repo_root()).resolve()
    py_exe = python_executable or sys.executable
    cmake_preset = resolve_cmake_preset(preset)
    engine_path = engine_override or resolve_engine_binary(cmake_preset)
    resume_path, auto_resumed = resolve_resume_path(resume, auto_resume, out_json)

    steps: List[StageStep] = []
    skipped: List[str] = []

    if skip_ci:
        skipped.append("ci")
    else:
        steps.append(StageStep("ci", STAGE_LABELS["ci"], (py_exe, "tools/ci_hardware_free_all.py", "--changed-only"), root))

    if skip_build:
        skipped.extend(("build_configure", "build_compile"))
    else:
        steps.append(StageStep("build_configure", STAGE_LABELS["build_configure"], ("cmake", "--preset", cmake_preset, "-S", "engine"), root))
        steps.append(StageStep("build_compile", STAGE_LABELS["build_compile"], ("cmake", "--build", "--preset", cmake_preset), root / "engine"))

    if skip_bench:
        skipped.append("bench")
    else:
        bench_cmd: List[str] = [
            py_exe,
            "tools/bench_rx7800xt_upstream_optin_ab.py",
            "--model",
            model or "",
            "--engine",
            engine_path,
            "--sprint",
        ]
        if arms:
            bench_cmd.extend(["--arms", arms])
        else:
            bench_cmd.extend(["--preset-arms", preset_arms])
        if runs is not None:
            bench_cmd.extend(["--runs", str(runs)])
        if resume_path:
            bench_cmd.extend(["--resume", resume_path])
        if baseline_cache:
            bench_cmd.extend(["--baseline-cache", baseline_cache])
        if screen_min_gain_pct is not None:
            bench_cmd.extend(["--screen-min-gain-pct", str(screen_min_gain_pct)])
        bench_cmd.extend(["--out-json", out_json])
        steps.append(StageStep("bench", STAGE_LABELS["bench"], tuple(bench_cmd), root))

    meta: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "preset": preset,
        "cmake_preset": cmake_preset,
        "engine_path": engine_path,
        "out_json": out_json,
        "resume_path": resume_path,
        "auto_resumed": auto_resumed,
        "baseline_cache": baseline_cache,
        "screen_min_gain_pct": screen_min_gain_pct,
        "repo_root": str(root),
    }
    return steps, skipped, meta


def format_command(command: Sequence[str]) -> str:
    """Format a command tuple cleanly for shell display."""
    return shlex.join(command)


def format_dry_run_plan(
    steps: Sequence[StageStep],
    skipped: Sequence[str],
    meta: Mapping[str, Any],
) -> str:
    """Render a readable ordered command plan for --dry-run."""
    lines: List[str] = [
        "[DRY-RUN] RX 7800 XT Single-GPU Sprint Plan (gfx1101 | Ubuntu 24.04.5 LTS | ROCm 10.2)",
        f"  Preset        : {meta['preset']} -> {meta['cmake_preset']}",
        f"  Engine binary : {meta['engine_path']}",
        f"  Out JSON      : {meta['out_json']}",
    ]
    if meta.get("resume_path"):
        suffix = " (auto-detected)" if meta.get("auto_resumed") else ""
        lines.append(f"  Resume JSON   : {meta['resume_path']}{suffix}")
    if meta.get("baseline_cache"):
        lines.append(f"  Baseline Cache: {meta['baseline_cache']}")
    if skipped:
        lines.append(f"  Skipped       : {', '.join(skipped)}")
    lines.append(f"  Planned steps : {len(steps)}")
    if not steps:
        lines.append("  (no commands scheduled; all stages skipped)")
        return "\n".join(lines)

    for idx, step in enumerate(steps, start=1):
        lines.append(f"  [{idx}] {step.label}")
        lines.append(f"      cwd: {step.cwd}")
        lines.append(f"      cmd: {format_command(step.command)}")
    return "\n".join(lines)


def format_summary(
    stage_results: Sequence[StageResult],
    total_elapsed_s: float,
    *,
    ab_report: Optional[Mapping[str, Any]] = None,
    out_json: Optional[str] = None,
) -> str:
    """Format Stage 4 compact wall-time breakdown + optional A/B verdict table."""
    lines: List[str] = [
        "",
        "=== Stage 4: RX 7800 XT Single-GPU Sprint Summary ===",
        f"  {'Stage':<44} | {'Status':<7} | {'Exit':>4} | {'Wall (s)':>9}",
        "  " + "-" * 74,
    ]
    for res in stage_results:
        rc_str = "-" if res.returncode is None else str(res.returncode)
        lines.append(f"  {res.label:<44} | {res.status:<7} | {rc_str:>4} | {res.elapsed_s:>9.2f}")
    lines.append("  " + "-" * 74)
    lines.append(f"  {'Total wall time':<44} | {'':<7} | {'':>4} | {total_elapsed_s:>9.2f}")

    if ab_report is not None:
        table_lines = _format_ab_verdict_table(ab_report)
        if table_lines:
            lines.extend(table_lines)
        elif out_json:
            lines.append(f"\nA/B report loaded from {out_json} (no summary arms table present).")
    elif out_json:
        lines.append(f"\nA/B report: not produced ({out_json})")

    return "\n".join(lines)


def default_subprocess_runner(command: Sequence[str], cwd: Path) -> int:
    """Execute a stage command inheriting stdio and return its exit code."""
    try:
        return int(subprocess.run(list(command), cwd=str(cwd), check=False).returncode)
    except FileNotFoundError as exc:
        print(f"[ERROR] Executable not found: {exc}", file=sys.stderr)
        return 127


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "1-command physical-machine sprint orchestrator for single AMD Radeon RX 7800 XT "
            "(gfx1101, Ubuntu 24.04.5 LTS / ROCm 10.2): CI -> Build -> 1/10th A/B Bench -> Summary."
        )
    )
    parser.add_argument("--model", default=None, help="Path to model file (.mix or .gguf). Required unless --skip-bench is set.")
    parser.add_argument("--preset", choices=tuple(PRESET_MAP.keys()), default=DEFAULT_PRESET, help=f"Build preset profile (default: {DEFAULT_PRESET} -> {PRESET_MAP[DEFAULT_PRESET]}; release -> {PRESET_MAP['release']}).")
    parser.add_argument("--skip-ci", action="store_true", help="Skip Stage 1 (hardware-free CI).")
    parser.add_argument("--skip-build", action="store_true", help="Skip Stage 2 (CMake configure + build).")
    parser.add_argument("--skip-bench", action="store_true", help="Skip Stage 3 (1/10th-time paired A/B benchmark).")
    parser.add_argument("--preset-arms", choices=PRESET_ARMS_CHOICES, default=DEFAULT_PRESET_ARMS, help=f"Arm preset passed to A/B bench (default: {DEFAULT_PRESET_ARMS}).")
    parser.add_argument("--arms", default=None, help="Optional comma-separated arm list override passed to A/B bench.")
    parser.add_argument("--runs", type=int, default=None, help="Optional paired repetition count override passed to A/B bench.")
    parser.add_argument("--resume", default=None, help="Optional existing A/B JSON path to resume from.")
    parser.add_argument("--auto-resume", action="store_true", help="Automatically resume from --out-json if it already exists on disk.")
    parser.add_argument("--baseline-cache", default=None, help="Optional verified baseline cache JSON path forwarded to A/B bench.")
    parser.add_argument("--screen-min-gain-pct", type=float, default=None, help="Optional run-1 adaptive screening gain %% threshold forwarded to A/B bench.")
    parser.add_argument("--out-json", default=DEFAULT_OUT_JSON, help=f"Output JSON report path for Stage 3 A/B bench (default: {DEFAULT_OUT_JSON}).")
    parser.add_argument("--engine", default=None, help="Optional override for the Strata engine binary path (defaults to engine/build/<preset>/strata).")
    parser.add_argument("--dry-run", action="store_true", help="Print the exact ordered command plan without executing and exit 0.")
    return parser


def run_orchestrator(
    args: argparse.Namespace,
    *,
    repo_root: Optional[Path] = None,
    runner: Optional[RunnerFn] = None,
    python_executable: Optional[str] = None,
    out_stream: Optional[TextIO] = None,
) -> int:
    """Execute (or dry-run) the sprint orchestration pipeline."""
    stream = out_stream or sys.stdout
    exec_fn = runner or default_subprocess_runner

    model_path = args.model or ("/path/to/model.mix" if args.dry_run else None)
    steps, skipped, meta = build_execution_plan(
        model=model_path,
        preset=args.preset,
        skip_ci=args.skip_ci,
        skip_build=args.skip_build,
        skip_bench=args.skip_bench,
        preset_arms=args.preset_arms,
        arms=args.arms,
        runs=args.runs,
        resume=args.resume,
        auto_resume=args.auto_resume,
        baseline_cache=args.baseline_cache,
        screen_min_gain_pct=args.screen_min_gain_pct,
        out_json=args.out_json,
        engine_override=args.engine,
        repo_root=repo_root,
        python_executable=python_executable,
    )

    if args.dry_run:
        print(format_dry_run_plan(steps, skipped, meta), file=stream)
        return 0

    steps_by_id = {step.stage_id: step for step in steps}
    results: List[StageResult] = []
    overall_t0 = time.perf_counter()
    final_rc = 0
    bench_ran = False

    for stage_id in ("ci", "build_configure", "build_compile", "bench"):
        if stage_id not in steps_by_id:
            results.append(StageResult(stage_id, STAGE_LABELS[stage_id], "SKIPPED", None, 0.0))
            continue

        step = steps_by_id[stage_id]
        print(f"\n==> {step.label}\n    cwd: {step.cwd}\n    cmd: {format_command(step.command)}", file=stream)
        stream.flush()

        t0 = time.perf_counter()
        rc = exec_fn(step.command, step.cwd)
        elapsed_s = time.perf_counter() - t0
        if stage_id == "bench":
            bench_ran = True

        results.append(StageResult(step.stage_id, step.label, "PASS" if rc == 0 else "FAIL", rc, elapsed_s, step.command, step.cwd))
        if rc != 0:
            final_rc = rc
            break

    total_elapsed_s = time.perf_counter() - overall_t0
    ab_report = load_ab_report(Path(args.out_json)) if bench_ran else None
    print(format_summary(results, total_elapsed_s, ab_report=ab_report, out_json=args.out_json if bench_ran else None), file=stream)
    return final_rc


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    repo_root: Optional[Path] = None,
    runner: Optional[RunnerFn] = None,
    python_executable: Optional[str] = None,
    out_stream: Optional[TextIO] = None,
) -> int:
    """CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.runs is not None and args.runs < 1:
        parser.error("--runs must be >= 1")
    if not args.skip_bench and not args.dry_run and not args.model:
        parser.error("--model is required unless --skip-bench is set")

    return run_orchestrator(
        args,
        repo_root=repo_root,
        runner=runner,
        python_executable=python_executable,
        out_stream=out_stream,
    )


if __name__ == "__main__":
    raise SystemExit(main())
