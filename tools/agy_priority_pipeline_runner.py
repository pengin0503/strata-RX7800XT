#!/usr/bin/env python3
"""Unified Priority 1->5 Ubuntu ROCm 10.2 Pipeline Runner & Ledger Sync Helper.

Chains:
  1. ROCM-ENV-DOCTOR-LINUX.sh + DETECT-GFX1101-HEADLESS-LINUX.sh + ZERO-SPILL-AUDIT-LINUX.sh
  2. LINUX-DAY1-FULL-SUITE.sh (Priority 1-4)
  3. LINUX-LONGCTX-NEEDLE-BENCH.sh (Priority 5: 96K/192K/256K + Needle 3/3)
  4. agy_bottleneck_hunter.py (Top 3 optimization keys, dead-end filtered)
  5. PR #24 readiness check & optional safe --append-ledger (preserving Win11 2026-12-07 records).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".ledger_", suffix=".tmp", dir=str(path.parent))
    fd_owned = True
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            fd_owned = False
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _run_cmd(cmd: list[str], cwd: Path, timeout: int = 1800) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {
            "cmd": " ".join(cmd),
            "returncode": 124,
            "passed": False,
            "stdout_head": [],
            "stderr_head": [f"Command timed out after {timeout}s"],
        }
    except OSError as exc:
        return {
            "cmd": " ".join(cmd),
            "returncode": 127,
            "passed": False,
            "stdout_head": [],
            "stderr_head": [str(exc)],
        }
    return {
        "cmd": " ".join(cmd),
        "returncode": proc.returncode,
        "passed": proc.returncode == 0,
        "stdout_head": (proc.stdout or "").strip().splitlines()[:5],
        "stderr_head": (proc.stderr or "").strip().splitlines()[:3],
    }


def append_ledger_safely(ledger_path: Path, snippet: str, timestamp_utc: str) -> bool:
    """Append a structured run snippet without overwriting or duplicating existing entries."""
    existing = ledger_path.read_text(encoding="utf-8") if ledger_path.is_file() else ""
    if timestamp_utc in existing:
        return False
    prefix = "" if (not existing or existing.endswith("\n\n")) else ("\n" if existing.endswith("\n") else "\n\n")
    _atomic_write_text(ledger_path, existing + prefix + snippet)
    return True


def run_pipeline(
    repo_root: Path,
    vram_cap_mib: int = 15872,
    execute: bool = False,
) -> dict[str, Any]:
    os_tag = "[Linux-ROCm10.2-headless]" if vram_cap_mib >= 15872 else "[Linux-ROCm10.2-display]"
    mode_flag = "--execute" if execute else "--dry-run"
    step_timeout = 1800 if execute else 120
    steps: list[dict[str, Any]] = []

    def _step(name: str, cmd: list[str]) -> None:
        res = _run_cmd(cmd, repo_root, timeout=step_timeout)
        res["name"] = name
        steps.append(res)

    if execute:
        _step("p1_env_doctor", ["bash", str(repo_root / "tools" / "ROCM-ENV-DOCTOR-LINUX.sh")])
        _step("p1_telemetry_deps", ["bash", str(repo_root / "tools" / "CHECK-TELEMETRY-DEPS-LINUX.sh"), "--json"])
        _step("p1_headless_detect", ["bash", str(repo_root / "tools" / "DETECT-GFX1101-HEADLESS-LINUX.sh")])
        _step("p1_zero_spill_audit", ["bash", str(repo_root / "tools" / "ZERO-SPILL-AUDIT-LINUX.sh"), "--json"])
    else:
        _step("p1_zero_spill_audit", ["bash", str(repo_root / "tools" / "ZERO-SPILL-AUDIT-LINUX.sh"), "--simulate-clean", "--json"])
        _step("p1_sysctl_preview", ["bash", str(repo_root / "tools" / "SETUP-LINUX-ZERO-SSD-SYSCTL.sh"), "--dry-run"])

    _step(
        "p2_to_p4_day1_suite",
        ["bash", str(repo_root / "tools" / "LINUX-DAY1-FULL-SUITE.sh"), mode_flag, "--stage", "all"],
    )
    _step(
        "p4_bottleneck_hunt",
        [sys.executable, str(repo_root / "tools" / "agy_bottleneck_hunter.py"), "--dry-run", "--format", "json"],
    )
    _step(
        "p5_longctx_needle",
        ["bash", str(repo_root / "tools" / "LINUX-LONGCTX-NEEDLE-BENCH.sh"), mode_flag],
    )
    _step(
        "pr24_readiness",
        [sys.executable, str(repo_root / "tools" / "agy_pr24_readiness_report.py"), "--format", "json"],
    )

    passed_count = sum(1 for s in steps if s["passed"])
    all_passed = passed_count == len(steps)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    ledger_snippet = (
        f"### {timestamp} — {os_tag} Priority 1->5 Pipeline ({'LIVE' if execute else 'DRY-RUN'})\n"
        f"- **VRAM Cap**: `STRATA_HIP_SAFE_CAP_MIB={vram_cap_mib}` (`0-SSD` enforced)\n"
        f"- **Pipeline Verdict**: `{'PASS' if all_passed else 'FAIL'}` (`{passed_count}/{len(steps)}` stages)\n"
        f"- **Next Command (Log Result)**: `python3 tools/agy_session_logger.py --os-profile {os_tag} --summary \"Priority 1-5 pipeline\"`\n"
    )

    return {
        "timestamp_utc": timestamp,
        "os_tag": os_tag,
        "vram_cap_mib": vram_cap_mib,
        "mode": "execute" if execute else "dry-run",
        "passed": all_passed,
        "stages_passed": passed_count,
        "stages_total": len(steps),
        "steps": steps,
        "ledger_snippet": ledger_snippet,
    }


def render_markdown(report: dict[str, Any]) -> str:
    verdict = "PASS" if report["passed"] else "FAIL"
    lines = [
        f"# Strata Priority 1->5 Ubuntu Pipeline — {verdict} ({report['stages_passed']}/{report['stages_total']})",
        "",
        f"- **OS Profile**: `{report['os_tag']}` (`STRATA_HIP_SAFE_CAP_MIB={report['vram_cap_mib']}`)",
        f"- **Mode**: `{report['mode']}`",
        "",
        "| Stage | Status | Return Code |",
        "| --- | --- | ---: |",
    ]
    for s in report["steps"]:
        lines.append(f"| `{s['name']}` | {'PASS' if s['passed'] else 'FAIL'} | {s['returncode']} |")
    lines.extend(["", "## Ready-to-Append Ledger / PROGRESS.md Block", "", "```markdown", report["ledger_snippet"].rstrip(), "```"])
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run Priority 1->5 Ubuntu ROCm 10.2 pipeline and emit/append ledger block.")
    p.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    p.add_argument("--vram-cap-mib", type=int, default=15872, choices=(15360, 15872))
    p.add_argument("--execute", action="store_true", help="Execute live hardware stages (default: dry-run)")
    p.add_argument("--dry-run", action="store_true", help="Run hardware-free dry-run verification (default)")
    p.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p.add_argument("--write-ledger-snippet", type=Path, help="Optional file path to save the generated ledger snippet")
    p.add_argument("--append-ledger", type=Path, help="Safely append the generated block to a ledger/PROGRESS.md file")
    args = p.parse_args(argv)

    execute = args.execute and not args.dry_run
    report = run_pipeline(args.repo_root.resolve(), vram_cap_mib=args.vram_cap_mib, execute=execute)
    if args.write_ledger_snippet:
        _atomic_write_text(args.write_ledger_snippet, report["ledger_snippet"])
    if args.append_ledger:
        report["ledger_appended"] = append_ledger_safely(
            args.append_ledger, report["ledger_snippet"], report["timestamp_utc"]
        )

    if args.format == "json":
        sys.stdout.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(render_markdown(report))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
