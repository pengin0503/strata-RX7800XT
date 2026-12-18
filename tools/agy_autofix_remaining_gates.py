#!/usr/bin/env python3
"""Autonomous agy preflight & autofix runner for remaining real-hardware and upstream-CI gates."""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def check_lgplv3_licenses(repo_root: pathlib.Path = REPO_ROOT) -> dict[str, Any]:
    lesser = repo_root / "COPYING.LESSER"
    gpl = repo_root / "COPYING"
    notice = repo_root / "NOTICE"
    ready = lesser.is_file() and gpl.is_file() and notice.is_file()
    return {
        "gate": "lgplv3_licenses",
        "status": "PASS" if ready else "ACTION_REQUIRED",
        "missing": [p.name for p in (lesser, gpl, notice) if not p.is_file()],
        "autofix_cmd": "python3 tools/sync_lgplv3_licenses.py",
    }


def check_composer_ring_wiring(repo_root: pathlib.Path = REPO_ROOT) -> dict[str, Any]:
    composer = repo_root / "app" / "host" / "src" / "components" / "ComposerControls.tsx"
    ring = repo_root / "app" / "host" / "src" / "components" / "rx7800xt" / "Rx7800XtContextRing.tsx"
    if not ring.is_file():
        return {
            "gate": "composer_ring_wiring",
            "status": "ACTION_REQUIRED",
            "reason": "Rx7800XtContextRing.tsx missing",
            "autofix_cmd": "Create Rx7800XtContextRing.tsx first",
        }
    wired = composer.is_file() and "Rx7800XtContextRing" in composer.read_text(encoding="utf-8", errors="ignore")
    return {
        "gate": "composer_ring_wiring",
        "status": "PASS" if wired else "ACTION_REQUIRED",
        "composer_exists": composer.is_file(),
        "autofix_cmd": "Wire Rx7800XtContextRing into app/host/src/components/ComposerControls.tsx and run npm --prefix app/host run typecheck",
    }


def check_upstream_ci_tools(repo_root: pathlib.Path = REPO_ROOT) -> dict[str, Any]:
    has_pytest = shutil.which("pytest") is not None
    has_cmake = shutil.which("cmake") is not None
    return {
        "gate": "upstream_ci_local",
        "status": "READY_TO_DIAGNOSE" if (has_pytest and has_cmake) else "ACTION_REQUIRED",
        "tools": {"pytest": has_pytest, "cmake": has_cmake},
        "autofix_cmd": "pytest terminal/tools/ -q && cmake --preset cpu",
    }


def check_mix_s_hardware_readiness(repo_root: pathlib.Path = REPO_ROOT) -> dict[str, Any]:
    bench = repo_root / "tools" / "BENCH-XESTRATA-MIX-S-AB.sh"
    has_rocm_smi = shutil.which("rocm-smi") is not None
    return {
        "gate": "mix_s_ab_readiness",
        "status": "READY_FOR_REAL_HW" if (bench.is_file() and has_rocm_smi) else "AWAITING_REAL_HW",
        "bench_script_present": bench.is_file(),
        "rocm_smi_present": has_rocm_smi,
        "autofix_cmd": "STRATA_MODEL=<gguf> MIX_S_MODEL=<mix-s> bash tools/BENCH-XESTRATA-MIX-S-AB.sh",
    }


def run_all_checks(repo_root: pathlib.Path = REPO_ROOT) -> dict[str, Any]:
    gates = [
        check_lgplv3_licenses(repo_root),
        check_composer_ring_wiring(repo_root),
        check_upstream_ci_tools(repo_root),
        check_mix_s_hardware_readiness(repo_root),
    ]
    return {
        "repo": "pengin0503/strata-RX7800XT",
        "skill": ".agents/skills/rx7800xt-real-hw-autofix/SKILL.md",
        "gates": gates,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Emit JSON report for agy.")
    parser.add_argument(
        "--sync-licenses",
        action="store_true",
        help="Automatically run tools/sync_lgplv3_licenses.py before reporting.",
    )
    args = parser.parse_args(argv)

    if args.sync_licenses:
        try:
            subprocess.run(
                [sys.executable, str(REPO_ROOT / "tools" / "sync_lgplv3_licenses.py")],
                check=True,
                timeout=60,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            sys.stderr.write(f"error: --sync-licenses failed: {exc}\n")
            return 2

    report = run_all_checks(REPO_ROOT)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        for gate in report["gates"]:
            print(f"[{gate['status']}] {gate['gate']} -> {gate['autofix_cmd']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
