#!/usr/bin/env python3
"""PR #24 Readiness Dashboard verifying AGENTS.md, rules, active Linux skills, Wave 1-6 tools, and doc hygiene."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

REQUIRED_SKILLS = (
    "session-resume",
    "linux-build",
    "linux-bench",
    "linux-profile",
    "linux-igpu-headless",
    "linux-power-cost",
    "linux-longctx",
    "linux-bottleneck-hunt",
    "linux-day1-pipeline",
    "zero-config-autotune",
    "dead-end-audit",
    "log-result",
    "rx7800xt-real-hw-autofix",
)

REQUIRED_TOOLS = (
    "tools/agy_context_pack.py",
    "tools/SETUP-AGY-LINUX.sh",
    "tools/DETECT-GFX1101-HEADLESS-LINUX.sh",
    "tools/AGY-LINUX-ONECLICK-BOOTSTRAP.sh",
    "tools/ROCM-HIPGRAPH-AB-LINUX.sh",
    "tools/agy_session_logger.py",
    "tools/agy_dead_end_checker.py",
    "tools/rocm_verify_window_profiler.py",
    "tools/rocm_power_thermal_cost.py",
    "tools/linux_vs_win11_ab_reporter.py",
    "tools/LINUX-DAY1-FULL-SUITE.sh",
    "tools/LINUX-LONGCTX-NEEDLE-BENCH.sh",
    "tools/agy_kld_regression_guard.py",
    "tools/ROCM-ENV-DOCTOR-LINUX.sh",
    "tools/agy_pr24_readiness_report.py",
    "tools/BENCH-SUSTAINED-10M-RX7800XT-LINUX.sh",
    "tools/BENCH-MULTITURN-20T-LINUX.sh",
    "tools/ZERO-SPILL-AUDIT-LINUX.sh",
    "tools/TUNE-HIPBLASLT-SAFE-LINUX.sh",
    "tools/agy_bottleneck_hunter.py",
    "tools/SETUP-LINUX-ZERO-SSD-SYSCTL.sh",
    "tools/agy_priority_pipeline_runner.py",
    "tools/LINUX-QUICKSTART-CLONE-AND-RUN.sh",
    "tools/BUILD-STRATA-LINUX-ROCM102.sh",
    "tools/CHECK-TELEMETRY-DEPS-LINUX.sh",
    "tools/strata_zero_config_autotuner.py",
)

CORE_AGY_DOCS = (
    "AGENTS.md",
    "docs/NEXT_ACTION.md",
    "docs/AGY_LINUX_COLDSTART_PLAYBOOK.md",
    "docs/RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md",
    "docs/RX7800XT_WAVE3_OPERATIONS_GUIDE.md",
    "docs/ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md",
    "docs/WIN11_TO_LINUX_TOOL_MATRIX.md",
    "docs/RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md",
    "docs/STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md",
)

SPAN_ARTIFACT_RE = re.compile(r"\[span_\d+\]\(start_span\)")
FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)", re.DOTALL)


def evaluate_repo(repo_root: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def _record(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": passed, "detail": detail})

    # 1. AGENTS.md <= 6000 bytes
    agents_md = repo_root / "AGENTS.md"
    if agents_md.is_file():
        sz = agents_md.stat().st_size
        _record("agents_md_size", sz <= 6000, f"AGENTS.md is {sz} bytes (cap <= 6000)")
    else:
        _record("agents_md_size", False, "AGENTS.md missing")

    # 2. Active Linux display and headless caps. The retired WDDM budget
    # belongs to the historical measurements checked below.
    rule_path = repo_root / ".agents" / "rules" / "dual-os-invariants.md"
    if rule_path.is_file():
        txt = rule_path.read_text(encoding="utf-8")
        missing_caps = [c for c in ("15360", "15872") if not re.search(rf"\b{c}\s+MiB\b", txt)]
        _record(
            "dual_os_invariants",
            not missing_caps,
            "Linux display and headless caps present" if not missing_caps else f"Missing caps: {missing_caps}",
        )
    else:
        _record("dual_os_invariants", False, "dual-os-invariants.md missing")

    # 3. Active Linux skills with valid YAML frontmatter. Windows measurements remain historical.
    bad_skills: list[str] = []
    for sk in REQUIRED_SKILLS:
        p = repo_root / ".agents" / "skills" / sk / "SKILL.md"
        if not p.is_file():
            bad_skills.append(f"{sk} (missing)")
            continue
        fm = FRONTMATTER_RE.match(p.read_text(encoding="utf-8"))
        if not fm or "name:" not in fm.group(1) or "description:" not in fm.group(1):
            bad_skills.append(f"{sk} (invalid frontmatter)")
    _record(
        "agy_active_skills",
        not bad_skills,
        f"All {len(REQUIRED_SKILLS)} skills valid" if not bad_skills else f"Issues: {bad_skills}",
    )

    # 4. All Wave 1-6 core tools
    missing_tools = [t for t in REQUIRED_TOOLS if not (repo_root / t).is_file()]
    _record(
        "wave1_6_tools",
        not missing_tools,
        f"All {len(REQUIRED_TOOLS)} Wave 1-6 tools present" if not missing_tools else f"Missing: {missing_tools}",
    )

    # 5. Win11 2026-12-07 anchors preserved in the immutable pre-R20-history snapshot
    next_action = repo_root / "docs" / "NEXT_ACTION_ARCHIVE_2027_01_01.md"
    if next_action.is_file():
        ntxt = next_action.read_text(encoding="utf-8")
        anchors = ("2026-12-07", "126.42", "161.03", "3,904.19", "STRATA_HIP_SAFE_CAP_MIB=14848")
        missing_anchors = [a for a in anchors if a not in ntxt]
        _record(
            "win11_anchors_preserved",
            not missing_anchors,
            "Win11 2026-12-07 anchors preserved" if not missing_anchors else f"Missing: {missing_anchors}",
        )
    else:
        _record("win11_anchors_preserved", False, "NEXT_ACTION archive missing")

    # 6. Zero [span_N](start_span) artifacts across core agy docs
    dirty_docs: list[str] = []
    missing_docs: list[str] = []
    for rel in CORE_AGY_DOCS:
        p = repo_root / rel
        if not p.is_file():
            missing_docs.append(rel)
            continue
        if SPAN_ARTIFACT_RE.search(p.read_text(encoding="utf-8", errors="ignore")):
            dirty_docs.append(rel)
    if missing_docs:
        _record("docs_span_artifact_clean", False, f"Missing core docs: {missing_docs}")
    else:
        _record(
            "docs_span_artifact_clean",
            not dirty_docs,
            f"Zero [span_N] artifacts across {len(CORE_AGY_DOCS)} core agy docs" if not dirty_docs else f"Dirty: {dirty_docs}",
        )

    passed_count = sum(1 for c in checks if c["passed"])
    ready = passed_count == len(checks)
    return {
        "ready": ready,
        "checks_passed": passed_count,
        "checks_total": len(checks),
        "details": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    status = "READY" if report["ready"] else "NOT_READY"
    lines = [
        f"# PR #24 Readiness Dashboard — {status} ({report['checks_passed']}/{report['checks_total']})",
        "",
        "| Check | Status | Detail |",
        "| --- | --- | --- |",
    ]
    for c in report["details"]:
        lines.append(f"| `{c['name']}` | {'PASS' if c['passed'] else 'FAIL'} | {c['detail']} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="PR #24 readiness report.")
    p.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    p.add_argument("--format", choices=("markdown", "json"), default="markdown")
    args = p.parse_args(argv)
    report = evaluate_repo(args.repo_root.resolve())
    if args.format == "json":
        sys.stdout.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(render_markdown(report))
    return 0 if report["ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
