#!/usr/bin/env python3
"""Offline SSOT Context Integrity Guard for Strata RX 7800 XT + RTX 3060 (rx7800xt-opt).

Verifies that agent entrypoints, rules, skills, core docs, and agy_context_pack.py
remain mutually consistent with AGENTS.md (Ubuntu 24.04.5 LTS Linux-only, RX 7800 XT
16 GB gfx1101 headless 15,872 MiB + RTX 3060 12 GB sm_86 OCuLink Gen3 x4 --gpu2,
zero frozen engine paths, ΔKLD <= 0.005 / hard cap 0.006, zero broken local links).

Python 3.10+ standard library only. Exits 0 on pass, 1 on any violation.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CORE_MD_FILES = [
    "AGENTS.md",
    "CLAUDE.md",
    "GEMINI.md",
    "README.md",
    "README-RX7800XT.md",
    "SUMMARY.md",
    "docs/README.md",
    "docs/NEXT_ACTION.md",
    "docs/AGY_LAST_HANDOFF.md",
    "docs/RX7800XT_MASTER_INDEX.md",
    "docs/OPENCODE_DS_GUIDE.md",
    "docs/KFD_2GPU_RELAY.md",
    "docs/KFD_RX7800XT.md",
    "docs/MULTI_GPU.md",
    "docs/SECOND_GPU.md",
    "docs/SWIFT_MIXED_NATIVE_CONFIG.md",
    "docs/ARCHITECTURE_EXPERIMENT_PROTOCOL.md",
    "docs/RX7800XT_REJECTED_EXPERIMENTS_SSOT.md",
    "docs/DESKTOP_APP_RX7800XT_QUICKSTART_JA.md",
    "docs/ZERO_CLI_DESKTOP_GUIDE_JA.md",
    "docs/RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md",
]

LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def check_agents_ssot(errors: list[str]) -> None:
    agents = ROOT / "AGENTS.md"
    if not agents.exists():
        errors.append("Missing authoritative SSOT file: AGENTS.md")
        return
    txt = agents.read_text(encoding="utf-8")
    required = [
        ("Ubuntu 24.04", "Linux-only OS target"),
        ("gfx1101", "RX 7800 XT gfx1101 target"),
        ("RTX 3060", "Active RTX 3060 2-GPU target"),
        ("sm_86", "Active CUDA sm_86 target"),
        ("15,872", "Headless 15,872 MiB VRAM cap"),
        ("0.005", "ΔKLD <= 0.005 quality target"),
        ("0.006", "KLD <= 0.006 hard cap"),
    ]
    for token, desc in required:
        if token not in txt and token.replace(",", "") not in txt:
            errors.append(f"AGENTS.md missing required SSOT anchor '{token}' ({desc})")


def check_thin_pointers(errors: list[str]) -> None:
    for name in ("CLAUDE.md", "GEMINI.md"):
        p = ROOT / name
        if not p.exists():
            errors.append(f"Missing root agent entrypoint pointer: {name}")
            continue
        txt = p.read_text(encoding="utf-8")
        if "AGENTS.md" not in txt or "docs/NEXT_ACTION.md" not in txt:
            errors.append(f"{name} must point to AGENTS.md and docs/NEXT_ACTION.md")
        if "RTX 3060" not in txt or "sm_86" not in txt:
            errors.append(f"{name} must mention active RTX 3060 (sm_86) 2-GPU topology")

    oc = ROOT / "opencode.json"
    if oc.exists():
        try:
            data = json.loads(oc.read_text(encoding="utf-8"))
            instr = data.get("instructions", [])
            if instr != ["AGENTS.md", "docs/NEXT_ACTION.md"]:
                errors.append("opencode.json must auto-load only the two canonical entrypoints")
        except json.JSONDecodeError as exc:
            errors.append(f"opencode.json invalid JSON: {exc}")


def check_retired_entrypoints(errors: list[str]) -> None:
    # These were real competing boot sources, not a ban on historical design files.
    for rel in ("docs/rx7800xt_agent_manifest.json", "docs/agy/LIVE_STATE_SNAPSHOT.json",
                "docs/agy/USER_OPERATING_PREFERENCES.json", "docs/agy/PHASE_C_EXECUTION_GRAPH.json",
                "docs/agy/SUBAGENT_SWARM_TEMPLATES.json", "docs/agy/AB_GATE_AND_FAILURE_TRIAGE.json"):
        try:
            pointer = json.loads((ROOT / rel).read_text(encoding="utf-8"))
            if (set(pointer) != {"status", "active_sources", "original_snapshot", "note"}
                    or pointer["status"] != "historical-pointer"
                    or pointer["active_sources"] != ["AGENTS.md", "docs/NEXT_ACTION.md"]
                    or not re.fullmatch(r"https://github.com/pengin0503/strata-RX7800XT/blob/[0-9a-f]{40}/" + re.escape(rel), pointer["original_snapshot"])):
                errors.append(f"{rel}: retired entrypoint must remain a historical pointer")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            errors.append(f"{rel}: invalid historical pointer ({exc})")


def check_no_stray_progress(errors: list[str]) -> None:
    for stray in ("repo/PROGRESS.md", "repo/repo/PROGRESS.md"):
        if (ROOT / stray).exists():
            errors.append(f"Stray duplicate progress log must not exist: {stray}")
    # Avoid recursively traversing ignored build/dependency trees at commit time.
    listed = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--",
                             "*AGENTS.md", "*PROGRESS.md"], cwd=ROOT, capture_output=True)
    found_paths = ([ROOT / p.decode() for p in listed.stdout.split(b"\0") if p] if listed.returncode == 0
                   else [p for name in ("AGENTS.md", "PROGRESS.md") for p in ROOT.rglob(name)])
    for dup_name in ("AGENTS.md", "PROGRESS.md"):
        for found in found_paths:
            if found.name != dup_name:
                continue
            rel = found.relative_to(ROOT)
            if rel.as_posix() == dup_name:
                continue
            if (rel.parts and rel.parts[0] in {".git", "build", "build-linux", "build-linux-sm86", "node_modules"}) or rel.as_posix().startswith(("docs/bench-results/", "docs/history/")):
                continue
            errors.append(f"Duplicate nested {dup_name} detected (breaks SSOT): {rel.as_posix()}")
    root_prog = ROOT / "PROGRESS.md"
    if not root_prog.exists() or len(root_prog.read_text(encoding="utf-8").splitlines()) < 100:
        errors.append("Root PROGRESS.md missing or truncated (<100 lines)")


def check_active_rules_and_skills(errors: list[str]) -> None:
    targets: list[Path] = []
    targets.extend(sorted((ROOT / ".agents/rules").glob("*.md")))
    targets.extend(sorted((ROOT / ".opencode/agents").glob("*.md")))
    targets.extend(sorted((ROOT / ".agents/skills").glob("*/SKILL.md")))
    targets.append(ROOT / "docs/OPENCODE_DS_GUIDE.md")

    banned = [
        (re.compile(r"\bsingle-GPU only\b", re.I), "stale 'single-GPU only' rule"),
        (re.compile(r"Inkling is frozen|Inkling は開発凍結中"), "stale 'Inkling is frozen' rule"),
        (
            re.compile(r"Zero compatibility retention for Windows,\s*CUDA", re.I),
            "blanket CUDA drop without sm_86 exemption",
        ),
        (re.compile(r"/win11-build|/win11-bench"), "stale active Windows 11 workflow command"),
        (
            re.compile(r"export STRATA_HIP_SAFE_CAP_MIB=15360\b"),
            "stale 15360 MiB default (active headless default is 15872 MiB)",
        ),
        (
            re.compile(r"(?<!not )(?<!No engine source paths are )(?<!zero )frozen(?:\s+paths?\b[^\n]*engine/src/mix)|engine/src/mix[^\n]*(?:is|are|remains?)\s+frozen", re.I),
            "stale frozen-path rule on engine/src/mix",
        ),
    ]

    for p in targets:
        if not p.exists():
            continue
        rel = p.relative_to(ROOT)
        for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            for pat, reason in banned:
                if pat.search(line):
                    errors.append(f"{rel}:{lineno}: {reason} -> {line.strip()[:120]}")


def check_relative_links(errors: list[str]) -> None:
    md_files: list[Path] = [ROOT / f for f in CORE_MD_FILES if (ROOT / f).exists()]
    md_files.extend(sorted((ROOT / ".agents/rules").glob("*.md")))
    md_files.extend(sorted((ROOT / ".opencode/agents").glob("*.md")))
    md_files.extend(sorted((ROOT / ".agents/skills").glob("*/SKILL.md")))

    for p in md_files:
        rel = p.relative_to(ROOT)
        in_code = False
        for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            for m in LINK_RE.finditer(line):
                target = m.group(1).strip().strip("<>")
                if not target or target.startswith(("#", "http://", "https://", "mailto:", "file:")):
                    continue
                path_part = target.split("#", 1)[0].split("?", 1)[0].strip()
                if not path_part or path_part.startswith("/"):
                    continue
                resolved = (p.parent / path_part).resolve()
                if not resolved.exists():
                    errors.append(f"{rel}:{lineno}: broken relative link -> ({target})")


def check_context_pack_output(errors: list[str]) -> None:
    script = ROOT / "tools/agy_context_pack.py"
    if not script.exists():
        errors.append("Missing tools/agy_context_pack.py")
        return
    proc = subprocess.run(
        [sys.executable, str(script), "--compact"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        errors.append(f"agy_context_pack.py --compact failed (rc={proc.returncode}): {proc.stderr.strip()}")
        return
    out = proc.stdout
    if "_(none found in docs/NEXT_ACTION.md)_" in out:
        errors.append("agy_context_pack.py --compact returned empty Next Action Queue")
    if "RTX 3060" not in out:
        errors.append("agy_context_pack.py --compact output missing RTX 3060 2-GPU topology")
    if "Inkling is frozen" in out:
        errors.append("agy_context_pack.py --compact still prints stale 'Inkling is frozen'")


def main() -> int:
    if "--list-rules" in sys.argv[1:]:
        print("Active Context SSOT Guard checks:")
        print("  1. AGENTS.md required hardware/OS/KLD anchors (Ubuntu 24.04, gfx1101, RTX 3060, sm_86, 15,872, 0.005, 0.006)")
        print("  2. Thin entrypoint pointers (CLAUDE.md, GEMINI.md, opencode.json -> AGENTS.md)")
        print("  3. Zero duplicate nested AGENTS.md / PROGRESS.md copies and intact root PROGRESS.md")
        print("  4. Zero banned legacy rules in .agents/rules, .opencode/agents, .agents/skills, docs/OPENCODE_DS_GUIDE.md")
        print("  5. Zero broken relative Markdown links across core context & skill files")
        print("  6. Live tools/agy_context_pack.py --compact validation (non-empty Next Action Queue, 2-GPU, no stale phrases)")
        return 0

    errors: list[str] = []
    check_agents_ssot(errors)
    check_thin_pointers(errors)
    check_retired_entrypoints(errors)
    check_no_stray_progress(errors)
    check_active_rules_and_skills(errors)
    check_relative_links(errors)
    queue = subprocess.run([sys.executable, str(ROOT / "tools/next_action.py"), "--links"], cwd=ROOT, capture_output=True, text=True)
    if queue.returncode:
        errors.append(queue.stderr.strip() or "invalid active queue")
    check_context_pack_output(errors)

    if errors:
        print(f"CONTEXT SSOT CHECK FAILED ({len(errors)} violation(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("CONTEXT SSOT CHECK PASSED (0 violations across entrypoints, rules, skills, links, and context pack)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
