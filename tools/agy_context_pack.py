#!/usr/bin/env python3
"""Cold-start context pack generator for Google Antigravity (`agy`) on Strata.

Collects OS/ROCm profile parameters, safe Linux host probes, git status,
repository state (`docs/NEXT_ACTION.md`, `docs/RX7800XT_MEASURED_LEDGER.md`),
`.agents/skills/*` metadata, and hard engineering invariants using Python 3.11+
standard library modules only.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

SIMULATE_OS_CHOICES: tuple[str, ...] = (
    "auto",
    "linux-display",
    "linux-headless",
    "win11",
)

GIT_TIMEOUT_SECONDS: float = 3.0
PROBE_TIMEOUT_SECONDS: float = 2.0
MAX_COMPACT_BULLETS: int = 6
MAX_COMPACT_SKILLS: int = 12


@dataclasses.dataclass(frozen=True, slots=True)
class OSProfile:
    """Strictly separated numeric profile for Windows 11 vs. Ubuntu Linux."""

    profile_id: str
    platform_label: str
    driver_stack: str
    safe_cap_mib: int
    safe_cap_gib: str
    env_safe_cap: str
    hip_graph: str
    env_hip_graph: str
    safety_notes: tuple[str, ...]

    def to_dict(self, *, simulated: bool, host_os: str) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "platform": self.platform_label,
            "driver_stack": self.driver_stack,
            "safe_cap_mib": self.safe_cap_mib,
            "safe_cap_gib": self.safe_cap_gib,
            "env_safe_cap": self.env_safe_cap,
            "hip_graph": self.hip_graph,
            "env_hip_graph": self.env_hip_graph,
            "safety_notes": list(self.safety_notes),
            "simulated": simulated,
            "host_os": host_os,
        }


OS_PROFILES: dict[str, OSProfile] = {
    "win11": OSProfile(
        profile_id="win11",
        platform_label="Windows 11",
        driver_stack="WDDM",
        safe_cap_mib=14848,
        safe_cap_gib="14.50 GiB",
        env_safe_cap="STRATA_HIP_SAFE_CAP_MIB=14848",
        hip_graph="0",
        env_hip_graph="STRATA_HIP_GRAPH=0",
        safety_notes=(
            "WDDM safety rules active: keep ~1.50 GiB VRAM headroom for DWM/compositor.",
            "Keep STRATA_HIP_GRAPH=0 on Windows to avoid WDDM TDR / capture instability.",
            "Never rely on WDDM shared system memory spill; stay strictly under 14848 MiB.",
        ),
    ),
    "linux-display": OSProfile(
        profile_id="linux-display",
        platform_label="Ubuntu 24.04.5 LTS (Display)",
        driver_stack="ROCm KFD native",
        safe_cap_mib=15360,
        safe_cap_gib="15.00 GiB",
        env_safe_cap="STRATA_HIP_SAFE_CAP_MIB=15360",
        hip_graph="opt-in A/B",
        env_hip_graph="STRATA_HIP_GRAPH=opt-in A/B",
        safety_notes=(
            "KFD native memory management with desktop compositor VRAM reserve (~1.00 GiB).",
            "STRATA_HIP_GRAPH is opt-in A/B only (default OFF, requires KLD gate).",
        ),
    ),
    "linux-headless": OSProfile(
        profile_id="linux-headless",
        platform_label="Ubuntu 24.04.5 LTS (Headless, 2-GPU Hetero)",
        driver_stack="ROCm KFD native + CUDA sm_86 (--gpu2, OCuLink Gen3 x4)",
        safe_cap_mib=15872,
        safe_cap_gib="15.50 GiB",
        env_safe_cap="STRATA_HIP_SAFE_CAP_MIB=15872",
        hip_graph="opt-in A/B",
        env_hip_graph="STRATA_HIP_GRAPH=opt-in A/B",
        safety_notes=(
            "Ubuntu 24.04.5 LTS only. RX 7800 XT (gfx1101) headless 15872 MiB cap (iGPU display) + RTX 3060 12 GB (sm_86, --gpu2).",
            "STRATA_HIP_GRAPH is opt-in A/B only (default OFF, requires KLD gate).",
        ),
    ),
}

HARD_INVARIANTS: tuple[dict[str, str], ...] = (
    {
        "key": "0-SSD",
        "rule": "Zero unintended SSD spill and OS swap; deliberate PLE SSD placement is allowed.",
    },
    {
        "key": "GPU_MAX_HW_QUEUES",
        "rule": "Must remain UNSET (do not export or override in launch scripts).",
    },
    {
        "key": "STRATA_HC_Q8=0",
        "rule": "Reference baseline 0; controlled experiments may vary it, adoption requires quality gates.",
    },
    {
        "key": "STRATA_KV_FP8=0",
        "rule": "Reference baseline 0; controlled experiments may vary it, adoption requires quality gates.",
    },
    {
        "key": "2-GPU Hetero Topology",
        "rule": "Active: RX 7800 XT 16 GB (gfx1101, 15872 MiB headless cap) + RTX 3060 12 GB (sm_86, OCuLink Gen3 x4, --gpu2). iGPU drives display.",
    },
    {
        "key": "No Frozen Paths",
        "rule": "Zero protected/frozen engine source paths. Preserve historical benchmark/research/progress evidence.",
    },
    {
        "key": "Adoption Gates",
        "rule": "Adoption requires measured gains, KLD <= 0.006, Needle 3/3, stability, 0 PCIe replays/rollovers, and zero unintended spill.",
    },
)


def default_repo_root() -> Path:
    """Auto-detect the repository root relative to tools/agy_context_pack.py."""
    return Path(__file__).resolve().parent.parent


def _detect_linux_rx7800xt_headless(drm_root: Path = Path("/sys/class/drm")) -> bool | None:
    """Detect whether an RX 7800 XT (0x1002:0x747e) is physically headless (display on iGPU).

    Returns True if RX 7800 XT has >=1 physical connector, all physical connectors are
    disconnected (ignoring Linux virtual Writeback-* connectors), and another DRM card has
    an active connected display. Returns False if RX 7800 XT has a connected output, or None
    when sysfs DRM information is absent/inconclusive.
    """
    if not drm_root.is_dir():
        return None
    try:
        rx_card: Path | None = None
        other_connected = False
        entries = list(drm_root.iterdir())
        for entry in entries:
            if not re.fullmatch(r"card[0-9]+", entry.name):
                continue
            dev_dir = entry / "device"
            vendor_p = dev_dir / "vendor"
            device_p = dev_dir / "device"
            if not (vendor_p.is_file() and device_p.is_file()):
                continue
            vendor = vendor_p.read_text(encoding="ascii", errors="ignore").strip().lower()
            dev_id = device_p.read_text(encoding="ascii", errors="ignore").strip().lower()
            if vendor == "0x1002" and dev_id == "0x747e":
                rx_card = entry
        if rx_card is None:
            return None

        rx_prefix = f"{rx_card.name}-"
        rx_phys = []
        for entry in entries:
            name = entry.name
            if not re.match(r"^card[0-9]+-", name):
                continue
            suffix = name.split("-", 1)[1]
            if suffix.lower().startswith("writeback-"):
                continue
            status_p = entry / "status"
            if not status_p.is_file():
                continue
            st = status_p.read_text(encoding="ascii", errors="ignore").strip().lower()
            if name.startswith(rx_prefix):
                rx_phys.append(st)
            elif st == "connected":
                other_connected = True

        if not rx_phys:
            return None
        if any(st == "connected" for st in rx_phys):
            return False
        if all(st == "disconnected" for st in rx_phys) and other_connected:
            return True
        return None
    except OSError:
        return None


def detect_os_profile(simulate_os: str = "auto", drm_root: Path = Path("/sys/class/drm")) -> dict[str, Any]:
    """Resolve the active OS numeric profile, honoring --simulate-os."""
    if simulate_os not in SIMULATE_OS_CHOICES:
        raise ValueError(f"Unsupported simulate_os value: {simulate_os!r}")

    host_os = platform.system() or sys.platform
    if simulate_os != "auto":
        return {**OS_PROFILES[simulate_os].to_dict(simulated=True, host_os=host_os),
                "profile_source": "historical Windows simulation" if simulate_os == "win11" else "explicit simulation"}

    if os.name == "nt" or sys.platform.startswith("win"):
        profile_key = "win11"
        source = "historical comparison only; not active target"
    else:
        drm_headless = _detect_linux_rx7800xt_headless(drm_root)
        source = "observed RX display connection" if drm_headless is not None else "unverified fallback from host display environment"
        if drm_headless is True:
            profile_key = "linux-headless"
        elif drm_headless is False:
            profile_key = "linux-display"
        else:
            has_display = bool(
                os.environ.get("DISPLAY")
                or os.environ.get("WAYLAND_DISPLAY")
                or os.environ.get("XDG_SESSION_TYPE", "").lower() in {"x11", "wayland"}
            )
            profile_key = "linux-display" if has_display else "linux-headless"

    return {**OS_PROFILES[profile_key].to_dict(simulated=False, host_os=host_os), "profile_source": source}


def _run_cmd(
    args: list[str],
    *,
    cwd: Path | None = None,
    timeout: float = GIT_TIMEOUT_SECONDS,
) -> tuple[int | None, str, str]:
    """Run a subprocess safely with timeout and never raise on OS/exec errors."""
    try:
        proc = subprocess.run(
            args,
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return None, "", str(exc)


def _probe_rocm() -> dict[str, Any]:
    """Check hipcc availability and /opt/rocm* directories."""
    hipcc_path = shutil.which("hipcc")
    rocm_dirs: list[str] = []
    opt_path = Path("/opt")
    try:
        if opt_path.is_dir():
            rocm_dirs = sorted(
                str(entry)
                for entry in opt_path.iterdir()
                if entry.name.startswith("rocm")
            )
    except OSError:
        rocm_dirs = []

    if not hipcc_path:
        for rocm_dir in ["/opt/rocm", *rocm_dirs]:
            cand = Path(rocm_dir) / "bin" / "hipcc"
            try:
                if cand.is_file() and os.access(cand, os.X_OK):
                    hipcc_path = str(cand)
                    break
            except OSError:
                continue

    hipcc_version: str | None = None
    if hipcc_path:
        rc, out, _ = _run_cmd([hipcc_path, "--version"], timeout=PROBE_TIMEOUT_SECONDS)
        if rc == 0 and out:
            hipcc_version = out.splitlines()[0].strip()

    return {
        "hipcc_path": hipcc_path,
        "hipcc_version": hipcc_version,
        "rocm_dirs": rocm_dirs,
        "available": bool(hipcc_path or rocm_dirs),
    }


def _probe_win_k_models_mount(mounts_path: Path = Path("/proc/mounts")) -> dict[str, Any]:
    """Inspect /proc/mounts for /mnt/win-k-models mount and read-only status."""
    target = "/mnt/win-k-models"
    result: dict[str, Any] = {
        "mountpoint": target,
        "mounted": False,
        "read_only": False,
        "fstype": None,
        "options": [],
    }
    try:
        content = mounts_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return result

    for line in content.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        mountpoint = parts[1].replace("\\040", " ")
        if mountpoint == target:
            options = [opt.strip() for opt in parts[3].split(",") if opt.strip()]
            result["mounted"] = True
            result["fstype"] = parts[2]
            result["options"] = options
            result["read_only"] = "ro" in options
            break
    return result


def _probe_swap(
    swappiness_path: Path = Path("/proc/sys/vm/swappiness"),
    swaps_path: Path = Path("/proc/swaps"),
) -> dict[str, Any]:
    """Inspect vm.swappiness and /proc/swaps for 0-SSD swap compliance."""
    swappiness: int | None = None
    try:
        raw = swappiness_path.read_text(encoding="utf-8", errors="replace").strip()
        swappiness = int(raw)
    except (OSError, ValueError):
        swappiness = None

    active_swaps: list[str] = []
    try:
        lines = swaps_path.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in lines[1:]:
            stripped = line.strip()
            if stripped:
                active_swaps.append(stripped.split()[0])
    except OSError:
        active_swaps = []

    zero_ssd_swap_ok = len(active_swaps) == 0 and (swappiness in (None, 0))
    return {
        "swappiness": swappiness,
        "active_swaps": active_swaps,
        "zero_ssd_swap_ok": zero_ssd_swap_ok,
    }


def collect_linux_probes(simulate_os: str = "auto") -> dict[str, Any]:
    """Run live Linux host probes only on real Linux with --simulate-os auto."""
    if simulate_os != "auto":
        return {
            "active": False,
            "reason": f"skipped under --simulate-os {simulate_os}",
        }
    if not sys.platform.startswith("linux"):
        return {
            "active": False,
            "reason": f"host platform is {sys.platform}",
        }

    return {
        "active": True,
        "rocm": _probe_rocm(),
        "win_k_models_mount": _probe_win_k_models_mount(),
        "swap": _probe_swap(),
    }


def collect_git_state(repo_root: Path) -> dict[str, Any]:
    """Collect current branch, short HEAD SHA, dirty count, and last 5 commits."""
    fallback: dict[str, Any] = {
        "available": False,
        "branch": "unknown",
        "head_sha": "unknown",
        "dirty_count": 0,
        "recent_commits": [],
    }
    if not repo_root.exists():
        return fallback

    rc_top, _, _ = _run_cmd(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=repo_root,
    )
    if rc_top != 0:
        return fallback

    rc_branch, branch_out, _ = _run_cmd(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=repo_root,
    )
    branch = branch_out if (rc_branch == 0 and branch_out) else "unknown"

    rc_status, status_out, _ = _run_cmd(
        ["git", "status", "--porcelain"],
        cwd=repo_root,
    )
    dirty_count = sum(1 for line in status_out.splitlines() if line.strip()) if rc_status == 0 else 0

    rc_log, log_out, _ = _run_cmd(
        ["git", "log", "-n", "5", "--pretty=format:%h %s"],
        cwd=repo_root,
    )
    recent_commits = (
        [line.strip() for line in log_out.splitlines() if line.strip()]
        if rc_log == 0 and log_out
        else []
    )
    head_sha = recent_commits[0].split(None, 1)[0] if recent_commits else "unborn" 

    return {
        "available": True,
        "branch": branch,
        "head_sha": head_sha,
        "dirty_count": dirty_count,
        "recent_commits": recent_commits,
    }


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_BULLET_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(.*)$")
_BULLET_PREFIX_RE = re.compile(r"^(?:[-*+]|\d+[.)])\s+")
_FM_KEY_RE = re.compile(r"^([A-Za-z0-9_-]+)\s*:\s*(.*)$")


def _read_doc_text(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _extract_section_bullets(
    text: str,
    heading_keywords: tuple[str, ...],
    *,
    limit: int = 8,
) -> list[str]:
    """Extract bullet items under Markdown headings matching any keyword."""
    items: list[str] = []
    active_level: int | None = None

    for raw_line in text.splitlines():
        heading_match = _HEADING_RE.match(raw_line)
        if heading_match:
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip().lower()
            if any(kw in title for kw in heading_keywords):
                active_level = level
            elif active_level is not None and level <= active_level:
                active_level = None
            continue

        if active_level is None:
            continue

        bullet_match = _BULLET_RE.match(raw_line)
        if bullet_match:
            cleaned = bullet_match.group(1).strip()
            if cleaned:
                items.append(cleaned)
                if len(items) >= limit:
                    break

    return items


def parse_next_action(repo_root: Path) -> dict[str, Any]:
    """Read only the canonical page. Invalid active state is not a usable handoff."""
    if __package__:
        from . import next_action as na
    else:
        import next_action as na

    data = (repo_root / na.REL).read_bytes()
    rows = na.validate_live(data, repo_root)
    return {
        "found": True, "path": na.REL,
        "current_records": [na.view(row) for row in rows[na.RECORDS]],
        "next_action_queue": [na.view(row) for row in rows[na.QUEUE]],
        "base_sha256": na.digest(data),
    }


_DEAD_END_MARKER_RE = re.compile(
    r"\b(?:dead[\s-]?end|do[\s-]?not[\s-]?retry|ruled[\s-]?out|rejected)\b|❌",
    re.IGNORECASE,
)


def parse_dead_ends(repo_root: Path) -> dict[str, Any]:
    """Extract confirmed dead-ends / do-not-retry highlights from ledger doc."""
    text = _read_doc_text(repo_root / "docs" / "RX7800XT_MEASURED_LEDGER.md")
    if text is None:
        return {
            "found": False,
            "path": "docs/RX7800XT_MEASURED_LEDGER.md",
            "items": [],
        }

    items = _extract_section_bullets(
        text,
        (
            "dead end",
            "dead-end",
            "do not retry",
            "do-not-retry",
            "ruled out",
            "rejected",
            "failed experiments",
        ),
        limit=10,
    )

    if not items:
        for raw_line in text.splitlines():
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if _DEAD_END_MARKER_RE.search(stripped):
                cleaned = _BULLET_PREFIX_RE.sub("", stripped).strip("| ")
                if cleaned and cleaned not in items:
                    items.append(cleaned)
                    if len(items) >= 10:
                        break

    return {
        "found": True,
        "path": "docs/RX7800XT_MEASURED_LEDGER.md",
        "items": items,
    }


def _parse_skill_frontmatter(text: str) -> tuple[str | None, str | None]:
    """Parse minimal YAML frontmatter (name, description) without third-party libs."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None, None

    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return None, None

    name: str | None = None
    description: str | None = None
    fm_lines = lines[1:end_idx]
    i = 0
    while i < len(fm_lines):
        line = fm_lines[i]
        match = _FM_KEY_RE.match(line)
        if not match:
            i += 1
            continue

        key = match.group(1).strip().lower()
        val = match.group(2).strip()
        if val in {">", "|", ">-", "|-"}:
            block: list[str] = []
            i += 1
            while i < len(fm_lines) and (
                fm_lines[i].startswith((" ", "\t")) or not fm_lines[i].strip()
            ):
                if fm_lines[i].strip():
                    block.append(fm_lines[i].strip())
                i += 1
            resolved = " ".join(block).strip()
        else:
            if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
                val = val[1:-1]
            resolved = val.strip()
            i += 1

        if key == "name" and resolved:
            name = resolved
        elif key == "description" and resolved:
            description = resolved

    return name, description


def _first_body_summary(text: str) -> str:
    """Fallback summary from the first non-heading prose line of SKILL.md."""
    in_frontmatter = False
    for idx, raw_line in enumerate(text.splitlines()):
        stripped = raw_line.strip()
        if idx == 0 and stripped == "---":
            in_frontmatter = True
            continue
        if in_frontmatter:
            if stripped == "---":
                in_frontmatter = False
            continue
        if not stripped or stripped.startswith("#") or stripped.startswith("```"):
            continue
        return stripped
    return "(no description)"


def collect_skills(repo_root: Path) -> list[dict[str, str]]:
    """List available .agents/skills/* names and descriptions."""
    skills_dir = repo_root / ".agents" / "skills"
    if not skills_dir.is_dir():
        return []

    skills: list[dict[str, str]] = []
    try:
        entries = sorted(skills_dir.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return []

    for entry in entries:
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        skill_md = entry / "SKILL.md"
        name = entry.name
        description = "(no SKILL.md)"
        if skill_md.is_file():
            try:
                content = skill_md.read_text(encoding="utf-8", errors="replace")
                fm_name, fm_desc = _parse_skill_frontmatter(content)
                if fm_name:
                    name = fm_name
                description = fm_desc or _first_body_summary(content)
            except OSError:
                description = "(unreadable SKILL.md)"

        skills.append(
            {
                "name": name,
                "description": description,
                "path": f".agents/skills/{entry.name}",
            }
        )

    return skills


def build_context_pack(
    repo_root: Path,
    *,
    simulate_os: str = "auto",
    detailed: bool = True,
) -> dict[str, Any]:
    """Assemble the complete structured context pack dictionary."""
    resolved_root = repo_root.resolve()
    next_actions = parse_next_action(resolved_root)
    now_utc = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    return {
        "generated_at": now_utc,
        "repo_root": str(resolved_root),
        "os_profile": detect_os_profile(simulate_os=simulate_os),
        "linux_probes": collect_linux_probes(simulate_os=simulate_os),
        "git": collect_git_state(resolved_root),
        "invariants": [dict(item) for item in HARD_INVARIANTS],
        "next_actions": next_actions,
        "dead_ends": parse_dead_ends(resolved_root) if detailed else {"items": []},
        "skills": collect_skills(resolved_root) if detailed else [],
    }


def _truncate(text: str, max_len: int = 120) -> str:
    """Trim long single-line items cleanly to keep compact output tight."""
    clean = " ".join(text.split())
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rstrip() + "…"


def _append_bullet_section(
    lines: list[str],
    heading: str,
    items: list[str],
    empty_placeholder: str,
    *,
    limit: int | None = None,
    max_len: int | None = None,
    as_code: bool = False,
) -> None:
    lines.extend(["", f"## {heading}"])
    subset = items[:limit] if limit is not None else items
    if not subset:
        lines.append(f"- {empty_placeholder}")
        return
    for item in subset:
        val = _truncate(item, max_len) if max_len is not None else item
        lines.append(f"- `{val}`" if as_code else f"- {val}")


def render_compact_markdown(pack: dict[str, Any]) -> str:
    """Render a crisp ~60-line Markdown context pack for fresh agy sessions."""
    os_prof = pack["os_profile"]
    git = pack["git"]
    probes = pack["linux_probes"]
    next_actions = pack["next_actions"]
    lines: list[str] = [
        "# Strata Cold-Start Context Pack (`agy`)",
        f"- **Generated**: `{pack['generated_at']}` | **Git**: `{git['branch']}` @ `{git['head_sha']}` (dirty: {git['dirty_count']})",
        "",
        "## OS Profile",
        f"- **Profile**: `{os_prof['profile_id']}` ({os_prof['platform']}, {os_prof['driver_stack']})",
        f"- **VRAM Cap**: `{os_prof['env_safe_cap']}` ({os_prof['safe_cap_gib']}) | **HIP Graph**: `{os_prof['env_hip_graph']}`",
        f"- **Source**: {os_prof['profile_source']}; not proof that GPUs are present or measured.",
    ]

    if probes.get("active"):
        rocm = probes["rocm"]
        mount = probes["win_k_models_mount"]
        swap = probes["swap"]
        rocm_status = rocm["hipcc_path"] or (
            rocm["rocm_dirs"][0] if rocm["rocm_dirs"] else "not found"
        )
        mount_status = (
            f"mounted ({'ro' if mount['read_only'] else 'rw'}, {mount['fstype']})"
            if mount["mounted"]
            else "not mounted"
        )
        swap_status = (
            f"OK (swappiness={swap['swappiness']}, swaps={len(swap['active_swaps'])})"
            if swap["zero_ssd_swap_ok"]
            else f"CHECK (swappiness={swap['swappiness']}, swaps={len(swap['active_swaps'])})"
        )
        lines.append(
            f"- **Linux Live Probes**: ROCm=`{rocm_status}` | `/mnt/win-k-models`={mount_status} | 0-SSD Swap={swap_status}"
        )

    lines.extend(["", "## Hard Invariants", "Read AGENTS.md (RX 7800 XT + RTX 3060, authoritative); do not use this host profile as project policy."])

    _append_bullet_section(
        lines, "Current Records", next_actions.get("current_records", []),
        "_(none found in docs/NEXT_ACTION.md)_",
    )
    _append_bullet_section(
        lines, "Next Action Queue", next_actions.get("next_action_queue", []),
        "_(none found in docs/NEXT_ACTION.md)_",
    )
    lines.extend(["", "## Available Skills", "See .agents/skills/ only for the selected task.",
                  "Historical failures: docs/RX7800XT_REJECTED_EXPERIMENTS_SSOT.md (lookup only)."])
    _append_bullet_section(
        lines, "Recent Commits", git.get("recent_commits", []),
        "_(git history unavailable)_", limit=5, max_len=100, as_code=True,
    )

    return "\n".join(lines) + "\n"


def render_handoff_markdown(pack: dict[str, Any]) -> str:
    """Render docs/AGY_LAST_HANDOFF.md with complete cold-start handoff details."""
    os_prof = pack["os_profile"]
    git = pack["git"]
    probes = pack["linux_probes"]
    next_actions = pack["next_actions"]
    dead_ends = pack["dead_ends"]
    skills = pack["skills"]

    lines: list[str] = [
        "# AGY Last Handoff",
        "",
        f"- **Timestamp (UTC)**: `{pack['generated_at']}`",
        f"- **Repository**: `{pack['repo_root']}`",
        "",
        "Snapshot only. Read AGENTS.md and docs/NEXT_ACTION.md at the current HEAD before acting.",
        "",
        "## Git State",
        f"- **Available**: `{git['available']}`",
        f"- **Branch**: `{git['branch']}`",
        f"- **HEAD**: `{git['head_sha']}`",
        f"- **Dirty Files**: `{git['dirty_count']}`",
    ]
    if git["recent_commits"]:
        lines.append("- **Recent Commits**:")
        for commit in git["recent_commits"]:
            lines.append(f"  - `{commit}`")

    lines.extend(
        [
            "",
            "## OS Profile",
            f"- **Profile ID**: `{os_prof['profile_id']}` (simulated: `{os_prof['simulated']}`)",
            f"- **Platform**: {os_prof['platform']} ({os_prof['driver_stack']})",
            f"- **Source**: {os_prof['profile_source']}; not board evidence.",
            f"- **Safe VRAM Cap**: `{os_prof['env_safe_cap']}` ({os_prof['safe_cap_gib']})",
            f"- **HIP Graph Policy**: `{os_prof['env_hip_graph']}`",
        ]
    )
    for note in os_prof["safety_notes"]:
        lines.append(f"- **Note**: {note}")

    if probes.get("active"):
        rocm = probes["rocm"]
        mount = probes["win_k_models_mount"]
        swap = probes["swap"]
        lines.extend(
            [
                "",
                "## Linux Live Probes",
                f"- **ROCm**: available=`{rocm['available']}`, hipcc=`{rocm['hipcc_path']}`, dirs=`{rocm['rocm_dirs']}`",
                f"- **Model Mount (`/mnt/win-k-models`)**: mounted=`{mount['mounted']}`, read_only=`{mount['read_only']}`, fstype=`{mount['fstype']}`",
                f"- **Swap (0-SSD Check)**: ok=`{swap['zero_ssd_swap_ok']}`, swappiness=`{swap['swappiness']}`, active_swaps=`{swap['active_swaps']}`",
            ]
        )

    lines.extend(["", "## Hard Invariants"])
    for inv in pack["invariants"]:
        lines.append(f"- **{inv['key']}**: {inv['rule']}")

    _append_bullet_section(lines, "Current Records", next_actions["current_records"], "_(none recorded)_")
    _append_bullet_section(lines, "Next Action Queue", next_actions["next_action_queue"], "_(none recorded)_")
    _append_bullet_section(lines, "Historical Failures (Reassess Changed Mechanisms)", dead_ends["items"], "_(none recorded)_")
    _append_bullet_section(
        lines, "Available Skills",
        [f"`{s['name']}` (`{s['path']}`): {s['description']}" for s in skills],
        "_(none found)_",
    )

    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Generate a zero-history cold-start context pack for Google Antigravity (agy)."
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=None,
        help="Repository root path (default: auto-detected from script location).",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Print a crisp ~60-line Markdown context pack (default when neither --json nor --write-handoff is set).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON output.",
    )
    parser.add_argument(
        "--write-handoff",
        action="store_true",
        help="Write a local snapshot under .strata-local/ (or --handoff-path).",
    )
    parser.add_argument(
        "--handoff-path",
        type=Path,
        default=None,
        help="Override destination path for --write-handoff.",
    )
    parser.add_argument(
        "--simulate-os",
        choices=SIMULATE_OS_CHOICES,
        default="auto",
        help="Simulate OS profile for deterministic testing or cross-OS previewing.",
    )
    return parser.parse_args(argv)


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text (LF newlines) via temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            fh.write(text)
            fh.flush()
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    repo_root = (args.repo or default_repo_root()).resolve()
    try:
        pack = build_context_pack(repo_root, simulate_os=args.simulate_os, detailed=args.json or args.write_handoff)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"Cannot resume: {exc}", file=sys.stderr)
        return 1

    if args.write_handoff:
        dest = (
            args.handoff_path.resolve()
            if args.handoff_path is not None
            else repo_root / ".strata-local" / "AGY_LAST_HANDOFF.md"
        )
        if dest.is_relative_to(repo_root) and (dest.relative_to(repo_root).as_posix() in {
            "AGENTS.md", "docs/AGY_LAST_HANDOFF.md", "docs/NEXT_ACTION.md"
        } or _run_cmd(["git", "ls-files", "--error-unmatch", "--", dest.relative_to(repo_root).as_posix()], cwd=repo_root)[0] == 0):
            print("Refusing to overwrite a tracked source with a handoff snapshot", file=sys.stderr)
            return 1
        _atomic_write_text(dest, render_handoff_markdown(pack))
        if not args.json and not args.compact:
            print(f"Wrote handoff to {dest}")

    if args.json:
        print(json.dumps(pack, indent=2, ensure_ascii=False, allow_nan=False))
    elif args.compact or not args.write_handoff:
        sys.stdout.write(render_compact_markdown(pack))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
