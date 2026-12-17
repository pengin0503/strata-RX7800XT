#!/usr/bin/env python3
"""Inventory Swift runner controls and C++ source references; never launch strata.

Registry coverage, source reachability, and physical evidence are independent.
Use with the current source checkout; the report deliberately does not infer
activation, a hardware win, or any default-ON recommendation.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import json
from pathlib import Path
import re
import subprocess

if __package__:
    from . import bench_swift_q4lite as bench, bench_swift_long as long_suite
    from .r21_cumulative_elimination_ledger import _strip_cpp_comments_preserve_lines
    from .r22_abba_hardware_runner import FLAG_CATALOG
else:
    import bench_swift_q4lite as bench
    import bench_swift_long as long_suite
    from r21_cumulative_elimination_ledger import _strip_cpp_comments_preserve_lines
    from r22_abba_hardware_runner import FLAG_CATALOG

ROOT = Path(__file__).resolve().parents[1]
ROOTS = ("engine/include/strata", "engine/src", "engine/gpu_mcu", "engine/tests", "tests")
EXTENSIONS = {".h", ".hh", ".hpp", ".cuh", ".c", ".cc", ".cpp", ".cu", ".hip", ".inc", ".inl"}
TRANSLATION_UNITS = {".c", ".cc", ".cpp", ".cu", ".hip"}
ENV = re.compile(r'"(STRATA_[A-Z0-9_]+)"')
INCLUDE = re.compile(r'^\s*#\s*include\s*"([^"\n]+)"', re.M)
PROTOTYPE = re.compile(r"r(?:19|20|21|22|24)_.*\.(?:hpp|h|cuh)$")
# Deliberately do not treat setenv(), a registry row, or a log as a direct read.
READ = re.compile(
    r'\b(?:getenv|env_is_1|env_flag_1|env_opt_bool|env_nonzero|env_flag|env_enabled|'
    r'env_int|env_value|env_bool|env_opt|raw|flag_default_on|flag_default_off)\s*\(\s*"'
    r'(STRATA_[A-Z0-9_]+)"'
)
SWIFT_FAMILY = re.compile(
    r"^STRATA_(?:(?:PF|PREFILL|GDN|QSA|PLE|MTP|HC|MOE|VERIFY|RDNA3|RDNA|KV|ATTN|Q6|SPEC)(?:_|$))"
)


def registry():
    """Use actual resolved A/B envs, not a second hand-maintained flag list."""
    axes, controls = defaultdict(dict), defaultdict(list)
    non_env = []
    for arm in sorted(bench.ARMS):
        a, b = bench.arm_env(arm)
        changed = {key for key in a.keys() | b.keys() if a.get(key) != b.get(key)}
        if not changed:
            non_env.append(arm)
        for key in sorted(changed):
            axes[key][arm] = [a.get(key), b.get(key)]
        for key in sorted((a.keys() & b.keys()) - changed):
            controls[key].append(arm)
    return axes, controls, non_env


def source_inventory(root):
    """Follow literal local quoted includes; no preprocessor or build simulation."""
    sources, links = {}, {}
    for subtree in ROOTS:
        prefix = root / subtree
        for path in prefix.rglob("*"):
            rel = path.relative_to(root)
            if (path.suffix not in EXTENSIONS or not path.is_file() or path.is_symlink()
                    or any(part.startswith(".") or part in {"third_party", "__pycache__"} for part in rel.parts)):
                continue
            sources[rel.as_posix()] = _strip_cpp_comments_preserve_lines(
                path.read_text(encoding="utf-8", errors="replace"))
    # Resolve the forms used by these sources: relative, engine/include, or repo root.
    for path, text in sources.items():
        base = (root / path).parent
        targets = []
        for inc in INCLUDE.findall(text):
            for path_base in (base, root / "engine/include", root):
                resolved = (path_base / inc).resolve()
                if not resolved.is_relative_to(root):
                    continue
                target = resolved.relative_to(root).as_posix()
                if target in sources:
                    targets.append(target)
                    break
        links[path] = targets

    def source_kind(path):
        stem = Path(path).stem
        if path.startswith(("engine/tests/", "tests/")) or re.search(r"(?:^test_|_test$|_parity$|_bench$)", stem):
            return "test"
        if path.startswith("engine/src/") and Path(path).suffix in TRANSLATION_UNITS:
            return "engine"
        return None

    def closure(kind):
        done = {path for path in sources if source_kind(path) == kind}
        queue = deque(sorted(done))
        while queue:
            for target in links[queue.popleft()]:
                if target not in done:
                    done.add(target)
                    queue.append(target)
        return done

    prod, fixtures = closure("engine"), closure("test")
    all_refs, direct, prototypes, prototype_refs = defaultdict(set), defaultdict(set), {}, defaultdict(list)
    for path, text in sorted(sources.items()):
        if path in prod:
            for flag in ENV.findall(text):
                all_refs[flag].add(path)
            last_pos = 0
            line_no = 1
            for m in READ.finditer(text):
                pos = m.start()
                line_no += text.count("\n", last_pos, pos)
                last_pos = pos
                direct[m[1]].add(f"{path}:{line_no}")
        if PROTOTYPE.fullmatch(Path(path).name):
            prototypes[path] = ("engine_include_seen" if path in prod else
                                "test_include_seen_only" if path in fixtures else "no_include_seen")
            if path not in prod:
                for flag in sorted(set(ENV.findall(text))):
                    prototype_refs[flag].append(path)
    return all_refs, direct, prototypes, prototype_refs, len(sources)


def build_report(root=ROOT):
    root = Path(root).resolve()
    axes, controls, other = registry()
    refs, readers, prototypes, prototype_refs, files = source_inventory(root)
    advisory = {row.env_var: row.arm_id for row in FLAG_CATALOG}
    flags = []
    for flag in sorted(set(axes) | set(controls) | set(refs) | set(advisory) | set(prototype_refs)):
        if flag in axes:
            state = "swift_ab_axis"
        elif flag in controls:
            state = "fixed_runner_control_only"
        elif flag in readers:
            state = "source_read_no_swift_ab_axis"
        elif flag in refs:
            state = "source_literal_no_direct_read_proven"
        elif flag in prototype_refs:
            state = "prototype_header_literal_only"
        else:
            state = "generic_catalog_only"
        flags.append({
            "flag": flag, "status": state, "native_optimization_family": bool(SWIFT_FAMILY.match(flag)),
            "axes": axes.get(flag, {}), "fixed_controls": controls.get(flag, []),
            "direct_source_reads": sorted(readers.get(flag, [])),
            "engine_include_or_translation_unit_literals": sorted(refs.get(flag, [])),
            "generic_catalog_arm": advisory.get(flag),
            "unwired_round_header_literals": prototype_refs.get(flag, []),
            "route_or_measurement_certified": False,
        })
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            capture_output=True,
            timeout=10,
        )
        revision = proc.stdout.strip() if proc.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        revision = None
    return {
        "schema": "strata.swift_route_inventory.v1",
        "checkout_head": revision,
        "scanned_source_files": files,
        "sources_of_truth": {
            "resolved_swift_controls": "tools/bench_swift_q4lite.py: ARMS and arm_env()",
            "long_suite_scope": "tools/bench_swift_long.py: ARMS and UNTRACED_FIXED_ARMS",
            "generic_advisory_catalog": "tools/r22_abba_hardware_runner.py: FLAG_CATALOG",
            "historical_target_measurements": "docs/RX7800XT_MEASURED_LEDGER.md",
            "fixed_objectives": "docs/research/RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md",
        },
        "scope": {"source_roots": ROOTS, "on_disk_tree": True, "third_party_excluded": True,
                  "quoted_include_closure_only": True, "build_macro_activity_not_evaluated": True,
                  "runtime_route_or_physical_receipts_not_validated": True},
        "flags": flags,
        "flags_by_status": dict(sorted(Counter(row["status"] for row in flags).items())),
        "non_environment_runner_arms": other,
        "standalone_registry_coverage": {
            arm: ("short_and_long_untraced" if arm in long_suite.UNTRACED_FIXED_ARMS else
                  "short_and_long_with_trace" if arm in long_suite.ARMS else "standalone_only")
            for arm in sorted(bench.ARMS)
        },
        "round_header_status": prototypes,
        "round_headers_by_status": dict(sorted(Counter(prototypes.values()).items())),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", action="store_true", help="print direct-read optimization-family gaps instead of JSON")
    args = ap.parse_args(argv)
    report = build_report()
    if args.summary:
        print(f"Swift source/registry audit at {report['checkout_head']}; no runtime or physical evidence.")
        for key in ("flags_by_status", "round_headers_by_status"):
            print(key, json.dumps(report[key], sort_keys=True))
        for row in report["flags"]:
            if row["status"] == "source_read_no_swift_ab_axis" and row["native_optimization_family"]:
                print(row["flag"], row["direct_source_reads"][0])
    else:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
