#!/usr/bin/env python3
"""Short KFD placement search; preserves raw measurements, never promotes."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import os
import re
import signal
import statistics
import subprocess
import sys
import time

AXES = tuple((s, t) for s in ("fixed", "chat") for t in ("prefill", "decode"))


def screen_cases(suites):
    """Cover both prompt-length extremes in each timing suite (bytes, not token counts)."""
    result = dict(suites)
    for name in ("fixed", "chat"):
        src = suites[name]
        if len(src) > 2:
            order = sorted(range(len(src)), key=lambda i: (len(src[i]["prompt"].encode("utf-8")), i))
            result[name] = [src[i] for i in sorted((order[0], order[-1]))]
    return result


def splits(text):
    values = text.split(",")
    if (not values or len(set(values)) != len(values) or
        any(v not in ("off", "auto") and not re.fullmatch(r"[1-9][0-9]{0,8}", v) for v in values)):
        raise ValueError("select distinct off,auto,or positive 256-block counts (e.g. off,auto,18,22)")
    return values


def vector(base, candidate, compare):
    report = compare(base, candidate)
    if report.get("comparable") is not True:
        return None
    try:
        v = [report["rates"][s][stage]["candidate_over_baseline"] for s, stage in AXES]
        if all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in v):
            return v
    except (KeyError, TypeError):
        pass
    return None


def pareto(rows):
    """A dominated trial loses on at least one axis and wins on none."""
    return [k for k, v in rows if not any(
        other != k and all(a >= b for a, b in zip(w, v)) and any(a > b for a, b in zip(w, v))
        for other, w in rows)]


def _run(cmd, timeout):
    # Kill the entire benchmark process group if the model load stalls or the
    # operator stops. A leftover GPU child would bias every subsequent arm.
    p = subprocess.Popen(cmd, start_new_session=True)
    try:
        return p.wait(timeout=timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                break
            # The Python parent can exit before its GPU child; don't return
            # until a final KILL has also been sent to any remaining group.
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass
        p.wait()
        raise


def run_search(common, output, candidates, rounds, timeout, compare, launch=_run):
    """Collect all arms in-place. No previous artifacts can be silently reused."""
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    trial_reports = {}
    base = candidates[0]
    summary = dict(scope="short-placement-screen", release_gate_eligible=False, complete=False,
                   axes=[list(x) for x in AXES], trials=rows, pareto=[], ratios={})
    def save():
        p = output/"summary.tmp"
        p.write_text(json.dumps(summary, indent=2)+"\n")
        p.replace(output/"summary.json")
    save()
    for n in range(rounds):
        order = candidates if n % 2 == 0 else list(reversed(candidates))
        for name in order:
            path = output/f"round-{n+1}-{name}.json"
            flags = ["--gpu2", name] if name in ("off","auto") else ["--gpu2","cuda","--ffn-split-nv",name]
            # This invocation owns every output path. Reuse only the first
            # baseline's output hashes, never old timings or board observations.
            ref = output/f"round-1-{base}.json"
            ref_flags = ["--baseline-json",str(ref)] if (0,base) in trial_reports else []
            cmd = common + flags + ref_flags + ["--output",str(path)]
            start = time.monotonic()
            try:
                code = launch(cmd, timeout)
                row = dict(round=n+1, split=name, returncode=code, wall_s=time.monotonic()-start,
                           report=path.name if path.is_file() else None)
                rows.append(row)
                if code:
                    summary["failure"] = f"arm {name}: exit {code}; stopped before further board time"
                    save()
                    return 1
                report = json.loads(path.read_text())
                expected = name if name in ("off","auto") else "cuda"
                if (report.get("scope") != "short-placement-screen" or report.get("gpu2") != expected
                    or (expected == "cuda" and report.get("ffn_split_nv") != int(name))
                    or vector(report, report, compare) is None):
                    raise ValueError(f"arm {name}: unverified physical placement or missing measurement")
                if expected == "cuda" and not all(
                        p.startswith(f"cuda {name}/") for p in report["gpu2_plans"].values()):
                    raise ValueError(f"arm {name}: requested split not observed")
                trial_reports[n,name] = report
                if (n,base) in trial_reports:
                    for measured in candidates:
                        if (n,measured) in trial_reports and vector(
                                trial_reports[n,base],trial_reports[n,measured],compare) is None:
                            raise ValueError(f"arm {measured}: unmatched workload/quality; stopped search")
            except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                summary["failure"] = str(exc) or "interrupted"
                save()
                return 1
            save()
    eligible = []
    for name in candidates:
        vals = [vector(trial_reports[n,base], trial_reports[n,name], compare) for n in range(rounds)]
        if all(v is not None for v in vals):
            med = [statistics.median(x) for x in zip(*vals)]
            summary["ratios"][name] = dict(medians=med, minima=[min(x) for x in zip(*vals)],
                                           maxima=[max(x) for x in zip(*vals)])
            eligible.append((name,med))
        else:
            summary.setdefault("unpaired",[]).append(name)
    summary["pareto"] = pareto(eligible)
    summary["baseline"] = base
    summary["complete"] = len(eligible)==len(candidates)
    save()
    return 0 if summary["complete"] else 1


def main(argv=None):
    from kfd_unified_bench import matched_placement_screen
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("binary","hsaco-dir","model","draft-model","depth-json","output-dir"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--splits", default="off,auto")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--timeout", type=float, default=600., help="per arm, including model load")
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--shortlist",type=int,default=49152)
    p.add_argument("--dflash2",choices=("off","on","tree","tree-chain","tree32"),default="tree")
    p.add_argument("--card",default="auto")
    p.add_argument("--max-vram-mib",type=int,default=15872)
    p.add_argument("--include-wrap",action="store_true")
    p.add_argument("--expected-model-sha256",default="auto",help="Pinned digest or explicit new-model SHA-256")
    p.add_argument("--expected-draft-sha256",default="auto")
    p.add_argument("--variant",choices=("default","prefill1","prefill16","prefill32","prefill64","prefill128","prefill256","prefill512"),default="default")
    p.add_argument("--plan",action="store_true",help="show exact work, no files or GPU runs")
    a=p.parse_args(argv)
    try:
        candidates=splits(a.splits)
    except ValueError as exc:
        p.error(str(exc))
    if not (2<=len(candidates)<=16 and 1<=a.rounds<=5 and math.isfinite(a.timeout) and a.timeout>0
            and a.ctx>0 and a.shortlist>0 and a.max_vram_mib>0):
        p.error("2..16 placements and 1..5 rounds; finite positive timeout, context and limits required")
    common=[sys.executable,str(Path(__file__).with_name("kfd_unified_bench.py")),"--screen","--fail-fast"]
    for key in ("binary","hsaco-dir","model","draft-model","depth-json","ctx","shortlist","dflash2","card","max-vram-mib","expected-model-sha256","expected-draft-sha256","variant"):
        common.extend(("--"+key,str(getattr(a,key.replace("-","_")))))
    if a.include_wrap:
        common.append("--include-wrap")
    if a.plan:
        print(json.dumps(dict(common=common,candidates=candidates,rounds=a.rounds,
                              model_loads=len(candidates)*a.rounds, max_prompt_runs=(8 if a.include_wrap else 7)*len(candidates)*a.rounds,
                              timeout_per_arm_s=a.timeout,release_gate_eligible=False),indent=2))
        return 0
    return run_search(common,a.output_dir,candidates,a.rounds,a.timeout,matched_placement_screen)


if __name__=="__main__":
    raise SystemExit(main())
