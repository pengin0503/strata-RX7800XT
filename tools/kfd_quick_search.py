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
import stat
import subprocess
import sys
import time

AXES = tuple((s, t) for s in ("fixed", "chat") for t in ("prefill", "decode"))


def long_cases(paths, max_new):
    """Explicit UTF-8 prompts for long-prefill / long-output screening."""
    if type(max_new) is not int or max_new<1:
        raise ValueError("long prompt output length must be a positive integer")
    import io
    from artifact_fingerprint import open_regular,stat_identity
    rows=[]
    seen=set()
    for path in paths:
        with open_regular(path) as f:
            before=stat_identity(os.fstat(f.fileno()))
            # Decode directly with no newline normalization or second full bytes buffer.
            reader=io.TextIOWrapper(f,encoding="utf-8",newline="")
            try: prompt=reader.read()
            finally: reader.detach()
            if before!=stat_identity(os.fstat(f.fileno())) or before!=stat_identity(path.stat()):
                raise ValueError("long prompt changed during intake")
        if not prompt or prompt.isspace() or "\0" in prompt or prompt in seen:
            raise ValueError("empty, NUL or duplicate long prompt")
        seen.add(prompt)
        rows.append(dict(id=f"long_{len(rows)}",prompt=prompt,chat=False,max_tokens=max_new))
    return rows


def screen_cases(suites):
    """Cover original short-case extremes plus every explicit long prompt."""
    result = dict(suites)
    for name in ("fixed", "chat"):
        src = [r for r in suites[name] if not r["id"].startswith("long_")]
        extra = [r for r in suites[name] if r["id"].startswith("long_")]
        if len(src) > 2:
            lo=hi=0
            shortest=longest=None
            for i,case in enumerate(src):
                prompt=case["prompt"]
                # UTF-8 width, not character count. ASCII is a zero-copy fast path.
                size=len(prompt) if prompt.isascii() else sum(
                    len(prompt[j:j+65536].encode("utf-8")) for j in range(0,len(prompt),65536))
                if shortest is None or size<shortest: lo,shortest=i,size
                if longest is None or size>=longest: hi,longest=i,size
            src = [src[i] for i in sorted((lo,hi))]
        result[name]=src+extra
    return result


def splits(text):
    values = text.split(",")
    if (not values or len(set(values)) != len(values) or
        any(v not in ("off", "auto") and not re.fullmatch(r"[1-9][0-9]{0,8}", v) for v in values)):
        raise ValueError("select distinct off,auto,or positive 256-block counts (e.g. off,auto,18,22)")
    return values


class CampaignBoundary:
    """Cheap per-arm identity checks, never re-read model payloads."""
    def __init__(self, common):
        from artifact_fingerprint import gguf_artifact_paths, stat_identity
        self._stat_identity=stat_identity
        self.files={}
        self.hsaco_dir=None
        file_flags={"--binary","--model","--draft-model","--depth-json","--long-prompt-file"}
        for i,arg in enumerate(common[:-1]):
            if arg in file_flags:
                path=Path(common[i+1])
                for part in gguf_artifact_paths(path) if arg in {"--model","--draft-model"} else (path,):
                    self.files[part]=self.identity(part)
            elif arg=="--hsaco-dir":
                self.hsaco_dir=Path(common[i+1])
        self.hsaco=self.modules()
        for path in self.hsaco:
            self.files[path]=self.identity(path)
        self.pswp=None
        if self.files or self.hsaco_dir is not None:
            from kfd_unified_bench import read_pswp, SWAP_COUNTERS, placement
            self.pswp=read_pswp()
            if set(self.pswp)!=set(SWAP_COUNTERS) or not placement.zero_swap_used():
                raise ValueError("campaign swap counters unavailable or swap active")

    def identity(self,path):
        info=path.stat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"campaign artifact is not regular: {path}")
        return (path.resolve(strict=True),self._stat_identity(info))

    def modules(self):
        if self.hsaco_dir is None:return ()
        if not self.hsaco_dir.is_dir():
            raise ValueError("campaign artifact HSACO directory missing")
        return tuple(sorted(self.hsaco_dir.glob("*.hsaco")))

    def check(self):
        if self.modules()!=self.hsaco or any(self.identity(p)!=v for p,v in self.files.items()):
            raise ValueError("campaign artifact changed; restart with one immutable set")
        if self.pswp is not None:
            from kfd_unified_bench import read_pswp, placement
            if read_pswp()!=self.pswp or not placement.zero_swap_used():
                raise ValueError("campaign swap changed; restart after restoring zero swap")


def vector(base, candidate, compare):
    report = compare(base, candidate)
    if report.get("comparable") is not True:
        return None
    try:
        v = [report["rates"]["short_fixed" if s=="fixed" and "short_fixed" in report["rates"] else s][stage]["candidate_over_baseline"] for s, stage in AXES]
        for name in sorted(report.get("long_case_rates",{})):
            v.extend(report["long_case_rates"][name][s]["candidate_over_baseline"] for s in ("prefill","decode"))
        if all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in v):
            return v
    except (KeyError, TypeError, OverflowError, ValueError):
        pass
    return None


def pareto(rows):
    """A dominated trial loses on at least one axis and wins on none."""
    return [k for k, v in rows if not any(
        other != k and all(a >= b for a, b in zip(w, v)) and any(a > b for a, b in zip(w, v))
        for other, w in rows)]


def deferred_by_dominance(rows, margin, *, protected=()):
    """Screen only: defer a candidate if another's observed worst case exceeds
    its observed best case on EVERY axis. Not a statistical confidence claim.
    All observations must come from equal numbers of fresh matched rounds.
    """
    bounds={}
    for name, trials in rows.items():
        if (len(trials)<2 or not trials[0] or
                any(len(t)!=len(trials[0]) or not all(math.isfinite(v) and v>0 for v in t)
                    for t in trials)):
            continue
        bounds[name]=(len(trials),[min(x) for x in zip(*trials)],
                      [max(x) for x in zip(*trials)])
    decisions={}
    for name,(n,_,best) in bounds.items():
        if name in protected:
            continue
        for other,(m,worst,_) in bounds.items():
            if (other!=name and n==m and len(worst)==len(best)
                    and all(a>b*(1+margin) for a,b in zip(worst,best))):
                decisions[name]=dict(dominated_by=other,observations=n,
                    candidate_best=best,reference_worst=worst,margin=margin,
                    status="deferred_screen_only")
                break
    return decisions


def validate_screen(rounds,screen_rounds,margin):
    if screen_rounds and not 2<=screen_rounds<rounds:
        raise ValueError("adaptive screening needs at least two fresh rounds and a remaining round")
    if not math.isfinite(margin) or margin<=0:
        raise ValueError("domination margin must be finite and positive")


def _run(cmd, timeout, env=None):
    # Kill the entire benchmark process group if the model load stalls or the
    # operator stops. A leftover GPU child would bias every subsequent arm.
    p = subprocess.Popen(cmd, start_new_session=True, env=env)
    try:
        return p.wait(timeout=timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        # The Python benchmark starts the GPU process in its own session.
        # SIGINT unwinds its try/finally and kills that separately owned group;
        # plain SIGTERM previously left it running after the campaign stopped.
        for sig in (signal.SIGINT, signal.SIGKILL):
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


def run_search(common, output, candidates, rounds, timeout, compare, launch=_run, *,
               screen_rounds=0, domination_margin=0.05):
    """Collect all arms in-place. No previous artifacts can be silently reused."""
    validate_screen(rounds,screen_rounds,domination_margin)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    trial_reports = {}
    base = candidates[0]
    summary = dict(scope="short-placement-screen", release_gate_eligible=False, complete=False,
                   axes=[list(x) for x in AXES] + [[f"long_{i}",stage]
                       for i in range(common.count("--long-prompt-file")) for stage in ("prefill","decode")],
                   trials=rows, pareto=[], ratios={}, deferred={},
                   planned_loads=len(candidates)*rounds)
    def save():
        p = output/"summary.tmp"
        p.write_text(json.dumps(summary, indent=2)+"\n")
        p.replace(output/"summary.json")
    save()
    try:
        boundary=CampaignBoundary(common)
    except (OSError,ValueError) as exc:
        summary["failure"]=str(exc)
        save()
        return 1
    active=list(candidates)
    for n in range(rounds):
        order = active if n % 2 == 0 else list(reversed(active))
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
                boundary.check()
                code = launch(cmd, timeout)
                row = dict(round=n+1, split=name, returncode=code, wall_s=time.monotonic()-start,
                           report=path.name if path.is_file() else None)
                rows.append(row)
                boundary.check()
                if code:
                    summary["failure"] = f"arm {name}: exit {code}; stopped before further board time"
                    save()
                    return 1
                report = json.loads(path.read_text())
                expected = name if name in ("off","auto") else "cuda"
                if (report.get("scope") != "short-placement-screen" or report.get("gpu2") != expected
                    or (expected == "cuda" and report.get("ffn_split_nv") != int(name))
                    or len(vector(report, report, compare) or [])!=len(summary["axes"])):
                    raise ValueError(f"arm {name}: unverified physical placement or missing measurement")
                if expected == "cuda" and (not report.get("gpu2_plans") or not all(
                        isinstance(p,str) and p.startswith(f"cuda {name}/") for p in report["gpu2_plans"].values())):
                    raise ValueError(f"arm {name}: requested split not observed")
                trial_reports[n,name] = report
                if (n,base) in trial_reports:
                    for measured in active:
                        if (n,measured) in trial_reports and len(vector(
                                trial_reports[n,base],trial_reports[n,measured],compare) or [])!=len(summary["axes"]):
                            raise ValueError(f"arm {measured}: unmatched workload/quality; stopped search")
            except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                summary["failure"] = str(exc) or "interrupted"
                save()
                return 1
            save()
        if screen_rounds and n+1==screen_rounds:
            observed={name:[vector(trial_reports[r,base],trial_reports[r,name],compare)
                            for r in range(n+1)] for name in active}
            summary["deferred"]=deferred_by_dominance(observed,domination_margin,protected={base})
            active=[name for name in active if name not in summary["deferred"]]
            save()
    eligible = []
    for name in active:
        vals = [vector(trial_reports[n,base], trial_reports[n,name], compare) for n in range(rounds)]
        if all(v is not None and len(v)==len(summary["axes"]) for v in vals):
            med = [statistics.median(x) for x in zip(*vals)]
            summary["ratios"][name] = dict(medians=med, minima=[min(x) for x in zip(*vals)],
                                           maxima=[max(x) for x in zip(*vals)])
            eligible.append((name,med))
        else:
            summary.setdefault("unpaired",[]).append(name)
    summary["pareto"] = pareto(eligible)
    summary["baseline"] = base
    summary["complete"] = len(eligible)==len(active)
    summary["loads_deferred"] = len(summary["deferred"])*(rounds-screen_rounds)
    save()
    return 0 if summary["complete"] else 1


def run_flag_search(common,output,flags,rounds,timeout,compare,compare_self,launch=_run,parent_env=None, *,
                    screen_rounds=0, domination_margin=0.05):
    """Shared *fresh* OFF baseline per round; never reuse timings across campaigns."""
    from kfd_flag_screen import baseline_opportunity
    from kfd_unified_bench import RUN_SUITES
    validate_screen(rounds,screen_rounds,domination_margin)
    output.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ if parent_env is None else parent_env)
    env.update({f:"0" for f in flags})
    common=common+["--observe-flags",",".join(flags)]
    axes=[list(x) for x in AXES] + [[f"long_{i}",stage]
             for i in range(common.count("--long-prompt-file")) for stage in ("prefill","decode")]
    summary=dict(scope="shared-baseline-single-flag-screen",release_gate_eligible=False,complete=False,
                 axes=axes,trials=[],ratios={},pareto=[],skipped={},deferred={},model_load_attempts=0,
                 independent_pair_loads=2*len(flags)*rounds,shared_upper_bound=(len(flags)+1)*rounds)
    values={f:[] for f in flags}
    def save():
        tmp=output/"summary.tmp"
        tmp.write_text(json.dumps(summary,indent=2)+"\n")
        tmp.replace(output/"summary.json")
    def run_arm(n,name,kwargs,ref=None):
        dest=output/f"round-{n+1}-{name}.json"
        cmd=common+["--output",str(dest)]
        if ref is not None:cmd+=["--baseline-json",str(ref)]
        t=time.monotonic()
        boundary.check()
        summary["model_load_attempts"]+=1  # attempted load; preflight may reject earlier
        rc=launch(cmd,timeout,kwargs)
        summary["trials"].append(dict(round=n+1,arm=name,returncode=rc,
                                      wall_s=time.monotonic()-t,report=dest.name if dest.is_file() else None))
        save()
        boundary.check()
        if not dest.is_file():
            raise ValueError(f"{name}: no observation report")
        doc=json.loads(dest.read_text())
        if doc.get("observed_flags")!=flags or doc.get("scope")!="short-placement-screen":
            raise ValueError(f"{name}: incorrect observation scope")
        return rc,dest,doc
    save()
    try:
        boundary=CampaignBoundary(common)
        for n in range(rounds):
            rc,ref,base=run_arm(n,"baseline",env.copy())
            if rc or base.get("active_trial") is not None or not compare_self(base,base).get("comparable"):
                raise ValueError("baseline rejected; further board time stopped")
            order=flags if n%2==0 else list(reversed(flags))
            for name in order:
                if name in summary["skipped"] or name in summary["deferred"]:continue
                if not baseline_opportunity(base,name,RUN_SUITES):
                    summary["skipped"][name]=f"round {n+1}: no completed eligible OFF opportunities; candidate not loaded"
                    save()
                    continue
                rc,_,cand=run_arm(n,name,{**env,name:"1"},ref)
                if cand.get("active_trial")!=name:
                    raise ValueError(f"{name}: wrong active flag")
                if rc:
                    # A clean but unadopted alternative cannot give a speed
                    # ratio. Only that candidate is discarded; any genuine
                    # workload/VRAM/swap/quality failure stops the campaign.
                    gates=cand.get("gates") or {}
                    if (gates.get("flag_adoption_ok") is False
                            and all(gates.get(k) is True for k in ("timings_ok","vram_ok","swap_ok","needle_ok","hash_parity_ok","artifact_set_stable"))
                            and all(v is not False for k,v in gates.items() if k!="flag_adoption_ok")
                            and cand.get("zero_swap_at_bounds") is True and cand.get("artifact_set_stable") is True):
                        summary["skipped"][name]="candidate not adopted; no measured ratio"
                        save()
                        continue
                    raise ValueError(f"{name}: failed measurement/safety gate")
                v=vector(base,cand,lambda a,b:compare(a,b,name))
                if v is None or len(v)!=len(axes):
                    raise ValueError(f"{name}: comparison was not matched")
                values[name].append(v)
                save()
            if screen_rounds and n+1==screen_rounds:
                observed={name:rows for name,rows in values.items()
                          if name not in summary["skipped"] and len(rows)==n+1}
                observed["baseline"]=[[1.0]*len(axes) for _ in range(n+1)]
                summary["deferred"]=deferred_by_dominance(observed,domination_margin,protected={"baseline"})
                save()
            if not any(f not in summary["skipped"] and f not in summary["deferred"] for f in flags):break
        eligible=[]
        for name in flags:
            rows=values[name]
            if name not in summary["skipped"] and name not in summary["deferred"] and len(rows)==rounds:
                med=[statistics.median(x) for x in zip(*rows)]
                summary["ratios"][name]=dict(medians=med,minima=[min(x) for x in zip(*rows)],
                                             maxima=[max(x) for x in zip(*rows)])
                eligible.append((name,med))
        summary["pareto"]=pareto(eligible)
        summary["complete"]=bool(eligible) or bool(summary["deferred"]) and all(
            name in summary["skipped"] or name in summary["deferred"] for name in flags)
        summary["candidate_loads_deferred"]=len(summary["deferred"])*(rounds-screen_rounds)
        save()
        return 0 if summary["complete"] else 1
    except (OSError,ValueError,KeyError,TypeError,subprocess.TimeoutExpired,KeyboardInterrupt) as exc:
        summary["failure"]=str(exc) or "interrupted"
        save()
        return 1


def main(argv=None):
    from kfd_unified_bench import matched_placement_screen,matched_flag_screen
    from kfd_flag_screen import parse_observed_flags,PF_TAIL,SORTED,COUNTER_FLAGS
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("binary","hsaco-dir","model","draft-model","depth-json","output-dir"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--splits", help="placement candidates (default off,auto)")
    p.add_argument("--flags",help="single-runtime-flag candidates; share one OFF baseline per round")
    p.add_argument("--gpu2",choices=("off","cuda","auto"),help="fixed placement for flag search (default auto)")
    p.add_argument("--ffn-split-nv",type=int,default=0,help="fixed explicit CUDA split for flag search")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--timeout", type=float, default=600., help="per arm, including model load")
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--shortlist",type=int,default=49152)
    p.add_argument("--dflash2",choices=("off","on","tree","tree-chain","tree32"),default="tree")
    p.add_argument("--card",default="auto")
    p.add_argument("--max-vram-mib",type=int,default=15872)
    p.add_argument("--include-wrap",action="store_true")
    p.add_argument("--memory-phases",action="store_true",help="collect explicit allocation-owner phase peaks")
    p.add_argument("--relay-phases",action="store_true",help="collect completed directional FFN/LM payload")
    p.add_argument("--round-bins",action="store_true",help="collect exact per-1024 output round work")
    p.add_argument("--long-prompt-file",action="append",type=Path,default=[])
    p.add_argument("--long-max-new",type=int,default=129)
    p.add_argument("--expected-model-sha256",default="auto",help="Actual digest (auto), historical pinned recipe (pinned), or explicit SHA-256")
    p.add_argument("--expected-draft-sha256",default="auto")
    p.add_argument("--variant",choices=("default","prefill1","prefill16","prefill32","prefill64","prefill128","prefill256","prefill512"),default="default")
    modes=p.add_mutually_exclusive_group()
    modes.add_argument("--plan",action="store_true",help="show upper-bound work, no GPU runs")
    modes.add_argument("--prepare",action="store_true",help="validate and warm exact input digests, no GPU or timing evidence")
    p.add_argument("--screen-rounds",type=int,default=0,
                   help="optional fresh paired rounds before deferring dominated candidates (0 tests all)")
    p.add_argument("--domination-margin",type=float,default=0.05,
                   help="required all-axis separation of observed ranges (fraction, screening only)")
    a=p.parse_args(argv)
    try:
        if a.flags:
            if a.splits is not None:raise ValueError("choose placement or single-flag search")
            candidates=parse_observed_flags(a.flags)
            gpu2=a.gpu2 or "auto"
            if gpu2=="off" and (a.ffn_split_nv or any(f in COUNTER_FLAGS for f in candidates)):
                raise ValueError("CUDA flag search needs fixed CUDA placement")
            if PF_TAIL in candidates and a.variant in ("prefill1","prefill16","prefill32","prefill64"):
                raise ValueError("PF tail requires PF128+")
            if SORTED in candidates and a.dflash2=="off":
                raise ValueError("sorted merge needs DFlash2")
        else:
            if a.gpu2 is not None or a.ffn_split_nv:
                raise ValueError("fixed GPU placement applies only to --flags")
            candidates=splits(a.splits or "off,auto")
        validate_screen(a.rounds,a.screen_rounds,a.domination_margin)
        long_cases(a.long_prompt_file,a.long_max_new)  # validate cheap inputs before starting any board work
    except (OSError,ValueError) as exc:
        p.error(str(exc))
    if not ((1 if a.flags else 2)<=len(candidates)<=16 and 1<=a.rounds<=5 and math.isfinite(a.timeout) and a.timeout>0
            and a.ctx>0 and a.shortlist>0 and a.max_vram_mib>0 and a.long_max_new<=a.ctx and a.ffn_split_nv>=0):
        p.error("2..16 placements and 1..5 rounds; finite positive timeout, context and limits required")
    common=[sys.executable,str(Path(__file__).with_name("kfd_unified_bench.py")),"--screen","--fail-fast"]
    for key in ("binary","hsaco-dir","model","draft-model","depth-json","ctx","shortlist","dflash2","card","max-vram-mib","expected-model-sha256","expected-draft-sha256","variant"):
        common.extend(("--"+key,str(getattr(a,key.replace("-","_")))))
    for option in ("include-wrap","memory-phases","relay-phases","round-bins"):
        if getattr(a,option.replace("-","_")):
            common.append("--"+option)
    for path in a.long_prompt_file:
        common.extend(("--long-prompt-file",str(path)))
    if a.long_prompt_file:
        common.extend(("--long-max-new",str(a.long_max_new)))
    if a.flags:
        common.extend(("--gpu2",gpu2))
        if a.ffn_split_nv:
            common.extend(("--ffn-split-nv",str(a.ffn_split_nv)))
    loads=(len(candidates)+1 if a.flags else len(candidates))*a.rounds
    if a.plan:
        print(json.dumps(dict(common=common,candidates=candidates,rounds=a.rounds,
                              model_loads=loads, max_prompt_runs=((8 if a.include_wrap else 7)+len(a.long_prompt_file))*loads,
                              independent_pair_loads=2*len(candidates)*a.rounds if a.flags else None,
                              timeout_per_arm_s=a.timeout,screen_rounds=a.screen_rounds,
                              domination_margin=a.domination_margin,release_gate_eligible=False),indent=2))
        return 0
    if a.prepare:
        from kfd_unified_bench import prepare_artifacts, load_prompt_suites, load_stable_json
        try:
            load_prompt_suites(a.depth_json,data=load_stable_json(a.depth_json))
            prepared=prepare_artifacts(a.binary,a.hsaco_dir,a.model,a.draft_model,
                    expected_model=a.expected_model_sha256,expected_draft=a.expected_draft_sha256)
        except (OSError,ValueError,TypeError,KeyError,IndexError,ImportError) as exc:
            p.error(f"offline preparation: {exc}")
        print(json.dumps(dict(scope="offline-input-preparation",gpu_executed=False,
                              release_gate_eligible=False,hashes=prepared["hashes"],
                              cache_hits=sum(fp.cache_hit for fp in prepared["artifacts"].values()),
                              artifact_count=len(prepared["artifacts"])),indent=2))
        return 0
    if a.flags:
        return run_flag_search(common,a.output_dir,candidates,a.rounds,a.timeout,
                               matched_flag_screen,matched_placement_screen,screen_rounds=a.screen_rounds,
                               domination_margin=a.domination_margin)
    return run_search(common,a.output_dir,candidates,a.rounds,a.timeout,matched_placement_screen,
                      screen_rounds=a.screen_rounds,domination_margin=a.domination_margin)


def interrupt_on_term(signum, frame):
    raise KeyboardInterrupt


if __name__=="__main__":
    signal.signal(signal.SIGTERM, interrupt_on_term)
    raise SystemExit(main())
