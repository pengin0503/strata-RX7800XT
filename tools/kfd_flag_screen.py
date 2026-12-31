"""One runtime-flag screening A/B, separate from matched placement comparisons."""
from __future__ import annotations
import hashlib
import json
import re

SORTED="STRATA_GLIMMER_DF2_SORTED_MERGE"
PF_TAIL="STRATA_KFD_PF_CU_TAIL"
COUNTER_FLAGS=("STRATA_CUDA_SM86_FUSE_Q45_M1","STRATA_CUDA_SM86_CP_ASYNC_MT1","STRATA_CUDA_SM86_FUSE_Q6_GU","STRATA_CUDA_SM86_ROW_SCALE_NATIVE","STRATA_CUDA_SM86_DUAL_SHAPE_GRAPH","STRATA_CUDA_SM86_TAIL48","STRATA_CUDA_SM86_BLOCK32_M1_SHARE_X","STRATA_CUDA_SM86_BLOCK32_MMA_SHARE_X")
FLAGS=(SORTED,PF_TAIL,*COUNTER_FLAGS)
OBSERVABLE_FLAGS=FLAGS  # CUDA completion receipts supplied by the paired R6 engine patch
DIGEST=re.compile(r"[a-f0-9]{64}")


def parse_observed_flags(value):
    flags=value.split(",")
    if len(flags)!=len(set(flags)) or any(f not in OBSERVABLE_FLAGS for f in flags):
        raise ValueError("use distinct supported runtime receipt flag names")
    return flags


def recorded_trial(report,name):
    """Legacy single trial or one explicitly observed member of a shared run."""
    if "flag_trials" in report:
        rows=report.get("flag_trials") or {}
        names=report.get("observed_flags")
        if not isinstance(names,list) or len(set(names))!=len(names) or set(names)!=set(rows):
            return {}
        return rows.get(name) or {}
    return report.get("flag_trial") or {}


def request_info(name,env):
    if name not in FLAGS:
        raise ValueError("unsupported comparison flag")
    val=env.get(name,"0")
    if val not in ("0","1"):
        raise ValueError(f"{name} must be explicitly 0, 1, or absent")
    rest={k:v for k,v in env.items() if k!=name}
    return dict(name=name,requested=int(val),
                other_env_sha256=hashlib.sha256(json.dumps(rest,sort_keys=True).encode()).hexdigest())


def observe(name,requested,stdout,rows):
    """A request is not a receipt; returns None when runtime adoption is unproved."""
    if name==SORTED:
        # The startup "active" line is not evidence: CopyOnly skips the
        # neural IB. Only the fence-completed neural counter can prove use.
        prefix="[STRATA FLAG] "+name+" "
        lines=[v for v in stdout.splitlines() if v.startswith(prefix)]
        if len(lines)!=1: return None
        m=re.fullmatch(re.escape(prefix)+r"selected=(0|[1-9]\d*) neural=([1-9]\d*)",lines[0])
        if not m: return None
        selected,neural=map(int,m.groups())
        counts=[r.get("spec_rounds") for r in rows]
        if (not counts or not all(type(x) is int and x>=0 for x in counts)
                or neural>sum(counts) or selected!=(neural if requested else 0)):
            return None
        return dict(method="completed-neural-ib",selected=selected,neural=neural)
    if name==PF_TAIL:
        prefix="[STRATA FLAG] "+name+" "
        lines=[v for v in stdout.splitlines() if v.startswith(prefix)]
        if len(lines)!=1: return None
        m=re.fullmatch(re.escape(prefix)+r"selected=(0|[1-9]\d*) eligible=([1-9]\d*)",lines[0])
        if not m: return None
        selected,eligible=map(int,m.groups())
        if selected!=(eligible if requested else 0): return None
        return dict(method="completed-eligible-prefill-projections",selected=selected,eligible=eligible)
    if name in COUNTER_FLAGS:
        prefix="[STRATA FLAG] "+name+" "
        lines=[line for line in stdout.splitlines() if line.startswith(prefix)]
        if len(lines)!=1: return None
        m=re.fullmatch(re.escape(prefix)+r"selected=(0|[1-9]\d*) eligible=([1-9]\d*)",lines[0])
        if not m:return None
        selected,eligible=map(int,m.groups())
        if selected!=(eligible if requested else 0):return None
        return dict(method="completed-eligible-cuda-executions",selected=selected,eligible=eligible)
    return None


def evaluate(base,cand,name,compare,suites):
    reasons=[]
    def need(ok,msg):
        if not ok: reasons.append(msg)
    try:
        need(name in FLAGS,"unsupported flag")
        envs=[]
        originals=[]
        neural_counts=[]
        eligible_counts=[]
        for side, rep, requested in (("baseline",base,0),("candidate",cand,1)):
            trial=recorded_trial(rep,name)
            need(trial.get("name")==name and type(trial.get("requested")) is int
                 and trial["requested"]==requested,f"{side}: flag request missing or wrong")
            rest=trial.get("other_env_sha256")
            need(isinstance(rest,str) and DIGEST.fullmatch(rest),f"{side}: missing other-environment identity")
            envs.append(rest)
            orig=rep["placement_context"]["env_sha256"]
            need(isinstance(orig,str) and DIGEST.fullmatch(orig),f"{side}: missing original environment identity")
            originals.append(orig)
            need(rep.get("execution_mode")=="single_load",f"{side}: not one batch process")
            rows=[r for suite in suites for r in rep.get(suite,[])]
            rounds=[r.get("spec_rounds") for r in rows]
            valid_rounds=bool(rounds) and all(type(r) is int and r>=0 for r in rounds)
            need(valid_rounds,f"{side}: missing actual speculative round counts")
            observed=trial.get("observed_processes") or {}
            need(set(observed)=={"batch"},f"{side}: missing batch adoption receipt")
            receipt=observed.get("batch") or {}
            if name==SORTED:
                neural=receipt.get("neural")
                need(valid_rounds and type(neural) is int and 0<neural<=sum(rounds)
                     and receipt.get("method")=="completed-neural-ib"
                     and type(receipt.get("selected")) is int
                     and receipt["selected"]==(neural if requested else 0),
                     f"{side}: sorted-merge successful neural IB receipt missing")
                neural_counts.append(neural)
            elif name==PF_TAIL:
                eligible=receipt.get("eligible")
                need(type(eligible) is int and eligible>0
                     and receipt.get("method")=="completed-eligible-prefill-projections"
                     and type(receipt.get("selected")) is int
                     and receipt["selected"]==(eligible if requested else 0),
                     f"{side}: eligible PF projection completion receipt missing")
                eligible_counts.append(eligible)
            else:
                eligible=receipt.get("eligible")
                need(type(eligible) is int and eligible>0
                     and receipt.get("method")=="completed-eligible-cuda-executions"
                     and type(receipt.get("selected")) is int
                     and receipt["selected"]==(eligible if requested else 0),
                     f"{side}: eligible CUDA completion receipt missing")
                eligible_counts.append(eligible)
            if name.startswith("STRATA_CUDA_"):
                need(rep.get("gpu2") in ("cuda","auto"),f"{side}: CUDA trial not on a CUDA placement")
        if name==SORTED: need(neural_counts[0]==neural_counts[1],"completed neural IB count changed")
        if name!=SORTED: need(eligible_counts[0]==eligible_counts[1],"completed eligible operation count changed")
        need(envs[0]==envs[1],"other environment changed")
        need(originals[0]!=originals[1],"full environment did not change")
        for key in ("observed_flags","scope","gpu2","ffn_split_nv","gpu2_plans","gpu2_graph_disabled","dflash2",
                    "variant","kv_2bit","batch_kv","wmma_tail","max_vram_mib"):
            need(base.get(key)==cand.get(key),f"different {key}")
        for suite in suites:
            need([r["spec_rounds"] for r in base.get(suite,[])]==
                 [r["spec_rounds"] for r in cand.get(suite,[])],f"{suite}: speculative work changed")
        if not reasons:
            # Preserve strict placement validation, but compare a separately
            # generated identity of *all* other env vars in this mode only.
            # Neither original report nor placement comparator is modified.
            a={**base,"placement_context":{**base["placement_context"],"env_sha256":envs[0]}}
            b={**cand,"placement_context":{**cand["placement_context"],"env_sha256":envs[1]}}
            result=compare(a,b)
            if result.get("comparable"):
                return {**result,"comparison":"single-runtime-flag","flag":name}
            reasons.extend(result.get("reasons",["placement/quality mismatch"]))
    except (ValueError,TypeError,KeyError,AttributeError,OverflowError):
        reasons.append("malformed flag trial")
    return dict(comparable=False,reasons=reasons,rates=None,release_gate_eligible=False,
                comparison="single-runtime-flag",flag=name)
