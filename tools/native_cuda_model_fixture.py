"""Native SM86 block32 FFN fixture intake (not model/speed qualification)."""
from __future__ import annotations
from contextlib import redirect_stdout
import math
import hashlib
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import time

from tools.artifact_fingerprint import fingerprint
from tools import synthetic_receipt_cache as reuse
from tools.native_fixture_registry import load_registry,standalone_defines

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/"engine/src/kfd_native"
TARGET="bench_cuda_q8_ffn_sm86"
ROWS=(1,2,16,17,32,33,48,49,64,65,129)
TRIPLES={"Q8_0":((8,8,8),),"Q4_0":((2,2,2),(2,8,8),(8,2,2)),
         "IQ4_NL":((20,20,20),(20,8,2),(8,20,20)),
         "Q4_1":((3,3,3),(3,20,8),(20,3,2))}
WIRES={8:("Q8_0","STRATA_CUDA_SM86_Q8_FFN"),2:("Q4_0","STRATA_CUDA_SM86_Q4_0_FFN"),
       20:("IQ4_NL","STRATA_CUDA_SM86_IQ4_NL_FFN"),3:("Q4_1","STRATA_CUDA_SM86_Q4_1_FFN")}
BATCH_LIMIT=8
EXPECT_ROWS=[(lane,m) for m in ROWS for lane in ("i8","f16","out-f16",*(("graph",) if m in (1,16) else ()))]


def select(plan,exact=False,share_x=False):
    covered=[];other=[];shapes=[];unsupported=[];modes=set();actual=set()
    registry=load_registry()
    available={w for w,(name,enable) in WIRES.items()
               if registry.get(w,{}).get("name")==name and registry.get(w,{}).get("cuda_enable_env")==enable}
    for row in plan.get("native_ffn_triplets",[]):
        wires=tuple(row["wire_ids"]);h,f=row["hidden"],row["ff"]
        if len(wires)!=3 or not set(wires)<=available:
            unsupported.append({**row,"reason":"unregistered or unsupported native block32 FFN wire combination"})
            continue
        if h<=0 or f<=0 or h%256 or f%256:
            shapes.append({**row,"reason":"native FFN H and FF require 256 alignment"})
            continue
        actual.add(wires)
        mode=next((m for m,triples in TRIPLES.items() if wires in triples),
                  next(m for w,(m,_) in reversed(WIRES.items()) if w in wires))
        modes.add(mode)
        dst=covered if wires in TRIPLES[mode] else other
        dst.append({**row,"fixture_mode":mode,"actual_triplet_scheduled":True})
    wanted=set(actual);preset_exclusions=[]
    if not exact:
        for mode in modes:
            for triple in TRIPLES[mode]:
                if set(triple)<=available:wanted.add(triple)
                else:preset_exclusions.append(dict(mode=mode,wire_ids=list(triple),reason="runtime codec not registered"))
    return dict(selected_modes=[m for m in TRIPLES if m in modes],exact_quant_triplets=covered,
                other_quant_triplets=other,shape_exclusions=shapes,format_exclusions=unsupported,
                requested_triplets=[list(t) for t in sorted(wanted)],actual_triplets=[list(t) for t in sorted(actual)],
                legacy_preset_coverage_retained=not exact and not preset_exclusions,
                preset_coverage_exclusions=preset_exclusions,exact_triplet_screen=exact,
                share_x_parity_requested=share_x,
                fixed_fixture_hidden=512,fixed_fixture_ff=256,
                build_targets=[TARGET] if wanted else [],candidate_shapes_not_executed=True,
                comparison_kind="new-capability-admission-only; disabled upload is a rejection, not speed baseline",
                scope="native SM86 synthetic block32 FFN numerical parity; not actual model shape/router/placement/speed",
                model_supported=False,release_gate_eligible=False)


def _f32(x):
    return struct.unpack("<f",struct.pack("<f",x))[0]


def numeric_sections(log):
    if "[FAIL]" in log or "[SKIP]" in log:return None
    sections=re.split(r"^\[BLOCK32 FIXTURE\] gate=(\d+) up=(\d+) down=(\d+)$",log,flags=re.M)
    if len(sections)<5 or (len(sections)-1)%4:return None
    triplets=[]
    for i in range(1,len(sections),4):
        triplet=tuple(map(int,sections[i:i+3]))
        if triplet in triplets or not set(triplet)<=set(WIRES):return None
        triplets.append(triplet)
        section=sections[i+3]
        if section.count("[PASS] SM86 synthetic block32 FFN")!=1:return None
        values=re.findall(r"^block32 (i8|f16|out-f16|graph) M=(\d+) relative_l2=(\S+) max_abs_error=(\S+) max_ref=(\S+)$",section,re.M)
        if [(lane,int(m)) for lane,m,*_ in values]!=EXPECT_ROWS:return None
        for lane,m,rel,err,maxref in values:
            try:
                rel,err,maxref=map(float,(rel,err,maxref))
                if not all(math.isfinite(v) and v>=0 for v in (rel,err,maxref)):return None
                limit=_f32(_f32(.0005)+_f32(_f32(.005)*_f32(maxref)))
                bound=limit+abs(limit)*2**-23
                if rel>.003 or err>bound:return None
            except (ValueError,OverflowError):return None
    return triplets


def receipt_ok(mode,uuid,log):
    identity=re.findall(r"^\[STRATA FIXTURE\] native-sm86-block32-v1 format=(\w+) uuid=(GPU-[0-9a-fA-F-]+)$",log,re.M)
    markers=[line for line in log.splitlines() if line.startswith("[STRATA FIXTURE] native-sm86-block32-")]
    if len(markers)!=1 or len(identity)!=1 or identity[0][0]!=mode or identity[0][1].lower()!=uuid.lower():return False
    return numeric_sections(log)==list(TRIPLES[mode])


def batch_receipts(uuid,log):
    triplets=numeric_sections(log)
    if not triplets or len(triplets)>BATCH_LIMIT:return None
    rows=re.findall(r"^\[STRATA FIXTURE\] native-sm86-block32-triplet-v1 gate=(\d+) up=(\d+) down=(\d+) uuid=(GPU-[0-9a-fA-F-]+)$",log,re.M)
    batches=re.findall(r"^\[STRATA FIXTURE\] native-sm86-block32-triplet-batch-v1 count=(\d+) uuid=(GPU-[0-9a-fA-F-]+)$",log,re.M)
    markers=[line for line in log.splitlines() if line.startswith("[STRATA FIXTURE] native-sm86-block32-")]
    if (len(markers)!=len(triplets)+1 or len(batches)!=1 or batches[0][0]!=str(len(triplets)) or batches[0][1].lower()!=uuid.lower()
            or [(int(g),int(u),int(d)) for g,u,d,_ in rows]!=triplets
            or any(gpu.lower()!=uuid.lower() for *_,gpu in rows)):return None
    if not log.rstrip().endswith(f"count={len(triplets)} uuid={batches[0][1]}"):return None
    # Each receipt must follow its own successful numerical section.
    sections=re.split(r"^\[BLOCK32 FIXTURE\] gate=(\d+) up=(\d+) down=(\d+)$",log,flags=re.M)
    for i,triple in enumerate(triplets):
        body=sections[4+4*i]
        local=re.search(r"^\[STRATA FIXTURE\] native-sm86-block32-triplet-v1",body,re.M)
        if local is None or local.start()<body.index("[PASS] SM86 synthetic block32 FFN"):return None
    return triplets


def triplet_argv(exe,triplets,share_x=False):
    return [str(exe),*(a for triple in triplets for a in ["--triplet",*map(str,triple)]),
            *(["--share-x"] if share_x else [])]


def triplet_key(proof):
    return hashlib.sha256(b"strata-native-sm86-triplet-v1\0"+proof.key.encode("ascii")).hexdigest()


def run(plan,build,uuid,*,build_selected=False,jobs=4,timeout=600,reuse_dir=None,exact=False,share_x=False):
    from tools.qualification_environment import validate_execution_environment
    validate_execution_environment(os.environ)
    from tools.cmake_target_loop import cache_snapshot,run as target_loop
    from tools.kfd_placement_screen import zero_swap_used
    from tools.kfd_unified_bench import read_pswp,SWAP_COUNTERS
    from tools.strata_mixed_native_config import verify_nv_gpu,FILTERS
    report=select(plan,exact,share_x);plan["native_cuda_ffn"]=report
    if not report["requested_triplets"]:
        report.update(status="NO_MATCHING_NATIVE_CUDA_FFN_PRIMITIVE",current_board_execution_complete=False)
        return 1
    before=read_pswp()
    if not zero_swap_used() or set(before)!=set(SWAP_COUNTERS):raise ValueError("swap is in use or observations unavailable")
    verified,bdf=verify_nv_gpu(uuid)
    build=Path(build).resolve()
    snap=cache_snapshot(build,SOURCE)
    if snap is None or snap["values"].get("STRATA_KFD_ENABLE_CUDA_SM86")!="ON":
        raise ValueError("configure standalone KFD build with STRATA_KFD_ENABLE_CUDA_SM86=ON first")
    if build_selected:
        defines=standalone_defines(snap["values"])
        def launch(cmd,**kwargs):return subprocess.run(cmd,stdout=sys.stderr,**kwargs)
        with redirect_stdout(sys.stderr):
            report["incremental_fixture_build"]=target_loop(SOURCE,build,defines,[TARGET],jobs,launch=launch)
    if not zero_swap_used() or read_pswp()!=before or verify_nv_gpu(uuid)!=(verified,bdf):
        raise ValueError("board or swap changed during native CUDA fixture setup")
    exe=build/TARGET
    if not exe.is_file() or build not in exe.resolve(strict=True).parents or not os.access(exe,os.X_OK):
        raise ValueError("build the selected local native CUDA FFN fixture first")
    env={k:v for k,v in os.environ.items() if k not in FILTERS and not k.startswith("STRATA_")}
    env["CUDA_VISIBLE_DEVICES"]=verified
    known={exe:fingerprint(exe)}
    store=reuse.ReceiptStore(reuse_dir) if reuse_dir is not None else None
    boot=reuse.boot_identity("cuda") if store else None
    deps=reuse.linked_dependencies(exe,env,"cuda") if boot else None
    gpu_id=verified+"@"+bdf
    template=reuse.identity_template(exe,env,build,"cuda",gpu_id,boot,deps,known=known) if deps is not None else None
    proofs=[]
    def artifact_swap_current(proof=None):
        return (all(f.still_current(p) for p,f in known.items())
                and (proof is None or proof.current()) and all(p.loader_current() for p in proofs) and zero_swap_used() and read_pswp()==before)
    report.update(gpu_uuid=verified,gpu_bdf=bdf,binary_sha256=known[exe].sha256,results=[])
    rc=0
    pending=[]
    missing=[]
    cases={}
    # Stable fixture inputs depend on actual gate/up/down wire IDs, not on
    # preset or batch order. Reuse only members of complete prior batches.
    for raw in report["requested_triplets"]:
        triple=tuple(raw)
        argv=triplet_argv(exe,[triple],share_x)
        proof=template.make(argv) if template is not None else None
        if proof is not None and not proofs:proofs.append(proof)
        key=triplet_key(proof) if proof else None
        cases[triple]=(proof,key)
        if not artifact_swap_current(proof):
            raise ValueError("native CUDA fixture inputs changed before receipt reuse")
        cached=store.find(key,lambda log,t=triple:t in (batch_receipts(verified,log) or ())) if proof else None
        if cached is not None and artifact_swap_current(proof):
            report["results"].append(dict(triplets=[raw],argv=argv,status="PRIOR_SYNTHETIC_RECEIPT_REUSED",
                    synthetic_receipt_ok=True,executed_this_run=False,current_board_execution_complete=False,wall_s=None,
                    prior_receipt_utc=cached["created_utc"],receipt_key=key,
                    prior_batch_triplets=[list(t) for t in batch_receipts(verified,cached["stdout"])]))
        else:missing.append(triple)
    for start_index in range(0,len(missing),BATCH_LIMIT):
        batch=missing[start_index:start_index+BATCH_LIMIT]
        as_lists=[list(t) for t in batch]
        if rc:
            report["results"].append(dict(triplets=as_lists,status="NOT_EXECUTED_AFTER_FAILURE",current_board_execution_complete=False))
            continue
        argv=triplet_argv(exe,batch,share_x)
        proof=template.make(argv) if template is not None else None
        if not artifact_swap_current(proof):raise ValueError("native CUDA fixture inputs changed before launch")
        start=time.monotonic()
        try:
            proc=subprocess.run(argv,cwd=build,env=env,capture_output=True,text=True,timeout=timeout,check=False)
        except subprocess.TimeoutExpired:
            report["results"].append(dict(triplets=as_lists,status="SELECTED_SYNTHETIC_FIXTURE_FAILED",
                                          reason="timeout",current_board_execution_complete=False))
            rc=1
            continue
        wall=time.monotonic()-start
        passed=proc.returncode==0 and batch_receipts(verified,proc.stdout)==batch and artifact_swap_current(proof)
        if passed and proof is not None:
            for triple in batch:
                one,key=cases[triple]
                pending.append((one,key,proc.stdout))
        report["results"].append(dict(triplets=as_lists,argv=argv,status="SELECTED_SYNTHETIC_FIXTURE_PASS" if passed else "SELECTED_SYNTHETIC_FIXTURE_FAILED",
                    synthetic_receipt_ok=passed,executed_this_run=True,current_board_execution_complete=passed,
                    wall_s=wall,returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr,
                    receipt_keys=[cases[t][1] for t in batch] if proof else []))
        rc=0 if passed else 1
    if (verify_nv_gpu(uuid)!=(verified,bdf) or not artifact_swap_current()
            or (boot is not None and reuse.boot_identity("cuda")!=boot)):
        for row in report["results"]:
            row.update(status="FIXTURE_ARTIFACT_OR_BOARD_CHANGED",synthetic_receipt_ok=False,current_board_execution_complete=False)
        rc=1
    else:
        for proof,key,stdout in pending:
            if proof.current():store.save(key,stdout)
    reused=any(r.get("executed_this_run") is False for r in report["results"])
    report.update(status="SELECTED_SYNTHETIC_FIXTURE_FAILED" if rc else
                         "PRIOR_SYNTHETIC_RECEIPTS_REUSED" if reused else "SELECTED_SYNTHETIC_FIXTURE_PASS",
                  current_board_execution_complete=not rc and not reused)
    return rc
