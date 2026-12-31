"""Native SM86 block32 FFN fixture intake (not model/speed qualification)."""
from __future__ import annotations
from contextlib import redirect_stdout
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import time

from tools.artifact_fingerprint import fingerprint
from tools import synthetic_receipt_cache as reuse

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/"engine/src/kfd_native"
TARGET="bench_cuda_q8_ffn_sm86"
ROWS=(1,2,16,17,32,33,48,49,64,65,129)
TRIPLES={"Q8_0":((8,8,8),),"Q4_0":((2,2,2),(2,8,8),(8,2,2))}
EXPECT_ROWS=[(lane,m) for m in ROWS for lane in ("i8","f16","out-f16",*(("graph",) if m in (1,16) else ()))]


def select(plan):
    covered=[];other=[];shapes=[];unsupported=[];modes=set()
    for row in plan.get("native_ffn_triplets",[]):
        wires=tuple(row["wire_ids"]);h,f=row["hidden"],row["ff"]
        if not set(wires)<={2,8}:
            unsupported.append({**row,"reason":"not a Q4_0/Q8_0 block32 fixture combination"})
            continue
        # Native FFN upload requires both full superblock widths.
        if h<=0 or f<=0 or h%256 or f%256:
            shapes.append({**row,"reason":"native FFN H and FF require 256 alignment"})
            continue
        mode="Q4_0" if 2 in wires else "Q8_0"
        modes.add(mode)
        dst=covered if wires in TRIPLES[mode] else other
        dst.append({**row,"fixture_mode":mode})
    return dict(selected_modes=[m for m in TRIPLES if m in modes],exact_quant_triplets=covered,
                other_quant_triplets=other,shape_exclusions=shapes,format_exclusions=unsupported,
                fixed_fixture_hidden=512,fixed_fixture_ff=256,
                build_targets=[TARGET] if modes else [],candidate_shapes_not_executed=True,
                comparison_kind="new-capability-admission-only; disabled upload is a rejection, not speed baseline",
                scope="native SM86 synthetic block32 FFN numerical parity; not actual model shape/router/placement/speed",
                model_supported=False,release_gate_eligible=False)


def _f32(x):
    return struct.unpack("<f",struct.pack("<f",x))[0]


def receipt_ok(mode,uuid,log):
    identity=re.findall(r"^\[STRATA FIXTURE\] native-sm86-block32-v1 format=(\w+) uuid=(GPU-[0-9a-fA-F-]+)$",log,re.M)
    if len(identity)!=1 or identity[0][0]!=mode or identity[0][1].lower()!=uuid.lower():
        return False
    if "[FAIL]" in log or "[SKIP]" in log:return False
    sections=re.split(r"^\[BLOCK32 FIXTURE\] gate=(\d+) up=(\d+) down=(\d+)$",log,flags=re.M)
    if len(sections)!=1+4*len(TRIPLES[mode]):return False
    for i,triplet in enumerate(TRIPLES[mode]):
        q=1+4*i
        if tuple(map(int,sections[q:q+3]))!=triplet:return False
        section=sections[q+3]
        if section.count("[PASS] SM86 synthetic block32 FFN")!=1:return False
        values=re.findall(r"^block32 (i8|f16|out-f16|graph) M=(\d+) relative_l2=(\S+) max_abs_error=(\S+) max_ref=(\S+)$",section,re.M)
        if [(lane,int(m)) for lane,m,*_ in values]!=EXPECT_ROWS:return False
        for lane,m,rel,err,maxref in values:
            try:
                rel,err,maxref=map(float,(rel,err,maxref))
                if not all(math.isfinite(v) and v>=0 for v in (rel,err,maxref)):return False
                # Match the fixture's float32 error envelope. The one-ulp
                # upward allowance avoids CPU compiler FMA rounding differences.
                limit=_f32(_f32(.0005)+_f32(_f32(.005)*_f32(maxref)))
                bound=limit+abs(limit)*2**-23
                if rel>.003 or err>bound:return False
            except (ValueError,OverflowError):return False
    return True


def run(plan,build,uuid,*,build_selected=False,jobs=4,timeout=600,reuse_dir=None):
    from tools.cmake_target_loop import cache_snapshot,run as target_loop
    from tools.kfd_placement_screen import zero_swap_used
    from tools.kfd_unified_bench import read_pswp,SWAP_COUNTERS
    from tools.strata_mixed_native_config import verify_nv_gpu,FILTERS
    report=select(plan);plan["native_cuda_ffn"]=report
    if not report["selected_modes"]:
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
        defines=["STRATA_KFD_ENABLE_CUDA_SM86=ON"]
        if "STRATA_BUILD_OFFLINE_HSACO" in snap["values"]:
            defines.append("STRATA_BUILD_OFFLINE_HSACO="+snap["values"]["STRATA_BUILD_OFFLINE_HSACO"])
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
    def artifact_swap_current(proof=None):
        return (all(f.still_current(p) for p,f in known.items())
                and (proof is None or proof.current()) and zero_swap_used() and read_pswp()==before)
    report.update(gpu_uuid=verified,gpu_bdf=bdf,binary_sha256=known[exe].sha256,results=[])
    rc=0
    pending=[]
    for mode in report["selected_modes"]:
        if rc:
            report["results"].append(dict(mode=mode,status="NOT_EXECUTED_AFTER_FAILURE",current_board_execution_complete=False))
            continue
        argv=[str(exe),*(["--q4"] if mode=="Q4_0" else [])]
        proof=reuse.identity(exe,argv,env,build,"cuda",gpu_id,boot,deps,known=known) if deps is not None else None
        if not artifact_swap_current(proof):
            raise ValueError("native CUDA fixture inputs changed before execution")
        cached=store.find(proof.key,lambda log:receipt_ok(mode,verified,log)) if proof else None
        if cached is not None and artifact_swap_current(proof):
            report["results"].append(dict(mode=mode,argv=argv,status="PRIOR_SYNTHETIC_RECEIPT_REUSED",
                    synthetic_receipt_ok=True,executed_this_run=False,current_board_execution_complete=False,wall_s=None,
                    prior_receipt_utc=cached["created_utc"],receipt_key=proof.key))
            continue
        if not artifact_swap_current(proof):raise ValueError("native CUDA fixture inputs changed before launch")
        start=time.monotonic()
        try:
            proc=subprocess.run(argv,cwd=build,env=env,capture_output=True,text=True,timeout=timeout,check=False)
        except subprocess.TimeoutExpired:
            report["results"].append(dict(mode=mode,status="SELECTED_SYNTHETIC_FIXTURE_FAILED",
                                          reason="timeout",current_board_execution_complete=False))
            rc=1
            continue
        wall=time.monotonic()-start
        passed=proc.returncode==0 and receipt_ok(mode,verified,proc.stdout) and artifact_swap_current(proof)
        if passed and proof is not None:pending.append((proof,proc.stdout))
        report["results"].append(dict(mode=mode,argv=argv,status="SELECTED_SYNTHETIC_FIXTURE_PASS" if passed else "SELECTED_SYNTHETIC_FIXTURE_FAILED",
                    synthetic_receipt_ok=passed,executed_this_run=True,current_board_execution_complete=passed,
                    wall_s=wall,returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr,
                    receipt_key=proof.key if proof else None))
        rc=0 if passed else 1
    if verify_nv_gpu(uuid)!=(verified,bdf) or not artifact_swap_current():
        for row in report["results"]:
            row.update(status="FIXTURE_ARTIFACT_OR_BOARD_CHANGED",synthetic_receipt_ok=False,current_board_execution_complete=False)
        rc=1
    else:
        for proof,stdout in pending:
            if proof.current():store.save(proof.key,stdout)
    reused=any(r.get("executed_this_run") is False for r in report["results"])
    report.update(status="SELECTED_SYNTHETIC_FIXTURE_FAILED" if rc else
                         "PRIOR_SYNTHETIC_RECEIPTS_REUSED" if reused else "SELECTED_SYNTHETIC_FIXTURE_PASS",
                  current_board_execution_complete=not rc and not reused)
    return rc
