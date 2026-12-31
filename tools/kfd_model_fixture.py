"""Native KFD Q8/Q4 block32 projection fixtures, not model/speed qualification.

No model weights are loaded. Only the fixed existing model-free KFD fixture
is claimed, and native KFD's auto-selected device must be uniquely provable.
"""
from __future__ import annotations
from collections import Counter
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from tools.artifact_fingerprint import fingerprint
from tools import synthetic_receipt_cache as reuse

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/"engine/src/kfd_native"
TARGET="bench_kfd_q8_projection"
HSACO=("glimmer_dflash2_gfx1101.gfx1101.hsaco","glimmer_q8_projection_gfx1101.gfx1101.hsaco")
FORMATS={
    "Q8_0":dict(wire=8,hsaco=HSACO,target="build_kfd_q8_projection_fixture",block=34,key="kfd_q8_projection",args=[]),
    "Q4_0":dict(wire=2,hsaco=("glimmer_q4_0_projection_gfx1101.gfx1101.hsaco",),
                target="build_kfd_q4_projection_fixture",block=18,key="kfd_q4_projection",args=["--q4_0"]),
}
CASES=[(m,s) for m in (1,8,16,17,31,32,64,128,512) for s in (1,2,4) if m<=64 or s==1]
COMPARISONS=sum(m*s*80 for m,s in CASES)
DIRECT_TARGET="glimmer_block32_m1_gfx1101_hsaco"
DIRECT_HSACO="glimmer_block32_m1_gfx1101.gfx1101.hsaco"


def select(plan,fmt="Q8_0"):
    config=FORMATS[fmt]
    recognized=Counter()
    unknown=Counter()
    for row in plan.get("dense",[]):
        if row["wire_id"]==config["wire"] and row["format"]==fmt:
            for item in row.get("shape_counts",[]):
                recognized[tuple(item["shape"])]+=item["tensors"]
    for row in plan.get("unclassified",[]):
        if (row["wire_id"]==config["wire"] and row["format"]==fmt and len(row["shape"])==2
                and row["role"].endswith(".weight")):
            unknown[tuple(row["shape"])]+=row["tensors"]
    aligned=[];excluded=[]
    for k,n in sorted(recognized.keys()|unknown.keys()):
        item=dict(shape=[k,n],recognized_tensors=recognized[k,n],unclassified_tensors=unknown[k,n])
        if k>0 and n>0 and k%256==0 and n%16==0:
            aligned.append(item)
        else:excluded.append({**item,"reason":"Tile16 requires K multiple of 256 and N multiple of 16"})
    return dict(selected=bool(aligned),format=fmt,aligned_candidates=aligned,shape_exclusions=excluded,
                fixed_fixture_shape=[1024,80],fixture_m_rows=sorted({m for m,s in CASES}),
                fixture_splits=[1,2,4],build_targets=[config["target"]] if aligned else [],
                scope="fixed synthetic KFD projection numerical parity; not actual model shape or graph admission",
                comparison_kind="new-capability-admission-only" if fmt=="Q4_0" else "synthetic-M16-M32-and-CPU-parity",
                model_supported=False,release_gate_eligible=False)


def device_identity(nodes=Path("/sys/devices/virtual/kfd/kfd/topology/nodes"),drm=Path("/sys/class/drm")):
    """Match native KfdDriver auto-selection; never use ROCm visibility masks."""
    found=[]
    for node in sorted(nodes.glob("[0-9]*")):
        gpu_id=int((node/"gpu_id").read_text())
        if not gpu_id:continue
        props=dict(line.split() for line in (node/"properties").read_text().splitlines() if len(line.split())==2)
        if props.get("gfx_target_version")!="110001":continue
        found.append((gpu_id,props))
    if len(found)!=1:
        raise ValueError("native fixture requires a unique gfx1101 KFD node")
    gpu_id,props=found[0]
    minor=int(props["drm_render_minor"])
    simd=int(props["simd_count"]);per_cu=int(props["simd_per_cu"])
    dev=(drm/f"renderD{minor}"/"device").resolve(strict=True)
    total=int((dev/"mem_info_vram_total").read_text())
    if (not per_cu or simd!=60*per_cu or not 15*1024**3<=total<=16*1024**3
            or (dev/"vendor").read_text().strip()!="0x1002"
            or (dev/"driver").resolve(strict=True).name!="amdgpu"
            or not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]",dev.name)):
        raise ValueError("native fixture did not identify the RX 7800 XT 60-CU 16-GB board")
    return dict(gpu_id=gpu_id,render_minor=minor,bdf=dev.name,cu=60,vram_bytes=total,driver="amdgpu")


def receipt_ok(device,log,fmt="Q8_0",direct=False):
    rows=[tuple(map(int,r)) for r in re.findall(r"^\[PASS\] M=(\d+) S=(\d+)$",log,re.M)]
    identity=re.findall(r"^\[STRATA FIXTURE\] kfd-block32-v2 format=(\w+) gpu_id=(\d+) render_minor=(\d+) repack_bytes=(\d+)$",log,re.M)
    footer=re.findall(r"^(\w+) Tile16 M32 parity PASS, (\d+) GPU/CPU and bitwise M16 comparisons$",log,re.M)
    m1=re.findall(r"^\[STRATA FIXTURE\] kfd-block32-m1-direct-v1 format=(\w+) selected=(\d+) compared=(\d+)$",log,re.M)
    expected_bytes=80*1024//32*FORMATS[fmt]["block"]
    return (m1==([(fmt,"8","640")] if direct else []) and rows==CASES and identity==[(fmt,str(device["gpu_id"]),str(device["render_minor"]),str(expected_bytes))]
            and footer==[(fmt,str(COMPARISONS))] and "[FAIL]" not in log)


def preflight():
    from tools.kfd_placement_screen import zero_swap_used
    from tools.kfd_unified_bench import read_pswp,SWAP_COUNTERS
    before=read_pswp()
    if not zero_swap_used() or set(before)!=set(SWAP_COUNTERS):
        raise ValueError("swap is in use or observations unavailable")
    return device_identity(),before


def describe(plan,direct=False):
    """Expose both format-specific fixed-fixture plans without reading weights."""
    out={}
    for fmt,cfg in FORMATS.items():
        selected=select(plan,fmt)
        selected["m1_direct_requested"]=direct
        if direct and selected["selected"]:
            selected["build_targets"].append(DIRECT_TARGET)
            selected["m1_direct_fixture_scope"]="eight M1/S1 rows, actual direct selector/fence and bitwise M16 reference"
        plan[cfg["key"]]=selected
        out[fmt]=selected
    return out


def run(plan,build,*,build_selected=False,jobs=4,timeout=600,reuse_dir=None,direct=False):
    from tools.cmake_target_loop import cache_snapshot,run as target_loop
    from tools.kfd_placement_screen import zero_swap_used
    from tools.kfd_unified_bench import read_pswp
    selections=describe(plan,direct)
    active={fmt:s for fmt,s in selections.items() if s["selected"]}
    for fmt,s in selections.items():
        if not s["selected"]:s.update(status="NO_MATCHING_KFD_PRIMITIVE",current_board_execution_complete=False)
    if not active:return 1
    device,before=preflight()
    build=Path(build).resolve()
    snap=cache_snapshot(build,SOURCE)
    if snap is None or snap["values"].get("STRATA_BUILD_OFFLINE_HSACO")!="ON":
        raise ValueError("configure standalone KFD build with STRATA_BUILD_OFFLINE_HSACO=ON first")
    if build_selected:
        # One incremental build for the shared binary and exact per-format HSACO sets.
        defines=["STRATA_BUILD_OFFLINE_HSACO=ON"]
        if "STRATA_KFD_ENABLE_CUDA_SM86" in snap["values"]:
            defines.append("STRATA_KFD_ENABLE_CUDA_SM86="+snap["values"]["STRATA_KFD_ENABLE_CUDA_SM86"])
        def launch(cmd,**kwargs):return subprocess.run(cmd,stdout=sys.stderr,**kwargs)
        with redirect_stdout(sys.stderr):
            plan["kfd_incremental_fixture_build"]=target_loop(
                SOURCE,build,defines,list(dict.fromkeys(t for s in active.values() for t in s["build_targets"])),jobs,launch=launch)
    current,after=preflight()
    if current!=device or after!=before:
        raise ValueError("native fixture board or swap changed during build setup")
    exe=build/TARGET;hsaco=build/"hsaco"
    paths=[exe,*[hsaco/p for f in active for p in FORMATS[f]["hsaco"]],*([hsaco/DIRECT_HSACO] if direct else [])]
    for path in paths:
        if not path.is_file() or build not in path.resolve(strict=True).parents:
            raise ValueError("build the selected block32 fixture target and its local HSACO dependencies first")
    if not os.access(exe,os.X_OK):
        raise ValueError("native fixture binary is not executable")
    safety={"STRATA_HIP_SAFE_CAP_MIB","STRATA_VRAM_CAP_MIB","STRATA_SAFE_HIP_CAP_MIB",
            "STRATA_OS_PROFILE","STRATA_DGPU_DISPLAY"}
    env={k:v for k,v in os.environ.items() if not k.startswith("STRATA_") or k in safety}
    known={path:fingerprint(path) for path in dict.fromkeys(paths)}
    def current_inputs(proof=None):
        return (all(fp.still_current(path) for path,fp in known.items())
                and (proof is None or proof.current()) and device_identity()==device
                and zero_swap_used() and read_pswp()==before)
    store=reuse.ReceiptStore(reuse_dir) if reuse_dir is not None else None
    boot=reuse.boot_identity("kfd") if store else None
    deps=reuse.linked_dependencies(exe,env,"kfd") if boot else None
    rc=0
    for fmt,selected in active.items():
        if rc:
            selected.update(status="NOT_EXECUTED_AFTER_FAILURE",current_board_execution_complete=False)
            continue
        cfg=FORMATS[fmt]
        used=[exe,*[hsaco/p for p in cfg["hsaco"]],*([hsaco/DIRECT_HSACO] if direct else [])]
        argv=[str(exe),str(hsaco),*cfg["args"],*(["--m1-direct"] if direct else [])]
        selected.update(argv=argv,board=device,artifact_sha256={str(p):known[p].sha256 for p in used})
        proof=reuse.identity(exe,argv,env,build,"kfd",json.dumps(device,sort_keys=True),
                                 boot,[*deps,*used[1:]],known=known) if deps is not None else None
        if not current_inputs(proof):
            raise ValueError("native fixture inputs changed before execution")
        if proof is not None:
            prior=store.find(proof.key,lambda log:receipt_ok(device,log,fmt,direct))
            if prior is not None and current_inputs(proof):
                selected.update(status="PRIOR_SYNTHETIC_RECEIPT_REUSED",synthetic_receipt_ok=True,
                                executed_this_run=False,current_board_execution_complete=False,wall_s=None,
                                prior_receipt_utc=prior["created_utc"],receipt_key=proof.key)
                continue
        if not current_inputs(proof):
            raise ValueError("native fixture inputs changed before launch")
        start=time.monotonic()
        try:
            proc=subprocess.run(argv,cwd=build,env=env,capture_output=True,text=True,timeout=timeout,check=False)
        except subprocess.TimeoutExpired:
            selected.update(status="SELECTED_SYNTHETIC_FIXTURE_FAILED",reason="timeout",current_board_execution_complete=False)
            rc=1
            continue
        wall=time.monotonic()-start
        passed=proc.returncode==0 and receipt_ok(device,proc.stdout,fmt,direct) and current_inputs(proof)
        if passed and proof is not None:store.save(proof.key,proc.stdout)
        selected.update(status="SELECTED_SYNTHETIC_FIXTURE_PASS" if passed else "SELECTED_SYNTHETIC_FIXTURE_FAILED",
                        synthetic_receipt_ok=passed,executed_this_run=True,current_board_execution_complete=passed,
                        wall_s=wall,returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr,
                        receipt_key=proof.key if proof else None)
        rc=0 if passed else 1
    if not current_inputs():
        for selected in active.values():
            selected.update(status="FIXTURE_ARTIFACT_OR_BOARD_CHANGED",synthetic_receipt_ok=False,
                            current_board_execution_complete=False)
        rc=1
    return rc
