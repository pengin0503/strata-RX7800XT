#!/usr/bin/env python3
"""Read-only GGUF-derived shortlist for existing model-free GPU parity fixtures.

Only synthetic primitive coverage is described. No graph/model support or
runtime promotion follows from the result.
"""
from __future__ import annotations
import argparse
from contextlib import redirect_stdout
from collections import defaultdict
import os
import subprocess
import time
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from terminal.tools.gguf_reader import GGUFFile, BLOCK_GEOMETRY

EXPERT=re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight")
DENSE=re.compile(r"blk\.\d+\.(?:attn_(?:q|k|v|qkv|output)|ffn_(?:gate|up|down)(?:_shexp)?)\.weight|output\.weight")
# These are the actual native_dense_parity synthetic fixture dimensions.
DENSE_WIDTHS={2560,640,4096,512,1024,2048,3072}
# Independently opt-in trial formats. A new trial is not silently enabled.
DENSE_TRIALS={3:"STRATA_DENSE_Q4_1",10:"STRATA_DENSE_Q2_K"}


def shard_paths(first):
    m=re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf",first.name,re.I)
    if not m:
        return [first]
    root,no,count=m.groups()
    if no!="00001" or not 2<=int(count)<=32:
        raise ValueError("select the first shard; at most 32 shards")
    return [first.with_name(f"{root}-{n:05d}-of-{count}.gguf") for n in range(1,int(count)+1)]


def registry():
    raw=(ROOT/"engine/include/strata/kernels/dense_formats.def").read_text()
    return {int(a):(b,c) for a,b,c in re.findall(
           r"^STRATA_DENSE_FORMAT\(\s*(\d+),\s*[^,]+,\s*(\w+),\s*(\w+)\s*\)",raw,re.M)}


def known_dense_selectors():
    raw=(ROOT/"engine/src/kernels/native_dense_parity.cpp").read_text()
    # Read only the explicit selector table; no guessed selectors from filenames.
    body=re.search(r"const T kTypes\[\]\s*=\s*\{(.*?)\};",raw,re.S)
    if not body:
        raise ValueError("dense parity selector table changed; no auto-generated test")
    return set(re.findall(r'\{"([A-Z0-9_]+)",\s*GGML_TYPE_[A-Z0-9_]+\}',body[1]))


def inventory(path):
    path=Path(path)
    seen=set(); shapes=defaultdict(list); layers=defaultdict(dict); unknown=[]
    paths=shard_paths(path); architecture=None
    types=registry(); selectors=known_dense_selectors()
    for i,part in enumerate(paths):
        st=part.stat()
        g=GGUFFile(part,keep_metadata=lambda k:k in ("general.architecture","split.count","split.no"))
        if g.metadata.get("split.count",1)!=len(paths) or g.metadata.get("split.no",0)!=i:
            raise ValueError("split metadata mismatch")
        arch=g.metadata.get("general.architecture")
        if i==0:
            architecture=arch
        elif arch is not None and arch!=architecture:
            raise ValueError("shard architecture mismatch")
        if g.data_start>st.st_size:
            raise ValueError("truncated tensor data start")
        intervals=[]
        for t in g.tensors:
            if t.name in seen:
                raise ValueError(f"duplicate tensor: {t.name}")
            seen.add(t.name)
            if not 1<=len(t.shape)<=4 or any(d<=0 for d in t.shape):
                raise ValueError(f"invalid shape: {t.name}")
            at=g.data_start+t.offset
            if t.offset%g.alignment or at>=st.st_size:
                raise ValueError(f"invalid offset: {t.name}")
            geo=BLOCK_GEOMETRY.get(t.type_name)
            if geo is None:
                unknown.append(dict(tensor=t.name,reason="unknown block geometry",wire_id=t.type_id))
                intervals.append((at,at+1,t.name))
                continue
            n=t.expected_bytes()
            if not n or t.shape[0]%geo[0] or at+n>st.st_size:
                raise ValueError(f"invalid row blocks or tensor extent: {t.name}")
            intervals.append((at,at+n,t.name))
            if m:=EXPERT.fullmatch(t.name):
                layers[int(m[1])][m[2]]=t
            elif DENSE.fullmatch(t.name) and len(t.shape)==2:
                shapes[(t.type_id,t.type_name)].append(tuple(t.shape))
        intervals.sort()
        for a,b in zip(intervals,intervals[1:]):
            if a[1]>b[0]:
                raise ValueError(f"overlapping tensors: {a[2]}, {b[2]}")
        latest=part.stat()
        if (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)!=(latest.st_dev,latest.st_ino,latest.st_size,latest.st_mtime_ns,latest.st_ctime_ns):
            raise ValueError("artifact changed during intake")
    dense=[]
    for (wire,name),rows in sorted(shapes.items()):
        unique=sorted(set(rows))
        route=types.get(wire)
        eligible=bool(route and name in selectors and (route[1]=="stable" or wire in DENSE_TRIALS))
        covered=[shape for shape in unique if eligible and shape[0] in DENSE_WIDTHS and shape[1]==512
                 and (shape[0]!=640 or BLOCK_GEOMETRY[name][0]<=64)]
        dense.append(dict(format=name,wire_id=wire,tensors=len(rows),route=list(route) if route else None,
                          selector_available=eligible,exact_fixture_shapes=[list(x) for x in covered],
                          other_shapes=[list(x) for x in unique if x not in covered]))
    experts=defaultdict(list)
    for n,roles in sorted(layers.items()):
        if roles.keys()!= {"gate","up","down"}:
            unknown.append(dict(layer=n,reason="incomplete gate/up/down roster"));continue
        gate,up,down=(roles[x] for x in ("gate","up","down"))
        if (gate.type_id!=up.type_id or gate.shape!=up.shape or len(gate.shape)!=3
                or down.shape!=[gate.shape[1],gate.shape[0],gate.shape[2]]):
            unknown.append(dict(layer=n,reason="mixed gate/up format or incompatible expert shapes"));continue
        h,f,e=gate.shape
        # Budget bound for this float-reference fixture, not a runtime capability limit.
        if h*f>8_388_608 or h>8192 or f>4096:
            unknown.append(dict(layer=n,reason="shape exceeds bounded model-free reference budget"));continue
        experts[h,f,gate.type_name,down.type_name].append((n,e))
    groups=[dict(hidden=h,ff=f,gate_up=gu,down=dn,layers=[n for n,e in rows],
                 actual_expert_counts=sorted({e for n,e in rows}))
            for (h,f,gu,dn),rows in sorted(experts.items())]
    return dict(architecture=architecture,shards=[str(x) for x in paths],
                dense=dense,experts=groups,uncovered=unknown,
                model_supported=False,release_gate_eligible=False)


def dense_steps(plan,exe):
    out=[]
    for d in plan["dense"]:
        if not d["selector_available"]: continue
        key=DENSE_TRIALS.get(d["wire_id"])
        out.append(dict(argv=[str(exe),"--only="+d["format"]],env={key:"1"} if key else {},
                        scope="synthetic dense primitive, fixture shapes only"))
    return out


def configured_expert_pairs(ctests):
    """Only select positive synthetic cases that the current configured backend registered."""
    pairs={}
    for t in ctests.get("tests",[]):
        args=t.get("command",[])
        props={v["name"]:v["value"] for v in t.get("properties",[])}
        if (len(args)!=3 or Path(args[0]).name!="native_expert_parity" or args[1]!="--synthetic"
                or props.get("WILL_FAIL") or props.get("DISABLED")
                or props.get("ENVIRONMENT") or props.get("ENVIRONMENT_MODIFICATION")):
            continue
        if re.fullmatch(r"[a-zA-Z0-9_]+/[a-zA-Z0-9_]+",args[2]):
            pairs.setdefault(args[2].lower(),args[2])
    return pairs


def expert_steps(plan,exe,registered):
    """One process per H/FF shape, deduplicating identical quant pairs across all layers."""
    groups=defaultdict(set)
    missing=[]
    for e in plan["experts"]:
        pair=f"{e['gate_up']}/{e['down']}".lower()
        if pair not in registered:
            missing.append(e)
        else:
            groups[e["hidden"],e["ff"]].add(registered[pair])
    return [dict(argv=[str(exe),"--synthetic",*sorted(pairs)],
                 env={"Q4KQ_PARITY_EMBD":str(h),"Q4KQ_PARITY_FF":str(f)},
                 scope="synthetic SiLU expert pair / H and FF; not router/graph")
            for (h,f),pairs in sorted(groups.items())],missing


def executable_catalog(catalog, build_dir):
    result={}
    for t in catalog.get("tests",[]):
        cmd=t.get("command",[])
        if not cmd: continue
        exe=Path(cmd[0])
        if exe.name not in ("native_dense_parity","native_expert_parity"): continue
        props={v["name"]:v["value"] for v in t.get("properties",[])}
        if props.get("WILL_FAIL") or props.get("DISABLED"): continue
        if not exe.is_absolute():
            raise ValueError("CTest command must identify an absolute executable")
        exe=exe.resolve()
        if build_dir.resolve() not in exe.parents:
            raise ValueError("CTest fixture executable must be inside the selected build")
        if exe.name in result and result[exe.name]!=exe:
            raise ValueError("ambiguous CTest fixture executable")
        result[exe.name]=exe
    return result


def bind_steps(plan, catalog, build_dir):
    paths=executable_catalog(catalog,build_dir)
    dense=dense_steps(plan,paths["native_dense_parity"]) if "native_dense_parity" in paths else []
    pairs=configured_expert_pairs(catalog)
    expert,missing=expert_steps(plan,paths.get("native_expert_parity",build_dir/"native_expert_parity"),pairs)
    plan["fixture_commands"]=dense+expert
    plan["unsupported_expert_groups"]=missing
    plan["dense_fixture_registered"]="native_dense_parity" in paths
    plan["build_targets"]=sorted({Path(x["argv"][0]).name for x in plan["fixture_commands"]})
    plan["scope"]="selected synthetic primitive fixture coverage, not model admission"
    return plan


def local_catalog(build_dir):
    return json.loads(subprocess.check_output(
        ["ctest","--test-dir",str(build_dir),"--show-only=json-v1"],text=True,timeout=30))


def selected_unbuilt_targets(plan,catalog):
    """CTest still lists test names when executable paths are not built yet."""
    names={str(t.get("name","")).lower() for t in catalog.get("tests",[]) if not any(
           p.get("name") in ("WILL_FAIL","DISABLED") and p.get("value") for p in t.get("properties",[]))}
    targets=[]
    if "native_dense_parity" in names and any(d["selector_available"] for d in plan["dense"]):
        targets.append("native_dense_parity")
    for e in plan["experts"]:
        pair=f"{e['gate_up']}_{e['down']}".lower()
        if any(prefix+pair in names for prefix in (
               "native_expert_parity_","native_expert_parity_v31_","native_expert_parity_new_")):
            targets.append("native_expert_parity")
            break
    return targets


def build_selected(plan,build_dir,backend,catalog,jobs):
    from tools.cmake_target_loop import run,cache_snapshot
    validate_backend(build_dir,backend)
    snap=cache_snapshot(build_dir,ROOT/"engine")
    if snap is None or snap["values"].get("STRATA_BUILD_TESTS")!="ON":
        raise ValueError("configure a local backend build with STRATA_BUILD_TESTS=ON first")
    targets=selected_unbuilt_targets(plan,catalog)
    if not targets:
        raise ValueError("no relevant positive fixture targets in this configured backend")
    # Preserve the current explicit GPU architecture set and backend. Do not
    # toggle production/test settings or move to another configured graph.
    defines=[f"{key}={snap['values'][key]}" for key in
             ("STRATA_ENABLE_HIP","STRATA_ENABLE_CUDA","STRATA_BUILD_TESTS")]
    def launch(cmd,**kwargs):
        return subprocess.run(cmd,stdout=sys.stderr,**kwargs)
    with redirect_stdout(sys.stderr):
        plan["incremental_fixture_build"]=run(ROOT/"engine",build_dir,defines,targets,jobs,launch=launch)
    return local_catalog(build_dir)


def validate_backend(build_dir,backend):
    cache=build_dir/"CMakeCache.txt"
    c=dict(line.split("=",1) for line in cache.read_text().splitlines() if "=" in line and not line.startswith(("#","//")))
    if c.get("CMAKE_HOME_DIRECTORY:INTERNAL")!=str(ROOT/"engine") or c.get("CMAKE_CACHEFILE_DIR:INTERNAL")!=str(build_dir.resolve()):
        raise ValueError("fixture build must belong to this checkout and build directory")
    want={"STRATA_ENABLE_HIP:BOOL":"ON" if backend=="hip" else "OFF",
          "STRATA_ENABLE_CUDA:BOOL":"ON" if backend=="cuda" else "OFF"}
    if any(c.get(k)!=v for k,v in want.items()):
        raise ValueError("build must select only the requested HIP or CUDA backend")
    arch, target=("CMAKE_HIP_ARCHITECTURES:","gfx1101") if backend=="hip" else ("CMAKE_CUDA_ARCHITECTURES:","86")
    raw=next((v for k,v in c.items() if k.startswith(arch)), "")
    if target not in [a.removesuffix("-real").removesuffix("-virtual") for a in raw.split(";")]:
        raise ValueError("build lacks the physical target architecture")


def receipt_ok(step,log):
    name=Path(step["argv"][0]).name
    if name=="native_dense_parity":
        fmt=step["argv"][1].removeprefix("--only=")
        if not re.search(r"^native_dense_parity: [1-9]\d* cases, 0 failures$",log,re.M): return False
        expect={width for width in DENSE_WIDTHS if width!=640 or BLOCK_GEOMETRY[fmt][0]<=64}
        got=re.findall(r"^"+re.escape(fmt)+r"\s+n_in\s+(\d+)\s+n_out\s+512 .*\bok$",log,re.M)
        return len(got)==len(expect) and set(map(int,got))==expect
    if name=="native_expert_parity":
        if not re.search(r"^native_expert_parity: 0 failures$",log,re.M): return False
        got=re.findall(r"^synthetic\s+(\w+)\s*/\s*(\w+)\s+blob\s+\d+ .*\bok$",log,re.M)
        want=[x.lower() for x in step["argv"][2:]]
        return sorted(f"{a.lower()}/{b.lower()}" for a,b in got)==sorted(want)
    return False


def execute_steps(plan, build_dir, backend, amd, nv, timeout, reuse_dir=None):
    from tools.strata_mixed_native_config import gpu_pair
    from tools.kfd_placement_screen import zero_swap_used
    from tools.kfd_unified_bench import read_pswp,SWAP_COUNTERS
    from tools.artifact_fingerprint import fingerprint
    from tools import synthetic_receipt_cache as reuse
    if not zero_swap_used() or set(read_pswp())!=set(SWAP_COUNTERS):
        raise ValueError("swap is in use or observations unavailable")
    validate_backend(build_dir,backend)
    amd,nv,_=gpu_pair(amd,nv)
    if not plan["fixture_commands"]:
        raise ValueError("no positive configured fixtures selected")
    env={k:v for k,v in os.environ.items() if not k.startswith(("STRATA_","Q4KQ_PARITY_"))
         and k not in ("HSA_OVERRIDE_GFX_VERSION","ROCR_VISIBLE_DEVICES","HIP_VISIBLE_DEVICES","GPU_DEVICE_ORDINAL","CUDA_VISIBLE_DEVICES","GPU_MAX_HW_QUEUES")}
    env["ROCR_VISIBLE_DEVICES" if backend=="hip" else "CUDA_VISIBLE_DEVICES"]=amd if backend=="hip" else nv
    plan["backend"]=backend
    plan["gpu_uuid"]=env["ROCR_VISIBLE_DEVICES" if backend=="hip" else "CUDA_VISIBLE_DEVICES"]
    plan["results"]=[]
    # Read each unchanged executable only once even when many dense formats
    # share it. Cache only validated prior synthetic receipts when opted in.
    identity_by_path={}
    dependencies={}
    store=reuse.ReceiptStore(reuse_dir) if reuse_dir is not None else None
    boot=reuse.boot_identity(backend) if store is not None else None
    for step in plan["fixture_commands"]:
        start=time.monotonic()
        exe=Path(step["argv"][0])
        ident=identity_by_path.get(exe)
        if ident is None:
            ident=fingerprint(exe) if store is not None else fingerprint(exe,cache_path=None)
            identity_by_path[exe]=ident
        elif not ident.still_current(exe):
            raise ValueError("fixture executable changed between selected cases")
        before=read_pswp()
        if not zero_swap_used() or set(before)!=set(SWAP_COUNTERS):
            raise ValueError("swap is in use or observations unavailable")
        run_env={**env,**step["env"]}
        proof=None
        if boot:
            if exe not in dependencies:
                dependencies[exe]=reuse.linked_dependencies(exe,run_env,backend)
            deps=dependencies[exe]
            if deps is not None:
                proof=reuse.identity(exe,step["argv"],run_env,build_dir,backend,plan["gpu_uuid"],
                                     boot,deps,known=identity_by_path)
        if proof is not None and proof.current():
            cached=store.find(proof.key,lambda log:receipt_ok(step,log))
            if cached is not None and proof.current() and read_pswp()==before and zero_swap_used():
                plan["results"].append(dict(argv=step["argv"],env=step["env"],binary_sha256=ident.sha256,
                                            synthetic_receipt_ok=True,executed_this_run=False,wall_s=None,
                                            prior_receipt_utc=cached["created_utc"],receipt_key=proof.key,
                                            reuse_check_s=time.monotonic()-start))
                continue
        try:
            run_start=time.monotonic()
            proc=subprocess.run(step["argv"],env=run_env,capture_output=True,text=True,
                                cwd=build_dir,timeout=timeout,check=False)
            run_wall=time.monotonic()-run_start
            passed=(proc.returncode==0 and receipt_ok(step,proc.stdout) and ident.still_current(exe)
                    and (proof is None or proof.current()) and read_pswp()==before and zero_swap_used())
            if passed and proof is not None:
                store.save(proof.key,proc.stdout)
            plan["results"].append(dict(argv=step["argv"],env=step["env"],binary_sha256=ident.sha256,
                                        returncode=proc.returncode,synthetic_receipt_ok=passed,executed_this_run=True,
                                        wall_s=run_wall,stdout=proc.stdout,stderr=proc.stderr,
                                        receipt_key=proof.key if proof else None))
        except subprocess.TimeoutExpired:
            plan["results"].append(dict(argv=step["argv"],synthetic_receipt_ok=False,reason="timeout"))
            return 1
        if not passed: return 1
    return 0


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("--ctest-json",type=Path,help="ctest --show-only=json-v1 output from one configured backend")
    p.add_argument("--build-dir",type=Path,help="existing build root for suggested fixture commands")
    p.add_argument("--execute",action="store_true",help="run existing built positive fixtures; re-read actual local CTest, no model load")
    p.add_argument("--build-selected",action="store_true",help="incrementally build only selected positive fixture targets before execution")
    p.add_argument("--jobs",type=int,default=os.cpu_count() or 4)
    p.add_argument("--reuse-receipts",type=Path,help="opt-in private directory of prior same-boot synthetic evidence; never a current qualification")
    p.add_argument("--backend",choices=("hip","cuda"))
    p.add_argument("--amd-uuid")
    p.add_argument("--nvidia-uuid")
    p.add_argument("--timeout",type=int,default=600)
    a=p.parse_args(argv)
    if (a.reuse_receipts or a.build_selected) and not a.execute:
        p.error("--reuse-receipts/--build-selected require --execute")
    if a.jobs<1:p.error("--jobs must be positive")
    try:
        plan=inventory(a.model)
        rc=0
        if a.execute:
            if a.ctest_json or not (a.build_dir and a.backend and a.amd_uuid and a.nvidia_uuid and 1<=a.timeout<=3600):
                p.error("--execute requires local --build-dir, --backend and both device UUIDs; do not pass a saved catalog")
            a.build_dir=a.build_dir.resolve()
            catalog=local_catalog(a.build_dir)
            if a.build_selected:
                catalog=build_selected(plan,a.build_dir,a.backend,catalog,a.jobs)
            bind_steps(plan,catalog,a.build_dir)
            rc=execute_steps(plan,a.build_dir,a.backend,a.amd_uuid,a.nvidia_uuid,a.timeout,a.reuse_receipts)
            reused=sum(r.get("executed_this_run") is False for r in plan["results"])
            plan["reused_receipts"]=reused
            plan["current_board_execution_complete"]=rc==0 and reused==0
            plan["status"]=("SELECTED_SYNTHETIC_FIXTURE_FAILED" if rc else
                            "PRIOR_SYNTHETIC_RECEIPTS_REUSED" if reused else "SELECTED_SYNTHETIC_FIXTURES_PASS")
        elif a.ctest_json:
            if not a.build_dir:
                p.error("--ctest-json requires --build-dir")
            bind_steps(plan,json.loads(a.ctest_json.read_text()),a.build_dir)
        print(json.dumps(plan,indent=2))
        return rc
    except (OSError,ValueError,TypeError,KeyError,subprocess.SubprocessError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    raise SystemExit(main())
