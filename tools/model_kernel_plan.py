#!/usr/bin/env python3
"""Read-only GGUF-derived shortlist for existing model-free GPU parity fixtures.

Only synthetic primitive coverage is described. No graph/model support or
runtime promotion follows from the result.
"""
from __future__ import annotations
import argparse
import hashlib
import math
from types import SimpleNamespace
from contextlib import redirect_stdout
from collections import defaultdict, Counter
import os
import subprocess
import time
import json
from pathlib import Path
import re
import stat
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from terminal.tools.gguf_reader import GGUFFile, BLOCK_GEOMETRY, GGML_TYPES

EXPERT=re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight")
DENSE_FFN=re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)(_shexp)?\.weight")
DENSE=re.compile(r"blk\.\d+\.(?:attn_(?:q|k|v|qkv|output)|ffn_(?:gate|up|down)(?:_shexp)?)\.weight|output\.weight")
# These are the actual native_dense_parity synthetic fixture dimensions.
DENSE_WIDTHS={2560,640,4096,512,1024,2048,3072}
# Independently opt-in trial formats. A new trial is not silently enabled.
DENSE_TRIALS={3:"STRATA_DENSE_Q4_1",10:"STRATA_DENSE_Q2_K"}
# Mirror the standalone fixture's bounded CPU/GPU reference allocation.
DENSE_SHAPE_MAX_DIM=8192
DENSE_SHAPE_MAX_ELEMENTS=2_097_152
DENSE_SHAPE_MAX_CASES=8


def shard_paths(first):
    from tools.artifact_fingerprint import gguf_artifact_paths
    return list(gguf_artifact_paths(Path(first)))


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


def file_stamp(path):
    st=path.stat()
    if not stat.S_ISREG(st.st_mode):
        raise OSError(f"not a regular artifact: {path}")
    return (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)


def primitive_groups(shapes,layers,dense_ffn,unknown,types,selectors):
    dense=[]
    for (wire,name),rows in sorted(shapes.items()):
        unique=sorted(rows)
        route=types.get(wire)
        eligible=bool(route and name in selectors and (route[1]=="stable" or wire in DENSE_TRIALS))
        covered=[shape for shape in unique if eligible and shape[0] in DENSE_WIDTHS and shape[1]==512
                 and (shape[0]!=640 or BLOCK_GEOMETRY[name][0]<=64)]
        dense.append(dict(format=name,wire_id=wire,tensors=sum(rows.values()),route=list(route) if route else None,
                          selector_available=eligible,shape_counts=[dict(shape=list(x),tensors=n) for x,n in sorted(rows.items())],
                          exact_fixture_shapes=[list(x) for x in covered],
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
    ffn_groups=defaultdict(list);ffn_unknown=[]
    for (layer,kind),roles in sorted(dense_ffn.items()):
        if roles.keys()!={"gate","up","down"}:
            ffn_unknown.append(dict(layer=layer,kind=kind,reason="incomplete dense FFN triplet"))
            continue
        g,u,d=(roles[r] for r in ("gate","up","down"))
        if u.shape!=g.shape or d.shape!=[g.shape[1],g.shape[0]]:
            ffn_unknown.append(dict(layer=layer,kind=kind,reason="incompatible dense FFN triplet shape"))
            continue
        h,f=g.shape
        ffn_groups[kind,h,f,g.type_id,u.type_id,d.type_id].append(layer)

    return dict(dense=dense,experts=groups,uncovered=unknown,
                native_ffn_triplets=[dict(kind=kind,hidden=h,ff=f,wire_ids=[g,u,d],layers=where)
                    for (kind,h,f,g,u,d),where in sorted(ffn_groups.items())],
                native_ffn_uncovered=ffn_unknown)


def inventory(path, types=None, selectors=None, shared_headers=None, shared_keys=(), prepared=None):
    path=Path(path)
    seen=set(); shapes=defaultdict(Counter); layers=defaultdict(dict); dense_ffn=defaultdict(dict); unknown=[]; unclassified=defaultdict(int)
    paths=shard_paths(path) if prepared is None else prepared[0]
    stamps={p:file_stamp(p) for p in paths} if prepared is None else prepared[1]
    architecture=None
    declared_total=None
    types=registry() if types is None else types
    selectors=known_dense_selectors() if selectors is None else selectors
    for i,part in enumerate(paths):
        st=part.stat()
        key=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)
        if key!=stamps[part]:raise ValueError("artifact changed during intake")
        g=shared_headers.get(key) if shared_headers is not None else None
        if g is None:
            g=GGUFFile(part,keep_metadata=lambda k:k in ("general.architecture","split.count","split.no","split.tensors.count"))
            if shared_headers is not None and key in shared_keys:
                shared_headers[key]=g
        count,ordinal=g.metadata.get("split.count",1),g.metadata.get("split.no",0)
        if type(count) is not int or type(ordinal) is not int or count!=len(paths) or ordinal!=i:
            raise ValueError("split metadata mismatch")
        num_tensors=g.metadata.get("split.tensors.count")
        if num_tensors is not None:
            if type(num_tensors) is not int or num_tensors<0 or (declared_total is not None and num_tensors!=declared_total):
                raise ValueError("inconsistent declared split tensor count")
            declared_total=num_tensors
        arch=g.metadata.get("general.architecture")
        if arch is not None:
            if not isinstance(arch,str) or not arch:
                raise ValueError("invalid architecture metadata")
            if architecture is None:architecture=arch
            elif arch!=architecture:raise ValueError("shard architecture mismatch")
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
                shapes[(t.type_id,t.type_name)][tuple(t.shape)]+=1
                if m:=DENSE_FFN.fullmatch(t.name):
                    dense_ffn[int(m[1]),"shared" if m[3] else "dense"][m[2]]=t
            else:
                # No semantic guessing from only a rank or format. Keep one
                # reviewable group for each unknown logical role/shape/type.
                role=re.sub(r"(?<=blk\.)[0-9]+(?=\.)","*",t.name)
                unclassified[role,t.type_id,t.type_name,tuple(t.shape)]+=1
        intervals.sort()
        for a,b in zip(intervals,intervals[1:]):
            if a[1]>b[0]:
                raise ValueError(f"overlapping tensors: {a[2]}, {b[2]}")
        latest=part.stat()
        if (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)!=(latest.st_dev,latest.st_ino,latest.st_size,latest.st_mtime_ns,latest.st_ctime_ns):
            raise ValueError("artifact changed during intake")
    if declared_total is not None and declared_total!=len(seen):
        raise ValueError("complete split tensor count differs from declared total")
    if any(file_stamp(p)!=stamp for p,stamp in stamps.items()):
        raise ValueError("artifact changed during intake")
    groups=primitive_groups(shapes,layers,dense_ffn,unknown,types,selectors)
    return dict(architecture=architecture,shards=[str(x) for x in paths],
                **groups,
                unclassified=[dict(role=r,wire_id=w,format=f,shape=list(s),tensors=n)
                              for (r,w,f,s),n in sorted(unclassified.items())],
                model_supported=False,release_gate_eligible=False)


def inventory_many(paths):
    """Union equivalent synthetic primitives across distinct model artifact sets."""
    if not paths:raise ValueError("inspect at least one model artifact")
    sets=set(); retained=[]; duplicates=[]; stamps={}
    for path in map(Path,paths):
        parts=shard_paths(path)
        identity=tuple(file_stamp(part) for part in parts)
        # Even aliases eliminated from later parsing remain part of the
        # input identity boundary; a retargeted duplicate cannot disappear.
        for part,stamp in zip(parts,identity):
            if part in stamps and stamps[part]!=stamp:
                raise ValueError("shared shard changed while enumerating model sets")
            stamps[part]=stamp
        if identity in sets:
            duplicates.append(str(path));continue
        sets.add(identity)
        retained.append((path,(parts,dict(zip(parts,identity)))))
    counts=Counter(i for identity in sets for i in identity)
    shared_keys={k for k,n in counts.items() if n>1}
    header_cache={}
    types,selectors=registry(),known_dense_selectors()
    models=[inventory(path,types,selectors,header_cache,shared_keys,prepared=prepared) for path,prepared in retained]
    if any(file_stamp(path)!=stamp for path,stamp in stamps.items()):
        raise ValueError("model artifact set changed during joint intake")
    return merge_inventories(models,duplicates,sum(counts[k]-1 for k in shared_keys))


def merge_inventories(models,duplicates,shared_header_reuses=0):
    dense={};dense_counts=defaultdict(Counter);dense_shapes=defaultdict(lambda:{"exact_fixture_shapes":set(),"other_shapes":set()})
    experts={};unknown=[];unclassified=Counter();ffn={};ffn_unknown=[]
    for i,model in enumerate(models):
        for row in model["dense"]:
            key=row["wire_id"],row["format"]
            d=dense.setdefault(key,{**row,"tensors":0,"exact_fixture_shapes":[],"other_shapes":[],"models":[],"shape_counts":[]})
            d["tensors"]+=row["tensors"];d["models"].append(i)
            dense_counts[key].update({tuple(x["shape"]):x["tensors"] for x in row["shape_counts"]})
            for k in ("exact_fixture_shapes","other_shapes"):
                dense_shapes[key][k].update(tuple(shape) for shape in row[k])
        for row in model["experts"]:
            key=tuple(row[k] for k in ("hidden","ff","gate_up","down"))
            e=experts.setdefault(key,{k:row[k] for k in ("hidden","ff","gate_up","down")})
            e.setdefault("sources",[]).append(dict(model=i,layers=row["layers"],
                                                  actual_expert_counts=row["actual_expert_counts"]))
        unknown.extend({**r,"model":i} for r in model["uncovered"])
        for row in model["native_ffn_triplets"]:
            key=(row["kind"],row["hidden"],row["ff"],*row["wire_ids"])
            slot=ffn.setdefault(key,{k:row[k] for k in ("kind","hidden","ff","wire_ids")})
            slot.setdefault("sources",[]).append(dict(model=i,layers=row["layers"]))
        ffn_unknown.extend({**r,"model":i} for r in model["native_ffn_uncovered"])
        for row in model["unclassified"]:
            unclassified[row["role"],row["wire_id"],row["format"],tuple(row["shape"])]+=row["tensors"]
    for key,d in dense.items():
        d["shape_counts"]=[dict(shape=list(x),tensors=n) for x,n in sorted(dense_counts[key].items())]
        for k,values in dense_shapes[key].items():
            d[k]=[list(x) for x in sorted(values)]
    return dict(models=models,duplicate_model_inputs=duplicates,
                dense=[dense[k] for k in sorted(dense)],experts=[experts[k] for k in sorted(experts)],
                uncovered=unknown,shared_header_reuses=shared_header_reuses,
                native_ffn_triplets=[ffn[k] for k in sorted(ffn)],native_ffn_uncovered=ffn_unknown,
                unclassified=[dict(role=r,wire_id=w,format=f,shape=list(s),tensors=n)
                              for (r,w,f,s),n in sorted(unclassified.items())],
                model_supported=False,release_gate_eligible=False)


LEDGER_MAX_BYTES=16*1024*1024
LEDGER_EXACT_ROLE=re.compile(r"(ffn_(?:gate|up|down)(?:_shexp|_exps)?|attn_(?:q|k|v|qkv|gate|output))")


def _unique_json(pairs):
    out={}
    for key,value in pairs:
        if key in out:raise ValueError("duplicate key in operator ledger")
        out[key]=value
    return out


def read_operator_ledger(path,max_bytes=LEDGER_MAX_BYTES):
    """A bounded immutable JSON report, never access remote payloads."""
    from tools.artifact_fingerprint import stat_identity,open_regular
    if type(max_bytes) is not int or max_bytes<=0:
        raise ValueError("explicit ledger memory/read budget must be positive")
    with open_regular(path) as f:
        first=stat_identity(os.fstat(f.fileno()))
        if first[2]>max_bytes:raise ValueError("operator ledger exceeds bounded size; increase explicit --ledger-max-bytes for a larger report")
        raw=f.read(first[2]+1)
        if (len(raw)!=first[2] or first!=stat_identity(os.fstat(f.fileno()))
                or first!=file_stamp(Path(path))):raise ValueError("operator ledger changed during reading")
    return json.loads(raw,object_pairs_hook=_unique_json),hashlib.sha256(raw).hexdigest()


def inventory_operator_ledger(doc,digest,path,types=None,selectors=None):
    if (not isinstance(doc,dict) or type(doc.get("operator_ledger_schema")) is not int
            or doc["operator_ledger_schema"]!=1 or doc.get("operator_ledger_complete") is not True
            or type(doc.get("model_groups")) is not int or doc["model_groups"]!=1
            or doc.get("operator_evidence")!="directory-only-not-runtime-admission"):
        raise ValueError("complete directory-only operator ledger for one selected model group required")
    rows=doc.get("operator_shapes")
    if not isinstance(rows,list) or not rows:raise ValueError("invalid operator ledger rows")
    seen=set();assigned=set();shapes=defaultdict(Counter);layers=defaultdict(dict);dense_ffn=defaultdict(dict)
    unclassified=Counter();unknown=[]
    for row in rows:
        if not isinstance(row,dict):raise ValueError("invalid operator ledger row")
        role=row.get("role");wire=row.get("type_id");shape=row.get("shape");count=row.get("count")
        where=row.get("layers");wire_bytes=row.get("wire_bytes");unknown_count=row.get("unknown_tensors")
        if (not isinstance(role,str) or not role
                or type(wire) is not int or not 0<=wire<2**32
                or not isinstance(shape,list) or not 1<=len(shape)<=4
                or any(type(d) is not int or not 1<=d<=2**63-1 for d in shape)
                or type(count) is not int or not 1<=count<=2**63-1
                or not isinstance(where,list) or not 1<=len(where)<=count
                or any(type(l) is not int or not -1<=l<=2**63-1 for l in where)
                or len(set(where))!=len(where)
                or type(wire_bytes) is not int or not 0<=wire_bytes<2**128
                or type(unknown_count) is not int or unknown_count not in (0,count)):
            raise ValueError("invalid operator ledger row fields")
        key=(role,wire,tuple(shape))
        if key in seen:raise ValueError("duplicate operator ledger shape group")
        seen.add(key)
        exact_role=LEDGER_EXACT_ROLE.fullmatch(role) is not None
        if exact_role:
            if count!=len(where) or -1 in where:raise ValueError("ambiguous exact operator layer roster")
            for layer in where:
                k=(layer,role)
                if k in assigned:raise ValueError("duplicate exact operator role in ledger layer")
                assigned.add(k)
        name=GGML_TYPES.get(wire,f"type{wire}")
        geo=BLOCK_GEOMETRY.get(name)
        if geo is None or unknown_count:
            if unknown_count and wire_bytes!=0:raise ValueError("unknown operator geometry has claimed wire bytes")
            unknown.append(dict(role=role,wire_id=wire,shape=shape,reason="unverified ledger wire geometry"))
            continue
        if shape[0]%geo[0] or math.prod(shape)//geo[0]*geo[1]*count!=wire_bytes:
            raise ValueError("operator ledger wire byte or row-block mismatch")
        if not exact_role:
            # Broad role grouping is not a weight/operator identifier.
            unclassified[role,wire,name,tuple(shape)]+=count
            continue
        tensor=SimpleNamespace(shape=shape,type_id=wire,type_name=name)
        representative=f"blk.0.{role}.weight"
        if m:=EXPERT.fullmatch(representative):
            for layer in where:layers[layer][m[2]]=tensor
        elif DENSE.fullmatch(representative) and len(shape)==2:
            shapes[wire,name][tuple(shape)]+=count
            if m:=DENSE_FFN.fullmatch(representative):
                for layer in where:dense_ffn[layer,"shared" if m[3] else "dense"][m[2]]=tensor
        else:
            unclassified[f"blk.*.{role}.weight",wire,name,tuple(shape)]+=count
    grouped=primitive_groups(shapes,layers,dense_ffn,unknown,registry() if types is None else types,
                             known_dense_selectors() if selectors is None else selectors)
    revision=doc.get("resolved_revision")
    return dict(architecture=None,shards=[],**grouped,
                unclassified=[dict(role=r,wire_id=w,format=f,shape=list(s),tensors=n)
                              for (r,w,f,s),n in sorted(unclassified.items())],
                candidate_source="directory-ledger-advisory",payload_verified=False,
                operator_ledger_path=str(path),operator_ledger_sha256=digest,
                resolved_revision=revision if isinstance(revision,str) and len(revision)<=256 else None,
                model_supported=False,release_gate_eligible=False)


def inventory_operator_ledgers(paths,max_bytes=LEDGER_MAX_BYTES):
    if not paths:raise ValueError("choose at least one complete operator ledger")
    paths=tuple(map(Path,paths))
    stamps={p:file_stamp(p) for p in paths}
    seen=set();models=[];duplicates=[]
    types,selectors=registry(),known_dense_selectors()
    for path in paths:
        if file_stamp(path)!=stamps[path]:raise ValueError("operator ledger changed before intake")
        doc,digest=read_operator_ledger(path,max_bytes)
        if digest in seen:
            duplicates.append(str(path))
            continue
        seen.add(digest);models.append(inventory_operator_ledger(doc,digest,path,types,selectors))
    if any(file_stamp(path)!=stamp for path,stamp in stamps.items()):
        raise ValueError("operator ledger set changed during intake")
    if len(models)==1:
        return {**models[0],"duplicate_model_inputs":duplicates}
    return {**merge_inventories(models,duplicates),"candidate_source":"directory-ledger-advisory",
            "payload_verified":False}


def bounded_shape(shape,fmt):
    n_in,n_out=shape
    geo=BLOCK_GEOMETRY.get(fmt)
    return (geo is not None and n_in%geo[0]==0 and n_in%32==0
            and 32<=n_in<=DENSE_SHAPE_MAX_DIM and 4<=n_out<=DENSE_SHAPE_MAX_DIM
            and n_in*n_out<=DENSE_SHAPE_MAX_ELEMENTS)


def exact_dense_candidates(plan):
    """Rank deduplicated actual dimensions by use count, then smaller reference.

    Unknown logical tensor roles are still explicitly unclassified; their rank-2
    storage may suggest a synthetic primitive shape, never operator admission.
    """
    types,selectors=registry(),known_dense_selectors()
    use=defaultdict(Counter); skipped=[]
    existing=set()
    for row in plan["dense"]:
        if not row["selector_available"]:continue
        key=row["wire_id"],row["format"]
        for shape in row.get("exact_fixture_shapes",[]):
            existing.add((key,tuple(shape)))
        for item in row.get("shape_counts",[]):
            shape=tuple(item["shape"])
            if (key,shape) not in existing:use[key][shape]+=item["tensors"]
    for row in plan.get("unclassified",[]):
        shape=tuple(row["shape"])
        if len(shape)!=2 or not row["role"].endswith(".weight"):continue
        key=row["wire_id"],row["format"]
        route=types.get(key[0])
        if not route or key[1] not in selectors or not(route[1]=="stable" or key[0] in DENSE_TRIALS):
            continue
        # Standard legacy sweep is only scheduled for recognized dense roles.
        if (key,shape) not in existing:use[key][shape]+=row["tensors"]
    out={}
    limit=plan.get("exact_dense_limit",0)
    for (wire,fmt),counts in sorted(use.items()):
        candidates=[]
        for shape,n in counts.items():
            if bounded_shape(shape,fmt):candidates.append((shape,n))
            else:skipped.append(dict(format=fmt,shape=list(shape),tensors=n,reason="outside exact fixture budget"))
        candidates.sort(key=lambda x:(-x[1],x[0][0]*x[0][1],x[0]))
        out[wire,fmt]=[shape for shape,n in candidates[:limit]]
        for shape,n in candidates[limit:]:
            skipped.append(dict(format=fmt,shape=list(shape),tensors=n,reason="exact fixture limit"))
    return out,skipped


def dense_steps(plan,exe):
    out=[]
    for d in plan["dense"]:
        if not d["selector_available"]: continue
        key=DENSE_TRIALS.get(d["wire_id"])
        out.append(dict(argv=[str(exe),"--only="+d["format"]],env={key:"1"} if key else {},
                        scope="synthetic dense primitive, fixture shapes only"))
    if plan.get("exact_dense_limit",0):
        chosen,skipped=exact_dense_candidates(plan)
        selected=[]
        for (wire,fmt),shapes in chosen.items():
            if not shapes:continue
            key=DENSE_TRIALS.get(wire)
            selected.append(dict(format=fmt,shapes=[list(s) for s in shapes]))
            out.append(dict(argv=[str(exe),"--only="+fmt,*[f"--shape={k}x{n}" for k,n in shapes]],
                            env={key:"1"} if key else {},
                            scope="synthetic dense primitive exact dimensions only; not operator admission"))
        plan["dense_shape_selection"]=dict(selected=selected,skipped=skipped)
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
    extra=plan.get("exact_dense_limit",0) and any(exact_dense_candidates(plan)[0].values())
    if "native_dense_parity" in names and (any(d["selector_available"] for d in plan["dense"]) or extra):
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
        foot=re.findall(r"^native_dense_parity: ([1-9]\d*) cases, 0 failures$",log,re.M)
        if len(foot)!=1:return False
        args=step["argv"][2:]
        if args:
            shapes=[re.fullmatch(r"--shape=([1-9]\d*)x([1-9]\d*)",arg) for arg in args]
            if not all(shapes):return False
            expect={tuple(map(int,m.groups())) for m in shapes}
            if len(expect)!=len(args):return False
        else:
            expect={(width,512) for width in DENSE_WIDTHS if width!=640 or BLOCK_GEOMETRY[fmt][0]<=64}
        got=re.findall(r"^"+re.escape(fmt)+r"\s+n_in\s+(\d+)\s+n_out\s+(\d+) .*\bok$",log,re.M)
        return int(foot[0])==len(expect)==len(got) and set(tuple(map(int,r)) for r in got)==expect
    if name=="native_expert_parity":
        if not re.search(r"^native_expert_parity: 0 failures$",log,re.M): return False
        got=re.findall(r"^synthetic\s+(\w+)\s*/\s*(\w+)\s+blob\s+\d+ .*\bok$",log,re.M)
        want=[x.lower() for x in step["argv"][2:]]
        return sorted(f"{a.lower()}/{b.lower()}" for a,b in got)==sorted(want)
    return False


def dense_case_seed(wire,k,n):
    """Must match the independent exact-shape seed in native_dense_parity."""
    return (k*8193+n) ^ (wire*131071)


def dense_case_receipts(fmt,log):
    """Complete versioned batch receipt: no credit for a partial or legacy log."""
    wire=next((i for i,name in GGML_TYPES.items() if name==fmt),None)
    if wire is None:return None
    footer=re.findall(r"^native_dense_parity: ([1-9]\d*) cases, 0 failures$",log,re.M)
    rows=[tuple(map(int,m)) for m in re.findall(
        r"^"+re.escape(fmt)+r"\s+n_in\s+(\d+)\s+n_out\s+(\d+) .*\bok$",log,re.M)]
    raw=re.findall(r"^\[STRATA FIXTURE\] dense-v2 format=(\w+) k=([1-9]\d*) n=([1-9]\d*) seed=(\d+)$",log,re.M)
    if len([line for line in log.splitlines() if line.startswith("[STRATA FIXTURE] dense-v2")])!=len(raw):
        return None
    markers=[]
    for name,k,n,seed in raw:
        k,n,seed=map(int,(k,n,seed))
        if name!=fmt or not bounded_shape((k,n),fmt) or seed!=dense_case_seed(wire,k,n):
            return None
        markers.append((k,n))
    # No cache reuse from successful-looking fragments of a failed batch.
    if len(footer)!=1 or not 1<=len(rows)<=DENSE_SHAPE_MAX_CASES:
        return None
    if int(footer[0])!=len(rows) or rows!=markers or len(set(rows))!=len(rows):
        return None
    return set(rows)


def exact_step_cases(step):
    args=step["argv"]
    if Path(args[0]).name!="native_dense_parity" or len(args)<3 or not args[1].startswith("--only="):
        return []
    fmt=args[1].removeprefix("--only=")
    out=[]
    for token in args[2:]:
        m=re.fullmatch(r"--shape=([1-9]\d*)x([1-9]\d*)",token)
        if not m:return []
        shape=tuple(map(int,m.groups()))
        if not bounded_shape(shape,fmt) or shape in out:return []
        out.append(shape)
    return out if len(out)<=DENSE_SHAPE_MAX_CASES else []


def case_key(identity):
    # Different from a standalone command's ordinary whole-batch hash.
    return hashlib.sha256(b"strata-dense-case-v2\0"+identity.key.encode("ascii")).hexdigest()


def verify_fixture_devices(backend,amd,nv):
    from tools.strata_mixed_native_config import gpu_pair,verify_amd_gpu,verify_nv_gpu
    if amd and nv:
        a,n,_=gpu_pair(amd,nv)
        return a,n
    if backend=="hip" and amd:return verify_amd_gpu(amd),None
    if backend=="cuda" and nv:return None,verify_nv_gpu(nv)[0]
    raise ValueError("the selected backend requires its physical GPU UUID (both requires both)")


def verify_no_swap():
    from tools.kfd_placement_screen import zero_swap_used
    from tools.kfd_unified_bench import read_pswp,SWAP_COUNTERS
    before=read_pswp()
    if not zero_swap_used() or set(before)!=set(SWAP_COUNTERS):
        raise ValueError("swap is in use or observations unavailable")
    return before


def execute_steps(plan, build_dir, backend, amd, nv, timeout, reuse_dir=None,verified_devices=None,swap_boundary=None):
    from tools.kfd_placement_screen import zero_swap_used
    from tools.kfd_unified_bench import read_pswp,SWAP_COUNTERS
    from tools.artifact_fingerprint import fingerprint_many,DEFAULT_CACHE
    from tools import synthetic_receipt_cache as reuse
    from tools.qualification_environment import validate_execution_environment
    validate_execution_environment(os.environ)
    first=read_pswp()
    if (not zero_swap_used() or set(first)!=set(SWAP_COUNTERS)
            or (swap_boundary is not None and first!=swap_boundary)):
        raise ValueError("swap is in use or observations unavailable")
    validate_backend(build_dir,backend)
    requested_amd,requested_nv=amd,nv
    amd,nv=verify_fixture_devices(backend,amd,nv) if verified_devices is None else verified_devices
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
    loader_proofs={}
    root=Path(build_dir).resolve()
    # Validate every selected executable before any fixture GPU work. The
    # hashes are shared by all cases rather than recomputed per command.
    for step in plan["fixture_commands"]:
        exe=Path(step["argv"][0])
        if (not exe.is_file() or root not in exe.resolve(strict=True).parents
                or not os.access(exe,os.X_OK)):
            raise ValueError(f"selected fixture executable missing, non-executable or outside build: {exe}")
        identity_by_path.setdefault(exe,None)
    identity_by_path=dict(zip(identity_by_path,fingerprint_many(identity_by_path,cache_path=None if reuse_dir is None else DEFAULT_CACHE)))
    def all_current():
        return (zero_swap_used() and read_pswp()==first and
                all(fp.still_current(path) for path,fp in identity_by_path.items())
                and all(p.loader_current() for p in loader_proofs.values()))
    def boundary_failure():
        plan["fixture_boundary_changed"]=True
        for row in plan["results"]:
            row.update(synthetic_receipt_ok=False,current_board_execution_complete=False,
                       reason="artifact_or_swap_changed_across_fixtures")
        return 1
    store=reuse.ReceiptStore(reuse_dir) if reuse_dir is not None else None
    boot=reuse.boot_identity(backend) if store is not None else None
    pending=[]
    for step in plan["fixture_commands"]:
        start=time.monotonic()
        exe=Path(step["argv"][0])
        ident=identity_by_path[exe]
        if not all_current():return boundary_failure()
        before=first
        run_env={**env,**step["env"]}
        validate_execution_environment(run_env)
        proof=None
        template=None
        if boot:
            loader_key=(exe,tuple(sorted((k,v) for k,v in run_env.items() if k.startswith("LD_"))))
            if loader_key not in dependencies:
                dependencies[loader_key]=reuse.linked_dependencies(exe,run_env,backend)
            deps=dependencies[loader_key]
            if deps is not None:
                template=reuse.identity_template(exe,run_env,build_dir,backend,plan["gpu_uuid"],
                                                boot,deps,known=identity_by_path)
                proof=template.make(step["argv"])
                loader_proofs.setdefault(loader_key,proof)
        cases=exact_step_cases(step) if proof is not None and proof.current() else []
        case_proofs={}
        if cases:
            fmt=step["argv"][1].removeprefix("--only=")
            missing=[]
            for k,n in cases:
                one_arg=[*step["argv"][:2],f"--shape={k}x{n}"]
                one=template.make(one_arg)
                key=case_key(one)
                case_proofs[k,n]=one,key
                cached=store.find(key,lambda log,shape=(k,n):shape in (dense_case_receipts(fmt,log) or ()))
                if cached is None or not one.current():
                    missing.append((k,n))
                    continue
                if read_pswp()!=before or not zero_swap_used():
                    raise ValueError("swap activity during synthetic receipt reuse")
                plan["results"].append(dict(argv=one_arg,env=step["env"],binary_sha256=ident.sha256,
                                            synthetic_receipt_ok=True,executed_this_run=False,wall_s=None,
                                            prior_receipt_utc=cached["created_utc"],receipt_key=key,
                                            reuse_scope="independent-exact-dense-case-v2",
                                            prior_batch_shapes=[list(x) for x in sorted(dense_case_receipts(fmt,cached["stdout"]))],
                                            reuse_check_s=time.monotonic()-start))
            if not missing:
                if not proof.current() or read_pswp()!=before or not zero_swap_used():
                    raise ValueError("synthetic receipt inputs changed during reuse")
                continue
            if len(missing)!=len(cases):
                step={**step,"argv":[*step["argv"][:2],*[f"--shape={k}x{n}" for k,n in missing]]}
                proof=template.make(step["argv"])
            cases=missing
        if proof is not None and proof.current():
            cached=store.find(proof.key,lambda log:receipt_ok(step,log))
            if cached is not None and proof.current() and read_pswp()==before and zero_swap_used():
                if cases and dense_case_receipts(fmt,cached["stdout"])==set(cases):
                    for shape in cases:
                        one,key=case_proofs[shape]
                        if one.current():pending.append((one,key,cached["stdout"],cached["created_utc"]))
                plan["results"].append(dict(argv=step["argv"],env=step["env"],binary_sha256=ident.sha256,
                                            synthetic_receipt_ok=True,executed_this_run=False,wall_s=None,
                                            prior_receipt_utc=cached["created_utc"],receipt_key=proof.key,
                                            reuse_check_s=time.monotonic()-start))
                continue
        if ((proof is not None and not proof.current()) or not all_current()):
            return boundary_failure()
        try:
            run_start=time.monotonic()
            proc=subprocess.run(step["argv"],env=run_env,capture_output=True,text=True,
                                cwd=build_dir,timeout=timeout,check=False)
            run_wall=time.monotonic()-run_start
            inputs_ok=all_current() and (proof is None or proof.current())
            passed=proc.returncode==0 and receipt_ok(step,proc.stdout) and inputs_ok
            if passed and proof is not None:
                pending.append((proof,proof.key,proc.stdout,None))
                if cases and dense_case_receipts(fmt,proc.stdout)==set(cases):
                    for shape in cases:
                        one,key=case_proofs[shape]
                        if one.current():pending.append((one,key,proc.stdout,None))
            plan["results"].append(dict(argv=step["argv"],env=step["env"],binary_sha256=ident.sha256,
                                        returncode=proc.returncode,synthetic_receipt_ok=passed,executed_this_run=True,
                                        wall_s=run_wall,stdout=proc.stdout,stderr=proc.stderr,
                                        receipt_key=proof.key if proof else None))
        except subprocess.TimeoutExpired:
            plan["results"].append(dict(argv=step["argv"],synthetic_receipt_ok=False,reason="timeout"))
            return 1
        if not inputs_ok:return boundary_failure()
        if not passed: return 1
    # Do not publish earlier fixture receipts if a later board/driver/binary
    # transition invalidates the run boundary. Verify actual selected IDs
    # again, not just the cached selection or a successful exit code.
    try:
        stable=all_current() and verify_fixture_devices(backend,requested_amd,requested_nv)==(amd,nv)
    except (OSError,ValueError,subprocess.SubprocessError):
        stable=False
    if not stable or (boot is not None and reuse.boot_identity(backend)!=boot):
        return boundary_failure()
    for proof,key,stdout,created in pending:
        if proof.current():
            store.save(key,stdout,created_utc=created)
    return 0


def prepare_backend_plan(plan,build_dir,backend,args):
    catalog=local_catalog(build_dir)
    if args.build_selected:
        if not selected_unbuilt_targets(plan,catalog):
            bind_steps(plan,catalog,build_dir)
            plan.update(status="NO_POSITIVE_CONFIGURED_FIXTURE",results=[],current_board_execution_complete=False)
            return False
        catalog=build_selected(plan,build_dir,backend,catalog,args.jobs)
    bind_steps(plan,catalog,build_dir)
    if not plan["fixture_commands"]:
        plan.update(status="NO_POSITIVE_CONFIGURED_FIXTURE",results=[],current_board_execution_complete=False)
        return False
    return True


def run_backend_plan(plan,build_dir,backend,args,devices):
    if "fixture_commands" not in plan and not prepare_backend_plan(plan,build_dir,backend,args):
        return 1
    rc=execute_steps(plan,build_dir,backend,args.amd_uuid,args.nvidia_uuid,args.timeout,
                     args.reuse_receipts,verified_devices=devices,swap_boundary=getattr(args,"fixture_swap_boundary",None))
    reused=sum(r.get("executed_this_run") is False for r in plan["results"])
    plan["reused_receipts"]=reused
    plan["current_board_execution_complete"]=rc==0 and reused==0
    plan["status"]=("SELECTED_SYNTHETIC_FIXTURE_FAILED" if rc else
                    "PRIOR_SYNTHETIC_RECEIPTS_REUSED" if reused else "SELECTED_SYNTHETIC_FIXTURES_PASS")
    return rc


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path,nargs="?")
    p.add_argument("--operator-ledger",type=Path,action="append",default=[],help="complete directory-only JSON report; advisory synthetic fixture intake, no model payload")
    p.add_argument("--ledger-max-bytes",type=int,default=LEDGER_MAX_BYTES,
                   help="Explicit per-ledger read/memory budget (default 16 MiB, not a model size limit)")
    p.add_argument("--related-model",type=Path,action="append",default=[],help="Additional GGUFs; deduplicate identical synthetic primitive trials")
    p.add_argument("--ctest-json",type=Path,help="ctest --show-only=json-v1 output from one configured backend")
    p.add_argument("--build-dir",type=Path,help="existing build root for suggested fixture commands")
    p.add_argument("--execute",action="store_true",help="run existing built positive fixtures; re-read actual local CTest, no model load")
    p.add_argument("--build-selected",action="store_true",help="incrementally build only selected positive fixture targets before execution")
    p.add_argument("--jobs",type=int,default=os.cpu_count() or 4)
    p.add_argument("--reuse-receipts",type=Path,help="opt-in private directory of prior same-boot synthetic evidence; never a current qualification")
    p.add_argument("--backend",choices=("hip","cuda","both","kfd","native-cuda","native-both"))
    p.add_argument("--hip-build-dir",type=Path,help="configured gfx1101 fixture build for --backend both")
    p.add_argument("--cuda-build-dir",type=Path,help="configured sm_86 fixture build for --backend both")
    p.add_argument("--amd-uuid")
    p.add_argument("--nvidia-uuid")
    p.add_argument("--timeout",type=int,default=600)
    p.add_argument("--kfd-fused-gu",action="store_true",help="also verify opt-in native fused same-codec gate/up numerical parity")
    p.add_argument("--kfd-m1-direct",action="store_true",help="also verify the opt-in native block32 M1 direct primitive; KFD only")
    p.add_argument("--native-cuda-exact",action="store_true",help="screen actual registered FFN triplets only, not full legacy preset coverage")
    p.add_argument("--native-cuda-share-x",action="store_true",help="also compare synthetic block32 shared-X OFF/ON numerical parity")
    p.add_argument("--exact-dense-limit",type=int,default=4,help="additional bounded actual shapes per format (0 preserves fixed legacy suite)")
    a=p.parse_args(argv)
    if a.operator_ledger:
        if a.model or a.related_model:p.error("choose a local GGUF model set or --operator-ledger, not both")
    elif not a.model:p.error("provide a local GGUF or --operator-ledger")
    if (a.reuse_receipts or a.build_selected) and not a.execute:
        p.error("--reuse-receipts/--build-selected require --execute")
    if a.jobs<1:p.error("--jobs must be positive")
    if a.ledger_max_bytes<1:p.error("--ledger-max-bytes must be positive")
    if (a.kfd_m1_direct or a.kfd_fused_gu) and a.backend not in ("kfd","native-both"):p.error("KFD fixture options require --backend kfd or native-both")
    if (a.native_cuda_exact or a.native_cuda_share_x) and a.backend not in ("native-cuda","native-both"):
        p.error("native CUDA fixture options require --backend native-cuda")
    if not 0<=a.exact_dense_limit<=DENSE_SHAPE_MAX_CASES:p.error("--exact-dense-limit must be 0..8")
    try:
        if a.execute:
            from tools.qualification_environment import validate_execution_environment
            validate_execution_environment(os.environ)
        plan=inventory_operator_ledgers(a.operator_ledger,a.ledger_max_bytes) if a.operator_ledger else (inventory_many([a.model,*a.related_model]) if a.related_model else inventory(a.model))
        plan["exact_dense_limit"]=a.exact_dense_limit
        rc=0
        if a.backend=="native-both":
            from tools import native_both_model_fixture
            if a.ctest_json or a.hip_build_dir or a.cuda_build_dir or a.amd_uuid:
                p.error("native-both uses one standalone native build, native KFD sysfs and optional NVIDIA UUID")
            native_both_model_fixture.describe(plan,a.kfd_m1_direct,a.native_cuda_exact,a.native_cuda_share_x,a.kfd_fused_gu)
            if a.execute:
                if not a.build_dir or not 1<=a.timeout<=3600:
                    p.error("native-both --execute requires standalone --build-dir and timeout 1..3600")
                rc=native_both_model_fixture.run(plan,a.build_dir,a.nvidia_uuid,
                    build_selected=a.build_selected,jobs=a.jobs,timeout=a.timeout,reuse_dir=a.reuse_receipts,
                    direct=a.kfd_m1_direct,exact=a.native_cuda_exact,share_x=a.native_cuda_share_x,gu=a.kfd_fused_gu)
            print(json.dumps(plan,indent=2))
            return rc
        if a.backend=="native-cuda":
            from tools import native_cuda_model_fixture
            if a.ctest_json or a.hip_build_dir or a.cuda_build_dir or a.amd_uuid:
                p.error("native CUDA uses its standalone build and NVIDIA UUID, not generic catalogs or AMD UUID")
            plan["native_cuda_ffn"]=native_cuda_model_fixture.select(plan,a.native_cuda_exact,a.native_cuda_share_x)
            if a.execute:
                if not a.build_dir or not a.nvidia_uuid or not 1<=a.timeout<=3600:
                    p.error("native CUDA --execute requires standalone --build-dir, --nvidia-uuid and timeout 1..3600")
                rc=native_cuda_model_fixture.run(plan,a.build_dir,a.nvidia_uuid,build_selected=a.build_selected,
                                                 jobs=a.jobs,timeout=a.timeout,reuse_dir=a.reuse_receipts,
                                                 exact=a.native_cuda_exact,share_x=a.native_cuda_share_x)
            print(json.dumps(plan,indent=2))
            return rc
        if a.backend=="kfd":
            from tools import kfd_model_fixture
            if a.ctest_json or a.hip_build_dir or a.cuda_build_dir or a.amd_uuid or a.nvidia_uuid:
                p.error("native KFD uses its uniquely identified sysfs board and standalone build, not HIP/CUDA catalogs or UUIDs")
            kfd_model_fixture.describe(plan,a.kfd_m1_direct,a.kfd_fused_gu)
            if a.execute:
                if not a.build_dir or not 1<=a.timeout<=3600:
                    p.error("native KFD --execute requires standalone --build-dir and timeout 1..3600")
                rc=kfd_model_fixture.run(plan,a.build_dir,build_selected=a.build_selected,
                                         jobs=a.jobs,timeout=a.timeout,reuse_dir=a.reuse_receipts,direct=a.kfd_m1_direct,gu=a.kfd_fused_gu)
            print(json.dumps(plan,indent=2))
            return rc
        if a.execute:
            if a.ctest_json or not a.backend or not 1<=a.timeout<=3600:
                p.error("--execute requires local configured builds and selected physical UUID(s); do not pass a saved catalog")
            if a.backend=="both":
                if a.build_dir or not (a.hip_build_dir and a.cuda_build_dir):
                    p.error("--backend both requires --hip-build-dir and --cuda-build-dir")
                builds=[("hip",a.hip_build_dir.resolve()),("cuda",a.cuda_build_dir.resolve())]
                if builds[0][1]==builds[1][1]:
                    p.error("HIP and CUDA builds must use different directories")
            else:
                if not a.build_dir or a.hip_build_dir or a.cuda_build_dir:
                    p.error("single backend requires --build-dir")
                builds=[(a.backend,a.build_dir.resolve())]
            # Preflight before compiling; validate both selected build roots
            # first, then keep benchmark execution serial across devices.
            a.fixture_swap_boundary=verify_no_swap()
            devices=verify_fixture_devices(a.backend,a.amd_uuid,a.nvidia_uuid)
            for backend,build_dir in builds:validate_backend(build_dir,backend)
            if a.backend=="both":
                from tools.artifact_fingerprint import stat_identity
                plan["backend_results"]={}
                ready=[];assets={}
                # Both configured fixture target sets are resolved/built
                # before any GPU execution. A missing late backend must not
                # waste the first backend's board time.
                for backend,build_dir in builds:
                    local={k:plan[k] for k in ("dense","experts","unclassified","exact_dense_limit")}
                    plan["backend_results"][backend]=local
                    if not prepare_backend_plan(local,build_dir,backend,a):
                        rc=1
                    else:
                        ready.append((backend,build_dir,local))
                if rc:
                    # A requested joint screen is incomplete. Do not spend
                    # board time on one arm when its peer cannot execute.
                    for _,_,local in ready:
                        local.update(status="PEER_BACKEND_PREFLIGHT_FAILED",results=[],current_board_execution_complete=False)
                    ready=[]
                for _,build_dir,local in ready:
                    for step in local.get("fixture_commands",[]):
                        path=Path(step["argv"][0])
                        resolved=path.resolve(strict=True)
                        if not path.is_file() or build_dir not in resolved.parents or not os.access(path,os.X_OK):
                            raise ValueError(f"selected fixture executable missing or outside build: {path}")
                        assets[path]=(resolved,stat_identity(path.stat()))
                def stable():
                    try:
                        return (verify_no_swap()==a.fixture_swap_boundary and
                                all(p.resolve(strict=True)==r and stat_identity(p.stat())==st
                                    for p,(r,st) in assets.items()))
                    except (OSError,ValueError):return False
                changed=False
                for backend,build_dir,local in ready:
                    if not stable():
                        changed=True;rc=1;break
                    result=run_backend_plan(local,build_dir,backend,a,devices)
                    rc=max(rc,result)
                    if not stable():
                        changed=True;rc=1;break
                    if result:break
                if changed:
                    for local in plan["backend_results"].values():
                        local.update(status="FIXTURE_BOUNDARY_CHANGED",current_board_execution_complete=False)
                        for row in local.get("results",[]):
                            row.update(synthetic_receipt_ok=False,current_board_execution_complete=False)
                plan["current_board_execution_complete"]=not rc and all(
                    v.get("current_board_execution_complete") is True for v in plan["backend_results"].values())
                plan["status"]="SELECTED_BACKEND_FIXTURES_SCREENED" if not rc else "INCOMPLETE_BACKEND_SCREEN"
            else:
                rc=run_backend_plan(plan,builds[0][1],a.backend,a,devices)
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
