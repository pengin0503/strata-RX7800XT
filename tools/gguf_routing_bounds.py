#!/usr/bin/env python3
"""Model-agnostic optimistic decode/verify roofline from quant_formats JSON.

Physical wire bytes and declared experts-per-token are structural evidence,
not measured GPU execution. Use a measured bandwidth and optional measured
expert residency/union; no fixed family, layer or expert count is assumed.
"""
from __future__ import annotations
import argparse
import json
import math
import pathlib
import sys

DENSE_ROLES=("shared expert","router","attention","SSM","hyper-connections","indexer","PLE key/value","output head")
ROUTED=("routed gate","routed up","routed down")


def estimate(report, *, ram_gbs, vram_gbs, expert_hit=0, tokens_per_pass=1, expert_union=1, allow_incomplete=False):
    nums=(ram_gbs,vram_gbs,expert_hit,tokens_per_pass,expert_union)
    if any(type(x) not in (int,float) or not math.isfinite(x) for x in nums) or min(ram_gbs,vram_gbs)<=0 or not 0<=expert_hit<=1 or type(tokens_per_pass) is not int or not 1<=expert_union<=tokens_per_pass:
        raise ValueError("positive finite bandwidth, 0..1 hit rate, and 1 <= union <= tokens per pass required")
    if report.get("model_groups")!=1:
        raise ValueError("choose exactly one complete GGUF model set")
    roles=report["roles"]
    def total(role):
        rows=roles.get(role,{})
        values=[v["bytes"] for v in rows.values()]
        if any(type(n) is not int or n<0 for n in values):raise ValueError("invalid role bytes")
        return sum(values)
    dense=sum(total(r) for r in DENSE_ROLES)
    routed=sum(total(r) for r in ROUTED)
    layers=report.get("routing_layers",{})
    if routed and (not layers or not all(l.get("complete") is True for l in layers.values())):
        raise ValueError("missing exact per-layer routed expert count, top-k or wire geometry")
    if sum(l["routed_wire_bytes"] for l in layers.values())!=routed:
        raise ValueError("routed layer byte ledger differs from role total")
    routed_pass=0.0
    for key,l in layers.items():
        n,k,b=l["expert_count"],l["experts_used"],l["routed_wire_bytes"]
        if type(n) is not int or type(k) is not int or not 1<=k<=n or type(b) is not int or b<=0:
            raise ValueError(f"invalid routing layer {key}")
        routed_pass+=b*min(n,k*expert_union)/n
    omitted=total("unclassified")
    incomplete=report.get("wire_exact") is not True or omitted>0
    result={"routed_logical_wire_bytes_per_pass":routed_pass,"recognized_dense_wire_bytes_per_pass":dense,
            "unclassified_wire_bytes":omitted,"complete_recognized_role_ledger":not incomplete,
            "assumptions":{"ram_gbs":ram_gbs,"vram_gbs":vram_gbs,"expert_hit":expert_hit,
                           "tokens_per_pass":tokens_per_pass,"expert_union":expert_union},
            "optimistic_tok_s":None,"evidence":"analytical_lower_bound_not_board_measurement"}
    # Exclude embedding row gathers, PLE table lookups, state/KV/activation,
    # unknown/unclassified ops, launch/sync and PCIe. Even a complete
    # recognized weight ledger is not an end-to-end latency prediction.
    if not incomplete or allow_incomplete:
        cpu=(1-expert_hit)*routed_pass/(ram_gbs*1e9)
        gpu=(expert_hit*routed_pass+dense)/(vram_gbs*1e9)
        result.update(cpu_wire_time_floor_s=cpu,gpu_wire_time_floor_s=gpu,
                      optimistic_tok_s=tokens_per_pass/max(cpu,gpu) if max(cpu,gpu)>0 else None)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('report',type=pathlib.Path)
    p.add_argument('--ram-gbs',type=float,required=True)
    p.add_argument('--vram-gbs',type=float,required=True)
    p.add_argument('--expert-hit',type=float,default=0)
    p.add_argument('--tokens-per-pass',type=int,default=1)
    p.add_argument('--expert-union',type=float,default=1)
    p.add_argument('--allow-incomplete',action='store_true',help='label a lower-bound-only estimate with omitted roles')
    a=p.parse_args()
    try:
        result=estimate(json.loads(a.report.read_text()),ram_gbs=a.ram_gbs,vram_gbs=a.vram_gbs,expert_hit=a.expert_hit,
                        tokens_per_pass=a.tokens_per_pass,expert_union=a.expert_union,allow_incomplete=a.allow_incomplete)
    except (ValueError,KeyError,TypeError,OSError) as exc:
        p.exit(2,f"gguf_routing_bounds: {exc}\n")
    print(json.dumps(result,indent=2))
    return 0

if __name__=='__main__': raise SystemExit(main())
