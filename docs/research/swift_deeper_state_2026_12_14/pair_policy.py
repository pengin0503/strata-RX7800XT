"""Spec3: accepted-first-row commit pairing. Dependency-free offline schedule only.
No time numbers without labels; the public inputs are Windows IQ3_S aggregates.
--native reads the measured interval only. --envelope is optional, never learned from --native.
"""
import argparse, collections, itertools, json, math
from pathlib import Path
A=(1,2,3)
EVENTS=("snapshot","prefix_store","prefix_hit","prefix_append","slot_park","fork","serve_writeback",
        "final_export","eos","output_limit","context_reset","mode_switch","next_width_change",
        "graph_destroy","cancel","recoverable_error")
def require(ok,what):
    if not ok: raise ValueError(what)
def trace(path):
    seq=[];us=0.
    for line in Path(path).read_text().splitlines():
        tok=line.split()
        require(len(tok)==6,'six native CLI fields expected')
        t,a,s=map(int,tok[:3]); ms,p,q=map(float,tok[3:])
        require((t,s)==(3,0) and a in (0,1,2) and 0<=ms and math.isfinite(ms)
                and 0<=p<=1 and 0<=q<=1,'not a continuous spec3 nonsuffix trace')
        seq.append(a+1);us+=ms*1000
    require(seq and math.isfinite(us) and us>0,'no time coverage')
    return seq,us
def range_dp(n,m,cap):
    # Number of pairs under earliest eligible scheduling, excluding terminal singleton.
    d={(0,False):(0,0)}
    for i in range(n):
        nx={}
        for (s,forced),(lo,hi) in d.items():
            for a in A:
                k=s+a-1
                if k>m or k+2*(n-i-1)<m:continue
                take=not forced and a<=cap and i+1<n
                low,high=nx.get((k,take),(n+1,0))
                nx[k,take]=(min(low,lo+take),max(high,hi+take))
        d=nx
    return list(d[m,False])
def first(seq,cap=1):
    # i+1<len(seq) is the known final/forced boundary convention. Unknown exits charged separately.
    out=[];i=0
    while i+1<len(seq):
        if seq[i]<=cap:out.append(i);i+=2
        else:i+=1
    return out
def oracle(seq,fn):
    # Weighted independent edges. This is offline and cannot be a runtime forecast.
    prev=cur=0
    for i in range(len(seq)-1):
        prev,cur=cur,max(cur,prev+fn(seq[i],seq[i+1]))
    return cur
def space(seq,us):
    edges=first(seq)
    return dict(n=len(seq),accepted=sum(seq)-len(seq),paired=len(edges),
                matrix_MiB_before=len(seq)*180,matrix_MiB_after=len(seq)*180-120*len(edges),
                extra_raw_replayed_rows=len(edges),time_us=round(us,3),
                need_average_saving_us_per_pair_for_1pct=round(.01*us/len(edges),3) if edges else None)
def envelope(seq,base,t):
    # Direct whole-pair savings vs native. Keys are B in 1..3 order; never use actual B at admission.
    require(t["units"]=="us" and t["kind"] in ("synthetic","measured") and bool(t["regime_id"]),'unknown table')
    require(t.get("paired_same_inputs") is True,'unpaired')
    def finite(x):return type(x) in (int,float) and math.isfinite(x)
    for v in ("setup_upper","solo_gap_upper","max_boundary_loss"):
        require(finite(t[v]) and t[v]>=0,'cost')
    for route in ("raw","late"):
        require(len(t[route])==3,'B=1,2,3 required')
        for l,u in t[route]:require(finite(l) and finite(u) and l<=u,'bounds')
    # Uniform regime assumed. Solo gap is an upper bound on non-pair overhead relative to native.
    lb,route=max((min(l for l,u in t[k]),k) for k in ('raw','late'))
    starts=first(seq) if lb>0 else []
    actual_low=sum(t[route][seq[i+1]-1][0] for i in starts)
    # No baseline gain attributed to spill, allocator or startup. Charge adverse solo/transition costs.
    reserve=t['setup_upper']+t['max_boundary_loss']+t['solo_gap_upper']*(len(seq)-2*len(starts))
    robust=(lb*len(starts)-reserve) if starts else 0
    # If only chronological edges are known, omit the terminal edge; unknown terminal tail costs are
    # separately debited by the bound above. Optimistic oracle assumes zero nonpair and setup costs.
    ceiling=oracle(seq,lambda a,b: max(0,t['raw'][b-1][1],t['late'][b-1][1]) if a==1 else 0)
    return dict(table=t["regime_id"],kind=t["kind"],route_if_active=route if starts else "native",
                worst_pair_us=lb,scheduled=len(starts),observed_B_lower_before_reserve_us=actual_low,
                net_uniform_lower_us=robust,upper_oracle_us=ceiling,
                baseline_only_screen=("no-go even for offline oracle" if ceiling<.01*base else
                  "candidate, full controls required" if robust>=.01*base and starts else "hold"),
                assumptions="one homogeneous regime; disjoint additive gain envelopes; terminal debt once")
def enumerations():
    bins=collections.defaultdict(list);checks=0
    for seq in itertools.product(A,repeat=7):
        for cap in A:
            starts=first(seq,cap)
            assert len(starts)==oracle(seq,lambda a,b:int(a<=cap))
            bins[cap,sum(seq)-len(seq)].append(len(starts))
            checks+=1
        # Cross-check weighted DP by enumerating all disjoint edge masks.
        weights=[(3,-1,9)[b-1] if a==1 else 0 for a,b in zip(seq,seq[1:])]
        best=max(sum(v for j,v in enumerate(weights) if mask>>j&1)
                 for mask in range(1<<len(weights)) if not mask&(mask<<1))
        assert best==oracle(seq,lambda a,b:(3,-1,9)[b-1] if a==1 else 0)
    for (cap,m),v in bins.items():assert range_dp(7,m,cap)==[min(v),max(v)]
    # Edge (1,1) is available now but (1,3) may be much better.
    return dict(unweighted=checks,weighted=3**7,bins=len(bins),
                lookahead_counterexample=dict(A=[1,1,3],earliest=3,offline=9))
def lifecycle():
    # Abstract machine: a published watermark is what readers see. Never share an uncommitted suffix.
    tally=collections.Counter()
    for event,stage,failed in itertools.product(EVENTS,("deferred","verifying","joined"),(False,True)):
        epoch=7; gen=7; phys=(100,); logged=(101,)
        # During verifying, speculative work has not committed. After joined, B=2 also belongs to the request.
        target=(100,101,102,103) if stage=="joined" else (100,101)
        staged=(102,103,104) if stage=="verifying" else ()
        incomplete="joined" if stage=="joined" else "drain"
        # A simple event wait alone is not a publication fence for a still-deferred row.
        assert phys!=target; tally['stale_without_materialization']+=1
        if failed:
            # Synchronization/copy failure invalidates both live and cache generations, never retry in place.
            epoch+=1;phys=None;logged=()
        elif incomplete=='drain':
            staged=();phys+=logged;logged=()
        else:
            phys+=(101,102,103);logged=()
        allow=phys is not None and not logged and gen==epoch
        if failed:assert not allow;tally['invalidated']+=1
        else:assert allow and not staged and phys==target;tally['materialized']+=1
        epoch+=1;assert gen!=epoch;tally['stale_generation_rejected']+=1
    return dict(tally)
def synthetic():
    # Stress model only. Common OTHER includes all verification/draft except variant-specific
    # changes. c[n] is the exposed part of the conventional matrix commit. No bandwidth inference.
    out={}
    seqs={'short':[1,3]*24,'rejection_rich':[1,3]*96,'same_counts':[1]*96+[3]*96,
          'mostly_accepted':[3,2,3,3,1,3,2,3]*24,'no_eligible':[2,3]*96}
    for label,other,c,replay,late_write,early_write,kv_credit,factor_replay,anchor_write in (
        ('exposed',9200,[0,310,350,390,430],54,6,8,22,18,135),
        ('hidden',9200,[0,12,18,24,30],54,6,8,6,18,135),
        ('mixed',9200,[0,160,190,265,295],60,8,8,15,23,100),
        ('slow_verify',9200,[0,220,245,270,295],260,18,12,22,65,170)):
        rec={}
        direct=[c[1]+c[b]-c[b+1]-replay for b in A]
        cand=[v+kv_credit-late_write for v in direct]
        t=dict(regime_id=label,kind="synthetic",units="us",paired_same_inputs=True,
               setup_upper=240,solo_gap_upper=0,max_boundary_loss=120,
               raw=[[v-12,v+12] for v in direct],late=[[v-12,v+12] for v in cand])
        for name,seq in seqs.items():
            n=len(seq);base=n*other+sum(c[a] for a in seq)
            report=space(seq,base);report.update(envelope(seq,base,t))
            # Hypothetical warm active interval: the common startup must be paid at transition, not per pair.
            edges=first(seq);saves=sum(direct[seq[i+1]-1] for i in edges)
            raw=base-saves
            late=raw+len(edges)*(late_write-kv_credit)
            # Proactive factor at every fresh verify (including ineligible A>1). Credit only where read.
            early=raw+early_write*(n-len(edges))-len(edges)*(kv_credit+replay-factor_replay)
            # First-row anchor plus G01; and v2 skip when h=0 then force root, including terminal drain.
            def v2(skip):
                cost=n*other;h=0;forced=False
                for i,a in enumerate(seq):
                    s=skip and i>0 and h==0 and i+1<n and not forced
                    cost+=h*factor_replay+(3 if s else 2)*early_write+(0 if s else anchor_write)
                    h=a if s else a-1;forced=s
                return cost+(c[h]+h*factor_replay if h else 0)
            controls=dict(native=base,raw=raw,late=late,early=early,
                          g01=base+3*n*early_write-kv_credit*sum(seq),
                          anchor=v2(False),skip_root=v2(True))
            report.update(warm_us=controls,best_warm_mode=min(controls,key=controls.get),
                          policy_for_short="force native for short; first 256 generated tokens native")
            rec[name]=report
        out[label]=dict(example_table=t,fixtures=rec)
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--native",help="one homogeneous recorded CLI interval, exactly 6 columns, spec3 MTP-only")
    p.add_argument("--envelope",help="optional independent paired calibration in microseconds")
    args=p.parse_args()
    if args.native:
        seq,us=trace(args.native);out=space(seq,us)
        if args.envelope:out['screen']=envelope(seq,us,json.loads(Path(args.envelope).read_text()))
    else:
        require(not args.envelope,"requires --native")
        out=dict(exhaustive=enumerations(),fsm=lifecycle(),
             windows_IQ3S_aggregate_only={k:{'rows'+str(cap):range_dp(n,m,cap) for cap in A}
                       for k,n,m in [('JA',136,119),('Code',101,156)]},
             synthetic_only=synthetic())
    print(json.dumps(out,indent=2,sort_keys=True))
