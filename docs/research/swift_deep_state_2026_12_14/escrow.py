"""Two-window rejoin certificate and a CPU FP32 replay check. No engine writes.
A is the number of committed inputs INCLUDING root. Action S (0) writes no snapshot.
Without --table all costs are hypothetical MiB-equivalent units, never timings."""
from collections import Counter
from functools import lru_cache
from itertools import product
import ctypes, math, struct, random, argparse, json, hashlib
from pathlib import Path

A=(1,2,3)
M=30*32*128*128*4
R=30*(128*(16+32)+32)*4 # FP32 K, delta, post-exp gate
H=3
AGG={"JA":(136,119),"Code":(101,156)}
def check(ok,why):
    if not ok: raise ValueError(why)
def due(h,p,a):
    if p and a>=p: return a-p
    return h+a
def legal(h,p):
    return 0<=h<=H and p in (0,1,2,3) and max(due(h,p,a) for a in A)<=H

def fp(x): return ctypes.c_float(x).value
_fma=ctypes.CDLL("libm.so.6").fmaf
_fma.restype=ctypes.c_float
_fma.argtypes=[ctypes.c_float]*3
def dot(a,b):
    parts=[]
    for i in range(0,128,32):
        s=0.
        for j in range(i,i+32): s=_fma(a[j],b[j],s)
        parts.append(s)
    return fp(fp(fp(parts[0]+parts[1])+parts[2])+parts[3])
def bits(s): return struct.pack("<128f",*s)
def numeric():
    # Same contraction for baseline and replay generator. Gate supplied AFTER exp.
    rng=random.Random(11019700)
    def vec(): return tuple(fp(rng.uniform(-.1,.1)) for _ in range(128))
    rows=[(vec(),vec(),fp(rng.uniform(-1,1)),fp(rng.uniform(.7,.99)),fp(rng.uniform(.1,.9))) for _ in range(12)]
    init=vec()
    @lru_cache(None)
    def direct(s,i):
        k,q,v,g,b=rows[i]
        d=fp(fp(v-fp(g*dot(s,k)))*b)
        new=tuple(_fma(g,z,fp(d*t)) for z,t in zip(s,k))
        return new,d,dot(new,q)
    @lru_cache(None)
    def apply(s,log):
        for i,delta in log:
            k,q,v,g,b=rows[i]
            s=tuple(_fma(g,z,fp(t*delta)) for t,z in zip(k,s))
        return s
    stat=Counter()
    def walk(j,truth,base,log):
        cur=apply(base,log)
        check(bits(cur)==bits(truth),"state mismatch")
        stat["state_checks"]+=1
        if j==4: stat["leaves"]+=1;return
        snapshots=[cur]; captured=[]
        for i in range(3*j,3*j+3):
            ref,d0,out0=direct(truth,i)
            cur,d,o=direct(cur,i)
            check(struct.pack("<ff",o,d)==struct.pack("<ff",out0,d0),"score")
            truth=ref; captured.append((i,d)); snapshots.append(cur)
            stat["column_outputs"]+=1
        for p in range(4):
            if not legal(len(log),p): continue
            check(bits(apply(base,log))==bits(snapshots[0]),"abort")
            stat["abort_checks"]+=1
            for a in A:
                if p and p<=a: b,u=snapshots[p],tuple(captured[p:a])
                else:
                    b,u=base,log+tuple(captured[:a])
                    stat["no_snapshot" if not p else "miss"]+=1
                check(len(u)==due(len(log),p,a),"due")
                walk(j+1,snapshots[a],b,u)
    walk(0,init,init,())
    s1,d1,_=direct(init,0);s2,d2,_=direct(s1,1);bad=direct(init,1)[1]
    check(bits(apply(s1,((1,bad),)))!=bits(s2),"stale delta was not caught")
    check(bits(apply(init,((1,d2),(0,d1))))!=bits(s2),"order violation")
    u,v=1.+2**-23,1.-2**-23
    check(fp(fp(u*v)-1)==0 and _fma(u,v,-1)!=0,"contract")
    return dict(stat,unique_baseline_steps=direct.cache_info().misses,negative_controls=3)

def hypothetical(lam):
    # MiB-equivalent units. lambda is per deferred row incl. record read and arithmetic.
    r=R/(2**20)
    def model(h,p):
        # p>1 may miss so all rows need factors. p=1 never needs first-row factors.
        return 60+60*bool(p)+(2 if p==1 else 3)*r+h*lam
    return {"units":"hypothetical_MiB_equivalent","name":"lambda="+str(lam),
            "drain":[[0,0]]+[[120+h*lam]*2 for h in A],
            "window":{f"{h},{p}":[[model(h,p)]*2 for a in A] for h,p in product(range(4),repeat=2) if legal(h,p)}}
def validate(t):
    check(t["units"] in ("hypothetical_MiB_equivalent","us"),"units")
    for h in range(H+1):
        pairs=[t["drain"][h]]
        for p in range(4):
            if legal(h,p):
                r=t["window"][f"{h},{p}"]
                check(len(r)==3,"need A=1,2,3")
                pairs+=r
        for lo,hi in pairs:
            check(math.isfinite(lo) and math.isfinite(hi) and 0<=lo<=hi,"cost range")
    check(t["drain"][0]==[0,0],"empty drain is zero")
    return t
def cert(t,h,p):
    # Certified over the supplied cost envelope ONLY, not an unconditional time guarantee.
    def C(h,p,a,end): return t["window"][f"{h},{p}"][a-1][end]
    D=t["drain"]
    pairs=[]; tails=[]
    for a in A:
        m=a-1
        n=due(h,p,a)
        g=C(h,1,a,0)-C(h,p,a,1)
        # Same successor argument uses identical downstream randomness and context.
        pairs.extend(g+C(m,1,b,0)-C(n,1,b,1) for b in A)
        tails.append(g+D[m][0]-D[n][1])
    return min(pairs),min(tails)
def policy(t,h):
    # Disallow consecutive nonroot decisions. Guaranteed-join candidates only.
    out=[(0,1)]
    for p in (0,2,3):
        if legal(h,p):
            g,_=cert(t,h,p)
            if g>0: out.append((g,p))
    return max(out)[1]
def bounds(t,n,m):
    # Exact min/max of lower certificate under fixed aggregate. h=reference backlog
    # except for a pending forced rejoin (tracked in flag). Include terminal penalty.
    flags={(0,-1,-1):(0.,0.,0,0)}
    for i in range(n):
        nex={}
        for (spent,h,prior),(lo,hi,cmin,cmax) in flags.items():
            # prior=-1: no pending pair. otherwise 4*h0+p of the first action.
            p=1 if prior>=0 or h<0 else policy(t,h)
            take=int(p!=1)
            gain=cert(t,h,p)[1] if take and i==n-1 else (cert(t,h,p)[0] if take else 0.)
            for a in A:
                k=spent+a-1
                if not k<=m<=k+2*(n-1-i): continue
                key=k,a-1,(4*h+p if take else -1)
                l,v,c,d=nex.get(key,(math.inf,-math.inf,n,n*-1))
                nex[key]=min(l,lo+gain),max(v,hi+gain),min(c,cmin+take),max(d,cmax+take)
        flags=nex
    return [min(x[0] for x in flags.values()),max(x[1] for x in flags.values()),
            min(x[2] for x in flags.values()),max(x[3] for x in flags.values())]
def audit_trace(t,seq):
    h=reference=0
    force=False
    count=Counter()
    bound=cost=spare=0.
    extra=0
    for i,a in enumerate(seq):
        p=1 if i==0 or force else policy(t,h)
        if p!=1:
            pair,tail=cert(t,h,p)
            bound+=(tail if i+1==len(seq) else pair)
            check(h==reference,'unjoined')
        count[str(p)]+=1
        cost+=t['window'][f'{h},{p}'][a-1][1]
        spare+=t['window'][f'{reference},1'][a-1][0]
        h=due(h,p,a); reference=a-1
        extra+=h-reference
        force=p!=1
        if not force: check(h==reference,"rejoin")
    cost+=t["drain"][h][1];spare+=t["drain"][reference][0]
    # Identity windows elsewhere are the same operation; do not penalize identical baseline twice.
    # Wide intervals for different executions are not themselves a guarantee of global wall time.
    if t['units'].startswith('hypothetical'):
        check(spare-cost>=bound-1e-5,"bound failure")
    return dict(rounds=len(seq),actions=dict(count),accepted_drafts=sum(seq)-len(seq),
                extra_updates_vs_root=extra,lower_certificate=bound,flush_h=h,
                baseline_lower=spare,candidate_upper=cost)
def exhaustive(t):
    groups={}
    for seq in product(A,repeat=6):
        m=sum(seq)-len(seq); r=audit_trace(t,seq)
        groups.setdefault(m,[]).append((r["lower_certificate"],r["actions"].get('0',0)))
    for m,g in groups.items():
        a,c=zip(*g); check(bounds(t,6,m)==[min(a),max(a),min(c),max(c)],"dp")
    return len(groups)
def trace(path):
    seq=[];ms=[]
    for line in Path(path).read_text().splitlines():
        data=line.split()
        check(len(data)==6,"expected nonserve six columns, one run")
        k,a,s=map(int,data[:3]); t,p,q=map(float,data[3:])
        check(k==3 and a in (0,1,2) and not s and math.isfinite(t) and t>=0
              and 0<=p<=1 and 0<=q<=1,"non T3, suffix, bad timing or probability")
        seq.append(a+1);ms.append(t)
    check(seq,'empty trace')
    return seq,dict(ms_recorded=sum(ms),window_count=len(ms),accepted_drafts=sum(seq)-len(seq))
def study(t):
    validate(t)
    return dict(units=t['units'],name=t.get('name','custom'),
                policy_by_h=[policy(t,h) for h in range(4)],
                pair_tail_LB={f"{h},{p}":cert(t,h,p) for h,p in product(range(4),repeat=2)
                              if p!=1 and legal(h,p)},
                aggregate_min_max_lower_certificate_and_nonroot_count={k:bounds(t,*v) for k,v in AGG.items()},
                synthetic={k:audit_trace(t,v) for k,v in {
                    'last_action_eos':[1,1], 'always_1':[1]*96, 'always_3':[3]*96,
                    'alternating':[1,3]*48,'same_histogram':[1]*48+[3]*48}.items()})
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument('--trace',help='native single-request spec trace, six columns')
    ap.add_argument('--table',help='measured interval table in us')
    ap.add_argument('--template',action='store_true')
    args=ap.parse_args()
    if args.template: out=hypothetical(20)
    elif args.trace or args.table:
        t=validate(json.loads(Path(args.table).read_text())) if args.table else hypothetical(20)
        out=study(t)
        if args.trace:
            seq,meta=trace(args.trace);out["recorded"]=meta
            out["whole"]=audit_trace(t,seq)
            if len(seq)>32:out["after_32_reset"]=audit_trace(t,seq[32:])
    else:
        out=dict(inputs=AGG,matrix_B=M,record_B=R,extra_max_B=M+6*R,
                 numeric=numeric(),aggregate_test_6_round_bins=exhaustive(hypothetical(20)),
                 sensitivity=[study(hypothetical(l)) for l in (5,20,55,60)])
    print(json.dumps(out,indent=2,sort_keys=True))
