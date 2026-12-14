#!/usr/bin/env python3
"""SeatLoRA research-only falsifier. Never writes a deployable model outside temporary scratch."""
import argparse, contextlib, hashlib, importlib.util, io, itertools, json, os, re, struct
import subprocess, tempfile, zlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PIN = "ff07098048e0f4b7184322f382860bcb04ef6644"
COL, ROW, B, R, V = 2048, 160, 64, 8, 248320
F = np.float32

def check(x, why):
    if not x:
        raise ValueError(why)

def module(path, expected):
    check(hashlib.sha256(path.read_bytes()).hexdigest()==expected, "unexpected input: "+path.name)
    spec=importlib.util.spec_from_file_location(path.stem,path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj

def recover(cap, stdout,labels_only=False):
    """Native CLI, serial spec=2. External caller must attest same process, no follow/override."""
    def read(key):
        lines = re.findall(r"^"+key+r"  :([^\n]*)$",stdout,re.M)
        check(len(lines)==1, "missing/duplicate native IDs")
        ids=np.array([int(x) for x in lines[0].split()],dtype=np.int64)
        check(len(ids)>0 and ids.min()>=0 and ids.max()<cap.identity[2], "range")
        return ids
    p=read("prompt")
    y=read("output")
    at=cap.examples["position"]-len(p)
    check(len(y)>1 and at[0]==0 and at[-1]+1<len(y) and at[-1]>=len(y)-3, "missing edge")
    check(np.all(np.isin(np.diff(at), [1,2])), "unexplained step")
    check(np.array_equal(y[at],cap.examples["anchor"]), "anchor mismatch")
    target=y[at+1]
    inside=np.isin(target,cap.ids)
    check(not np.any((np.diff(at)==2) & ~inside[:-1]), "impossible two-step advance")
    if labels_only: return target
    return dict(pairs=len(at),oov=int((~inside).sum()),step2=int((np.diff(at)==2).sum()))

def join_check():
    class Fake:
        identity=(2048,3,V,0)
        ids=np.array([10,17,25])
        examples={"position":np.array([3,4,6]),"anchor":np.array([11,204,38])}
    ok="prompt  : 9 8 7\noutput  : 11 204 17 38 25\n"
    out=recover(Fake,ok)
    check(out["oov"]==1 and out["step2"]==1,"alignment")
    bad=[ok.replace("204","203"),ok.replace(" 25\n","\n"),ok+ok,ok.replace(" 17 "," 246 ")]
    for text in bad:
        try: recover(Fake,text)
        except ValueError: continue
        raise ValueError("missed invalid join")
    return dict(valid=out,corrupt_rejected=len(bad))

def read_rows(panel,sample):
    if sample:
        raw=sample.read_bytes()
    else:
        _,chunks=panel.load(legacy=True)
        raw=b"".join(chunks)
    check(len(raw)==192*1680 and hashlib.sha256(raw).hexdigest()==panel.LEGACY,"Q6 sample")
    w6=[];q4=bytearray()
    for j in range(0,len(raw),210):
        block=raw[j:j+210];q=panel.split(block)
        w6.extend(np.repeat(struct.unpack_from("<16b",block,192),16)*struct.unpack_from("<e",block,208)[0]*q)
        q4+=panel.draft(block,q)[1]
    ids=np.array([i+j for i in panel.OLD for j in range(64)],dtype="<i4")
    w6=np.array(w6,dtype=np.float64).reshape(192,COL)
    q4=np.frombuffer(q4,"u1").reshape(192,B,18)
    keep=np.arange(192)%6!=5
    order=np.argsort(~keep,kind='stable')
    return ids[order],w6[order],q4[order][:ROW]

def tree(z):
    while z.shape[-1]>1:
        h=z.shape[-1]//2
        z=z[...,:h]+z[...,h:]
    return z[...,0]

def xpack(x):
    x=x.astype(F).reshape(-1,B,32)
    d=np.max(abs(x),axis=-1)/F(127)
    s=tree(x)
    check(np.all(d>0) and np.max(abs(s))<65504,"finite probe")
    z=x/d[:,:,None]
    v=(np.sign(z)*np.floor(abs(z.astype("d"))+.5)).astype("i1")
    return np.concatenate((np.stack((d,s),axis=-1).astype("<f2").view("u1"),v.view("u1")),axis=-1)

def unpack(q4):
    s=q4[:,:,:2].copy().view("<f2").reshape(len(q4),B).astype(F)
    w=q4[:,:,2:]
    c=np.concatenate((w&15,w>>4),axis=2).astype(F)
    return c,s

def packed_features(xq,code):
    # One 32-weight block split into halves [0..7,16..23] and [8..15,24..31].
    # Keep each half separate to model the online Wave32 dot reduction.
    ds=xq[:,:,:4].copy().view("<f2").astype(F)
    x=xq[:,:,4:].view("i1").astype(F)
    def halves(a):
        return a.reshape(*a.shape[:2],2,2,8).swapaxes(2,3).reshape(*a.shape[:2],2,16)
    dot=np.einsum("nbhk,vbhk->nvbh",halves(x),halves(code))
    return dot*ds[:,None,:,0,None]-F(4)*ds[:,None,:,1,None]

def score(z,scale):
    # Reference in RN32, uncontracted. Not an oracle for device flags.
    ans=[]
    for start in range(0,len(z),64):
        t=z[start:start+64]*scale[None,:,:,None]
        t=t.reshape(len(t),len(scale),4,32)
        ans.append(tree(((t[:,:,0]+t[:,:,1])+t[:,:,2])+t[:,:,3]))
    return np.concatenate(ans)

def candidates(logits,k):
    check(np.isfinite(logits).all(),"nonfinite logits")
    rows=np.argsort(-logits,axis=1,kind="stable")[:,:k+1]
    return rows,np.take_along_axis(logits,rows,axis=1)

def winner(short,S,updated):
    it,val=short
    check(len(S)<it.shape[1] and len(set(S))==len(S) and np.isfinite(updated).all(),"rank")
    good=~np.isin(it,S)
    check(good.any(axis=1).all(),"missing untouched row")
    ix=good.argmax(axis=1)
    idx=np.arange(len(it))
    best=it[idx,ix];v=val[idx,ix]
    for j,row in enumerate(S):
        z=updated[:,j]
        take=(z>v)|((z==v)&(row<best))
        best=np.where(take,row,best)
        v=np.where(take,z,v)
    return best

def certificate():
    rng=np.random.default_rng(7)
    checks=0
    for width in [9,95324]:
        count=33 if width>100 else 768
        x=rng.integers(-9,10,(count,width)).astype(F)
        short=candidates(x,R)
        for n in range(1,R+1):
            s=rng.choice(width,n,replace=False).tolist()
            new=rng.integers(-10,11,(count,n)).astype(F)
            full=x.copy()
            full[:,s]=new
            check(np.array_equal(winner(short,s,new),full.argmax(axis=1)),"outside-max certificate")
            checks+=count
    # All top-r edited down; next untouched row is needed. Equal logits break by row, not mapped token.
    x=np.arange(R,-1,-1,dtype=F)[None,:]
    s=list(range(R))
    check(winner(candidates(x,R),s,np.full((1,R),-1))[0]==R,"r+1 sharpness")
    check(winner(candidates(x,R),s,np.zeros((1,R)))[0]==0,"tie")
    # Top token is unchanged, probability crosses the threshold.
    p=[float(np.exp(1)/(np.exp(1)+np.exp(j))) for j in [-10.,.9]]
    check(p[0]>.8>p[1],"adaptive counterexample")
    return dict(rows=checks,full_width_rows=33*8,r_only_fails=True,probability_counterexample=[round(a,6) for a in p])


def tile_check(cap):
    # 95,324 virtual rows by periodic replication of the public 160, no fake model file.
    # The first block has all earliest ties; later copies must never replace their winners.
    class Rows:
        def __len__(self):
            return 95324
        def __getitem__(self,sl):
            return cap.base[np.arange(sl.start,min(sl.stop,len(self)))%ROW]
    class Fixture:
        identity=(COL,95324,V,0)
        base=Rows()
        ids=np.arange(95324,dtype=np.int32)
        examples=cap.examples[:9].copy()
    Fixture.examples["position"][:]=np.arange(3,12)
    codes,s=unpack(cap.base)
    x=Fixture.examples["xq"]
    true=score(packed_features(x,codes),s).argmax(axis=1)
    values=np.array([0,*true],dtype=int)
    values[6]=95325
    Fixture.examples["anchor"][:]=values[:-1]
    result=screen(Fixture,"prompt  : 1 2 3\noutput  : "+" ".join(map(str,values))+"\n")
    check(result["oov"]==1 and result["cpu_fixed_state"]["hits"]==8,"full-width tile tie/edge")
    return result

def export_check(root,md,tmp,raw,ids,scaled,xq,teach,selected):
    base=ids[:ROW].tobytes()+raw.tobytes()
    def capture(name,sl):
        path=tmp/name
        with path.open("xb") as f:
            f.write(md.HEADER.pack(b"SMTPCAP1",COL,ROW,V,zlib.crc32(base),0));f.write(base)
            for i in range(sl.start,sl.stop):
                f.write(struct.pack("<qi",i,0)); f.write(xq[i].tobytes())
                f.write(teach[i,:ROW].astype("<f4").tobytes())
        return md.Capture(path)
    train=capture("train",slice(0,512))
    val=capture("val",slice(512,896))
    good=tmp/"good"
    train.export(good,scaled)
    bad=tmp/"changed"
    blob=bytearray(good.read_bytes())
    blob[md.HEADER.size+3]^=1
    blob[24:28]=struct.pack("<I",zlib.crc32(blob[md.HEADER.size:]))
    bad.write_bytes(blob)
    exe=tmp/"reader"
    subprocess.run([os.getenv("CXX","c++"),"-O2","-std=c++17","-Wall","-Wextra","-Werror",
                    "-I"+str(root/"engine/include"),HERE/"loader.cpp","-o",exe],check=True)
    lines=subprocess.check_output([exe,train.path,good,bad],text=True)
    a,b=map(int,lines.split())
    check(a==len(selected) and b==np.count_nonzero(scaled!=train.scales),"pack count")
    dest=tmp/"t48"
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            k0,k1=md.train(train,dest,validation=val)
        learned=np.frombuffer(dest.read_bytes(),dtype=np.uint8,offset=md.HEADER.size).reshape(ROW,B,18)
        kld=[round(k0,8),round(k1,8)]
        control=unpack(learned)[1]
    except ValueError as exc:
        if "no held-out KL improvement" not in str(exc): raise
        kld="no validation improvement; unchanged"
        control=train.scales
    return dict(virtual_width=tile_check(train),touched_rows=a,touched_scales=b,altered_code_rejected=True,t48_val_kl=kld),control

def ceiling(top,target,v,budget):
    """Upper bound for recoverable errors at fixed inputs. No assumptions on editable logits."""
    check(top.shape==(len(target),budget+1),"shortlist width")
    hit=target==top[:,0]
    usable=(target>=0)&(target<v)&~hit
    # If the label is unedited, every blocker must be edited. Use integer charges so rounding
    # cannot turn the necessary condition into an underestimate. Unknown rank > r receives no blocker bill.
    denom=840  # lcm(1..8)
    check(1<=budget<=8,"rank")
    cap=np.zeros(v,dtype=np.int64)
    edges=np.zeros(v,dtype=np.int64)
    for y,t in zip(target[usable],top[usable]):
        cap[y]+=denom
        edges[y]+=1
        edges[t[0]]+=1
        js=np.flatnonzero(t==y)
        if len(js):
            d=int(js[0])
            cap[t[:d]]+=denom//d
    topn=lambda x:int(np.sort(x)[-budget:].sum())
    e=int(usable.sum())
    weak=min(e,topn(edges))
    strong=min(e,weak,topn(cap)//denom)
    return dict(hits=int(hit.sum()),in_vocab_errors=e,winner_or_label_cap=weak,
                blocker_cap=strong,first_hit_ceiling=int(hit.sum())+strong)

def check_ceiling():
    rng=np.random.default_rng(193)
    tests=0
    for _ in range(64):
        x=rng.integers(-3,4,(29,9)).astype(F)
        y=rng.integers(0,11,29)
        rank=np.argsort(-x,kind="stable")
        for r in range(1,5):
            cap=ceiling(rank[:,:r+1],y,9,r)["blocker_cap"]
            good=(y<9)&(rank[:,0]!=y)
            for S in itertools.combinations(range(9),r):
                # Count even incompatible (per-example) oracle edits, not just one common matrix.
                mask=np.isin(rank,S)
                best=rank[np.arange(len(y)),(~mask).argmax(axis=1)]
                possible=good&((y==best)|np.isin(y,S))
                check(possible.sum()<=cap,"underestimated ceiling")
                tests+=1
    return tests

def screen(cap,stdout):
    # Expensive opt-in: one pass over the original Q4 rows per capture activation.
    # Tile both axes. No full logit matrix serialization. CPU reduction not a GPU oracle.
    meta=recover(cap,stdout)
    labels=recover(cap,stdout,labels_only=True)
    lookup=np.full(cap.identity[2],-1,dtype=np.int32)
    lookup[cap.ids]=np.arange(len(cap.ids),dtype=np.int32)
    top=[]
    for start in range(0,len(cap.examples),8):
        xq=cap.examples["xq"][start:start+8]
        val=np.empty((len(xq),0),dtype=F)
        row=np.empty((len(xq),0),dtype=np.int32)
        for off in range(0,len(cap.base),512):
            c,s=unpack(cap.base[off:off+512])
            block=score(packed_features(xq,c),s)
            check(np.isfinite(block).all(),"nonfinite replay")
            val=np.concatenate((val,block),axis=1)
            row=np.concatenate((row,np.tile(np.arange(off,off+len(c)),(len(xq),1))),axis=1)
            order=np.argsort(-val,axis=1,kind="stable")[:,:R+1]
            val=np.take_along_axis(val,order,axis=1)
            row=np.take_along_axis(row,order,axis=1)
        top.append(row)
    meta["cpu_fixed_state"]=ceiling(np.concatenate(top),lookup[labels],len(cap.ids),R)
    return meta

def gate(base,updated,second,updated2,selected,labels):
    # Exhaustive row dropout on validation only. Label scenarios share hidden inputs deliberately.
    k=len(selected)
    short=candidates(base,R);short2=candidates(second,R)
    w=[base.argmax(axis=1),second.argmax(axis=1)]
    reference=[replay(y,*w) for y in labels]
    best=None
    feasible=0
    for m in range(1<<k):
        s=[i for j,i in enumerate(selected) if m&(1<<j)]
        a=winner(short,s,updated[:,s]);b=winner(short2,s,updated2[:,s])
        metrics=[replay(y,a,b) for y in labels]
        gain=[x["rounds"]-z["rounds"] for x,z in zip(reference,metrics)]
        gains=[z["first_hits"]-x["first_hits"] for x,z in zip(reference,metrics)]
        if min(gain)>=0 and min(gains)>=0:
            feasible+=1
            key=(gain[0],sum(gain),-len(s),-m)
            if best is None or key>best[0]:best=(key,s,gain,gains)
    check(best is not None,"missing empty fallback")
    return dict(eligible=feasible,examined=1<<k,active=best[1],
                gained_rounds=best[2],gained_first_hits=best[3])

def replay(y,a,b):
    # Synthetic counterfactual lattice at every anchor. b[t] is conditional on a[t] being correct.
    # No claim about real recurrence. Excludes first mandatory native target token and TTFT.
    h1=a==y
    h2=b==y
    hist=[0,0,0]
    for start in range(0,len(y),128):
        at=start;stop=min(start+128,len(y))
        while at<stop:
            n=0
            if at+1<stop and h1[at]:
                n=1
                if at+2<stop and h2[at+1]: n=2
            hist[n]+=1
            at+=n+1
    check(sum((j+1)*n for j,n in enumerate(hist))==len(y),"token budget")
    return dict(first_hits=int(h1.sum()),rounds=sum(hist),commit_1_2_3=hist)

def paradox():
    for n in range(4,9):
        y=np.ones(n,dtype=int)
        for aa in itertools.product((0,1),repeat=n-1):
            for bb in itertools.product((0,1),repeat=n-1):
                a=np.array(aa+(0,)); b=np.array((0,)+bb)
                c=replay(y,a,b)
                for i in range(n-1):
                    if a[i]: continue
                    v=a.copy();v[i]=1
                    d=replay(y,v,b)
                    if d["rounds"]>c["rounds"]:
                        return dict(before=a.tolist(),after=v.tolist(),second=b.tolist(),old=c,new=d)
    raise AssertionError("no counterexample")

def fit(z,s,teacher,base):
    # Penalized least-squares in block-scale factor space. Teacher target is an artificial logit proxy.
    X=(z[:512,:,:,0]+z[:512,:,:,1])*s[None,:,:]
    X=X.astype("d").transpose(1,0,2)
    gram=X.swapaxes(1,2)@X
    rhs=(X.swapaxes(1,2)@(teacher[:512,:ROW]-base[:512]).T[:,:,None])[:,:,0]
    lam=np.trace(gram,axis1=1,axis2=2)/B*.12
    delta=np.linalg.solve(gram+lam[:,None,None]*np.eye(B),rhs[:,:,None])[:,:,0]
    return np.clip(delta,-.5,.5)

def half(s):
    return s.astype("<f2").astype(F)

def choose(z,base,scales,fit_delta,y):
    grid=[.5,1.0,1.5]
    options=[half(scales*(1+np.clip(a*fit_delta,-.5,.5))) for a in grid]
    scores=[score(z,h) for h in options]
    r=candidates(base,R)
    S=[];picked=[]
    live=base.argmax(axis=1)
    seen=0
    for _ in range(R):
        best=None
        for j in range(ROW):
            if j in S: continue
            for k,p in enumerate(scores):
                alt=np.column_stack([scores[q][:,i] for i,q in zip(S,picked)]+[p[:,j]])
                w=winner(r,S+[j],alt)
                gain=int((w==y).sum()-(live==y).sum())
                lost=int(((live==y)&(w!=y)).sum())
                seen+=1
                if gain>0 and (not best or (gain,-lost)>best[0]):
                    best=((gain,-lost),j,k,w)
        if not best: break
        _,j,k,live=best
        S.append(j);picked.append(k)
    ret=scales.copy()
    for j,k in zip(S,picked): ret[j]=options[k][j]
    check(np.array_equal(score(z,ret).argmax(axis=1),live),"support winner")
    return ret,S,picked,seen

def requant(w):
    r=w.astype(F).reshape(-1,B,32)
    peak=np.take_along_axis(r,np.argmax(abs(r),axis=2)[:,:,None],axis=2)
    d=peak/F(-8)
    inv=np.divide(F(1),d,out=np.zeros_like(d),where=d!=0)
    q=np.clip(np.trunc(r*inv+F(8.5)),0,15).astype(F)
    return q,half(d[:,:,0])

def trial(root,md,panel,sample):
    ids,w6,raw=read_rows(panel,sample)
    c,s=unpack(raw)
    w4=((c.astype("d")-8)*s[:,:,None]).reshape(ROW,COL)
    # Artificial shift in the teacher hidden vector. It makes only eight rows deviate systematically.
    # Labels include all 192 proxy classes, not the production 248,320.
    rng=np.random.default_rng(18255)
    n=512+384+1024*3
    x=rng.normal(size=(n,COL)).astype(F)
    x2=x+F(.18)*rng.normal(size=x.shape).astype(F)
    known=np.array([7,19,33,42,65,78,90,115])
    dirs=(np.where(rng.random((R,B,1))<.5,-1.,1.)*w4[known].reshape(R,B,32)).reshape(R,COL)*.4
    add=x.astype("d")@dirs.T
    strength=np.repeat([1.,0.,-1.],[1920,1024,1024])
    # W6 contains a duplicate; take the pseudoinverse. Obtain the specified shift via the minimum-norm teacher activation change.
    lift=np.linalg.pinv(w6)[:,known]
    target_x=x.astype("d")+(add*strength[:,None])@lift.T
    teach=target_x@w6.T
    delta=teach-x.astype("d")@w6.T
    check(np.allclose(delta[:,known],add*strength[:,None],atol=1e-9),"lift")
    check(np.max(abs(np.delete(delta,known,axis=1)))<1e-9,"shift leaked")
    y=teach.argmax(axis=1)
    xq=xpack(x)
    z=packed_features(xq,c)
    stock=score(z,s)
    fd=fit(z,s,teach,stock)
    va=slice(512,896)
    sl,S,ks,seen=choose(z[va],stock[va],s,fd,y[va])
    allrow=half(s*(1+fd))
    # Verify that the stored change really is B@A with B a selector, not "scale rank".
    ba=(sl.astype("d")-s.astype("d"))[:,:,None]*(c.astype("d")-8)
    A=ba[S].reshape(len(S),COL)
    check(np.array_equal(np.eye(ROW)[:,S]@A,ba.reshape(ROW,COL)),"not low rank")
    with tempfile.TemporaryDirectory() as tmp:
        load,kl=export_check(root,md,Path(tmp),raw,ids,sl,xq,teach,S)
    # Strong row-shared control: ridge regression of all logits, truncated to rank R in weight space.
    # Not trained with the same number of coefficients as the sparse arm.
    X=x[:512].astype("d")
    residual=teach[:512,:ROW]-stock[:512]
    dense=np.linalg.solve(X@X.T+np.eye(512)*.12*COL,residual).T@X
    U,sv,Vh=np.linalg.svd(dense,full_matrices=False)
    lora=(U[:,:R]*sv[:R])@Vh[:R]
    rq,rs=requant(w4+lora)
    base0,sc0=requant(w4)
    def evaluate(A,z,base,xq):
        sscore=score(z,sl)
        w=winner(candidates(base,R),S,sscore[:,S])
        check(np.array_equal(w,sscore.argmax(axis=1)),"test argmax")
        return {"Q6_fp64_proxy":(A.astype("d")@w6[:ROW].T).argmax(axis=1),
                "Q4_stock":base.argmax(axis=1),"T4_8":score(z,kl).argmax(axis=1),
                "all_scale_ridge":score(z,allrow).argmax(axis=1),"SeatLoRA":w,
                "dense_rank8_unmerged":(base+A.astype("d")@lora.T).argmax(axis=1),
                "dense_rank8_requant":score(packed_features(xq,rq),rs).argmax(axis=1),
                "requant_no_delta":score(packed_features(xq,base0),sc0).argmax(axis=1)}
    first=evaluate(x,z,stock,xq)
    xq2=xpack(x2)
    z2=packed_features(xq2,c)
    second=evaluate(x2,z2,score(z2,s),xq2)
    # A separate near/far stress check on selection inputs; not labels for new positions.
    views=[((x[va].astype("d")@w6.T)+f*delta[va]).argmax(axis=1) for f in (1,0,-1)]
    trial_gate=gate(stock[va],score(z[va],sl),score(z2[va],s),score(z2[va],sl),S,views)
    gg=s.copy()
    for j in trial_gate["active"]: gg[j]=sl[j]
    first["drop_gate"]=score(z,gg).argmax(axis=1)
    second["drop_gate"]=score(z2,gg).argmax(axis=1)
    results={}
    for name,off in [("injected",896),("no_shift",1920),("inverted",2944)]:
        a=slice(off,off+1024)
        cuts={k:replay(y[a],first[k][a],second[k][a]) for k in first}
        results[name]={"oov":int((y[a]>=ROW).sum()),"arms":cuts,
                       "ceiling":ceiling(candidates(stock[a],R)[0],y[a],ROW,R)}
    return dict(pin=PIN,numpy=np.__version__,q4_sha256=hashlib.sha256(raw).hexdigest(),
                ceiling_exhaustive=check_ceiling(),gate=trial_gate,sample_ids=panel.OLD,train=512,selection=384,selected=S,grid_indices=ks,proposals=seen,
                changed_nibbles=dict(dense_rank8=int((rq!=c).sum()),no_delta=int((base0!=c).sum())),
                loader=load,holdout=results,join=join_check(),certificate=certificate(),paradox=paradox())

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sample",type=Path,help="concatenated 3x64 public row ranges, SHA checked")
    g.add_argument("--fetch",action="store_true",help="download the same 3 pinned ranges; never writes weights persistently")
    g.add_argument("--capture",type=Path,help="audit an existing private native spec2 capture; no training or model export")
    ap.add_argument("--stdout",type=Path,help="same-run CLI stdout for --capture")
    ap.add_argument("--audit-rank",action="store_true",help="expensive CPU r=8 fixed-input ceiling on a same-run capture")
    args=ap.parse_args()
    md=module(args.root/"terminal/tools/mtp_distill.py","540d5d587bc273a59379f04bac7938f5ee5dc8ef9d307b0534af7d3ced3e47ca")
    if args.capture:
        if not args.stdout: ap.error("--capture requires --stdout")
        cap=md.Capture(args.capture)
        check(cap.identity[:3]==(COL,95324,V),"expected Swift 95k geometry")
        out=(screen if args.audit_rank else recover)(cap,args.stdout.read_text())
    else:
        if args.stdout or args.audit_rank: ap.error("--stdout/--audit-rank only with --capture")
        panel=module(args.root/"docs/research/swift_deep_state_2026_12_14/panel.py",
                     "2fb03c0bf67592cd4deec063ae2c2dc4854379d707396d99429823fb65a3d469")
        out=trial(args.root,md,panel,args.sample)
    print(json.dumps(out,indent=2,sort_keys=True))

if __name__=="__main__":
    main()

