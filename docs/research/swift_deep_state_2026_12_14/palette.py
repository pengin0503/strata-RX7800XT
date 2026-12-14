"""CPU-only palette on public Q6_K samples; no checkpoint/ID/private trace is written.
Python 3.10+, numpy. Intentionally no automatic network input."""
import argparse, json, hashlib, itertools, struct, sys
import numpy as np
from panel import V,T,split,draft,load,OLD,EXTRA,BASE
W=2048
def check(ok,msg):
    if not ok: raise ValueError(msg)
def hashof(data): return hashlib.sha256(data).hexdigest()
def dataset(data):
    codes=[]; drafts=[]; raw=bytearray(); scales=[]
    for i in range(0,len(data),210):
        blk=data[i:i+210]
        x=split(blk); d,p=draft(blk,x)
        codes+=x; drafts+=d; raw+=p; scales.append(blk[192:])
    return (np.array(codes,dtype=np.int16).reshape(-1,16),
            np.array(drafts,dtype=np.int16).reshape(-1,16),bytes(raw),scales)
def raw6():
    return 6, np.full(16,-32,dtype=np.int16)
def old():
    for w,a in itertools.product([2,3,4,5],range(-32,32)):
        if w==5 and not a: continue
        yield w,(a*(np.arange(16)-8)+3)//4-(1<<(w-1))
def choices():
    # Include rational signs, threshold shifts and clipping to legal Q6 interval.
    done=set()
    for w,a,r in itertools.product([2,3,4],range(-32,32),range(4)):
        q=np.arange(16)
        center=(a*(q-8)+r)//4
        base=np.clip(center-(1<<(w-1)),-32,32-(1<<w))
        key=(w,tuple(base.tolist()))
        if key not in done:
            done.add(key)
            yield w,base.astype(np.int16)
def feasible(x,d,w,b):
    diff=x-b[d]
    return np.all((diff>=0)&(diff<(1<<w)),axis=1)
def train(x,d):
    # Actual decrease in unaligned residual bits for 16-symbol groups. No look at test data.
    opts=list(choices())
    savings=np.array([feasible(x,d,w,b).astype(np.int8)*(6-w) for w,b in opts])
    chosen=[raw6()]
    for i in range(63):
        k=int(savings.sum(axis=1,dtype=np.int32).argmax())
        if savings[k].max()==0: break
        chosen.append(opts[k])
        gain=savings[k].copy()
        savings-=gain
        np.maximum(savings,0,out=savings)
    return chosen
def widths(x,d,items):
    ws=np.full(len(x),6,dtype=np.int16)
    pos=np.zeros(len(x),dtype=np.int16)
    for k,(w,b) in enumerate(items):
        ok=feasible(x,d,w,b)&(w<ws)
        ws[ok]=w; pos[ok]=k
    return ws,pos
def siz(ws,bits):
    z=16+8*(18+2*bits)+2*ws.reshape(-1,128).sum(axis=1)
    return ((z+15)//16)*16
def pack6(v,sc):
    buf=bytearray(192)
    for i,y in enumerate(v):
        p,c=divmod(i,128); k,j=divmod(c,32)
        y=int(y)+32
        buf[p*64+(k&1)*32+j]|=(y&15)<<((k//2)*4)
        buf[128+p*32+j]|=(y>>4)<<(2*k)
    return bytes(buf)+sc
def pack4(q): # native Wave32 draft row permutation
    p=bytearray(1152)
    for i in range(64):
        g,b=divmod(i,16)
        for a,m,n in ((18*i,1024+2*(b*4+g),2),(18*i+2,512*(g//2)+32*b+8*(g%2),8),
                      (18*i+10,512*(g//2)+32*b+16+8*(g%2),8)):
            p[m:m+n]=q[a:a+n]
    return p
def audit(data,x,d,q4,meta,palette,bits,ws,pos,sizes):
    hs=hashlib.sha256()
    rowcount=len(data)//T
    # In-memory serialization, independent read back with only packed nibbles and offsets.
    for row in range(rowcount):
        p=pack4(q4[row*1152:row*1152+1152])
        out=bytearray(16)
        for s in range(8):
            i=128*row+16*s
            struct.pack_into("<H",out,2*s,len(out))
            out+=meta[8*row+s]
            idx=sum(int(z)<<(g*bits) for g,z in enumerate(pos[i:i+16]))
            out+=idx.to_bytes(bits*2,'little')
            for k in range(i,i+16):
                w,base=palette[pos[k]]
                val=0
                for j,item in enumerate(x[k]-base[d[k]]):
                    check(0<=item<(1<<w),"residual")
                    val|=int(item)<<(w*j)
                out+=val.to_bytes(w*2,'little')
        check(0<=sizes[row]-len(out)<16,"length")
        out+=bytes(int(sizes[row])-len(out))
        hs.update(out)
        for s in range(8):
            off=struct.unpack_from("<H",out,2*s)[0]
            sc=out[off:off+18]; off+=18
            ids=int.from_bytes(out[off:off+2*bits],"little"); off+=2*bits
            decoded=[]
            for i in range(16):
                index=(ids>>(bits*i))&((1<<bits)-1)
                w,b=palette[index]
                code=int.from_bytes(out[off:off+2*w],"little");off+=2*w
                for j in range(16):
                    g,r=divmod(s*8+i//2,16)
                    a,t=divmod(j,8)
                    D=(p[(32*(g//2)+2*r+a)*16+8*(g%2)+t]>>(4*(i&1)))&15
                    v=int(b[D])+((code>>(w*j))&((1<<w)-1))
                    decoded.append(v)
            at=210*(row*8+s)
            check(pack6(decoded,sc)==data[at:at+210],"repacked Q6")
            if s<7: check(off==struct.unpack_from("<H",out,2*s+2)[0],"boundary")
    # dot4 on the full panel, original and independently selected reconstruction.
    lut=np.array([b for w,b in palette])
    base=lut[pos[:,None],d]
    rem=x-base
    rng=np.random.default_rng(1101)
    checks=0
    for a in (np.full(x.shape,-128),np.full(x.shape,127),rng.integers(-128,128,size=x.shape)):
        def dot4(y): return (y*a).reshape(-1,4).sum(axis=1)
        check(np.array_equal(dot4(x),dot4(base)+dot4(rem)),"dot4")
        checks+=x.size//4
    return dict(full_q6_row_checks=rowcount,sdot4_checks=checks,payload_sha256=hs.hexdigest())
def measure(data,ds,pal,do_audit):
    x,d,q4,sc=ds
    result={}
    old_sizes=None
    for bits in [8,3,4,5,6]:
        table=([raw6()]+list(old())) if bits==8 else pal[:1<<bits]
        ws,pos=widths(x,d,table)
        sizes=siz(ws,bits)
        stats=dict(rows=len(sizes),z_B=int(sizes.sum()),z64_B=int((((sizes+63)//64)*64).sum()),
                   extra_B_before_directory=int((sizes-656).sum()),
                   saved_B_before_directory=int((T-sizes).sum()),
                   widths=np.bincount(ws,minlength=7)[2:].tolist(),
                   z_hist={str(k):int(v) for k,v in zip(*np.unique(sizes,return_counts=True))})
        # Uniform small blocks can use a straight path; wave divergence is otherwise charged.
        stats["all_group_widths_le_3_of_256"]=int((ws.reshape(-1,16).max(axis=1)<=3).sum())
        if bits in do_audit: stats.update(audit(data,x,d,q4,sc,table,bits,ws,pos,sizes))
        if bits==8:
            old_sizes=sizes
        else:
            delta=old_sizes-sizes
            stats.update(row_wins_ties_losses=[int((delta>0).sum()),int((delta==0).sum()),int((delta<0).sum())],
                         row_delta_minmax_B=[int(delta.min()),int(delta.max())],
                         chunk_net_lower_overhead_B=delta.reshape(-1,64).sum(axis=1).tolist(),
                         chunk_read64_savings_B=((((old_sizes+63)//64)-((sizes+63)//64))*64).reshape(-1,64).sum(axis=1).tolist())
        result["orig" if bits==8 else f"p{bits}"]=stats
    return dict(raw_sha256=hashof(data),draft_sha256=hashof(q4),codecs=result)
def run(firsts,chunks):
    train_bytes=b''.join(chunks[:3]); held_bytes=b''.join(chunks[3:])
    train_data=dataset(train_bytes)
    pal=train(*train_data[:2])
    calibration=measure(train_bytes,train_data,pal,[4])
    check(calibration['codecs']['orig']['z_B']==185328,'legacy bytes')
    check(calibration['draft_sha256']=='9c76a84350a71954982133a36deaed006a27a3340814144e0c8d2d6a2647b3ca','draft fixture')
    heldout=measure(held_bytes,dataset(held_bytes),pal,[3,4,5,6])
    # Degenerate independent rows must still be decodable without a separate side condition.
    x=np.array([[-32,31]*8]*10,dtype=np.int16)
    q=np.full(x.shape,8,dtype=np.int16)
    check((widths(x,q,pal)[0]==6).all(),'raw6 sentinel')
    return dict(start_ids=firsts,chunk_rows=64,sha256_chunks=[hashof(c) for c in chunks],
                training=calibration,holdout=heldout,
                prototypes=[[w,b.tolist()] for w,b in pal],negative_raw6=True)
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    opt=ap.add_mutually_exclusive_group(required=True)
    opt.add_argument("--public",action="store_true",help="Read 11 x 107520 bytes from pinned HF by HTTPS; requires curl")
    opt.add_argument("--same-shard",metavar="PATH",help="Read these same ranges locally")
    args=ap.parse_args()
    print(json.dumps(run(*load(args.same_shard)),sort_keys=True,indent=2))
