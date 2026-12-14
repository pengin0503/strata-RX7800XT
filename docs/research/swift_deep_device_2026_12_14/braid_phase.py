#!/usr/bin/env python3
"""Reference only. Braid8 tiled-book, real index/aux streams; never modifies samples."""
from pathlib import Path
import argparse,hashlib,json,re,sys
import numpy as np
from swift_header import read_header,REV
R=range
PHASES=('32','16','8','even16','quad8','no_bc32','64bank32')
def totals(idx):
    """idx shape [waves, 8 independent load instructions, 32 lanes]."""
    n=len(idx)
    ans=[]
    for phase in PHASES:
        s=idx
        banks=64 if phase=='64bank32' else 32
        if phase=='even16': s=idx.reshape(n,8,16,2).swapaxes(2,3)
        if phase=='quad8': s=idx.reshape(n,8,8,4).swapaxes(2,3)
        L={'8':8,'quad8':8,'16':16,'even16':16}.get(phase,32)
        a=s.reshape(-1,L)
        if phase!='no_bc32':
            a=np.sort(a,axis=-1)
            keep=np.ones_like(a,dtype=bool)
            keep[:,1:]=(a[:,1:]!=a[:,:-1])
        else: keep=np.ones_like(a,dtype=bool)
        slots=(a%banks+np.arange(len(a))[:,None]*banks)[keep]
        counts=np.bincount(slots,minlength=len(a)*banks).reshape(len(a),banks)
        ans.append(counts.max(axis=1).reshape(n,-1).sum(1))
        if phase=='32': words=keep.reshape(n,-1).sum(1)
    return np.stack(ans+[words],axis=1)
def matrix(raw,t):
    b={18:98,21:110}[t]
    x=np.frombuffer(raw,dtype='u1').reshape(512,8,b)
    q=x[:,:,2:66].reshape(512,64,8).astype('i2')
    if t==21:
        q|=((x[:,:,66:74].reshape(-1,64,1)>>np.arange(8))&1).astype('i2')<<8
    return x,q
def layout(q,sub):
    """Wave-local row mapping. Sub16 group order follows k=0,32,16,48."""
    if sub:return q.reshape(256,2,4,16,8)[:,:,[0,2,1,3]].transpose(0,2,4,1,3).reshape(-1,8,32)
    return q.reshape(-1,32,8).transpose(0,2,1)
def unlayout(x,sub):
    if sub:return x.reshape(256,4,8,2,16).transpose(0,3,1,4,2)[:,:,[0,2,1,3]].reshape(512,64,8)
    return x.transpose(0,2,1).reshape(512,64,8)
def codebook(path,t):
    name='iq3xxs_grid' if t==18 else 'iq3s_grid'
    v=Path(path).read_text().split('GGML_TABLE_BEGIN(uint32_t, '+name+',')[1].split('GGML_TABLE_END()')[0]
    q=np.array([int(w,16) for w in re.findall(r'0x[0-9a-fA-F]+',v)],dtype='<u4').view('u1').reshape(-1,4)
    assert len(q)=={18:256,21:512}[t]
    return q
def score(a):
    return [int(k) for k in a.sum(0)]
def test_repack(x,q,t,mask,rho,book,sub,seed):
    """Encode in a throwaway CPU buffer; compare all words, signs, local scales, corrected dot and FP32 term."""
    n=len(book)
    b=x.copy()
    tags=unlayout(np.broadcast_to(mask[:,None,None],(1024,8,32)),sub).reshape(512,8,64)
    assert (tags==tags[:,:,:1]).all()
    tag=tags[:,:,0].astype('u1')
    d=x[:,:,:2].copy().view('<f2')
    assert np.isfinite(d).all() and not np.signbit(d).any()
    b[:,:,1]|=(tag<<7)
    idx=q.reshape(512,8,64)
    b[:,:,2:66]=np.where(tag[:,:,None],rho[idx],idx).astype('u1')
    assert np.array_equal(x[:,:,66:],b[:,:,66:])
    flags=b[:,:,1]>>7
    assert np.array_equal(flags,tag)
    b[:,:,1]&=127
    assert np.array_equal(b[:,:,:2],x[:,:,:2])
    _,qp=matrix(b.tobytes(),t)
    assert np.array_equal(np.where(tag[:,:,None],rho[qp.reshape(512,8,64)],qp.reshape(512,8,64)),idx)
    look=np.concatenate((book,book[rho]))
    decoded=look[qp+flags.astype('i2').repeat(8,axis=1)[:,:,None]*n]
    ref=book[q]
    assert np.array_equal(decoded,ref)
    def term(bytes_,data):
        aux=data[:,:,66:98].copy().view('<u4').reshape(512,64)
        if t==18:
            v=(aux[:,:,None]>>(7*np.arange(4)))&127
            signs=v|((np.array([i.bit_count()%2 for i in R(128)])[v])<<7)
            ls=(aux>>28).astype('i4')
        else:
            signs=data[:,:,74:106].reshape(512,64,4)
            ls0=data[:,:,106:110].reshape(512,32,1)
            ls=1+2*((ls0>>np.array([0,4]))&15).reshape(512,64)
        bits=(signs[:,:,:,None]>>np.arange(8))&1
        signed=bytes_.reshape(512,64,32).astype('i4')*(1-2*bits.reshape(512,64,32))
        rng=np.random.default_rng(seed)
        act=rng.integers(-127,128,size=(64,32),dtype='i4')
        sumi=(signed*act).sum(axis=2)
        half=lambda a:np.sign(a)*(np.abs(a)//2)
        out=half(sumi*ls+half(sumi)) if t==18 else sumi*ls
        scale=data[:,:,:2].copy().view('<f2').astype('<f4').reshape(512,8).repeat(8,axis=1)
        act_d=rng.uniform(0.001,0.1,64).astype('<f2').astype('<f4')
        return out,(scale*act_d*out.astype('<f4')).view('<u4')
    for left,right in zip(term(ref,x),term(decoded,b)): assert np.array_equal(left,right)
    return int(tag.sum())
def phi(t):
    # A triangular involution; bit 8 (if present) never moves.
    i=np.arange(256 if t==18 else 512,dtype='i2')
    return i^(1+2*(i>>5))
def test_one(raw,t,book,sub,old):
    x,q=matrix(raw,t)
    a=layout(q,sub)
    assert np.array_equal(unlayout(a,sub),q)
    rho=phi(t);n=len(book)
    assert np.array_equal(rho[rho],np.arange(n)) and np.all((rho>>8)==(np.arange(n)>>8))
    s=totals(a)
    z=totals(rho[a])
    use=(z[:,0]<s[:,0]) & (z<=s).all(axis=1)
    loose=z[:,0]<s[:,0]
    b=np.where(use[:,None],z,s)
    assert (b<=s).all() and np.array_equal(b[:,-1],s[:,-1])
    tag=test_repack(x,q,t,use,rho,book,sub,t)
    assert tag==4*int(use.sum())
    # All row-order changes are logical; no weights or activations are written.
    out=dict(waves=len(s),base=score(s),global_rho=score(z),guarded=score(b),use=int(use.sum()),
             loose_use=int(loose.sum()), loose=score(np.where(loose[:,None],z,s)),
             loose_regressions=np.count_nonzero((z>s)&loose[:,None],axis=0).tolist(),tagged_blocks=tag)
    if old and t==18:
        # Fixed 1/8 systematic sample. Original algorithm's masks, extended evaluations.
        import braid8 as orig
        sample=np.arange(3,len(s),8)
        v=[orig.guarded(orig.views(w.T.tolist())) for w in a[sample]]
        bits=(np.array(v,dtype='u4')[:,None]>>np.arange(32))&1
        idx=np.where(bits[:,None,:],n+rho[a[sample]],a[sample])
        g=totals(idx)
        assert (g[:,:3]<=s[sample,:3]).all() and np.array_equal(g[:,-1],s[sample,-1])
        out['old_sample']=dict(n=len(sample),base=score(s[sample]),old_G=score(g),guarded=score(b[sample]),
                               old_G_regressions=np.count_nonzero(g>s[sample],axis=0).tolist())
    return out

def row_pair(qs):
    """Non-destructive matching control, fixed bipartition of each 32-row tile."""
    from scipy.optimize import linear_sum_assignment
    base=[];res=[];fav=[];n=0
    for off in R(0,512,32):
        z=np.stack([q[off:off+32] for q in qs]).reshape(2,16,2,4,16,8)
        # Cost of all 16x16 possible pairs, both matrices, four k positions, eight loads.
        even=np.broadcast_to(z[:,:,0][:,:,None],(2,16,16,4,16,8))
        odd=np.broadcast_to(z[:,:,1][:,None],(2,16,16,4,16,8))
        a=np.concatenate((even,odd),axis=4).swapaxes(-1,-2)
        s=totals(a.reshape(-1,8,32)).reshape(2,16,16,4,-1).sum(axis=(0,3))
        ident=s[np.arange(16),np.arange(16)].sum(0)
        r,c=linear_sum_assignment(s[:,:,0]*100000+s[:,:,-1])
        opt=s[r,c].sum(0)
        assert np.array_equal(opt[1:3],ident[1:3]) and opt[0]<=ident[0]
        base.append(ident);fav.append(opt)
        if np.all(opt<=ident) and opt[0]<ident[0]: res.append(opt);n+=1
        else: res.append(ident)
    return dict(base=score(np.array(base)),unconstrained=score(np.array(fav)),guarded=score(np.array(res)),wins=n)
def main():
    if not __debug__: raise ValueError('Use Python without -O')
    p=argparse.ArgumentParser()
    p.add_argument('sample_dir',type=Path)
    p.add_argument('header',type=Path,help='repo ggml-common.h')
    p.add_argument('--old',type=Path,help='directory containing old braid8.py')
    opt=p.parse_args()
    if opt.old: sys.path.insert(0,str(opt.old.resolve()))
    d=read_header(opt.sample_dir/'metadata')
    out=dict(phases=list(PHASES)+['distinct32'],mode='CPU reference, not speed',revision=REV,grid={},samples={},totals={})
    for t in [18,21]:
        book=codebook(opt.header,t)
        out['grid'][t]=hashlib.sha256(book.tobytes()).hexdigest()
        rows=[]
        for l,e in ([(13,0),(34,79),(37,213)] if t==18 else [(7,0),(27,79),(39,213)]):
            m={};qs=[]
            for kind in ['gate','up']:
                ty,shape,start=d[l][kind]
                assert ty==t and shape==[2048,512,256]
                length=(98 if t==18 else 110)*4096
                raw=(opt.sample_dir/f'{l}-{e}-{kind}').read_bytes()
                assert len(raw)==length
                start+=length*e
                qs.append(matrix(raw,t)[1])
                r=dict(bytes=[start,start+len(raw)-1],sha256=hashlib.sha256(raw).hexdigest())
                for sub in [False,True]:
                    r['sub16' if sub else 'full']=test_one(raw,t,book,sub,opt.old)
                m[kind]=r;rows.append(r)
            m['row_match']=row_pair(qs)
            out['samples'][f'{t}/{l}/{e}']=m
        total={}
        for mode in ['sub16','full']:
            group=[r[mode] for r in rows]
            total[mode]={k:np.sum([x[k] for x in group],axis=0).tolist() for k in group[0] if k!='old_sample'}
            if t==18 and opt.old: total[mode]['old_sample']={k:np.sum([x['old_sample'][k] for x in group],axis=0).tolist() for k in group[0]['old_sample']}
        gm=[v['row_match'] for k,v in out['samples'].items() if k.startswith(str(t)+'/')]
        total['row_match']={k:np.sum([x[k] for x in gm],axis=0).tolist() for k in gm[0]}
        out['totals'][t]=total
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
