#!/usr/bin/env python3
"""Cross-phase Braid8 with a pre-encoded index, original linked components, robust order search."""
from pathlib import Path
import sys,hashlib,argparse,json
import numpy as np
import braid_phase as b
from swift_header import read_header
def route(raw,t,book,sub,rng):
    _,q=b.matrix(raw,t)
    # One random wave from each contiguous stratum of eight; no shift/row parity lock.
    pick=np.arange(0,1024,8)+rng.integers(0,8,size=128)
    a=b.layout(q,sub)[pick]
    n=len(book);rho=b.phi(t)
    s=b.totals(a)
    masks=[];scores=[]
    orders=[np.arange(32),np.arange(32).reshape(8,4).T.flatten(),np.arange(31,-1,-1)]
    for order in orders:
        sel=[]
        for w in a.transpose(0,2,1):
            v=[(w[l].tolist(),(n+rho[w[l]]).tolist()) for l in order]
            sel.append(g.guarded(v))
        bits=(np.asarray(sel,dtype='u4')[:,None]>>np.arange(32))&1
        bits=bits[:,np.argsort(order)]
        x=np.where(bits[:,None,:],n+rho[a],a)
        val=b.totals(x)
        assert np.array_equal(val[:,-1],s[:,-1])
        masks.append(bits);scores.append(val)
    ok=np.stack([(v<=s).all(1)&(v[:,0]<s[:,0]) for v in scores])
    # Candidate 0 (identity) always exists; minimize P32 then selection popcount.
    cost=np.stack([v[:,0]*100+z.sum(1) for v,z in zip(scores,masks)])
    best=np.argmin(np.vstack((s[:,0]*100,np.where(ok,cost,10**8))),axis=0)
    select=np.stack([np.zeros_like(masks[0])]+masks)[best,np.arange(len(s))]
    guarded=np.stack([s]+scores)[best,np.arange(len(s))]
    assert np.all(guarded<=s)
    # Encode one selector word per wave and rewrite only the selected index low bytes.
    packed=np.packbits(select.astype('u1'),axis=1,bitorder='little')
    bits=np.unpackbits(packed,axis=1,bitorder='little')
    full=np.zeros((1024,8,32),dtype='u1')
    full[pick]=bits[:,None,:]
    tag=b.unlayout(full,sub)
    shifted=np.where(tag,rho[q],q)
    x,_=b.matrix(raw,t)
    private=x.copy()
    private[:,:,2:66]=shifted.reshape(512,8,64).astype('u1')
    _,encoded=b.matrix(private.tobytes(),t)
    assert np.array_equal(private[:,:,:2],x[:,:,:2]) and np.array_equal(private[:,:,66:],x[:,:,66:])
    assert np.array_equal(encoded,shifted)
    lut=np.concatenate((book,book[rho]))
    assert np.array_equal(lut[encoded+n*tag.astype('i2')],book[q])
    assert np.array_equal(b.totals(b.layout(encoded+n*tag.astype('i2'),sub)[pick]),guarded)
    ret=dict(n=len(s),base=b.score(s),G=b.score(scores[0]),
             G_regress=np.count_nonzero(scores[0]>s,axis=0).tolist(),
             G_filter_only=b.score(np.where(ok[0,:,None],scores[0],s)),
             consensus=b.score(guarded),orders=np.bincount(best,minlength=4).tolist(),
             changed_lanes=int(select.sum()),word_checks=int(a.size))
    return ret

def main():
    global g
    if not __debug__:raise ValueError('Use Python without -O')
    ap=argparse.ArgumentParser()
    ap.add_argument('sample_dir',type=Path);ap.add_argument('header',type=Path)
    ap.add_argument('old',type=Path,help='directory with original braid8.py')
    p=ap.parse_args();sys.path.insert(0,str(p.old.resolve()))
    import braid8 as g
    rng=np.random.default_rng(131103)
    manifest=json.loads((Path(__file__).parent/'braid_result.json').read_text())
    data={'phases':manifest['phases'],'rows':{},'totals':{}}
    for t in [18,21]:
        book=b.codebook(p.header,t)
        assert hashlib.sha256(book.tobytes()).hexdigest()==manifest['grid'][str(t)]
        for key,v in manifest['samples'].items():
            tt,l,e=map(int,key.split('/'))
            if tt!=t:continue
            for k in ['gate','up']:
                raw=(p.sample_dir/f'{l}-{e}-{k}').read_bytes()
                assert hashlib.sha256(raw).hexdigest()==v[k]['sha256']
                data['rows'][key+'/'+k]={mode:route(raw,t,book,mode=='sub16',rng) for mode in ['sub16','full']}
        rows=[v for k,v in data['rows'].items() if k.startswith(str(t)+'/')]
        data['totals'][t]={m:{k:np.sum([s[m][k] for s in rows],axis=0).tolist() for k in rows[0][m]} for m in ['sub16','full']}
    print(json.dumps(data,indent=2))
if __name__=='__main__':main()
