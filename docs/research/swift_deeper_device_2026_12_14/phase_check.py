#!/usr/bin/env python3
"""CPU checks of changed HC producer and post-op schedules, not a GPU numerical emulator."""
import ctypes as C,hashlib,json
import numpy as np
F=np.float32
lib=C.CDLL('libm.so.6');fma=lib.fmaf;exp=lib.expf;roundf=lib.roundf
for fn,n in [(fma,3),(exp,1),(roundf,1)]:
    fn.argtypes=[C.c_float]*n;fn.restype=C.c_float
def beta(x):
    return F(2)*(F(1)/(F(1)+F(exp(-x/F(4)))))
def silu(s):
    x=s/F(4)
    return x/(F(1)+F(exp(-x)))
def produce(part,rs):
    def reduce(k,j):
        x=F(0)
        for c in range(4):
            x=F(fma(rs[k,c],part[k,2*c,j]+part[k,2*c+1,j],x))
        return x
    ref=np.empty((3,260),'f4')
    for ix in range(780):
        k,j=divmod(ix,260);x=reduce(k,j)
        ref[k,j]=silu(x) if j<256 else x
    test=np.empty_like(ref)
    for t in range(256):
        folded=[reduce(k,t) for k in range(3)]
        if t<12:
            k,j=divmod(t,4);test[k,256+j]=reduce(k,256+j)
        for k in range(3):test[k,t]=silu(folded[k])
    assert ref.tobytes()==test.tobytes()
    return test

def q81(a):
    y=a.reshape(-1,32)
    s=y.copy();z=np.abs(y)
    for j in (16,8,4,2,1):
        ix=np.arange(32)^j
        s=s+s[:,ix];z=np.maximum(z,z[:,ix])
    d=np.minimum(z[:,0]/F(127),F(65504))
    x=np.divide(y,d[:,None],out=np.zeros_like(y),where=(d[:,None]>0))
    codes=np.clip(np.copysign(np.floor(np.abs(x.astype('f8'))+.5),x),-127,127).astype('i1')
    assert np.all(d>=0)
    assert all(roundf(v)==np.copysign(np.floor(abs(float(v))+.5),v) for v in x.reshape(-1)[::31])
    ds=np.stack((d,np.clip(s[:,0],-65504,65504)),axis=1).astype('<f2')
    return np.concatenate((ds.view('u1'),codes.view('u1')),axis=1)
def main():
    if not __debug__:raise ValueError('Do not use -O')
    rng=np.random.default_rng(110103)
    def field(shape):return rng.normal(size=shape).astype('f4')
    part=field((3,8,260));rs=np.abs(field((3,4)));inj=field((3,4))
    R=field((3,4,2048));bo=field((3,2048));wn=field((4,2048))
    # Hold the same already-reduced output logits for all schedules.
    a=field((3,4,2048));score=F(1)/(F(1)+np.array([exp(-x) for x in a.reshape(-1)],'f4').reshape(a.shape))
    p=produce(part,rs);bad=total_beta=total_shared=0
    for mask in range(8):
        ref=R.copy();new=R.copy();broken=R.copy()
        for k in range(3):
            if (mask>>k)&1:
                for c in range(4):
                    for d in range(2048):
                        ref[k,c,d]=fma(bo[k,d],beta(inj[k,c]),ref[k,c,d])
                        total_beta+=1
        for bx in range(64):
            table=np.full((3,4),np.nan,'f4')
            for t in range(32,44):
                k,c=divmod(t-32,4)
                if (mask>>k)&1:
                    table[k,c]=beta(inj[k,c]);total_shared+=1
                else:table[k,c]=F(0)
            assert np.isfinite(table).all()
            for t in range(0,256,4):
                d=32*bx+((t>>2)&31)
                for c in (t>>7,2+(t>>7)):
                    for k in range(3):
                        if (mask>>k)&1:
                            new[k,c,d]=fma(bo[k,d],table[k,c],new[k,c,d])
                            broken[k,c,d]=fma(bo[k,d],table[k,c^1],broken[k,c,d])
        assert ref.tobytes()==new.tobytes()
        bad+=int(np.sum(ref.view('u4')!=broken.view('u4')))
        def mix(v):
            g=v*wn*rs[:,:,None]*score
            out=np.zeros((3,2048),'f4')
            for c in range(4):out+=g[:,c]
            return out/F(4)
        old=mix(ref);paired=mix(new)
        assert old.tobytes()==paired.tobytes()
        # Compare a global former-tail view with each 3-wave CTA's 32-column result.
        old_q=q81(old)
        packed=np.stack([q81(paired[:,32*b:32*b+32]) for b in range(64)],axis=1)
        assert old_q.tobytes()==packed.tobytes()
    assert bad and total_beta==32*total_shared
    print(json.dumps(dict(mode='finite CPU data, independent synthetic inputs before and after dot',seed=110103,
        lo_checked=p[:,:256].size,inject_checked=12,apply_masks=8,alias_R_out_checked=8*R.size,
        reference_beta_calls=total_beta,shared_beta_calls=total_shared,wrong_channel_mismatches=bad,
        mixed_checked=8*old.size,q81_blocks=8*len(old_q),q81_bytes=8*old_q.nbytes),indent=2))
if __name__=='__main__':main()
