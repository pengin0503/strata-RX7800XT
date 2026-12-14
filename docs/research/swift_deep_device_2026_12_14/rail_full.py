#!/usr/bin/env python3
"""One full public Swift HC up matrix, real weights plus synthetic finite inputs, not GPU arithmetic."""
import ctypes as C,hashlib,json,sys
import numpy as np
from pathlib import Path
R=range
N=2048
def hasharr(x):return hashlib.sha256(x.tobytes()).hexdigest()
def read(path):
    data=Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest()!='cf6527f52203c5fad3a6f2067a9cebb1289e0da7919411ea815ebafe0d1fc850':
        raise ValueError('Expected pinned Swift HC sample')
    b=np.frombuffer(data[2295808:],dtype='u1').reshape(8192,8,34)
    w=b[:,:,:2].copy().view('<f2').astype('<f4')*b[:,:,2:].view('i1')
    z=w.reshape(8192,256).view('<u4')
    return ((z+32767+((z>>16)&1))&0xffff0000).view('<f4')
def main():
    if not __debug__:raise ValueError('Use Python without -O')
    w=read(sys.argv[1]);assert np.isfinite(w).all()
    rng=np.random.default_rng(314159)
    lo=rng.normal(size=(3,256)).astype('<f4')
    res=rng.normal(size=(3,4,2048)).astype('<f4')
    norm=rng.uniform(.1,1.1,size=(4,2048)).astype('<f4')
    rs=rng.uniform(.1,1.1,size=(3,4,1)).astype('<f4')
    fma=C.CDLL('libm.so.6').fmaf
    fma.restype=C.c_float;fma.argtypes=[C.c_float]*3
    low=lo.tolist();weights=w.tolist()
    a=np.empty((3,8192,4),dtype='<f4')
    b=np.empty_like(a);b.fill(np.nan)
    for y in R(8192):
        v=weights[y]
        for k in R(3):
            x=low[k]
            for q in R(4):
                z=0.0
                for base in R(q*8,256,32):
                    for j in R(base,base+8):z=fma(v[j],x[j],z)
                a[k,y,q]=z
    for bx in R(64):
        for t in R(256):
            c,col=divmod(t>>2,32)
            q=t&3
            y=c*2048+bx*32+col
            v0=weights[y];v1=weights[y+4096]
            z=[0.]*6
            for n in R(64):
                j=8*(q+4*(n//8))+n%8
                w0,w1=v0[j],v1[j]
                # Same FMAC phases as SixRail. All six are independent.
                z[0]=fma(w0,low[0][j],z[0]);z[3]=fma(w1,low[1][j],z[3])
                z[2]=fma(w0,low[1][j],z[2]);z[5]=fma(w1,low[2][j],z[5])
                z[4]=fma(w0,low[2][j],z[4]);z[1]=fma(w1,low[0][j],z[1])
            b[:,y,q]=z[::2];b[:,y+4096,q]=z[1::2]
    assert np.isfinite(b).all() and a.tobytes()==b.tobytes()
    # CPU comparison of Q8 inputs only. R is pre-updated; exp is not HIP's __expf.
    def gate(z,bad=False):
        u=(z[:,:,0]+z[:,:,1])+(z[:,:,2]+z[:,:,3]) if not bad else (z[:,:,0]+z[:,:,2])+(z[:,:,1]+z[:,:,3])
        uv=u.reshape(3,4,2048)
        g=res*norm*rs*(np.float32(1)/(np.float32(1)+np.exp(-uv)))
        return u,g
    u,ga=gate(a);ub,gb=gate(b)
    bad,_=gate(b,True)
    changed=int((u.view('<u4')!=bad.view('<u4')).sum());assert changed>0
    ref=np.zeros((3,N),dtype='<f4')
    for c in R(4):ref+=ga[:,c]
    ref/=np.float32(4)
    new=np.empty_like(ref)
    for bx in R(64):
        for tid in R(96):
            k,dd=divmod(tid,32)
            v=np.float32(0)
            for c in R(4):v+=gb[k,c,bx*32+dd]
            new[k,bx*32+dd]=v/np.float32(4)
    assert ref.tobytes()==new.tobytes() and u.tobytes()==ub.tobytes()
    print(json.dumps(dict(cpu='libm fmaf, NumPy expf; synthetic lo and residual, not GPU',input_seed=314159,
        fma_per_layout=a.size*64,partial_match=a.size,reduced_match=u.size,mixed_match=ref.size,
        changed_by_wrong_reduction_order=changed,weights_bf16_fp32_sha=hasharr(w),
        partial_sha=hasharr(a),reduced_sha=hasharr(u),mixed_sha=hasharr(ref)),indent=2))
if __name__=='__main__':main()
