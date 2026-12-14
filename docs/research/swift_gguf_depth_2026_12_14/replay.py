"""OddRail-55: offline CPU reference for Swift type 21. No network or writes."""
import argparse, hashlib, json, re, sys
from pathlib import Path
import numpy as np

META='d2c4988b56c1358e503a79285542a9aec42cccf75aac7ea907590e14b0bf7d61'
SOURCE='0061131b615c5721fc88a78feeb22c1f8c450f1c2646a317d80796a653bf595c'
N=450560
# Layer, expert, absolute offset, SHA256; order is gate, up, down.
SAMPLES={
(7,0):[(3600550112,'5989288f5abc6d13c7bbfe35bcffc2116a29eef17b2e4503981052111c01c4d7'),
       (3719112928,'5f0a25d80e7b514303138454bdde0489143199db0bef659caf617213622669ee'),
       (3484092640,'c299ba3390b324970a636235258093b4eb88468589eb735f2fcda0edcee806b8')],
(27,79):[(10514813408,'4591baf17fb64b6404326bbd66e4d4ed0413a32915ca18e0a502e3562d5fda04'),
         (10633376224,'864237fc9aa10b38a285241982509b8b6caeb71fee28c1ab1b51e3648559dcbe'),
         (10398355936,'bac8f6b762588f31851468f350c0b6460ffed30485eea405a6cac9879f52ac84')],
(39,213):[(14900400352,'fb0a5dab327786f647488c3448b4ab63cfa9e72f1095a868c8c43e22017a07d9'),
          (15018963168,'19044dc41701cc81b1e434a95ed43e7e5a50c144408d3fbd8d95d167e24a5fad'),
          (14783942880,'ad51757643477da4d77beab20b54e57307a74a8e7a92e307c8ade0ed86c3a18e')]}
def sha(data):return hashlib.sha256(data).hexdigest()
def table(header,name,count):
    text=header.split('GGML_TABLE_BEGIN(uint32_t, '+name+', '+str(count)+')')[1].split('GGML_TABLE_END')[0]
    words=np.array([int(k,16) for k in re.findall('0x[0-9a-fA-F]{8}',text)],dtype='<u4')
    assert len(words)==count
    return words
def geometry(mode):
    w,l,k=np.indices((256,32,4),dtype=np.int32)
    if mode=='gu32': r=w//8*16+w%8+8*(k//2); i=l+32*(k%2); width=64
    if mode=='gu16': r=w*2+l//16; i=l%16+np.array([0,32,16,48])[k]; width=64
    if mode=='d16': r=w//8*64+2*(w%8)+l//16+16*k; i=l%16; width=16
    if mode=='d8': r=w//8*64+4*(w%8)+l//8+32*(k//2); i=l%8+8*(k%2); width=16
    group=r*width+i
    assert np.array_equal(np.sort(group.ravel()),np.arange(32768))
    b=group//8
    assert np.array_equal(b,np.repeat(b[:,::8],8,1))
    return group
def u32(x):return np.asarray(x,dtype='<u4')
def collect(x,n):
    return (u32(x)<<(np.arange(x.shape[-1],dtype='<u4')*n)).sum(-1,dtype='<u4')
def fields(x,n,m):return u32((u32(x)[...,None]>>(np.arange(m,dtype='<u4')*n))&((1<<n)-1))
def parse(data):
    a=np.frombuffer(data,dtype=np.uint8).reshape(-1,110)
    d=a[:,:2].copy().view('<u2').repeat(8)
    q=a[:,2:66].reshape(-1,8).astype('<u4')+(fields(a[:,66:74],1,8).reshape(-1,8)<<8)
    s=a[:,74:106].copy().view('<u4').ravel()
    sc=fields(a[:,106:],4,2).ravel()
    return d,q,s,sc
def raw(d,q,s,sc):
    y=np.empty((4096,110),dtype=np.uint8)
    assert (d.reshape(-1,8)==d.reshape(-1,8)[:,0:1]).all()
    y[:,:2]=d[::8].astype('<u2').view('u1').reshape(-1,2)
    y[:,2:66]=(q&255).reshape(-1,64)
    y[:,66:74]=collect(q>>8,1).reshape(-1,8)
    y[:,74:106]=s.astype('<u4').view('u1').reshape(-1,32)
    y[:,106:]=collect(sc.reshape(-1,4,2),4)
    return y.tobytes()
def encode(data,g,plane=True):
    d,q,s,sc=parse(data)
    qq=q[g].reshape(256,32,4,2,4)
    low=collect(qq,9).reshape(256,32,8) # low 32 bits only
    tail=collect(qq[...,3].reshape(256,32,8)>>5,4)
    planes=collect(collect(fields(s[g],1,32).reshape(256,32,4,8,4).swapaxes(-2,-1),1),8)
    if not plane:planes=s[g]
    packet=b''.join([low[:,:,:4].tobytes(),low[:,:,4:].tobytes(),planes.tobytes(),
                     tail.tobytes(),collect(sc[g],4).astype('<u2').tobytes(),d[g[:,::8]].tobytes()])
    assert len(packet)==len(data)==N
    return packet
def decode(packet,g,plane=True):
    def get(off,fmt,shape):return np.frombuffer(packet,dtype=fmt,offset=off,count=int(np.prod(shape))).reshape(shape)
    ab=get(0,'<u4',(2,256,32,4)).transpose(1,2,0,3).reshape(256,32,4,2)
    p=get(262144,'<u4',(256,32,4))
    tail=fields(get(393216,'<u4',(256,32)),4,8).reshape(256,32,4,2)
    sc=fields(get(425984,'<u2',(256,32)),4,4)
    d=get(442368,'<u2',(256,4,4)).repeat(8,1)
    q=fields(ab,9,4); q[...,3]|=tail<<5
    q=q.reshape(256,32,4,8)
    # Also reconstruct the original sign word for inverse serialization.
    s=collect(fields(p,1,32).reshape(256,32,4,4,8).swapaxes(-2,-1).reshape(256,32,4,32),1)
    if not plane:s=p.copy()
    def undo(v):
        dst=np.empty((32768,)+v.shape[3:],dtype=v.dtype);dst[g]=v;return dst
    return tuple(undo(v) for v in (d,q,s,sc,p))
def signed(q,s,grid):
    positive=grid[q].copy().view('u1').reshape(-1,32).astype('i4')
    return positive*(1-2*fields(s,1,32).astype('i4'))
def xor21(q,p,grid):
    z=(p[:,None]>>np.arange(8,dtype='<u4'))&0x01010101
    return (grid[q]^(z*254)).view('i1').reshape(-1,32).astype('i4')
def fp_terms(w,d,sc,width,rng):
    x=rng.integers(-127,128,(3,width,32),dtype='i4')
    x[0,0,::2]=-128; x[0,0,1::2]=127
    x[1,0]=0
    dx=rng.uniform(.0001,.1,(3,width)).astype('<f2').astype('<f4')
    dot=(w.reshape(-1,1,width,32)*x).sum(-1,dtype='i4')*(sc.astype('i4').reshape(-1,1,width)*2+1)
    f=np.float32(0)+(d.view('<f2').astype('<f4').reshape(-1,1,width)*dx)*dot.astype('<f4')
    assert np.isfinite(f).all()
    return dot,f
def tree(x):
    while x.shape[-1]>1:
        h=x.shape[-1]//2
        x=x[...,:h]+x[...,h:]
    return x.view('<u4')
def matrix(data,mode,grid):
    g=geometry(mode)
    blob=encode(data,g)
    d,q,s,sc,p=decode(blob,g)
    assert raw(d,q,s,sc)==data
    pair=encode(data,g,False)
    dp,qp,sp,scp,_=decode(pair,g,False)
    assert raw(dp,qp,sp,scp)==data
    lut=collect(fields(np.arange(16,dtype='<u4'),1,4),8)*254
    table=lut[fields(np.arange(256,dtype='<u4'),4,2)]
    negative=table[fields(sp,8,4)].reshape(-1,8)
    assert np.array_equal(negative,lut[fields(sp,4,8)])
    paired=(grid[qp]^negative).view('i1').reshape(-1,32).astype('i4')
    d0,q0,s0,sc0=parse(data)
    wrong=int(np.count_nonzero(xor21(q,s,grid)!=signed(q0,s0,grid)))
    ref=signed(q0,s0,grid)
    new=xor21(q,p,grid)
    assert np.array_equal(ref,new) and np.array_equal(ref,paired) and wrong>0
    width=64 if mode.startswith('gu') else 16
    ir,fr=fp_terms(ref,d0,sc0,width,np.random.default_rng(65127))
    ix,fx=fp_terms(new,d,sc,width,np.random.default_rng(65127))
    assert np.array_equal(ir,ix) and np.array_equal(fr.view('<u4'),fx.view('<u4'))
    # Accumulate through the physical mapping rather than reusing the reference layout.
    a=fx.transpose(0,2,1).copy().reshape(32768,3)[g]
    if mode=='gu32':
        b=a.reshape(256,32,2,2,3).sum(3,dtype='f4').transpose(0,2,3,1)
        v=tree(b).reshape(32,8,2,3).transpose(0,2,1,3).reshape(-1,3,1)
    if mode=='gu16':
        b=a.reshape(256,2,16,2,2,3).sum(4,dtype='f4').sum(3,dtype='f4').transpose(0,1,3,2)
        v=tree(b).reshape(-1,3,1)
    if mode=='d16':
        b=a.reshape(32,8,2,16,4,3).transpose(0,4,1,2,5,3)
        v=tree(b).reshape(-1,3,1)
    if mode=='d8':
        b=a.reshape(32,8,4,8,2,2,3).sum(5,dtype='f4').transpose(0,4,1,2,5,3)
        v=tree(b).reshape(-1,3,1)
    assert np.array_equal(tree(fr),v)
    order=int(np.count_nonzero(tree(fr)!=tree(fr[...,np.arange(width)^3][:,:,np.arange(width).reshape(2,-1).T.ravel()])))
    assert order
    return dict(pair_sha256=sha(pair),plane_sha256=sha(blob),wrong_plane_bytes=wrong,wrong_tree_outputs=order,ref_word_count=len(fr)*width*8,
                dot_count=int(ir.size),output_count=int(v.size),output_hash=sha(v.tobytes()))
def segments(mode,gran,phase):
    # Each distinct VMEM weight instruction is accounted separately, not a cache model.
    g=geometry(mode)
    base=phase+110*(g//8)
    def touches(first,size):
        a=np.concatenate((first//gran,(first+size-1)//gran),1)
        return int((np.diff(np.sort(a,axis=1),axis=1)!=0).sum()+len(a))
    raw=sum(touches(base[:,:,j]+offset[:,:,j],n) for j in range(4)
            for offset,n in [(2+8*(g%8),8),(66+g%8,1),(74+4*(g%8),4),(106+(g%8)//2,1),(g*0,2)])
    w=np.arange(8192).reshape(256,32)
    rail=sum(touches(phase+s+w//share*n,n) for s,n,share in
             [(0,16,1),(131072,16,1),(262144,16,1),(393216,4,1),(425984,2,1),(442368,8,8)])
    return [raw,rail]
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    group=ap.add_mutually_exclusive_group()
    group.add_argument('--shard',type=Path,help='original first GGUF shard')
    group.add_argument('--samples',type=Path,help='directory of pre-extracted ranges')
    a=ap.parse_args()
    header=(a.root/'engine/third_party/strata-llama/ggml/src/ggml-common.h').read_bytes()
    assert sha(header)==SOURCE
    grid=table(header.decode(),'iq3s_grid',512)
    assert (grid.view('u1')%2==1).all()
    signs=np.arange(16,dtype='u4')
    p=collect(fields(signs,1,4),8)*255
    match={}
    for key,book in [('iq3_s',grid),('iq3_xxs',table(header.decode(),'iq3xxs_grid',256))]:
        x=book[:,None]^(p[None,:]&0xfefefefe)
        expected=book.view('u1').reshape(-1,1,4).astype('i4')*(1-2*fields(signs,1,4).astype('i4'))
        match[key]=int(np.count_nonzero(x.copy().view('i1').reshape(-1,16,4)!=expected))
    assert match['iq3_s']==0 and match['iq3_xxs']>0
    obj=dict(xor_bad_bytes=match,results={},segments={m:{f'{n}/{offset}':segments(m,n,offset) for n in [32,64,128] for offset in [0,16,32,48]} for m in ['gu16','gu32','d8','d16']})
    if a.shard or a.samples:
        def read(name,offset,length,digest):
            p=a.shard or a.samples/name
            with p.open('rb') as f:
                if a.shard:f.seek(offset)
                data=f.read(length)
            if len(data)!=length or sha(data)!=digest:raise ValueError(name)
            return data
        read('metadata',0,11006688,META)
        for (l,e),items in SAMPLES.items():
            for role,(off,digest) in zip(('gate','up','down'),items):
                name=f'{l}-{e}-{role}'
                data=read(name,off,N,digest)
                obj['results'][name]={m:matrix(data,m,grid) for m in (['d16','d8'] if role=='down' else ['gu32','gu16'])}
    else:
        a=np.random.default_rng(20142).integers(0,256,(4096,110),dtype='u1')
        a[:,1]=(a[:,1]&0x7f)%0x38
        obj['results']['synthetic']={m:matrix(a.tobytes(),m,grid) for m in ['d16','d8','gu32','gu16']}
    for key in ['wrong_plane_bytes','wrong_tree_outputs','ref_word_count','dot_count','output_count']:
        obj[key]=sum(v[key] for r in obj['results'].values() for v in r.values())
    print(json.dumps(obj,indent=2,sort_keys=True))
if __name__=='__main__':
    if not __debug__ or sys.byteorder!='little':raise RuntimeError('use assertions and little endian')
    main()
