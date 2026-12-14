"""Optional check only. Input: trusted raw full canonical Q6 head + int32 ID list + runtime canonical Q4 rows.
Never use a packed buffer as the canonical input; offsets are specified in bytes."""
import argparse,json,hashlib,io,struct,random
from collections import Counter
from pathlib import Path
from palette import pack6,dataset,check,widths,siz,audit,np
from exposure import F,J,V,W,LUT
def dictionary():
    return [(w,np.asarray(b,dtype=np.int16)) for w,b in json.loads(Path(__file__).with_name('palette.json').read_text())['prototypes'][:32]]
def validate(head,offset,ids,observed,n=J,v=V):
    check(offset>=0 and len(ids)==4*n,'byte offset/count')
    ix=struct.unpack('<'+str(n)+'i',ids)
    check(len(set(ix))==n and min(ix)>=0 and max(ix)<v,'duplicate/range')
    pal=dictionary()
    sizes=Counter();q6hash=hashlib.sha256();q4hash=hashlib.sha256()
    dots=0
    for beg in range(0,n,64):
        xids=ix[beg:beg+64]
        chunks=[]
        for j in xids:
            head.seek(offset+j*1680)
            row=head.read(1680)
            check(len(row)==1680,'short Q6')
            chunks.append(row)
        data=b''.join(chunks)
        src,q,q4,sc=dataset(data)
        check(observed.read(len(q4))==q4,'unmatched Q4 bytes at block '+str(beg))
        q6hash.update(data); q4hash.update(q4)
        ws,pos=widths(src,q,pal)
        zz=siz(ws,5)
        dots+=audit(data,src,q,q4,sc,pal,5,ws,pos,zz)['sdot4_checks']
        sizes.update(zz.tolist())
    check(not observed.read(1),'trailing Q4')
    fixed=F+LUT
    gross=sum((1680-z)*k for z,k in sizes.items())-fixed
    return dict(rows=n,ids_sha256=hashlib.sha256(ids).hexdigest(),ordered_Q6_sha256=q6hash.hexdigest(),
                observed_Q4_sha256=q4hash.hexdigest(),P5_sizes_B=dict(sizes),P5_dot4=dots,
                all_shared_gross_after_directory_B=gross,
                all_shared_left_after_state_B=gross-W,all_shared_added_verify_B=1024*n-gross,
                decision="not evaluated: allocator and GPU exposure evidence required")
def smoke():
    r=random.Random(1101)
    src=b''.join(pack6([r.randrange(-32,32) for i in range(256)],bytes([80,110]*8)+struct.pack('<e',1/2048)) for j in range(24))
    q4=dataset(src[3360:]+src[:1680])[2]
    tests=0
    for a,b,bad in [(2,0,False),(1,0,True),(2,2,True),(3,0,True)]:
        try:
            result=validate(io.BytesIO(src),0,struct.pack('<2i',a,b),io.BytesIO(q4),2,3)
        except ValueError:
            if not bad:raise
            tests+=1
        else:
            assert not bad and result['P5_dot4']==3072
    return dict(synthetic_match=1,negative_tests=tests)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--q6',help='trusted canonical 2048 x 248320 Q6_K head')
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--ids',help='95324 little endian int32 IDs, in runtime order')
    p.add_argument('--q4',help='95324 canonical observed Q4_0 draft rows in above ID order')
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if a.smoke:r=smoke()
    else:
        if not (a.q6 and a.ids and a.q4):p.error('--q6 --ids --q4 required')
        with open(a.q6,'rb') as head,open(a.q4,'rb') as observed:
            r=validate(head,a.offset,Path(a.ids).read_bytes(),observed)
    print(json.dumps(r,indent=2,sort_keys=True))
