"""Read only the pinned first-shard GGUF metadata (not tensor data)."""
import argparse
from collections import defaultdict
import hashlib
import json
import pathlib
import struct
import re
REV='6e756eda6afacf513878395e435ba72364288f1d'
SIZE=11006688
HASH='d2c4988b56c1358e503a79285542a9aec42cccf75aac7ea907590e14b0bf7d61'
def read_header(path):
    with open(path,'rb') as f: data=f.read(SIZE)
    if hashlib.sha256(data).hexdigest()!=HASH: raise ValueError('wrong Swift revision or incomplete metadata')
    nt,nkv=struct.unpack_from('<QQ',data,8)
    pos=24
    def take(fmt):
        nonlocal pos
        v=struct.unpack_from('<'+fmt,data,pos)[0]
        pos+=struct.calcsize('<'+fmt)
        return v
    def read(t):
        if t==8: return take(str(take('Q'))+'s')
        if t==9:
            base=take('I')
            for _ in range(take('Q')): read(base)
            return
        return take('BbHhIif?  Qqd'[t])
    for _ in range(nkv): read(8);read(take('I'))
    out=defaultdict(dict)
    for _ in range(nt):
        name=read(8).decode()
        shape=[take('Q') for _ in range(take('I'))]
        t=take('I');off=take('Q')+SIZE
        m=re.fullmatch(r'blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight',name)
        if m:
            l,mat=m.groups();out[int(l)][mat]=(t,shape,off)
    assert (pos+31)//32*32==SIZE
    return out

def stats(path):
    tensors=read_header(path)
    assert set(range(40))<=tensors.keys()
    tr=defaultdict(list)
    for l in range(40):
        for k in ['gate','up']: assert tensors[l][k][1]==[2048,512,256]
        assert tensors[l]['down'][1]==[512,2048,256]
        key='/'.join(str(tensors[l][k][0]) for k in ['gate','up','down'])
        tr[key].append(l)
    return dict(revision=REV,first_shard_header_sha256=HASH,gate_up_down_type_to_layers=dict(tr), IQ3_XXS_gu_ranges={l:[v[k][2] for k in ('gate','up')] for l,v in tensors.items() if l<40 and v['gate'][0]==v['up'][0]==18})
if __name__=='__main__':
    print(json.dumps(stats(__import__('sys').argv[1]),indent=2))
