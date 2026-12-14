#!/usr/bin/env python3
"""Offline extraction from a user-supplied first Swift shard; no network and no weight redistribution."""
import argparse,hashlib,json
from pathlib import Path
from swift_header import HASH,SIZE
def ranges():
    yield 'metadata',0,SIZE,HASH
    yield 'hc0.bin',1727083232,4524032,'cf6527f52203c5fad3a6f2067a9cebb1289e0da7919411ea815ebafe0d1fc850'
    m=json.loads(Path(__file__).with_name('braid_result.json').read_text())
    for key,v in m['samples'].items():
        t,l,e=map(int,key.split('/'))
        for name in ['gate','up']:
            lo,hi=v[name]['bytes']
            yield f'{l}-{e}-{name}',lo,hi-lo+1,v[name]['sha256']
def verify(data,name,size,digest):
    if len(data)!=size or hashlib.sha256(data).hexdigest()!=digest:raise ValueError('revision or bytes differ: '+name)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--shard',type=Path,help='local .gguf first shard')
    ap.add_argument('--dir',type=Path,help='create a new sample directory, or verify a local directory when --shard omitted')
    ap.add_argument('--hc',type=Path,help='override hc0.bin in verify mode only')
    opt=ap.parse_args()
    planned=list(ranges())
    if opt.shard and not opt.dir:ap.error('Need --dir NEW_DIRECTORY')
    if opt.shard:
        with opt.shard.open('rb') as src:
            # Verify all requested ranges before producing any files.
            for name,off,size,digest in planned:
                src.seek(off);verify(src.read(size),name,size,digest)
            opt.dir.mkdir(exist_ok=False)
            for name,off,size,digest in planned:
                src.seek(off);data=src.read(size);verify(data,name,size,digest)
                with (opt.dir/name).open('xb') as out: out.write(data)
    for name,off,size,digest in planned:
        if opt.dir:
            path=opt.hc if name=='hc0.bin' and opt.hc else opt.dir/name
            with path.open('rb') as f:verify(f.read(size+1),name,size,digest)
        print(name,off,off+size-1,digest)
    print('count',len(planned),'bytes',sum(r[2] for r in planned))
if __name__=='__main__':main()
