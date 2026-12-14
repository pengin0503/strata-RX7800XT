#!/usr/bin/env python3
"""Cutline offline fixture extraction, address/rollback checks and CSV aggregation. No network."""
import argparse, csv, hashlib, json, random
from pathlib import Path
N=2622464
OFFSETS=[2547278816,3844618464,5081402848,6397944544,7818229728,9279343840,10723287520,12158711520,13564251104,15048499424]
DIGESTS=[
    '29308cb37bf1ff39b936f22f104aa9a94b8e5967bf6ccdf7b04962f46410ef6f',
    '99a2a84f3a162d86f682ddb312e8d39f56a6789b791cf8ae6dfcc43e8429265d',
    'edfa69605acf4ab2ef91469deeb6e819ea13225b8c00125d71b770943999da29',
    'b064f7736bc45600d9fa8f3b7a87cbc2e38f4db4b88ac968a0259ebb0cb0c9cf',
    '3ff0c93d5a88851f85a86de45c769bc84ddac1b0bb9ac33af4df51e075ff23a1',
    '73bdf61b067963e619eebc9cd0b37d096c37d975e4f3f7ac4c6241506525cf9f',
    '86c33bf55f68658aa4d8ac5e3f4a2ae58096367fc8e45a1aacdeb5b0be813be3',
    '1690a2d92ac9f158abac6126fdd56689b9412a016aa55ca58f07fb05a05f06a5',
    '262278251f5cf8e243c4ede8a977284ddb33c61814b6a021111a1640f15e0a1f',
    '755c3581f8cd99970e3614db123e48123bcdfc6d31e7ad67d5ee102dd9c6441f',
]
def ranges(d,shard):
    if shard:
        with shard.open("rb") as src:
            assert hashlib.sha256(src.read(11006688)).hexdigest()=="d2c4988b56c1358e503a79285542a9aec42cccf75aac7ea907590e14b0bf7d61"
            blobs=[]
            for off,h in zip(OFFSETS,DIGESTS):
                src.seek(off); v=src.read(N)
                assert len(v)==N and hashlib.sha256(v).hexdigest()==h
                blobs.append(v)
        d.mkdir(exist_ok=False)
        for i,v in enumerate(blobs): (d/f"bl{4*i+3}").write_bytes(v)
    for i,h in enumerate(DIGESTS):
        b=(d/f"bl{4*i+3}").read_bytes()
        assert len(b)==N and hashlib.sha256(b).hexdigest()==h
    print("Verified 10 Swift indexer ranges,",10*N,"bytes")
def packets():
    rnd=random.Random(8713)
    right=bad=0
    def s8(x):return (x&127)-(x&128)
    for pair in range(256):
        assert s8(pair<<4)==(((pair&15)^8)-8)*16
        assert s8(pair&240)==(((pair>>4)^8)-8)*16
    for _ in range(8):
        def rand(lo,hi):return [rnd.randint(lo,hi) for i in range(128)]
        qa=[rand(-126,126) for r in range(12)]; qr=[rand(-128,127) for r in range(12)]
        kb=[rand(-126,126) for r in range(16)]; kr=[rand(-8,7) for r in range(16)]
        def row(z,h):return z+2*h if z<2 else 8+2*h
        def dots(a,b):return sum(x*y for x,y in zip(a,b))
        # Physical layouts: j repeats in lanes j+16. Adjacent 16D chunks share each nibble pair.
        A=[[0]*128 for _ in range(16)]; R=[[0]*128 for _ in range(16)]
        for z in range(3):
            for h in range(4):A[row(z,h)],R[row(z,h)]=qa[4*z+h],qr[4*z+h]
        pack=[(kr[j][32*pair+d]&15)|((kr[j][32*pair+16+d]&15)<<4) for pair in range(4) for j in range(16) for d in range(16)]
        for j in range(16):
            decoded=[]; corrupt=[]
            for c in range(8):
                for d in range(16):
                    y=pack[((c//2)*16+j)*16+d]
                    decoded.append(s8(y&240 if c%2 else y<<4))
                    corrupt.append(s8(y<<4 if c%2 else y&240))
            assert decoded==[16*x for x in kr[j]]
            for z in range(3):
                def issue(low):
                    half=int(z==1);start=4 if z==2 else 0
                    return sum(max(0,256*dots(A[r],kb[j])+dots(R[r],kb[j])+dots(A[r],low)) for r in range(half+2*start,half+2*start+8,2))
                expect=sum(max(0,256*dots(qa[h],kb[j])+dots(qr[h],kb[j])+16*dots(qa[h],kr[j])) for h in range(4*z,4*z+4))
                assert expect==issue(decoded);bad+=expect!=issue(corrupt);right+=1
    assert bad>0
    return dict(pair_bytes=256,scores=right,swapped_nibbles_detected=bad)
def lifecycle():
    # Model of published complete 64-cell tiles; future/rolled back data kept out by epoch and committed frontier.
    checks=stale=0
    for base in range(128,192):
        for accepted in range(4):
            for rollback in [0,1,3,64,65]:
                epoch=1
                real=list(range(base));pub={(epoch,b):tuple(real[64*b:64*b+64]) for b in range(base//64)}
                future=real+[-10,-11,-12]
                canonical=future[:base+accepted]; end=len(canonical)-rollback
                # Commit only sealed tiles; a rewrite starts a fresh epoch, rebuilt on demand.
                for b in range(len(canonical)//64):pub[epoch,b]=tuple(canonical[64*b:64*b+64])
                if rollback:epoch+=1
                new=canonical[:end]+[1000+i for i in range(66)]
                for b in range(len(new)//64):
                    tile=tuple(new[64*b:64*b+64]); stale+=(1,b) in pub and pub[1,b]!=tile
                    if (epoch,b) not in pub:pub[epoch,b]=tile
                    assert pub[epoch,b]==tile;checks+=1
    assert stale
    return dict(scenarios=64*4*5,checked_tiles=checks,stale_if_no_epoch=stale)
def stats(path,match):
    with path.open() as f:rows=[r for r in csv.DictReader(f) if match(r["case"])]
    out={}
    for m in sorted(set(r["model"] for r in rows)):
        x=[r for r in rows if r["model"]==m]
        agg={k:sum(int(r[k]) for r in x) for k in list(x[0])[2:-2]}
        k=agg["full_keys"]
        # Charge a full extra sidecar even for last hot keys (conservative), exact replay on union.
        agg["key_payload_pct"]=round(100*(int(x[0]["key_B"])/512+agg["union_after_cap"]/k),4)
        agg["reread_pct"]=round(100*agg["union_after_cap"]/k,4)
        out[m]=agg
    return out
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--shard",type=Path)
    p.add_argument("--dir",type=Path)
    a=p.parse_args()
    if a.shard and not a.dir:p.error("--shard requires --dir NEWDIR")
    if a.dir:ranges(a.dir,a.shard);return
    print(json.dumps(dict(packets=packets(),lifecycle=lifecycle(),bins=stats(Path("result.csv"),lambda s:s.startswith("bin")),
                    projected=stats(Path("projected.csv"),lambda s:s.startswith("L"))),sort_keys=True,indent=2))
if __name__=="__main__":main()
