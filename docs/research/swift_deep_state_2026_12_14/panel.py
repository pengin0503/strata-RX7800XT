"""Read-only public Q6_K range sampler. Nothing is written except aggregate stdout."""
import argparse, hashlib, struct, subprocess, re, json
URL = "https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF/resolve/6e756eda6afacf513878395e435ba72364288f1d/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
V = 248320
T=1680
BASE=11006688
TOTAL=15537914080
OLD = [0,124128,V-64]
# One predeclared 64-row cluster per stratum, not a draft subset or performance sample.
EXTRA = [64*((i*V//8+V//16)//64) for i in range(8)]
LEGACY="b3e00d4acfafc19ea7420dd0954251cff9c5455da0d751d193321816eb3f849d"
def get(first):
    begin=BASE+first*T
    end=begin+64*T-1
    # cap response, verify final response status, interval, total and payload length
    raw=subprocess.run(["curl","--max-time","45","--retry","2","--proto","=https","-fsSL",
        "--max-filesize",str(T*64),"-H","Accept-Encoding: identity",
        "--range",f"{begin}-{end}","-D","-",URL+f"?download=true&pref={begin}"],
        check=True, capture_output=True).stdout
    header, data=raw[:-64*T],raw[-64*T:]
    final=header.strip().split(b"\r\n\r\n")[-1].decode("latin1").lower()
    assert final.split()[1]=="206" and f"content-range: bytes {begin}-{end}/{TOTAL}" in final.splitlines()
    assert len(data)==64*T
    return data

def load(local=None,legacy=False):
    firsts=OLD if legacy else OLD+EXTRA
    if local:
        with open(local,"rb") as f:
            chunks=[]
            for j in firsts:
                f.seek(BASE+j*T)
                chunks.append(f.read(64*T))
    else:
        chunks=[get(j) for j in firsts]
    assert hashlib.sha256(b"".join(chunks[:3])).hexdigest()==LEGACY
    assert all(len(x)==64*T for x in chunks)
    return firsts,chunks

def fp(x):
    return struct.unpack("<f",struct.pack("<f",x))[0]
def split(block):
    q=[0]*256
    for i in range(256):
        tile,rem=divmod(i,128); k,j=divmod(rem,32)
        l=block[tile*64+(k&1)*32+j] >> (4*(k>>1))
        h=block[128+tile*32+j] >> (2*k)
        q[i]=((l&15)|((h&3)<<4))-32
    return q
def draft(block,q):
    sc=struct.unpack_from("<16b",block,192)
    f=struct.unpack_from("<e",block,208)[0]
    p=[]
    payload=bytearray()
    for j in range(0,256,32):
        x=[fp(fp(f*sc[i//16])*q[i]) for i in range(j,j+32)]
        peak=max(x,key=abs)
        scale=(peak if peak else 0.)/-8
        inv=fp(1/scale) if scale else 0.
        vals=[min(15,int(fp(fp(a*inv)+8.5))) for a in x]
        p+=vals
        payload+=struct.pack("<e",scale)+bytes(a+(b<<4) for a,b in zip(vals[:16],vals[16:]))
    return p,payload
if __name__=="__main__":
    import sys
    firsts,chunks=load()
    print(json.dumps({j:hashlib.sha256(x).hexdigest() for j,x in zip(firsts,chunks)},indent=2))
