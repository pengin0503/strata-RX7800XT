#!/usr/bin/env python3
"""CellLoom / K-affine, Swift QSA. CPU invariants and optional gfx1101 issue probe.
Python 3.10+ stdlib. No actual GPU execution. No network, model, weights or engine required.
"""
import argparse
import json
import math
import statistics
import struct
import hashlib
import ctypes as C
from collections import Counter

PIN = "5277adf5bdfc2744217365f72d0f05d9e83f2c62"
HEADER = "434010215b25dd7a98171ce44de15e9c4310657b960e44d0d73d42511735f6c7"
CAP = 2051


def require(test, msg):
    if not test:
        raise ValueError(msg)


def verify_header(path):
    """Check public metadata only. Do not read a weight tensor or print any file content."""
    with open(path, "rb") as f:
        data = f.read(2048)
    require(hashlib.sha256(data).hexdigest() == HEADER, "not the pinned GGUF header prefix")
    pos = 24

    def take(code):
        nonlocal pos
        v = struct.unpack_from("<" + code, data, pos)[0]
        pos += struct.calcsize("<" + code)
        return v

    def read(t):
        if t == 8:
            return take(str(take("Q")) + "s").decode()
        if t == 9:
            base = take("I")
            return [read(base) for _ in range(take("Q"))]
        return take("BbHhIif?  Qqd"[t])

    kv = {}
    while "attention.compress_ratios" not in kv:
        key = read(8)
        kv[key.removeprefix("qwen4exp.")] = read(take("I"))
    assert kv["general.name"] == "Swift"
    assert kv["block_count"] == 41 and kv["nextn_predict_layers"] == 1
    assert kv["attention.recurrent_layers"][:-1] == [True, True, True, False] * 10
    assert kv["attention.compress_ratios"][:-1] == [0, 0, 0, 4] * 10
    assert [kv["attention." + key] for key in
            ("head_count", "head_count_kv", "key_length", "value_length",
             "indexer.head_count", "indexer.key_length", "indexer.top_k")] == [16, 2, 256, 256, 4, 128, 2048]


def perm(hi, lo, sel):
    bits = (hi << 32) | lo
    y = 0
    for k in range(4):
        s = (sel >> (8*k)) & 255
        assert 0 <= s <= 7 or s == 12
        if s != 12:
            y |= ((bits >> (8*s)) & 255) << (8*k)
    return y


def half2(z):
    return struct.unpack("<ee",struct.pack("<I",z))


def magic(word):
    x = word ^ 0x80808080
    return half2(perm(0x64646464,x,0x07010700)) + half2(perm(0x64646464,x,0x07030702))


def loom(x, y, j):
    u = perm(y,x,0x0c040c00+j*0x10001) ^ 0x64806480
    return tuple(a-1152.0 for a in half2(u))


def tr2(x,y,j):
    z = magic(perm(y,x,0x05010400 if j<2 else 0x07030602))
    return tuple(a-1152.0 for a in z[2*(j%2):2*(j%2)+2])


def tr4(d, j):
    m = 0x05040100 if j<2 else 0x07060302
    x,y = [perm(d[k+1],d[k],m) for k in (0,2)]
    z = magic(perm(y,x,0x06040200 if j%2==0 else 0x07050301))
    return tuple(a-1152.0 for a in z)


def signed(t):
    return t-256 if t>=128 else t


def word(v):
    return int.from_bytes(bytes((a&255 for a in v)),"little")


def check_fragments():
    for r in range(256):
        a = [(r+41*j)&255 for j in range(4)]
        assert magic(word(a)) == tuple(signed(b)+1152 for b in a)
        for s in range(256):
            b=[(s-29*j)&255 for j in range(4)]
            x,y=word(a),word(b)
            for j in range(4):
                expected=(signed(a[j]),signed(b[j]))
                assert loom(x,y,j)==expected==tr2(x,y,j)
    positions=wrong=score_columns=0
    sizes=(1,3,15,16,17,31,32,33,2048,2051)
    for n in sizes:
        # Selection-order stress: holes, non-contiguous physical slots, 2 heads, 4 groups.
        for c0 in sorted({0,32*((n-1)//32)}):
            for g in range(8):
                def row(i):
                    c=c0+i
                    if c>=n or c%13==5:
                        return [0]*64
                    physical=((c*17+g*23)^83)%2081
                    return [signed((physical*79+g*7+d*11)&255) for d in range(64)]
                v=[row(i) for i in range(32)]
                built={}
                for lane in range(32):
                    col=lane%16
                    w=[word(r[4*col:4*col+4]) for r in v]
                    for j in range(4):
                        d=4*col+j
                        b=sum((loom(w[t],w[t+1],j) for t in range(0,32,2)),())
                        b4=sum((tr4(w[t:t+4],j) for t in range(0,32,4)),())
                        ref=tuple(row[d] for row in v)
                        assert b==ref==b4
                        if lane>=16:
                            assert built[d]==b
                        else:
                            built[d]=b
                        wrong+=sum(x!=r[16*j+col] for x,r in zip(b,v))
                        positions+=len(b)
                assert set(built)==set(range(64))
                # Distinct high/low toy coefficients: checks order and final scatter, not WMMA rounding.
                z=[None]*64
                for d,b in built.items():
                    z[d]=sum((i+1)*b[i] for i in range(32))
                assert z==[sum((i+1)*v[i][d] for i in range(32)) for d in range(64)]
                score_columns+=64
    assert wrong
    return dict(pairs_each_column=65536, columns=4, masked_selection_sizes=list(sizes),
                both_half_waves_codes=positions, ordered_toy_columns=score_columns,
                wrong_epilogue_code_mismatches=wrong)


def check_affine():
    # All binary16 positive finite scales, including subnormals.
    # binary64 is exact for these dyadic products. Tuple pack compares 256 individual FP32 bit patterns.
    q=list(range(-128,128))
    u=[]
    for t in range(0,256,4):
        u.extend(magic(word(q[t:t+4])))
    f32=struct.Struct("<256f").pack
    for bits in range(1,0x7c00):
        scale=struct.unpack("<e",struct.pack("<H",bits))[0]
        c=-1152.0*scale
        y=[v*scale+c for v in u]
        assert f32(*y)==f32(*(v*scale for v in q))==f32(*((v+128)*scale-128*scale for v in q))
    def bits(z):
        return struct.pack(">f",z).hex()
    bad=[]
    for x,s in [(0,-1.0),(-1,0.0)]:
        a,b=bits(x*s),bits((x+1152)*s-1152*s)
        assert a!=b
        bad.append(dict(code=x,scale=s,orig=a,wrong=b))
    assert bits(0*0.0)==bits(1152.0*0.0-1152.0*0.0)
    tiny=2**-24
    assert bits((-127)*tiny)!=bits((-127+1152)*0.0-1152*tiny)
    return dict(positive_finite_scale_count=31743,signed_codes=256,
                exact_cases=31743*256,canonical_all_zero=True,signed_zero_failures=bad,
                flush_only_mixed_half_operand=dict(orig=bits(-127*tiny),wrong=bits(-1152*tiny)))


def workload(prompt):
    # Exact selected widths for a fresh sequence assuming stock shape. Per-query issuer count, not physical reads.
    width=lambda t:min(t,CAP)
    n_vchunks=sum((width(t)+31)//32 for t in range(1,prompt+1))
    waves=n_vchunks*10*2*4
    return dict(prompt=prompt,body_wave_trips=waves,
                ref_v_read_instructions=128*waves,loom_v_read_instructions=16*waves,
                logical_int8_kv_and_scales_bytes=sum(width(t) for t in range(1,prompt+1))*1056*10,
                # n_bid+1 includes the dead row. Excludes graph padding.
                indexer_blocks_including_dead=sum(t//4+1 for t in range(1,prompt+1))*10)


def decode_bins(prompt, n=8192):
    out=[]
    for p in range(prompt,prompt+n,1024):
        t=range(p+1,p+1025)
        out.append(dict(context_end=p+1024, blocks_per_qsa_layer=sum(j//4+1 for j in t),
                        selected_per_qsa_layer=sum(min(j,CAP) for j in t),
                        active_chunk_count_per_kvh_layer=sum((min(j,CAP)+63)//64 for j in t)))
    return out


def targets():
    # Measured wall rate is an old separate Swift prefill record, not a new run.
    base_ms=16384*1000/4046.9
    def r(x):return round(x,6)
    return dict(prefill16k_old_wall_ms=r(base_ms),save_for_1pct_ms=r(base_ms/101),
                min_qsa_fraction=[dict(local_time_cut=f,extra_ms=d,min_fraction=r((1/101+d/base_ms)/f))
                                  for f in (0.05,0.10,0.15,0.2) for d in (0,5)],
                decode_min_fraction=[dict(local_time_cut=f,min_fraction=r(1/(101*f)))
                                     for f in (0.02,0.05,0.1)],
                toy_prefill_gain_dilution=[dict(out=n,hypothetical_tok_s=t,
                    wall_speedup_pct=r(100*(base_ms+n*1000/t)/(0.99*base_ms+n*1000/t)-100))
                    for t in (80,160) for n in (2048,8192)])


def asm(ir,obj=False):
    L=C.CDLL("libLLVM-19.so")
    P=C.c_void_p; I=C.c_int; B=C.c_char_p
    def run(n,t,*args):
        f=getattr(L,"LLVM"+n)
        f.restype=t
        f.argtypes=[q[0] for q in args]
        return f(*(q[1] for q in args))
    for suffix in ["TargetInfo","Target","TargetMC","AsmPrinter","AsmParser"]:
        run("InitializeAMDGPU"+suffix,None)
    ctx=run("ContextCreate",P)
    tri=b"amdgcn-amd-amdhsa"
    target=P(); error=B(); mod=P(); out=P()
    mem=run("CreateMemoryBufferWithMemoryRangeCopy",P,(B,ir),(C.c_size_t,len(ir)),(B,b"probe"))
    assert not run("ParseIRInContext",I,(P,ctx),(P,mem),(P,C.byref(mod)),(P,C.byref(error))),error.value
    assert not run("GetTargetFromTriple",I,(B,tri),(P,C.byref(target)),(P,C.byref(error))),error.value
    tm=run("CreateTargetMachine",P,(P,target),(B,tri),(B,b"gfx1101"),(B,b""),(I,3),(I,0),(I,0))
    opts=run("CreatePassBuilderOptions",P)
    err=run("RunPasses",P,(P,mod),(B,b"default<O3>"),(P,tm),(P,opts))
    run("DisposePassBuilderOptions",None,(P,opts))
    if err: raise RuntimeError("LLVM pass manager")
    assert not run("TargetMachineEmitToMemoryBuffer",I,(P,tm),(P,mod),(I,int(obj)),(P,C.byref(error)),(P,C.byref(out))),error.value
    s=run("GetBufferStart",P,(P,out));size=run("GetBufferSize",C.c_size_t,(P,out))
    data=C.string_at(s,size) if obj else C.string_at(s,size).decode()
    run("DisposeMemoryBuffer",None,(P,out))
    run("DisposeTargetMachine",None,(P,tm));run("DisposeModule",None,(P,mod));run("ContextDispose",None,(P,ctx))
    return data





def code_section(obj):
    assert obj[:5] == b"\x7fELF\x02"
    pos = struct.unpack_from("<Q", obj, 40)[0]
    stride, n, names = struct.unpack_from("<HHH", obj, 58)
    def section(i):
        s = pos + i * stride
        name = struct.unpack_from("<I", obj, s)[0]
        offset, length = struct.unpack_from("<QQ", obj, s + 24)
        return name, obj[offset:offset + length]
    strings = section(names)[1]
    return next(b for i in range(n) for name, b in [section(i)] if strings[name:].startswith(b".text\0"))




def probe(mode, side="V", split=True):
    """Issue probe, 1 wave: 32 cells x 64 dimensions. No global fetch/stores except sink."""
    V = side == "V"
    forms = mode != "scalar" if V else False
    b = "<16 x half>"
    a = "<8 x float>"
    i = "<8 x i32>"
    wmma = "@llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32"
    pick = "@llvm.amdgcn.perm"
    lines = ['target triple = "amdgcn-amd-amdhsa"',
        f"declare {a} {wmma}({b},{b},{a})",
        f"declare i32 {pick}(i32,i32,i32)",
        "declare i32 @llvm.amdgcn.workitem.id.x()"]
    na = (2 if V else 4) * (1+split)
    extra = [f"{b} %a{j}" for j in range(na)]
    if not V:
        extra += ["ptr addrspace(1) noalias readonly %raw"]
    lines += ["define amdgpu_kernel void @k(ptr addrspace(3) noalias readonly %v,ptr addrspace(1) noalias %sink," + ",".join(extra)+") #0 {",
        "%id=call i32 @llvm.amdgcn.workitem.id.x()","%col=and i32 %id, 15","%column=mul i32 %col, "+("4" if forms else "1")]
    if not V:
        for k in range(4):
            lines += [f"%src{k}=getelementptr {i},ptr addrspace(1) %raw,i32 %col",f"%pk{k}=getelementptr {i},ptr addrspace(1) %src{k},i32 {16*k}",f"%raw{k}=load {i},ptr addrspace(1) %pk{k},align 16"]
    def e(expr):
        name = "%r" + str(len(lines))
        lines.append(name + "=" + expr)
        return name
    def lds(offset, wide):
        off = e(f"add i32 %column, {offset}")
        p = e(f"getelementptr i8,ptr addrspace(3) %v,i32 {off}")
        return e(f"load {'i32' if wide else 'i8'},ptr addrspace(3) {p},align {4 if wide else 1}")
    def perm(hi,lo,sel):
        return e(f"call i32 {pick}(i32 {hi},i32 {lo},i32 {sel})")
    def xor(x,m):
        return e(f"xor i32 {x}, {m}")
    def scalar(x):
        return e(f"sitofp i8 {x} to half")
    def pair(x):
        vals = e(f"bitcast i32 {x} to <2 x half>")
        return e(f"fadd <2 x half> {vals},<half 0xHE480,half 0xHE480>")
    def insert(vec,t,v,j,vt):
        return e(f"insertelement {vec} {v},{vt} {t},i32 {j}")
    def half_from_adj(x):
        bias = xor(x,0x80808080)
        return [pair(perm(0x64646464,bias,m)) for m in (0x07010700,0x07030702)]
    def from_pairs(h):
        t="poison"
        for j, x in enumerate(h):
            q=e(f"bitcast <2 x half> {x} to i32")
            t=insert(i,q,t,j,"i32")
        return e(f"bitcast {i} {t} to {b}")
    def from_bytes(h):
        t="poison"
        for j,x in enumerate(h):
            t=insert(b,scalar(x),t,j,"half")
        return t
    def trans4(d, col):
        # Two stages of v_perm; generic 4x4 byte transpose, then separate conversion.
        m = col//2
        if (m,tuple(d)) not in cache:
            s = 0x05040100 if m==0 else 0x07060302
            cache[m,tuple(d)] = [perm(d[j+1], d[j], s) for j in (0,2)]
        lo,hi = cache[m,tuple(d)]
        return perm(hi,lo,0x06040200 if col%2==0 else 0x07050301)
    def simple_pair(y,x,col):
        select = 0x0c040c00 + 0x10001*col
        return pair(xor(perm(y,x,select),0x64806480))
    acc=["zeroinitializer"]*(4 if V else 2)
    cache={}
    for ks in range(2 if V else 4):
        if V and forms:
            ds = [lds(72*(16*ks+q),True) for q in range(16)]
        for j in range(len(acc)):
            if V and not forms:
                z = from_bytes([lds(72*(ks*16+q)+j*16,False) for q in range(16)])
            elif V and mode=="tr2":
                bt=[]
                for q in range(0,16,2):
                    m=0x05010400 if j<2 else 0x07030602
                    key=(q,j//2,ks)
                    if key not in cache:
                        cache[key]=half_from_adj(perm(ds[q+1],ds[q],m))
                    bt.append(cache[key][j%2])
                z = from_pairs(bt)
            elif V and mode=="loom":
                z = from_pairs([simple_pair(ds[q+1],ds[q],j) for q in range(0,16,2)])
            else:
                if V:
                    raw = [trans4(ds[q:q+4],j) for q in range(0,16,4)]
                else:
                    raw = [e(f"extractelement {i} %raw{j*2+ks//2},i32 {4*(ks%2)+q}") for q in range(4)]
                if mode in ("scalar","bytes","bfe"):
                    vals=[]
                    for x in raw:
                        for q in range(4):
                            if mode == "bfe":
                                l=e(f"shl i32 {x},{24-8*q}")
                                u=e(f"ashr i32 {l},24")
                                vals.append(e(f"sitofp i32 {u} to half"))
                                continue
                            if mode == "bytes":
                                arr = e(f"bitcast i32 {x} to <4 x i8>")
                                vals.append(e(f"extractelement <4 x i8> {arr},i32 {q}"))
                                continue
                            v = x if not q else e(f"lshr i32 {x}, {8*q}")
                            vals.append(e(f"trunc i32 {v} to i8"))
                    if mode == "bfe":
                        z="poison"
                        for t,x1 in enumerate(vals):
                            z=insert(b,x1,z,t,"half")
                    else:
                        z = from_bytes(vals)
                else:
                    z = from_pairs([v for x in raw for v in half_from_adj(x)])
            for p in range(1+split):
                acc[j]=e(f"call {a} {wmma}({b} %a{ks*(1+split)+p},{b} {z},{a} {acc[j]})")
    for j,x in enumerate(acc):
        yi=e(f"add i32 %id,{32*j}")
        yp=e(f"getelementptr {a},ptr addrspace(1) %sink,i32 {yi}")
        lines.append(f"store {a} {x},ptr addrspace(1) {yp},align 32")
    lines+=["ret void","}",'attributes #0 = { nounwind "denormal-fp-math"="ieee,ieee" "denormal-fp-math-f32"="ieee,ieee" "target-cpu"="gfx1101" "amdgpu-flat-work-group-size"="32,32" }']
    return "\n".join(lines).encode()


def kprobe(mode,heads=8):
    """Wave32. K code vector per lane; per 8 lanes a scale; queries from LDS."""
    lines=['target triple = "amdgcn-amd-amdhsa"',
           'declare i32 @llvm.amdgcn.workitem.id.x()',
           'declare float @llvm.fma.f32(float,float,float)',
           'declare i32 @llvm.amdgcn.perm(i32,i32,i32)',
           'define amdgpu_kernel void @k(ptr addrspace(1) noalias readonly %k,ptr addrspace(1) noalias readonly %sc,ptr addrspace(3) noalias readonly %q,ptr addrspace(1) noalias %out) #0 {',
           '%id=call i32 @llvm.amdgcn.workitem.id.x()',
           '%gi=lshr i32 %id, 3','%sp=getelementptr half,ptr addrspace(1) %sc,i32 %gi',
           '%scale=load half,ptr addrspace(1) %sp,align 2','%sf=fpext half %scale to float',
           '%kp=getelementptr <2 x i32>,ptr addrspace(1) %k,i32 %id','%raw=load <2 x i32>,ptr addrspace(1) %kp,align 8']
    def e(expr):
        name = "%r" + str(len(lines))
        lines.append(name + "=" + expr)
        return name
    x=[]
    if mode in ("scalar","bfe"):
        u=e("bitcast <2 x i32> %raw to <8 x i8>")
        for j in range(8):
            n=e(f"extractelement <8 x i8> {u},i32 {j}")
            if mode == "bfe":
                v=e(f"extractelement <2 x i32> %raw,i32 {j//4}")
                r=e(f"shl i32 {v},{24-8*(j%4)}")
                si=e(f"ashr i32 {r},24")
                w=e(f"sitofp i32 {si} to float")
            else:
                w=e(f"sitofp i8 {n} to float")
            x.append(e(f"fmul float {w}, %sf"))
    else:
        c=e("fmul float %sf,"+("-1.152000e+03" if mode=="affine" else "-1.280000e+02"))
        for j in range(2):
            v=e(f"extractelement <2 x i32> %raw,i32 {j}")
            u=e(f"xor i32 {v}, {0x80808080}")
            vals=[]
            if mode=="affine":
                for mask in (0x07010700,0x07030702):
                    p=e(f"call i32 @llvm.amdgcn.perm(i32 {0x64646464},i32 {u},i32 {mask})")
                    h=e(f"bitcast i32 {p} to <2 x half>")
                    for b in range(2):
                        t=e(f"extractelement <2 x half> {h},i32 {b}")
                        vals.append(e(f"fpext half {t} to float"))
            else:
                p=e(f"bitcast i32 {u} to <4 x i8>")
                for b in range(4):
                    t=e(f"extractelement <4 x i8> {p},i32 {b}")
                    vals.append(e(f"uitofp i8 {t} to float"))
            for a in vals:
                x.append(e(f"call float @llvm.fma.f32(float {a}, float %sf,float {c})"))
    for h in range(heads):
        a=None
        for j in range(8):
            if j in (0,4):
                pos=e("shl i32 %id, 1")
                flip=e("lshr i32 %id, 2")
                g=e(f"and i32 {flip}, 1")
                addr=e(f"or i32 {pos}, {g}")
                off=e(f"xor i32 {addr}, {h*64+j//4}")
                p=e(f"getelementptr <4 x float>,ptr addrspace(3) %q,i32 {off}")
                q=e(f"load <4 x float>,ptr addrspace(3) {p},align 16")
            v=e(f"extractelement <4 x float> {q}, i32 {j%4}")
            a=e(f"fmul float {x[j]}, {v}" if a is None else
                f"call float @llvm.fma.f32(float {x[j]}, float {v}, float {a})")
        yi=e(f"add i32 %id,{32*h}")
        yp=e(f"getelementptr float,ptr addrspace(1) %out,i32 {yi}")
        lines.append(f"store float {a},ptr addrspace(1) {yp},align 4")
    lines+=["ret void","}",'attributes #0 = { nounwind "denormal-fp-math"="ieee,ieee" "denormal-fp-math-f32"="ieee,ieee" "target-cpu"="gfx1101" "amdgpu-flat-work-group-size"="32,32" }']
    return "\n".join(lines).encode()



def check_bins(data):
    """Each cumulative endpoint stops after a complete verify round, on the device-synchronized wall timeline."""
    a=data["pairs"]
    prompt,n=data["prompt"],data["n"]
    context=data["max_context"]
    assert type(prompt) is int and prompt>0 and n in (2048,8192) and context>=prompt+n
    assert a and data["mode"] in ("resident","streamed")
    ratios=[]
    fingerprint=None
    def diff(x):
        assert len(x)==n//1024+1 and x[0]==0 and all(math.isfinite(v) for v in x)
        y=[b-a for a,b in zip(x,x[1:])]
        assert min(y)>0
        return y
    for q in a:
        assert q["order"] in ("AB","BA")
        for v in [q["A"],q["B"]]:
            # The endpoints may cross the requested mark by one or two accepted rows.
            rows=v["end_rows"]
            assert all(type(x) is int for x in rows) and len(rows)==n//1024+1
            assert rows[0]==0 and rows[-1]==n and all(1024*k<=r<=1024*k+2 for k,r in enumerate(rows))
            key=(v["ids_sha256"],v["rounds_sha256"],rows)
            assert all(len(h)==64 and all(c in "0123456789abcdef" for c in h) for h in key[:2])
            if fingerprint is None: fingerprint=key
            assert key==fingerprint
        base,trial=map(lambda v:diff(q[v]["ms"]),["A","B"])
        ratios.append([x/y for x,y in zip(base,trial)]+[sum(base)/sum(trial)])
    med=[round(statistics.median(v),7) for v in zip(*ratios)]
    return dict(prompt=prompt,n=n,max_context=context,mode=data["mode"],pairs=len(a),
                median_speed_ratio_per_bin=med[:-1],median_speed_ratio_total=med[-1],
                late_over_first_A=round(statistics.median(q["A"]["ms"][1]/
                    (q["A"]["ms"][-1]-q["A"]["ms"][-2])*
                    (q["A"]["end_rows"][-1]-q["A"]["end_rows"][-2])/q["A"]["end_rows"][1]
                    for q in a),7),
                late_over_first_B=round(statistics.median(q["B"]["ms"][1]/
                    (q["B"]["ms"][-1]-q["B"]["ms"][-2])*
                    (q["B"]["end_rows"][-1]-q["B"]["end_rows"][-2])/q["B"]["end_rows"][1]
                    for q in a),7))


def bin_control():
    def arm(ts):
        return dict(ms=ts,end_rows=[0,1024,2048],ids_sha256="0"*64,rounds_sha256="1"*64)
    q=dict(order="AB",A=arm([0,100,200]),B=arm([0,80,190]))
    x=dict(prompt=32768,n=2048,max_context=40960,mode="resident",pairs=[q])
    ans=check_bins(x)
    assert ans["median_speed_ratio_total"]>1 and ans["median_speed_ratio_per_bin"][-1]<1
    q["B"]["rounds_sha256"]="2"*64
    try:
        check_bins(x)
    except AssertionError:
        ans["different_rounds_rejected"]=True
        return ans
    raise AssertionError("round mismatch accepted")


def llvm_results():
    L=C.CDLL("libLLVM-19.so")
    version=[C.c_uint() for _ in range(3)]
    L.LLVMGetVersion(*(C.byref(v) for v in version))
    cases={}
    for s,modes in (("K",["scalar","bytes","bfe","loom"]),("V",["scalar","tr4","tr2","loom"]),
                    ("D",["scalar","bfe","ub","affine"])):
        for m in modes:
            ir=kprobe(m) if s=="D" else probe(m,s)
            listing=asm(ir)
            body=listing.split("k:\n")[1].split("s_endpgm")[0]+"s_endpgm"
            ops=[x.strip() for x in body.splitlines() if x.strip()]
            assert all(x.startswith(("s_","v_","ds_","global_","scratch_")) for x in ops)
            meta={x.strip().split(":")[0]:int(x.split(":")[1]) for x in listing.splitlines()
                  if x.strip().startswith((".vgpr_count:",".sgpr_count:",".private_segment_fixed_size:"))}
            c=Counter(x.split()[0] for x in ops)
            if s in ("K","V"):
                assert c["v_wmma_f32_16x16x16_f16"]==16
            raw=code_section(asm(ir,True))
            cases[s+"_"+m]=dict(lines=len(ops),vopd=sum("::" in x for x in ops),meta=meta,
                                 ops=c,object_text_sha256=hashlib.sha256(raw).hexdigest())
    return dict(llvm_version=".".join(str(v.value) for v in version),target="gfx1101",cases=cases)


def main():
    if not __debug__:
        raise ValueError("enable Python assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--header",help="verify public Swift GGUF header prefix, read first 2048 bytes")
    g=p.add_mutually_exclusive_group()
    g.add_argument("--llvm",action="store_true",help="optional libLLVM-19.so gfx1101 partial assembly only")
    g.add_argument("--bins",help="audit timed pairs JSON from one matched run configuration")
    opts=p.parse_args()
    if opts.header:
        verify_header(opts.header)
    if opts.llvm:
        result=llvm_results()
    elif opts.bins:
        with open(opts.bins,encoding="utf-8") as f:
            result=check_bins(json.load(f))
    else:
        result=dict(pin=PIN,public_header_sha256=HEADER,cpu_fragment_check=check_fragments(),
                    affine=check_affine(),analytical_prefill=list(map(workload,[16384,32511,32768,65536,96137])),
                    nominal_accepted_path_no_draft={p:decode_bins(p) for p in [29,16384,32768,65536]},
                    break_even=targets(),synthetic_bin_negative_control=bin_control())
    print(json.dumps(result,sort_keys=True,indent=2))


if __name__=="__main__":
    main()
