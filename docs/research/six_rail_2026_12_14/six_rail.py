#!/usr/bin/env python3
"""SixRail: static scheduling + CPU equivalence model, NOT a runnable HIP kernel."""
import argparse
import ctypes as C
import hashlib
import itertools as it
import json
import re
import struct
from collections import Counter

PIN = "cadde7594397d7232d6d0263381cd74dddd25a4d"
SOURCE_HASH = "cf6527f52203c5fad3a6f2067a9cebb1289e0da7919411ea815ebafe0d1fc850"
M = "s8"
A = ((26, 16), (12, 34), (30, 20))
BAD = ((12, 16), (20, 24), (28, 32))


def xo(t, j, layout=A):
    return layout[t][(j // 4) % 2] + (j % 4) + 28 * ((j // 8) % 2)


def pw(r, j):
    return 68 + r * 4 + 8 * ((j // 8) % 2) + ((j // 2) % 4)


def fw(r, j):
    return 6 + 2 * (j % 3) + r


def packets(d, layout=A):
    """An operation is (opcode, destination, src0, src1); sequence order is X then optional Y."""
    def unpack(r, j):
        op, src = ("and_b32", M) if j % 2 else ("lshlrev_b32", "16")
        return op, fw(r, j), src, pw(r, j)

    def dot(r, t, j):
        return "fmac_f32", 2 * t + r, fw(r, j), xo(t, j, layout)

    for j in range(2):
        for r in range(2):
            yield (unpack(r, j),)
    for j in range(d):
        yield dot(0, 0, j), dot(1, 1, j)
        yield dot(0, 1, j), dot(1, 2, j)
        for r, t in ((0, 2), (1, 0)):
            one = (dot(r, t, j),)
            yield one + ((unpack(1 - r, j + 2),) if j + 2 < d else ())


def violations(packet):
    if len(packet) == 1:
        return []
    (op, dst, w, x), (op2, dst2, w2, x2) = packet
    bad = []
    if dst % 2 == dst2 % 2:
        bad.append("dest_or_acc_parity")
    if isinstance(w2, int) and w % 4 == w2 % 4:
        bad.append("src0_bank")
    if x % 4 == x2 % 4:
        bad.append("src1_bank")
    if dst == dst2 or dst in (w2, x2) or dst2 in (w, x):
        bad.append("intrapacket_dependency")
    return bad


def text_op(op, dual):
    opcode, dst, w, x = op
    src = f"v{w}" if isinstance(w, int) else w
    prefix = "v_dual_" if dual else "v_"
    return f"{prefix}{opcode} v{dst}, {src}, v{x}"


def issue(packet):
    return " :: ".join(text_op(op, len(packet) == 2) for op in packet)


def packet_asm(d):
    return [issue(p) for p in packets(d)]


def trace(d):
    """Symbolically replay register contents. Loads are readiness preconditions, not simulated cycles."""
    program = list(packets(d))
    regs, traces = {}, [[] for _ in range(6)]
    ready, unpack_gap, acc_gap, last = {}, [], [], {}
    assert d in (32, 64)
    assert len(program) == 4 * d + 4

    def arrivals(tile):
        for j in range(tile, tile + 8):
            for t in range(3):
                regs[xo(t, j)] = ("x", t, j)
            for r in range(2):
                regs[pw(r, j)] = ("pair", r, j // 2)
    arrivals(0)
    for ip, packet in enumerate(program):
        assert not violations(packet), (ip, packet)
        if ip >= 4 and (ip - 4) % 32 == 0:
            next_tile = (ip - 4) // 4 + 8
            if next_tile < d:
                arrivals(next_tile)
        writes = {}
        for op, dst, w, x in packet:
            if op == "fmac_f32":
                _, r, j = regs[w]
                assert regs[w][0] == "weight" and r == dst % 2 and j == len(traces[dst])
                assert regs[x] == ("x", dst // 2, j)
                traces[dst].append((r, dst // 2, j))
                if j >= 2:
                    unpack_gap.append(ip - ready[w])
                if j:
                    acc_gap.append(ip - last[dst])
                last[dst] = ip
            else:
                _, r, p = regs[x]
                assert regs[x][0] == "pair"
                writes[dst] = ("weight", r, p * 2 + int(op == "and_b32"))
                ready[dst] = ip
        regs.update(writes)
    assert min(unpack_gap) == 5 and set(acc_gap) == {4}
    assert all(len(t) == d for t in traces)
    bad = list(packets(d, BAD))
    return dict(steps=d, scalar_ops=sum(map(len, program)), valu_lines=len(program),
                dual_lines=sum(len(p) == 2 for p in program), fmac=6 * d, extracts=2 * d,
                min_steady_unpack_gap=min(unpack_gap), accumulator_gap=min(acc_gap),
                bad_layout_invalid_packets=sum(bool(violations(p)) for p in bad),
                bad_layout_reasons=Counter(b for p in bad for b in violations(p)),
                asm_sha256=hashlib.sha256(("\n".join(packet_asm(d)) + "\n").encode()).hexdigest())


def views():
    """Exhaust all q4_lite lane-owned dot8 groups for down and paired up."""
    down, up = set(), set()
    for sl, rg, wave, lane, r, q in it.product(range(8), range(17), range(8), range(32), range(2), range(4)):
        y = (rg * 8 + wave) * 2 + r
        if y < 260:
            down.add((y, sl * 128 + lane + q * 32))
    for block, thread, r, q in it.product(range(128), range(128), range(2), range(8)):
        row, lane4 = divmod(thread, 4)
        c, col = divmod(row, 16)
        y = (c + 2 * r) * 2048 + block * 16 + col
        up.add((y, lane4 + 4 * q))
    assert len(down) == 260 * 1024 and len(up) == 8192 * 32
    return dict(down_dot8_groups=len(down), up_dot8_groups=len(up),
                down_inactive_waves=8 * 6, up_old_waves=128 * 8, up_paired_waves=128 * 4,
                useful_weight_bytes_round=80 * (len(down) + len(up)) * 16,
                down_pairs_round=80 * len(down) // 8, up_pairs_round=80 * len(up) // 16)


def f32(b):
    return struct.unpack("<f", struct.pack("<I", b))[0]


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def bf(x):
    n = bits(x)
    return (n + 0x7fff + ((n >> 16) & 1)) >> 16


def strict_test(blocks):
    """Both paths call the same C fmaf from Python; this is an ordering test, not a GPU model."""
    fma = C.CDLL("libm.so.6").fmaf
    fma.restype = C.c_float
    fma.argtypes = [C.c_float] * 3
    count, differences, digest = 0, 0, hashlib.sha256()
    for n, weights in enumerate(blocks):
        d = len(weights[0])
        assert len(weights) == 2 and len(weights[1]) == d
        # Finite FP32 with both signs and nonzero low mantissa bits.
        xs = [[f32((0x80000000 if (n + j + t) % 3 else 0)
                   | ((117 + ((n + 5*t + j*7) % 19)) << 23)
                   | ((0x4567ab * (1+n+j) + 0x3bec * (t+1)) & 0x7fffff)) for j in range(d)] for t in range(3)]
        reg = {k: 0 for k in range(6)}
        for i, packet in enumerate(packets(d)):
            if i == 0 or (i >= 4 and (i-4) % 32 == 0):
                start = 0 if i == 0 else (i-4) // 4 + 8
                if start < d:
                    for j in range(start, start+8):
                        for t in range(3):
                            reg[xo(t, j)] = bits(xs[t][j])
                        if not j % 2:
                            for r in range(2):
                                reg[pw(r, j)] = weights[r][j] | weights[r][j+1] << 16
            result = {}
            for op, dst, w, x in packet:
                if op == "fmac_f32":
                    result[dst] = bits(fma(f32(reg[w]), f32(reg[x]), f32(reg[dst])))
                    count += 1
                elif op == "and_b32":
                    result[dst] = reg[x] & 0xffff0000
                else:
                    result[dst] = (reg[x] << 16) & 0xffffffff
            reg.update(result)
        for r, t in it.product(range(2), range(3)):
            def fold(index):
                a = 0.0
                for j in index:
                    a = fma(f32(weights[r][j] << 16), xs[t][j], a)
                return bits(a)
            canonical = fold(range(d))
            assert canonical == reg[2 * t + r]
            digest.update(struct.pack("<I", canonical))
            differences += int(canonical != fold(reversed(range(d))))
    assert differences
    return dict(fma_executions=count, final_chain_checks=6 * len(blocks),
                reversed_chain_differences=differences, canonical_sha256=digest.hexdigest())


def synthetic():
    return [[[bf(((i*67 + t*31 + k*43) % 251 - 125) / 37) for k in range(32 if i % 2 else 64)]
             for t in range(2)] for i in range(128)]


def public_probe(path):
    """Read a pinned GGUF range only. Interpret down rows 0..255, then 4 inject rows."""
    with open(path, "rb") as f:
        b = f.read(4524033)
    if len(b) != 4524032 or hashlib.sha256(b).hexdigest() != SOURCE_HASH:
        raise ValueError("wrong public Swift HC range or size")
    def group(raw, row_width, y, g):
        i = (row_width // 32 * y + g // 4) * 34
        a = struct.unpack_from("<e", raw, i)[0]
        q = struct.unpack_from("<8b", raw, i + 2 + 8 * (g % 4))
        return [bf(a * c) for c in q]
    down, up = b[:2263040], b[2295808:]
    blocks = []
    for n in range(128):
        lane = (n * 11) % 32
        sl = (n // 8) % 8
        r0 = (n * 19 % 130) * 2
        blocks.append([sum([group(down, 8192, y, sl * 128 + lane + 32*q) for q in range(4)], [])
                       for y in (r0, r0+1)])
        r0 = n * 37 % 4096
        blocks.append([sum([group(up, 256, y, n % 4 + q * 4) for q in range(8)], [])
                       for y in (r0, r0+4096)])
    return dict(raw_sha256=SOURCE_HASH, block0_attn=strict_test(blocks))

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
    assert not run("TargetMachineEmitToMemoryBuffer",I,(P,tm),(P,mod),(I,int(obj)),(P,C.byref(error)),(P,C.byref(out))),error.value
    s=run("GetBufferStart",P,(P,out));size=run("GetBufferSize",C.c_size_t,(P,out))
    data=C.string_at(s,size) if obj else C.string_at(s,size).decode()
    run("DisposeMemoryBuffer",None,(P,out))
    run("DisposeTargetMachine",None,(P,tm));run("DisposeModule",None,(P,mod));run("ContextDispose",None,(P,ctx))
    return data


def ir_probe(kind,T,R,D,up):
    out=["target triple = \"amdgcn-amd-amdhsa\"",
         "declare float @llvm.fma.f32(float,float,float)",
         "declare i32 @llvm.amdgcn.workitem.id.x()",
         "define amdgpu_kernel void @k(ptr addrspace(1) noalias readonly %w, ptr addrspace(3) noalias readonly %a, ptr addrspace(1) noalias %y) #0 {",
         "%id=call i32 @llvm.amdgcn.workitem.id.x()",
         "%lane=and i32 %id, "+str(3 if up else 31),
         "%wf=lshr i32 %id, "+str(2 if up else 5),
         "%base=mul i32 %wf, "+str(32 if up else 2048),
         "%wi=add i32 %base, %lane", "%ai=shl i32 %lane, 1"]
    for t in range(T):
        for q in range(D//4):
            i=t*D//4+q
            delta=t*(64 if up else 256)+(q//2)*(8 if up else 64)+q%2
            out+= [f"%ax{i}=add i32 %ai, {delta}",
                   f"%pax{i}=getelementptr <4 x float>, ptr addrspace(3) %a, i32 %ax{i}",
                   f"%a4_{i}=load <4 x float>, ptr addrspace(3) %pax{i}, align 16"]
            for k in range(4):
                out += [f"%x{i*4+k}=extractelement <4 x float> %a4_{i}, i32 {k}"]
    for r in range(R):
        for q in range(D//8):
            i=r*D//8+q
            delta=r*(131072 if up else 1024)+q*(4 if up else 32)
            out += [f"%wx{i}=add i32 %wi, {delta}",
                    f"%pwx{i}=getelementptr <4 x i32>, ptr addrspace(1) %w, i32 %wx{i}",
                    f"%w4_{i}=load <4 x i32>, ptr addrspace(1) %pwx{i}, align 16, !nontemporal !0"]
            for k in range(4):
                out += [f"%p{i*4+k}=extractelement <4 x i32> %w4_{i}, i32 {k}"]
    for i in range(D*R):
        s=i//2
        if kind=="mix":
            out += [f"%pair{i}=bitcast i32 %p{s} to <2 x half>",f"%e{i}=extractelement <2 x half> %pair{i}, i32 {i%2}",
                    f"%f{i}=fpext half %e{i} to float"]
        else:
            op,lit=("and",-65536) if i%2 else ("shl",16)
            out += [f"%e{i}={op} i32 %p{s}, {lit}",f"%f{i}=bitcast i32 %e{i} to float"]
    for t in range(T):
        for r in range(R):
            a="0.000000e+00"
            for j in range(D):
                p=f"%acc{r}_{t}_{j}"
                out += [f"{p}=call float @llvm.fma.f32(float %f{r*D+j}, float %x{t*D+j}, float {a})"]
                a=p
            z=r+t*R
            out += [f"%yi{z}=add i32 %id, {z*256}",f"%yp{z}=getelementptr float, ptr addrspace(1) %y, i32 %yi{z}",
                    f"store float {a},ptr addrspace(1) %yp{z},align 4"]
    out+=["ret void","}",'attributes #0 = { nounwind "denormal-fp-math"="ieee,ieee" "denormal-fp-math-f32"="ieee,ieee" "target-cpu"="gfx1101" "amdgpu-flat-work-group-size"="1,256" }',"!0 = !{i32 1}"]
    return "\n".join(out).encode()

def assemble(lines):
    ir=('target triple = "amdgcn-amd-amdhsa"\n'
        'define amdgpu_kernel void @k() #0 {\n'
        'call void asm sideeffect "' + r'\0A'.join(lines) + '",""()\n'
        'ret void\n}\n'
        'attributes #0 = { nounwind "target-cpu"="gfx1101" }\n')
    return asm(ir.encode(),True)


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


def decoded_counts(d):
    listing = packet_asm(d)
    text = code_section(assemble(listing))
    L = C.CDLL("libLLVM-19.so")
    P, B, I, U = C.c_void_p, C.c_char_p, C.c_int, C.c_uint64
    L.LLVMInitializeAMDGPUDisassembler()
    new = L.LLVMCreateDisasmCPU
    new.argtypes, new.restype = [B, B, P, I, P, P], P
    ctx = new(b"amdgcn-amd-amdhsa", b"gfx1101", None, 0, None, None)
    assert ctx
    dec = L.LLVMDisasmInstruction
    dec.argtypes, dec.restype = [P, B, U, U, P, U], C.c_size_t
    out = C.create_string_buffer(256)
    at, v, dual, first = 0, 0, 0, None
    for _ in range(len(listing) + 64):
        size = dec(ctx, text[at:], len(text) - at, at, out, 256)
        assert size
        line = out.value.decode().strip()
        if line.startswith("s_endpgm"):
            break
        if line.startswith("v_"):
            if first is None:
                first = at
            v += 1
            dual += int("::" in line)
        at += size
    assert v == 4 * d + 4 and dual == 4 * d - 4
    L.LLVMDisasmDispose.argtypes = [P]
    L.LLVMDisasmDispose(ctx)
    return dict(verified_valu=v, verified_vopd=dual, bytes_before_end=at-first,
                text_sha256=hashlib.sha256(text[first:at]).hexdigest())


def count_probe(kind, t, r, d, up):
    src = ir_probe(kind, t, r, d, up)
    listing = asm(src)
    lines = [s.strip() for s in listing.splitlines()]
    val = [s for s in lines if s.startswith("v_")]
    dups = sum("::" in s for s in val)
    fmas = sum(s.count("fmac_f32") + s.count("fma_f32") + s.count("fma_mix_f32") for s in val)
    assert fmas == t * r * d
    vgpr = int(re.search(r"\.vgpr_count:\s+(\d+)", listing).group(1))
    stack = int(re.search(r"\.private_segment_fixed_size:\s+(\d+)", listing).group(1))
    return dict(valu_lines=len(val), dual=dups, fma=fmas, mix=listing.count("v_fma_mix_f32"),
                vgpr=vgpr, private_bytes=stack, waits=sum(s.startswith("s_waitcnt") for s in lines),
                weight_load128=sum(s.startswith("global_load_b128") for s in lines),
                lds_load128=sum(s.startswith("ds_load_b128") for s in lines),
                input_ir_sha256=hashlib.sha256(src).hexdigest())


def llvm_check():
    L = C.CDLL("libLLVM-19.so")
    maj, mi, patch = C.c_uint(), C.c_uint(), C.c_uint()
    L.LLVMGetVersion(C.byref(maj), C.byref(mi), C.byref(patch))
    version = f"{maj.value}.{mi.value}.{patch.value}"
    controls = {}
    for t, r, d, up in ((3, 2, 32, False), (3, 1, 64, True), (3, 2, 64, True),
                        (2, 2, 32, False), (1, 2, 32, False)):
        name = ("up" if up else "down") + f"_T{t}_R{r}"
        controls[name] = {k: count_probe(k, t, r, d, up) for k in ("bf16", "mix")}
    return dict(llvm=version, baseline=controls, encoded={str(d): decoded_counts(d) for d in (32, 64)})


def speed(rows, dual):
    """A conditional break-even envelope, not a forecast. No timings are taken here."""
    down, up = rows["down_pairs_round"], rows["up_pairs_round"]
    # Credit every VOPD in the controls to useful pairings, and even grant ideal exact MIX without scaling.
    bdown = min(192, 256 - dual[0])
    bup = min(384, 2 * (256 - dual[1]), 512 - dual[2])
    base = bdown * down + bup * up
    whole_us, hc_us = 14240, 2129
    threshold = whole_us / 101
    scenarios = []
    for mode, rho, add, nonvalu in (("both", 1, 0, 0), ("both", 1, 8, 25),
                                   ("down_only", 1, 8, 25), ("both", 1.15, 8, 25),
                                   ("both", 1.35, 8, 25)):
        # 8 single lines total (4 prime, 4 drain); charge one zero move per accumulator.
        pd = 124 * rho + 8 + 6 + add
        pu = 252 * rho + 8 + 6 + add if mode == "both" else bup
        cand = down * pd + up * pu
        delta = 1 - cand / base
        req = (threshold + nonvalu) / (hc_us * delta) if delta > 0 else None
        scenarios.append(dict(scope=mode, dual_cost=rho, added_lines_per_pair=add, other_us=nonvalu,
                              weighted_line_reduction=round(delta, 6),
                              exposure_needed=round(req, 6) if req is not None else None,
                              time_saved_at_exposure_0_40_us=round(hc_us * delta * 0.4 - nonvalu, 6),
                              time_saved_at_exposure_0_15_us=round(hc_us * delta * 0.15 - nonvalu, 6)))
    return dict(reference_round_us=whole_us, reference_hc_us=hc_us, min_saved_us_for_1pct=round(threshold, 6),
                min_hc_fraction=round(threshold / hc_us, 6), proxies_per_down_pair=bdown, proxies_per_up_pair=bup,
                proxy_lane_lines_round=base, dual_counts_from_llvm=dual, scenarios=scenarios)


def main():
    if not __debug__:
        raise ValueError("do not run with -O")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--llvm", action="store_true", help="optional real LLVM 19 gfx1101 assembler plus compiler controls")
    p.add_argument("--slice", help="optional exact public Swift GGUF range")
    p.add_argument("--asm", type=int, choices=[32, 64], help="print VALU fragment only; no ABI, no loads, do not launch")
    opt = p.parse_args()
    if opt.asm:
        print("\n".join(packet_asm(opt.asm)))
        return
    if opt.llvm or opt.slice:
        result = {}
        if opt.llvm:
            result["llvm_probe"] = llvm_check()
            ctrl = result["llvm_probe"]["baseline"]
            observed = [ctrl[s]["bf16"]["dual"] for s in ("down_T3_R2", "up_T3_R1", "up_T3_R2")]
            result["observed_speed_inputs"] = observed
        if opt.slice:
            result["public"] = public_probe(opt.slice)
    else:
        rows = views()
        # Pinned compiler observations in probe.json; optional --llvm remeasures them.
        result = dict(source=PIN, packet_models=[trace(d) for d in (32, 64)], synthetic=strict_test(synthetic()),
                      layout=rows, sensitivity=speed(rows, [75, 51, 89]))
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
