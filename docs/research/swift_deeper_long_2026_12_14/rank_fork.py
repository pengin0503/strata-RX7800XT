#!/usr/bin/env python3
"""RankFork-513. CPU model; optional LLVM-19 gfx1101 fragment code generation.
No GPU runtime or performance prediction. Python 3.10+, stdlib.
"""
import argparse
import ctypes as C
from collections import Counter
import hashlib
import itertools as it
import json
from pathlib import Path
import struct

PIN = "099eee80e9d3d002dfaac272265cd6d15d55a1ab"
CAP, T, HOT = 2051, 1024, 192
WORD = 0xffffffff
LOW = 65535
ARMS = ("reg4", "early", "zoom1", "hinge1", "wide512", "dualW", "fork", "fork9", "skipH", "skipF")
DUAL = ("dualW", "fork", "fork9", "skipF")
FULL = ("fork", "fork9", "skipF")


def fbits(f):
    return struct.unpack("<I", struct.pack("<f", f))[0]


def key(x):
    # CPU: IEEE RN, no FTZ. Device must keep its original order_key producer.
    m = x & 0x7fffffff
    if m > 0x7f800000:
        return 0
    if m == 0:
        return 1 << 31
    return WORD ^ x if x >> 31 else (1 << 31) | x


def oracle(keys, n):
    """Stable block sort + weighted truncation, independent of the threshold proof."""
    out = []
    for i in sorted(range(len(keys)), key=keys.__getitem__, reverse=True):
        out.extend(range(4 * i, min(n, 4 * i + 4)))
        if len(out) >= CAP:
            break
    return sorted(out[:CAP])


def find(hist, r):
    assert r > 0
    for j in range(len(hist) - 1, -1, -1):
        if r <= hist[j]:
            return j, r, hist[j]
        r -= hist[j]
    raise AssertionError("unreachable rank")


def interval(d, zoom):
    """Invert v2 or widened first digit."""
    if zoom:
        if d == 0:
            return 0, 1 << 31, 32
        if 65 <= d < 193:
            lo = (HOT << 24) + ((d - 65) << 17)
            return lo, lo + (1 << 17), 17
        b = d + 127 if d < 65 else d
    else:
        if HOT <= d < HOT + 256:
            lo = (HOT << 24) + ((d - HOT) << 16)
            return lo, lo + (1 << 16), 16
        b = d if d < HOT else d - 255
    return b << 24, (b + 1) << 24, 24


def dual_reduce(hist, rank, direct=None):
    """One u32 scan (or separate fields for a weighted wide-context control)."""
    if direct is not None:
        cold, hot = direct
    else:
        cold = [v & LOW for v in hist]
        hot = [v >> 16 for v in hist]
        assert sum(cold) + sum(hot) <= LOW
        assert sum(hist) == sum(cold) + (sum(hot) << 16)
    # Equivalent to summing the highest two aligned 32-bin waves and all eight waves.
    g, h = sum(cold[HOT:]), sum(hot)
    assert cold[HOT] == 0
    if g < rank <= g + h:
        d, r, m = find(hot, rank - g)
        return d + HOT, r, m
    b, r, m = find(cold, rank if rank <= g else rank - h)
    return b if b < HOT else b + 255, r, m


def emit(keys, n, lo, hi, budget, extra, full):
    """Simulate the CTA's 1,024 consecutive spans and one packed exclusive scan."""
    bs = n // 4 + int(not full)
    per = (n // 4 + 1 + T - 1) // T
    scan = 0
    ids = []
    for start in range(0, bs, per):
        gt = eq = 0
        for b in range(start, min(start + per, bs)):
            w = min(n - 4 * b, 4)
            if keys[b] >= hi:
                gt += w
            elif keys[b] >= lo:
                eq += w
        prior_gt, prior_eq = scan & 4095, scan >> 12
        pos = prior_gt + min(prior_eq, budget)
        assert pos == len(ids)
        scan += gt + (eq << 12)
        assert prior_gt + gt < 4096 and scan < (1 << 30)
        take = min(eq, max(0, budget - prior_eq))
        for b in range(start, min(start + per, bs)):
            w = min(n - 4 * b, 4)
            if keys[b] < lo:
                continue
            if keys[b] < hi:
                w = min(take, w)
                take -= w
            ids.extend(range(4 * b, 4 * b + w))
        assert not take
    if extra:
        ids.extend(range(n - extra, n))
    assert len(ids) == CAP
    return ids


def select(keys, n, arm):
    c = Counter(rows=1)
    if n <= CAP:
        c["bypass"] = 1
        return list(range(n)), c
    full = arm in FULL
    f, tail = divmod(n, 4)
    assert len(keys) == f + 1 <= 33792
    per = (f + T) // T
    a = [(k, 1 if full else min(4, n - b * 4), b) for b, k in enumerate(keys)
         if b < f or (not full and tail)]
    rank = 513 if full else CAP
    zoom = arm in ("zoom1", "hinge1", "skipH")
    first = True
    lo, hi, bits = 0, 1 << 32, 32
    checks = len(a)
    while True:
        splitting = first and arm in DUAL
        unpaired = first and arm == "wide512"
        direct = ([0] * 256, [0] * 256) if splitting and not full and n > LOW else None
        pair = not first and arm == "fork9" and bits >= 9
        s = max(0, bits - 8 - int(pair))
        residual = arm in ("hinge1", "skipH") and s == 1
        bins = 512 if unpaired else (256 if bits >= 8 else max(32, 1 << bits))
        groups = 16 if unpaired else 32
        hist = [0] * bins
        waves = set()
        omit = first and arm in ("skipH", "skipF")
        removed = 0
        tally = {} if first and arm in ("hinge1", "fork", "skipH", "skipF") else None
        for k, w, b in a:
            inc = w
            byte = k >> 24
            if omit and byte == HOT - 1:
                removed += 1
                continue
            if first and zoom:
                d = (0 if byte < 128 else byte - 127 if byte < HOT else
                     65 + ((k >> 17) & 127) if byte == HOT else byte)
            elif splitting:
                h = int(byte == HOT)
                d = (k >> 16) & 255 if h else byte
                inc <<= 16 * h
                if direct is not None:
                    direct[h][d] += w
            elif unpaired:
                d = byte + min(255, max(0, (k >> 16) - (HOT << 8)))
            elif pair:
                d = (k >> (s + 1)) & 255
                inc |= ((k >> s) & 1) << 16
            else:
                d = (k >> s) & ((1 << (bits - s)) - 1)
                if residual and not k & 1:
                    inc |= w << 18
            hist[d] = (hist[d] + inc) & WORD
            site = (b // (per * 32)) * per + b % per
            waves.add(site)
            if tally is not None:
                label = (site << 8) | d
                tally[label] = tally.get(label, 0) + 1
        if tally is not None:
            maxima = {}
            for label, count in tally.items():
                site = label >> 8
                maxima[site] = max(maxima.get(site, 0), count)
            c.update(first_word_peak_sum=sum(maxima.values()), first_sites=len(waves),
                     first_atomics=len(a) - removed)
        if omit:
            # Reinsert exactly one missing category. Upper hot rail at address 191 remains live.
            if full:
                total = sum(hist)
                absent = f - (total & LOW) - (total >> 16)
                assert absent == removed and not hist[HOT - 1] & LOW
                hist[HOT - 1] += absent
            else:
                assert not hist[64]
                hist[64] = n - sum(hist)
                assert hist[64] >= 0
        c.update(digits=1, checks=checks, atomics=len(a) - removed, wave_atomic_sites=len(waves),
                 histogram_words=groups * bins, cta_barriers=5 + int(unpaired))
        if direct is not None:
            c["split_folds"] += 1
        if splitting:
            d, rank, mass = dual_reduce(hist, rank, direct)
            lo, hi, bits = interval(d, False)
        elif unpaired or (first and zoom):
            d, rank, mass = find(hist, rank)
            lo, hi, bits = interval(d, zoom)
        else:
            mask = LOW if pair else (1 << 18) - 1 if residual else WORD
            d, rank, mass = find([x & mask for x in hist], rank)
            if pair:
                upper = hist[d] >> 16
                odd = rank <= upper
                if not odd:
                    rank -= upper
                mass = upper if odd else mass - upper
                d = 2 * d + int(odd)
            lo += d << s
            hi, bits = lo + (1 << s), s
            if residual and 4 < mass < (1 << 14) and mass != rank:
                zero = hist[d] >> 18
                one = mass - zero
                if rank <= one:
                    lo, mass = lo + 1, one
                else:
                    rank -= one
                    mass = zero
                hi, bits = lo + 1, 0
                c["residue_finishes"] += 1
        first = False
        if full:
            # If tail is still in the interval we cannot infer whether it beats P.
            tail_clear = not tail or keys[f] < lo or keys[f] >= hi
            if not bits or (tail_clear and (mass == 1 or
                                            (rank == 1 and tail == 3 and keys[f] >= hi))):
                x = tail if tail and keys[f] >= hi else 0
                budget = 4 * rank - 1 - x
                break
        elif not bits or (arm != "reg4" and (rank == mass or mass <= 4)):
            budget, x = rank, 0
            break
        a = [(k, w, b) for k, w, b in a if lo <= k < hi]
        assert sum(w for k, w, b in a) == mass
    c["cta_barriers"] += 6 if arm == "reg4" else 3
    c["output_scans"] = 2 if arm == "reg4" else 1
    return emit(keys, n, lo, hi, budget, x, full), c


def check(bits, n, arms=ARMS):
    keys = list(map(key, bits))
    expect = oracle(keys, n)
    out = {}
    for a in arms:
        ids, out[a] = select(keys, n, a)
        assert expect == ids, (a, n, bits[-5:], len(ids))
    return out


class RNG:
    def __init__(self, seed):
        self.x = seed

    def draw(self, bound):
        x = self.x
        x ^= (x << 13) & WORD
        x ^= x >> 17
        x ^= (x << 5) & WORD
        self.x = x
        return (x * bound) >> 32

def draw(rng, n, profile):
    def v():
        # A cheap, bounded, zero-centered proxy for each of four dot products.
        # No libm, model weights, or fitting the band on this corpus.
        x = sum(max(0, rng.draw(65536) + rng.draw(65536) - 65535) for _ in range(4))
        if profile == "eighths":
            x &= ~4095
        return x / (32768 if profile != "cold" else 128)
    row = [fbits(0.25 if profile == "equal" else v()) for _ in range(n // 4 + 1)]
    if n % 4:
        row[-1] = fbits(1e9)
    return row



def edges():
    s = (0, 0x80000000, 0x7fc12345, 0xff800000, 0x7f800000, 0x40000000, 0x40000001)
    checks = 0
    for n in (1, 29, 2048, 2049, 2050, 2051, 2052, 2053, 2054, 2055):
        check((list(s) * (n // 4 + 2))[:n // 4 + 1], n)
        checks += 1
    for pair in it.product((*s, 1, 0x80000001), repeat=2):
        for tail in range(4):
            row = [0x7f800000] * 510 + [pair[0], pair[0], pair[0], pair[1]]
            check(row, 2052 + tail, ("fork", "fork9", "skipF", "skipH"))
            checks += 1
    # Compare with a literal cell sort: the 513th full block may supply 0,1,2,3 cells.
    witnesses = []
    for mode, z in (("below", 0x3fffffff), ("tie", 0x40000000), ("above", 0x40000001)):
        for tail in (1, 2, 3):
            n = 2056 + tail
            row = [0x40000000, 0x40000000] + [0x40000002] * 512 + [z]
            keys = list(map(key, row))
            cell_sort = sorted(sorted(range(n), key=lambda i: keys[i // 4], reverse=True)[:CAP])
            assert oracle(keys, n) == cell_sort
            check(row, n)
            witnesses.append([mode, tail, sum(i < 4 for i in cell_sort), sum(i >= 2056 for i in cell_sort)])
            checks += 1
    bad = {}
    for name, n, bits in (
        ("negative", 32768, [0xbf800001, 0xbf800000]),
        ("cold_ulp", 32768, [0x3e800001, 0x3e800000]),
        ("all_ties", 131072, [0x3e800000]),
        ("omitted_only", 41003, [0x3f800000, 0x3f800001]),
        ("aliased_rails", 41987, [0x3f800000] * 60 + [0x40bf0000]),
        ("max_hot", 135167, [0x40000000]),
        ("wide_weight_carry", 131072, [0x3f800000] * 63 + [0x40000000]),
    ):
        row = (bits * ((n // 4 + 1) // len(bits) + 1))[:n // 4 + 1]
        bad[name] = {a: c["digits"] for a, c in check(row, n).items()}
        checks += 1
    # A wrong packed weighted implementation: 16,384 full blocks would wrap the low half.
    carried = ((16384 * 4) + (1 << 16))
    assert carried & LOW == 0 and carried >> 16 == 2
    assert bad["negative"]["hinge1"] == 5 and bad["negative"]["fork"] == 4
    assert all(bad[k]["fork"] <= 4 for k in bad)
    return dict(rows=checks, digits=bad, witnesses_mode_t_pivot_cells_tail_cells=witnesses,
                invalid_weighted_word_example=dict(actual=[65536, 1], decoded=[carried & LOW, carried >> 16]))


def study():
    profiles = {}
    scaling = {}
    for profile in ("continuous_proxy", "cold", "eighths", "equal"):
        all_rows = {a: Counter() for a in ARMS}
        for prompt in (29, 16384, 32768, 65536):
            prompt_rows = {a: Counter() for a in ARMS}
            bins = []
            for b in range(8):
                batch = {a: Counter() for a in ARMS}
                for off in (509, 510, 511, 512):
                    n = prompt + b * 1024 + off
                    r = check(draw(RNG(n * 677 + 13), n, profile), n)
                    for a, v in r.items():
                        batch[a].update(v)
                        prompt_rows[a].update(v)
                        all_rows[a].update(v)
                bins.append([batch[a]["digits"] for a in ARMS])
            if profile == "continuous_proxy":
                scaling[str(prompt)] = dict(sum=prompt_rows, bins_digits=bins)
        profiles[profile] = all_rows
    assert [profiles["continuous_proxy"][a]["digits"] for a in ARMS[:4]] == [480, 360, 274, 268]
    # Hinge1 and zoom1 use 32-bin floor for the last small digit, a strong control.
    return dict(arms=ARMS, proxies=profiles, by_prompt=scaling)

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


def histogram_ir(mode, per):
    """Per-lane fragment: contiguous precomputed order keys, one first-digit atomic per real key.
    No tail, scan, initialization, or cross-wave synchronization. Model dispatch, not HIP.
    """
    width = 512 if mode == "wide" else 256
    shift = 6 if width == 512 else 5
    lines = ['target triple = "amdgcn-amd-amdhsa"',
             "declare i32 @llvm.amdgcn.workitem.id.x()",
             "declare i32 @llvm.smin.i32(i32,i32)",
             "declare i32 @llvm.smax.i32(i32,i32)",
             "define amdgpu_kernel void @k(ptr addrspace(1) noalias readonly %p, ptr addrspace(3) noalias %h) #0 {",
             "%id = call i32 @llvm.amdgcn.workitem.id.x()",
             f"%row = lshr i32 %id, {shift}",
             f"%base = mul i32 %row, {width}",
             f"%start = mul i32 %id, {per}"]

    def e(op):
        reg = "%x" + str(len(lines))
        lines.append(reg + " = " + op)
        return reg

    raw = []
    for i in range(per):
        offset = e(f"add i32 %start, {i}")
        addr = e(f"getelementptr i32, ptr addrspace(1) %p, i32 {offset}")
        raw.append(e(f"load i32, ptr addrspace(1) {addr}, align 4"))
    for k in raw:
        b = e(f"lshr i32 {k}, 24")
        d, w = b, "4"
        if mode in ("fork", "skipF"):
            u = e(f"lshr i32 {k}, 16")
            r = e(f"and i32 {u}, 255")
            pred = e(f"icmp eq i32 {b}, {HOT}")
            d = e(f"select i1 {pred}, i32 {r}, i32 {b}")
            w = e(f"select i1 {pred}, i32 65536, i32 1")
        if mode == "zoom":
            # exception -> 0, low positive b-127, hot 65+sub, high positive b.
            low = e(f"sub i32 {b}, 127")
            pos = e(f"call i32 @llvm.smax.i32(i32 {low}, i32 0)")
            u = e(f"lshr i32 {k}, 17")
            r = e(f"and i32 {u}, 127")
            z = e(f"add i32 {r}, 65")
            pred = e(f"icmp eq i32 {b}, {HOT}")
            middle = e(f"select i1 {pred}, i32 {z}, i32 {pos}")
            high = e(f"icmp ugt i32 {b}, {HOT}")
            d = e(f"select i1 {high}, i32 {b}, i32 {middle}")
        if mode in ("zoom_opt", "skipH"):
            low = e(f"sub i32 {b}, 127")
            positive = e(f"call i32 @llvm.smax.i32(i32 {low}, i32 0)")
            u = e(f"lshr i32 {k}, 17")
            sub = e(f"sub i32 {u}, {HOT << 7}")
            nonneg = e(f"call i32 @llvm.smax.i32(i32 {sub}, i32 0)")
            delta = e(f"call i32 @llvm.smin.i32(i32 {nonneg}, i32 127)")
            d = e(f"add i32 {positive}, {delta}")
        if mode in ("wide", "adjacent"):
            u = e(f"lshr i32 {k}, 16")
            sub = e(f"sub i32 {u}, {HOT << 8}")
            nonneg = e(f"call i32 @llvm.smax.i32(i32 {sub}, i32 0)")
            delta = e(f"call i32 @llvm.smin.i32(i32 {nonneg}, i32 255)")
            d = e(f"add i32 {b}, {delta}")
        if mode == "adjacent":
            odd = e(f"and i32 {d}, 1")
            high = e(f"shl i32 {odd}, 16")
            w = e(f"or i32 {high}, 1")
            d = e(f"lshr i32 {d}, 1")
        index = e(f"add i32 %base, {d}")
        dest = e(f"getelementptr i32, ptr addrspace(3) %h, i32 {index}")
        if mode in ("skipF", "skipH"):
            work = e(f"icmp ne i32 {b}, {HOT - 1}")
            lines += [f"br i1 {work}, label %yes{k[1:]}, label %done{k[1:]}", f"yes{k[1:]}:"]
        e(f'atomicrmw add ptr addrspace(3) {dest}, i32 {w} syncscope("workgroup") monotonic, align 4')
        if mode in ("skipF", "skipH"):
            lines += [f"br label %done{k[1:]}", f"done{k[1:]}:"]
    lines += ["ret void", "}", 'attributes #0 = { "amdgpu-flat-work-group-size"="1024,1024" }']
    return ("\n".join(lines) + "\n").encode()


def llvm_results():
    L = C.CDLL("libLLVM-19.so")
    version = [C.c_uint() for _ in range(3)]
    L.LLVMGetVersion(*(C.byref(v) for v in version))
    results = {}
    for per in (5, 9, 11, 17, 33):
        d = {}
        for mode in ("byte", "zoom", "zoom_opt", "wide", "adjacent", "fork", "skipH", "skipF"):
            ir = histogram_ir(mode, per)
            listing = asm(ir)
            body = listing.split("k:\n")[1].split("s_endpgm")[0] + "s_endpgm"
            ops = [x.strip() for x in body.splitlines() if x.strip() and not x.strip().startswith((";", "."))]
            assert all(x.startswith(("s_", "v_", "ds_", "global_", "scratch_")) for x in ops)
            atom = sum(x.startswith("ds_add") for x in ops)
            assert atom == per
            meta = {x.strip().split(":")[0]: int(x.split(":")[1]) for x in listing.splitlines()
                    if x.strip().startswith((".vgpr_count:", ".sgpr_count:", ".private_segment_fixed_size:"))}
            d[mode] = dict(lines=len(ops), vopd=sum("::" in x for x in ops), atomics=atom,
                           valu_lines=sum(x.startswith("v_") for x in ops),
                           meta=meta, text_sha256=hashlib.sha256(code_section(asm(ir, True))).hexdigest())
        results[per] = d
    return {"compiler": ".".join(str(v.value) for v in version), "target": "gfx1101", "per": results}



def main():
    if not __debug__:
        raise SystemExit("run without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--llvm", action="store_true", help="emit fragment report, requires libLLVM-19.so")
    group.add_argument("--scores", type=Path, help="JSON list: n, fp32_bits, with the dummy final slot")
    args = ap.parse_args()
    if args.llvm:
        out = llvm_results()
    elif args.scores:
        rows = json.loads(args.scores.read_text())
        if not isinstance(rows, list) or not rows:
            raise ValueError("expected a non-empty list of score rows")
        out = {a: Counter() for a in ARMS}
        for r in rows:
            n, bits = r["n"], r["fp32_bits"]
            if type(n) is not int or n < 1 or not isinstance(bits, list) or not len(bits) == n // 4 + 1 <= 33792 \
                    or any(type(x) is not int or not 0 <= x <= WORD for x in bits):
                raise ValueError("bad row")
            for a, c in check(bits, n).items():
                out[a].update(c)
    else:
        out = dict(source=PIN, edge=edges(), study=study())
    print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
