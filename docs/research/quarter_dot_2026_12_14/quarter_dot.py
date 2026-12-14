#!/usr/bin/env python3
"""QuarterDot: lossless indexed Q6_K/Q4_0 head co-residency, CPU model only."""
import argparse
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path
import struct

BASE = "18c1f87115674b490938809b89a3766adad8c5b9"
T, D, N = 1680, 1152, 2048
V, J = 248320, 95324
RAW = 0xc0
MASK = (1 << 64) - 1
CASES = ("balanced", "flat3", "uneven", "selfcheck", "independent", "degenerate")



def check(condition, why):
    if not condition:
        raise ValueError(why)


def align(n, a=16):
    return (n+a-1)//a*a


class Rng:
    # engine/src/quant/selfcheck.cpp:36-44, make_weights_into lines 53-57,73
    def __init__(self, seed):
        self.s = (seed * 0x9e3779b97f4a7c15 + 0x1234567) & MASK

    def next(self):
        self.s ^= self.s >> 12
        self.s ^= (self.s << 25) & MASK
        self.s ^= self.s >> 27
        return ((self.s * 0x2545f4914f6cdd1d) & MASK) >> 32


def fp(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def p6(v, meta):
    """Encode 256 signed coefficients; append the original 16 scale bytes + half."""
    out = bytearray(192)
    for i, value in enumerate(v):
        u = value+32
        j, k, l = i//128, (i//32) % 4, i % 32
        out[j*64 + (k % 2)*32 + l] |= (u & 15) << (4*(k//2))
        out[128+j*32+l] |= (u >> 4) << (2*k)
    return bytes(out) + meta


def u6(blob):
    v = []
    for j, k, l in itertools.product(range(2), range(4), range(32)):
        low = blob[j*64+(k % 2)*32+l] >> (4*(k//2)) & 15
        high = blob[128+j*32+l] >> (2*k) & 3
        v.append((high << 4 | low)-32)
    return v


def draft(blob):
    """Scalar binary32 reference of dequant_q6_K followed by q4_0_ref."""
    out = bytearray()
    for k in range(0, T, 210):
        blk = blob[k:k+210]
        sc = struct.unpack_from("<16b", blk, 192)
        d = struct.unpack_from("<e", blk, 208)[0]
        check(-65504 <= d <= 65504, "nonfinite target scale")
        v = u6(blk)
        for j in range(0, 256, 32):
            x = [fp(fp(d*sc[i//16])*v[i]) for i in range(j, j+32)]
            peak = max(x, key=abs)
            scale = (peak if peak else 0.0)/-8
            inv = fp(1.0/scale) if scale else 0.0
            out += struct.pack("<e", scale)
            z = [min(15, int(fp(fp(a*inv)+8.5))) for a in x]
            out += bytes(lo | hi << 4 for lo, hi in zip(z, z[16:]))
    return bytes(out)


def pack4(blob, reverse=False):
    # Exact byte layout of mtp_q4_packed::pack_row; no requantization.
    out = bytearray(D)
    for k in range(64):
        g, b = divmod(k, 16)
        for pos, dest, n in ((18*k, 1024+2*(4*b+g), 2),
                             (18*k+2, 512*(g//2)+32*b+8*(g%2), 8),
                             (18*k+10, 512*(g//2)+32*b+16+8*(g%2), 8)):
            if reverse:
                pos, dest = dest, pos
            out[dest:dest+n] = blob[pos:pos+n]
    return bytes(out)


def u4(packed, sb):
    # Target reader derives the existing packed Q4 nibble by position.
    codes = []
    for i in range(256):
        g, b = divmod(sb*8+i//32, 16)
        h, e = divmod(i % 16, 8)
        pos = (32*(g//2) + 2*b + h)*16 + 8*(g%2) + e
        codes.append((packed[pos] >> (4*((i//16) % 2))) & 15)
    return codes


def possible(v, q, width):
    # Solve 4(v-C)+1 <= a*(D-8) <= 4(v+C), including the zero divisor.
    lo, hi, C = -32, 31, 1 << (width-1)
    for z, d in zip(v, q):
        x, y, t = 4*(z-C)+1, 4*(z+C), d-8
        if t < 0:
            x, y, t = -y, -x, -t
        if t == 0:
            if not x <= 0 <= y:
                return 1, 0
        else:
            lo, hi = max(lo, -((-x)//t)), min(hi, y//t)
        if lo > hi:
            return 1, 0
    return lo, hi


def choose(lo, hi, width, step):
    # Prefer coarse slopes when they fit. 5-bit a=0 is the raw sentinel.
    for st in (4, 2, 1):
        if st < step:
            break
        a = -((-lo)//st)*st
        if a == 0 and width == 5:
            a += st
        if a <= hi:
            return (width-2)*64 | (a & 63)
    return None


def params(meta):
    if meta == RAW:
        return 6, 0
    return 2 + (meta >> 6), ((meta & 63) ^ 32)-32


def direct(m, codes, eq, x):
    # m describes the group, eq is stored unsigned. No reconstructed v here.
    w, a = params(m)
    if w == 6:
        return sum((e-32)*xi for e, xi in zip(eq, x))
    wire = [4*e + ((-a*d) & 3) for e, d in zip(eq, codes)]
    check(max(wire) <= 127, "sdot4 overflow")
    z = a*sum(d*xi for d, xi in zip(codes, x))
    z += sum(b*xi for b, xi in zip(wire, x))
    z -= (8*a+4*(1 << (w-1)))*sum(x)
    check(z % 4 == 0 and abs(z) < (1 << 31), "non-integral/unsafe dot")
    return z//4


def encode_block(v, q, scales, compare):
    plan = []
    for j in range(0, 256, 16):
        u, d = v[j:j+16], q[j:j+16]
        choices = {}
        for w in range(2, 6):
            lo, hi = possible(u, d, w)
            for step in ((1, 2, 4) if compare else (1,)):
                m = choose(lo, hi, w, step)
                if m is not None:
                    choices.setdefault(step, m)
                    if step == 1:
                        choices[w+10] = m
            if not compare and 1 in choices:
                break
        plan.append(choices)
    ms = [r.get(1, RAW) for r in plan]
    widths = [params(m)[0] for m in ms]
    sizes = {"quarter": 34 + 2*sum(widths), "aligned_block": align(34 + 2*sum(widths))}
    if compare:
        for step, key in ((2, "half"), (4, "integer")):
            sizes[key] = 34 + 2*sum(params(r.get(step, RAW))[0] for r in plan)
        # Uniform w per superblock, fallback tag in the offset MSB.
        # Fixed w for a whole row saves the offset table, but one bad group
        # requires the whole row to fall back to its original Q6_K.
        fit = [w for w in range(2, 6) if all(w+10 in r for r in plan)]
        for w in (3, 4, 5):
            sizes["fixed"+str(w)] = 34 + 32*w if w in fit else 210
            sizes["row"+str(w)] = 34 + 32*w if w in fit else T
        sizes["block"] = min([210]+[34+32*w for w in fit])
    payload = bytearray(scales + bytes(ms))
    for g, (m, w) in enumerate(zip(ms, widths)):
        a = params(m)[1]
        r = 0
        for t in range(16):
            i = g*16+t
            e = v[i] - ((a*(q[i]-8)+3)//4) + (1 << (w-1))
            check(0 <= e < (1 << w), "bad slope")
            r |= e << (w*t)
        payload += r.to_bytes(2*w, "little")
    check(len(payload) == sizes["quarter"], "mis-sized block")
    return payload, sizes, ms


def verify_block(payload, q, v, xs, stats):
    decoded = []
    at = 34
    for g, m in enumerate(payload[18:34]):
        w, a = params(m)
        packed = int.from_bytes(payload[at:at+2*w], "little")
        at += 2*w
        e = [(packed >> (w*i)) & ((1 << w)-1) for i in range(16)]
        d = q[g*16:g*16+16]
        recon = [(a*(k-8)+3)//4+t-(1 << (w-1)) for k, t in zip(d, e)]
        decoded.extend(recon)
        # Q6KTraits's iqs pairs j and j+64, each on an aligned 4-lane slice.
        for j in range(0, 16, 4):
            b = g*16+j
            for x in xs:
                target = sum(z*y for z, y in zip(v[b:b+4], x[b:b+4]))
                check(direct(m, d[j:j+4], e[j:j+4], x[b:b+4]) == target, "dot")
            stats["dot4_checked"] += len(xs)
        stats["width"+str(w)] += 1
        stats["odd_a"] += a & 1
        stats["negative_a"] += a < 0
    check(decoded == v and at == len(payload), "group decode")
    return p6(decoded, payload[:18])


def trial(src, q4, rng, compare=True):
    check(len(src) == T and len(q4) == D, "invalid row size")
    pk = pack4(q4)
    check(pack4(pk, True) == q4, "draft bytes")
    stats = Counter()
    sizes = Counter()
    payload, offsets = bytearray(16), []
    X = [[rng.next() % 256 - 128 for _ in range(N)],
         [-128, 127, 127, -128]*(N//4), [127]*N]
    for sb in range(8):
        block = src[sb*210:sb*210+210]
        p, z, _ = encode_block(u6(block), u4(pk, sb), block[192:], compare)
        offsets.append(len(payload))
        payload += p
        sizes.update(z)
    struct.pack_into("<8H", payload, 0, *offsets)
    loc = list(struct.unpack_from("<8H", payload)) + [len(payload)]
    out = bytearray()
    for sb in range(8):
        start = sb*256
        b = payload[loc[sb]:loc[sb+1]]
        codes = u4(pk, sb)
        for i, code in enumerate(codes):
            j = sb*256+i
            check(code == (q4[18*(j//32)+2+j%16] >> (4*((j//16)%2)) & 15), "packed D")
        out += verify_block(b, codes, u6(src[210*sb:210*sb+210]),
                            [x[start:start+256] for x in X], stats)
    check(out == src and len(payload) == 16+sizes["quarter"], "target bytes")
    payload += bytes(align(len(payload))-len(payload))
    out_sizes = {k: min(v, T) if k.startswith("row") else align(v+16)
                 for k, v in sizes.items()}
    check(len(payload) == out_sizes["quarter"], "row alignment")
    return out_sizes, stats

def fixture(which, rng):
    if which == "selfcheck":
        src = bytearray(rng.next() & 255 for _ in range(T))
        for i in range(8):
            src[210*i+208:210*i+210] = b"\x00\x3c"
        return bytes(src), draft(src)
    src = bytearray()
    for i in range(8):
        d = (-1 if i%2 else 1) * (1+i%3)/4096
        sc = []
        for j in range(16):
            a = 64 + rng.next() % 48
            if which == "uneven" and j%2:
                a = rng.next() % 32
            sc.append(a * (1 if rng.next() & 1 else -1))
        v = [rng.next() % 64 - 32 for _ in range(256)]
        if which == "flat3":
            sc = [70]*16
            for j in range(16):
                v[16*j:16*j+3] = [-32, 26, 31]
        if which == "degenerate":
            sc = [0]*16
        src += p6(v, struct.pack("<16be", *sc, d))
    q = draft(src)
    if which == "independent":
        q = bytearray(q)
        for i in range(0, D, 18):
            q[i+2:i+18] = bytes(rng.next() & 255 for _ in range(16))
    return bytes(src), bytes(q)


def price(sizes, V, limit=None):
    # All-or-nothing directory. A compressed row additionally reads all 1024
    # draft code bytes once; the 128 draft scale bytes are not target inputs.
    overhead = 256 + align(8*V)
    gain, cost, kept = -overhead, overhead, 0
    for z in sorted(sizes):
        if z >= T:
            break
        extra = 1024+z-T
        if limit is not None and cost + extra > limit:
            break
        cost += extra
        gain += T-z
        kept += 1
    if gain <= 0:
        return dict(net_saved_B=0, extra_target_B=0, paired=0)
    return dict(net_saved_B=gain, extra_target_B=cost, paired=kept)


def study(rows, vocab, compare=True):
    samples, totals, rng = [], Counter(), Rng(8839)
    a, b = hashlib.sha256(), hashlib.sha256()
    for src, q4 in rows:
        size, stats = trial(src, q4, rng, compare)
        samples.append(size)
        totals.update(stats)
        a.update(src)
        b.update(q4)
    count = len(samples)
    check(0 < count <= vocab, "bad sample count")
    price_by = {}
    for key in samples[0]:
        payloads = [x[key] for x in samples]
        item = price(payloads, vocab)
        item["candidate_B_before_directory"] = sum(payloads)
        item["rows_not_smaller"] = sum(z >= T for z in payloads)
        price_by[key] = item
    base = vocab*T + count*D
    return dict(sample_rows=count, vocab=vocab, target_draft_B=base,
                directory_B=256+align(vocab*8),
                target_input_sha256=a.hexdigest(), draft_input_sha256=b.hexdigest(),
                candidates=price_by, checked_before_fallback=dict(totals),
                quarter_budget_10pct=price([s["quarter"] for s in samples],
                                          vocab, (vocab*T)//10))


def proof_checks():
    # All legal encoded values for one component and the 4 activation extremes.
    count = 0
    for m in range(256):
        w, a = params(m)
        for d, e in itertools.product(range(16), range(1 << w)):
            v = (a*(d-8)+3)//4 + e - (1 << (w-1))
            if not -32 <= v < 32:
                continue
            x = (-128, -1, 0, 127)
            for i in range(4):
                r = direct(m, [d]*4, [e]*4, [x[i], 0, 0, 0])
                check(r == v*x[i], "single-term proof")
                count += 1
    # Check all intervals and reserved slope behavior against exhaustive search.
    n = 0
    rng = Rng(991)
    for s in range(512):
        q = [rng.next() % 16 for _ in range(16)]
        A = rng.next() % 64-32
        v = [max(-32, min(31, (A*(d-8)+3)//4 + rng.next() % (1+s%9)-s%4)) for d in q]
        for w in range(2, 6):
            lo, hi = possible(v, q, w)
            C = 1 << (w-1)
            legal = [a for a in range(-32, 32)
                     if all(-C <= z-((a*(d-8)+3)//4) < C for z, d in zip(v, q))]
            check(list(range(lo, hi+1)) == legal, "wrong interval")
            for step in (4, 2, 1):
                m = choose(lo, hi, w, step)
                valid = [a for a in legal if a % step == 0 and (w, a) != (5, 0)]
                check((m is not None) == bool(valid) and
                      (m is None or params(m)[1] in valid), "slope selector")
                n += 1
    # Every subset, including all-raw with no directory, on small price problems.
    cases = 0
    for _ in range(12):
        z = [800+16*(rng.next() % 61) for _ in range(8)]
        for cap in range(0, 6800, 100):
            best = 0
            for flags in itertools.product((0, 1), repeat=8):
                gain = sum((T-c)*f for c, f in zip(z, flags)) - (256+8*8)
                if sum(flags)*1024-gain <= cap:
                    best = max(best, gain)
            check(best == price(z, 8, cap)["net_saved_B"], "nonoptimal admission")
            cases += 1
    # Negative controls: odd negative slope and Q8_1-wide sum misuse.
    # a=-3, D=9, v=0, w=2, e=2. Omitting (-aD mod 4) loses 3 for x=4.
    true_value = direct(61, [9]*4, [2]*4, [4, 0, 0, 0])
    no_phase = (-3*9*4 + 8*4 - (8*(-3)+8)*4)//4
    # a=16, D=8, v=0, w=2, e=2. x=(1,0,0,0), other 28 sum -1.
    true2 = direct(16, [8]*4, [2]*4, [1, 0, 0, 0])
    wrong_sum = (16*8 + 8 - (8*16+8)*0)//4
    check((true_value, no_phase, true2, wrong_sum) == (0, -3, 0, 34), "controls")
    return dict(legal_component_cases=count, interval_grid_checks=n,
                admission_exhaustive_cases=cases,
                no_phase=[true_value, no_phase], use_sum32=[true2, wrong_sum])


def read_gguf(f):
    # Only little-endian GGUF v3. Never create a dump or map model weights.
    end = f.seek(0, 2)
    f.seek(0)
    def take(n):
        check(0 <= n <= end-f.tell(), "short GGUF")
        b = f.read(n)
        check(len(b) == n, "short read")
        return b
    def jump(n):
        check(0 <= n <= end-f.tell(), "bad length")
        f.seek(n, 1)
    def num(fmt):
        return struct.unpack("<"+fmt, take(struct.calcsize("<"+fmt)))[0]
    def string():
        n = num("Q")
        check(n <= 65536, "key too long")
        return take(n)
    def skip(t, n=1):
        fixed = {0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8}
        if t in fixed:
            jump(fixed[t]*n)
        elif t == 8:
            for _ in range(n):
                jump(num("Q"))
        else:
            raise ValueError("unsupported metadata")
    check(take(4) == b"GGUF" and num("I") == 3, "need little-endian GGUF v3")
    nt, nk = num("Q"), num("Q")
    check(nt < 1000000 and nk < 1000000, "large header")
    a = 32
    for _ in range(nk):
        key, t = string(), num("I")
        if key == b"general.alignment":
            check(t == 4, "alignment tag")
            a = num("I")
            check(0 < a <= 65536 and a & (a-1) == 0, "bad alignment")
        elif t == 9:
            t, n = num("I"), num("Q")
            check(n <= 1000000000, "large array")
            skip(t, n)
        else:
            skip(t)
    found, offsets = [], []
    for _ in range(nt):
        name, nd = string(), num("I")
        check(1 <= nd <= 4, "bad rank")
        dims = tuple(num("Q") for _ in range(nd))
        typ, off = num("I"), num("Q")
        offsets.append(off)
        if name == b"output.weight":
            check(typ == 14 and nd == 2 and dims[0] == N, "need canonical 2048 Q6_K")
            found.append((off, dims[1]))
    check(len(found) == 1, "need unique output.weight in this file")
    off, v = found[0]
    at = align(f.tell(), a) + off
    check(off % a == 0 and 0 < v <= 1000000 and at+v*T <= end, "bad extent")
    check(sum(off <= t < off+v*T for t in offsets) == 1, "overlap")
    return at, v


def actual(args):
    check(args.ids.stat().st_size <= 4000000, "IDs too large")
    raw = args.ids.read_bytes()
    check(len(raw) % 4 == 0 and raw, "bad IDs")
    ids = [i for i, in struct.iter_unpack("<i", raw)]
    with args.gguf.open("rb") as f:
        at, n = read_gguf(f)
        check(len(ids) == len(set(ids)) and min(ids) >= 0 and max(ids) < n, "invalid IDs")
        if args.observed:
            check(args.observed.stat().st_size == D*len(ids), "canonical draft size")
        def pairs():
            d = args.observed.open("rb") if args.observed else None
            try:
                for i in ids:
                    f.seek(at+i*T)
                    row = f.read(T)
                    q = draft(row)
                    if d is not None:
                        check(q == d.read(D), "draft differs: do not pair")
                    yield row, q
            finally:
                if d is not None:
                    d.close()
        return dict(base=BASE, kind="local canonical Q6_K -> CPU Q4_0",
                    observed_match_required=bool(args.observed),
                    ids_sha256=hashlib.sha256(raw).hexdigest(),
                    study=study(pairs(), n, args.compare))


def example():
    # Algebraic envelopes. Uniform row sizes are *not* a model distribution.
    return {c:price([int(c)]*J, V) for c in (800, 944, 1056, 1168, 1296, 1424, 1552, 1680)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gguf", type=Path)
    p.add_argument("--ids", type=Path)
    p.add_argument("--observed", type=Path, help="optional canonical Q4_0 rows in ID order")
    p.add_argument("--compare", action="store_true", help="also evaluate alternatives on GGUF")
    a = p.parse_args()
    if a.gguf and a.ids:
        result = actual(a)
    elif any((a.gguf, a.ids, a.observed, a.compare)):
        p.error("--gguf and --ids are required together")
    else:
        result = dict(base=BASE, kind="deterministic CPU synthetic, no model/GPU",
                      checks=proof_checks(), uniform_size_envelopes=example(), workloads={})
        for k in CASES:
            r = Rng(20261214)
            result["workloads"][k] = study((fixture(k,r) for _ in range(32)), 84)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

