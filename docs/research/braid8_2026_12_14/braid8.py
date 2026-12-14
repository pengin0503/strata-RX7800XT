#!/usr/bin/env python3
"""Braid8: reference only. No model, accelerator, packages or network required."""
import argparse, hashlib, json, random, re, struct
from pathlib import Path

PIN = 'c686991c784846ce76b399b7e17a4d41d4b72a35'
GRID = '46e35f5a997efdee6c99ce57854c8a0d4f0ff8ca57e5e8a60c0793ea580acf5d'
HEADER = 'engine/third_party/strata-llama/ggml/src/ggml-common.h'
MASK = (1 << 32) - 1
SEED = 110103
R = range


def grid(path):
    if not path:
        path = next((p / HEADER for p in [Path.cwd(), *Path(__file__).resolve().parents]
                     if (p / HEADER).is_file()), None)
    if not path:  # Standalone geometry check. NOT the IQ3 table.
        return [bytes((4+8*(x&7), 4+8*((x>>3)&7), 4+8*(x>>6), 62))
                for x in R(256)], 'symbolic'
    h = Path(path).read_text().split('GGML_TABLE_BEGIN(uint32_t, iq3xxs_grid, 256)')[1]
    vals = re.findall(r'0x[0-9a-fA-F]+', h.split('GGML_TABLE_END()')[0])
    g = [int(v, 16).to_bytes(4, 'little') for v in vals]
    if hashlib.sha256(b''.join(g)).hexdigest() != GRID:
        raise ValueError('Unexpected codebook; inspect version before comparing')
    return g, GRID


def rho(i):
    return i ^ (1 + 2 * (i >> 5))


def packed(q):  # Four IQ3 indexes per u32. Apply only for route 1.
    return q ^ (0x01010101 | ((q >> 4) & 0x0e0e0e0e))


def views(a):
    return [(row, [256 + rho(x) for x in row]) for row in a]


def cost(v, mask, phase=32, merge=True):
    # Scalar dword read hypothesis, not measured cycles. A lane routes all 8 reads.
    peak = pairs = words = 0
    for start in R(0, len(v), phase):
        rows = [opts[(mask >> i) & 1] for i, opts in enumerate(v[start:start+phase], start)]
        for col in zip(*rows):
            bank = [0] * 32
            for addr in (set(col) if merge else col):
                b = addr & 31
                pairs += bank[b]
                bank[b] += 1
                words += 1
            peak += max(bank)
    return peak, pairs, words, mask.bit_count(), mask


def solve(v):
    # 4 adjacent 8-lane bundles, one bit each. 16 exhaustive choices.
    m = [sum(255 << (8*j) for j in R(4) if (i >> j) & 1) for i in R(16)]
    z = min(cost(v, x) for x in m)
    # A 4-byte sidecar permits 32 independent bits (2**32 masks).
    # Local search, not a global optimum. Try one fixed split as a second seed.
    s = min(z, cost(v, 0xaaaaaaaa))
    for sweep in R(2):
        prev = s
        for i in (R(32) if sweep == 0 else reversed(R(32))):
            s = min(s, cost(v, s[-1] ^ (1 << i)))
        if s == prev:
            break
    return z[-1], s[-1]


def guarded(v):
    # Connect lanes that share a word in ANY of the eight reads. Their joint
    # choice is necessary and sufficient to avoid *every* broadcast split.
    parts = [1 << i for i in R(32)]
    for col in zip(*(opt[0] for opt in v)):
        groups = {}
        for i, val in enumerate(col):
            groups[val] = groups.get(val, 0) | (1 << i)
        for group in groups.values():
            if group.bit_count() > 1:
                joint = sum(p for p in parts if p & group)
                parts = [p for p in parts if not p & group] + [joint]
    base = cost(v, 0)
    best = min(base, cost(v, MASK))
    for order in (parts, reversed(parts)):
        for flip in order:
            best = min(best, cost(v, best[-1] ^ flip))
    assert best[2] == base[2]
    m = best[-1]
    if best[0] >= base[0]:
        return 0
    for phase, merge in ((16, True), (8, True), (32, False)):
        if cost(v, m, phase, merge)[0] > cost(v, 0, phase, merge)[0]:
            return 0
    return m


def encode_d(bits, route):  # For Z only. Private representation, never touch GGUF.
    if not 0 <= bits < 0x7c00:
        raise ValueError('negative sign or nonfinite scale: reject Z')
    return bits | (route << 15)


def check_lanes(a, z, s, lut, rng):
    # Canonical little-endian 98-byte IQ3_XXS units, 4 blocks per wave.
    side = s.to_bytes(4, 'little')
    for b in R(4):
        d = rng.randrange(0x7c00)
        raw = struct.pack('<H', d) + bytes(x for r in a[8*b:8*b+8] for x in r) + rng.randbytes(32)
        zp = struct.pack('<H', encode_d(d, (z >> (8*b)) & 1)) + raw[2:]
        tagged = int.from_bytes(zp[:2], 'little')
        assert len(raw) == 98 and (tagged & 0x7fff) == d and zp[2:] == raw[2:]
        for g in R(8):
            lane = b*8 + g
            q0, q1 = struct.unpack_from('<II', raw, 2 + 8*g)
            aux = struct.unpack_from('<I', raw, 66 + 4*g)[0]
            signs = []
            for h in R(4):
                t = (aux >> (h*7)) & 127
                signs.extend([-1 if t & (1 << i) else 1 for i in R(7)])
                signs.append(-1 if t.bit_count() % 2 else 1)
            x = [rng.randrange(-128, 128) for _ in R(32)]
            origin = b''.join(lut[i] for i in a[lane])
            full = sum(w*y*sgn for w, y, sgn in zip(origin, x, signs))
            for bit, mask in ((tagged >> 15, z), ((side[b] >> g) & 1, s)):
                assert bit == ((mask >> lane) & 1)
                idx = struct.pack('<II', packed(q0), packed(q1)) if bit else struct.pack('<II', q0, q1)
                decoded = b''.join(lut[256*bit+i] for i in idx)
                assert decoded == origin
                dp4 = sum(sum(decoded[j]*x[j]*signs[j] for j in R(h, h+4)) for h in R(0, 32, 4))
                assert dp4 == full  # BEFORE format-specific integer postscale and FP32.


def synth(kind, rng):
    def item(i, j):
        if kind == 'uniform':
            return rng.randrange(256)
        if kind == 'hot':
            return rng.randrange(8) if rng.random() < .8 else rng.randrange(256)
        if kind == 'hot_bank':
            return 32*(i % 8) + j
        if kind == 'broadcast':
            return j
        if kind == 'striped':
            return i
        raise ValueError(kind)
    return [[item(i, j) for j in R(8)] for i in R(32)]


def rows(path, limit, sub16):
    # Read a raw contiguous matrix of K=2048 IQ3_XXS rows, not a GGUF file.
    with open(path, 'rb') as f:
        for _ in R((limit+3)//4):
            buf = f.read(2*8*98)
            if not buf:
                return
            if len(buf) != 2*8*98:
                raise ValueError('Need complete pairs of raw IQ3 rows')
            chunks = [buf[o:o+98] for o in R(0, len(buf), 98)]
            for j in R(4):
                ids = [2*j, 2*j+1, 8+2*j, 9+2*j] if sub16 else R(4*j, 4*j+4)
                yield ([list(chunks[k][2+8*t:10+8*t]) for k in ids for t in R(8)],
                       all(int.from_bytes(chunks[k][:2], 'little') < 0x7c00 for k in ids))


def run(seq, limit, rng, lut):
    keys = ['base', 'global_rho', 'fixed_odd', 'Z', 'S', 'G']
    sums = {k: [0]*6 for k in keys}
    n = invalid = regress16 = regress8 = 0
    for a, eligible in seq:
        v = views(a)
        z, s = solve(v)
        if not eligible:
            invalid += 1
            z = 0
        check_lanes(a, z, s, lut, rng)
        gm = guarded(v)
        check_lanes(a, z, gm, lut, rng)
        masks = (0, MASK, 0xaaaaaaaa, z, s, gm)
        for k, m in zip(keys, masks):
            p, _, w, _, _ = cost(v, m)
            c16, c8 = cost(v, m, 16)[0], cost(v, m, 8)[0]
            no_bcast = cost(v, m, 32, False)[0]
            if k == 'base':
                ref, ref16, ref8, ref_words, ref_no = p, c16, c8, w, no_bcast
            if k == 'G':
                assert p <= ref and c16 <= ref16 and c8 <= ref8 and w == ref_words and no_bcast <= ref_no
            if k == 'S':
                regress16 += c16 > ref16
                regress8 += c8 > ref8
                assert p <= ref
            sums[k] = [x+y for x, y in zip(sums[k], (p, w, c16, c8, no_bcast, int(p < ref)))]
        n += 1
        if n == limit:
            break
    if not n:
        raise ValueError('No waves')
    return dict(waves=n, Z_ineligible_waves=invalid, S_regress16=regress16, S_regress8=regress8,
                totals=sums, G_proxy_drop_pct=round(100*(1-sums['G'][0]/sums['base'][0]), 3),
                S_proxy_drop_pct=round(100*(1-sums['S'][0]/sums['base'][0]), 3))


def main():
    if not __debug__:
        raise RuntimeError('Do not run with -O')
    ap = argparse.ArgumentParser()
    ap.add_argument('--header')
    ap.add_argument('--raw-rows')
    ap.add_argument('--waves', type=int, default=128)
    args = ap.parse_args()
    if args.waves < 1:
        ap.error('waves must be positive')
    g, digest = grid(args.header)
    lut = g + [g[rho(i)] for i in R(256)]
    for i in R(256):
        assert rho(rho(i)) == i and lut[256+rho(i)] == g[i]
        for j in R(4):
            assert packed(i << (8*j)).to_bytes(4, 'little')[j] == rho(i)
    for d in R(0x10000):
        try:
            assert (encode_d(d, 1) & 0x7fff) == d < 0x7c00
        except ValueError:
            assert d >= 0x7c00
    witness = views([[0]*8, [32, 34, 1, 0, 0, 0, 0, 0]])
    coupled = min(cost(witness, m)[0] for m in R(4))
    free = sum(min(cost(views([[0], [i]]), m)[0] for m in R(4)) for i in [32,34,1,0,0,0,0,0])
    assert (coupled, free) == (9, 8)
    out = dict(source=PIN, grid_sha256=digest, seed=SEED, device='CPU reference, NOT GPU time',
               witness={'one_mask': coupled, 'independent_per_read': free},
               fields=['sum_peak32','distinct_words','sum_peak16','sum_peak8','peak32_no_broadcast','wins32'])
    rng, check = random.Random(SEED), random.Random(SEED+1)
    cases = {}
    for kind in ('uniform', 'hot', 'hot_bank', 'broadcast', 'striped'):
        n = args.waves if kind in ('uniform', 'hot') else 1
        cases[kind] = run(((synth(kind, rng), True) for _ in R(n)), n, check, lut)
    if args.raw_rows:
        for sub in (False, True):
            cases['raw_sub16' if sub else 'raw_full'] = run(
                rows(args.raw_rows, args.waves, sub), args.waves, check, lut)
    out['cases'] = cases
    out['lane_decode_and_int_checks'] = sum(x['waves'] for x in cases.values()) * 32 * 4
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
