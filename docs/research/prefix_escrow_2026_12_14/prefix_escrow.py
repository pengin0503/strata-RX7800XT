#!/usr/bin/env python3
"""PrefixEscrow: exact scheduling accounting and finite arithmetic reference."""
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
import argparse, hashlib, json, math, random, re

REV = "9fc7b6b60ebbeb4a9f5815909fcdd0b3ef343f67"
SUMMARY = "bench-results/step4_drafter_ab/summary.json"
DIGEST = "7a36790a280c37ab56fa69ae4db3d118314bd15d19eea08a7115297a55d6f7e8"
# Windows IQ3_S MTP-only, NOT a Swift run. Rounds, drafted, accepted drafts.
COUNTS = {"ja": (137, 272, 119), "code": (102, 202, 156)}
H, B, CAP = 3, 3, 6
STATE = 30 * 32 * 128 * 128 * 4
RECORD = 30 * (128 * (16 + 32) + 2 * 32) * 4


def choose(h, credit, forecast, guard=True):
    if guard and credit < h + 1:
        return 1
    return min(forecast, H + 1 - h)


def advance(h, credit, p, a):
    assert 1 <= p <= 3 and 1 <= a <= 3 and h+p-1 <= H
    due = a-p if a >= p else h+a
    gain = a-1-due
    assert 0 <= due <= H and gain == (p-1 if a >= p else -h-1)
    return due, min(CAP, credit+gain), gain


def replay(trace, mode):
    """Each entry: (actual kept inputs including root, optional ex-ante forecast)."""
    h, credit, last = 0, B, 1
    gain = minimum = debt_sum = peak = drafted_kept = miss = 0
    hist = Counter()
    for a, f in trace:
        forecast = {"root": 1, "fixed3": 3, "last": last, "escrow": last,
                    "external": f, "unsecured": f}[mode]
        guard = mode in ("escrow", "external")
        p = choose(h, credit, forecast, guard)
        hist[p] += 1
        miss += a < p
        debt_sum += h
        h, credit, g = advance(h, credit, p, a)
        gain += g
        minimum = min(minimum, gain)
        peak = max(peak, h)
        drafted_kept += a-1
        assert debt_sum+h == drafted_kept-gain
        if guard:
            assert credit >= 0 and gain >= -B
        last = a
    return dict(pivots=[hist[i] for i in (1, 2, 3)], misses=miss, peak_pending=peak,
                extra_updates_including_drain=debt_sum+h, gain_vs_root=gain,
                worst_prefix_gain_vs_root=minimum, final_pending=h,
                matrix_passes_including_drain=2*len(trace)+2*int(h > 0))


def compare(trace):
    n, accepted = len(trace), sum(a for a, _ in trace)
    d = {m: replay(trace, m) for m in ("root", "fixed3", "last", "escrow", "external", "unsecured")}
    return dict(rounds=n, accepted_rows=accepted, native_matrix_passes=3*n,
                native_extra_updates=accepted, delayed_p0_extra_updates=accepted,
                delayed_p0_matrix_passes=2*n+2, policies=d)


def bounds(rounds, ndraft, accepted):
    """All orders, T=1..3, a=1..T. Short rounds flush then use native.
    State: drafts still to accept, unused shortfall, pending, wallet, previous a.
    Keep exact extrema, not a guessed order or an iid approximation.
    """
    gap = 2*rounds-ndraft
    assert 0 <= gap <= 2 and 0 <= accepted <= ndraft
    @lru_cache(None)
    def edges(h, c, last):
        p = choose(h, c, last)
        ans = []
        for t in (1, 2, 3):
            for a in range(1, t+1):
                if t == 3:
                    h2, c2, g = advance(h, c, p, a)
                    ans.append((a-1, 0, h2, c2, a, g))
                else:
                    ans.append((a-1, 3-t, 0, c, 1, 0))
        return ans
    states = {(accepted, gap, 0, B, 1): (0, 0)}
    for left in range(rounds-1, -1, -1):
        nxt = {}
        for (d, e, h, c, last), (lo, hi) in states.items():
            for used, deficit, h2, c2, last2, g in edges(h, c, last):
                de, ee = d-used, e-deficit
                if ee < 0 or de < 0 or de > 2*left-ee:
                    continue
                key = (de, ee, h2, c2, last2)
                low, high = lo+g, hi+g
                old = nxt.get(key)
                if old is not None:
                    low, high = min(old[0], low), max(old[1], high)
                nxt[key] = (low, high)
        states = nxt
    assert states and all(e == d == 0 for d, e, *_ in states)
    return [min(z[0] for z in states.values()), max(z[1] for z in states.values())]


def verify_bounds():
    # Independent brute force, including a single T=1 or two T=2 boundaries.
    cases = [(t, a) for t in (1, 2, 3) for a in range(1, t+1)]
    vals = {}
    for path in product(cases, repeat=4):
        drafts = sum(t-1 for t, a in path)
        if drafts < 6:
            continue
        h, credit, prev, actual, root = 0, B, 1, 0, 0
        for t, a in path:
            actual += h
            if t < 3:
                h, prev = 0, 1
                continue
            p = choose(h, credit, prev)
            bill = a-p if p <= a else h+a
            credit = min(CAP, credit+a-1-bill)
            root += a-1
            h, prev = bill, a
        k = (4, drafts, sum(a-1 for t, a in path))
        vals.setdefault(k, []).append(root-actual-h)
    for k, data in vals.items():
        assert [min(data), max(data)] == bounds(*k)
    return dict(ordered_paths=sum(map(len, vals.values())), aggregate_bins=len(vals))


# Exact finite binary32 round-to-nearest-even on a common quantum 2^-149.
# Signed zero is collapsed. No infinities, NaNs, GPU FTZ, or exp approximation.
ONE = 1 << 149


def rnd(x, shift=0):
    mag = abs(x)
    drop = max(0, mag.bit_length()-shift-24)
    q, rem = divmod(mag, 1 << (shift+drop))
    cmp = 2*rem - (1 << (shift+drop))
    q += cmp > 0 or (cmp == 0 and (q & 1))
    y = q << drop
    assert y.bit_length() <= 277
    return -y if x < 0 else y


def mul(a, b):
    return rnd(a*b, 149)


def fma(a, b, c):
    return rnd(a*b+(c << 149), 149)


def dot(x, y):
    total = 0
    for i in range(0, 128, 32):
        local = 0
        for j in range(i, i+32):
            local = fma(x[j], y[j], local)
        total = rnd(total+local)
    return total


def arithmetic():
    # One 128-row state column. g is a post-exp input. delta uses a split mul/sub.
    rng = random.Random(97001101)
    def vec():
        return tuple(rng.randrange(-16, 17)*(ONE >> 7) for _ in range(128))
    rows = [(vec(), vec(), rng.randrange(-30, 31)*(ONE >> 5),
             rng.randrange(24, 33)*(ONE >> 5), rng.randrange(1, 16)*(ONE >> 4))
            for _ in range(12)]
    initial = vec()

    @lru_cache(None)
    def step(s, idx):
        k, q, v, g, beta = rows[idx]
        delta = mul(rnd(v-mul(g, dot(s, k))), beta)
        new = tuple(fma(g, old, mul(key, delta)) for old, key in zip(s, k))
        return new, dot(new, q)

    def fold(base, buf):
        for row in buf:
            base = step(base, row)[0]
        return base

    # All allowable (pivot, keep) combinations across four consecutive windows.
    stats = Counter()
    def walk(level, base, buf, committed, spent):
        assert fold(base, buf) == committed
        stats["logical_state_checks"] += 1
        if level == 4:
            stats["paths"] += 1
            return
        ids = tuple(range(3*level, 3*level+3))
        end = committed
        expected = []
        for row in ids:
            end, score = step(end, row)
            expected.append(score)
        for p in range(1, min(3, H+1-len(buf))+1):
            # The candidate and all outputs are produced BEFORE a is available.
            z = fold(base, buf)
            outputs = []
            for j, row in enumerate(ids, 1):
                z, score = step(z, row)
                outputs.append(score)
                if j == p:
                    scratch = z
            assert outputs == expected
            stats["raw_column_scores"] += 3
            # Abort must preserve the prior checkpoint + suffix, even for p=1.
            assert fold(base, buf) == committed
            stats["aborts"] += 1
            for a in (1, 2, 3):
                if a >= p:
                    b2, u2 = scratch, ids[p:a]
                else:
                    b2, u2 = base, buf+ids[:a]
                    stats["overshoots"] += 1
                due, _, gain = advance(len(buf), 0, p, a)
                assert len(u2) == due
                root_work, replay_work, saved = spent
                nxt = (root_work+a-1, replay_work+len(buf), saved+gain)
                assert nxt[0]-nxt[1]-len(u2) == nxt[2]
                truth = fold(committed, ids[:a])
                walk(level+1, b2, u2, truth, nxt)
    walk(0, initial, (), initial, (0, 0, 0))
    # Negative controls: use an overshot candidate, drop already accepted history,
    # or let the compiler contract a split product/subtraction.
    assert fold(initial, (0, 1, 2)) != fold(initial, (0,))
    assert fold(initial, (3,)) != fold(initial, (0, 3))
    u, v = ONE+(ONE >> 23), ONE-(ONE >> 23)
    assert rnd(mul(u, v)-ONE) == 0 and fma(u, v, -ONE) == -(ONE >> 46)
    return dict(**stats, negative_controls_caught=3, unique_column_steps=step.cache_info().misses)


def historical(path):
    if path:
        raw = Path(path).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == DIGEST
        observed = json.loads(raw)["mtp_only"]
        for name, counts in COUNTS.items():
            entry = observed[name]
            r = int(re.search(r"(\d+) rounds of 3", entry["speculation_line"])[1])
            assert counts == (r, entry["drafted"], entry["accepted"])
    cases = {}
    for name, (r, d, k) in COUNTS.items():
        assert 2*r-d == 2 and 2 <= k <= 2*(r-2)
        cases[name] = dict(rounds=r, drafts=d, accepted_drafts=k,
                           T3_rounds=[r-2, r-1], T3_accepted_drafts=[k-2, k],
                           extra_updates_saved_by_root_vs_native=[r-2, r-1],
                           any_short_placement_gain_bounds=bounds(r, d, k),
                           first_T1_then_T3=dict(T3_rounds=r-1, extra_updates_native=r-1+k,
                               extra_updates_root=k, escrow_gain_vs_root_bounds=bounds(r-1, d, k)))
    return cases


def cli_trace(path):
    # The single-slot, non-serve STRATA_SPEC_TRACE has columns T a sfx ms p1 p2.
    # a counts accepted *drafts*. Neither a nor elapsed time drives the current forecast.
    tr = []
    for line in Path(path).read_text().splitlines():
        t, a, sfx, ms, p1, p2 = line.split()
        if int(t) != 3 or int(sfx) or int(a) not in (0, 1, 2):
            raise ValueError("Expected one contiguous T=3, suffix-free CLI trace")
        x, y = float(p1), float(p2)
        if not (math.isfinite(float(ms)) and float(ms) >= 0 and 0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError("Expected finite duration and draft probabilities in [0,1]")
        # An illustrative cue, NOT an estimated probability of acceptance.
        forecast = 3 if x*y >= .70 else 2 if x >= .65 else 1
        tr.append((int(a)+1, forecast))
    if not tr:
        raise ValueError("Empty CLI trace")
    return tr


def main():
    if not __debug__:
        raise RuntimeError("Assertions required; do not use -O")
    arg = argparse.ArgumentParser()
    arg.add_argument("--summary", help="cross-check pinned Windows IQ3_S summary")
    arg.add_argument("--trace", help="JSON array of [a, forecast], contiguous T=3 only")
    arg.add_argument("--native", help="one CLI STRATA_SPEC_TRACE file; timed T=3 MTP rows only")
    args = arg.parse_args()
    tests = {
        "full": [(3, 3)] * 96, "root_only": [(1, 3)] * 96,
        "alternating": [(3, 1), (1, 3)] * 48,
        "clustered": [(3, 3)]*48 + [(1, 1)]*48,
        "collapse": [(3, 3)]*20 + [(1, 3)]*76,
    }
    if args.trace:
        tr = json.loads(Path(args.trace).read_text())
        if not isinstance(tr, list) or not tr or not all(
                isinstance(row, list) and len(row) == 2 and
                all(type(i) is int and i in (1, 2, 3) for i in row) for row in tr):
            raise ValueError("Expected a nonempty array of T=3 [kept, ex-ante forecast] pairs")
        tests["trace"] = tr
    if args.native:
        tests["CLI"] = cli_trace(args.native)
    out = dict(source=REV, kind="CPU reference, not a timing or a Swift trace",
               summary_sha256=DIGEST, H=H, initial_credit=B, credit_cap=CAP,
               state_bytes=STATE, compact_pending_record_bytes=RECORD,
               arithmetic=arithmetic(), dp_crosscheck=verify_bounds(),
               windows_iq3s_conditional_bounds=historical(args.summary),
               sequences={k: compare(v) for k, v in tests.items()})
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
