#!/usr/bin/env python3
"""Hinge4 + LayerLoan. Deterministic CPU checks, not a hardware performance tool.
Python 3.10+, standard library, uses the repository's pinned TwinCut v1 reference.
"""
import argparse
from collections import Counter
import hashlib
import itertools as it
import json
from pathlib import Path
import struct
from types import ModuleType

PIN = "628b6afbe97814b9b2b3fc89d27f1ec926f965c0"
TWIN_SHA = "5e1fe7bdcade59139b453df5a3d034173cd44ab83b78f1f65d04d8e5859e4599"
CAP, BASE, MAXU, B = 2051, 1024, 1540, 4224
SIGN, WORD, MASK = 1 << 31, (1 << 32) - 1, (1 << 18) - 1
HOT = 64   # top byte of positive FP32 [2,8); never tuned from the test rows
ARMS = ("reg4", "early", "zoom1", "hinge1", "zoom2", "hinge2")


def twin(path):
    # Reuse the exact published control rather than reimplementing its scheduling heuristic.
    source = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(source).hexdigest() != TWIN_SHA:
        raise ValueError("expected the unmodified repository TwinCut v1")
    mod = ModuleType("twin_control")
    exec(compile(source, str(path), "exec"), mod.__dict__)
    return mod


def fbits(f):
    return struct.unpack("<I", struct.pack("<f", f))[0]


def order(bits):
    # order_key under IEEE RN, NaN last, +/-zero tied. Same key producer required on device.
    mag = bits & (SIGN - 1)
    if mag > 0x7f800000:
        return 0
    if not mag:
        return SIGN
    return WORD ^ bits if bits & SIGN else SIGN | bits


def oracle(keys, n, width):
    # Stable full descending sort, take weighted rank, then restore chronological order.
    remaining, ids = width, []
    for b in sorted(range(len(keys)), key=keys.__getitem__, reverse=True):
        w = min(4, n - b * 4, remaining)
        ids.extend(range(4 * b, 4 * b + w))
        remaining -= w
        if not remaining:
            break
    assert not remaining
    return sorted(ids)


def zoom(k, hot_bytes):
    if k < SIGN:
        return 0
    b = (k >> 24) - 128
    if b < HOT:
        return b + 1
    if b >= HOT + hot_bytes:
        return 1 + b + 128 - hot_bytes
    return 1 + HOT + ((k - SIGN - (HOT << 24)) >> (16 + hot_bytes))


def invert(d, hot_bytes):
    if not d:
        return 0, 32  # special bucket: restart ordinary suffix on order_key[31:0]
    b = d - 1
    if HOT <= b < HOT + 128:
        s = 16 + hot_bytes
        return SIGN + (HOT << 24) + ((b - HOT) << s), s
    return SIGN + ((b if b < HOT else b - 128 + hot_bytes) << 24), 24


def descend(counts, wanted):
    for d in range(len(counts) - 1, -1, -1):
        if counts[d] >= wanted:
            return d, wanted
        wanted -= counts[d]
    raise AssertionError("invalid rank")


def radix(keys, n, width, arm):
    assert arm in ARMS and 0 < width <= n and len(keys) == n // 4 + 1 <= 33792
    if width == n:
        return list(range(n)), Counter(rows=1, bypass=1)
    hot = int(arm[-1]) if arm[:1] in ("h", "z") else 0
    first = bool(hot)
    packed = arm.startswith("hinge")
    active = [(k, min(4, n - b * 4)) for b, k in enumerate(keys) if 4 * b < n]
    lo, bits, need = 0, 32, width
    costs = Counter(rows=1)
    while bits:
        costs.update(digits=1, atomics=len(active))
        hist = [0] * 256
        s = max(0, bits - 8)
        # With 1 or 2 low bits after this digit, fold one or three small residue counts.
        use = packed and 1 <= s <= 2
        if use:
            costs.update(packed_updates=len(active))
        for k, w in active:
            d = zoom(k, hot) if first else (k >> s) & 255
            inc = w
            if use:
                rem = k & ((1 << s) - 1)
                if rem < (1 << s) - 1:
                    inc |= w << (18 + (14 if s == 1 else 4) * rem)
            hist[d] = (hist[d] + inc) & WORD
        chosen, need = descend([x & MASK for x in hist], need)
        mass = hist[chosen] & MASK
        if first:
            lo, bits = invert(chosen, hot)
            first = False
            costs.update(["special" if bits == 32 else "hot_bin" if bits < 24 else "cold_bin"])
        else:
            lo |= chosen << s
            bits = s
        if arm != "reg4" and (mass == need or mass <= 4):
            costs["early"] += 1
            break
        if use:
            field = 14 if s == 1 else 4
            if mass < (1 << field):
                low = [(hist[chosen] >> (18 + field * j)) & ((1 << field) - 1)
                       for j in range((1 << s) - 1)]
                low.append(mass - sum(low))
                assert min(low) >= 0
                last, need = descend(low, need)
                lo |= last
                bits = 0
                costs["certified"] += 1
                break
            costs["crowded"] += 1
        # Logical filtering only. A register kernel still tests every lane on each digit.
        bound = SIGN if bits == 32 else lo + (1 << bits)
        active = [(k, w) for k, w in active if lo <= k < bound]
        assert sum(w for _, w in active) == mass
    # For special bucket 0, an early exit would incorrectly group all positives too.
    # Clamp the exact interval to the negative/NaN group in that one case.
    upper = SIGN if bits == 32 and costs["special"] else lo + (1 << bits)
    out = []
    for b, k in enumerate(keys):
        w = min(4, n - b * 4)
        take = w if k >= upper else min(w, need) if k >= lo else 0
        if lo <= k < upper:
            need -= take
        out.extend(range(4 * b, 4 * b + take))
    assert len(out) == width and not need
    costs["weight_checks"] = costs["digits"] * (n // 4 + (n % 4 != 0))
    return out, costs


def check(scores, n, width, arms=ARMS):
    keys = list(map(order, scores))
    expect = oracle(keys, n, width)
    result = {}
    for arm in arms:
        got, result[arm] = radix(keys, n, width, arm)
        assert expect == got, (arm, n, width)
    return result


def edge_checks():
    # Test both ends of every hot/cold bin, including the exceptional bucket.
    boundaries = 0
    for hot in (1, 2):
        last = -1
        for d in range(257 - hot):
            lo, s = invert(d, hot)
            upper = SIGN if not d else lo + (1 << s)
            assert last + 1 == lo and zoom(lo, hot) == zoom(upper - 1, hot) == d
            last = upper - 1
            boundaries += 2
        assert last == WORD
    # Exact ties, overflow, denormals, negative and NaN-containing keys.
    tests = 0
    for tup in it.product((0x80000000, 0xffc00001, 0x7f800000, 0x40000000,
                           0x40000003, 0xff800000), repeat=3):
        for n in range(8, 12):
            for w in range(1, n + 1):
                check(tup, n, w, ("hinge1", "hinge2"))
                tests += 1
    mixed = [0x80000000, 0, 1, SIGN + 1, 0x7f800000, 0xff800000,
             0x7fc00000, 0x7fffffff, 0x40000001, 0x40000003, 0x40000002, 0x40000000]
    for k in range(1, 47):
        check(mixed, 47, k)
        tests += 1
    examples = {}
    for name, vals, w in [
        ("residues", [0x40000001, 0x40000003, 0x40000002, 0], 5),
        ("crowd2", [0x40000000] * 5, 3),
        ("crowd1", [0x40000000] * 4097, 2051),
        ("negative_threshold", [0xbf800000, 0xbf800001, 0xbf800002, 0], 3),
        ("max_capacity", [0x40000000] * 33792, 2051)]:
        r = check(vals, 4 * (len(vals) - 1), w)
        examples[name] = {a: [c["digits"], c["certified"], c["crowded"]] for a, c in r.items()}
    assert examples["negative_threshold"]["hinge1"][0] == 5
    assert examples["crowd1"]["hinge1"][-1] == examples["crowd2"]["hinge2"][-1] == 1
    return dict(zoom_endpoints=boundaries, tiny_rank_tests=tests,
                example_columns=["digits", "residue_finish", "crowd_fallback"], examples=examples)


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


def selectors(t):
    summary = {}
    for profile in ("continuous_proxy", "cold", "eighths", "equal"):
        acc = {a: Counter() for a in ARMS}
        bins = []
        for prompt in (29, 16384, 32768, 65536):
            bybin = []
            for j in range(8):
                batch = {a: Counter() for a in ARMS}
                for off in (509, 510, 511, 512):
                    n = prompt + j * 1024 + off
                    r = check(draw(t.RNG(n * 677 + 13), n, profile), n, min(n, CAP))
                    for arm, c in r.items():
                        acc[arm].update(c)
                        batch[arm].update(c)
                bybin.append([batch[arm]["digits"] for arm in ARMS])
            if profile == "continuous_proxy":
                bins.append(dict(prompt=prompt, digits_four_probes=bybin))
        for arm, c in acc.items():
            c["cta_digit_barriers"] = c["digits"] * 5
            c["saving_vs_early_digits"] = acc["early"]["digits"] - c["digits"]
        summary[profile] = dict(arms=acc, **(dict(bin_order=ARMS, bins=bins) if bins else {}))
    return summary


def loan(rows, live, cached, *, hard=(), layer=3, epoch=1, version=8,
         slots=BASE, budget=MAXU - BASE, trace=True):
    """One serial layer. Keys tag (version, layer, page, head, cell) not FP attention.
    A model placement, not a simulation of native CLOCK or hardware copy/overlap.
    """
    h, fixed = set(cached), set(hard)
    if not (len(rows) == len(live) == 3 and live == list(range(live[0], live[0] + 3))
            and not fixed & h and slots >= BASE and len(h) <= slots and 0 <= layer < 10):
        raise ValueError("bad geometry or alias")
    allpages = set()
    for row, n in zip(rows, live):
        if (len(row) != min(CAP, n) or row != sorted(set(row)) or not row
                or not 0 <= row[0] <= row[-1] < n):
            raise ValueError("bad chronology")
        blocks = Counter(i // 4 for i in row)
        tail = n // 4
        if (blocks.get(tail, 0) not in (0, n % 4) or
                sum(c < 4 for p, c in blocks.items() if p != tail) > 1):
            raise ValueError("not a full-block selection plus one last cut")
        row_set = set(row)
        for p, w in blocks.items():
            if not all(p * 4 + j in row_set for j in range(w)):
                raise AssertionError
        allpages.update(blocks)
    u = allpages - fixed
    m = u - h
    excess = max(0, len(u) - slots)
    if len(u) > MAXU or excess > budget:
        raise ValueError("insufficient ordinary or loan capacity")
    # Same K/V/scale subarrays in a common layout; slot IDs remain layer relative.
    # Hard slots have their own persistent subrange beyond the ordinary slots.
    pitch = slots + len(fixed)
    start = layer * pitch
    scratch = 10 * pitch - start
    table = {p: s for s, p in enumerate(sorted(h))}
    table.update({p: slots + j for j, p in enumerate(sorted(fixed))})
    old = {s: p for p, s in table.items()}
    free = [s for s in range(slots) if s not in old or old[s] not in u]
    temp = list(range(scratch, scratch + excess))
    dest = free[:len(m) - excess] + temp
    assert len(dest) == len(m)
    stamp = {s: (version, layer, p) for s, p in old.items()}
    for s, p in zip(dest, sorted(m)):
        if s in old:
            del table[old[s]]
        table[p] = s
        stamp[s] = (version, layer, p)
    assert all(table[p] == old_s for old_s, p in old.items() if p in u or p in fixed)
    assert len(set(table.values())) == len(table) and allpages <= table.keys()
    # One stream barrier before reading; reproduce canonical chunk, two heads, ordered cell.
    digest = hashlib.sha256()
    if trace:
        for q, row in enumerate(rows):
            for k in range(0, len(row), 64):
                for head in (0, 1):
                    for cell in row[k:k + 64]:
                        p, lane = divmod(cell, 4)
                        sl = table[p]
                        assert sl < pitch or 10 * pitch <= start + sl < 10 * pitch + budget
                        assert stamp[sl] == (version, layer, p)
                        digest.update(struct.pack("<8I", epoch, q, k, *stamp[sl], head, lane))
    assert all(stamp[table[p]] == (version, layer, p) for p in allpages)
    # Only after all read consumers. No temporary reference allowed in the next layer.
    for s in temp:
        p = stamp.pop(s)[2]
        assert table.pop(p) == s
    assert all(s < pitch for s in table.values()) and fixed <= table.keys()
    assert len(table) <= pitch
    return (dict(union=len(u), pages=len(m), temporary=excess, persistent_writes=len(m) - excess,
                 reads=len(rows[0] + rows[1] + rows[2]) * 2,
                 digest=digest.hexdigest() if trace else None), set(table) - fixed)


def windows(t, profile):
    if profile == "parity":
        for n in (8192, 16384, 39996, 131072):
            for j in range(16):
                rng = t.RNG(197 + n + 77 * j)
                live = list(range(n + j % 4, n + j % 4 + 3))
                hits = {i // 4 for i in t.parity_proxy(rng, live[0] - 1)}
                yield [t.parity_proxy(rng, v) for v in live], live, hits
    else:
        for jump, s0, s2 in it.product([4, 6, 8, 10, 16, 32], range(2, 9), range(2, 9)):
            live = [16384, 16385, 16386]
            p0 = list(range(0, 1026, 2))
            p1 = [i + int(i % jump != 0) for i in p0]
            p2 = list(range(2000, 2513))
            rows = [t.emit(n, pp, pp[500]) for n, pp in zip(live, [p0, p1, p2])]
            pages = {i // 4 for row in rows for i in row}
            h = {i for i in p0 if (i // 2) % s0} | {i for i in p2 if i % s2}
            h |= t.RNG(123).subset(pages - h, BASE - len(h))
            yield rows, live, h


def compare(t, profile):
    totals, ranges = Counter(), []
    # Match the old published cohorts and check v1 simple/price controls again.
    for j, (rows, live, h) in enumerate(windows(t, profile)):
        r, _ = loan(rows, live, h, layer=j % 10, trace=False)
        v1 = t.case("same_inputs", rows, live, h)
        c = v1["controls_pages"]
        assert r["pages"] == v1["compulsory"] and v1["union"] == r["union"]
        assert r["temporary"] and c["one"] is None
        three = min(c["row_best6"], c["global_price_three"])
        prior = min(three, v1["observed"]["transfer_pages"])
        assert c["whole_two_best6"] is not None and prior >= r["pages"]
        # Same payload budget per 10 layers distributed 1076 x6 +1075 x4.
        uniform = BASE + 51 + int(j % 10 < 6)
        g = [{i // 4 for i in row} for row in rows]
        rows3 = min(t.offline(p, h, uniform) for p in it.permutations(g))
        two = min(t.offline([a, b | z], h, uniform) for a, b, z in it.permutations(g))
        assert min(rows3, two) >= r["pages"]

        job = t.prepare(rows, live, set())
        order, _ = t.charge(job, set.union(*g) - h, len(set.union(*g)) - uniform)
        i = 0
        while len(t.union(job[x] for x in order[i:])) > uniform:
            i += 1
        k = max(1, i // 4)
        assert k < i
        price3 = t.offline(t.phase_pages(job, [order[:k], order[k:i], order[i:]]), h, uniform)
        assert price3 is not None and price3 >= r["pages"]
        common = min(price3, rows3, two, prior)
        totals.update(uniform_price_three=price3, all_controls_min=common, all_ties=int(common == r["pages"]))
        ranges.append(r["temporary"])
        totals.update(windows=1, single_uniform_fit=int(len(set.union(*g)) <= uniform),
                      loan=r["pages"], uniform_whole_two=two, uniform_three=rows3,
                      loan_writes=r["temporary"], prior_best=prior, prior_best_ties=int(prior == r["pages"]),
                      twin_v1=v1["observed"]["transfer_pages"], whole_two=c["whole_two_best6"],
                      best_three=three, price_three=c["global_price_three"], uniform_best=min(rows3, two))
    assert totals["twin_v1"] == (73747 if profile == "parity" else 125288)
    assert profile != "skew" or totals["price_three"] == 115669
    nearest = totals["all_controls_min"]
    # This is a transfer-only illustration, NOT a PCIe measurement or an achieved latency.
    return dict(pages=totals, loan_range=[min(ranges), max(ranges)],
                extra_us_per_window_before_launch_savings_at_assumed_GBs={
                    str(v): round((nearest - totals["loan"]) * B / (1000 * v * totals["windows"]), 4)
                    for v in (12, 24, 28)})


def boundaries(t):
    rows, live, union = t.design()
    assert len(union) == MAXU
    cold, new = loan(rows, live, set())
    full, allhits = loan(rows, live, set(), slots=MAXU, budget=0)
    assert cold["digest"] == full["digest"] and len(allhits) == MAXU
    again, _ = loan(rows, live, new, epoch=2, trace=False)
    twice, _ = loan(rows, live, allhits, epoch=2, slots=MAXU, budget=0, trace=False)
    assert again["pages"] == 516 and twice["pages"] == 0
    stuck, _ = loan(rows, live, set(), hard={0, 4096, 9000}, layer=9)
    stuck2, _ = loan(rows, live, set(), slots=MAXU, budget=0, layer=9)
    assert stuck["digest"] == stuck2["digest"]
    compact = [list(range(i)) for i in (63, 64, 65)]
    small, _ = loan(compact, [63, 64, 65], set())
    assert not small["temporary"]
    invalid = []
    for name, params in [("loan_too_small", dict(budget=515)), ("fewer_ordinary", dict(slots=1023)),
                         ("alias", dict(cached={1}, hard={1})), ("duplicate", dict(rows=[[rows[0][1]] + rows[0][1:]] + rows[1:]))]:
        args = dict(rows=rows, live=live, cached=set())
        try:
            loan(**(args | params))
        except ValueError:
            invalid.append(name)
        else:
            raise AssertionError(name)
    # Check all tail offsets and whether each row's tail scores high enough.
    tight = []
    for mod in range(4):
        best = 0
        for selected in it.product((0, 1), repeat=3):
            x = list(range(16384 + mod, 16387 + mod))
            rr = []
            for q, n in enumerate(x):
                tail = n % 4 if selected[q] else 0
                full, rest = divmod(CAP - tail, 4)
                row = list(range(q * 4096, q * 4096 + 4 * full + rest))
                if tail:
                    row.extend(range(n - tail, n))
                rr.append(row)
            result, _ = loan(rr, x, set(), layer=mod, trace=False)
            best = max(best, result["union"])
        tight.append(best)
    assert max(tight) == MAXU
    return dict(attained_by_start_mod4=tight, cold=cold, hard=stuck, rejects=invalid,
                repeated_identical_window_misses=dict(loan=again["pages"], persistent_1540=twice["pages"]),
                single_extra_payload_bytes=516 * B, ten_layer_fixed_extra_bytes=516 * B * 10)


def gates():
    # Wall-time necessary conditions, not throughput or a prediction.
    old_ms = 16384 / 4046.9 * 1000
    critical = {str(extra): {str(reduction): round(100 * (1 / 101 + extra / old_ms) / reduction, 5)
                            for reduction in (0.05, 0.1, 0.2, 1.0)}
                for extra in (0, 5)}
    # Counts use committed path only. No draft, padding, or rejected queries.
    histories = {}
    for n in (29, 16384, 32768, 65536):
        rows = []
        for i in range(8):
            cells = range(n + 1024 * i + 1, n + 1024 * (i + 1) + 1)
            rows.append([sum(t // 4 + 1 for t in cells), sum(min(t, CAP) for t in cells)])
        histories[str(n)] = rows
    return dict(old_16k_incl_overhead_ms=round(old_ms, 5),
                one_percent_throughput_requires_ms=round(old_ms / 101, 5),
                necessary_exposed_pct_by_added_ms_and_time_reduction=critical,
                one_layer_1k_committed_scored_blocks_and_selected_cells=histories)


def main():
    if not __debug__:
        raise SystemExit("run without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--twin", type=Path, default=Path(__file__).resolve().parents[1] / "twin_cut_2026_12_14/twin_cut.py")
    ap.add_argument("--header", type=Path, help="optional pinned Swift public GGUF header")
    ap.add_argument("--scores", type=Path, help="JSON list of {n, fp32_bits:[uint32,...]} including tail slot")
    args = ap.parse_args()
    if args.scores:
        traces = json.loads(args.scores.read_text())
        out = {a: Counter() for a in ARMS}
        for r in traces:
            n, bits = r["n"], r["fp32_bits"]
            if type(n) is not int or not 1 <= n or not isinstance(bits, list) or len(bits) != n // 4 + 1 \
                    or len(bits) > 33792 or any(type(x) is not int or not 0 <= x <= WORD for x in bits):
                raise ValueError("wrong shape or out-of-range FP32 bits")
            for a, c in check(bits, n, min(n, CAP)).items():
                out[a].update(c)
    else:
        t = twin(args.twin)
        if args.header:
            t.verify_header(args.header)
        out = dict(source=PIN, twin_sha256=TWIN_SHA, swift_rev=t.HF_REV, gguf_prefix_sha256=t.HEADER,
                   proof_tests=edge_checks(), layer_loan=boundaries(t), gates=gates(),
                   cohorts={p: compare(t, p) for p in ("parity", "skew")}, scores=selectors(t))
    print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
