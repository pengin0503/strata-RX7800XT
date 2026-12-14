#!/usr/bin/env python3
"""TwinCut: host-side reference for scheduling a single 3-row streamed INT8 QSA window.
No HIP code, no token or performance model. Python >=3.10, standard library only.
"""
import argparse
import hashlib
import itertools as it
import json
import struct
from collections import Counter
from fractions import Fraction
from functools import lru_cache

SHA = "c5c124c0104c6b6fab636a180cce367660d464c2"
HF_REV = "6e756eda6afacf513878395e435ba72364288f1d"
HEADER = "434010215b25dd7a98171ce44de15e9c4310657b960e44d0d73d42511735f6c7"
CAP, CH, PAGE, B, FLOOR, Q, NK, HD = 2051, 64, 4, 4224, 1024, 3, 2, 256
NC = (CAP + CH - 1) // CH
ALL = range(Q)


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


def powerset(seq):
    seq = sorted(seq)
    return (set(p) for k in range(len(seq) + 1) for p in it.combinations(seq, k))


def union(groups):
    return set().union(*groups)


def offline(groups, hits, slots):
    """Grouped unit-size Belady, pinning the whole current group. No future windows."""
    resident = set(hits)
    loaded = []
    for t, g in enumerate(groups):
        if len(g) > slots:
            return None
        loaded.append(len(g - resident))
        nxt = {p: r for r in range(len(groups) - 1, t, -1) for p in groups[r]}
        left = sorted(resident - g, key=lambda p: (nxt.get(p, len(groups)), p))
        resident = g | set(left[:slots - len(g)])
    return sum(loaded)


def brute_keep(groups, hits, slots):
    """Independent exhaustive cache-state DP, used on tiny cases only."""
    @lru_cache(None)
    def opt(t, c):
        if t == len(groups):
            return 0
        g = groups[t]
        return len(g - c) + min(opt(t + 1, frozenset(g | keep))
                                for keep in powerset(c - g) if len(keep) + len(g) <= slots)
    return opt(0, frozenset(hits))


def ordered_cuts(job, orders, miss, slots, brute=False):
    """Exact min first misses, then lexicographic cuts for these three fixed orders."""
    ids = {p: 1 << i for i, p in enumerate(sorted(union(job.values())))}
    mask = lambda g: sum(ids[p] for p in g)
    m = mask(miss)
    pre, post = [], []
    for row in orders:
        bits = [mask(job[j]) for j in row]
        pre.append(list(it.accumulate(bits, int.__or__, initial=0)))
        post.append(list(it.accumulate(reversed(bits), int.__or__, initial=0))[::-1])
    x, y, z = map(len, pre)
    best, checks = None, 0
    for a in range(x):
        c = z - 1
        for b in range(y):
            first = pre[0][a] | pre[1][b]
            second = post[0][a] | post[1][b]
            if not brute:
                while c:
                    checks += 1
                    if (second | post[2][c - 1]).bit_count() > slots:
                        break
                    c -= 1
            for d in range(z) if brute else (c,):
                checks += 1
                if (second | post[2][d]).bit_count() > slots:
                    continue
                first_all = first | pre[2][d]
                if first_all.bit_count() > slots:
                    continue
                v = ((first_all & m).bit_count(), a, b, d)
                if best is None or v < best:
                    best = v
    return best, checks


def charge(job, miss, deficit):
    """One page has 60 tickets. Fractional cover lower bound valid for any two phases."""
    deg = Counter(p for g in job.values() for p in g)
    assert all(1 <= d <= 6 for d in deg.values())
    credit, cost = {}, {}
    for j, g in job.items():
        credit[j] = sum(60 // deg[p] for p in g)
        cost[j] = sum(60 // deg[p] for p in g & miss)
    order = sorted(job, key=lambda j: (Fraction(cost[j], credit[j] or 1), -credit[j], j))
    left, ans = 60 * max(deficit, 0), Fraction(0)
    for j in order:
        if left <= 0:
            break
        take = min(left, credit[j])
        if take:
            ans += Fraction(take * cost[j], credit[j] * 60)
            left -= take
    assert left == 0
    return order, -(-ans.numerator // ans.denominator)


def check_tiny():
    seq = [s for s in powerset(range(4)) if len(s) <= 2]
    triples = list(it.product(seq, repeat=3))
    n_dp = n_pair = n_bound = n_cut = 0
    for g in triples:
        for h in seq:
            assert offline(g, h, 2) == brute_keep(g, h, 2)
            n_dp += 1
        for h in (set(), {0}, {1, 2}):
            a, b, c = g
            u = a | b | c
            active, missing = h & u, u - h
            job = dict(enumerate(g))
            order, lb = charge(job, missing, len(u) - 2)
            rows = [[i] for i in ALL]
            found, _ = ordered_cuts(job, rows, missing, 2)
            choices = []
            for take in powerset(ALL):
                first = union(g[j] for j in take)
                second = union(g[j] for j in set(ALL) - take)
                if max(len(first), len(second)) > 2:
                    continue
                m1 = len(first - h)
                extra = max(0, m1 + len(active) - 2)
                assert offline([first, second], h, 2) == len(missing) + extra
                assert m1 >= lb
                choices.append((m1, *(int(q in take) for q in ALL)))
                n_pair += 1
            assert found == (min(choices) if choices else None)
            n_bound += int(bool(choices))
            n_cut += 1
    return dict(three_phase_DP=n_dp, feasible_two_phase_formula=n_pair,
                lower_bound_feasible=n_bound, cut_problems=n_cut)


def prepare(rows, live, hard):
    """Validate the actual lists; hard reservations throughout both phases are not movable."""
    require(len(rows) == len(live) == Q and all(type(n) is int and 1 <= n <= 1048576 for n in live)
            and live == list(range(live[0], live[0] + Q)), "not three consecutive valid rows")
    jobs = {}
    for q, row in enumerate(rows):
        require(len(row) == min(live[q], CAP) and all(type(i) is int and 0 <= i < live[q] for i in row)
                and row == sorted(set(row)), "bad width, order, duplicate or future cell")
        cnt = Counter(i // PAGE for i in row)
        require(len(cnt) <= 514 and sum(v < PAGE for v in cnt.values()) <= 2, "unexpected sparse page bound")
        for c in range((len(row) + CH - 1) // CH):
            g = {i // PAGE for i in row[c * CH:(c + 1) * CH]}
            require(len(g) <= 19, "unexpected chunk span")
            jobs[q, c] = g - hard
    return jobs


def phase_pages(job, batches):
    return [union(job[j] for j in batch) for batch in batches]


def cut_sets(orders, v):
    return [set().union(*(row[:k] for row, k in zip(orders, v[1:]))),
            set().union(*(row[k:] for row, k in zip(orders, v[1:])))]


def simulate(rows, job, batches, slots, hits, hard):
    """Page-table simulator with instance-tagged integer payloads, not floating-point attention."""
    groups = phase_pages(job, batches)
    assert len(groups) in (1, 2) and all(len(g) <= slots for g in groups)
    h = hits & union(groups)
    # Tags distinguish logical page/cell, head and version. A wrong slot or old version is observable.
    def page(p):
        return tuple((0x31, p, t, r) for t in range(NK) for r in range(PAGE))
    mem = [page(p) for p in sorted(hits)] + [None] * (slots - len(hits))
    table = {p: s for s, p in enumerate(sorted(hits))}
    for p in sorted(hard):
        table[p] = len(mem)
        mem.append(page(p))
    parts, loads, dropped, live_counts = {}, [], set(), []
    for t, (batch, g) in enumerate(zip(batches, groups)):
        # The cache image may contain irrelevant pages. Preserve future-only hits up to available slack.
        future = union(groups[t + 1:])
        fill = g - table.keys()
        old = (table.keys() - g) - hard
        protect = set(sorted(old & future)[:slots - len(g)])
        held = g | protect
        victim = [s for s in range(slots) if mem[s] is None or mem[s][0][1] not in held]
        assert len(victim) >= len(fill)
        for p, s in zip(sorted(fill), victim):
            if mem[s] is not None:
                prior = mem[s][0][1]
                if t == 0 and prior in future:
                    dropped.add(prior)
                del table[prior]
            mem[s] = page(p)
            table[p] = s
        assert len(set(table.values())) == len(table) and (g | hard | protect) <= table.keys()
        assert all(mem[s] == page(p) for p, s in table.items())
        loads.append(fill)
        live_counts.append(len(g | protect))
        # Conceptual barrier: copies finished before any chunk reads. Finish both heads before slot reuse.
        for q, c in sorted(batch):
            ids = rows[q][c * CH:(c + 1) * CH]
            for tkv in range(NK):
                k = q, tkv, c
                assert k not in parts
                parts[k] = tuple(mem[table[i // PAGE]][PAGE * tkv + i % PAGE] for i in ids)
    # Empty chunks written once, not read from uninitialised memory, then canonical native merge order.
    digest, sentinels, reads = hashlib.sha256(), 0, 0
    for q, tkv, c in it.product(ALL, range(NK), range(NC)):
        ids = rows[q][c * CH:(c + 1) * CH]
        k = q, tkv, c
        if not ids:
            assert k not in parts
            parts[k] = ("-FLT_MAX", 0)
            sentinels += 1
        else:
            assert parts[k] == tuple((0x31, i // PAGE, tkv, i % PAGE) for i in ids)
            reads += len(ids)
        digest.update(repr((k, parts[k])).encode("ascii"))
    assert len(parts) == Q * NK * NC
    u = union(groups)
    shared = set.intersection(*groups) if len(groups) == 2 else set()
    compulsory = u - h
    delta = max(0, len(groups[0] - h) + len(h) - slots)
    assert len(dropped) == delta and dropped <= h - groups[0]
    assert union(loads) == compulsory | dropped
    assert sum(map(len, loads)) == len(compulsory) + delta == offline(groups, hits, slots)
    if len(groups) == 2:
        assert not (loads[0] & loads[1]) and (shared - h) <= loads[0]
    total = sum(map(len, loads))
    return dict(jobs=list(map(len, batches)), need=list(map(len, groups)), pinned_ordinary=live_counts,
                shared=len(shared), shared_missing=len(shared - h), lost_initial_hits=delta,
                loads=list(map(len, loads)), transfer_pages=total, payload_bytes=total * B,
                cell_head_reads=reads, empty_sentinels=sentinels, operand_sha256=digest.hexdigest())


def case(name, rows, live, resident, physical=FLOOR, hard=(), exhaustive=False):
    hardset, movable = set(hard), set(resident)
    require(type(physical) is int and FLOOR <= physical <= 262144 and len(hardset) == len(hard)
            and len(movable) == len(resident) and not (movable & hardset)
            and all(type(p) is int and 0 <= p < 262144 for p in movable | hardset),
            "bad slot count, page ID or alias")
    s = physical - len(hardset)
    require(s >= FLOOR and len(movable) <= s, "insufficient unreserved slots")
    job = prepare(rows, live, hardset)
    chrono = [sorted(j for j in job if j[0] == q) for q in ALL]
    gq = phase_pages(job, chrono)
    u = union(gq)
    h = movable & u
    m = u - h
    alljobs = set(job)
    order, bound = charge(job, m, len(u) - s)
    priced = [[j for j in order if j[0] == q] for q in ALL]
    # Two *whole-query* passes, three passes with optimal offline victims, and one epoch if legal.
    def score(batches):
        return offline(phase_pages(job, batches), movable, s)
    def legal_min(values):
        return min((x for x in values if x is not None), default=None)
    baseline = dict(one=score([alljobs]), one_1542_same_initial_hits=len(m),
                    row012=score(chrono), row_best6=legal_min(score([chrono[i] for i in p])
                                                             for p in it.permutations(ALL)),
                    whole_two_best6=legal_min(score([set().union(*(chrono[q] for q in take)),
                                                    set().union(*(chrono[q] for q in set(ALL) - take))])
                                              for take in powerset(ALL) if 0 < len(take) < 3))
    info = dict(name=name, n_kv=live, slots=s, hard=len(hardset), physical=physical,
                row_ordinary=list(map(len, gq)), union=len(u), initial_hits=len(h), compulsory=len(m),
                bound_first_misses=bound, bound_two_pages=len(m) + max(0, bound + len(h) - s),
                controls_pages=baseline)
    if len(u) <= s:
        info.update(plan="single", observed=simulate(rows, job, [alljobs], s, movable, hardset))
        return info
    # Median logical-page seam. Every query contributes at most one crossing chunk.
    seam = sorted(u)[len(u) // 2 - 1]
    a0 = {j for j in job if not job[j] or max(job[j]) <= seam}
    median = [a0, alljobs - a0]
    assert len(phase_pages(job, median)[1]) <= (len(u) + 1) // 2 + 54 <= 825
    baseline["page_median"] = score(median)
    # Global low-cost-first single list: remove minimum prefix leaving <= S remaining pages.
    # Same list also supplies a deliberately small first pass in a 3-pass control.
    left = Counter(p for g in job.values() for p in g)
    k = 0
    while len(left) > s:
        for p in job[order[k]]:
            left[p] -= 1
            if not left[p]:
                del left[p]
        k += 1
    baseline["global_price_two"] = score([order[:k], order[k:]])
    if k >= 2:
        j = max(1, k // 4)
        baseline["global_price_three"] = score([order[:j], order[j:k], order[k:]])
    else:
        baseline["global_price_three"] = None
    candidates, checks = [], {}
    for rank, (label, by_row) in enumerate((("ascending", chrono), ("price", priced))):
        v, n = ordered_cuts(job, by_row, m, s)
        checks[label] = n
        if exhaustive:
            full, tests = ordered_cuts(job, by_row, m, s, brute=True)
            checks[label + "_full"] = tests
            assert v == full
        if v is None:
            baseline[label] = None
            continue
        batches = cut_sets(by_row, v)
        actual = score(batches)
        assert actual == len(m) + max(0, v[0] + len(h) - s) and v[0] >= bound
        baseline[label] = actual
        candidates.append((v[0], rank, label, v[1:], batches))
    first, rank, label, cuts, batches = min(candidates)
    report = simulate(rows, job, batches, s, movable, hardset)
    assert report["transfer_pages"] <= baseline["page_median"]
    assert baseline["whole_two_best6"] is None or report["transfer_pages"] <= baseline["whole_two_best6"]
    assert baseline["global_price_two"] is None or report["transfer_pages"] <= baseline["global_price_two"]
    info.update(plan=label, cut=cuts, observed=report, candidate_checks=checks,
                certified_optimal=(report["transfer_pages"] == info["bound_two_pages"]))
    return info


class RNG:
    """Fixed 32-bit generator; not std::mt19937, nor a learned Swift distribution."""
    def __init__(self, seed):
        self.x = seed

    def draw(self, bound):
        x = self.x
        x ^= (x << 13) & 0xffffffff
        x ^= x >> 17
        x ^= (x << 5) & 0xffffffff
        self.x = x
        return (x * bound) >> 32

    def subset(self, g, count):
        seq = sorted(g)
        for i in range(min(count, len(seq))):
            j = i + self.draw(len(seq) - i)
            seq[i], seq[j] = seq[j], seq[i]
        return set(seq[:count])


def emit(n, blocks, partial):
    if n <= CAP:
        return list(range(n))
    tail = n % PAGE
    take = (CAP - tail) % PAGE
    ids = [PAGE * p + i for p in sorted(blocks) for i in range(take if p == partial else PAGE)]
    ids += list(range(n - tail, n))
    assert len(ids) == CAP
    return ids


def design(overlap=0, n=16384):
    """Three disjoint interleaved selections except common low pages and a shared tail."""
    rows, live = [], list(range(n, n + Q))
    for q, size in enumerate(live):
        total = (CAP - size % PAGE + PAGE - 1) // PAGE
        ids = list(range(overlap)) + [overlap + 3 * i + q for i in range(total - overlap)]
        rows.append(emit(size, ids, ids[(73 + 152 * q) % total] if size % 4 != 3 else -1))
    return rows, live, union({i // 4 for i in row} for row in rows)


def parity_proxy(rng, n):
    """Adapt the 1:1 any/recent completed-block mixture of kv_stream_parity.cpp:96-115."""
    full, tail = divmod(n, 4)
    need = (CAP - tail + 3) // 4
    blocks = set()
    while len(blocks) < need:
        lo = max(0, full - 2048) if rng.draw(2) else 0
        blocks.add(lo + rng.draw(full - lo))
    cut = sorted(blocks)[rng.draw(len(blocks))] if (CAP - tail) % 4 else -1
    return emit(n, blocks, cut)


def cohort():
    # An independent preceding query supplies a plausible lower-pressure hit set, NOT a cache trace.
    out = []
    for n in (8192, 16384, 39996, 131072):
        runs = []
        for t in range(16):
            rng = RNG(197 + n + 77 * t)
            live = list(range(n + t % 4, n + t % 4 + 3))
            hits = {i // 4 for i in parity_proxy(rng, live[0] - 1)}
            rows = [parity_proxy(rng, v) for v in live]
            runs.append(case("proxy", rows, live, hits))
        paired = [r for r in runs if r["plan"] != "single"]
        out.append(dict(base_n=n, count=len(runs), require_split=len(paired),
                        ordinary_union_minmax=[min(r["union"] for r in runs), max(r["union"] for r in runs)],
                        compulsory_sum=sum(r["compulsory"] for r in runs),
                        best_whole_two_extra_sum=sum(r["controls_pages"]["whole_two_best6"] - r["compulsory"]
                                                     for r in runs if r["controls_pages"]["whole_two_best6"] is not None),
                        transfers_sum=sum(r["observed"]["transfer_pages"] for r in runs),
                        best_row_three_sum=sum(r["controls_pages"]["row_best6"] for r in runs),
                        two_whole_infeasible=sum(r["controls_pages"]["whole_two_best6"] is None for r in runs),
                        split_certified=sum(r["certified_optimal"] for r in paired)))
    return out


def skew(jump, s0, s2, full=False):
    """Rows 0/1 share interspersed logical pages. Row 2 lives in another band."""
    live = [16384, 16385, 16386]
    p0 = list(range(0, 1026, 2))
    p1 = [i + int(i % jump != 0) for i in p0]
    p2 = list(range(2000, 2513))
    rows = [emit(n, pp, pp[500]) for n, pp in zip(live, [p0, p1, p2])]
    pages = union({i // 4 for i in row} for row in rows)
    h = {i for i in p0 if (i // 2) % s0} | {i for i in p2 if i % s2}
    h |= RNG(123).subset(pages - h, FLOOR - len(h))
    return case("skew_%d_%d_%d" % (jump, s0, s2), rows, live, h, exhaustive=full)


def skew_sweep():
    labels = ["page_median", "whole_two_best6", "row_best6", "global_price_two", "global_price_three", "ascending"]
    stats = {k: Counter() for k in labels}
    summary = Counter()
    for params in it.product([4, 6, 8, 10, 16, 32], range(2, 9), range(2, 9)):
        r = skew(*params)
        t = r["observed"]["transfer_pages"]
        summary.update(dict(cases=1, total_pages=t, two_lower_bound_pages=r["bound_two_pages"],
                            certified=int(r["certified_optimal"])))
        for k in labels:
            x = r["controls_pages"][k]
            if x is None:
                stats[k]["infeasible"] += 1
                continue
            stats[k]["tie" if x == t else "twin_less" if x > t else "twin_more"] += 1
            stats[k]["baseline_minus_twin_sum"] += x - t
            stats[k]["max_twin_saving"] = max(stats[k]["max_twin_saving"], x - t)
            stats[k]["max_twin_penalty"] = max(stats[k]["max_twin_penalty"], t - x)
    return dict(summary=summary, controls=stats)


def builtins():
    rows, live, u = design()
    s, rng = FLOOR, RNG(7281)
    # Controlled pressure: choose 1,024 central pages of the chronological union.
    warm_center = set(sorted(u)[258:258 + s])
    mixed = rng.subset(u, s)
    q0 = {i // 4 for i in rows[0]}
    q0hit = q0 | rng.subset(u - q0, s - len(q0))
    cases = [case("cold_interleaved", rows, live, []),
             case("mixed_full", rows, live, mixed, exhaustive=True),
             case("warm_center", rows, live, warm_center, exhaustive=True),
             case("row0_warm", rows, live, q0hit),
             case("reserve_tail_sink", rows, live, mixed - {0, 4096}, 1028, {0, 4096, 3901, 3902}),
             case("extra_capacity", rows, live, mixed, 1542), skew(6, 3, 4, full=True)]
    for n, overlap, label in ((16385, 96, "cross_shared"), (16386, 220, "narrow_overflow"),
                              (16387, 360, "fit_shared")):
        rr, ll, uu = design(overlap, n)
        cases.append(case(label, rr, ll, rng.subset(uu, 1024)))
    short = [list(range(n)) for n in [63, 64, 65]]
    cases.append(case("sentinel_boundary", short, [63, 64, 65], [0, 1]))
    assert any(r["controls_pages"].get("global_price_three") is not None and
               r["controls_pages"]["global_price_three"] < r["observed"]["transfer_pages"] for r in cases)
    assert any(r["plan"] == "price" and r["controls_pages"]["ascending"] >
               r["observed"]["transfer_pages"] for r in cases)
    assert cases[1]["observed"]["operand_sha256"] == cases[5]["observed"]["operand_sha256"]
    assert any(r["observed"]["shared_missing"] > 0 for r in cases)
    guards = []
    for label, invalid_rows, invalid_hard, invalid_hits in (
            ("less_than_1024_ordinary", rows, [0], []), ("hard_alias", rows, [1], [1]),
            ("cell_dup", [[rows[0][1]] + rows[0][1:]] + rows[1:], [], []),
            ("future", [rows[0][:-1] + [live[0]]] + rows[1:], [], [])):
        try:
            case("invalid", invalid_rows, live, invalid_hits, hard=invalid_hard)
        except ValueError:
            guards.append(label)
        else:
            raise AssertionError(label)
    f = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]
    a, b, c = float(2**24), float(-2**24), 1.0
    canonical, reordered = f(f(a + b) + c), f(f(a + c) + b)
    assert (canonical, reordered) == (1.0, 0.0)
    return dict(source=SHA, swift_hf_rev=HF_REV, prefix_2048_sha256=HEADER,
                geometry=dict(page_bytes=B, cells_per_page=PAGE, selected_cap=CAP, chunk=CH, rows=Q,
                              attention_scratch_existing_bytes=Q * (NC * 16 * (HD + 2) + 64) * 4,
                              pool_only_delta_1542_to_1024_10_layers=(1542 - 1024) * B * 10,
                              map_arrays_delta_10_layers=(1542 - 1024) * 20 * 10),
                validations=check_tiny(), rejected_invalid=guards,
                fp32_counterexample=dict(canonical=canonical, reorder=reordered),
                cases=cases, parity_shape_proxy=cohort(), skew_grid=skew_sweep())


def read_dump(path, with_steps, record, row0):
    """One prefill dump triple. No implicit decode-cache assumption beyond an explicitly cold start."""
    require(record >= 0 and row0 >= 0, "bad record/row")
    with open(path, "rb") as f:
        for r in range(record + 1):
            hdr = f.read(16)
            require(len(hdr) == 16, "missing record")
            layer, pos, t, cap = struct.unpack("<4i", hdr)
            require(0 <= layer < 10 and 0 <= pos < 1048576 and 1 <= t <= 1048576 - pos
                    and cap == CAP, "not a Swift prefill dump with cap 2051")
            base = f.tell()
            end = base + 4 * t * (cap + 4 * int(with_steps))
            f.seek(end - 1)
            require(f.read(1) != b"", "short dump")
        require(row0 + Q <= t, "not enough consecutive rows")
        rows, live = [], []
        for q in ALL:
            j = row0 + q
            n = pos + j + 1
            if with_steps:
                f.seek(base + t * cap * 4 + j * 16)
                step = struct.unpack("<4i", f.read(16))
                require(step == (n - 1, n, n // 4, min(n, CAP)), "step mismatch")
            f.seek(base + j * cap * 4)
            rows.append(list(struct.unpack("<%di" % cap, f.read(4 * cap))[:min(n, CAP)]))
            live.append(n)
    return case("prefill_cold_proxy", rows, live, [])


def main():
    require(__debug__, "run without -O; assertions are part of this experiment")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--header", help="check first 2048 bytes of pinned public Swift GGUF")
    src = cli.add_mutually_exclusive_group()
    src.add_argument("--trace", help="JSON: rows, live, resident, optional physical, hard")
    src.add_argument("--prefill", help="STRATA_QSA_DUMP input; prefill cold proxy only")
    cli.add_argument("--steps", action="store_true", help="dump includes STRATA_QSA_DUMP_STEPS")
    cli.add_argument("--record", type=int, default=0)
    cli.add_argument("--row", type=int, default=0)
    opt = cli.parse_args()
    if opt.header:
        verify_header(opt.header)
    if opt.trace:
        with open(opt.trace, encoding="utf-8") as f:
            record = json.load(f)
        report = case("external_window", **record, exhaustive=True)
    elif opt.prefill:
        report = read_dump(opt.prefill, opt.steps, opt.record, opt.row)
    else:
        report = builtins()
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
