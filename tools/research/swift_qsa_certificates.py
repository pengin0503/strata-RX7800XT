"""Exact CPU reference for two proposed Swift QSA admission rules.

This is not called by the engine: no speculative slot map is changed here.
Use integer data only. FP32/TF32 rounding needs a separate error certificate.
"""
import heapq


def fitting_prefix(rows, slots):
    """Longest prefix of ordered rows whose set of logical page IDs fits."""
    if slots < 0:
        raise ValueError("negative slot budget")
    pages = set()
    for i, row in enumerate(rows):
        for page in row:
            if type(page) is not int or page < 0:
                raise ValueError("expected logical nonnegative page IDs")
            pages.add(page)
            if len(pages) > slots:
                return i
    return len(rows)


def score(queries, key):
    return sum(max(0, sum(q * x for q, x in zip(query, key))) for query in queries)


def certified_topk(queries, keys, k, group_size=64):
    """Return descending score/lower-ID tie order and number of exact key scores."""
    if not 1 <= k <= len(keys) or group_size <= 0:
        raise ValueError("invalid k or group size")
    if not queries or not keys[0]:
        raise ValueError("empty query or key")
    width = len(keys[0])
    for matrix in (queries, keys):
        if any(len(row) != width or any(type(x) is not int for x in row) for row in matrix):
            raise ValueError("expected matching exact integer vectors")

    # At inference time these bounds would be stored when a group closes;
    # this standalone reference intentionally charges no speed claim for precomputation.
    groups = []
    for start in range(0, len(keys), group_size):
        end = min(start + group_size, len(keys))
        columns = list(zip(*keys[start:end]))
        limits = [(min(x), max(x)) for x in columns]
        upper = sum(max(0, sum(q * (hi if q >= 0 else lo)
                               for q, (lo, hi) in zip(query, limits))) for query in queries)
        groups.append((-upper, start, end))

    best = []
    evaluated = 0
    for neg_upper, start, end in sorted(groups):
        # Equality is not a certificate: an unseen lower ID may win the tie.
        if len(best) == k and -neg_upper < best[0][0]:
            break
        for i in range(start, end):
            item = (score(queries, keys[i]), -i)
            if len(best) < k:
                heapq.heappush(best, item)
            elif item > best[0]:
                heapq.heapreplace(best, item)
        evaluated += end - start
    return [-r[1] for r in sorted(best, reverse=True)], evaluated
