"""CPU-only FP32 screen. No weights, trace, GPU timing or runtime dependencies for Strata."""
import numpy as np

GROUPS, SIZE, WIDTH = 512, 16, 2051
K = (WIDTH + 3) // 4  # 32,768 visible cells: only complete 4-cell blocks have weight


def score(q, x):
    # Explicitly rounded multiplies and adds (NOT GPU FMA). 4 heads, 32
    # lanes x 4 coordinates, XOR 16,8,4,2,1 reduction to lane zero.
    z = x * q
    a, b, c, d = (z[..., i::4] for i in range(4))
    lane = ((a + b) + c) + d
    for n in (16, 8, 4, 2, 1):
        lane = lane[..., :n] + lane[..., n:]
    a, b, c, d = np.moveaxis(np.maximum(lane[..., 0], np.float32(0)), -1, 0)
    return ((a + b) + c) + d


def bounds(q, x):
    # Only evaluate the proof in a finite, no-overflow region. Production
    # would have to force exact scoring for each unverified group or query.
    if not all(np.all(np.abs(m) <= 2.0 ** 50) for m in (q, x)):
        return None
    lo, hi = x.min(axis=1)[:, None, :], x.max(axis=1)[:, None, :]
    best = np.where(q < 0, lo, hi)
    worst = np.where(q < 0, hi, lo)
    # Shelf-like lambda=.5 for RoPE coordinates 0..63, 1 elsewhere.
    blend = best.copy()
    blend[..., :64] = .75 * best[..., :64] + .25 * worst[..., :64]
    return score(q, best), score(q, blend)


def counterexample():
    q = np.zeros((4, 128), np.float32)
    q[0, :2] = 1
    x = np.zeros((GROUPS, SIZE, 128), np.float32)
    x[:256, ::2, 0], x[:256, 1::2, 1] = 1, 1
    x[256:, :, :2] = .625
    fine = score(q, x[..., None, :])
    upper, blend = bounds(q, x)
    assert (upper[0], blend[0], fine[0, 0]) == (2, 1.5, 1)
    assert np.all(upper[256:] == blend[256:]) and np.all(fine[256:] == 1.25)
    assert np.all(fine[np.argsort(-blend)[:256]] == 1)
    assert np.all(fine[np.argsort(-upper)[:256]] == 1)  # true bounds alone don't certify fixed top-M
    x[0, :, :2] = 0
    x[0, ::2, 0], x[0, 1::2, 0] = 2, -2
    assert bounds(q, x)[1][0] == 1 < score(q, x[0, 0])  # contracted box isn't a bound
    for value in (np.nan, np.inf, -np.inf, np.finfo(np.float32).max):
        x[0, 0, 0] = value
        assert bounds(q, x) is None


def wave_counts(scores):
    # Direct Shelf-like unanimous ballot vs partial thresholds, then the
    # three-bin packed design. Here the final dead block has weight zero.
    keys = (scores.ravel().view(np.uint32) >> 24) | 128  # nonnegative finite scores
    per = (keys.size + 1 + 1023) // 1024
    b = np.arange(1024 * per).reshape(32, 32, per)
    bins = np.pad(keys, (0, b.size - keys.size)).reshape(b.shape)
    valid = b < keys.size
    same = ((bins == bins[:, :1, :]) & valid).sum(axis=1)
    adds = [int(keys.size - np.where(same >= k, same - 1, 0).sum()) for k in (32, 24, 16, 8)]
    base = np.clip(bins[:, 0, :2].max(axis=1).astype(int) - 1, 0, 253)
    grouped = sum(np.maximum(((bins == base[:, None, None] + i) & valid).sum(axis=(1, 2)) - 1, 0).sum()
                  for i in range(3))
    return adds + [int(keys.size - grouped)]


def run():
    counterexample()
    rng = np.random.default_rng(0x1101)
    q = rng.standard_normal((4, 128))
    q = (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)
    centers = rng.standard_normal((GROUPS, 1, 128))
    noise = rng.standard_normal((GROUPS, SIZE, 128))
    print("noise   top256_hits/513  dropped_of_512(oracle/seed64)  first_adds/8192(32,24,16,8,packed)")
    for scale in (None, .4, .05, .005):
        x = (noise if scale is None else centers + scale * noise).astype(np.float32)
        fine = score(q, x[..., None, :])
        upper, blend = bounds(q, x)
        assert fine.dtype == upper.dtype == blend.dtype == np.float32
        assert np.all(fine.max(axis=1) <= upper)
        top = np.argsort(-fine.ravel(), kind="stable")[:K]
        shortlisted = np.argsort(-blend, kind="stable")[:256]
        hits = np.isin(top // SIZE, shortlisted).sum()
        oracle = fine.ravel()[top[-1]]
        seed = np.argsort(-upper, kind="stable")[:64]
        cutoff = np.partition(fine[seed].ravel(), -K)[-K]
        assert cutoff <= oracle
        drop = upper < cutoff  # NOT <= : an earlier tie can win
        drop[seed] = False  # already read these keys
        kept = np.where(drop[:, None], -np.inf, fine)
        assert np.array_equal(top, np.argsort(-kept.ravel(), kind="stable")[:K])
        print(scale, hits, int((upper < oracle).sum()), int(drop.sum()), wave_counts(fine))


if __name__ == "__main__":
    run()
