"""Offline GGML Q8_0 encoder for source-precision PLE weights."""
from __future__ import annotations

import numpy as np


def _round_int8(q):
    # GGML roundf (ties away from zero). Saturate before narrowing.
    return np.copysign(np.floor(np.abs(q) + 0.5), q).clip(-127, 127).astype(np.int8)


def encode_bf16_q8_0(raw: bytes, *, fit: bool) -> bytes:
    """Encode complete little-endian BF16 blocks of 32 as FP16 scale + 32 int8.

    Fit tries multiple starts and refines the scale by least squares for fixed
    codes. Score the *serialized* FP16 scale, not its unrounded trial value.
    Retain max/127 reference bytes on ties. The guarantee is block weight SSE,
    not activation error, KLD or model accuracy.
    """
    values = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32).reshape(-1, 32)
    if not np.isfinite(values).all():
        raise ValueError("non-finite BF16 PLE weights")
    peak_scale = np.abs(values).max(axis=1) / np.float32(127.0)
    with np.errstate(over="ignore"):
        scale = peak_scale.astype("<f2")
    if not np.isfinite(scale).all():
        raise ValueError("BF16 weight scale overflows FP16 range in Q8_0 block")
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        inv = np.divide(1.0, peak_scale, out=np.zeros_like(peak_scale), where=peak_scale != 0)
        # Ordinary BF16 does not overflow this product. Use double only for
        # subnormal blocks where the reciprocal in the reference is not finite.
        src = values * inv[:, None]
        tiny = ~np.isfinite(inv)
        if tiny.any():
            src[tiny] = values[tiny].astype(np.float64) / peak_scale[tiny, None].astype(np.float64)
    codes = _round_int8(src)

    if fit:
        x = values.astype(np.float64)
        best_error = np.square(x - scale.astype(np.float64)[:, None] * codes).sum(axis=1)

        def consider(trial):
            trial = trial.clip(0.0, 65504.0).astype("<f2")
            d = trial.astype(np.float64)
            q = _round_int8(np.divide(x, d[:, None], out=np.zeros_like(x), where=d[:, None] != 0))
            error = np.square(x - d[:, None] * q).sum(axis=1)
            wins = error < best_error
            scale[wins], codes[wins], best_error[wins] = trial[wins], q[wins], error[wins]
            return q

        for ratio in (1.0, 0.985, 0.995, 1.005, 1.015):
            trial = peak_scale.astype(np.float64) * ratio
            q = consider(trial)
            for _ in range(2):
                qp = q.astype(np.float64)
                energy = np.square(qp).sum(axis=1)
                trial = np.divide((x * qp).sum(axis=1), energy, out=trial, where=energy != 0)
                q = consider(trial)

    packed = np.empty((len(scale), 34), dtype=np.uint8)
    packed[:, :2] = scale.view(np.uint8).reshape(-1, 2)
    packed[:, 2:] = codes.view(np.uint8)
    return packed.tobytes()


# Sparse probes in the serialized positive FP16 scale domain.
_SCALE_NEIGHBORS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48)


def projection_grams(read_chunks, heads: int, dim: int) -> np.ndarray:
    """Build one W_h.T @ W_h per n-gram head from BF16 projection rows."""
    grams = np.zeros((heads, dim, dim), dtype=np.float64)
    for raw in read_chunks:
        w = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
        w = w.reshape(-1, heads, dim).transpose(1, 0, 2).astype(np.float64)
        if not np.isfinite(w).all():
            raise ValueError("non-finite BF16 PLE projection weights")
        grams += w.transpose(0, 2, 1) @ w
    return grams


def _as_bf16_image(x: np.ndarray) -> np.ndarray:
    # GGML BF16 round to nearest even for finite FP32 values.
    u = x.astype(np.float32).view(np.uint32)
    return ((u + np.uint32(0x7fff) + ((u >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)


def encode_projected_q8_0(raw: bytes, key: np.ndarray, value: np.ndarray) -> bytes:
    """Polish fitted Q8_0 rows for one head without growing the row format.

    A move changes one 32-element block. For the whole head's current error e
    and block edit delta, the projected squared error changes by
    2 * (G e)·delta + delta.T G delta (G = W.T W). Accept only strict raw
    SSE improvements that also keep **both** projected norms nonincreasing.
    The finished row must also clear those guards through BF16-RNE input
    conversion, used by the BF16 PLE prefill projections.
    """
    dim = key.shape[0]
    w = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    x = w.reshape(-1, dim).astype(np.float64)
    fitted = encode_bf16_q8_0(raw, fit=True)
    packed = np.frombuffer(fitted, dtype=np.uint8).reshape(-1, dim // 32, 34).copy()
    scales = packed[:, :, :2].copy().view("<f2").reshape(-1, dim // 32)
    codes = packed[:, :, 2:].view(np.int8).reshape(-1, dim).copy()
    original_error = scales.astype(np.float64).repeat(32, axis=1) * codes - x
    error = original_error.copy()
    for block in range(dim // 32):
        cols = slice(block * 32, (block + 1) * 32)
        src = x[:, cols]
        prior = x[:, cols] + error[:, cols]
        prior_sse = np.square(error[:, cols]).sum(axis=1)
        bits = scales[:, block].view("<u2").astype(np.int32)
        best = prior_sse.copy()
        grads = None
        # Filter all but strictly better raw-error trials before projecting.
        for step in _SCALE_NEIGHBORS:
            for sign in (-1, 1):
                d = (bits + sign * step).clip(1, 0x7bff).astype("<u2").view("<f2")
                q = _round_int8(src / d.astype(np.float64)[:, None])
                dequant = d.astype(np.float64)[:, None] * q
                sse = np.square(dequant - src).sum(axis=1)
                ids = np.flatnonzero((sse < best) & (bits != 0))
                if not ids.size:
                    continue
                if grads is None:
                    grads = error @ key[:, cols], error @ value[:, cols]
                delta = dequant[ids] - prior[ids]
                dk = ((2 * grads[0][ids] + delta @ key[cols, cols]) * delta).sum(axis=1)
                dv = ((2 * grads[1][ids] + delta @ value[cols, cols]) * delta).sum(axis=1)
                keep = (dk <= 0.0) & (dv <= 0.0)
                ix = ids[keep]
                best[ix], scales[ix, block], codes[ix, cols] = sse[ix], d[ix], q[ix]
        error[:, cols] = scales[:, block].astype(np.float64)[:, None] * codes[:, cols] - src

    packed[:, :, :2] = scales.view(np.uint8).reshape(-1, dim // 32, 2)
    packed[:, :, 2:] = codes.reshape(-1, dim // 32, 32).view(np.uint8)
    # Recompute final scores from the selected encoded representation. A
    # rounding disagreement must not publish a calibrated regression.
    fallback = np.square(error).sum(1) > np.square(original_error).sum(1)
    for gram in (key, value):
        fitted_sse = ((original_error @ gram) * original_error).sum(axis=1)
        guarded_sse = ((error @ gram) * error).sum(axis=1)
        fallback |= ~np.isfinite(guarded_sse) | (guarded_sse > fitted_sse)
    survivors = np.flatnonzero(~fallback & np.any(error != original_error, axis=1))
    if survivors.size:
        ref = x[survivors]
        ref_before = _as_bf16_image(ref + original_error[survivors]) - ref
        ref_after = _as_bf16_image(ref + error[survivors]) - ref
        worse = np.square(ref_after).sum(axis=1) > np.square(ref_before).sum(axis=1)
        for gram in (key, value):
            before = ((ref_before @ gram) * ref_before).sum(axis=1)
            after = ((ref_after @ gram) * ref_after).sum(axis=1)
            worse |= ~np.isfinite(after) | (after > before)
        fallback[survivors[worse]] = True
    if fallback.any():
        packed[fallback] = np.frombuffer(fitted, dtype=np.uint8).reshape(packed.shape)[fallback]
    return packed.tobytes()
