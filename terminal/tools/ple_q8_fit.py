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
