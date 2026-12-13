"""T4-8: KL calibration of the Swift draft-only Q4_0 vocabulary projection.

No downloads. The capture contains the base Q4_0 rows, *actual* draft Q8_1
head inputs and aligned Swift verifier logits restricted to the same IDs.
Freeze all nibble codes and other MTP parameters. Optimize the signed FP16
block scales. Score the rounded model and export only a validation improvement.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import struct
import zlib

import numpy as np

HEADER = struct.Struct("<8s5I")


class Capture:
    def __init__(self, path: Path):
        self.path = path
        with path.open("rb") as f:
            raw = f.read(HEADER.size)
        if len(raw) != HEADER.size:
            raise ValueError("truncated capture header")
        magic, width, rows, vocab, base_crc, reserved = HEADER.unpack(raw)
        if (magic != b"SMTPCAP1" or reserved or not 32 <= width <= 16384 or width % 32
                or not 2 <= rows <= vocab <= 1 << 24):
            raise ValueError("invalid capture header")
        blocks = width // 32
        dtype = np.dtype([("position", "<i8"), ("anchor", "<i4"),
                          ("xq", "u1", (blocks, 36)), ("teacher", "<f4", (rows,))])
        end = HEADER.size + rows * (4 + blocks * 18)
        remaining = path.stat().st_size - end
        if remaining < dtype.itemsize or remaining % dtype.itemsize:
            raise ValueError("no complete records or truncated capture")
        data = np.memmap(path, "u1", "r")
        if zlib.crc32(data[HEADER.size:end]) != base_crc:
            raise ValueError("base Q4_0 / vocabulary checksum mismatch")
        self.ids = data[HEADER.size:HEADER.size + rows * 4].view("<i4")
        if self.ids.min() < 0 or self.ids.max() >= vocab or len(np.unique(self.ids)) != rows:
            raise ValueError("invalid or duplicate subset IDs")
        self.base = data[HEADER.size + rows * 4:end].reshape(rows, blocks, 18)
        self.scales = self.base[:, :, :2].copy().view("<f2").reshape(rows, blocks).astype("f")
        if not np.isfinite(self.scales).all():
            raise ValueError("nonfinite base scales")
        self.examples = data[end:].view(dtype)
        pos = self.examples["position"]
        anchors = self.examples["anchor"]
        if (pos.min() < 0 or (pos[1:] <= pos[:-1]).any() or anchors.min() < 0 or anchors.max() >= vocab):
            raise ValueError("expected one serial run with increasing positions and valid anchors")
        self.identity = (width, rows, vocab, base_crc)

    def export(self, path: Path, scales: np.ndarray):
        if scales.shape != self.scales.shape or not np.isfinite(scales).all() or np.max(np.abs(scales)) > 65504:
            raise ValueError("invalid FP16 scales")
        q4 = np.array(self.base)
        q4[:, :, :2] = scales.astype("<f2").view("u1").reshape(q4.shape[:2] + (2,))
        with path.open("xb") as f:
            f.write(HEADER.pack(b"SMTPOUT1", *self.identity, zlib.crc32(q4)))
            q4.tofile(f)


def log_softmax(x):
    x = x.astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite training inputs/logits")
    x -= x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def features(xq, q4):
    """[examples, rows, blocks]. Q8_1 stores its own FP16 sum, not d*sum(qs)."""
    ds = xq[:, :, :4].copy().view("<f2").astype("f")
    if not np.isfinite(ds).all():
        raise ValueError("nonfinite Q8_1 activation")
    x = xq[:, :, 4:].view("i1").astype("f")
    packed = q4[:, :, 2:]
    codes = np.concatenate((packed & 15, packed >> 4), axis=2).astype("f")
    # Each integer dot fits exactly in float32. Equivalent to both VDR=2
    # contributions except for FP32 reduction order (not a bitwise GPU oracle).
    dots = np.einsum("ebk,rbk->erb", x, codes)
    return dots * ds[:, None, :, 0] - 8 * ds[:, None, :, 1]


def objective(base, scales, examples, temperature, tile, gradient=False):
    scores = np.empty((len(examples), len(base)), dtype="f")
    for r in range(0, len(base), tile):
        sl = slice(r, r + tile)
        feats = features(examples["xq"], base[sl])
        scores[:, sl] = np.einsum("erb,rb->er", feats, scales[sl])
    student = log_softmax(scores / temperature)
    teacher = log_softmax(examples["teacher"] / temperature)
    p = np.exp(teacher)
    loss = float(np.sum(p * (teacher - student)) / len(examples))
    if not gradient:
        return loss
    residual = ((np.exp(student) - p) / (temperature * len(examples))).astype("f")
    grad = np.empty_like(scales)
    for r in range(0, len(base), tile):
        sl = slice(r, r + tile)
        feats = features(examples["xq"], base[sl])
        grad[sl] = np.einsum("er,erb->rb", residual[:, sl], feats)
    return loss, grad


def train(data, output, epochs=5, batch=16, tile=1024, lr=0.01, temperature=1., validation=None):
    if (min(epochs, batch, tile) < 1 or not 0 < lr <= 1 or not 0.01 <= temperature <= 100):
        raise ValueError("invalid training parameters")
    examples = data.examples
    if validation is None:
        if len(examples) < 5:
            raise ValueError("need at least five examples for a chronological holdout")
        split = 4 * len(examples) // 5
        train_set, val = examples[:split], examples[split:]
    else:
        if validation.identity != data.identity or validation.path.samefile(data.path):
            raise ValueError("validation must be a separate capture with the identical base")
        train_set, val = examples, validation.examples

    def evaluate(scales):
        total = 0.
        for start in range(0, len(val), batch):
            part = val[start:start + batch]
            total += len(part) * objective(data.base, scales, part, temperature, tile)
        return total / len(val)

    original = data.scales
    baseline = best_loss = evaluate(original)
    best = None
    print(f"train={len(train_set)} validation={len(val)} baseline_kl={baseline:.9g}")
    # Adam on multiplicative scale factors. Keep FP32 master parameters,
    # but include FP16 rounding in forward/validation (straight-through gradient).
    factor = np.ones_like(original)
    m = np.zeros_like(original)
    v = np.zeros_like(original)
    step = 0
    rng = np.random.default_rng(1101)
    rounded = original
    for epoch in range(epochs):
        order = rng.permutation(len(train_set))
        total = 0.
        for start in range(0, len(train_set), batch):
            part = train_set[order[start:start + batch]]
            loss, grad = objective(data.base, rounded, part, temperature, tile, True)
            total += loss * len(part)
            grad *= original
            step += 1
            m *= 0.9
            m += 0.1 * grad
            v *= 0.999
            v += 0.001 * grad * grad
            factor -= lr * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
            np.clip(factor, 0.5, 1.5, out=factor)
            rounded = (original * factor).astype("<f2").astype("f")
        score = evaluate(rounded)
        print(f"epoch={epoch+1} train_kl={total/len(train_set):.9g} validation_kl={score:.9g}")
        if score < best_loss:
            best_loss, best = score, rounded.copy()
    if best is None:
        raise ValueError("no held-out KL improvement after FP16 rounding; not exporting")
    data.export(output, best)
    return baseline, best_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--tile", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--temperature", type=float, default=1.)
    a = parser.parse_args()
    try:
        with np.errstate(invalid="raise", over="raise", divide="raise"):
            before, after = train(Capture(a.capture), a.out, a.epochs, a.batch, a.tile, a.lr, a.temperature,
                                  Capture(a.validation) if a.validation else None)
    except (ValueError, FloatingPointError, OSError) as e:
        parser.error(str(e))
    print(f"saved {a.out} validation_kl={after:.9g} (base={before:.9g})")


if __name__ == "__main__":
    main()
