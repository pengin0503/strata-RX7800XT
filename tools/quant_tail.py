#!/usr/bin/env python3
"""Select a GGUF tensor precision using calibration output error and a byte budget.

Use the shard containing the named tensor in each model. No weights are written.
See docs/QUANT_TAIL.md for sample collection and the independent logits gate.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_kld_gate import tail_mean
else:
    from verify_kld_gate import tail_mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine/third_party/strata-gguf-py"))
import gguf


def _read(path, name):
    reader = gguf.GGUFReader(path)
    if reader.byte_order == "S":
        raise ValueError(f"{path}: expected native byte order")
    tensor = next((t for t in reader.tensors if t.name == name), None)
    if tensor is None or not tensor.n_elements:
        raise ValueError(f"{path}: missing or empty {name}")
    return reader.fields["general.architecture"].contents(), tensor


def _rows(tensor, expert, rows):
    matrix = tensor.data if expert is None else tensor.data[expert]
    block = gguf.dequantize(matrix[rows], tensor.tensor_type).astype(np.float64)
    if not np.isfinite(block).all():
        raise ValueError(f"Nonfinite weight in {tensor.name}")
    return block


def _energy(matrix):
    return np.einsum("ij,ij->i", matrix, matrix)


def evaluate(reference, candidates, tensor, *, activations=None, ids=None, expert=None,
             max_bytes=None, max_tail=None):
    """Accumulate squared output norms per sample without materializing a full head."""
    if max_tail is not None and (not math.isfinite(max_tail) or max_tail < 0):
        raise ValueError("Invalid tail limit")
    if max_bytes is not None and max_bytes < 0:
        raise ValueError("Invalid byte budget")
    if not candidates or len(set(candidates)) != len(candidates) or reference in candidates:
        raise ValueError("Provide distinct candidates")
    arch, base = _read(reference, tensor)
    shape = tuple(map(int, base.shape))
    if expert is None:
        if len(shape) != 2:
            raise ValueError("Expected a matrix or specify --expert for a 3D tensor")
    elif len(shape) != 3 or not 0 <= expert < shape[2]:
        raise ValueError("Invalid expert for tensor")
    width, outputs = shape[:2]
    if ids is not None:
        if tensor != "token_embd.weight" or expert is not None or activations is not None:
            raise ValueError("Token IDs require a token_embd.weight matrix")
        if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu"
                or ids.min() < 0 or ids.max() >= outputs):
            raise ValueError("Expected valid token IDs")
        samples = len(ids)
    else:
        if (tensor == "token_embd.weight" or activations is None or activations.ndim != 2
                or activations.shape[1] != width or not len(activations)
                or activations.dtype.kind != "f"):
            raise ValueError(f"Expected finite projection inputs [tokens, {width}]")
        samples = len(activations)

    alternatives = []
    for path in candidates:
        other_arch, other = _read(path, tensor)
        if other_arch != arch or tuple(other.shape) != shape:
            raise ValueError(f"{path}: architecture or {tensor} dimensions differ")
        alternatives.append(other)

    signal = np.zeros(samples)
    errors = np.zeros((len(candidates), samples))
    # Stream output channels. Reuse each reference tile across all candidates.
    for start in range(0, samples if ids is not None else outputs, 128):
        block = slice(start, start + 128)
        indices = ids[block] if ids is not None else block
        ref = _rows(base, expert, indices)
        if ids is not None:
            signal[block] = _energy(ref)
            for err, other in zip(errors, alternatives):
                err[block] = _energy(_rows(other, expert, indices) - ref)
        else:
            deltas = [_rows(other, expert, indices) - ref for other in alternatives]
            for pos in range(0, samples, 512):
                batch = slice(pos, pos + 512)
                x = activations[batch].astype(np.float64, copy=False)
                if start == 0 and not np.isfinite(x).all():
                    raise ValueError("Nonfinite calibration input")
                signal[batch] += _energy(x @ ref.T)
                for err, delta in zip(errors, deltas):
                    err[batch] += _energy(x @ delta.T)

    power = float(signal.mean())
    if not math.isfinite(power) or power <= 0 or not np.isfinite(errors).all():
        raise ValueError("Invalid calibration output or zero reference energy")
    results = []
    for path, other, squared in zip(candidates, alternatives, errors):
        relative = np.sqrt(squared) / math.sqrt(power)
        tail = tail_mean(relative, 1)
        eligible = ((max_bytes is None or other.n_bytes <= max_bytes)
                    and (max_tail is None or tail <= max_tail))
        results.append(dict(path=str(path), dtype=other.tensor_type.name, tensor_bytes=other.n_bytes,
                            cvar01=tail, cvar10=tail_mean(relative, 10),
                            rms=math.sqrt(float(squared.mean()) / power),
                            peak=float(relative.max()), worst_sample=int(relative.argmax()),
                            eligible=eligible))

    def order(row):
        quality = (row["cvar01"], row["cvar10"], row["rms"])
        size = row["tensor_bytes"]
        if max_tail is not None:
            return size, *quality, row["path"]
        return *quality, size, row["path"]

    passed = [r for r in results if r["eligible"]]
    return dict(reference=str(reference), reference_dtype=base.tensor_type.name, tensor=tensor,
                expert=expert, samples=samples, max_bytes=max_bytes, max_tail=max_tail,
                candidates=results, selected=min(passed, key=order)["path"] if passed else None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path, action="append")
    parser.add_argument("--tensor", required=True)
    parser.add_argument("--expert", type=int, help="Slice index for an [expert, out, in] projection")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--activations", type=Path, help="Projection inputs [tokens, in] in .npy")
    group.add_argument("--tokens-file", type=Path, help="Embedding lookup IDs, comma or whitespace separated")
    parser.add_argument("--max-bytes", type=int, help="Whole tensor byte budget, including all experts")
    parser.add_argument("--max-tail", type=float, help="Choose smallest tensor meeting this CVaR 1%% limit")
    args = parser.parse_args(argv)
    try:
        ids = x = None
        if args.tokens_file:
            ids = np.array([int(i) for i in args.tokens_file.read_text().replace(",", " ").split()],
                           dtype=np.int64)
        else:
            x = np.load(args.activations, mmap_mode="r", allow_pickle=False)
            if not isinstance(x, np.ndarray):
                raise ValueError("Expected a single .npy array")
        report = evaluate(args.reference, args.candidate, args.tensor, activations=x, ids=ids,
                          expert=args.expert, max_bytes=args.max_bytes, max_tail=args.max_tail)
        report["calibration"] = str(args.tokens_file or args.activations)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, OverflowError, NotImplementedError, EOFError) as exc:
        parser.error(str(exc))
    return 0 if report["selected"] is not None else 1


if __name__ == "__main__":
    sys.exit(main())
