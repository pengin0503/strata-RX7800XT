"""Build a native dense/head GGUF sidecar without modifying the source pack."""
import argparse
import os
from pathlib import Path
import re
import struct
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine/third_party/strata-gguf-py"))
import gguf

# Only projections actually consumed by NativeDense::eligible and NativeHead.
DENSE = ("attn_qkv", "attn_gate", "ssm_out", "attn_q", "attn_k", "attn_v",
         "attn_output", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp")
PROJECTION = re.compile(r"blk\.[0-9]+\.(?:" + "|".join(DENSE) + r")\.weight")
Q8 = gguf.GGMLQuantizationType.Q8_0


def target_type(tensor):
    # NativeDense dispatches unquantized pack references through bf16_as_q8_0.
    if tensor.tensor_type == gguf.GGMLQuantizationType.BF16 and tensor.name != "output.weight":
        return tensor.tensor_type
    return Q8


def merge(x, a, b, scale):
    if a.ndim != 2 or b.ndim != 2 or not a.shape[0] or a.shape[0] != b.shape[1] or x.shape != (b.shape[0], a.shape[1]):
        raise ValueError("incompatible LoRA dimensions")
    result = x + scale * (b @ a)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite LoRA result")
    return result


def field(reader, name, default=None):
    item = reader.fields.get(name)
    return item.contents() if item is not None else default


def matrix(tensor, rows=slice(None)):
    return gguf.dequantize(tensor.data[rows], tensor.tensor_type).astype(np.float32, copy=False)


def pairs(base, adapter, scale):
    arch = field(base, "general.architecture")
    if not arch or field(adapter, "general.architecture") != arch or field(adapter, "adapter.type") != "lora":
        raise ValueError("expected a matching GGUF LoRA architecture")
    alpha = float(field(adapter, "adapter.lora.alpha", 0))
    if not np.isfinite([alpha, scale]).all() or alpha < 0:
        raise ValueError("invalid scale or alpha")
    for key in adapter.fields:
        if 'alpha' in key and key != 'adapter.lora.alpha':
            raise ValueError(f"unsupported per-tensor scaling {key}")
    parts = {t.name: t for t in adapter.tensors}
    names = {key.removesuffix(".lora_a") for key in parts if key.endswith(".lora_a")}
    if not names or set(parts) != {n + suffix for n in names for suffix in (".lora_a", ".lora_b")}:
        raise ValueError("expected complete A/B pairs only")
    result = {}
    for name in sorted(names):
        if name != "output.weight" and not PROJECTION.fullmatch(name):
            raise ValueError(f"unsupported native projection {name}")
        a, b = (matrix(parts[name + suffix]) for suffix in (".lora_a", ".lora_b"))
        if a.ndim != 2 or b.ndim != 2 or not a.shape[0] or a.shape[0] != b.shape[1]:
            raise ValueError(f"invalid LoRA rank for {name}")
        result[name] = a, b, scale * (alpha / a.shape[0] if alpha else 1)
    return result


def build(source, lora, output, scale):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    base, adapter = gguf.GGUFReader(source), gguf.GGUFReader(lora)
    for reader in (base, adapter):
        if not reader.tensors:
            raise ValueError("empty tensor directory")
        if reader.byte_order == 'S' or field(reader, 'split.count', 1) != 1 or 'split.no' in reader.fields:
            raise ValueError("requires unsplit little-endian GGUF")
    if field(base, "general.type", "model") != "model":
        raise ValueError("source must be a model")
    updates = pairs(base, adapter, scale)
    tensors = [t for t in base.tensors if t.name in ("output.weight", "blk.1.ple_key.weight")
               or PROJECTION.fullmatch(t.name)]
    missing = updates.keys() - {t.name for t in tensors}
    if missing:
        raise ValueError(f"missing targets {sorted(missing)}")
    align = base.alignment
    if not align or align > 65536 or align & (align - 1):
        raise ValueError("invalid alignment")
    # Preserve the architecture and tokenizer metadata exactly, rebuilding only the directory.
    header = bytearray(base.data[:base.tensors[0].field.offset])
    struct.pack_into("<Q", header, 8, len(tensors))
    offsets = []
    end = 0
    for t in tensors:
        kind, size = t.tensor_type, t.n_bytes
        if t.name in updates:
            a, b, _ = updates[t.name]
            if tuple(t.shape) != (a.shape[1], b.shape[0]) or a.shape[1] % 32:
                raise ValueError(f"target shape or Q8 block mismatch for {t.name}")
            kind = target_type(t)
            if kind == Q8:
                size = a.shape[1] // 32 * 34 * b.shape[0]
        name = t.name.encode()
        header.extend(struct.pack("<Q", len(name)) + name)
        header.extend(struct.pack(f"<I{len(t.shape)}QIQ", len(t.shape), *t.shape, int(kind), end))
        offsets.append(end)
        end += size + (-size % align)
    header.extend(bytes(-len(header) % align))
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "native.gguf"
        with path.open("wb") as f:
            f.write(header)
            for t, offset in zip(tensors, offsets):
                f.seek(len(header) + offset)
                if t.name not in updates:
                    t.data.tofile(f)
                    continue
                a, b, factor = updates[t.name]
                for start in range(0, b.shape[0], 512):
                    rows = slice(start, start + 512)
                    values = merge(matrix(t, rows), a, b[rows], factor)
                    if np.max(np.abs(values)) > 127 * 65504:
                        raise ValueError("Q8 scale overflow")
                    gguf.quantize(values, target_type(t)).tofile(f)
            f.truncate(len(header) + end)
        os.link(path, output)  # Atomic publication, never overwrite a model.
    print(f"{len(updates)} pairs, {len(tensors)} tensors, {output.stat().st_size} bytes")
    if "output.weight" in updates:
        print("Use both --native-head-gguf and --native-dense-gguf with this sidecar.")
    else:
        print("Use --native-dense-gguf with this sidecar and keep the original head.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "lora", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--scale", type=float, default=1.0)
    args = parser.parse_args()
    build(args.source, args.lora, args.output, args.scale)
