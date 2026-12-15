"""tools/ple_fp8_pack.py - the PLE n-gram table exactly as Qwen shipped it (FP8 E4M3), as a GGUF the engine reads.

    python tools/ple_fp8_pack.py --model <checkpoint dir> --out <ple-fp8.gguf>

Qwen3.8-Flash-Next's checkpoint stores the table as 128 shards `...ngram_embedding.shard_{k}.weight` of
[2500012, 160] F8_E4M3 with one BF16 `weight_scale`: 320,001,536 rows of 160 values, 51.2 GB. The engine used to take
it from ISTA-DASLab's GGUF as IQ4_NL (90 B/row), which is 8% off these values per row; this keeps them bit for bit.

The output is a one-tensor GGUF: `per_layer_token_embd.weight`, ne = [160, 320001536], type I8 holding the FP8 bytes
(GGUF has no FP8 type), with `strata.ple.format` = "f8_e4m3" and `strata.ple.scale` (F32). The bytes are copied
straight out of the safetensors files in shard order - nothing is decoded or rounded - so memory stays flat.

For BF16 source checkpoints (e.g. Swift), --format q8_0-fit writes ordinary
Q8_0 with fitted block scales; --format q8_0 uses the max/127 control. Both
emit the same tensor geometry and payload size, for --ple-gguf PATH. Use
--target-gguf with the matching model shard to omit unreachable trailing
allocation rows, matching the shipped Swift sidecar's size. With the same
matching target, --format q8_0-project-fit adds an offline, source K/V
projection guard. Inference still reads the same Q8_0 format.
"""
import argparse
import json
import os
import pathlib
import re
import struct
import sys
import tempfile
from bisect import bisect_right

GGUF_TYPE_STRING, GGUF_TYPE_F32, GGUF_TYPE_U32 = 8, 6, 4
GGML_TYPE_I8, GGML_TYPE_Q8_0 = 24, 8
ALIGN = 32
CHUNK = 64 << 20


def safetensors_header(path):
    with open(path, "rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError(f"missing safetensors header in {path}")
        n = struct.unpack("<Q", prefix)[0]
        if not 2 <= n <= min(100_000_000, os.fstat(f.fileno()).st_size - 8):
            raise ValueError(f"invalid safetensors header length in {path}")
        header = json.loads(f.read(n))
        if not isinstance(header, dict):
            raise ValueError(f"invalid safetensors header in {path}")
        return header, 8 + n


def gguf_string(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv_string(key, val):
    return gguf_string(key) + struct.pack("<I", GGUF_TYPE_STRING) + gguf_string(val)


def kv_f32(key, val):
    return gguf_string(key) + struct.pack("<I", GGUF_TYPE_F32) + struct.pack("<f", val)


def _target_ple_layout(gguf, dim):
    if __package__:
        from .gguf_reader import GGUFFile
    else:
        from gguf_reader import GGUFFile
    meta = GGUFFile(gguf).metadata
    arch = meta.get("general.architecture")
    prefix = f"{arch}.ple."
    offsets = meta.get(prefix + "head_offsets")
    vocabs = meta.get(prefix + "head_vocab_sizes")
    mult = meta.get(prefix + "layer_multipliers")
    ngram = meta.get(prefix + "ngram_size")
    heads = meta.get(prefix + "heads_per_ngram")
    if (not isinstance(arch, str) or not arch or type(ngram) is not int or ngram < 2
            or type(heads) is not int or heads <= 0
            or not isinstance(offsets, list) or not isinstance(vocabs, list)
            or len(offsets) != len(vocabs) or len(vocabs) != (ngram - 1) * heads
            or not isinstance(mult, list) or len(mult) != ngram
            or any(type(v) is not int or v < 0 for v in offsets + mult)
            or any(type(v) is not int or v <= 0 for v in vocabs)
            or meta.get(f"{arch}.embedding_length") != len(vocabs) * dim):
        raise ValueError("target GGUF lacks compatible PLE hash metadata")
    ends = []
    end = 0
    for off, size in zip(offsets, vocabs):
        if off != end:
            raise ValueError("target PLE heads do not cover a contiguous row prefix")
        end += size
        ends.append(end)
    return ends, mult


def _check_source_hash_layout(model, weights, prefix, ends, mult):
    pfx = prefix.removesuffix(".ngram_embedding")
    offsets = [0] + ends[:-1]
    expected = {
        "layer_multipliers": mult,
        "ngram_heads_offsets": offsets,
        "ngram_heads_vocab_sizes": [hi - lo for lo, hi in zip(offsets, ends)],
    }
    for field, target in expected.items():
        name = f"{pfx}.{field}"
        if name not in weights:
            raise ValueError(f"projection fitting requires source hash metadata {name}")
        path = model / weights[name]
        h, base = safetensors_header(path)
        tensor = h.get(name, {})
        span = tensor.get("data_offsets")
        n = len(target) * 8
        if (tensor.get("dtype") != "I64" or tensor.get("shape") != [len(target)]
                or not isinstance(span, list) or len(span) != 2
                or any(type(x) is not int for x in span) or span[0] < 0
                or span[1] - span[0] != n or base + span[1] > path.stat().st_size):
            raise ValueError(f"{name}: invalid source hash layout")
        with path.open("rb") as f:
            f.seek(base + span[0])
            raw = f.read(n)
        if len(raw) != n or list(struct.unpack(f"<{len(target)}q", raw)) != target:
            raise ValueError(f"{name}: source and target PLE hash layouts differ")


def _projection_panel(model, weights, prefix, ends, dim):
    if __package__:
        from .ple_q8_fit import projection_grams
    else:
        from ple_q8_fit import projection_grams
    heads, hidden = len(ends), len(ends) * dim
    suffix = ".ple_embedding.ngram_embedding"
    if not prefix.endswith(suffix):
        raise ValueError("projection fitting requires a matching source PLE module")
    module = prefix.removesuffix(suffix)
    result = []
    for kind in ("key", "value"):
        name = f"{module}.{kind}_proj.weight"
        if name not in weights:
            raise ValueError(f"projection fitting requires {name}")
        source = model / weights[name]
        header, base = safetensors_header(source)
        tensor = header.get(name, {})
        shape, data = tensor.get("shape"), tensor.get("data_offsets")
        if (tensor.get("dtype") != "BF16" or not isinstance(shape, list) or len(shape) != 2
                or type(shape[0]) is not int or shape[0] <= 0 or shape[1] != hidden
                or shape[0] % hidden or (kind == "value" and shape[0] != hidden)
                or not isinstance(data, list) or len(data) != 2
                or any(type(i) is not int for i in data)
                or data[0] < 0 or data[1] - data[0] != shape[0] * hidden * 2
                or base + data[1] > source.stat().st_size):
            raise ValueError(f"{name}: incompatible BF16 projection shape or payload")
        with source.open("rb") as f:
            f.seek(base + data[0])
            def chunks():
                left = data[1] - data[0]
                step = max(1, (1 << 20) // (hidden * 2)) * hidden * 2
                while left:
                    n = min(left, step)
                    raw = f.read(n)
                    if len(raw) != n:
                        raise ValueError(f"short projection read in {source}")
                    left -= n
                    yield raw
            result.append(projection_grams(chunks(), heads, dim))
    return result


def pack_bf16_q8_0(model, out, weight_map, *, fit, target=None, projected=False):
    if __package__:
        from .ple_q8_fit import encode_bf16_q8_0, encode_projected_q8_0
    else:
        from ple_q8_fit import encode_bf16_q8_0, encode_projected_q8_0

    shards = {}
    prefixes = set()
    for name in weight_map:
        match = re.fullmatch(r"(.*\.ngram_embedding)\.shard_([0-9]+)\.weight", name)
        if match:
            prefix, idx = match[1], int(match[2])
            prefixes.add(prefix)
            if idx in shards:
                raise ValueError(f"duplicate PLE shard index {idx}")
            shards[idx] = name
    if len(prefixes) != 1 or sorted(shards) != list(range(len(shards))):
        raise ValueError("expected one n-gram table with contiguous shard indices starting at zero")
    prefix = next(iter(prefixes))
    if any(key.startswith(prefix + ".weight_scale") for key in weight_map):
        raise ValueError("Q8_0 conversion requires an unscaled BF16 source")

    rows, dim = 0, None
    parts, headers = [], {}
    if out.exists():
        sources = (model / path for path in set(weight_map.values()))
        if (out.samefile(model / "model.safetensors.index.json") or
                (target is not None and out.samefile(target)) or
                any(source.exists() and out.samefile(source) for source in sources)):
            raise ValueError("PLE output cannot overwrite a checkpoint input or target GGUF")
    for i in range(len(shards)):
        name = shards[i]
        path = model / weight_map[name]
        if path not in headers:
            headers[path] = safetensors_header(path)
        header, base = headers[path]
        t = header.get(name, {})
        shape = t.get("shape")
        offsets = t.get("data_offsets")
        if (t.get("dtype") != "BF16" or not isinstance(shape, list) or len(shape) != 2
                or any(type(d) is not int or d <= 0 for d in shape)
                or not isinstance(offsets, list) or len(offsets) != 2 or any(type(d) is not int for d in offsets)):
            raise ValueError(f"{name} is not a valid two-dimensional BF16 tensor")
        n, width = shape
        lo, hi = offsets
        if (width % 32 or (dim is not None and width != dim) or lo < 0
                or hi - lo != n * width * 2 or base + hi > path.stat().st_size):
            raise ValueError(f"{name}: inconsistent shape or data offsets")
        parts.append((path, base + lo, hi - lo))
        dim, rows = width, rows + n

    if projected and target is None:
        raise ValueError("projection fitting requires --target-gguf")
    if target is not None:
        ends, mult = _target_ple_layout(target, dim)
        needed = ends[-1]
        if needed > rows:
            raise ValueError(f"target PLE references {needed:,} rows, source has only {rows:,}")
        if needed != rows:
            print(f"omitting {rows - needed:,} trailing rows outside the target PLE hash range")
        rows = needed
    if projected:
        _check_source_hash_layout(model, weight_map, prefix, ends, mult)
        key, value = _projection_panel(model, weight_map, prefix, ends, dim)

    # Match the published sidecar's aligned Direct-read data start.
    align = 4096
    kvs = [kv_string("general.architecture", "strata-ple"),
           gguf_string("general.alignment") + struct.pack("<II", GGUF_TYPE_U32, align),
           kv_string("general.name", "PLE n-gram table, BF16 to Q8_0"),
           kv_string("strata.ple.source", model.name),
           kv_string("strata.ple.quantizer", "q8_0-project-fit-v1" if projected else
                     ("q8_0-fit-v1" if fit else "q8_0-max-v1"))]
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kvs)) + b"".join(kvs)
    head += gguf_string("per_layer_token_embd.weight") + struct.pack("<IQQIQ", 2, dim, rows, GGML_TYPE_Q8_0, 0)
    head += b"\0" * ((-len(head)) % align)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile("wb", prefix=".ple-", suffix=".part", dir=out.parent, delete=False) as w:
            tmp = pathlib.Path(w.name)
            w.write(head)
            row_bytes = dim * 2
            left = rows * row_bytes
            row = 0
            for path, off, nbytes in parts:
                if left == 0:
                    break
                nbytes = min(left, nbytes)
                left -= nbytes
                with path.open("rb") as f:
                    f.seek(off)
                    while nbytes:
                        if projected:
                            head_id = bisect_right(ends, row)
                            batch_rows = min(max(1, (1 << 20) // row_bytes),
                                             nbytes // row_bytes, ends[head_id] - row)
                            size = batch_rows * row_bytes
                        else:
                            size = min(1 << 20, nbytes)  # BF16 blocks of 64 source bytes
                        raw = f.read(size)
                        if len(raw) != size:
                            raise ValueError(f"short read in {path}")
                        if projected:
                            w.write(encode_projected_q8_0(raw, key[head_id], value[head_id]))
                            row += batch_rows
                        else:
                            w.write(encode_bf16_q8_0(raw, fit=fit))
                        nbytes -= size
            if w.tell() != len(head) + rows * (dim // 32) * 34:
                raise ValueError("Q8_0 output size check failed")
            w.flush()
            os.fsync(w.fileno())
        tmp.replace(out)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    mode = "projection fit" if projected else ("fitted" if fit else "max/127")
    print(f"wrote {out} ({rows:,} x {dim} Q8_0, {mode})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="the checkpoint directory (model.safetensors.index.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--format", choices=("fp8", "q8_0", "q8_0-fit", "q8_0-project-fit"), default="fp8")
    ap.add_argument("--target-gguf", type=pathlib.Path, help="matching model shard for Q8 PLE hash extent")
    a = ap.parse_args()
    if a.target_gguf is not None and a.format == "fp8":
        ap.error("--target-gguf is only available for the BF16-to-Q8 formats")
    model, out = pathlib.Path(a.model), pathlib.Path(a.out)
    wmap = json.loads((model / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]

    if a.format != "fp8":
        try:
            pack_bf16_q8_0(model, out, wmap, fit=a.format != "q8_0",
                           target=a.target_gguf, projected=a.format == "q8_0-project-fit")
        except (ValueError, OSError, ImportError) as exc:
            ap.exit(1, f"PLE Q8_0: {exc}\n")
        return

    shards = {}
    scale_name = None
    for name in wmap:
        if ".ngram_embedding.shard_" in name and name.endswith(".weight"):
            shards[int(name.rsplit(".shard_", 1)[1].split(".")[0])] = name
        elif name.endswith(".ngram_embedding.weight_scale"):
            scale_name = name
    if not shards or scale_name is None:
        sys.exit("no ngram_embedding shards / weight_scale in " + str(model))
    if sorted(shards) != list(range(len(shards))):
        sys.exit("the n-gram shards are not numbered 0..%d without gaps" % (len(shards) - 1))

    hdr, base = safetensors_header(model / wmap[scale_name])
    t = hdr[scale_name]
    if t["dtype"] != "BF16" or t["shape"] not in ([1], []):
        sys.exit("unexpected weight_scale: %s %s" % (t["dtype"], t["shape"]))
    with open(model / wmap[scale_name], "rb") as f:
        f.seek(base + t["data_offsets"][0])
        (bits,) = struct.unpack("<H", f.read(2))
    scale = struct.unpack("<f", struct.pack("<I", bits << 16))[0]

    parts, rows, dim = [], 0, None
    for k in range(len(shards)):
        name = shards[k]
        hdr, base = safetensors_header(model / wmap[name])
        t = hdr[name]
        if t["dtype"] != "F8_E4M3" or len(t["shape"]) != 2:
            sys.exit("%s is %s %s, not a 2-D F8_E4M3 tensor" % (name, t["dtype"], t["shape"]))
        if dim is None:
            dim = t["shape"][1]
        if t["shape"][1] != dim or t["data_offsets"][1] - t["data_offsets"][0] != t["shape"][0] * dim:
            sys.exit("%s: inconsistent shape %s" % (name, t["shape"]))
        parts.append((model / wmap[name], base + t["data_offsets"][0], t["shape"][0] * dim))
        rows += t["shape"][0]
    print("%d shards, %d rows x %d, scale %.9g, %.2f GB" % (len(parts), rows, dim, scale, rows * dim / 1e9), flush=True)

    kvs = [kv_string("general.architecture", "strata-ple"),
           kv_string("general.name", "PLE n-gram table, FP8 E4M3 as shipped"),
           kv_string("strata.ple.format", "f8_e4m3"),
           kv_f32("strata.ple.scale", scale),
           kv_string("strata.ple.source", model.name)]
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kvs)) + b"".join(kvs)
    head += gguf_string("per_layer_token_embd.weight") + struct.pack("<I", 2) + struct.pack("<QQ", dim, rows)
    head += struct.pack("<I", GGML_TYPE_I8) + struct.pack("<Q", 0)
    head += b"\0" * ((-len(head)) % ALIGN)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    written = 0
    with open(tmp, "wb") as w:
        w.write(head)
        for i, (path, off, n) in enumerate(parts):
            with open(path, "rb") as f:
                f.seek(off)
                left = n
                while left:
                    b = f.read(min(CHUNK, left))
                    if not b:
                        sys.exit("short read in " + str(path))
                    w.write(b)
                    left -= len(b)
            written += n
            if i % 16 == 15 or i == len(parts) - 1:
                print("  %3d/%d shards, %.1f GB" % (i + 1, len(parts), written / 1e9), flush=True)
    if tmp.stat().st_size != len(head) + rows * dim:
        sys.exit("size check failed: %d != %d" % (tmp.stat().st_size, len(head) + rows * dim))
    tmp.replace(out)
    print("wrote %s (%d rows x %d FP8, header %d B)" % (out, rows, dim, len(head)))


if __name__ == "__main__":
    main()
