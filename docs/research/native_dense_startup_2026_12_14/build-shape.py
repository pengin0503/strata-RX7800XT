"""Build sparse directory-only Swift q4_lite fixtures. Not usable weights."""
import ast
import hashlib
import math
import struct
import sys
from pathlib import Path


# GGML type -> (elements per block, bytes per block) for this specific header.
BLOCKS = {
    0: (1, 4), 30: (1, 2), 8: (32, 34), 12: (256, 144), 13: (256, 176),
    14: (256, 210), 16: (256, 66), 17: (256, 74), 18: (256, 98),
    21: (256, 110), 22: (256, 82), 23: (256, 136), 29: (256, 56),
}
HEADER_SHA = "d2c4988b56c1358e503a79285542a9aec42cccf75aac7ea907590e14b0bf7d61"


def merged_splits(meta):
    # Use the repo's split policy without importing NumPy or the GGUF writer.
    path = Path("terminal/tools/qwen4_split_gguf.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    func = next(f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "merged_splits")
    namespace = {}
    exec(compile(ast.Module(body=[func], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["merged_splits"](meta)


def directory(source):
    # Accept a local first shard or just the requested byte range.
    with source.open("rb") as f:
        data = f.read(11_006_688)
    if hashlib.sha256(data).hexdigest() != HEADER_SHA:
        raise ValueError("Unexpected Swift header: check the revision, file and byte range")
    count, nkv = struct.unpack_from("<QQ", data, 8)
    pos = 24

    def take(fmt):
        nonlocal pos
        value = struct.unpack_from("<" + fmt, data, pos)[0]
        pos += struct.calcsize("<" + fmt)
        return value

    def read(kind):
        if kind == 8:
            return take(f"{take('Q')}s")
        if kind == 9:
            base = take("I")
            for _ in range(take("Q")):
                read(base)  # Split geometry only needs scalar metadata.
            return None
        return take("BbHhIif?  Qqd"[kind])

    meta = {}
    for _ in range(nkv):
        key = read(8).decode()
        meta[key] = read(take("I"))
    splits = merged_splits(meta)
    tensors = []
    for _ in range(count):
        name = read(8).decode()
        dims = [take("Q") for _ in range(take("I"))]
        kind = take("I")
        take("Q")  # Ignore original offset; new files have no physical payload.
        if name.startswith("blk.40.") or name == "per_layer_token_embd.weight":
            continue
        if name in splits:
            if len(dims) != 2 or dims[1] != splits[name][-1][2]:
                raise ValueError(name)
            for sub, lo, hi in splits[name]:
                tensors.append((sub, [dims[0], hi - lo], kind))
        else:
            tensors.append((name, dims, kind))
    if (pos + 31) // 32 * 32 != len(data) or (count, len(tensors)) != (911, 1021):
        raise ValueError("Unexpected tensor directory")
    print("public", count, "synthetic trunk after split", len(tensors))
    return meta, tensors


def string(s):
    encoded = s.encode()
    return struct.pack("<Q", len(encoded)) + encoded


def write_shard(path, rows, no, shards, meta, total):
    keys = [("general.architecture", "qwen4exp"), ("qwen4exp.block_count", 40)]
    for key in ("embedding_length", "expert_count", "expert_used_count",
                "attention.head_count", "attention.head_count_kv"):
        keys.append(("qwen4exp." + key, meta["qwen4exp." + key]))
    if shards > 1:
        keys.extend([("split.no", no), ("split.count", shards), ("split.tensors.count", total)])
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(rows), len(keys)))
    for key, value in keys:
        header += string(key)
        if isinstance(value, str):
            header += struct.pack("<I", 8) + string(value)
        else:
            header += struct.pack("<II", 4, value)
    offset = 0
    for name, dims, kind in rows:
        header += string(name) + struct.pack("<I", len(dims))
        header += struct.pack("<" + "Q" * len(dims), *dims) + struct.pack("<IQ", kind, offset)
        elems, size = BLOCKS[kind]
        if dims[0] % elems:
            raise ValueError(name)
        offset += math.prod(dims) // elems * size
        offset = (offset + 31) // 32 * 32
    with path.open("xb") as f:
        f.write(header)
        f.truncate((len(header) + 31) // 32 * 32 + offset)


def main(source, work):
    meta, tensors = directory(source)
    dest = work / "native_dense_swift_synthetic_shapes"
    dest.mkdir()  # Refuse to modify an existing directory.
    left, right = [], []
    for row in tensors:
        name = row[0]
        second = name.startswith("blk.") and int(name.split(".")[1]) >= 20
        (right if second else left).append(row)
    write_shard(dest / "all.gguf", tensors, 0, 1, meta, len(tensors))
    write_shard(dest / "a.gguf", left, 0, 2, meta, len(tensors))
    write_shard(dest / "b.gguf", right, 1, 2, meta, len(tensors))
    # Canonical shape references only. WeightTable skips every data row.
    with (dest / "index.txt").open("x", encoding="utf-8") as f:
        f.write(f"# align 256 pool 256 tensors {len(tensors)}\n")
        for name, dims, kind in tensors:
            cols = dims[1] if len(dims) > 1 else 1
            f.write(f"{name} 0 {4 if kind == 30 else 0} 0 0 0 0 {dims[0]} {cols} "
                    f"{0 if kind in (0, 30) else 8} 0 32 0 0 0 0 0 0 0\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python3 build-shape.py HEADER WORKDIR")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
