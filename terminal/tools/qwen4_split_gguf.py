"""tools/qwen4_split_gguf.py - a trunk-view GGUF for Qwen4-35B-A3B, from the published Unsloth file.

The published file is llama.cpp's layout: `block_count` 41 (40 trunk layers + the in-file MTP block `blk.40`) and
merged tensors (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`).  Strata's qwen4exp layout wants the trunk
alone, with those tensors apart.  This tool writes one GGUF that is exactly that:

  * `qwen4exp.block_count` = trunk (block_count - nextn_predict_layers), and `nextn_predict_layers` is dropped;
    `attention.compress_ratios` and `attention.recurrent_layers` are cut to the trunk, so the engine's geometry
    guard reads 40 and every layer keeps its GDN/QSA kind.
  * the merged tensors are split along the output dimension (GGUF ne1) in llama.cpp's order
    (src/models/qwen4exp.cpp `create_merged`): qkv then gate, beta then alpha, down then inject.  A quantized row
    is self-contained - Q8_0/Q5_K/Q4_K/IQ4_XS all block along ne0 - so the parts are byte-exact slices of the
    source rows, not a re-quantization.
  * `blk.<trunk>.*` (the MTP block) and `per_layer_token_embd.weight` (the 20B n-gram table) are left out: the
    former is a separate drafter, the latter is read from the original file with `--ple-gguf`.

    python tools/qwen4_split_gguf.py --gguf model-00001-of-00002.gguf --out model-trunk40.gguf

The output is a normal single-shard GGUF.  Use it as `--native` (and `--native-dense-gguf` where that is wanted);
start with shard 1 of a numbered set. Sibling tensors are streamed directly from their files.
Keep the original PLE table for `--ple-gguf`. For a renamed PLE-only second shard, pass its path as `--ple-gguf`.
"""
from __future__ import annotations

import argparse
import re
import sys
import tempfile
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import gguf_lib  # noqa: E402
gguf = gguf_lib()


def merged_splits(meta: dict) -> dict:
    """source name -> [(target name, first row, end row)], the output-dimension ranges llama.cpp fuses."""
    p = "qwen4exp."
    block_count = int(meta[p + "block_count"])
    n_mtp = int(meta.get(p + "nextn_predict_layers", 0) or 0)
    trunk = block_count - n_mtp
    n_embd = int(meta[p + "embedding_length"])
    state = int(meta[p + "ssm.state_size"])
    group = int(meta[p + "ssm.group_count"])
    inner = int(meta[p + "ssm.inner_size"])
    hc = int(meta[p + "hyper_connection.count"])
    lr = int(meta[p + "hyper_connection.low_rank"])
    if n_mtp < 0 or min(trunk, n_embd, state, group, inner, hc, lr) <= 0 or inner % state:
        raise ValueError("invalid trunk, SSM or hyper-connection dimensions")
    qkv_w = 2 * state * group + inner
    gate_w = inner
    beta_w = inner // state
    out = {}
    for l in range(trunk):
        b = "blk.%d." % l
        out[b + "attn_qkv_gate.weight"] = [
            (b + "attn_qkv.weight", 0, qkv_w),
            (b + "attn_gate.weight", qkv_w, qkv_w + gate_w),
        ]
        out[b + "ssm_beta_alpha.weight"] = [
            (b + "ssm_beta.weight", 0, beta_w),
            (b + "ssm_alpha.weight", beta_w, 2 * beta_w),
        ]
        out[b + "hc_attn_down_inject.weight"] = [
            (b + "hc_attn_down.weight", 0, lr),
            (b + "hc_attn_inject.weight", lr, lr + hc),
        ]
        out[b + "hc_ffn_down_inject.weight"] = [
            (b + "hc_ffn_down.weight", 0, lr),
            (b + "hc_ffn_inject.weight", lr, lr + hc),
        ]
    return out


STREAM_CHUNK_BYTES = 8 << 20  # one reusable buffer even for multi-GiB tensors


def _stream_write_gguf(w, sources: list[Path], plan: list[tuple[int, int, int]]) -> None:
    """Write header, KV and tensor-info table, then stream each (shard index, src_offset, nbytes)."""
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    w._pad(w.fout.tell())
    buf = memoryview(bytearray(min(STREAM_CHUNK_BYTES, max((size for _, _, size in plan), default=0))))
    current = None
    with ExitStack() as source:
        for index, src_off, nbytes in plan:
            if current != index:
                source.close()
                src_path = sources[index]
                fin = source.enter_context(src_path.open("rb"))
                current = index
            fin.seek(src_off)
            start = w.fout.tell()
            rem = nbytes
            while rem > 0:
                count = fin.readinto(buf[:rem])
                if not count:
                    raise IOError(f"{src_path}: unexpected EOF at offset {fin.tell()} ({rem} bytes remaining)")
                if w.fout.write(buf[:count]) != count:
                    raise OSError("short GGUF tensor write")
                rem -= count
            if w.fout.tell() - start != nbytes:
                raise ValueError(f"short write: wrote {w.fout.tell() - start}, expected {nbytes}")
            w._pad(nbytes)
    w.state = "weights"


def _aliases(a: Path, b: Path) -> bool:
    return a.resolve() == b.resolve() or (a.exists() and b.exists() and a.samefile(b))


def _write_outputs(src, outputs):
    # Stage beside each destination, even across filesystems. A short read, disk-full or
    # interruption during either copy must not replace an existing trunk with a partial GGUF.
    with ExitStack() as temps:
        staged = []
        for writer, plan in outputs:
            dest = Path(writer.path)
            folder = temps.enter_context(tempfile.TemporaryDirectory(dir=dest.parent, prefix=".split-"))
            temp = Path(folder) / dest.name
            writer.path = str(temp)
            with closing(writer):
                _stream_write_gguf(writer, src, plan)
            staged.append((temp, dest))
        for temp, dest in reversed(staged):  # publish trunk last
            temp.replace(dest)


def _source_shards(src, first, meta, destinations, ple):
    """Validate the split directory before creating any output or allocating per-layer plans."""
    match = re.fullmatch(r"(.*)-(\d{5})-of-(\d{5})\.gguf", src.name)
    count = meta.get("split.count", 1)
    total = meta.get("split.tensors.count")
    if type(count) is not int or count < 1 or meta.get("split.no", 0) != 0:
        raise ValueError("expected the first shard")
    if match and (int(match[2]) != 1 or int(match[3]) != count):
        raise ValueError("shard filename disagrees with split metadata")
    if ple and count != 2:
        raise ValueError("--ple-gguf is only for a renamed PLE-only second shard")
    if count == 1:
        return [src], [first]
    if not match or meta.get("split.no") != 0:
        raise ValueError("expected numbered shard 1 with split.no=0")
    paths = [src.with_name(f"{match[1]}-{i:05d}-of-{count:05d}.gguf") for i in range(1, count + 1)]
    for path in paths[1:]:
        if any(_aliases(path, dest) for dest in destinations):
            raise ValueError("output aliases a source GGUF shard")

    names = {t.name for t in first.tensors}
    if ple:
        if paths[1].exists() and not _aliases(ple, paths[1]):
            raise ValueError("cannot substitute an existing numbered shard")
        if any(_aliases(ple, dest) for dest in destinations):
            raise ValueError("output aliases the PLE file")
        paths[1] = ple

    readers = [first]
    for i, path in enumerate(paths[1:], 1):
        reader = gguf.GGUFReader(str(path))
        fields = reader.fields
        if ple and [t.name for t in reader.tensors] != ["per_layer_token_embd.weight"]:
            raise ValueError("--ple-gguf must contain only the PLE tensor")
        for key, expected in (("split.count", count), ("split.no", i), ("split.tensors.count", total)):
            value = fields[key].contents() if key in fields else None
            if value != expected:
                raise ValueError(f"{path.name}: inconsistent {key}")
        for key in ("general.architecture", "qwen4exp.block_count", "qwen4exp.embedding_length"):
            if key in fields and fields[key].contents() != meta[key]:
                raise ValueError(f"{path.name}: inconsistent {key}")
        for t in reader.tensors:
            if t.name in names:
                raise ValueError(f"{path.name}: duplicate tensor {t.name}")
            names.add(t.name)
        readers.append(reader)
    if total is not None and len(names) != total:
        raise ValueError("inconsistent split.tensors.count")
    return paths, readers


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="the model's shard 1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mtp-out", default=None, help="optional path to write the in-file MTP block (blk.<trunk>.*) as a separate GGUF")
    ap.add_argument("--ple-gguf", type=Path, help="renamed second shard containing only the PLE table")
    a = ap.parse_args()
    src = Path(a.gguf)
    paths = [src, Path(a.out)] + ([Path(a.mtp_out)] if a.mtp_out else [])
    if any(_aliases(path, other) for i, path in enumerate(paths) for other in paths[:i]):
        print("--gguf, --out and --mtp-out must be different files")
        return 1
    try:
        r = gguf.GGUFReader(str(src))
        meta = {k: f.contents() for k, f in r.fields.items() if not k.startswith("GGUF.")}
    except (OSError, KeyError, ValueError) as exc:
        print("cannot read source GGUF:", exc)
        return 1
    arch = meta.get("general.architecture")
    if arch != "qwen4exp":
        print("this is %r, not a qwen4exp file" % (arch,))
        return 1
    p = "qwen4exp."
    try:
        block_count = int(meta[p + "block_count"])
        n_mtp = int(meta.get(p + "nextn_predict_layers", 0) or 0)
        trunk = block_count - n_mtp
        if a.mtp_out and n_mtp <= 0:
            print("the file has no in-file MTP block (block_count %d); nothing to cut" % block_count)
            return 1
        sources, readers = _source_shards(src, r, meta, paths[1:], a.ple_gguf)
        if trunk > sum(len(reader.tensors) for reader in readers):
            print("not enough tensors for %d trunk blocks" % trunk)
            return 1
        splits = merged_splits(meta)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        print("cannot determine merged tensor geometry:", exc)
        return 1
    trunk_blocks, mtp_blocks = set(), set()

    w = gguf.GGUFWriter(a.out, arch="qwen4exp")
    w.data_alignment = r.alignment
    w_mtp = None
    if a.mtp_out:
        w_mtp = gguf.GGUFWriter(a.mtp_out, arch="qwen4exp")
        w_mtp.data_alignment = r.alignment

    for key, f in r.fields.items():
        # The output is one shard: split.count / split.no / split.tensors.count of the source would make the
        # engine and the packer look for shards beside it.
        if key.startswith("GGUF.") or key == "general.architecture" or key.startswith("split."):
            continue
        vtype = gguf.GGUFValueType(f.types[0])
        subtype = gguf.GGUFValueType(f.types[1]) if len(f.types) > 1 else None
        val = meta[key]
        if w_mtp is not None:
            mval = val
            if key == p + "block_count":
                mval = n_mtp
            elif key in (p + "attention.compress_ratios", p + "attention.recurrent_layers"):
                mval = list(val)[trunk:]
            w_mtp.add_key_value(key, mval, vtype, subtype)
        if key == p + "block_count":
            val = trunk
        elif key == p + "nextn_predict_layers":
            continue
        elif key in (p + "attention.compress_ratios", p + "attention.recurrent_layers"):
            val = list(val)[:trunk]
        w.add_key_value(key, val, vtype, subtype)

    trunk_plan: list[tuple[int, int, int]] = []
    mtp_plan: list[tuple[int, int, int]] = []
    written = 0
    mtp_written = 0
    for shard, t in ((i, t) for i, reader in enumerate(readers) for t in reader.tensors):
        src_off = int(t.data_offset)
        nbytes = int(t.n_bytes)
        if t.name == "per_layer_token_embd.weight":
            continue
        if t.name.startswith("blk."):
            block = t.name.split(".", 2)[1]
            if not block.isdigit() or int(block) >= block_count:
                print("%s: invalid block index" % t.name)
                return 1
            if int(block) >= trunk:
                mtp_blocks.add(int(block))
                if w_mtp is None:
                    continue
                w_mtp.add_tensor_info(t.name, t.data.shape, t.data.dtype, nbytes, raw_dtype=t.tensor_type)
                mtp_plan.append((shard, src_off, nbytes))
                mtp_written += 1
                continue
            trunk_blocks.add(int(block))
        if t.name in splits:
            rows = int(t.shape[1]) if len(t.shape) == 2 else 0
            expected = splits[t.name][-1][2]
            if rows != expected or nbytes <= 0 or nbytes % rows:
                print("%s: expected a 2-D tensor with %d whole output rows, got %s"
                      % (t.name, expected, tuple(t.shape)))
                return 1
            # row_bytes counts BYTES: a quantized tensor's view is already uint8, an F32/BF16 one is not.
            row_bytes = nbytes // rows
            for name, r0, r1 in splits[t.name]:
                part_nbytes = (r1 - r0) * row_bytes
                part_off = src_off + r0 * row_bytes
                w.add_tensor_info(name, (r1 - r0, row_bytes), np.uint8, part_nbytes, raw_dtype=t.tensor_type)
                trunk_plan.append((shard, part_off, part_nbytes))
                written += 1
        else:
            w.add_tensor_info(t.name, t.data.shape, t.data.dtype, nbytes, raw_dtype=t.tensor_type)
            trunk_plan.append((shard, src_off, nbytes))
            written += 1
        if written % 64 == 0:
            print("%d tensors" % written, flush=True)

    del readers, r
    if len(trunk_blocks) != trunk:
        print("partial trunk: found %d of %d blocks in the input shard" % (len(trunk_blocks), trunk))
        return 1
    outputs = [(w, trunk_plan)]
    if w_mtp is not None:
        if len(mtp_blocks) != n_mtp:
            print("missing in-file MTP tensors: found %d of %d blocks" % (len(mtp_blocks), n_mtp))
            return 1
        outputs.append((w_mtp, mtp_plan))
    _write_outputs(sources, outputs)
    if w_mtp is not None:
        print("wrote MTP %s: %d tensors" % (a.mtp_out, mtp_written))
    print("wrote %s: %d tensors, trunk %d (+%d MTP left out), %d splits"
          % (a.out, written, trunk, n_mtp, sum(len(v) for v in splits.values())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
