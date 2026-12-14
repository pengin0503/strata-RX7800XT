#!/usr/bin/env python3
"""
convert_ple_to_cp2.py — Strata PR #14 Package B
Converts a PLE GGUF tensor (Q4_0 / IQ4_NL / Q4_1 / Q4_K / Q5_0 / Q8_0 / F16 / BF16 / F32)
into a 2-bit Centroid/Lloyd-Max (.ple2) table binary-compatible with
engine/include/strata/ngram/ple_cp2.hpp and engine/src/ngram/ple_reader.cpp.

Binary format (.ple2, little-endian):
  Header (24 bytes):
    char     magic[4]   = "PLCP"
    uint32_t version    = 1
    uint64_t n_vocab    = number of rows
    uint32_t dim        = elements per row
    uint32_t row_bytes  = 16 + (dim + 3) // 4
  Payload (n_vocab * row_bytes bytes):
    Per row:
      float32  centroids[4]          (16 bytes, sorted 4-level Lloyd-Max codebook)
      uint8_t  codes[(dim + 3) // 4] (packed 2-bit indices, LSB-first: elem i at (i&3)*2)

For per_layer_token_embd.weight, conversion also writes <output>.src. The opt-in
Linux Direct Q8_0 reader checks both local file identities and geometry, not a
full source scan on every launch. After copying the files, run this tool with
the same input and -o arguments plus --verify to rehash both and rebind them.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import struct
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import BinaryIO, Dict, Iterator, List, Optional, Tuple

import numpy as np

PLCP_MAGIC = b"PLCP"
PLCP_VERSION = 1
PLCP_HEADER_FMT = "<4sIQII"
PLCP_HEADER_SIZE = struct.calcsize(PLCP_HEADER_FMT)
assert PLCP_HEADER_SIZE == 24
_BINDING = struct.Struct("<8s14Q32s32s")  # mirrors Cp2Binding in ple_reader.cpp
_BINDING_MAGIC = b"PLCPsrc1"

# GGML tensor type IDs (subset relevant to PLE GGUF tables)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_IQ4_NL = 20
GGML_TYPE_BF16 = 30

GGML_TYPE_NAMES: Dict[int, str] = {
    GGML_TYPE_F32: "F32",
    GGML_TYPE_F16: "F16",
    GGML_TYPE_Q4_0: "Q4_0",
    GGML_TYPE_Q4_1: "Q4_1",
    GGML_TYPE_Q5_0: "Q5_0",
    GGML_TYPE_Q8_0: "Q8_0",
    GGML_TYPE_Q4_K: "Q4_K",
    GGML_TYPE_IQ4_NL: "IQ4_NL",
    GGML_TYPE_BF16: "BF16",
}

# (block_elements, block_bytes)
GGML_BLOCK_INFO: Dict[int, Tuple[int, int]] = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_Q4_0: (32, 18),
    GGML_TYPE_Q4_1: (32, 20),
    GGML_TYPE_Q5_0: (32, 22),
    GGML_TYPE_Q8_0: (32, 34),
    GGML_TYPE_Q4_K: (256, 144),
    GGML_TYPE_IQ4_NL: (32, 18),
    GGML_TYPE_BF16: (1, 2),
}

# Exact IQ4_NL lookup table from engine/src/kernels/ngram.cpp
IQ4_NL_LUT = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)
_CP2_INIT = (np.arange(4, dtype=np.float32) + np.float32(0.5))[None, :]
_Q5_0_SHIFTS_LO = np.arange(16, dtype=np.uint32)[None, :]
_Q5_0_SHIFTS_HI = (np.arange(16, dtype=np.uint32) + np.uint32(16))[None, :]
_MAX_GGUF_ARRAY_DEPTH = 8
_MAX_GGUF_DIMS = 8


def ple_cp2_row_bytes(dim: int) -> int:
    if isinstance(dim, bool) or dim < 0:
        raise ValueError(f"dim must be a non-negative integer, got {dim!r}")
    return 16 + (dim + 3) // 4


@contextmanager
def _atomic_binary_writer(path: str) -> Iterator[BinaryIO]:
    abs_out = os.path.abspath(path)
    out_dir = os.path.dirname(abs_out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=out_dir or ".",
            prefix=f".{os.path.basename(abs_out)}.",
            suffix=".tmp",
            delete=False,
        ) as fout:
            tmp_path = fout.name
            yield fout
            fout.flush()
            os.fsync(fout.fileno())
        os.replace(tmp_path, abs_out)
    except BaseException:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def quantize_rows_cp2(rows_f32: np.ndarray) -> np.ndarray:
    """
    Quantize a batch of FP32 rows [N, dim] into packed CP2 bytes [N, row_bytes].
    Exact vectorized match of strata::ngram::ple_cp2_quantize_row in ple_cp2.hpp.
    """
    rows = np.ascontiguousarray(rows_f32, dtype=np.float32)
    if rows.ndim != 2:
        raise ValueError(f"Expected 2D array [N, dim], got shape {rows.shape}")
    n_rows, dim = rows.shape
    rb = ple_cp2_row_bytes(dim)
    if n_rows == 0 or dim == 0:
        return np.zeros((n_rows, rb), dtype=np.uint8)
    if not np.all(np.isfinite(rows)):
        raise ValueError("quantize_rows_cp2 input contains non-finite (NaN/Inf) values")

    mn = rows.min(axis=1, keepdims=True)
    mx = rows.max(axis=1, keepdims=True)
    centroids = mn + (mx - mn) * _CP2_INIT * np.float32(0.25)  # [N, 4] float32

    # 4 fast Lloyd-Max refinement iterations (exact match to ple_cp2.hpp)
    half = np.float32(0.5)

    def _assign_buckets(c: np.ndarray) -> np.ndarray:
        t0 = half * (c[:, 0:1] + c[:, 1:2])
        t1 = half * (c[:, 1:2] + c[:, 2:3])
        t2 = half * (c[:, 2:3] + c[:, 3:4])
        # Both branches fit in a byte. No int64 [rows, dim] temporaries.
        return np.where(rows >= t1, np.uint8(2) + (rows >= t2), rows >= t0)

    # One ordered traversal for all four buckets. A masked np.sum uses a
    # different reduction order; even a 1-ulp center change can flip a code
    # in the next iteration. add.at updates repeated indices in source order,
    # matching the scalar FP32 loop in ple_cp2_quantize_row.
    offsets = np.arange(n_rows, dtype=np.intp)[:, None] * 4
    sums = np.empty_like(centroids)
    for _ in range(4):
        indices = (offsets + _assign_buckets(centroids)).ravel()
        counts = np.bincount(indices, minlength=n_rows * 4).reshape(n_rows, 4)
        sums.fill(0)
        np.add.at(sums.ravel(), indices, rows.ravel())
        np.divide(sums, counts.astype(np.float32), out=centroids, where=counts != 0)
        del indices

    if not np.isfinite(centroids).all():
        raise ValueError("CP2 quantization overflow")
    codes_idx = _assign_buckets(centroids)

    n_code_bytes = (dim + 3) // 4
    pad = n_code_bytes * 4 - dim
    if pad > 0:
        codes_idx = np.pad(codes_idx, ((0, 0), (0, pad)), mode="constant", constant_values=0)
    codes_4 = codes_idx.reshape(n_rows, n_code_bytes, 4)
    packed = (
        codes_4[:, :, 0]
        | (codes_4[:, :, 1] << np.uint8(2))
        | (codes_4[:, :, 2] << np.uint8(4))
        | (codes_4[:, :, 3] << np.uint8(6))
    )

    out = np.empty((n_rows, rb), dtype=np.uint8)
    out[:, :16] = np.ascontiguousarray(centroids, dtype="<f4").view(np.uint8).reshape(n_rows, 16)
    out[:, 16:] = packed
    return out


def dequantize_rows_cp2(packed_rows: np.ndarray, dim: int) -> np.ndarray:
    """
    Dequantize packed CP2 rows [N, row_bytes] back to FP32 [N, dim].
    Exact match of strata::ngram::ple_cp2_dequantize_row in ple_cp2.hpp.
    """
    if dim < 0:
        raise ValueError(f"dim must be non-negative, got {dim}")
    rb = ple_cp2_row_bytes(dim)
    if packed_rows.ndim != 2 or packed_rows.shape[1] != rb:
        raise ValueError(f"Expected shape [N, {rb}], got {packed_rows.shape}")
    n_rows = packed_rows.shape[0]
    if n_rows == 0 or dim == 0:
        return np.zeros((n_rows, dim), dtype=np.float32)
    centroids = np.ascontiguousarray(packed_rows[:, :16]).view("<f4").reshape(n_rows, 4)
    codes = packed_rows[:, 16:]  # [N, n_code_bytes]
    n_code_bytes = codes.shape[1]

    idx = np.empty((n_rows, n_code_bytes * 4), dtype=np.uint8)
    idx[:, 0::4] = codes & 0x03
    idx[:, 1::4] = (codes >> 2) & 0x03
    idx[:, 2::4] = (codes >> 4) & 0x03
    idx[:, 3::4] = (codes >> 6) & 0x03
    idx = idx[:, :dim]
    return np.take_along_axis(centroids, idx, axis=1).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Minimal standalone GGUF v2/v3 reader + dequantizers
# ---------------------------------------------------------------------------

GGUF_VAL_SCALAR_FMTS: Dict[int, Tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}


@dataclass
class GgufTensorInfo:
    name: str
    dims: Tuple[int, ...]
    ggml_type: int
    offset: int


@dataclass
class GgufHeader:
    version: int
    alignment: int
    data_start: int
    metadata: Dict[str, object]
    tensors: List[GgufTensorInfo]


def _stream_size(fp: BinaryIO) -> Optional[int]:
    try:
        return os.fstat(fp.fileno()).st_size
    except (OSError, AttributeError, io.UnsupportedOperation):
        return None


def _read_exact(fp: BinaryIO, n: int, file_size: Optional[int] = None) -> bytes:
    if n < 0 or (file_size is not None and fp.tell() + n > file_size):
        raise EOFError(f"Out-of-bounds read: wanted {n} bytes")
    buf = fp.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF: wanted {n} bytes, got {len(buf)}")
    return buf


def _seek_checked(fp: BinaryIO, offset: int, file_size: Optional[int] = None) -> None:
    if offset < 0 or (file_size is not None and fp.tell() + offset > file_size):
        raise EOFError(f"Out-of-bounds seek: {offset} bytes")
    fp.seek(offset, os.SEEK_CUR)


def _read_gguf_string(fp: BinaryIO, file_size: Optional[int] = None) -> str:
    (length,) = struct.unpack("<Q", _read_exact(fp, 8, file_size))
    return _read_exact(fp, length, file_size).decode("utf-8", errors="replace")


def _read_gguf_value(
    fp: BinaryIO, vtype: int, keep: bool, file_size: Optional[int] = None, depth: int = 0
) -> object:
    if depth > _MAX_GGUF_ARRAY_DEPTH:
        raise ValueError(f"GGUF array nesting exceeds limit ({_MAX_GGUF_ARRAY_DEPTH})")
    if vtype in GGUF_VAL_SCALAR_FMTS:
        fmt, sz = GGUF_VAL_SCALAR_FMTS[vtype]
        raw = _read_exact(fp, sz, file_size)
        return struct.unpack(fmt, raw)[0] if keep else None
    if vtype == 8:  # STRING
        (length,) = struct.unpack("<Q", _read_exact(fp, 8, file_size))
        if keep:
            return _read_exact(fp, length, file_size).decode("utf-8", errors="replace")
        _seek_checked(fp, length, file_size)
        return None
    if vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", _read_exact(fp, 12, file_size))
        if elem_type in GGUF_VAL_SCALAR_FMTS and not keep:
            _, sz = GGUF_VAL_SCALAR_FMTS[elem_type]
            _seek_checked(fp, sz * count, file_size)
            return None
        if keep:
            return [_read_gguf_value(fp, elem_type, True, file_size, depth + 1) for _ in range(count)]
        for _ in range(count):
            _read_gguf_value(fp, elem_type, False, file_size, depth + 1)
        return None
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def parse_gguf_header(fp: BinaryIO) -> GgufHeader:
    file_size = _stream_size(fp)
    magic = _read_exact(fp, 4, file_size)
    if magic != b"GGUF":
        raise ValueError(f"Not a GGUF file (magic={magic!r})")
    version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(fp, 20, file_size))
    if version not in (2, 3):
        raise ValueError(f"Unsupported GGUF version {version} (expected 2 or 3)")

    keep_keys = {"general.alignment", "general.architecture", "strata.ple.format", "strata.ple.scale"}
    metadata: Dict[str, object] = {}
    for _ in range(kv_count):
        key = _read_gguf_string(fp, file_size)
        (vtype,) = struct.unpack("<I", _read_exact(fp, 4, file_size))
        keep = key in keep_keys
        val = _read_gguf_value(fp, vtype, keep, file_size)
        if keep:
            metadata[key] = val

    tensors: List[GgufTensorInfo] = []
    for _ in range(tensor_count):
        name = _read_gguf_string(fp, file_size)
        (n_dims,) = struct.unpack("<I", _read_exact(fp, 4, file_size))
        if n_dims > _MAX_GGUF_DIMS:
            raise ValueError(f"Tensor '{name}' has excessive n_dims={n_dims} (limit {_MAX_GGUF_DIMS})")
        dims = struct.unpack(f"<{n_dims}Q", _read_exact(fp, 8 * n_dims, file_size))
        ggml_type, offset = struct.unpack("<IQ", _read_exact(fp, 12, file_size))
        tensors.append(GgufTensorInfo(name=name, dims=dims, ggml_type=ggml_type, offset=offset))

    raw_align = metadata.get("general.alignment", 32)
    if isinstance(raw_align, bool) or not isinstance(raw_align, int) or raw_align <= 0:
        raise ValueError(f"Invalid GGUF alignment: {raw_align!r}")
    alignment = raw_align
    pos = fp.tell()
    data_start = ((pos + alignment - 1) // alignment) * alignment
    return GgufHeader(
        version=version,
        alignment=alignment,
        data_start=data_start,
        metadata=metadata,
        tensors=tensors,
    )


def dequantize_chunk_to_f32(raw_bytes: bytes, n_rows: int, dim: int, ggml_type: int) -> np.ndarray:
    """Dequantize a chunk of `n_rows` rows (each `dim` elements) into FP32 [n_rows, dim]."""
    if n_rows < 0 or dim < 0:
        raise ValueError(f"n_rows and dim must be non-negative, got n_rows={n_rows}, dim={dim}")
    if ggml_type in GGML_BLOCK_INFO:
        blk_elems, blk_bytes = GGML_BLOCK_INFO[ggml_type]
        if dim % blk_elems != 0:
            raise ValueError(
                f"{GGML_TYPE_NAMES.get(ggml_type, ggml_type)} requires dim % {blk_elems} == 0, got {dim}"
            )
        expected_bytes = n_rows * (dim // blk_elems) * blk_bytes
        if len(raw_bytes) != expected_bytes:
            raise ValueError(
                f"Buffer size mismatch for type {ggml_type}: expected {expected_bytes} B, got {len(raw_bytes)} B"
            )
    if ggml_type == GGML_TYPE_F32:
        return np.frombuffer(raw_bytes, dtype="<f4").reshape(n_rows, dim).copy()

    if ggml_type == GGML_TYPE_F16:
        return np.frombuffer(raw_bytes, dtype="<f2").reshape(n_rows, dim).astype(np.float32)

    if ggml_type == GGML_TYPE_BF16:
        u16 = np.frombuffer(raw_bytes, dtype="<u2").reshape(n_rows, dim)
        u32 = u16.astype(np.uint32) << np.uint32(16)
        return u32.view(np.float32)

    if ggml_type == GGML_TYPE_Q4_0:
        n_blocks = n_rows * (dim // 32)
        arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_blocks, 18)
        d = arr[:, :2].copy().view("<f2").astype(np.float32)  # [n_blocks, 1]
        qs = arr[:, 2:]  # [n_blocks, 16]
        lo = (qs & 0x0F).astype(np.float32) - np.float32(8.0)
        hi = (qs >> 4).astype(np.float32) - np.float32(8.0)
        vals = np.concatenate([lo, hi], axis=1) * d
        return vals.reshape(n_rows, dim)

    if ggml_type == GGML_TYPE_IQ4_NL:
        n_blocks = n_rows * (dim // 32)
        arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_blocks, 18)
        d = arr[:, :2].copy().view("<f2").astype(np.float32)
        qs = arr[:, 2:]
        lo = IQ4_NL_LUT[qs & 0x0F]
        hi = IQ4_NL_LUT[qs >> 4]
        vals = np.concatenate([lo, hi], axis=1) * d
        return vals.reshape(n_rows, dim)

    if ggml_type == GGML_TYPE_Q4_1:
        n_blocks = n_rows * (dim // 32)
        arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_blocks, 20)
        d = arr[:, :2].copy().view("<f2").astype(np.float32)
        m = arr[:, 2:4].copy().view("<f2").astype(np.float32)
        qs = arr[:, 4:]
        lo = (qs & 0x0F).astype(np.float32)
        hi = (qs >> 4).astype(np.float32)
        vals = np.concatenate([lo, hi], axis=1) * d + m
        return vals.reshape(n_rows, dim)

    if ggml_type == GGML_TYPE_Q5_0:
        n_blocks = n_rows * (dim // 32)
        arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_blocks, 22)
        d = arr[:, :2].copy().view("<f2").astype(np.float32)
        qh = arr[:, 2:6].copy().view("<u4")  # [n_blocks, 1]
        qs = arr[:, 6:]  # [n_blocks, 16]
        hb_lo = ((qh >> _Q5_0_SHIFTS_LO) & 1).astype(np.int32) << 4
        hb_hi = ((qh >> _Q5_0_SHIFTS_HI) & 1).astype(np.int32) << 4
        lo = ((qs & 0x0F).astype(np.int32) | hb_lo) - 16
        hi = ((qs >> 4).astype(np.int32) | hb_hi) - 16
        vals = np.concatenate([lo, hi], axis=1).astype(np.float32) * d
        return vals.reshape(n_rows, dim)

    if ggml_type == GGML_TYPE_Q8_0:
        n_blocks = n_rows * (dim // 32)
        arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_blocks, 34)
        d = arr[:, :2].copy().view("<f2").astype(np.float32)
        qs = arr[:, 2:].view(np.int8)
        return np.multiply(qs, d, dtype=np.float32).reshape(n_rows, dim)

    if ggml_type == GGML_TYPE_Q4_K:
        n_sb = n_rows * (dim // 256)
        arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_sb, 144)
        d = arr[:, 0:2].copy().view("<f2").astype(np.float32)      # [n_sb, 1]
        dmin = arr[:, 2:4].copy().view("<f2").astype(np.float32)   # [n_sb, 1]
        sc = arr[:, 4:16]                                          # [n_sb, 12]
        qs = arr[:, 16:144]                                        # [n_sb, 128]
        out = np.empty((n_sb, 256), dtype=np.float32)
        for j in range(4):
            # 6-bit scale/min unpacking per ggml get_scale_min_k4
            is0 = 2 * j
            is1 = 2 * j + 1
            if is0 < 4:
                sc0 = (sc[:, is0] & 63).astype(np.float32)[:, None]
                m0 = (sc[:, is0 + 4] & 63).astype(np.float32)[:, None]
                sc1 = (sc[:, is1] & 63).astype(np.float32)[:, None]
                m1 = (sc[:, is1 + 4] & 63).astype(np.float32)[:, None]
            else:
                sc0 = ((sc[:, is0 + 4] & 0x0F) | ((sc[:, is0 - 4] >> 6) << 4)).astype(np.float32)[:, None]
                m0 = ((sc[:, is0 + 4] >> 4) | ((sc[:, is0] >> 6) << 4)).astype(np.float32)[:, None]
                sc1 = ((sc[:, is1 + 4] & 0x0F) | ((sc[:, is1 - 4] >> 6) << 4)).astype(np.float32)[:, None]
                m1 = ((sc[:, is1 + 4] >> 4) | ((sc[:, is1] >> 6) << 4)).astype(np.float32)[:, None]
            qchunk = qs[:, j * 32 : (j + 1) * 32]
            out[:, j * 64 : j * 64 + 32] = (d * sc0) * (qchunk & 0x0F).astype(np.float32) - (dmin * m0)
            out[:, j * 64 + 32 : j * 64 + 64] = (d * sc1) * (qchunk >> 4).astype(np.float32) - (dmin * m1)
        return out.reshape(n_rows, dim)

    raise ValueError(f"Unsupported GGML tensor type id={ggml_type}")


def select_ple_tensor(header: GgufHeader, tensor_name: Optional[str]) -> GgufTensorInfo:
    if tensor_name:
        for t in header.tensors:
            if t.name == tensor_name:
                return t
        avail = ", ".join(t.name for t in header.tensors[:10])
        raise KeyError(f"Tensor '{tensor_name}' not found in GGUF (available: {avail})")

    for t in header.tensors:
        if t.name == "per_layer_token_embd.weight":
            return t

    # The ordinary tokenizer embedding in a full/trunk GGUF is NOT PLE.
    # Single-tensor exports and explicit --tensor overrides remain supported.

    if len(header.tensors) == 1:
        return header.tensors[0]

    # A substring match also selects blk.N.ple_key/ple_value projections.
    # Nonstandard multi-tensor layouts must name their table explicitly.
    avail = ", ".join(t.name for t in header.tensors[:10])
    raise KeyError(f"Could not auto-detect PLE tensor; specify --tensor (available: {avail})")


def _stamp(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _write_binding(src, dst, src_stat, dst_stat, geometry, src_digest, dst_digest):
    if _stamp(os.stat(src)) != src_stat or _stamp(os.stat(dst)) != dst_stat:
        raise ValueError("PLE input or output changed while binding; refusing stale identity")
    with _atomic_binary_writer(os.fspath(dst) + ".src") as f:
        f.write(_BINDING.pack(_BINDING_MAGIC, *src_stat, *dst_stat, *geometry, src_digest, dst_digest))


def _digest_stream(f, size):
    digest = hashlib.sha256()
    while size:
        chunk = f.read(min(1 << 20, size))
        if not chunk:
            raise EOFError("short read during PLE verification")
        digest.update(chunk)
        size -= len(chunk)
    return digest.digest()


def verify_binding(src, dst):
    """Verify the GGUF tensor + full PLCP by content and refresh their local identity only on success."""
    with open(os.fspath(dst) + ".src", "rb") as f:
        raw = f.read(_BINDING.size + 1)
    if len(raw) != _BINDING.size or not raw.startswith(_BINDING_MAGIC):
        raise ValueError("invalid PLE binding; reconvert the original GGUF")
    values = _BINDING.unpack(raw)
    with open(src, "rb") as fin, open(dst, "rb") as fout:
        src_stat, dst_stat = _stamp(os.fstat(fin.fileno())), _stamp(os.fstat(fout.fileno()))
        header = parse_gguf_header(fin)
        tensor = select_ple_tensor(header, "per_layer_token_embd.weight")
        dim, n_rows = tensor.dims
        offset = header.data_start + tensor.offset
        geometry = offset, n_rows, dim, tensor.ggml_type
        if geometry != values[11:15]:
            raise ValueError("PLE source geometry changed")
        block, width = GGML_BLOCK_INFO[tensor.ggml_type]
        fin.seek(offset)
        a = _digest_stream(fin, n_rows * (dim // block) * width)
        b = _digest_stream(fout, dst_stat[2])
        if (a, b) != values[-2:]:
            raise ValueError("PLE source or CP2 output SHA-256 mismatch; reconvert the original GGUF")
    _write_binding(src, dst, src_stat, dst_stat, geometry, a, b)


def convert_gguf_to_ple2(
    input_gguf: str,
    output_ple2: str,
    tensor_name: Optional[str] = None,
    chunk_rows: int = 4096,
    quiet: bool = False,
) -> Dict[str, object]:
    if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows <= 0:
        raise ValueError(f"chunk_rows must be a positive integer, got {chunk_rows!r}")
    if os.path.exists(output_ple2) and os.path.samefile(input_gguf, output_ple2):
        raise ValueError("the .ple2 destination cannot be the input GGUF")
    t0 = time.perf_counter()
    with open(input_gguf, "rb") as fin:
        src_stat = _stamp(os.fstat(fin.fileno()))
        header = parse_gguf_header(fin)
        tensor = select_ple_tensor(header, tensor_name)
        if len(tensor.dims) != 2:
            raise ValueError(f"Expected 2D tensor, got {tensor.name} dims={tensor.dims}")
        if tensor.ggml_type not in GGML_BLOCK_INFO:
            raise ValueError(f"Unsupported tensor type {tensor.ggml_type} for {tensor.name}")

        dim = int(tensor.dims[0])       # ne0 = fast contiguous axis
        n_vocab = int(tensor.dims[1])   # ne1 = row count
        if dim <= 0 or n_vocab <= 0:
            raise ValueError(f"Empty PLE table: {tensor.dims}")
        blk_elems, blk_bytes = GGML_BLOCK_INFO[tensor.ggml_type]
        if dim % blk_elems != 0:
            raise ValueError(f"dim={dim} not divisible by block size {blk_elems}")
        src_row_bytes = (dim // blk_elems) * blk_bytes
        dst_row_bytes = ple_cp2_row_bytes(dim)

        file_size = _stream_size(fin)
        tensor_start = header.data_start + tensor.offset
        src_total = n_vocab * src_row_bytes
        if file_size is not None and tensor_start + src_total > file_size:
            raise EOFError(
                f"Tensor '{tensor.name}' extends past EOF ({tensor_start + src_total} > {file_size})"
            )
        fin.seek(tensor_start, os.SEEK_SET)
        binding = tensor.name == "per_layer_token_embd.weight"
        sidecar = os.fspath(output_ple2) + ".src"
        if binding and os.path.exists(sidecar) and os.path.samefile(input_gguf, sidecar):
            raise ValueError("the CP2 binding cannot overwrite the input GGUF")
        src_hash, dst_hash = hashlib.sha256(), hashlib.sha256()
        with _atomic_binary_writer(output_ple2) as fout:
            prefix = struct.pack(PLCP_HEADER_FMT, PLCP_MAGIC, PLCP_VERSION, n_vocab, dim, dst_row_bytes)
            fout.write(prefix)
            dst_hash.update(prefix)
            done = 0
            while done < n_vocab:
                batch = min(chunk_rows, n_vocab - done)
                raw = _read_exact(fin, batch * src_row_bytes, file_size)
                f32_rows = dequantize_chunk_to_f32(raw, batch, dim, tensor.ggml_type)
                cp2_rows = quantize_rows_cp2(f32_rows)
                chunk = memoryview(cp2_rows).cast("B")
                fout.write(chunk)
                src_hash.update(raw)
                dst_hash.update(chunk)
                done += batch
            if _stamp(os.stat(input_gguf)) != src_stat:
                raise ValueError("PLE GGUF changed during conversion")
            fout.flush()
            written = _stamp(os.fstat(fout.fileno()))
        if binding:
            dst_stat = _stamp(os.stat(output_ple2))
            if written[:4] != dst_stat[:4]:   # atomic rename may change ctime
                raise ValueError("PLE output changed during conversion")
            geometry = tensor_start, n_vocab, dim, tensor.ggml_type
            _write_binding(input_gguf, output_ple2, src_stat, dst_stat, geometry, src_hash.digest(), dst_hash.digest())

    elapsed = time.perf_counter() - t0
    src_bytes = n_vocab * src_row_bytes
    dst_bytes = PLCP_HEADER_SIZE + n_vocab * dst_row_bytes
    reduction = 1.0 - (dst_bytes / src_bytes) if src_bytes > 0 else 0.0
    info = {
        "tensor": tensor.name,
        "src_type": GGML_TYPE_NAMES.get(tensor.ggml_type, str(tensor.ggml_type)),
        "n_vocab": n_vocab,
        "dim": dim,
        "src_row_bytes": src_row_bytes,
        "dst_row_bytes": dst_row_bytes,
        "src_bytes": src_bytes,
        "dst_bytes": dst_bytes,
        "reduction_pct": reduction * 100.0,
        "elapsed_s": elapsed,
    }
    if not quiet:
        print(
            f"[convert_ple_to_cp2] {tensor.name} ({info['src_type']}) "
            f"[{n_vocab} x {dim}] -> {output_ple2}: "
            f"{src_row_bytes} B/row -> {dst_row_bytes} B/row "
            f"(size reduction {info['reduction_pct']:.2f}%, {elapsed:.2f}s)"
        )
    return info


def write_ple2_file(path: str, rows_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Encode FP32 rows [n_vocab, dim] into a .ple2 file and return (packed_bytes, decoded_f32)."""
    rows = np.ascontiguousarray(rows_f32, dtype=np.float32)
    if rows.ndim != 2:
        raise ValueError(f"Expected 2D array [n_vocab, dim], got shape {rows.shape}")
    n_vocab, dim = rows.shape
    rb = ple_cp2_row_bytes(dim)
    packed = quantize_rows_cp2(rows)
    with _atomic_binary_writer(path) as fout:
        fout.write(struct.pack(PLCP_HEADER_FMT, PLCP_MAGIC, PLCP_VERSION, n_vocab, dim, rb))
        fout.write(memoryview(packed).cast("B"))
    decoded = dequantize_rows_cp2(packed, dim)
    return packed, decoded


def read_ple2_file(path: str) -> Tuple[int, int, int, np.ndarray]:
    """Read a .ple2 file and return (n_vocab, dim, row_bytes, packed_uint8_2d)."""
    with open(path, "rb") as fin:
        file_size = _stream_size(fin)
        hdr = _read_exact(fin, PLCP_HEADER_SIZE, file_size)
        magic, version, n_vocab, dim, row_bytes = struct.unpack(PLCP_HEADER_FMT, hdr)
        if magic != PLCP_MAGIC:
            raise ValueError(f"Bad magic: {magic!r}")
        if version != PLCP_VERSION:
            raise ValueError(f"Bad version: {version}")
        expected_rb = ple_cp2_row_bytes(dim)
        if row_bytes != expected_rb:
            raise ValueError(f"Bad row_bytes: {row_bytes} != {expected_rb}")
        payload = _read_exact(fin, n_vocab * row_bytes, file_size)
        packed = np.frombuffer(payload, dtype=np.uint8).reshape(n_vocab, row_bytes).copy()
        return n_vocab, dim, row_bytes, packed


def _write_minimal_gguf_f32(path: str, tensor_name: str, rows_f32: np.ndarray) -> None:
    """Write a minimal valid GGUF v3 file with one F32 2D tensor for self-testing."""
    n_vocab, dim = rows_f32.shape
    alignment = 32
    buf = io.BytesIO()
    buf.write(b"GGUF")
    buf.write(struct.pack("<IQQ", 3, 1, 0))  # version=3, n_tensors=1, n_kv=0
    name_b = tensor_name.encode("utf-8")
    buf.write(struct.pack("<Q", len(name_b)))
    buf.write(name_b)
    buf.write(struct.pack("<IQQIQ", 2, dim, n_vocab, GGML_TYPE_F32, 0))
    pos = buf.tell()
    pad = ((pos + alignment - 1) // alignment) * alignment - pos
    buf.write(b"\x00" * pad)
    buf.write(np.ascontiguousarray(rows_f32, dtype="<f4").tobytes())
    with open(path, "wb") as fout:
        fout.write(buf.getvalue())


def _cosine_similarity_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    num = np.sum(a * b, axis=1, dtype=np.float64)
    den = np.linalg.norm(a, axis=1).astype(np.float64) * np.linalg.norm(b, axis=1).astype(np.float64)
    return num / np.maximum(den, 1e-12)


def run_self_test(dump_dir: Optional[str] = None) -> int:
    rng = np.random.default_rng(20261206)

    # 1. Primary Gaussian roundtrip test: dim=1024 (Q4_0=576 B/row -> CP2=272 B/row, ~52.8% reduction)
    n_vocab_main, dim_main = 1024, 1024
    x_main = rng.standard_normal((n_vocab_main, dim_main)).astype(np.float32)

    with tempfile.TemporaryDirectory(prefix="ple_cp2_selftest_") as tmpdir:
        ple2_path = os.path.join(tmpdir, "gauss_1024.ple2")
        write_ple2_file(ple2_path, x_main)
        n_v, d, rb, packed = read_ple2_file(ple2_path)
        assert (n_v, d, rb) == (n_vocab_main, dim_main, ple_cp2_row_bytes(dim_main))
        y_main = dequantize_rows_cp2(packed, d)

        cos_rows = _cosine_similarity_rows(x_main, y_main)
        mean_cos = float(cos_rows.mean())
        min_cos = float(cos_rows.min())

        q4_row_bytes = (dim_main // 32) * 18  # 576 B
        cp2_row_bytes = rb                    # 272 B
        reduction_vs_q4 = 1.0 - (cp2_row_bytes / q4_row_bytes)

        print(
            f"[self-test 1] Gaussian [{n_vocab_main} x {dim_main}]: "
            f"mean_cos={mean_cos:.5f} (min={min_cos:.5f}), "
            f"Q4_0={q4_row_bytes} B/row -> CP2={cp2_row_bytes} B/row "
            f"(size reduction={reduction_vs_q4 * 100.0:.2f}%)"
        )
        assert mean_cos > 0.93, f"Cosine similarity {mean_cos:.5f} <= 0.93"
        assert 0.50 <= reduction_vs_q4 <= 0.56, f"Size reduction {reduction_vs_q4:.4f} outside ~53% band"

        # 2. Strata PLE_HEAD_DIM=160 + non-multiple-of-4 edge case (dim=162) + mini GGUF CLI path
        for dim_case in (160, 162):
            x_case = rng.standard_normal((128, dim_case)).astype(np.float32)
            p_case = os.path.join(tmpdir, f"case_{dim_case}.ple2")
            write_ple2_file(p_case, x_case)
            nv_c, d_c, rb_c, pk_c = read_ple2_file(p_case)
            assert (nv_c, d_c, rb_c) == (128, dim_case, ple_cp2_row_bytes(dim_case))
            y_case = dequantize_rows_cp2(pk_c, d_c)
            cos_c = float(_cosine_similarity_rows(x_case, y_case).mean())
            print(f"[self-test 2] Edge dim={dim_case}: row_bytes={rb_c}, mean_cos={cos_c:.5f}")
            assert cos_c > 0.93, f"dim={dim_case} mean_cos={cos_c:.5f} <= 0.93"

        # 3. End-to-end mini GGUF v3 -> .ple2 streaming conversion
        gguf_path = os.path.join(tmpdir, "mini_ple.gguf")
        out_ple2 = os.path.join(tmpdir, "mini_ple.ple2")
        x_gguf = rng.standard_normal((256, 160)).astype(np.float32)
        _write_minimal_gguf_f32(gguf_path, "per_layer_token_embd.weight", x_gguf)
        convert_gguf_to_ple2(gguf_path, out_ple2, chunk_rows=64, quiet=True)
        nv_g, d_g, rb_g, pk_g = read_ple2_file(out_ple2)
        assert (nv_g, d_g, rb_g) == (256, 160, 56)
        y_gguf = dequantize_rows_cp2(pk_g, d_g)
        cos_g = float(_cosine_similarity_rows(x_gguf, y_gguf).mean())
        print(f"[self-test 3] GGUF v3 streaming [256 x 160]: mean_cos={cos_g:.5f}, row_bytes={rb_g}")
        assert cos_g > 0.93

    # Optional: dump deterministic fixture bundle for C++ cross-language roundtrip test
    if dump_dir:
        os.makedirs(dump_dir, exist_ok=True)
        rng_fix = np.random.default_rng(42)
        x_fix = rng_fix.standard_normal((64, 160)).astype(np.float32)
        ple2_fix = os.path.join(dump_dir, "fixture_64x160.ple2")
        src_fix = os.path.join(dump_dir, "fixture_64x160_src.f32")
        dec_fix = os.path.join(dump_dir, "fixture_64x160_dec.f32")
        _, dec = write_ple2_file(ple2_fix, x_fix)
        np.ascontiguousarray(x_fix, dtype="<f4").tofile(src_fix)
        np.ascontiguousarray(dec, dtype="<f4").tofile(dec_fix)
        print(f"[self-test] Dumped C++ cross-test fixtures to {dump_dir}")

    print("[self-test] ALL PASS")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert a PLE GGUF tensor into a 2-bit CP2 (.ple2) binary table."
    )
    parser.add_argument("input_gguf", nargs="?", help="Path to input PLE GGUF file")
    parser.add_argument("-o", "--output", help="Path to output .ple2 file")
    parser.add_argument("--tensor", default=None, help="Explicit GGUF tensor name (auto-detected if omitted)")
    parser.add_argument("--chunk-rows", type=int, default=4096, help="Rows per streaming chunk (default: 4096)")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic Gaussian roundtrip self-test")
    parser.add_argument("--verify", action="store_true", help="Check both SHA-256 hashes and refresh .src after copying")
    parser.add_argument("--dump-test-dir", default=None, help="With --self-test, emit fixture files for C++ test")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test(dump_dir=args.dump_test_dir)

    if not args.input_gguf or not args.output:
        parser.error("Provide both input_gguf and -o/--output, or pass --self-test")

    if args.verify:
        verify_binding(args.input_gguf, args.output)
        print("Verified PLE tensor and CP2 SHA-256; local file binding refreshed")
        return 0
    convert_gguf_to_ple2(
        input_gguf=args.input_gguf,
        output_ple2=args.output,
        tensor_name=args.tensor,
        chunk_rows=args.chunk_rows,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
