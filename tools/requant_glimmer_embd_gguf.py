#!/usr/bin/env python3
"""Streaming GGUF v3 selective requantizer for Muse Glimmer 1.5-30B token_embd.weight.

Converts `token_embd.weight` from BF16 (or F16/F32) to Q6_K (default, best quality/VRAM
ratio), Q8_0 (near-lossless), or Q4_K (maximum VRAM headroom), while preserving every
other tensor (including GSQ-RCO custom Q2_0=42, IQ3_XXS, IQ3_S, IQ4_XS, output.weight)
and all GGUF v3 metadata KV entries bit-for-bit.

Exact Glimmer 1.5-30B `token_embd.weight` (V=202,048, H=6,656) footprint:
  BF16 (qtype 30): 2,689,662,976 B (2,565.06 MiB)
  Q8_0 (qtype  8): 1,428,883,456 B (1,362.69 MiB, -1,202.37 MiB)
  Q6_K (qtype 14): 1,103,182,080 B (1,052.08 MiB, -1,512.99 MiB)
  Q4_K (qtype 12):   756,467,712 B (  721.42 MiB, -1,843.64 MiB)
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import math
import os
import stat
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import numpy as np  # type: ignore

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    HAS_NUMPY = False

GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32
COPY_CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB streaming copy chunks

# GGML tensor type IDs
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q5_1 = 7
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q8_1 = 9
GGML_TYPE_Q2_K = 10
GGML_TYPE_Q3_K = 11
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_Q8_K = 15
GGML_TYPE_IQ2_XXS = 16
GGML_TYPE_IQ2_XS = 17
GGML_TYPE_IQ3_XXS = 18
GGML_TYPE_IQ1_S = 19
GGML_TYPE_IQ4_NL = 20
GGML_TYPE_IQ3_S = 21
GGML_TYPE_IQ2_S = 22
GGML_TYPE_IQ4_XS = 23
GGML_TYPE_I8 = 24
GGML_TYPE_I16 = 25
GGML_TYPE_I32 = 26
GGML_TYPE_I64 = 27
GGML_TYPE_F64 = 28
GGML_TYPE_IQ1_M = 29
GGML_TYPE_BF16 = 30
GGML_TYPE_TQ1_0 = 34
GGML_TYPE_TQ2_0 = 35
GGML_TYPE_Q2_0 = 42  # GSQ-RCO custom 2-bit type (82 B / 256 elems)

# (block_size, type_size_bytes) for GGML tensor types
GGML_TYPE_INFO: Dict[int, Tuple[int, int]] = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_Q4_0: (32, 18),
    GGML_TYPE_Q4_1: (32, 20),
    GGML_TYPE_Q5_0: (32, 22),
    GGML_TYPE_Q5_1: (32, 24),
    GGML_TYPE_Q8_0: (32, 34),
    GGML_TYPE_Q8_1: (32, 36),
    GGML_TYPE_Q2_K: (256, 84),
    GGML_TYPE_Q3_K: (256, 110),
    GGML_TYPE_Q4_K: (256, 144),
    GGML_TYPE_Q5_K: (256, 176),
    GGML_TYPE_Q6_K: (256, 210),
    GGML_TYPE_Q8_K: (256, 292),
    GGML_TYPE_IQ2_XXS: (256, 66),
    GGML_TYPE_IQ2_XS: (256, 74),
    GGML_TYPE_IQ3_XXS: (256, 98),
    GGML_TYPE_IQ1_S: (256, 50),
    GGML_TYPE_IQ4_NL: (32, 18),
    GGML_TYPE_IQ3_S: (256, 110),
    GGML_TYPE_IQ2_S: (256, 82),
    GGML_TYPE_IQ4_XS: (256, 136),
    GGML_TYPE_I8: (1, 1),
    GGML_TYPE_I16: (1, 2),
    GGML_TYPE_I32: (1, 4),
    GGML_TYPE_I64: (1, 8),
    GGML_TYPE_F64: (1, 8),
    GGML_TYPE_IQ1_M: (256, 56),
    GGML_TYPE_BF16: (1, 2),
    GGML_TYPE_TQ1_0: (256, 54),
    GGML_TYPE_TQ2_0: (256, 66),
    GGML_TYPE_Q2_0: (256, 82),
}

TARGET_TYPES: Dict[str, int] = {
    "q6_k": GGML_TYPE_Q6_K,
    "q8_0": GGML_TYPE_Q8_0,
    "q4_k": GGML_TYPE_Q4_K,
}

TYPE_NAMES: Dict[int, str] = {
    GGML_TYPE_F32: "F32",
    GGML_TYPE_F16: "F16",
    GGML_TYPE_BF16: "BF16",
    GGML_TYPE_Q8_0: "Q8_0",
    GGML_TYPE_Q6_K: "Q6_K",
    GGML_TYPE_Q4_K: "Q4_K",
    GGML_TYPE_Q2_0: "Q2_0",
    GGML_TYPE_IQ3_XXS: "IQ3_XXS",
    GGML_TYPE_IQ3_S: "IQ3_S",
    GGML_TYPE_IQ4_XS: "IQ4_XS",
}

# GGUF metadata value type IDs
GGUF_VAL_UINT8 = 0
GGUF_VAL_INT8 = 1
GGUF_VAL_UINT16 = 2
GGUF_VAL_INT16 = 3
GGUF_VAL_UINT32 = 4
GGUF_VAL_INT32 = 5
GGUF_VAL_FLOAT32 = 6
GGUF_VAL_BOOL = 7
GGUF_VAL_STRING = 8
GGUF_VAL_ARRAY = 9
GGUF_VAL_UINT64 = 10
GGUF_VAL_INT64 = 11
GGUF_VAL_FLOAT64 = 12

SCALAR_SIZES = {
    GGUF_VAL_UINT8: 1,
    GGUF_VAL_INT8: 1,
    GGUF_VAL_UINT16: 2,
    GGUF_VAL_INT16: 2,
    GGUF_VAL_UINT32: 4,
    GGUF_VAL_INT32: 4,
    GGUF_VAL_FLOAT32: 4,
    GGUF_VAL_BOOL: 1,
    GGUF_VAL_UINT64: 8,
    GGUF_VAL_INT64: 8,
    GGUF_VAL_FLOAT64: 8,
}


@dataclass
class TensorInfo:
    name: str
    dims: List[int]
    ggml_type: int
    offset: int
    n_bytes: int = 0


@dataclass
class GgufIndex:
    version: int
    n_tensors: int
    n_kv: int
    alignment: int
    kv_end_offset: int
    data_start_offset: int
    file_size: int
    source_identity: Tuple[int, ...]
    tensors: List[TensorInfo]


def align_up(offset: int, alignment: int) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def tensor_nbytes(dims: List[int], ggml_type: int) -> int:
    if ggml_type not in GGML_TYPE_INFO:
        raise ValueError(f"Unsupported GGML tensor type ID: {ggml_type}")
    bs, ts = GGML_TYPE_INFO[ggml_type]
    if not dims or any(d <= 0 for d in dims) or dims[0] % bs:
        raise ValueError(f"Invalid row shape {dims} for block size {bs}")
    ne = 1
    for d in dims:
        ne *= d
    if ne % bs != 0:
        raise ValueError(f"Element count {ne} is not divisible by block size {bs} for type {ggml_type}")
    return (ne // bs) * ts


def _read_exact(f, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF: expected {n} bytes, got {len(buf)}")
    return buf


def _read_u32(f) -> int:
    return struct.unpack("<I", _read_exact(f, 4))[0]


def _read_u64(f) -> int:
    return struct.unpack("<Q", _read_exact(f, 8))[0]


def _read_string(f) -> str:
    n = _read_u64(f)
    return _read_exact(f, n).decode("utf-8")


def _skip_kv_value(f, vtype: int) -> None:
    if vtype in SCALAR_SIZES:
        f.seek(SCALAR_SIZES[vtype], os.SEEK_CUR)
    elif vtype == GGUF_VAL_STRING:
        n = _read_u64(f)
        f.seek(n, os.SEEK_CUR)
    elif vtype == GGUF_VAL_ARRAY:
        elem_type = _read_u32(f)
        count = _read_u64(f)
        if elem_type in SCALAR_SIZES:
            f.seek(SCALAR_SIZES[elem_type] * count, os.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_kv_value(f, elem_type)
    else:
        raise ValueError(f"Unknown GGUF metadata value type: {vtype}")


def _identity(stream):
    st = os.fstat(stream.fileno())
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _same_source(stream, expected):
    if expected is not None and _identity(stream) != expected:
        raise ValueError("Input GGUF changed since indexing")


def parse_gguf_index(path: Path) -> GgufIndex:
    with path.open("rb") as f:
        identity = _identity(f)
        file_size = identity[2]
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file (magic={magic!r})")
        version = _read_u32(f)
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} (expected 2 or 3)")
        n_tensors = _read_u64(f)
        n_kv = _read_u64(f)

        alignment = DEFAULT_ALIGNMENT
        keys = set()
        for _ in range(n_kv):
            key = _read_string(f)
            if key in keys:
                raise ValueError(f"Duplicate GGUF metadata key: {key}")
            keys.add(key)
            vtype = _read_u32(f)
            if key == "general.alignment" and vtype != GGUF_VAL_UINT32:
                raise ValueError("general.alignment must be UINT32")
            if key == "general.alignment" and vtype == GGUF_VAL_UINT32:
                alignment = _read_u32(f)
                if alignment <= 0 or (alignment & (alignment - 1)) != 0:
                    raise ValueError(f"Invalid general.alignment={alignment}")
            else:
                _skip_kv_value(f, vtype)

        kv_end_offset = f.tell()

        tensors: List[TensorInfo] = []
        names = set()
        for _ in range(n_tensors):
            name = _read_string(f)
            n_dims = _read_u32(f)
            if name in names or not 1 <= n_dims <= 4:
                raise ValueError(f"Duplicate tensor name or invalid rank: {name!r} ({n_dims})")
            names.add(name)
            dims = [_read_u64(f) for _ in range(n_dims)]
            if any(d == 0 for d in dims):
                raise ValueError(f"Empty tensor dimension: {name}")
            ggml_type = _read_u32(f)
            offset = _read_u64(f)
            tensors.append(TensorInfo(name=name, dims=dims, ggml_type=ggml_type, offset=offset))

        data_start_offset = align_up(f.tell(), alignment)
        _same_source(f, identity)

    # Derive exact byte sizes from type table (falling back to offset delta for unknown future types)
    sorted_by_off = sorted(range(len(tensors)), key=lambda i: tensors[i].offset)
    for pos, idx in enumerate(sorted_by_off):
        t = tensors[idx]
        end = (tensors[sorted_by_off[pos + 1]].offset if pos + 1 < len(sorted_by_off)
               else file_size - data_start_offset)
        span = end - t.offset
        t.n_bytes = tensor_nbytes(t.dims, t.ggml_type) if t.ggml_type in GGML_TYPE_INFO else span
        if t.offset % alignment or not 0 < t.n_bytes <= span or end > file_size - data_start_offset:
            raise ValueError(f"Misaligned, overlapping or truncated tensor: {t.name}")

    return GgufIndex(
        version=version,
        n_tensors=n_tensors,
        n_kv=n_kv,
        alignment=alignment,
        kv_end_offset=kv_end_offset,
        data_start_offset=data_start_offset,
        file_size=file_size,
        source_identity=identity,
        tensors=tensors,
    )


# ---------------------------------------------------------------------------
# Row decoding (BF16 / F16 / F32 -> float32)
# ---------------------------------------------------------------------------


def decode_rows_to_f32_py(raw: bytes, src_type: int, n_elems: int) -> List[float]:
    if src_type == GGML_TYPE_BF16:
        u16s = struct.unpack(f"<{n_elems}H", raw)
        u32s = struct.pack(f"<{n_elems}I", *(v << 16 for v in u16s))
        return list(struct.unpack(f"<{n_elems}f", u32s))
    if src_type == GGML_TYPE_F16:
        return list(struct.unpack(f"<{n_elems}e", raw))
    if src_type == GGML_TYPE_F32:
        return list(struct.unpack(f"<{n_elems}f", raw))
    raise ValueError(f"Unsupported source tensor type {src_type} (expected BF16=30, F16=1, or F32=0)")


def decode_rows_to_f32_np(raw: bytes, src_type: int, n_rows: int, cols: int):
    if src_type == GGML_TYPE_BF16:
        u16 = np.frombuffer(raw, dtype="<u2").reshape(n_rows, cols)
        u32 = u16.astype(np.uint32) << np.uint32(16)
        return u32.view(np.float32)
    if src_type == GGML_TYPE_F16:
        return np.frombuffer(raw, dtype="<f2").reshape(n_rows, cols).astype(np.float32)
    if src_type == GGML_TYPE_F32:
        return np.frombuffer(raw, dtype="<f4").reshape(n_rows, cols)
    raise ValueError(f"Unsupported source tensor type {src_type} (expected BF16=30, F16=1, or F32=0)")


# ---------------------------------------------------------------------------
# Quantizers & Dequantizers (GGML-exact layouts)
# ---------------------------------------------------------------------------


def _f32_to_f16_bytes(x: float) -> bytes:
    if not math.isfinite(x):
        x = 0.0
    if x > 65504.0:
        x = 65504.0
    elif x < -65504.0:
        x = -65504.0
    return struct.pack("<e", x)


def quantize_q8_0_py(vals: List[float]) -> bytes:
    n = len(vals)
    assert n % 32 == 0
    out = bytearray((n // 32) * 34)
    pos = 0
    for b in range(0, n, 32):
        blk = vals[b : b + 32]
        amax = max(abs(x) for x in blk)
        d = amax / 127.0 if amax > 0.0 else 0.0
        d_f16_bytes = _f32_to_f16_bytes(d)
        d_f16 = struct.unpack("<e", d_f16_bytes)[0]
        inv_d = (1.0 / d_f16) if d_f16 != 0.0 else 0.0
        out[pos : pos + 2] = d_f16_bytes
        pos += 2
        for x in blk:
            q = int(round(x * inv_d))
            if q > 127:
                q = 127
            elif q < -127:
                q = -127
            out[pos] = q & 0xFF
            pos += 1
    return bytes(out)


def dequantize_q8_0_py(raw: bytes) -> List[float]:
    n_blocks = len(raw) // 34
    out: List[float] = []
    for b in range(n_blocks):
        off = b * 34
        d = struct.unpack_from("<e", raw, off)[0]
        qs = struct.unpack_from("<32b", raw, off + 2)
        out.extend(d * q for q in qs)
    return out


def quantize_q6_k_py(vals: List[float]) -> bytes:
    """GGML block_q6_K: ql[128] + qh[64] + scales[16] (int8) + d (fp16) = 210 B / 256 elems."""
    n = len(vals)
    assert n % 256 == 0
    out = bytearray((n // 256) * 210)
    pos = 0
    for base in range(0, n, 256):
        # 16 sub-blocks of 16 elements each
        sub_scales = [0.0] * 16
        max_abs_scale = 0.0
        for sb in range(16):
            s0 = base + sb * 16
            amax = max(abs(vals[s0 + j]) for j in range(16))
            sc = amax / 31.0 if amax > 0.0 else 0.0
            sub_scales[sb] = sc
            if sc > max_abs_scale:
                max_abs_scale = sc

        d = max_abs_scale / 127.0 if max_abs_scale > 0.0 else 0.0
        d_f16_bytes = _f32_to_f16_bytes(d)
        d_f16 = struct.unpack("<e", d_f16_bytes)[0]
        inv_d = (1.0 / d_f16) if d_f16 != 0.0 else 0.0

        q_vals = [0] * 256
        scales_i8 = [0] * 16
        for sb in range(16):
            ls = int(round(sub_scales[sb] * inv_d))
            if ls > 127:
                ls = 127
            elif ls < -128:
                ls = -128
            scales_i8[sb] = ls
            eff_scale = d_f16 * ls
            inv_eff = (1.0 / eff_scale) if eff_scale != 0.0 else 0.0
            s0 = base + sb * 16
            for j in range(16):
                q = int(round(vals[s0 + j] * inv_eff)) + 32
                if q < 0:
                    q = 0
                elif q > 63:
                    q = 63
                q_vals[sb * 16 + j] = q

        # Pack into GGML Q6_K layout matching glimmer_e2e_gfx1101.hip & llama.cpp
        ql = bytearray(128)
        qh = bytearray(64)
        for n128 in range(2):
            q_off = n128 * 128
            ql_off = n128 * 64
            qh_off = n128 * 32
            for l in range(32):
                q1 = q_vals[q_off + l]
                q2 = q_vals[q_off + l + 32]
                q3 = q_vals[q_off + l + 64]
                q4 = q_vals[q_off + l + 96]
                ql[ql_off + l] = (q1 & 0x0F) | ((q3 & 0x0F) << 4)
                ql[ql_off + l + 32] = (q2 & 0x0F) | ((q4 & 0x0F) << 4)
                qh[qh_off + l] = (
                    ((q1 >> 4) & 0x03)
                    | (((q2 >> 4) & 0x03) << 2)
                    | (((q3 >> 4) & 0x03) << 4)
                    | (((q4 >> 4) & 0x03) << 6)
                )

        out[pos : pos + 128] = ql
        out[pos + 128 : pos + 192] = qh
        for sb in range(16):
            out[pos + 192 + sb] = scales_i8[sb] & 0xFF
        out[pos + 208 : pos + 210] = d_f16_bytes
        pos += 210
    return bytes(out)


def dequantize_q6_k_py(raw: bytes) -> List[float]:
    n_blocks = len(raw) // 210
    out = [0.0] * (n_blocks * 256)
    for b in range(n_blocks):
        off = b * 210
        ql = raw[off : off + 128]
        qh = raw[off + 128 : off + 192]
        sc = struct.unpack_from("<16b", raw, off + 192)
        d = struct.unpack_from("<e", raw, off + 208)[0]
        base = b * 256
        for n128 in range(2):
            ql_off = n128 * 64
            qh_off = n128 * 32
            sc_off = n128 * 8
            y_off = base + n128 * 128
            for l in range(32):
                is_idx = l // 16
                q1 = ((ql[ql_off + l] & 0x0F) | (((qh[qh_off + l] >> 0) & 3) << 4)) - 32
                q2 = ((ql[ql_off + l + 32] & 0x0F) | (((qh[qh_off + l] >> 2) & 3) << 4)) - 32
                q3 = ((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) - 32
                q4 = ((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) - 32
                out[y_off + l + 0] = d * sc[sc_off + is_idx + 0] * q1
                out[y_off + l + 32] = d * sc[sc_off + is_idx + 2] * q2
                out[y_off + l + 64] = d * sc[sc_off + is_idx + 4] * q3
                out[y_off + l + 96] = d * sc[sc_off + is_idx + 6] * q4
    return out


def quantize_q4_k_py(vals: List[float]) -> bytes:
    """GGML block_q4_K: d (fp16) + dmin (fp16) + scales[12] + qs[128] = 144 B / 256 elems."""
    n = len(vals)
    assert n % 256 == 0
    out = bytearray((n // 256) * 144)
    pos = 0
    for base in range(0, n, 256):
        scales = [0.0] * 8
        mins = [0.0] * 8
        max_scale = 0.0
        max_min = 0.0
        for sb in range(8):
            blk = vals[base + sb * 32 : base + (sb + 1) * 32]
            mn = min(blk)
            mx = max(blk)
            if mn > 0.0:
                mn = 0.0
            if mx < 0.0:
                mx = 0.0
            sc = (mx - mn) / 15.0 if mx > mn else 0.0
            neg_mn = -mn
            scales[sb] = sc
            mins[sb] = neg_mn
            if sc > max_scale:
                max_scale = sc
            if neg_mn > max_min:
                max_min = neg_mn

        d = max_scale / 63.0 if max_scale > 0.0 else 0.0
        dmin = max_min / 63.0 if max_min > 0.0 else 0.0
        d_bytes = _f32_to_f16_bytes(d)
        dmin_bytes = _f32_to_f16_bytes(dmin)
        d_f16 = struct.unpack("<e", d_bytes)[0]
        dmin_f16 = struct.unpack("<e", dmin_bytes)[0]
        inv_d = (1.0 / d_f16) if d_f16 > 0.0 else 0.0
        inv_dm = (1.0 / dmin_f16) if dmin_f16 > 0.0 else 0.0

        sc_u6 = [min(63, max(0, int(round(s * inv_d)))) for s in scales]
        mn_u6 = [min(63, max(0, int(round(m * inv_dm)))) for m in mins]

        # Pack 12-byte scales/mins array (GGML Q4_K format)
        packed_sc = bytearray(12)
        for j in range(4):
            packed_sc[j] = sc_u6[j] & 63
            packed_sc[j + 4] = mn_u6[j] & 63
        for j in range(4, 8):
            packed_sc[j + 4] = (sc_u6[j] & 0x0F) | ((mn_u6[j] & 0x0F) << 4)
            packed_sc[j - 4] |= ((sc_u6[j] >> 4) & 0x03) << 6
            packed_sc[j] |= ((mn_u6[j] >> 4) & 0x03) << 6

        # Quantize 8 sub-blocks of 32 elements and pack 2 sub-blocks into 32 bytes
        qs = bytearray(128)
        for pair in range(4):
            sb0 = pair * 2
            sb1 = pair * 2 + 1
            eff_d0 = d_f16 * sc_u6[sb0]
            eff_m0 = dmin_f16 * mn_u6[sb0]
            inv0 = (1.0 / eff_d0) if eff_d0 > 0.0 else 0.0
            eff_d1 = d_f16 * sc_u6[sb1]
            eff_m1 = dmin_f16 * mn_u6[sb1]
            inv1 = (1.0 / eff_d1) if eff_d1 > 0.0 else 0.0
            b0 = base + sb0 * 32
            b1 = base + sb1 * 32
            q_off = pair * 32
            for l in range(32):
                q0 = int(round((vals[b0 + l] + eff_m0) * inv0))
                q1 = int(round((vals[b1 + l] + eff_m1) * inv1))
                q0 = 0 if q0 < 0 else (15 if q0 > 15 else q0)
                q1 = 0 if q1 < 0 else (15 if q1 > 15 else q1)
                qs[q_off + l] = (q0 & 0x0F) | ((q1 & 0x0F) << 4)

        out[pos : pos + 2] = d_bytes
        out[pos + 2 : pos + 4] = dmin_bytes
        out[pos + 4 : pos + 16] = packed_sc
        out[pos + 16 : pos + 144] = qs
        pos += 144
    return bytes(out)


def dequantize_q4_k_py(raw: bytes) -> List[float]:
    n_blocks = len(raw) // 144
    out = [0.0] * (n_blocks * 256)
    for b in range(n_blocks):
        off = b * 144
        d, dmin = struct.unpack_from("<ee", raw, off)
        sc = raw[off + 4 : off + 16]
        qs = raw[off + 16 : off + 144]
        base = b * 256
        for pair in range(4):
            sb0 = pair * 2
            sb1 = pair * 2 + 1
            if sb0 < 4:
                s0 = sc[sb0] & 63
                m0 = sc[sb0 + 4] & 63
                s1 = sc[sb1] & 63
                m1 = sc[sb1 + 4] & 63
            else:
                s0 = (sc[sb0 + 4] & 0x0F) | ((sc[sb0 - 4] >> 6) << 4)
                m0 = (sc[sb0 + 4] >> 4) | ((sc[sb0] >> 6) << 4)
                s1 = (sc[sb1 + 4] & 0x0F) | ((sc[sb1 - 4] >> 6) << 4)
                m1 = (sc[sb1 + 4] >> 4) | ((sc[sb1] >> 6) << 4)
            d0, min0 = d * s0, dmin * m0
            d1, min1 = d * s1, dmin * m1
            q_off = pair * 32
            y_off = base + pair * 64
            for l in range(32):
                byte = qs[q_off + l]
                out[y_off + l] = d0 * (byte & 0x0F) - min0
                out[y_off + 32 + l] = d1 * (byte >> 4) - min1
    return out


# ---------------------------------------------------------------------------
# NumPy vectorized fast paths (identical bit layout to Python reference)
# ---------------------------------------------------------------------------


def _reciprocal_nonzero(scale):
    return np.divide(1.0, scale, out=np.zeros_like(scale), where=scale != 0.0)


def quantize_q8_0_np(x_f32) -> bytes:
    # x_f32: shape (n_rows, cols), cols % 32 == 0
    blk = x_f32.reshape(-1, 32)
    n_blk = blk.shape[0]
    amax = np.max(np.abs(blk), axis=1)
    d_f16 = np.clip(amax / 127.0, 0.0, 65504.0).astype("<f2")
    d_f32 = d_f16.astype(np.float32)
    inv_d = _reciprocal_nonzero(d_f32)[:, None]
    qs = np.clip(np.rint(blk * inv_d), -127, 127).astype(np.int8)
    out = np.empty((n_blk, 34), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(n_blk, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def quantize_q6_k_np(x_f32) -> bytes:
    # x_f32: shape (n_rows, cols), cols % 256 == 0
    blk = x_f32.reshape(-1, 16, 16)  # (N, 16 sub-blocks, 16 elems)
    n_blk = blk.shape[0]
    sub_amax = np.max(np.abs(blk), axis=2)  # (N, 16)
    sub_scales = sub_amax / 31.0
    max_sc = np.max(sub_scales, axis=1)  # (N,)
    d_f16 = np.clip(max_sc / 127.0, 0.0, 65504.0).astype("<f2")
    d_f32 = d_f16.astype(np.float32)
    inv_d = _reciprocal_nonzero(d_f32)[:, None]
    scales_i8 = np.clip(np.rint(sub_scales * inv_d), -128, 127).astype(np.int8)
    eff_sc = d_f32[:, None] * scales_i8.astype(np.float32)
    inv_eff = _reciprocal_nonzero(eff_sc)[:, :, None]
    q = np.clip(np.rint(blk * inv_eff) + 32.0, 0.0, 63.0).astype(np.uint8).reshape(n_blk, 2, 4, 32)

    q1 = q[:, :, 0, :]
    q2 = q[:, :, 1, :]
    q3 = q[:, :, 2, :]
    q4 = q[:, :, 3, :]

    ql = np.empty((n_blk, 2, 64), dtype=np.uint8)
    ql[:, :, :32] = (q1 & 0x0F) | ((q3 & 0x0F) << 4)
    ql[:, :, 32:] = (q2 & 0x0F) | ((q4 & 0x0F) << 4)
    qh = (
        ((q1 >> 4) & 0x03)
        | (((q2 >> 4) & 0x03) << 2)
        | (((q3 >> 4) & 0x03) << 4)
        | (((q4 >> 4) & 0x03) << 6)
    ).astype(np.uint8)

    out = np.empty((n_blk, 210), dtype=np.uint8)
    out[:, :128] = ql.reshape(n_blk, 128)
    out[:, 128:192] = qh.reshape(n_blk, 64)
    out[:, 192:208] = scales_i8.view(np.uint8)
    out[:, 208:210] = d_f16.view(np.uint8).reshape(n_blk, 2)
    return out.tobytes()


def quantize_q4_k_np(x_f32) -> bytes:
    # x_f32: shape (n_rows, cols), cols % 256 == 0
    blk = x_f32.reshape(-1, 8, 32)  # (N, 8 sub-blocks, 32 elems)
    n_blk = blk.shape[0]
    mn = np.minimum(np.min(blk, axis=2), 0.0)
    mx = np.maximum(np.max(blk, axis=2), 0.0)
    scales = (mx - mn) / 15.0
    mins = -mn
    d_f16 = np.clip(np.max(scales, axis=1) / 63.0, 0.0, 65504.0).astype("<f2")
    dmin_f16 = np.clip(np.max(mins, axis=1) / 63.0, 0.0, 65504.0).astype("<f2")
    d_f32 = d_f16.astype(np.float32)
    dmin_f32 = dmin_f16.astype(np.float32)
    inv_d = _reciprocal_nonzero(d_f32)[:, None]
    inv_dm = _reciprocal_nonzero(dmin_f32)[:, None]
    sc_u6 = np.clip(np.rint(scales * inv_d), 0, 63).astype(np.uint8)
    mn_u6 = np.clip(np.rint(mins * inv_dm), 0, 63).astype(np.uint8)

    packed_sc = np.zeros((n_blk, 12), dtype=np.uint8)
    packed_sc[:, 0:4] = sc_u6[:, 0:4] | ((sc_u6[:, 4:8] >> 4) << 6)
    packed_sc[:, 4:8] = mn_u6[:, 0:4] | ((mn_u6[:, 4:8] >> 4) << 6)
    packed_sc[:, 8:12] = (sc_u6[:, 4:8] & 0x0F) | ((mn_u6[:, 4:8] & 0x0F) << 4)

    eff_d = d_f32[:, None] * sc_u6.astype(np.float32)
    eff_m = dmin_f32[:, None] * mn_u6.astype(np.float32)
    inv_eff = _reciprocal_nonzero(eff_d)[:, :, None]
    q = np.clip(np.rint((blk + eff_m[:, :, None]) * inv_eff), 0, 15).astype(np.uint8)
    q_pairs = q.reshape(n_blk, 4, 2, 32)
    qs = ((q_pairs[:, :, 0, :] & 0x0F) | ((q_pairs[:, :, 1, :] & 0x0F) << 4)).reshape(n_blk, 128)

    out = np.empty((n_blk, 144), dtype=np.uint8)
    out[:, 0:2] = d_f16.view(np.uint8).reshape(n_blk, 2)
    out[:, 2:4] = dmin_f16.view(np.uint8).reshape(n_blk, 2)
    out[:, 4:16] = packed_sc
    out[:, 16:144] = qs
    return out.tobytes()


def quantize_chunk(raw_in: bytes, src_type: int, dst_type: int, n_rows: int, cols: int) -> bytes:
    if HAS_NUMPY:
        x = decode_rows_to_f32_np(raw_in, src_type, n_rows, cols)
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite embedding value")
        if dst_type == GGML_TYPE_Q8_0:
            return quantize_q8_0_np(x)
        if dst_type == GGML_TYPE_Q6_K:
            return quantize_q6_k_np(x)
        if dst_type == GGML_TYPE_Q4_K:
            return quantize_q4_k_np(x)
    else:
        vals = decode_rows_to_f32_py(raw_in, src_type, n_rows * cols)
        if not all(map(math.isfinite, vals)):
            raise ValueError("Nonfinite embedding value")
        if dst_type == GGML_TYPE_Q8_0:
            return quantize_q8_0_py(vals)
        if dst_type == GGML_TYPE_Q6_K:
            return quantize_q6_k_py(vals)
        if dst_type == GGML_TYPE_Q4_K:
            return quantize_q4_k_py(vals)
    raise ValueError(f"Unsupported destination type {dst_type}")


def dequantize_bytes(raw: bytes, qtype: int) -> List[float]:
    if qtype == GGML_TYPE_Q8_0:
        return dequantize_q8_0_py(raw)
    if qtype == GGML_TYPE_Q6_K:
        return dequantize_q6_k_py(raw)
    if qtype == GGML_TYPE_Q4_K:
        return dequantize_q4_k_py(raw)
    raise ValueError(f"Unsupported dequant type {qtype}")


# ---------------------------------------------------------------------------
# Streaming GGUF writer & verifier
# ---------------------------------------------------------------------------


def _stream_copy(src_f, dst_f, n_bytes: int, digest=None) -> None:
    rem = n_bytes
    while rem > 0:
        chunk = src_f.read(min(COPY_CHUNK_BYTES, rem))
        if not chunk:
            raise EOFError(f"Unexpected EOF during streaming copy ({rem} bytes remaining)")
        dst_f.write(chunk)
        if digest is not None:
            digest.update(chunk)
        rem -= len(chunk)


def _sample_indices(rows, requested):
    count = min(rows, requested)
    return (i * (rows - 1) // max(1, count - 1) for i in range(count))


class _Quality:
    def __init__(self):
        self.rows = self.elems = 0
        self.sse = self.peak = self.dot = self.norm_x = self.norm_y = 0.0

    def add(self, raw, encoded, src, dst, cols):
        ref = decode_rows_to_f32_py(raw, src, cols)
        rec = dequantize_bytes(encoded, dst)
        for x, y in zip(ref, rec):
            d = x - y
            self.sse += d * d
            self.peak = max(self.peak, abs(d))
            self.dot += x * y
            self.norm_x += x * x
            self.norm_y += y * y
        self.rows += 1
        self.elems += cols

    def report(self):
        denom = math.sqrt(self.norm_x * self.norm_y)
        return {"rows": float(self.rows), "rmse": math.sqrt(self.sse / max(1, self.elems)),
                "max_abs": self.peak,
                "cos_sim": self.dot / denom if denom else float(self.norm_x == self.norm_y)}


def compute_quality_metrics(src_path, src_offset, src_type, dst_type, cols, n_rows_total, sample_rows, *, identity=None):
    quality = _Quality()
    bs, ts = GGML_TYPE_INFO[src_type]
    row_bytes = cols // bs * ts
    with src_path.open("rb") as f:
        _same_source(f, identity)
        for i in _sample_indices(n_rows_total, sample_rows):
            f.seek(src_offset + i * row_bytes)
            raw = _read_exact(f, row_bytes)
            quality.add(raw, quantize_chunk(raw, src_type, dst_type, 1, cols), src_type, dst_type, cols)
        _same_source(f, identity)
    return quality.report()


@contextmanager
def _publication(path, force):
    """Verify the entire sibling staging file before an atomic publication."""
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    staged = Path(name)
    try:
        yield staged
        if force:
            try:
                mode = path.lstat().st_mode
            except FileNotFoundError:
                pass
            else:
                if stat.S_ISREG(mode):
                    staged.chmod(mode & 0o777)
            os.replace(staged, path)
        else:
            os.link(staged, path)  # atomic no-replace even if a competing writer arrived
    finally:
        staged.unlink(missing_ok=True)


def requantize_gguf(
    in_path: Path,
    out_path: Optional[Path],
    target_type_name: str = "q6_k",
    tensor_name: str = "token_embd.weight",
    dry_run: bool = False,
    rmse_rows: int = 256,
    verify_out: bool = False,
    force: bool = False,
) -> Dict[str, object]:
    key = target_type_name.lower()
    if key not in TARGET_TYPES:
        raise ValueError(f"Unsupported --type {target_type_name!r} (expected q6_k|q8_0|q4_k)")
    dst_type = TARGET_TYPES[key]

    if rmse_rows < 0:
        raise ValueError("--rmse-rows cannot be negative")
    if not dry_run:
        if out_path is None:
            raise ValueError("output_gguf is required unless --dry-run is specified")
        if in_path.resolve() == out_path.resolve() or (out_path.exists() and in_path.samefile(out_path)):
            raise ValueError("Refusing in-place overwrite (input and output paths are identical)")
        if out_path.exists() and not force:
            raise FileExistsError(f"Output file already exists: {out_path} (pass --force to overwrite)")

    idx = parse_gguf_index(in_path)
    target_idx = next((i for i, t in enumerate(idx.tensors) if t.name == tensor_name), None)
    if target_idx is None:
        raise ValueError(f"Tensor {tensor_name!r} not found in {in_path}")

    target = idx.tensors[target_idx]
    if target.ggml_type not in (GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32):
        raise ValueError(
            f"Target tensor {tensor_name!r} has ggml_type={target.ggml_type} "
            f"({TYPE_NAMES.get(target.ggml_type, 'UNKNOWN')}); expected BF16(30), F16(1), or F32(0)"
        )
    if len(target.dims) != 2:
        raise ValueError(f"Expected 2D embedding tensor, got dims={target.dims}")
    cols, n_rows = target.dims[0], target.dims[1]
    dst_bs, dst_ts = GGML_TYPE_INFO[dst_type]
    if cols % dst_bs != 0:
        raise ValueError(f"Embedding dim0={cols} is not divisible by {key.upper()} block size {dst_bs}")

    old_bytes = target.n_bytes
    new_bytes = tensor_nbytes(target.dims, dst_type)
    saved_bytes = old_bytes - new_bytes

    summary: Dict[str, object] = {
        "input": str(in_path),
        "output": str(out_path) if out_path else None,
        "tensor": tensor_name,
        "dims": list(target.dims),
        "src_type": target.ggml_type,
        "dst_type": dst_type,
        "old_bytes": old_bytes,
        "new_bytes": new_bytes,
        "saved_bytes": saved_bytes,
        "saved_mib": saved_bytes / (1024.0 * 1024.0),
        "n_tensors": idx.n_tensors,
        "alignment": idx.alignment,
        "numpy": HAS_NUMPY,
    }

    if dry_run and rmse_rows > 0:
        summary["quality"] = compute_quality_metrics(
            in_path,
            idx.data_start_offset + target.offset,
            target.ggml_type,
            dst_type,
            cols,
            n_rows,
            rmse_rows, identity=idx.source_identity,
        )

    if dry_run:
        return summary

    # Build new tensor table with exact alignment
    new_offsets: List[int] = []
    cur_off = 0
    for i, t in enumerate(idx.tensors):
        cur_off = align_up(cur_off, idx.alignment)
        new_offsets.append(cur_off)
        cur_off += new_bytes if i == target_idx else t.n_bytes

    src_bs, src_ts = GGML_TYPE_INFO[target.ggml_type]
    row_bytes_in = (cols // src_bs) * src_ts
    rows_per_chunk = max(1, (8 * 1024 * 1024) // max(1, row_bytes_in))  # ~8 MiB chunks

    out_path.parent.mkdir(parents=True, exist_ok=True)
    quality = _Quality()
    samples = iter(_sample_indices(n_rows, rmse_rows))
    sample = next(samples, None)
    row_bytes_out = new_bytes // n_rows
    header_digest = hashlib.sha256() if verify_out else None
    digests = [hashlib.sha256() for _ in idx.tensors] if verify_out else []
    with _publication(out_path, force) as staged:
        with in_path.open("rb") as fin, staged.open("wb") as fout:
            _same_source(fin, idx.source_identity)
            # 1. Copy GGUF header + all KV metadata verbatim
            fin.seek(0)
            _stream_copy(fin, fout, idx.kv_end_offset, header_digest)

            # 2. Write updated tensor info entries
            for i, t in enumerate(idx.tensors):
                name_b = t.name.encode("utf-8")
                fout.write(struct.pack("<Q", len(name_b)))
                fout.write(name_b)
                fout.write(struct.pack("<I", len(t.dims)))
                for d in t.dims:
                    fout.write(struct.pack("<Q", d))
                out_type = dst_type if i == target_idx else t.ggml_type
                fout.write(struct.pack("<I", out_type))
                fout.write(struct.pack("<Q", new_offsets[i]))

            # 3. Pad to data_start alignment
            cur_pos = fout.tell()
            new_data_start = align_up(cur_pos, idx.alignment)
            if new_data_start > cur_pos:
                fout.seek(new_data_start)

            # 4. Write all tensor payloads in order
            for i, t in enumerate(idx.tensors):
                pad_needed = (new_data_start + new_offsets[i]) - fout.tell()
                if pad_needed > 0:
                    fout.seek(pad_needed, os.SEEK_CUR)
                fin.seek(idx.data_start_offset + t.offset)
                if i == target_idx:
                    rem_rows = n_rows
                    while rem_rows > 0:
                        take = min(rows_per_chunk, rem_rows)
                        raw_in = _read_exact(fin, take * row_bytes_in)
                        encoded = quantize_chunk(raw_in, target.ggml_type, dst_type, take, cols)
                        fout.write(encoded)
                        if verify_out:
                            digests[i].update(encoded)
                        first = n_rows - rem_rows
                        while sample is not None and sample < first + take:
                            row = sample - first
                            quality.add(raw_in[row * row_bytes_in:(row + 1) * row_bytes_in],
                                        encoded[row * row_bytes_out:(row + 1) * row_bytes_out],
                                        target.ggml_type, dst_type, cols)
                            sample = next(samples, None)
                        rem_rows -= take
                else:
                    _stream_copy(fin, fout, t.n_bytes, digests[i] if verify_out else None)
            _same_source(fin, idx.source_identity)

        if verify_out:
            out_idx = parse_gguf_index(staged)
            if (out_idx.n_tensors, out_idx.n_kv, out_idx.kv_end_offset) != (idx.n_tensors, idx.n_kv, idx.kv_end_offset):
                raise RuntimeError("Output GGUF tensor/KV count mismatch")
            with staged.open("rb") as f:
                def check_digest(offset, size, expected, label):
                    f.seek(offset)
                    digest = hashlib.sha256()
                    while size:
                        n = min(size, COPY_CHUNK_BYTES)
                        digest.update(_read_exact(f, n))
                        size -= n
                    if digest.digest() != expected.digest():
                        raise RuntimeError(f"Output verification failed: {label}")
                check_digest(0, idx.kv_end_offset, header_digest, "metadata")
                for i, (t, actual) in enumerate(zip(idx.tensors, out_idx.tensors)):
                    kind, size = (dst_type, new_bytes) if i == target_idx else (t.ggml_type, t.n_bytes)
                    if (actual.name, actual.dims, actual.ggml_type, actual.offset, actual.n_bytes) != (
                            t.name, t.dims, kind, new_offsets[i], size):
                        raise RuntimeError(f"Output descriptor mismatch: {t.name}")
                    check_digest(out_idx.data_start_offset + actual.offset, size, digests[i], t.name)
            summary["verified"] = True

    if rmse_rows:
        summary["quality"] = quality.report()
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Selective streaming GGUF v3 token_embd.weight requantizer (BF16 -> Q6_K/Q8_0/Q4_K)"
    )
    parser.add_argument("input_gguf", type=Path, help="Input GGUF v2/v3 file")
    parser.add_argument("output_gguf", type=Path, nargs="?", default=None, help="Output GGUF file")
    parser.add_argument("--type", dest="target_type", default="q6_k", choices=["q6_k", "q8_0", "q4_k"])
    parser.add_argument("--tensor", default="token_embd.weight", help="Tensor name to requantize")
    parser.add_argument("--dry-run", action="store_true", help="Inspect and report savings without writing")
    parser.add_argument("--rmse-rows", type=int, default=256, help="Rows to sample for RMSE/cosine check (0=skip)")
    parser.add_argument("--verify-out", action="store_true", help="Verify GGUF metadata, all tensor descriptors and payload digests before publication")
    parser.add_argument("--force", action="store_true", help="Overwrite existing output_gguf")
    args = parser.parse_args(argv)

    res = requantize_gguf(
        in_path=args.input_gguf,
        out_path=args.output_gguf,
        target_type_name=args.target_type,
        tensor_name=args.tensor,
        dry_run=args.dry_run,
        rmse_rows=args.rmse_rows,
        verify_out=args.verify_out,
        force=args.force,
    )
    src_name = TYPE_NAMES.get(int(res["src_type"]), str(res["src_type"]))
    dst_name = TYPE_NAMES.get(int(res["dst_type"]), str(res["dst_type"]))
    print(
        f"[requant_glimmer_embd] {res['tensor']} dims={res['dims']} "
        f"{src_name} -> {dst_name} | "
        f"{int(res['old_bytes']) / (1024**2):.2f} MiB -> {int(res['new_bytes']) / (1024**2):.2f} MiB "
        f"(saved {float(res['saved_mib']):.2f} MiB, numpy={res['numpy']})"
    )
    if "quality" in res:
        q = res["quality"]
        assert isinstance(q, dict)
        print(
            f"  Quality ({int(q['rows'])} rows): RMSE={q['rmse']:.6f} | "
            f"max_abs={q['max_abs']:.6f} | cos_sim={q['cos_sim']:.6f}"
        )
    if res.get("verified"):
        print("  Verify: OK (metadata and all written tensor payloads verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
