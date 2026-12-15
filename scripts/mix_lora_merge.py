#!/usr/bin/env python3
"""Algebraic GGUF LoRA composition engine and HuggingFace PEFT safetensors converter
for RX 7800 XT ``strata-mix`` workflows (stdlib + optional NumPy acceleration with
full pure-Python fallback).

Subcommands:
  merge <lora1[@weight]> <lora2[@weight]> [...] -o <output.gguf>
      Compose 2+ GGUF v2/v3 LoRA adapters (F32, F16, BF16, Q8_0) using additive,
      TIES, DARE, Gram-Schmidt orthogonal projection, or order-independent KnOTS
      subspace merging, with optional SVD rank/energy/VRAM-budget compression
      (2D & 3D MoE), per-layer norm equalization, sparse-layer protection, and
      spectral-balanced native FP16 or Q8_0 GGUF v3 output.

  synergy-matrix <lora1[@weight]> <lora2[@weight]> [...]
      Compute pairwise cosine overlap, interference matrix, and recommended
      orthogonalized scales for a list of GGUF LoRAs.

  from-safetensors [adapter_dir] [--safetensors PATH] [--config PATH] -o <output.gguf>
      Convert a HuggingFace PEFT LoRA adapter (FP16/BF16/FP32 safetensors +
      adapter_config.json) for Qwen3.5/Qwen4 into a ``strata-mix`` GGUF v3 LoRA.
"""

from __future__ import annotations

import argparse
from array import array
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import sys
import tempfile
import time
from typing import Any, BinaryIO, Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple, Union

try:
    import numpy as np  # type: ignore[import-not-found]
    HAS_NUMPY = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

# ---------------------------------------------------------------------------
# GGUF v3 Constants
# ---------------------------------------------------------------------------

GGUF_MAGIC = b"GGUF"
GGUF_VERSION_3 = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF metadata value type IDs
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_GGUF_SCALAR_STRUCTS: Dict[int, str] = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "<B",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}

# GGML tensor type IDs
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30

GGML_TYPE_NAMES: Dict[int, str] = {
    GGML_TYPE_F32: "F32",
    GGML_TYPE_F16: "F16",
    GGML_TYPE_Q8_0: "Q8_0",
    GGML_TYPE_BF16: "BF16",
}

VALID_MERGE_METHODS = ("additive", "ties", "dare", "orthogonal", "knots")
VALID_OUT_DTYPES = ("f16", "q8_0")

Q8_0_BLOCK_ELEMS = 32
Q8_0_BLOCK_BYTES = 34  # 2-byte f16 scale + 32 int8 quants

FP16_MAX = 65504.0

_MAX_GGUF_KV_COUNT = 1_048_576
_MAX_GGUF_TENSOR_COUNT = 1_048_576
_MAX_GGUF_NDIM = 16
_MAX_GGUF_ARRAY_LEN = 16_777_216
_MAX_GGUF_ARRAY_DEPTH = 16
_MAX_GGUF_ALIGNMENT = 65_536

_F16_STRUCT = struct.Struct("<e")
_Q8_0_BLOCK_STRUCT = struct.Struct("<e32b")
_Q8_0_NP_DTYPE = np.dtype([("d", "<f2"), ("qs", "i1", (Q8_0_BLOCK_ELEMS,))]) if HAS_NUMPY else None

# Qwen4 / Qwen3.5 GDN fused attn_qkv_gate split dimensions (matches mix_gguf_lora.hpp)
QWEN4_GDN_QKV_ROWS = 8192
QWEN4_GDN_Z_ROWS = 4096
QWEN4_GDN_QKV_GATE_ROWS = QWEN4_GDN_QKV_ROWS + QWEN4_GDN_Z_ROWS  # 12288

# HuggingFace Qwen3.5 / Qwen4 PEFT module -> strata-mix GGUF suffix mapping
HF_LAYER_MODULE_TO_GGUF: Dict[str, str] = {
    "self_attn.q_proj": "attn_q.weight",
    "self_attn.k_proj": "attn_k.weight",
    "self_attn.v_proj": "attn_v.weight",
    "self_attn.o_proj": "attn_output.weight",
    "linear_attn.in_proj_qkvz": "attn_qkv_gate.weight",
    "linear_attn.in_proj_qkv": "attn_qkv.weight",
    "linear_attn.in_proj_z": "attn_gate.weight",
    "linear_attn.in_proj_ba": "ssm_ba.weight",
    "linear_attn.out_proj": "ssm_out.weight",
    "mlp.gate_proj": "ffn_gate.weight",
    "mlp.up_proj": "ffn_up.weight",
    "mlp.down_proj": "ffn_down.weight",
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp.weight",
    "mlp.shared_expert.up_proj": "ffn_up_shexp.weight",
    "mlp.shared_expert.down_proj": "ffn_down_shexp.weight",
    "mlp.experts.gate_proj": "ffn_gate_exps.weight",
    "experts.gate_proj": "ffn_gate_exps.weight",
    "ffn_gate_exps": "ffn_gate_exps.weight",
    "mlp.experts.up_proj": "ffn_up_exps.weight",
    "experts.up_proj": "ffn_up_exps.weight",
    "ffn_up_exps": "ffn_up_exps.weight",
    "mlp.experts.down_proj": "ffn_down_exps.weight",
    "experts.down_proj": "ffn_down_exps.weight",
    "ffn_down_exps": "ffn_down_exps.weight",
}

_HF_LAYER_KEY_RE = re.compile(
    r"^(?:base_model\.model\.)?(?:(?:model\.language_model|language_model\.model|model|language_model)\.)?(?:layers|blk)\.(\d+)\.(.+?)\.lora_([AB])(?:\.[^.]+)?\.weight$"
)
_HF_LM_HEAD_KEY_RE = re.compile(
    r"^(?:base_model\.model\.)?(?:(?:model\.language_model|language_model\.model|model|language_model)\.)?lm_head\.lora_([AB])(?:\.[^.]+)?\.weight$"
)


# ---------------------------------------------------------------------------
# Numeric, Binary & Quantization Helpers (NumPy + Pure-Python Fallback)
# ---------------------------------------------------------------------------

def _use_numpy(force_pure_python: bool = False) -> bool:
    return HAS_NUMPY and not force_pure_python


def _align_up(value: int, alignment: int) -> int:
    if alignment <= 1:
        return value
    return ((value + alignment - 1) // alignment) * alignment


def _read_exact(fp: BinaryIO, n: int) -> bytes:
    if n < 0:
        raise ValueError(f"Negative byte count requested: {n}")
    data = fp.read(n)
    if len(data) != n:
        raise ValueError(f"Unexpected EOF while reading {n} bytes (got {len(data)})")
    return data


def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _read_gguf_str(fp: BinaryIO) -> str:
    length = struct.unpack("<Q", _read_exact(fp, 8))[0]
    if length > 64 * 1024 * 1024:
        raise ValueError(f"Unreasonable GGUF string length: {length}")
    raw = _read_exact(fp, length) if length > 0 else b""
    return raw.decode("utf-8", errors="replace")


def _read_gguf_value(fp: BinaryIO, vtype: int, _depth: int = 0) -> Any:
    if _depth > _MAX_GGUF_ARRAY_DEPTH:
        raise ValueError(f"GGUF metadata nesting depth exceeds limit ({_MAX_GGUF_ARRAY_DEPTH})")
    if vtype == GGUF_TYPE_STRING:
        return _read_gguf_str(fp)
    if vtype == GGUF_TYPE_BOOL:
        return bool(struct.unpack("<B", _read_exact(fp, 1))[0])
    if vtype in _GGUF_SCALAR_STRUCTS:
        fmt = _GGUF_SCALAR_STRUCTS[vtype]
        return struct.unpack(fmt, _read_exact(fp, struct.calcsize(fmt)))[0]
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fp, 12))
        if count > _MAX_GGUF_ARRAY_LEN:
            raise ValueError(f"Unreasonable GGUF array length: {count}")
        if elem_type in _GGUF_SCALAR_STRUCTS and elem_type != GGUF_TYPE_BOOL:
            fmt = _GGUF_SCALAR_STRUCTS[elem_type]
            size = struct.calcsize(fmt)
            raw = _read_exact(fp, size * count)
            return list(struct.unpack(f"<{count}{fmt[1:]}", raw)) if count > 0 else []
        return [_read_gguf_value(fp, elem_type, _depth + 1) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def _pack_gguf_kv(key: str, vtype: int, value: Any) -> bytes:
    out = bytearray(_pack_gguf_str(key))
    out += struct.pack("<I", vtype)
    if vtype == GGUF_TYPE_STRING:
        out += _pack_gguf_str(str(value))
    elif vtype == GGUF_TYPE_BOOL:
        out += struct.pack("<B", 1 if value else 0)
    elif vtype in _GGUF_SCALAR_STRUCTS:
        out += struct.pack(_GGUF_SCALAR_STRUCTS[vtype], value)
    elif vtype == GGUF_TYPE_ARRAY:
        elem_type, items = value
        out += struct.pack("<IQ", elem_type, len(items))
        for item in items:
            if elem_type == GGUF_TYPE_STRING:
                out += _pack_gguf_str(str(item))
            elif elem_type == GGUF_TYPE_BOOL:
                out += struct.pack("<B", 1 if item else 0)
            elif elem_type in _GGUF_SCALAR_STRUCTS:
                out += struct.pack(_GGUF_SCALAR_STRUCTS[elem_type], item)
            else:
                raise ValueError(f"Unsupported GGUF array element type: {elem_type}")
    else:
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")
    return bytes(out)


def _clamp_f16(v: float) -> float:
    if math.isnan(v):
        return 0.0
    if v > FP16_MAX:
        return FP16_MAX
    if v < -FP16_MAX:
        return -FP16_MAX
    return v


def f32_to_f16_bytes(values: Sequence[float]) -> bytes:
    """Pack float values into little-endian IEEE 754 binary16 bytes."""
    n = len(values)
    if n == 0:
        return b""
    if _use_numpy():
        arr = np.asarray(values, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=FP16_MAX, neginf=-FP16_MAX)
        arr = np.clip(arr, -FP16_MAX, FP16_MAX)
        return arr.astype("<f2").tobytes()
    clamped = [_clamp_f16(float(v)) for v in values]
    return struct.pack(f"<{n}e", *clamped)


def f32_to_q8_0_bytes(values: Sequence[float], *, force_pure_python: bool = False) -> bytes:
    """Quantize float values into native GGML Q8_0 blocks (FP16 scale + 32 int8 = 34 bytes/block)."""
    n = len(values)
    if n == 0:
        return b""
    if n % Q8_0_BLOCK_ELEMS != 0:
        raise ValueError(
            f"Q8_0 element count ({n}) must be divisible by {Q8_0_BLOCK_ELEMS}"
        )
    n_blocks = n // Q8_0_BLOCK_ELEMS
    if _use_numpy(force_pure_python):
        arr = np.asarray(values, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=FP16_MAX, neginf=-FP16_MAX)
        blocks = arr.reshape(n_blocks, Q8_0_BLOCK_ELEMS)
        amax = np.max(np.abs(blocks), axis=1)
        d_f16 = np.clip(amax / 127.0, 0.0, FP16_MAX).astype("<f2")
        d_f32 = d_f16.astype(np.float32)
        inv_d = np.divide(1.0, d_f32, out=np.zeros_like(d_f32), where=d_f32 != 0.0)[:, None]
        qs = np.clip(np.rint(blocks * inv_d), -127, 127).astype(np.int8)
        packed = np.empty(n_blocks, dtype=_Q8_0_NP_DTYPE)
        packed["d"] = d_f16
        packed["qs"] = qs
        return packed.tobytes()

    out = bytearray(n_blocks * Q8_0_BLOCK_BYTES)
    for b in range(n_blocks):
        start = b * Q8_0_BLOCK_ELEMS
        block = [_clamp_f16(float(x)) for x in values[start:start + Q8_0_BLOCK_ELEMS]]
        amax = max(abs(x) for x in block)
        d = _clamp_f16(amax / 127.0) if amax > 0.0 else 0.0
        d_f16 = _F16_STRUCT.unpack(_F16_STRUCT.pack(d))[0]
        inv_d = (1.0 / d_f16) if d_f16 != 0.0 else 0.0
        qs = [max(-127, min(127, int(round(x * inv_d)))) for x in block]
        _Q8_0_BLOCK_STRUCT.pack_into(out, b * Q8_0_BLOCK_BYTES, d_f16, *qs)
    return bytes(out)


def _encode_output_tensor(
    values: Sequence[float],
    out_dtype: str,
    *,
    force_pure_python: bool = False,
) -> Tuple[int, bytes, bool]:
    """Encode float values to GGML_TYPE_F16 or GGML_TYPE_Q8_0.

    Returns ``(ggml_type, raw_bytes, fell_back_to_f16)``.
    If ``out_dtype == 'q8_0'`` and ``len(values) % 32 != 0``, falls back cleanly to F16.
    """
    if out_dtype == "q8_0":
        if len(values) % Q8_0_BLOCK_ELEMS == 0:
            return GGML_TYPE_Q8_0, f32_to_q8_0_bytes(values, force_pure_python=force_pure_python), False
        return GGML_TYPE_F16, f32_to_f16_bytes(values), True
    if out_dtype == "f16":
        return GGML_TYPE_F16, f32_to_f16_bytes(values), False
    raise ValueError(f"Unsupported out_dtype {out_dtype!r} (expected one of {VALID_OUT_DTYPES})")


def bf16_bytes_to_f32_array(raw: bytes, n_elems: int) -> array:
    """Decode little-endian BF16 bytes into a float32 ``array('f')``."""
    expected = n_elems * 2
    if len(raw) != expected:
        raise ValueError(f"BF16 byte length mismatch: expected {expected}, got {len(raw)}")
    if n_elems == 0:
        return array("f")
    if _use_numpy():
        arr_f32 = (np.frombuffer(raw, dtype="<u2").astype("<u4") << 16).view("<f4")
        arr = array("f")
        arr.frombytes(arr_f32.tobytes())
        if sys.byteorder != "little":
            arr.byteswap()
        return arr
    u16 = struct.unpack(f"<{n_elems}H", raw)
    u32_bytes = struct.pack(f"<{n_elems}I", *(v << 16 for v in u16))
    arr = array("f")
    arr.frombytes(u32_bytes)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def f16_bytes_to_f32_array(raw: bytes, n_elems: int) -> array:
    """Decode little-endian FP16 bytes into a float32 ``array('f')``."""
    expected = n_elems * 2
    if len(raw) != expected:
        raise ValueError(f"F16 byte length mismatch: expected {expected}, got {len(raw)}")
    if n_elems == 0:
        return array("f")
    if _use_numpy():
        arr_np = np.frombuffer(raw, dtype="<f2").astype("<f4")
        out = array("f")
        out.frombytes(arr_np.tobytes())
        if sys.byteorder != "little":
            out.byteswap()
        return out
    return array("f", struct.unpack(f"<{n_elems}e", raw))


def f32_bytes_to_f32_array(raw: bytes, n_elems: int) -> array:
    """Decode little-endian FP32 bytes into a float32 ``array('f')``."""
    expected = n_elems * 4
    if len(raw) != expected:
        raise ValueError(f"F32 byte length mismatch: expected {expected}, got {len(raw)}")
    arr = array("f")
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def q8_0_bytes_to_f32_array(raw: bytes, n_elems: int, *, force_pure_python: bool = False) -> array:
    """Dequantize GGML Q8_0 blocks (2-byte f16 scale + 32 int8) into ``array('f')``."""
    if n_elems % Q8_0_BLOCK_ELEMS != 0:
        raise ValueError(f"Q8_0 element count ({n_elems}) must be divisible by {Q8_0_BLOCK_ELEMS}")
    n_blocks = n_elems // Q8_0_BLOCK_ELEMS
    expected = n_blocks * Q8_0_BLOCK_BYTES
    if len(raw) != expected:
        raise ValueError(f"Q8_0 byte length mismatch: expected {expected}, got {len(raw)}")
    if n_elems == 0:
        return array("f")
    if _use_numpy(force_pure_python):
        blocks = np.frombuffer(raw, dtype=_Q8_0_NP_DTYPE)
        dequant = (blocks["d"].astype(np.float32)[:, None] * blocks["qs"].astype(np.float32)).reshape(-1)
        out = array("f")
        out.frombytes(dequant.astype("<f4").tobytes())
        if sys.byteorder != "little":
            out.byteswap()
        return out
    out = array("f")
    for b in range(n_blocks):
        unpacked = _Q8_0_BLOCK_STRUCT.unpack_from(raw, b * Q8_0_BLOCK_BYTES)
        d = unpacked[0]
        out.extend(d * q for q in unpacked[1:])
    return out


def ggml_tensor_byte_size(ttype: int, n_elems: int) -> int:
    if ttype == GGML_TYPE_F32:
        return n_elems * 4
    if ttype in (GGML_TYPE_F16, GGML_TYPE_BF16):
        return n_elems * 2
    if ttype == GGML_TYPE_Q8_0:
        if n_elems % Q8_0_BLOCK_ELEMS != 0:
            raise ValueError(f"Q8_0 element count ({n_elems}) not divisible by {Q8_0_BLOCK_ELEMS}")
        return (n_elems // Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES
    raise ValueError(f"Unsupported GGML tensor type {ttype} (expected F32=0, F16=1, Q8_0=8, or BF16=30)")


def decode_ggml_tensor_f32(raw: bytes, ttype: int, n_elems: int) -> array:
    if ttype == GGML_TYPE_F32:
        return f32_bytes_to_f32_array(raw, n_elems)
    if ttype == GGML_TYPE_F16:
        return f16_bytes_to_f32_array(raw, n_elems)
    if ttype == GGML_TYPE_Q8_0:
        return q8_0_bytes_to_f32_array(raw, n_elems)
    if ttype == GGML_TYPE_BF16:
        return bf16_bytes_to_f32_array(raw, n_elems)
    raise ValueError(f"Unsupported GGML tensor type {ttype} (expected F32=0, F16=1, Q8_0=8, or BF16=30)")


# ---------------------------------------------------------------------------
# Linear Algebra Engine (NumPy + Pure-Python Fallback)
# ---------------------------------------------------------------------------

def _matmul_f64_pure(
    b_flat: Sequence[float],
    a_flat: Sequence[float],
    n_out: int,
    rank: int,
    k_in: int,
    scale: float = 1.0,
) -> List[List[float]]:
    """Compute ``scale * (B @ A)`` returning a 2D list of shape ``[n_out][k_in]``."""
    out: List[List[float]] = []
    for o in range(n_out):
        b_off = o * rank
        row = [0.0] * k_in
        for r in range(rank):
            bv = b_flat[b_off + r] * scale
            if bv == 0.0:
                continue
            a_off = r * k_in
            for k in range(k_in):
                row[k] += bv * a_flat[a_off + k]
        out.append(row)
    return out


def _pair_slice_inner_product(
    a1: Sequence[float],
    b1: Sequence[float],
    r1: int,
    s1: float,
    a2: Sequence[float],
    b2: Sequence[float],
    r2: int,
    s2: float,
    n_out: int,
    k_in: int,
    *,
    force_pure_python: bool = False,
) -> float:
    """Compute exact Frobenius inner product ``<s1*(B1@A1), s2*(B2@A2)>_F`` in O((n_out+k_in)*r1*r2).

    Uses the trace identity ``tr((B1 A1)^T (B2 A2)) = sum((B1^T B2) * (A1 A2^T))`` without
    materializing the ``n_out x k_in`` dense delta matrices.
    """
    if s1 == 0.0 or s2 == 0.0:
        return 0.0
    if _use_numpy(force_pure_python):
        np_a1 = np.asarray(a1, dtype=np.float64).reshape(r1, k_in)
        np_b1 = np.asarray(b1, dtype=np.float64).reshape(n_out, r1)
        np_a2 = np.asarray(a2, dtype=np.float64).reshape(r2, k_in)
        np_b2 = np.asarray(b2, dtype=np.float64).reshape(n_out, r2)
        mb = np_b1.T @ np_b2  # (r1, r2)
        ma = np_a1 @ np_a2.T  # (r1, r2)
        return float(s1 * s2 * np.sum(mb * ma))

    # Pure-Python O((n_out + k_in) * r1 * r2)
    mb = [[0.0] * r2 for _ in range(r1)]
    for o in range(n_out):
        off1 = o * r1
        off2 = o * r2
        for p in range(r1):
            v1 = b1[off1 + p]
            if v1 == 0.0:
                continue
            mb_p = mb[p]
            for q in range(r2):
                mb_p[q] += v1 * b2[off2 + q]

    total = 0.0
    for p in range(r1):
        a1_off = p * k_in
        mb_p = mb[p]
        for q in range(r2):
            mb_pq = mb_p[q]
            if mb_pq == 0.0:
                continue
            a2_off = q * k_in
            ma_pq = 0.0
            for k in range(k_in):
                ma_pq += a1[a1_off + k] * a2[a2_off + k]
            total += mb_pq * ma_pq
    return s1 * s2 * total


def _gram_schmidt_from_gram(
    gram: Sequence[Sequence[float]],
    eps: float = 1e-12,
) -> Tuple[List[List[float]], List[float], List[float]]:
    """Run two-pass Modified Gram-Schmidt using only the ``m x m`` Gram matrix ``G[i][j] = <ΔW_i, ΔW_j>_F``.

    Returns:
        proj_coefs: ``m x m`` where ``ΔW_i^⊥ = sum_p proj_coefs[i][p] * ΔW_p``
        final_weights: length-``m`` weights ``alpha_p`` such that ``sum_i ΔW_i^⊥ = sum_p alpha_p * ΔW_p``
        ortho_ratios: length-``m`` ratios ``||ΔW_i^⊥||_F / ||ΔW_i||_F`` in ``[0.0, 1.0]``
    """
    m = len(gram)
    basis: List[List[float]] = []
    proj_coefs: List[List[float]] = []
    ortho_ratios: List[float] = []

    def _vec_inner(c1: Sequence[float], c2: Sequence[float]) -> float:
        total = 0.0
        for a in range(m):
            ca = c1[a]
            if ca == 0.0:
                continue
            row = gram[a]
            acc = 0.0
            for b in range(m):
                cb = c2[b]
                if cb != 0.0:
                    acc += row[b] * cb
            total += ca * acc
        return total

    for i in range(m):
        norm_orig_sq = max(0.0, float(gram[i][i]))
        norm_orig = math.sqrt(norm_orig_sq)
        if norm_orig <= eps:
            proj_coefs.append([0.0] * m)
            ortho_ratios.append(0.0)
            continue

        v = [0.0] * m
        v[i] = 1.0

        # Two-pass Modified Gram-Schmidt for numerical stability
        for _ in range(2):
            for q in basis:
                dot = _vec_inner(v, q)
                if dot != 0.0:
                    for p in range(m):
                        v[p] -= dot * q[p]

        norm_v_sq = max(0.0, _vec_inner(v, v))
        norm_v = math.sqrt(norm_v_sq)
        if norm_v <= eps * norm_orig:
            proj_coefs.append([0.0] * m)
            ortho_ratios.append(0.0)
        else:
            proj_coefs.append(v)
            ortho_ratios.append(min(1.0, norm_v / norm_orig))
            inv_norm = 1.0 / norm_v
            basis.append([c * inv_norm for c in v])

    final_weights = [sum(proj_coefs[i][p] for i in range(m)) for p in range(m)]
    return proj_coefs, final_weights, ortho_ratios


def _symmetric_jacobi_eigen_pure(
    mat: List[List[float]],
    max_sweeps: int = 100,
    tol: float = 1e-13,
) -> Tuple[List[float], List[List[float]]]:
    """Pure-Python cyclic Jacobi eigendecomposition for a real symmetric ``p x p`` matrix.

    Returns ``(eigenvalues_desc, eigenvectors_cols)`` where ``eigenvectors_cols[r][k]``
    is component ``r`` of the ``k``-th unit eigenvector.
    """
    p = len(mat)
    if p == 0:
        return [], []
    a = [row[:] for row in mat]
    v = [[1.0 if i == j else 0.0 for j in range(p)] for i in range(p)]

    for _sweep in range(max_sweeps):
        max_off = 0.0
        max_diag = 0.0
        for i in range(p):
            d = abs(a[i][i])
            if d > max_diag:
                max_diag = d
            for j in range(i + 1, p):
                off = abs(a[i][j])
                if off > max_off:
                    max_off = off
        if max_off <= tol * max(1.0, max_diag):
            break

        for i in range(p - 1):
            for j in range(i + 1, p):
                aij = a[i][j]
                if abs(aij) <= tol * max(1.0, max_diag):
                    continue
                aii = a[i][i]
                ajj = a[j][j]
                tau = (ajj - aii) / (2.0 * aij)
                if tau >= 0.0:
                    t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
                else:
                    t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c

                a[i][i] = aii - t * aij
                a[j][j] = ajj + t * aij
                a[i][j] = 0.0
                a[j][i] = 0.0

                for k in range(p):
                    if k == i or k == j:
                        continue
                    aki = a[k][i]
                    akj = a[k][j]
                    new_ki = c * aki - s * akj
                    new_kj = s * aki + c * akj
                    a[k][i] = new_ki
                    a[i][k] = new_ki
                    a[k][j] = new_kj
                    a[j][k] = new_kj

                for k in range(p):
                    vki = v[k][i]
                    vkj = v[k][j]
                    v[k][i] = c * vki - s * vkj
                    v[k][j] = s * vki + c * vkj

    order = sorted(range(p), key=lambda idx: a[idx][idx], reverse=True)
    evals = [a[idx][idx] for idx in order]
    evecs = [[v[r][idx] for idx in order] for r in range(p)]
    return evals, evecs


def _qr_thin_pure(mat: List[List[float]]) -> Tuple[List[List[float]], List[List[float]]]:
    """Pure-Python Modified Gram-Schmidt thin QR for ``m x n`` matrix (``m >= n``)."""
    m = len(mat)
    n = len(mat[0]) if m > 0 else 0
    q_cols: List[List[float]] = []
    r_mat = [[0.0] * n for _ in range(n)]

    for j in range(n):
        v = [mat[i][j] for i in range(m)]
        # Two-pass MGS
        for _ in range(2):
            for k in range(j):
                qk = q_cols[k]
                dot = sum(v[i] * qk[i] for i in range(m))
                r_mat[k][j] += dot
                if dot != 0.0:
                    for i in range(m):
                        v[i] -= dot * qk[i]
        norm = math.sqrt(sum(x * x for x in v))
        r_mat[j][j] = norm
        if norm > 1e-14:
            inv_n = 1.0 / norm
            q_cols.append([x * inv_n for x in v])
        else:
            q_cols.append([0.0] * m)

    q_mat = [[q_cols[j][i] for j in range(n)] for i in range(m)]
    return q_mat, r_mat


def _svd_dense_pure(
    mat: List[List[float]],
) -> Tuple[List[List[float]], List[float], List[List[float]]]:
    """Pure-Python thin SVD of ``m x n`` matrix ``mat = U @ diag(S) @ Vt``."""
    m = len(mat)
    n = len(mat[0]) if m > 0 else 0
    p = min(m, n)
    if p == 0:
        return [], [], []

    if m <= n:
        # G = M @ M^T (m x m)
        g = [[0.0] * m for _ in range(m)]
        for i in range(m):
            mi = mat[i]
            for j in range(i, m):
                mj = mat[j]
                val = sum(mi[k] * mj[k] for k in range(n))
                g[i][j] = val
                g[j][i] = val
        evals, u_mat = _symmetric_jacobi_eigen_pure(g)
        s_vals = [math.sqrt(max(0.0, ev)) for ev in evals]
        vt_mat: List[List[float]] = []
        for k in range(m):
            sk = s_vals[k]
            if sk > 1e-12:
                inv_s = 1.0 / sk
                row = [0.0] * n
                for i in range(m):
                    uik = u_mat[i][k] * inv_s
                    if uik == 0.0:
                        continue
                    mi = mat[i]
                    for j in range(n):
                        row[j] += uik * mi[j]
                vt_mat.append(row)
            else:
                vt_mat.append([0.0] * n)
        return u_mat, s_vals, vt_mat

    # m > n: G = M^T @ M (n x n)
    g = [[0.0] * n for _ in range(n)]
    for r in range(m):
        mr = mat[r]
        for i in range(n):
            mri = mr[i]
            if mri == 0.0:
                continue
            gi = g[i]
            for j in range(i, n):
                gi[j] += mri * mr[j]
    for i in range(n):
        for j in range(i):
            g[i][j] = g[j][i]

    evals, v_mat = _symmetric_jacobi_eigen_pure(g)
    s_vals = [math.sqrt(max(0.0, ev)) for ev in evals]
    u_mat = [[0.0] * n for _ in range(m)]
    for k in range(n):
        sk = s_vals[k]
        if sk > 1e-12:
            inv_s = 1.0 / sk
            for i in range(m):
                mi = mat[i]
                u_mat[i][k] = sum(mi[j] * v_mat[j][k] for j in range(n)) * inv_s
    vt_mat = [[v_mat[j][k] for j in range(n)] for k in range(n)]
    return u_mat, s_vals, vt_mat


def _select_svd_rank(
    singular_values: Sequence[float],
    svd_rank: Optional[int],
    svd_energy: Optional[float],
    default_rank: int,
) -> int:
    """Choose target SVD rank from ``svd_rank``, ``svd_energy``, or ``default_rank``."""
    max_r = len(singular_values)
    if max_r == 0:
        return 1

    r_target: Optional[int] = None
    if svd_energy is not None:
        total_e = sum(float(s) * float(s) for s in singular_values)
        if total_e <= 0.0:
            r_e = 1
        else:
            cum = 0.0
            r_e = max_r
            thresh = svd_energy * total_e - 1e-12 * total_e
            for idx, s in enumerate(singular_values):
                cum += float(s) * float(s)
                if cum >= thresh:
                    r_e = idx + 1
                    break
        r_target = r_e

    if svd_rank is not None:
        r_target = min(r_target, svd_rank) if r_target is not None else svd_rank

    if r_target is None:
        r_target = default_rank

    return max(1, min(r_target, max_r))


def _svd_decompose_slice(
    dense_dw: Any,
    n_out: int,
    k_in: int,
    *,
    force_pure_python: bool = False,
) -> Tuple[Any, List[float], Any]:
    """Compute thin SVD ``(U, S_list, Vt)`` of a dense ``(n_out, k_in)`` delta matrix."""
    if _use_numpy(force_pure_python):
        arr = np.asarray(dense_dw, dtype=np.float64).reshape(n_out, k_in)
        u, s, vt = np.linalg.svd(arr, full_matrices=False)
        return u, [float(x) for x in s], vt
    u, s, vt = _svd_dense_pure(dense_dw)
    return u, s, vt


def _svd_decompose_low_rank_slice(
    b_flat: Sequence[float],
    a_flat: Sequence[float],
    n_out: int,
    r_sum: int,
    k_in: int,
    *,
    force_pure_python: bool = False,
) -> Tuple[Any, List[float], Any]:
    """Compute thin SVD of ``B @ A`` using QR acceleration when ``r_sum < min(n_out, k_in)``."""
    if _use_numpy(force_pure_python):
        b_np = np.asarray(b_flat, dtype=np.float64).reshape(n_out, r_sum)
        a_np = np.asarray(a_flat, dtype=np.float64).reshape(r_sum, k_in)
        if r_sum < min(n_out, k_in):
            qb, rb = np.linalg.qr(b_np, mode="reduced")
            qa, ra = np.linalg.qr(a_np.T, mode="reduced")
            core = rb @ ra.T
            um, s, vtm = np.linalg.svd(core, full_matrices=False)
            u = qb @ um
            vt = vtm @ qa.T
            return u, [float(x) for x in s], vt
        dw = b_np @ a_np
        u, s, vt = np.linalg.svd(dw, full_matrices=False)
        return u, [float(x) for x in s], vt

    if r_sum < min(n_out, k_in):
        b_mat = [list(b_flat[o * r_sum:(o + 1) * r_sum]) for o in range(n_out)]
        at_mat = [[a_flat[r * k_in + k] for r in range(r_sum)] for k in range(k_in)]
        qb, rb = _qr_thin_pure(b_mat)
        qa, ra = _qr_thin_pure(at_mat)
        # core = rb @ ra^T (r_sum x r_sum)
        core = [
            [sum(rb[i][t] * ra[j][t] for t in range(r_sum)) for j in range(r_sum)]
            for i in range(r_sum)
        ]
        um, s, vtm = _svd_dense_pure(core)
        # u = qb @ um (n_out x r_sum)
        u = [
            [sum(qb[o][t] * um[t][j] for t in range(r_sum)) for j in range(r_sum)]
            for o in range(n_out)
        ]
        # vt = vtm @ qa^T (r_sum x k_in)
        vt = [
            [sum(vtm[i][t] * qa[k][t] for t in range(r_sum)) for k in range(k_in)]
            for i in range(r_sum)
        ]
        return u, s, vt

    dw = _matmul_f64_pure(b_flat, a_flat, n_out, r_sum, k_in)
    return _svd_dense_pure(dw)


def _factors_from_svd(
    u: Any,
    s_vals: Sequence[float],
    vt: Any,
    n_out: int,
    k_in: int,
    target_rank: int,
    *,
    force_pure_python: bool = False,
) -> Tuple[array, array]:
    """Reconstruct balanced LoRA factors ``(a_flat, b_flat)`` of rank ``target_rank`` from SVD.

    Splits ``sqrt(S)`` symmetrically between ``B = U * sqrt(S)`` and ``A = sqrt(S) * Vt``
    so ``B @ A == U[:, :r] @ diag(S[:r]) @ Vt[:r, :]`` with optimal dynamic range for F16/Q8_0.
    """
    avail = min(target_rank, len(s_vals))
    if _use_numpy(force_pure_python):
        sq = np.sqrt(np.maximum(0.0, np.asarray(s_vals[:avail], dtype=np.float64)))
        b_np = np.zeros((n_out, target_rank), dtype=np.float64)
        a_np = np.zeros((target_rank, k_in), dtype=np.float64)
        b_np[:, :avail] = u[:, :avail] * sq[None, :]
        a_np[:avail, :] = sq[:, None] * vt[:avail, :]
        a_out = array("f")
        a_out.frombytes(a_np.astype("<f4").tobytes())
        b_out = array("f")
        b_out.frombytes(b_np.astype("<f4").tobytes())
        if sys.byteorder != "little":
            a_out.byteswap()
            b_out.byteswap()
        return a_out, b_out

    sq_list = [math.sqrt(max(0.0, s_vals[j])) for j in range(avail)]
    a_out = array("f", [0.0] * (target_rank * k_in))
    b_out = array("f", [0.0] * (n_out * target_rank))
    for j in range(avail):
        sq = sq_list[j]
        vt_j = vt[j]
        a_off = j * k_in
        for k in range(k_in):
            a_out[a_off + k] = sq * vt_j[k]
        for o in range(n_out):
            b_out[o * target_rank + j] = u[o][j] * sq
    return a_out, b_out


def _ties_merge_deltas(
    deltas: Sequence[Any],
    n_out: int,
    k_in: int,
    density: float,
    *,
    force_pure_python: bool = False,
) -> Any:
    """TIES-Merging on dense delta matrices: Trim -> Elect dominant sign -> Disjoint Merge."""
    n_elems = n_out * k_in
    if n_elems == 0:
        return np.zeros((n_out, k_in), dtype=np.float64) if _use_numpy(force_pure_python) else []

    keep_k = max(1, min(n_elems, int(round(density * n_elems))))

    if _use_numpy(force_pure_python):
        trimmed_list = []
        for dw in deltas:
            flat = np.asarray(dw, dtype=np.float64).reshape(-1)
            if density < 1.0 and keep_k < n_elems:
                abs_flat = np.abs(flat)
                # Partition to keep top keep_k magnitudes cleanly
                idx_keep = np.argpartition(abs_flat, n_elems - keep_k)[n_elems - keep_k:]
                t = np.zeros_like(flat)
                t[idx_keep] = flat[idx_keep]
            else:
                t = flat.copy()
            trimmed_list.append(t)

        stacked = np.stack(trimmed_list, axis=0)  # (m, n_elems)
        # Step 2: Elect dominant sign via aggregate signed sum
        agg_sum = np.sum(stacked, axis=0)
        elected_sign = np.sign(agg_sum)  # -1, 0, +1
        # Step 3: Disjoint Merge (mean of non-zero trimmed entries matching elected sign)
        agree = (stacked * elected_sign[None, :]) > 0.0
        agree_sum = np.sum(np.where(agree, stacked, 0.0), axis=0)
        agree_cnt = np.sum(agree, axis=0)
        merged = np.where(agree_cnt > 0, agree_sum / np.maximum(1, agree_cnt), 0.0)
        return merged.reshape(n_out, k_in)

    # Pure-Python path
    trimmed_flat: List[List[float]] = []
    for dw in deltas:
        flat = [dw[o][k] for o in range(n_out) for k in range(k_in)]
        if density < 1.0 and keep_k < n_elems:
            top_indices = sorted(range(n_elems), key=lambda idx: abs(flat[idx]), reverse=True)[:keep_k]
            t = [0.0] * n_elems
            for idx in top_indices:
                t[idx] = flat[idx]
        else:
            t = flat
        trimmed_flat.append(t)

    merged_flat = [0.0] * n_elems
    m = len(trimmed_flat)
    for idx in range(n_elems):
        agg = 0.0
        for c in range(m):
            agg += trimmed_flat[c][idx]
        if agg == 0.0:
            continue
        sign = 1.0 if agg > 0.0 else -1.0
        acc = 0.0
        cnt = 0
        for c in range(m):
            v = trimmed_flat[c][idx]
            if v * sign > 0.0:
                acc += v
                cnt += 1
        if cnt > 0:
            merged_flat[idx] = acc / cnt

    return [merged_flat[o * k_in:(o + 1) * k_in] for o in range(n_out)]


def _derive_subseed(seed: int, base: str, expert_idx: int, contrib_idx: int) -> int:
    h = hashlib.blake2b(
        f"{seed}:{base}:{expert_idx}:{contrib_idx}".encode("utf-8"),
        digest_size=8,
    ).digest()
    return int.from_bytes(h, "little")


def _dare_merge_deltas(
    deltas: Sequence[Any],
    n_out: int,
    k_in: int,
    drop_rate: float,
    seed: int,
    base: str,
    expert_idx: int,
    *,
    force_pure_python: bool = False,
) -> Any:
    """DARE-Merging: randomly drop entries with probability ``p`` and rescale by ``1/(1-p)``."""
    keep_prob = 1.0 - drop_rate
    inv_keep = 1.0 / keep_prob

    if _use_numpy(force_pure_python):
        merged = np.zeros((n_out, k_in), dtype=np.float64)
        for c_idx, dw in enumerate(deltas):
            arr = np.asarray(dw, dtype=np.float64).reshape(n_out, k_in)
            if drop_rate == 0.0:
                merged += arr
            else:
                rng = np.random.default_rng(_derive_subseed(seed, base, expert_idx, c_idx))
                mask = rng.random((n_out, k_in)) >= drop_rate
                merged += np.where(mask, arr * inv_keep, 0.0)
        return merged

    merged_py = [[0.0] * k_in for _ in range(n_out)]
    for c_idx, dw in enumerate(deltas):
        if drop_rate == 0.0:
            for o in range(n_out):
                row_m = merged_py[o]
                row_d = dw[o]
                for k in range(k_in):
                    row_m[k] += row_d[k]
        else:
            rng_py = random.Random(_derive_subseed(seed, base, expert_idx, c_idx))
            for o in range(n_out):
                row_m = merged_py[o]
                row_d = dw[o]
                for k in range(k_in):
                    if rng_py.random() >= drop_rate:
                        row_m[k] += row_d[k] * inv_keep
    return merged_py


def _knots_merge_deltas(
    slices: Sequence[Any],
    density: float = 0.7,
    force_pure_python: bool = False,
) -> Any:
    """Order-independent KnOTS subspace merge on dense delta matrices.

    Projects all input adapter deltas into a shared order-independent joint SVD
    basis ``(U, V^T)`` computed from the symmetric Gram sums
    ``G_L = sum_i (dW_i @ dW_i^T)`` and ``G_R = sum_i (dW_i^T @ dW_i)``,
    transforms each adapter into aligned coordinates ``C_i = U^T @ dW_i @ V``,
    runs TIES (top-k density trimming + dominant sign election + disjoint merge)
    on ``C_i``, and reconstructs ``dW_KnOTS = U @ C_merged @ V^T``.
    """
    m = len(slices)
    if m == 0:
        return np.zeros((0, 0), dtype=np.float64) if _use_numpy(force_pure_python) else []

    if _use_numpy(force_pure_python):
        arrs = [np.asarray(dw, dtype=np.float64) for dw in slices]
        n_out, k_in = arrs[0].shape
        if n_out == 0 or k_in == 0:
            return np.zeros((n_out, k_in), dtype=np.float64)
        if m == 1:
            return arrs[0].copy()

        g_left = np.zeros((n_out, n_out), dtype=np.float64)
        g_right = np.zeros((k_in, k_in), dtype=np.float64)
        for dw in arrs:
            g_left += dw @ dw.T
            g_right += dw.T @ dw

        evals_l, evecs_l = np.linalg.eigh(g_left)
        evals_r, evecs_r = np.linalg.eigh(g_right)
        evals_l = evals_l[::-1]
        evecs_l = evecs_l[:, ::-1]
        evals_r = evals_r[::-1]
        evecs_r = evecs_r[:, ::-1]

        max_l = float(evals_l[0]) if len(evals_l) > 0 else 0.0
        max_r = float(evals_r[0]) if len(evals_r) > 0 else 0.0
        if max_l <= 1e-24 or max_r <= 1e-24:
            return np.zeros((n_out, k_in), dtype=np.float64)

        d_u = max(1, int(np.sum(evals_l > 1e-12 * max_l)))
        d_v = max(1, int(np.sum(evals_r > 1e-12 * max_r)))
        u = evecs_l[:, :d_u]
        v = evecs_r[:, :d_v]

        coords = [u.T @ dw @ v for dw in arrs]
        c_merged = _ties_merge_deltas(coords, d_u, d_v, density, force_pure_python=False)
        return u @ c_merged @ v.T

    # Pure-Python path
    n_out = len(slices[0])
    k_in = len(slices[0][0]) if n_out > 0 else 0
    if n_out == 0 or k_in == 0:
        return [[0.0] * k_in for _ in range(n_out)]
    if m == 1:
        return [[float(v) for v in row] for row in slices[0]]

    mats: List[List[List[float]]] = [
        [[float(v) for v in row] for row in dw] for dw in slices
    ]

    g_left = [[0.0] * n_out for _ in range(n_out)]
    for dw in mats:
        for i in range(n_out):
            dwi = dw[i]
            gl_i = g_left[i]
            for j in range(i, n_out):
                dwj = dw[j]
                gl_i[j] += sum(dwi[k] * dwj[k] for k in range(k_in))
    for i in range(n_out):
        for j in range(i):
            g_left[i][j] = g_left[j][i]

    g_right = [[0.0] * k_in for _ in range(k_in)]
    for dw in mats:
        for o in range(n_out):
            dwo = dw[o]
            for i in range(k_in):
                vi = dwo[i]
                if vi == 0.0:
                    continue
                gr_i = g_right[i]
                for j in range(i, k_in):
                    gr_i[j] += vi * dwo[j]
    for i in range(k_in):
        for j in range(i):
            g_right[i][j] = g_right[j][i]

    evals_l, evecs_l = _symmetric_jacobi_eigen_pure(g_left)
    evals_r, evecs_r = _symmetric_jacobi_eigen_pure(g_right)

    max_l = evals_l[0] if evals_l else 0.0
    max_r = evals_r[0] if evals_r else 0.0
    if max_l <= 1e-24 or max_r <= 1e-24:
        return [[0.0] * k_in for _ in range(n_out)]

    d_u = max(1, sum(1 for ev in evals_l if ev > 1e-12 * max_l))
    d_v = max(1, sum(1 for ev in evals_r if ev > 1e-12 * max_r))

    u = [[evecs_l[o][c] for c in range(d_u)] for o in range(n_out)]
    v = [[evecs_r[k][c] for c in range(d_v)] for k in range(k_in)]

    coords_py: List[List[List[float]]] = []
    for dw in mats:
        tmp = [
            [sum(dw[o][k] * v[k][c] for k in range(k_in)) for c in range(d_v)]
            for o in range(n_out)
        ]
        c_i = [
            [sum(u[o][r] * tmp[o][c] for o in range(n_out)) for c in range(d_v)]
            for r in range(d_u)
        ]
        coords_py.append(c_i)

    c_merged = _ties_merge_deltas(coords_py, d_u, d_v, density, force_pure_python=True)

    uc = [
        [sum(u[o][r] * c_merged[r][c] for r in range(d_u)) for c in range(d_v)]
        for o in range(n_out)
    ]
    return [
        [sum(uc[o][c] * v[k][c] for c in range(d_v)) for k in range(k_in)]
        for o in range(n_out)
    ]


def _knots_svd_slice(
    slice_inputs: Sequence[Tuple[Sequence[float], Sequence[float], int, float]],
    n_out: int,
    k_in: int,
    density: float,
    *,
    force_pure_python: bool = False,
) -> Tuple[Any, List[float], Any]:
    """Compute thin SVD ``(U, S, Vt)`` of the KnOTS-merged delta for a single slice.

    Uses QR-accelerated low-rank joint basis construction for large matrices
    (``max(n_out, k_in) > 128`` and ``r_sum < min(n_out, k_in)``) to avoid
    materializing ``n_out x k_in`` dense deltas, and exact dense Gram sums
    via ``_knots_merge_deltas`` for smaller matrices.
    """
    m = len(slice_inputs)
    if m == 1:
        a0, b0, r0, s0 = slice_inputs[0]
        a_cat, b_cat, r_cat = _concat_slice_factors([(a0, b0, r0, s0)], n_out, k_in)
        return _svd_decompose_low_rank_slice(
            b_cat, a_cat, n_out, r_cat, k_in, force_pure_python=force_pure_python
        )

    r_sum = sum(r_i for _a, _b, r_i, _s in slice_inputs)
    if _use_numpy(force_pure_python) and max(n_out, k_in) > 128 and r_sum < min(n_out, k_in):
        factors: List[Tuple[Any, Any]] = []
        ml_blocks: List[Any] = []
        mr_blocks: List[Any] = []
        for a_i, b_i, r_i, s_i in slice_inputs:
            a_np = np.asarray(a_i, dtype=np.float64).reshape(r_i, k_in)
            b_np = np.asarray(b_i, dtype=np.float64).reshape(n_out, r_i) * s_i
            factors.append((a_np, b_np))
            ev_a, vec_a = np.linalg.eigh(a_np @ a_np.T)
            sq_a = np.sqrt(np.maximum(0.0, ev_a))
            ml_blocks.append(b_np @ (vec_a * sq_a[None, :]))
            ev_b, vec_b = np.linalg.eigh(b_np.T @ b_np)
            sq_b = np.sqrt(np.maximum(0.0, ev_b))
            mr_blocks.append(a_np.T @ (vec_b * sq_b[None, :]))

        ml = np.hstack(ml_blocks)
        mr = np.hstack(mr_blocks)
        ql, rl = np.linalg.qr(ml, mode="reduced")
        qr, rr = np.linalg.qr(mr, mode="reduced")
        evals_l, el = np.linalg.eigh(rl @ rl.T)
        evals_r, er = np.linalg.eigh(rr @ rr.T)
        evals_l = evals_l[::-1]
        el = el[:, ::-1]
        evals_r = evals_r[::-1]
        er = er[:, ::-1]

        max_l = float(evals_l[0]) if len(evals_l) > 0 else 0.0
        max_r = float(evals_r[0]) if len(evals_r) > 0 else 0.0
        if max_l <= 1e-24 or max_r <= 1e-24:
            return (
                np.zeros((n_out, 1), dtype=np.float64),
                [0.0],
                np.zeros((1, k_in), dtype=np.float64),
            )

        d_u = max(1, int(np.sum(evals_l > 1e-12 * max_l)))
        d_v = max(1, int(np.sum(evals_r > 1e-12 * max_r)))
        u_basis = ql @ el[:, :d_u]
        v_basis = qr @ er[:, :d_v]

        coords = [(u_basis.T @ b_np) @ (a_np @ v_basis) for a_np, b_np in factors]
        c_merged = _ties_merge_deltas(coords, d_u, d_v, density, force_pure_python=False)
        uc, s, vtc = np.linalg.svd(c_merged, full_matrices=False)
        return u_basis @ uc, [float(x) for x in s], vtc @ v_basis.T

    deltas: List[Any] = []
    for a_i, b_i, r_i, s_i in slice_inputs:
        if _use_numpy(force_pure_python):
            b_np = np.asarray(b_i, dtype=np.float64).reshape(n_out, r_i)
            a_np = np.asarray(a_i, dtype=np.float64).reshape(r_i, k_in)
            deltas.append((b_np @ a_np) * s_i)
        else:
            deltas.append(_matmul_f64_pure(b_i, a_i, n_out, r_i, k_in, scale=s_i))
    dw_merged = _knots_merge_deltas(deltas, density=density, force_pure_python=force_pure_python)
    return _svd_decompose_slice(dw_merged, n_out, k_in, force_pure_python=force_pure_python)


def _equalize_q8_factors(
    a_merged: array,
    b_merged: array,
    n_out: int,
    rank: int,
    k_in: int,
    n_exp: int,
    *,
    force_pure_python: bool = False,
) -> Tuple[array, array]:
    """Balance per-rank infinity norms between A and B before Q8_0 quantization.

    For each slice and rank index ``r``, computes ``max_a = max(|A[r, :]|)`` and
    ``max_b = max(|B[:, r]|)``; if both ``> 1e-12``, computes ``s = sqrt(max_a / max_b)``
    and scales ``B[:, r] *= s``, ``A[r, :] /= s`` so ``B @ A`` is unchanged while
    equalizing 8-bit dynamic range across both matrices.
    """
    n_slices = n_exp if n_exp > 0 else 1
    if rank <= 0 or n_out <= 0 or k_in <= 0:
        return a_merged, b_merged

    if _use_numpy(force_pure_python):
        a_np = np.asarray(a_merged, dtype=np.float64).reshape(n_slices, rank, k_in).copy()
        b_np = np.asarray(b_merged, dtype=np.float64).reshape(n_slices, n_out, rank).copy()
        max_a = np.max(np.abs(a_np), axis=2)
        max_b = np.max(np.abs(b_np), axis=1)
        valid = (max_a > 1e-12) & (max_b > 1e-12)
        scale = np.ones((n_slices, rank), dtype=np.float64)
        scale[valid] = np.sqrt(max_a[valid] / max_b[valid])
        b_np *= scale[:, None, :]
        a_np /= scale[:, :, None]
        a_out = array("f")
        a_out.frombytes(a_np.astype("<f4").tobytes())
        b_out = array("f")
        b_out.frombytes(b_np.astype("<f4").tobytes())
        if sys.byteorder != "little":
            a_out.byteswap()
            b_out.byteswap()
        return a_out, b_out

    a_out = array("f", a_merged)
    b_out = array("f", b_merged)
    a_slice_stride = rank * k_in
    b_slice_stride = n_out * rank
    for e in range(n_slices):
        a_base = e * a_slice_stride
        b_base = e * b_slice_stride
        for r in range(rank):
            a_row_start = a_base + r * k_in
            max_a = 0.0
            for k in range(k_in):
                v = abs(a_out[a_row_start + k])
                if v > max_a:
                    max_a = v
            max_b = 0.0
            for o in range(n_out):
                v = abs(b_out[b_base + o * rank + r])
                if v > max_b:
                    max_b = v
            if max_a > 1e-12 and max_b > 1e-12:
                s = math.sqrt(max_a / max_b)
                inv_s = 1.0 / s
                for k in range(k_in):
                    a_out[a_row_start + k] *= inv_s
                for o in range(n_out):
                    b_out[b_base + o * rank + r] *= s
    return a_out, b_out


def _solve_linear_pure(
    mat: Sequence[Sequence[float]],
    rhs: Sequence[Sequence[float]],
) -> List[List[float]]:
    """Pure-Python Gaussian elimination with partial pivoting for ``r x r`` system ``mat @ X = rhs``."""
    r = len(mat)
    if r == 0:
        return []
    p = len(rhs[0]) if rhs else 0
    a = [list(row) for row in mat]
    b = [list(row) for row in rhs]

    for col in range(r):
        piv_row = col
        piv_abs = abs(a[col][col])
        for row in range(col + 1, r):
            v = abs(a[row][col])
            if v > piv_abs:
                piv_abs = v
                piv_row = row
        if piv_row != col:
            a[col], a[piv_row] = a[piv_row], a[col]
            b[col], b[piv_row] = b[piv_row], b[col]
        piv = a[col][col]
        if abs(piv) < 1e-30:
            continue
        inv_piv = 1.0 / piv
        a_col = a[col]
        b_col = b[col]
        for row in range(col + 1, r):
            factor = a[row][col] * inv_piv
            if factor == 0.0:
                continue
            a_row = a[row]
            a_row[col] = 0.0
            for c in range(col + 1, r):
                a_row[c] -= factor * a_col[c]
            b_row = b[row]
            for j in range(p):
                b_row[j] -= factor * b_col[j]

    x = [[0.0] * p for _ in range(r)]
    for row in range(r - 1, -1, -1):
        piv = a[row][row]
        if abs(piv) < 1e-30:
            continue
        inv_piv = 1.0 / piv
        a_row = a[row]
        b_row = b[row]
        x_row = x[row]
        for j in range(p):
            s = b_row[j]
            for c in range(row + 1, r):
                s -= a_row[c] * x[c][j]
            x_row[j] = s * inv_piv
    return x


def _slice_signal_and_error_sq(
    a0: Sequence[float],
    b0: Sequence[float],
    a_hat: Sequence[float],
    b_hat: Sequence[float],
    n_out: int,
    rank: int,
    k_in: int,
    *,
    force_pure_python: bool = False,
) -> Tuple[float, float]:
    """Compute ``(||B0@A0||_F^2, ||B0@A0 - B_hat@A_hat||_F^2)`` accurately for one slice."""
    if _use_numpy(force_pure_python):
        a0_np = np.asarray(a0, dtype=np.float64).reshape(rank, k_in)
        b0_np = np.asarray(b0, dtype=np.float64).reshape(n_out, rank)
        ah_np = np.asarray(a_hat, dtype=np.float64).reshape(rank, k_in)
        bh_np = np.asarray(b_hat, dtype=np.float64).reshape(n_out, rank)
        sig_sq = max(0.0, float(np.sum((b0_np.T @ b0_np) * (a0_np @ a0_np.T))))
        if n_out * k_in <= 65536:
            diff = (b0_np @ a0_np) - (bh_np @ ah_np)
            err_sq = float(np.sum(diff * diff))
        else:
            b_cat = np.hstack([b0_np, -bh_np])
            a_cat_t = np.hstack([a0_np.T, ah_np.T])
            rb = np.linalg.qr(b_cat, mode="r")
            ra = np.linalg.qr(a_cat_t, mode="r")
            core = rb @ ra.T
            err_sq = float(np.sum(core * core))
        return sig_sq, max(0.0, err_sq)

    if n_out * k_in <= 65536:
        dw0 = _matmul_f64_pure(b0, a0, n_out, rank, k_in)
        dwh = _matmul_f64_pure(b_hat, a_hat, n_out, rank, k_in)
        sig_sq = 0.0
        err_sq = 0.0
        for o in range(n_out):
            r0 = dw0[o]
            rh = dwh[o]
            for k in range(k_in):
                v0 = r0[k]
                d = v0 - rh[k]
                sig_sq += v0 * v0
                err_sq += d * d
        return sig_sq, err_sq

    sig_sq = max(
        0.0,
        _pair_slice_inner_product(a0, b0, rank, 1.0, a0, b0, rank, 1.0, n_out, k_in, force_pure_python=True),
    )
    hat_sq = max(
        0.0,
        _pair_slice_inner_product(a_hat, b_hat, rank, 1.0, a_hat, b_hat, rank, 1.0, n_out, k_in, force_pure_python=True),
    )
    cross = _pair_slice_inner_product(a0, b0, rank, 1.0, a_hat, b_hat, rank, 1.0, n_out, k_in, force_pure_python=True)
    return sig_sq, max(0.0, sig_sq + hat_sq - 2.0 * cross)


def _als_step_b_slice(
    a0: Sequence[float],
    b0: Sequence[float],
    a_hat: Sequence[float],
    n_out: int,
    rank: int,
    k_in: int,
    *,
    force_pure_python: bool = False,
) -> array:
    """Solve ridge-stabilized ``B_new = (ΔW @ A_hat^T) @ inv(A_hat @ A_hat^T + lambda * I)``."""
    if _use_numpy(force_pure_python):
        a0_np = np.asarray(a0, dtype=np.float64).reshape(rank, k_in)
        b0_np = np.asarray(b0, dtype=np.float64).reshape(n_out, rank)
        ah_np = np.asarray(a_hat, dtype=np.float64).reshape(rank, k_in)
        ga = ah_np @ ah_np.T
        tr_a = float(np.trace(ga))
        lam = 1e-6 * (tr_a / float(rank)) + 1e-12
        ga_reg = ga + lam * np.eye(rank, dtype=np.float64)
        rhs_b = b0_np @ (a0_np @ ah_np.T)  # (n_out, rank)
        b_new = np.linalg.solve(ga_reg, rhs_b.T).T
        out = array("f")
        out.frombytes(b_new.astype("<f4").tobytes())
        if sys.byteorder != "little":
            out.byteswap()
        return out

    # Pure-Python path
    ga = [[0.0] * rank for _ in range(rank)]
    ca = [[0.0] * rank for _ in range(rank)]
    for i in range(rank):
        ai_off = i * k_in
        for j in range(rank):
            aj_off = j * k_in
            s_ga = 0.0
            s_ca = 0.0
            for k in range(k_in):
                ah_jk = a_hat[aj_off + k]
                s_ga += a_hat[ai_off + k] * ah_jk
                s_ca += a0[ai_off + k] * ah_jk
            ga[i][j] = s_ga
            ca[i][j] = s_ca
    tr_a = sum(ga[i][i] for i in range(rank))
    lam = 1e-6 * (tr_a / float(rank)) + 1e-12
    for i in range(rank):
        ga[i][i] += lam

    # rhs_b_t[j][o] = sum_i b0[o, i] * ca[i][j]
    rhs_b_t = [[0.0] * n_out for _ in range(rank)]
    for o in range(n_out):
        b_off = o * rank
        for j in range(rank):
            acc = 0.0
            for i in range(rank):
                acc += b0[b_off + i] * ca[i][j]
            rhs_b_t[j][o] = acc

    b_new_t = _solve_linear_pure(ga, rhs_b_t)
    out = array("f", [0.0] * (n_out * rank))
    for o in range(n_out):
        b_off = o * rank
        for j in range(rank):
            out[b_off + j] = b_new_t[j][o]
    return out


def _als_step_a_slice(
    a0: Sequence[float],
    b0: Sequence[float],
    b_hat: Sequence[float],
    n_out: int,
    rank: int,
    k_in: int,
    *,
    force_pure_python: bool = False,
) -> array:
    """Solve ridge-stabilized ``A_new = inv(B_hat^T @ B_hat + lambda * I) @ (B_hat^T @ ΔW)``."""
    if _use_numpy(force_pure_python):
        a0_np = np.asarray(a0, dtype=np.float64).reshape(rank, k_in)
        b0_np = np.asarray(b0, dtype=np.float64).reshape(n_out, rank)
        bh_np = np.asarray(b_hat, dtype=np.float64).reshape(n_out, rank)
        gb = bh_np.T @ bh_np
        tr_b = float(np.trace(gb))
        lam = 1e-6 * (tr_b / float(rank)) + 1e-12
        gb_reg = gb + lam * np.eye(rank, dtype=np.float64)
        rhs_a = (bh_np.T @ b0_np) @ a0_np  # (rank, k_in)
        a_new = np.linalg.solve(gb_reg, rhs_a)
        out = array("f")
        out.frombytes(a_new.astype("<f4").tobytes())
        if sys.byteorder != "little":
            out.byteswap()
        return out

    # Pure-Python path
    gb = [[0.0] * rank for _ in range(rank)]
    cb = [[0.0] * rank for _ in range(rank)]
    for o in range(n_out):
        off = o * rank
        for i in range(rank):
            bh_oi = b_hat[off + i]
            if bh_oi == 0.0:
                continue
            gb_i = gb[i]
            cb_i = cb[i]
            for j in range(rank):
                gb_i[j] += bh_oi * b_hat[off + j]
                cb_i[j] += bh_oi * b0[off + j]
    tr_b = sum(gb[i][i] for i in range(rank))
    lam = 1e-6 * (tr_b / float(rank)) + 1e-12
    for i in range(rank):
        gb[i][i] += lam

    # rhs_a[i][k] = sum_j cb[i][j] * a0[j, k]
    rhs_a = [[0.0] * k_in for _ in range(rank)]
    for i in range(rank):
        cb_i = cb[i]
        row = rhs_a[i]
        for j in range(rank):
            c_ij = cb_i[j]
            if c_ij == 0.0:
                continue
            a_off = j * k_in
            for k in range(k_in):
                row[k] += c_ij * a0[a_off + k]

    a_new = _solve_linear_pure(gb, rhs_a)
    out = array("f", [0.0] * (rank * k_in))
    for i in range(rank):
        a_off = i * k_in
        row = a_new[i]
        for k in range(k_in):
            out[a_off + k] = row[k]
    return out


def _als_refine_q8_pair(
    a_merged: array,
    b_merged: array,
    n_out: int,
    rank: int,
    k_in: int,
    n_exp: int,
    *,
    refine_iters: int = 2,
    force_pure_python: bool = False,
) -> Tuple[int, bytes, bool, int, bytes, bool, float, float, bool]:
    """Encode a LoRA pair to Q8_0 (with F16 fallback if not divisible by 32) and run
    monotone-safe Alternating Least-Squares (ALS) quantization error compensation.

    Returns ``(a_ttype, a_bytes, a_fb, b_ttype, b_bytes, b_fb, signal_sq, error_sq, refined)``.
    """
    n_slices = n_exp if n_exp > 0 else 1
    a_stride = rank * k_in
    b_stride = n_out * rank
    a_can_q8 = (len(a_merged) % Q8_0_BLOCK_ELEMS == 0)
    b_can_q8 = (len(b_merged) % Q8_0_BLOCK_ELEMS == 0)

    def _enc_dec(vals: Sequence[float], can_q8: bool) -> Tuple[int, bytes, bool, array]:
        if can_q8:
            raw = f32_to_q8_0_bytes(vals, force_pure_python=force_pure_python)
            hat = q8_0_bytes_to_f32_array(raw, len(vals), force_pure_python=force_pure_python)
            return GGML_TYPE_Q8_0, raw, False, hat
        raw = f32_to_f16_bytes(vals)
        hat = f16_bytes_to_f32_array(raw, len(vals))
        return GGML_TYPE_F16, raw, True, hat

    def _total_sig_err(a_hat_all: Sequence[float], b_hat_all: Sequence[float]) -> Tuple[float, float]:
        tot_sig = 0.0
        tot_err = 0.0
        for e in range(n_slices):
            a0_e = a_merged[e * a_stride:(e + 1) * a_stride]
            b0_e = b_merged[e * b_stride:(e + 1) * b_stride]
            ah_e = a_hat_all[e * a_stride:(e + 1) * a_stride]
            bh_e = b_hat_all[e * b_stride:(e + 1) * b_stride]
            s_sq, e_sq = _slice_signal_and_error_sq(
                a0_e, b0_e, ah_e, bh_e, n_out, rank, k_in,
                force_pure_python=force_pure_python,
            )
            tot_sig += s_sq
            tot_err += e_sq
        return tot_sig, tot_err

    # Per-slice independent ALS when multiple slices are each Q8_0 block-aligned
    per_slice_aligned = (
        n_slices > 1
        and a_can_q8
        and b_can_q8
        and (a_stride % Q8_0_BLOCK_ELEMS == 0)
        and (b_stride % Q8_0_BLOCK_ELEMS == 0)
    )

    if per_slice_aligned and refine_iters > 0 and rank > 0:
        a_chunks: List[bytes] = []
        b_chunks: List[bytes] = []
        total_sig_sq = 0.0
        total_err_sq = 0.0
        any_refined = False

        for e in range(n_slices):
            a0_e = a_merged[e * a_stride:(e + 1) * a_stride]
            b0_e = b_merged[e * b_stride:(e + 1) * b_stride]
            _, best_ab, _, best_ah = _enc_dec(a0_e, True)
            _, best_bb, _, best_bh = _enc_dec(b0_e, True)
            sig_e, best_err_e = _slice_signal_and_error_sq(
                a0_e, b0_e, best_ah, best_bh, n_out, rank, k_in,
                force_pure_python=force_pure_python,
            )
            cur_ah = best_ah
            if sig_e > 0.0 and best_err_e > 1e-30:
                for _it in range(refine_iters):
                    b_new_e = _als_step_b_slice(
                        a0_e, b0_e, cur_ah, n_out, rank, k_in,
                        force_pure_python=force_pure_python,
                    )
                    _, cand_bb, _, cand_bh = _enc_dec(b_new_e, True)
                    a_new_e = _als_step_a_slice(
                        a0_e, b0_e, cand_bh, n_out, rank, k_in,
                        force_pure_python=force_pure_python,
                    )
                    _, cand_ab, _, cand_ah = _enc_dec(a_new_e, True)
                    _, cand_err_e = _slice_signal_and_error_sq(
                        a0_e, b0_e, cand_ah, cand_bh, n_out, rank, k_in,
                        force_pure_python=force_pure_python,
                    )
                    cur_ah = cand_ah
                    if cand_err_e < best_err_e:
                        best_err_e = cand_err_e
                        best_ab = cand_ab
                        best_bb = cand_bb
                        any_refined = True
            a_chunks.append(best_ab)
            b_chunks.append(best_bb)
            total_sig_sq += sig_e
            total_err_sq += best_err_e

        return (
            GGML_TYPE_Q8_0, b"".join(a_chunks), False,
            GGML_TYPE_Q8_0, b"".join(b_chunks), False,
            total_sig_sq, total_err_sq, any_refined,
        )

    a_ttype, best_a_bytes, a_fb, best_a_hat = _enc_dec(a_merged, a_can_q8)
    b_ttype, best_b_bytes, b_fb, best_b_hat = _enc_dec(b_merged, b_can_q8)
    signal_sq, best_err_sq = _total_sig_err(best_a_hat, best_b_hat)

    if refine_iters <= 0 or not (a_can_q8 or b_can_q8) or rank <= 0 or signal_sq <= 0.0 or best_err_sq <= 1e-30:
        return (
            a_ttype, best_a_bytes, a_fb,
            b_ttype, best_b_bytes, b_fb,
            signal_sq, best_err_sq, False,
        )

    cur_a_hat = best_a_hat
    refined = False
    for _it in range(refine_iters):
        b_new_all = array("f")
        for e in range(n_slices):
            a0_e = a_merged[e * a_stride:(e + 1) * a_stride]
            b0_e = b_merged[e * b_stride:(e + 1) * b_stride]
            ah_e = cur_a_hat[e * a_stride:(e + 1) * a_stride]
            b_new_all.extend(
                _als_step_b_slice(a0_e, b0_e, ah_e, n_out, rank, k_in, force_pure_python=force_pure_python)
            )
        _, cand_b_bytes, _, cand_b_hat = _enc_dec(b_new_all, b_can_q8)

        a_new_all = array("f")
        for e in range(n_slices):
            a0_e = a_merged[e * a_stride:(e + 1) * a_stride]
            b0_e = b_merged[e * b_stride:(e + 1) * b_stride]
            bh_e = cand_b_hat[e * b_stride:(e + 1) * b_stride]
            a_new_all.extend(
                _als_step_a_slice(a0_e, b0_e, bh_e, n_out, rank, k_in, force_pure_python=force_pure_python)
            )
        _, cand_a_bytes, _, cand_a_hat = _enc_dec(a_new_all, a_can_q8)

        _, cand_err_sq = _total_sig_err(cand_a_hat, cand_b_hat)
        cur_a_hat = cand_a_hat
        if cand_err_sq < best_err_sq:
            best_err_sq = cand_err_sq
            best_a_bytes = cand_a_bytes
            best_b_bytes = cand_b_bytes
            refined = True

    return (
        a_ttype, best_a_bytes, a_fb,
        b_ttype, best_b_bytes, b_fb,
        signal_sq, best_err_sq, refined,
    )


def _prune_live_svd_rank(
    per_slice_svd: Sequence[Tuple[Any, Sequence[float], Any]],
    r_before: int,
    prune_threshold: float,
) -> Tuple[int, int]:
    """Prune trailing singular values ``s[k] < prune_threshold * s[0]``.

    Always keeps rank >= 1 if ``s[0] > prune_threshold * 1e-2``.
    Returns ``(r_after, pruned_rank_count)``.
    """
    if prune_threshold <= 0.0 or r_before <= 1:
        return r_before, 0
    live_ranks: List[int] = []
    for _u, s_vals, _vt in per_slice_svd:
        if not s_vals:
            live_ranks.append(0)
            continue
        s0 = float(s_vals[0])
        if s0 <= prune_threshold * 1e-2:
            live_ranks.append(0)
            continue
        cutoff = prune_threshold * s0
        r_slice = 0
        for s in s_vals[:r_before]:
            if float(s) >= cutoff:
                r_slice += 1
            else:
                break
        live_ranks.append(max(1, r_slice))
    r_after = max(1, min(r_before, max(live_ranks) if live_ranks else 1))
    return r_after, max(0, r_before - r_after)


def _estimate_pair_payload_bytes(
    k_in: int,
    n_out: int,
    n_exp: int,
    rank: int,
    out_dtype: str,
) -> int:
    """Estimate exact encoded payload bytes for a merged (lora_a, lora_b) pair."""
    n_slices = n_exp if n_exp > 0 else 1
    a_elems = n_slices * rank * k_in
    b_elems = n_slices * n_out * rank
    if out_dtype == "q8_0":
        a_bytes = (
            (a_elems // Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES
            if (a_elems % Q8_0_BLOCK_ELEMS == 0)
            else a_elems * 2
        )
        b_bytes = (
            (b_elems // Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES
            if (b_elems % Q8_0_BLOCK_ELEMS == 0)
            else b_elems * 2
        )
        return a_bytes + b_bytes
    return (a_elems + b_elems) * 2


def _allocate_rank_budget(
    entries: Sequence[Dict[str, Any]],
    rank_budget_mib: float,
    out_dtype: str,
) -> Dict[str, int]:
    """Greedily allocate per-tensor SVD ranks globally by marginal spectral energy per byte.

    Guarantees ``rank >= 1`` for every active tensor, then iteratively adds rank slots
    in descending order of ``sum(sigma_k^2) / bytes_per_rank`` while keeping total
    estimated output payload bytes within ``rank_budget_mib * 1024 * 1024``.
    """
    budget_bytes = rank_budget_mib * 1024.0 * 1024.0
    bytes_per_elem = (Q8_0_BLOCK_BYTES / float(Q8_0_BLOCK_ELEMS)) if out_dtype == "q8_0" else 2.0

    allocated: Dict[str, int] = {}
    used_bytes = 0
    by_base: Dict[str, Dict[str, Any]] = {}
    heap: List[Tuple[float, float, str, int]] = []

    def _slot_energy(per_slice_svd: Sequence[Tuple[Any, List[float], Any]], slot_idx: int) -> float:
        total = 0.0
        for _u, s_vals, _vt in per_slice_svd:
            if slot_idx < len(s_vals):
                sv = float(s_vals[slot_idx])
                total += sv * sv
        return total

    for entry in entries:
        base = entry["base"]
        k_in = entry["k_in"]
        n_out = entry["n_out"]
        n_exp = entry["n_exp"]
        n_slices = n_exp if n_exp > 0 else 1
        r_max = entry["r_max"]
        bpr = max(1.0, float(n_slices * (k_in + n_out)) * bytes_per_elem)
        entry["bytes_per_rank"] = bpr
        by_base[base] = entry
        allocated[base] = 1
        used_bytes += _estimate_pair_payload_bytes(k_in, n_out, n_exp, 1, out_dtype)

        if r_max > 1:
            e1 = _slot_energy(entry["per_slice_svd"], 1)
            if e1 > 0.0:
                heapq.heappush(heap, (-(e1 / bpr), -e1, base, 1))

    while heap:
        _neg_score, _neg_e, base, slot_idx = heapq.heappop(heap)
        entry = by_base[base]
        cur_r = allocated[base]
        if slot_idx != cur_r:
            continue
        new_r = cur_r + 1
        old_b = _estimate_pair_payload_bytes(
            entry["k_in"], entry["n_out"], entry["n_exp"], cur_r, out_dtype
        )
        new_b = _estimate_pair_payload_bytes(
            entry["k_in"], entry["n_out"], entry["n_exp"], new_r, out_dtype
        )
        delta_b = new_b - old_b
        if used_bytes + delta_b <= budget_bytes:
            allocated[base] = new_r
            used_bytes += delta_b
            if new_r < entry["r_max"]:
                next_e = _slot_energy(entry["per_slice_svd"], new_r)
                if next_e > 0.0:
                    bpr = entry["bytes_per_rank"]
                    heapq.heappush(heap, (-(next_e / bpr), -next_e, base, new_r))

    return allocated


# ---------------------------------------------------------------------------
# GGUF v2/v3 Reader & v3 Writer
# ---------------------------------------------------------------------------

def _strip_weight_suffix(s: str) -> str:
    return s[:-7] if s.endswith(".weight") else s


def _canonical_target_for_base(base: str) -> Tuple[int, str, str]:
    """Return ``(layer_idx, suffix, canonical_target)`` matching ``mix_gguf_lora.hpp``."""
    if base == "output.weight":
        return -1, "", "lm_head"
    if base.startswith("blk."):
        rest = base[4:]
        dot = rest.find(".")
        if dot > 0 and rest[:dot].isdigit():
            layer_idx = int(rest[:dot])
            suffix = rest[dot + 1:]
            canon_map = {
                "attn_q.weight": "attn_q",
                "attn_k.weight": "attn_k",
                "attn_v.weight": "attn_v",
                "attn_qkv.weight": "gdn_qkv",
                "attn_gate.weight": "gdn_z",
                "attn_qkv_gate.weight": "attn_qkv_gate",
                "attn_output.weight": "attn_out",
                "ssm_out.weight": "attn_out",
                "ffn_gate_shexp.weight": "sh_gate",
                "ffn_up_shexp.weight": "sh_up",
                "ffn_down_shexp.weight": "sh_down",
                "ffn_gate_exps.weight": "moe_gate",
                "ffn_up_exps.weight": "moe_up",
                "ffn_down_exps.weight": "moe_down",
            }
            return layer_idx, suffix, canon_map.get(suffix, "")
    return -1, "", ""


def _resolve_pair_alpha(
    alpha_default: float,
    alpha_overrides: Dict[str, float],
    base: str,
) -> float:
    """Resolve per-tensor alpha override using the exact precedence in ``mix_gguf_lora.hpp``."""
    if not alpha_overrides:
        return alpha_default

    base_nw = _strip_weight_suffix(base)
    candidates = [f"{base}.alpha"]
    if base_nw != base:
        candidates.append(f"{base_nw}.alpha")
    candidates.append(f"adapter.lora.alpha.{base}")
    if base_nw != base:
        candidates.append(f"adapter.lora.alpha.{base_nw}")

    layer_idx, suffix, canonical = _canonical_target_for_base(base)
    if layer_idx >= 0 and canonical:
        candidates.append(f"blk.{layer_idx}.{canonical}.alpha")
    if suffix:
        suffix_nw = _strip_weight_suffix(suffix)
        candidates.append(f"adapter.lora.alpha.{suffix}")
        if suffix_nw != suffix:
            candidates.append(f"adapter.lora.alpha.{suffix_nw}")
    if canonical:
        candidates.append(f"adapter.lora.alpha.{canonical}")

    for key in candidates:
        if key in alpha_overrides:
            return alpha_overrides[key]
    return alpha_default


def compute_effective_scale(alpha: float, rank: int, weight: float) -> float:
    """Compute effective LoRA multiplier matching ``GgufLoraHost::compute_effective_scale``."""
    if rank <= 0:
        return 0.0
    return (weight * alpha / float(rank)) if alpha > 0.0 else weight


def read_gguf_lora(path: str) -> Dict[str, Any]:
    """Read a GGUF v2/v3 LoRA file including metadata and decoded float32 tensor pairs."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"GGUF LoRA file not found: {path}")

    file_size = os.path.getsize(path)
    with open(path, "rb") as fp:
        magic = _read_exact(fp, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file: {path!r} (magic={magic!r})")
        version, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(fp, 20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {path!r} (expected 2 or 3)")
        if n_tensors > _MAX_GGUF_TENSOR_COUNT:
            raise ValueError(f"Unreasonable GGUF tensor count {n_tensors} in {path!r}")
        if n_kv > _MAX_GGUF_KV_COUNT:
            raise ValueError(f"Unreasonable GGUF metadata KV count {n_kv} in {path!r}")

        metadata: Dict[str, Any] = {}
        alpha_overrides: Dict[str, float] = {}
        for _ in range(n_kv):
            key = _read_gguf_str(fp)
            vtype = struct.unpack("<I", _read_exact(fp, 4))[0]
            val = _read_gguf_value(fp, vtype)
            metadata[key] = val
            if (
                (key.endswith(".alpha") or key.startswith("adapter.lora.alpha."))
                and isinstance(val, (int, float))
                and not isinstance(val, bool)
            ):
                fval = float(val)
                if not math.isfinite(fval):
                    raise ValueError(f"Non-finite alpha override for {key!r} in {path!r}")
                alpha_overrides[key] = fval

        raw_align = metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT)
        alignment = (
            int(raw_align)
            if (
                isinstance(raw_align, int)
                and not isinstance(raw_align, bool)
                and 1 <= raw_align <= _MAX_GGUF_ALIGNMENT
                and (raw_align & (raw_align - 1)) == 0
            )
            else GGUF_DEFAULT_ALIGNMENT
        )

        alpha_raw = metadata.get("adapter.lora.alpha", 0.0)
        alpha_default = (
            float(alpha_raw)
            if isinstance(alpha_raw, (int, float)) and not isinstance(alpha_raw, bool)
            else 0.0
        )
        if not math.isfinite(alpha_default):
            raise ValueError(f"Non-finite adapter.lora.alpha in {path!r}")

        tensor_infos: List[Dict[str, Any]] = []
        for _ in range(n_tensors):
            name = _read_gguf_str(fp)
            ndim = struct.unpack("<I", _read_exact(fp, 4))[0]
            if ndim > _MAX_GGUF_NDIM:
                raise ValueError(f"Unreasonable GGUF tensor ndim={ndim} for {name!r} in {path!r}")
            dims = list(struct.unpack(f"<{ndim}Q", _read_exact(fp, ndim * 8))) if ndim > 0 else []
            ttype, offset = struct.unpack("<IQ", _read_exact(fp, 12))
            tensor_infos.append({
                "name": name,
                "ndim": ndim,
                "dims": dims,
                "ttype": ttype,
                "offset": offset,
            })

        data_base = _align_up(fp.tell(), alignment)

        pairs_raw: Dict[str, Dict[str, Any]] = {}
        non_lora_tensors: List[str] = []

        for ti in tensor_infos:
            name = ti["name"]
            if name.endswith(".lora_a"):
                base = name[:-7]
                role = "a"
            elif name.endswith(".lora_b"):
                base = name[:-7]
                role = "b"
            else:
                non_lora_tensors.append(name)
                continue

            dims = ti["dims"]
            if len(dims) not in (2, 3):
                raise ValueError(f"Unsupported tensor ndim={len(dims)} for {name!r} in {path!r}")
            if any(d <= 0 for d in dims):
                raise ValueError(f"Non-positive tensor dimension {dims} for {name!r} in {path!r}")

            n_elems = 1
            for d in dims:
                n_elems *= d
            byte_size = ggml_tensor_byte_size(ti["ttype"], n_elems)
            tensor_start = data_base + ti["offset"]
            if tensor_start < data_base or tensor_start + byte_size > file_size:
                raise ValueError(
                    f"Tensor {name!r} payload [{tensor_start}, {tensor_start + byte_size}) "
                    f"exceeds file size {file_size} in {path!r}"
                )
            fp.seek(tensor_start)
            raw = _read_exact(fp, byte_size)
            data_f32 = decode_ggml_tensor_f32(raw, ti["ttype"], n_elems)

            slot = pairs_raw.setdefault(base, {"base": base, "a": None, "b": None})
            slot[role] = {
                "name": name,
                "dims": dims,
                "ttype": ti["ttype"],
                "data": data_f32,
            }

    pairs: Dict[str, Dict[str, Any]] = {}
    for base, entry in pairs_raw.items():
        ta = entry["a"]
        tb = entry["b"]
        if ta is None or tb is None:
            raise ValueError(
                f"Incomplete LoRA pair for {base!r} in {path!r} "
                f"(missing {'lora_a' if ta is None else 'lora_b'})"
            )
        dims_a = ta["dims"]
        dims_b = tb["dims"]
        if len(dims_a) != len(dims_b):
            raise ValueError(f"Dimension count mismatch for {base!r}: A={dims_a}, B={dims_b}")
        k_in, r_a = int(dims_a[0]), int(dims_a[1])
        r_b, n_out = int(dims_b[0]), int(dims_b[1])
        if r_a != r_b or r_a <= 0:
            raise ValueError(f"Rank mismatch or invalid rank for {base!r}: A={r_a}, B={r_b}")
        n_exp = 0
        if len(dims_a) == 3:
            if dims_a[2] != dims_b[2] or dims_a[2] <= 0:
                raise ValueError(f"3D expert count mismatch for {base!r}: A={dims_a[2]}, B={dims_b[2]}")
            n_exp = int(dims_a[2])

        resolved_alpha = _resolve_pair_alpha(alpha_default, alpha_overrides, base)
        pairs[base] = {
            "base": base,
            "k_in": k_in,
            "n_out": n_out,
            "rank": r_a,
            "n_exp": n_exp,
            "alpha": resolved_alpha,
            "a": ta["data"],
            "b": tb["data"],
            "a_ttype": ta["ttype"],
            "b_ttype": tb["ttype"],
        }

    return {
        "path": path,
        "version": version,
        "alignment": alignment,
        "metadata": metadata,
        "alpha_default": alpha_default,
        "alpha_overrides": alpha_overrides,
        "pairs": pairs,
        "non_lora_tensors": non_lora_tensors,
    }


def _atomic_replace(src, dst, *, patience: float = 5.0) -> None:
    """Retry-safe os.replace for Windows 11 where concurrent readers can raise PermissionError."""
    deadline = time.monotonic() + patience
    step = 0.02
    while True:
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if os.name != "nt" or time.monotonic() >= deadline:
                raise
            time.sleep(step)
            step = min(step * 1.5, 0.25)


class _TensorStream(NamedTuple):
    nbytes: int
    chunks: Iterator[bytes]


def write_gguf_v3(
    output_path: str,
    kv_entries: Sequence[Tuple[str, int, Any]],
    tensors: Sequence[Tuple[str, Sequence[int], int, Union[bytes, _TensorStream]]],
    *,
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
) -> int:
    """Write a GGUF v3 file with 32-byte aligned tensor payloads.

    Each item in ``tensors`` is ``(name, dims, ggml_type, payload)``.
    A payload is bytes or a sized, single-use stream of encoded chunks.
    Returns total bytes written.
    """
    if alignment <= 0 or alignment > _MAX_GGUF_ALIGNMENT or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"Alignment must be a power of 2 in [1, {_MAX_GGUF_ALIGNMENT}] (got {alignment})")

    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", GGUF_VERSION_3, len(tensors), len(kv_entries))

    for key, vtype, val in kv_entries:
        header += _pack_gguf_kv(key, vtype, val)

    rel_offset = 0
    tensor_ranges: List[Tuple[int, int]] = []
    for name, dims, ttype, payload in tensors:
        size = payload.nbytes if isinstance(payload, _TensorStream) else len(payload)
        tensor_ranges.append((rel_offset, size))
        header += _pack_gguf_str(name)
        header += struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", int(d))
        header += struct.pack("<IQ", int(ttype), rel_offset)
        rel_offset = _align_up(rel_offset + size, alignment)

    data_base = _align_up(len(header), alignment)
    pad_header = data_base - len(header)
    if pad_header > 0:
        header += b"\x00" * pad_header

    out_path = Path(output_path)
    if out_path.parent and not out_path.parent.exists():
        out_path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=str(out_path.parent))
    tmp_path = Path(tmp_name)
    fd_owned = True
    total_written = 0
    try:
        with os.fdopen(fd, "wb") as fp:
            fd_owned = False
            fp.write(header)
            total_written += len(header)
            for (offset, size), (name, _, _, payload) in zip(tensor_ranges, tensors):
                expected_pos = data_base + offset
                if total_written < expected_pos:
                    pad = b"\x00" * (expected_pos - total_written)
                    fp.write(pad)
                    total_written += len(pad)
                chunks = payload.chunks if isinstance(payload, _TensorStream) else (payload,)
                for chunk in chunks:
                    total_written += fp.write(chunk)
                    del chunk  # release before requesting the next encoded block
                if total_written != expected_pos + size:
                    raise ValueError(f"Encoded byte count mismatch for tensor {name!r}")
            fp.flush()
            os.fsync(fp.fileno())
        _atomic_replace(tmp_path, out_path)
    except BaseException:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    return total_written


# ---------------------------------------------------------------------------
# Subcommand: merge
# ---------------------------------------------------------------------------

def parse_lora_spec(raw: str) -> Tuple[str, float]:
    """Parse ``<path>`` or ``<path>@<weight>`` CLI argument."""
    text = raw.strip()
    if not text:
        raise ValueError("Empty LoRA specification")
    path = text
    weight = 1.0
    if "@" in text:
        cand_path, cand_weight = text.rsplit("@", 1)
        if cand_path.strip():
            try:
                parsed = float(cand_weight.strip())
                path = cand_path.strip()
                weight = parsed
            except ValueError:
                pass
    if not math.isfinite(weight):
        raise ValueError(f"LoRA weight must be finite for {path!r}: {weight!r}")
    return path, weight


def _split_fused_qkv_gate_pair(pair: Dict[str, Any], layer_idx: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Split a fused ``blk.<L>.attn_qkv_gate.weight`` pair into ``attn_qkv`` + ``attn_gate``."""
    if pair["n_exp"] != 0:
        raise ValueError(f"Cannot split 3D attn_qkv_gate at layer {layer_idx}")
    if pair["n_out"] != QWEN4_GDN_QKV_GATE_ROWS:
        raise ValueError(
            f"blk.{layer_idx}.attn_qkv_gate.weight has n_out={pair['n_out']}, "
            f"expected {QWEN4_GDN_QKV_GATE_ROWS}"
        )
    rank = pair["rank"]
    qkv_elems = QWEN4_GDN_QKV_ROWS * rank
    b_data = pair["b"]
    qkv_pair = {
        "base": f"blk.{layer_idx}.attn_qkv.weight",
        "k_in": pair["k_in"],
        "n_out": QWEN4_GDN_QKV_ROWS,
        "rank": rank,
        "n_exp": 0,
        "alpha": pair["alpha"],
        "a": array("f", pair["a"]),
        "b": array("f", b_data[:qkv_elems]),
    }
    z_pair = {
        "base": f"blk.{layer_idx}.attn_gate.weight",
        "k_in": pair["k_in"],
        "n_out": QWEN4_GDN_Z_ROWS,
        "rank": rank,
        "n_exp": 0,
        "alpha": pair["alpha"],
        "a": array("f", pair["a"]),
        "b": array("f", b_data[qkv_elems:qkv_elems + QWEN4_GDN_Z_ROWS * rank]),
    }
    return qkv_pair, z_pair


def _reconcile_fused_qkv_gate(adapters: List[Dict[str, Any]]) -> List[int]:
    """If one adapter has fused ``attn_qkv_gate`` and another has separate ``attn_qkv``/``attn_gate``
    at the same layer, split the fused one so both merge cleanly without conflict."""
    fused_layers: set[int] = set()
    separate_layers: set[int] = set()
    for ad in adapters:
        for base in ad["pairs"]:
            layer_idx, suffix, _ = _canonical_target_for_base(base)
            if layer_idx < 0:
                continue
            if suffix == "attn_qkv_gate.weight":
                fused_layers.add(layer_idx)
            elif suffix in ("attn_qkv.weight", "attn_gate.weight"):
                separate_layers.add(layer_idx)

    conflict_layers = sorted(fused_layers & separate_layers)
    for il in conflict_layers:
        fused_key = f"blk.{il}.attn_qkv_gate.weight"
        for ad in adapters:
            if fused_key in ad["pairs"]:
                fused_pair = ad["pairs"].pop(fused_key)
                qkv_pair, z_pair = _split_fused_qkv_gate_pair(fused_pair, il)
                ad["pairs"][qkv_pair["base"]] = qkv_pair
                ad["pairs"][z_pair["base"]] = z_pair
    return conflict_layers


def _extract_expert_slice(
    pair: Dict[str, Any],
    expert_idx: int,
) -> Tuple[Sequence[float], Sequence[float]]:
    """Return ``(a_slice, b_slice)`` for a 2D pair (``expert_idx=0``) or expert ``e`` of a 3D pair."""
    if pair["n_exp"] == 0:
        return pair["a"], pair["b"]
    r = pair["rank"]
    k_in = pair["k_in"]
    n_out = pair["n_out"]
    a_stride = r * k_in
    b_stride = n_out * r
    return (
        pair["a"][expert_idx * a_stride:(expert_idx + 1) * a_stride],
        pair["b"][expert_idx * b_stride:(expert_idx + 1) * b_stride],
    )


def _concat_slice_factors(
    slices: Sequence[Tuple[Sequence[float], Sequence[float], int, float]],
    n_out: int,
    k_in: int,
) -> Tuple[array, array, int]:
    """Block-concatenate ``(a_i, b_i, r_i, scale_i)`` for a single 2D or expert slice."""
    r_sum = sum(r_i for _a, _b, r_i, _s in slices)
    a_cat = array("f")
    for a_i, _b, _r, _s in slices:
        a_cat.extend(a_i)
    b_cat = array("f")
    for o in range(n_out):
        for _a, b_i, r_i, s_i in slices:
            start = o * r_i
            row = b_i[start:start + r_i]
            if s_i == 1.0:
                b_cat.extend(row)
            elif s_i == 0.0:
                b_cat.extend([0.0] * r_i)
            else:
                b_cat.extend(v * s_i for v in row)
    return a_cat, b_cat, r_sum


def _scale_f32_array(arr: array, scale: float, force_pure_python: bool = False) -> array:
    """Scale a float32 ``array('f')`` by ``scale`` (NumPy-accelerated when available)."""
    if scale == 1.0 or len(arr) == 0:
        return arr
    if _use_numpy(force_pure_python):
        scaled = (np.frombuffer(arr, dtype=np.float32) * np.float32(scale)).astype(np.float32, copy=False)
        out = array("f")
        out.frombytes(scaled.tobytes())
        return out
    return array("f", (v * scale for v in arr))


def _build_slice_inputs(
    extracted: Sequence[Tuple[array, array]],
    contributors: Sequence[Tuple[Dict[str, Any], float, str]],
    eff_scales: Sequence[float],
    method: str,
    n_out: int,
    k_in: int,
    *,
    force_pure_python: bool = False,
) -> List[Tuple[array, array, int, float]]:
    """Build per-contributor ``(a, b, rank, scale)`` tuples for additive or Gram-Schmidt orthogonal merge."""
    m = len(contributors)
    if method == "additive":
        return [
            (extracted[i][0], extracted[i][1], contributors[i][0]["rank"], eff_scales[i])
            for i in range(m)
        ]
    gram = [[0.0] * m for _ in range(m)]
    for i in range(m):
        ai, bi = extracted[i]
        ri = contributors[i][0]["rank"]
        si = eff_scales[i]
        for j in range(i, m):
            aj, bj = extracted[j]
            rj = contributors[j][0]["rank"]
            sj = eff_scales[j]
            val = _pair_slice_inner_product(
                ai, bi, ri, si, aj, bj, rj, sj, n_out, k_in,
                force_pure_python=force_pure_python,
            )
            gram[i][j] = val
            gram[j][i] = val
    _proj, final_weights, _ratios = _gram_schmidt_from_gram(gram)
    return [
        (extracted[i][0], extracted[i][1], contributors[i][0]["rank"], eff_scales[i] * final_weights[i])
        for i in range(m)
    ]


def _apply_svd_norm_and_boost(
    per_slice_svd: List[Tuple[Any, List[float], Any]],
    contributors: Sequence[Tuple[Dict[str, Any], float, str]],
    eff_scales: Sequence[float],
    n_out: int,
    k_in: int,
    n_slices: int,
    *,
    sparse_layer_boost: float,
    norm_cap_ratio: Optional[float],
    force_pure_python: bool = False,
) -> Tuple[List[Tuple[Any, List[float], Any]], bool, bool, float]:
    """Apply sparse-layer boost or norm-cap clamping to per-slice SVD singular values."""
    m = len(contributors)
    sparse_boosted = False
    norm_clamped = False
    if m == 1 and sparse_layer_boost != 1.0:
        per_slice_svd = [
            (u, [s * sparse_layer_boost for s in s_vals], vt)
            for (u, s_vals, vt) in per_slice_svd
        ]
        sparse_boosted = True
    elif m >= 2 and norm_cap_ratio is not None and norm_cap_ratio > 0.0:
        max_single = _compute_max_single_contributor_norm(
            contributors, eff_scales, n_out, k_in, n_slices,
            force_pure_python=force_pure_python,
        )
        merged_norm = math.sqrt(
            sum(s * s for (_u, s_vals, _vt) in per_slice_svd for s in s_vals)
        )
        if max_single > 0.0 and merged_norm > norm_cap_ratio * max_single:
            clamp_scale = (norm_cap_ratio * max_single) / merged_norm
            per_slice_svd = [
                (u, [s * clamp_scale for s in s_vals], vt)
                for (u, s_vals, vt) in per_slice_svd
            ]
            norm_clamped = True
    tensor_frob = math.sqrt(
        sum(s * s for (_u, s_vals, _vt) in per_slice_svd for s in s_vals)
    )
    return per_slice_svd, norm_clamped, sparse_boosted, tensor_frob


def _assemble_svd_factors(
    per_slice_svd: Sequence[Tuple[Any, List[float], Any]],
    n_out: int,
    k_in: int,
    r_out: int,
    *,
    force_pure_python: bool = False,
) -> Tuple[array, array, float, float]:
    """Assemble flat A/B float32 arrays and spectral energies from per-slice SVD."""
    total_energy = 0.0
    kept_energy = 0.0
    a_merged = array("f")
    b_merged = array("f")
    for u, s_vals, vt in per_slice_svd:
        total_energy += sum(s * s for s in s_vals)
        kept_energy += sum(s * s for s in s_vals[:r_out])
        a_e, b_e = _factors_from_svd(
            u, s_vals, vt, n_out, k_in, r_out, force_pure_python=force_pure_python
        )
        a_merged.extend(a_e)
        b_merged.extend(b_e)
    return a_merged, b_merged, total_energy, kept_energy


def _collect_pair_contributors(
    adapters: Sequence[Dict[str, Any]],
    base: str,
) -> Tuple[List[Tuple[Dict[str, Any], float, str]], int, int, int]:
    """Collect all adapter pairs for ``base`` and validate identical shapes."""
    contributors = [
        (ad["pairs"][base], ad["weight"], ad["path"])
        for ad in adapters
        if base in ad["pairs"]
    ]
    ref = contributors[0][0]
    k_in, n_out, n_exp = ref["k_in"], ref["n_out"], ref["n_exp"]
    for pair, _w, src_path in contributors[1:]:
        if (pair["k_in"], pair["n_out"], pair["n_exp"]) != (k_in, n_out, n_exp):
            raise ValueError(
                f"Shape mismatch for {base!r} in {src_path!r}: "
                f"got ({pair['k_in']}, {pair['n_out']}, {pair['n_exp']}), "
                f"expected ({k_in}, {n_out}, {n_exp})"
            )
    return contributors, k_in, n_out, n_exp


def _compute_pair_svd_slices(
    base: str,
    contributors: Sequence[Tuple[Dict[str, Any], float, str]],
    eff_scales: Sequence[float],
    *,
    method: str,
    ties_density: float,
    dare_drop_rate: float,
    seed: int,
    force_pure_python: bool = False,
) -> List[Tuple[Any, List[float], Any]]:
    """Compute per-slice thin SVD ``(U, S_list, Vt)`` for a composed 2D or 3D LoRA tensor pair."""
    ref = contributors[0][0]
    k_in = ref["k_in"]
    n_out = ref["n_out"]
    n_exp = ref["n_exp"]
    n_slices = n_exp if n_exp > 0 else 1
    m = len(contributors)
    per_slice_svd: List[Tuple[Any, List[float], Any]] = []

    for e in range(n_slices):
        extracted = [_extract_expert_slice(pair, e) for pair, _w, _p in contributors]
        if method in ("additive", "orthogonal"):
            slice_inputs = _build_slice_inputs(
                extracted, contributors, eff_scales, method, n_out, k_in,
                force_pure_python=force_pure_python,
            )
            a_cat, b_cat, r_cat = _concat_slice_factors(slice_inputs, n_out, k_in)
            u, s_vals, vt = _svd_decompose_low_rank_slice(
                b_cat, a_cat, n_out, r_cat, k_in, force_pure_python=force_pure_python
            )
        elif method == "knots":
            slice_inputs = [
                (extracted[i][0], extracted[i][1], contributors[i][0]["rank"], eff_scales[i])
                for i in range(m)
            ]
            u, s_vals, vt = _knots_svd_slice(
                slice_inputs, n_out, k_in, ties_density, force_pure_python=force_pure_python
            )
        elif method in ("ties", "dare"):
            deltas: List[Any] = []
            for i in range(m):
                ai, bi = extracted[i]
                ri = contributors[i][0]["rank"]
                si = eff_scales[i]
                if _use_numpy(force_pure_python):
                    b_np = np.asarray(bi, dtype=np.float64).reshape(n_out, ri)
                    a_np = np.asarray(ai, dtype=np.float64).reshape(ri, k_in)
                    deltas.append((b_np @ a_np) * si)
                else:
                    deltas.append(_matmul_f64_pure(bi, ai, n_out, ri, k_in, scale=si))
            if method == "ties":
                dw_merged = _ties_merge_deltas(
                    deltas, n_out, k_in, ties_density, force_pure_python=force_pure_python
                )
            else:
                dw_merged = _dare_merge_deltas(
                    deltas, n_out, k_in, dare_drop_rate, seed, base, e,
                    force_pure_python=force_pure_python,
                )
            u, s_vals, vt = _svd_decompose_slice(
                dw_merged, n_out, k_in, force_pure_python=force_pure_python
            )
        else:
            raise ValueError(f"Unsupported merge method {method!r}")

        per_slice_svd.append((u, s_vals, vt))

    return per_slice_svd


def _compute_max_single_contributor_norm(
    contributors: Sequence[Tuple[Dict[str, Any], float, str]],
    eff_scales: Sequence[float],
    n_out: int,
    k_in: int,
    n_slices: int,
    *,
    force_pure_python: bool = False,
) -> float:
    """Compute ``max_i ||Delta W_i||_F`` across all contributors for a tensor pair."""
    max_norm = 0.0
    for (pair, _w, _p), scale_i in zip(contributors, eff_scales):
        norm_sq = 0.0
        r_i = pair["rank"]
        for e in range(n_slices):
            ai, bi = _extract_expert_slice(pair, e)
            norm_sq += _pair_slice_inner_product(
                ai, bi, r_i, scale_i, ai, bi, r_i, scale_i, n_out, k_in,
                force_pure_python=force_pure_python,
            )
        n_i = math.sqrt(max(0.0, norm_sq))
        if n_i > max_norm:
            max_norm = n_i
    return max_norm


def _compute_merged_factors_norm(
    a_merged: Sequence[float],
    b_merged: Sequence[float],
    n_out: int,
    rank: int,
    k_in: int,
    n_slices: int,
    *,
    force_pure_python: bool = False,
) -> float:
    """Compute ``||B_merged @ A_merged||_F`` across all slices without dense materialization."""
    norm_sq = 0.0
    a_stride = rank * k_in
    b_stride = n_out * rank
    for e in range(n_slices):
        a_e = a_merged[e * a_stride:(e + 1) * a_stride]
        b_e = b_merged[e * b_stride:(e + 1) * b_stride]
        norm_sq += _pair_slice_inner_product(
            a_e, b_e, rank, 1.0, a_e, b_e, rank, 1.0, n_out, k_in,
            force_pure_python=force_pure_python,
        )
    return math.sqrt(max(0.0, norm_sq))


def _compose_pair_tensors(
    base: str,
    contributors: Sequence[Tuple[Dict[str, Any], float, str]],
    *,
    method: str,
    ties_density: float,
    dare_drop_rate: float,
    seed: int,
    svd_rank: Optional[int],
    svd_energy: Optional[float],
    norm_cap_ratio: Optional[float] = None,
    sparse_layer_boost: float = 1.0,
    prune_threshold: float = 1e-4,
    force_pure_python: bool = False,
) -> Tuple[array, array, int, List[int], List[int], Dict[str, Any]]:
    """Compose all contributing adapters for a single 2D or 3D LoRA tensor pair.

    Returns ``(a_merged, b_merged, r_merged, dims_a, dims_b, stats)``.
    """
    ref = contributors[0][0]
    k_in = ref["k_in"]
    n_out = ref["n_out"]
    n_exp = ref["n_exp"]
    n_slices = n_exp if n_exp > 0 else 1

    eff_scales = [
        compute_effective_scale(pair["alpha"], pair["rank"], weight)
        for pair, weight, _p in contributors
    ]
    r_sum = sum(pair["rank"] for pair, _w, _p in contributors)
    wants_svd = (svd_rank is not None) or (svd_energy is not None)
    norm_clamped = False
    sparse_boosted = False

    # Fast exact concatenation path for additive/orthogonal without SVD
    if method in ("additive", "orthogonal") and not wants_svd:
        a_merged = array("f")
        b_merged = array("f")
        m = len(contributors)
        for e in range(n_slices):
            extracted = [_extract_expert_slice(pair, e) for pair, _w, _p in contributors]
            slice_inputs = _build_slice_inputs(
                extracted, contributors, eff_scales, method, n_out, k_in,
                force_pure_python=force_pure_python,
            )
            a_e, b_e, _ = _concat_slice_factors(slice_inputs, n_out, k_in)
            a_merged.extend(a_e)
            b_merged.extend(b_e)

        if m == 1 and sparse_layer_boost != 1.0:
            b_merged = _scale_f32_array(b_merged, sparse_layer_boost, force_pure_python)
            sparse_boosted = True
        elif m >= 2 and norm_cap_ratio is not None and norm_cap_ratio > 0.0:
            max_single = _compute_max_single_contributor_norm(
                contributors, eff_scales, n_out, k_in, n_slices,
                force_pure_python=force_pure_python,
            )
            merged_norm = _compute_merged_factors_norm(
                a_merged, b_merged, n_out, r_sum, k_in, n_slices,
                force_pure_python=force_pure_python,
            )
            if max_single > 0.0 and merged_norm > norm_cap_ratio * max_single:
                clamp_scale = (norm_cap_ratio * max_single) / merged_norm
                b_merged = _scale_f32_array(b_merged, clamp_scale, force_pure_python)
                norm_clamped = True

        dims_a = [k_in, r_sum] if n_exp == 0 else [k_in, r_sum, n_exp]
        dims_b = [r_sum, n_out] if n_exp == 0 else [r_sum, n_out, n_exp]
        stats = {
            "norm_clamped": norm_clamped,
            "sparse_boosted": sparse_boosted,
            "total_energy": 0.0,
            "kept_energy": 0.0,
            "pruned_tensor": False,
            "pruned_ranks": 0,
        }
        return a_merged, b_merged, r_sum, dims_a, dims_b, stats

    # SVD-backed paths: additive+SVD, orthogonal+SVD, ties, dare, knots
    per_slice_svd = _compute_pair_svd_slices(
        base,
        contributors,
        eff_scales,
        method=method,
        ties_density=ties_density,
        dare_drop_rate=dare_drop_rate,
        seed=seed,
        force_pure_python=force_pure_python,
    )

    per_slice_svd, norm_clamped, sparse_boosted, tensor_frob = _apply_svd_norm_and_boost(
        per_slice_svd, contributors, eff_scales, n_out, k_in, n_slices,
        sparse_layer_boost=sparse_layer_boost,
        norm_cap_ratio=norm_cap_ratio,
        force_pure_python=force_pure_python,
    )
    if prune_threshold > 0.0 and tensor_frob < prune_threshold * 1e-2:
        dims_a = [k_in, 0] if n_exp == 0 else [k_in, 0, n_exp]
        dims_b = [0, n_out] if n_exp == 0 else [0, n_out, n_exp]
        stats = {
            "norm_clamped": norm_clamped,
            "sparse_boosted": sparse_boosted,
            "total_energy": tensor_frob * tensor_frob,
            "kept_energy": 0.0,
            "pruned_tensor": True,
            "pruned_ranks": 0,
        }
        return array("f"), array("f"), 0, dims_a, dims_b, stats

    default_rank = min(r_sum, min(n_out, k_in))
    per_slice_ranks = [
        _select_svd_rank(s_vals, svd_rank, svd_energy, default_rank)
        for (_u, s_vals, _vt) in per_slice_svd
    ]

    # All experts in a 3D MoE tensor share a single rectangular rank dimension
    r_out = max(per_slice_ranks)
    if svd_rank is not None:
        r_out = min(r_out, svd_rank)
    r_out = max(1, min(r_out, min(n_out, k_in)))

    r_out, pruned_ranks_count = _prune_live_svd_rank(per_slice_svd, r_out, prune_threshold)

    a_merged, b_merged, total_energy, kept_energy = _assemble_svd_factors(
        per_slice_svd, n_out, k_in, r_out, force_pure_python=force_pure_python
    )

    dims_a = [k_in, r_out] if n_exp == 0 else [k_in, r_out, n_exp]
    dims_b = [r_out, n_out] if n_exp == 0 else [r_out, n_out, n_exp]
    stats = {
        "norm_clamped": norm_clamped,
        "sparse_boosted": sparse_boosted,
        "total_energy": total_energy,
        "kept_energy": kept_energy,
        "pruned_tensor": False,
        "pruned_ranks": pruned_ranks_count,
    }
    return a_merged, b_merged, r_out, dims_a, dims_b, stats


def merge_gguf_loras(
    specs: Sequence[str],
    output_path: str,
    *,
    architecture: Optional[str] = None,
    method: str = "additive",
    ties_density: float = 0.5,
    dare_drop_rate: float = 0.2,
    seed: int = 42,
    svd_rank: Optional[int] = None,
    svd_energy: Optional[float] = None,
    norm_cap_ratio: Optional[float] = None,
    sparse_layer_boost: float = 1.0,
    q8_equalize: bool = True,
    q8_refine_iters: int = 2,
    prune_threshold: float = 1e-4,
    rank_budget_mib: Optional[float] = None,
    out_dtype: str = "f16",
    force_pure_python: bool = False,
) -> Dict[str, Any]:
    """Algebraically compose 2+ GGUF LoRA adapters into a single FP16 or Q8_0 GGUF v3 LoRA."""
    if len(specs) < 2:
        raise ValueError(f"merge requires at least 2 input LoRA adapters (got {len(specs)})")
    if method not in VALID_MERGE_METHODS:
        raise ValueError(f"Unsupported merge method {method!r} (expected one of {VALID_MERGE_METHODS})")
    if out_dtype not in VALID_OUT_DTYPES:
        raise ValueError(f"Unsupported out_dtype {out_dtype!r} (expected one of {VALID_OUT_DTYPES})")
    if not math.isfinite(ties_density) or ties_density <= 0.0 or ties_density > 1.0:
        raise ValueError(f"--ties-density must be in (0.0, 1.0] (got {ties_density!r})")
    if not math.isfinite(dare_drop_rate) or dare_drop_rate < 0.0 or dare_drop_rate >= 1.0:
        raise ValueError(f"--dare-drop-rate must be in [0.0, 1.0) (got {dare_drop_rate!r})")
    if svd_rank is not None and svd_rank <= 0:
        raise ValueError(f"--svd-rank must be >= 1 (got {svd_rank!r})")
    if svd_energy is not None and (not math.isfinite(svd_energy) or svd_energy <= 0.0 or svd_energy > 1.0):
        raise ValueError(f"--svd-energy must be in (0.0, 1.0] (got {svd_energy!r})")
    if norm_cap_ratio is not None and (not math.isfinite(norm_cap_ratio) or norm_cap_ratio <= 0.0):
        raise ValueError(f"--norm-cap-ratio must be > 0 (got {norm_cap_ratio!r})")
    if not math.isfinite(sparse_layer_boost) or sparse_layer_boost <= 0.0:
        raise ValueError(f"--sparse-layer-boost must be > 0 (got {sparse_layer_boost!r})")
    if rank_budget_mib is not None and (not math.isfinite(rank_budget_mib) or rank_budget_mib <= 0.0):
        raise ValueError(f"--rank-budget-mib must be > 0 (got {rank_budget_mib!r})")
    if q8_refine_iters < 0:
        raise ValueError(f"--q8-refine-iters must be >= 0 (got {q8_refine_iters!r})")
    if not math.isfinite(prune_threshold) or prune_threshold < 0.0:
        raise ValueError(f"--prune-threshold must be >= 0 (got {prune_threshold!r})")

    parsed_specs = [parse_lora_spec(s) for s in specs]
    adapters: List[Dict[str, Any]] = []
    for path, weight in parsed_specs:
        loaded = read_gguf_lora(path)
        loaded["weight"] = weight
        adapters.append(loaded)

    split_conflict_layers = _reconcile_fused_qkv_gate(adapters)

    # Determine output architecture metadata
    out_arch = architecture
    if not out_arch:
        for ad in adapters:
            arch = ad["metadata"].get("general.architecture")
            if isinstance(arch, str) and arch.strip():
                out_arch = arch.strip()
                break
    if not out_arch:
        out_arch = "qwen4moe"

    all_bases = sorted({base for ad in adapters for base in ad["pairs"]})
    if not all_bases:
        raise ValueError("No LoRA tensor pairs found across input adapters")

    merged_tensors: List[Tuple[str, List[int], int, bytes]] = []
    merged_ranks: Dict[str, int] = {}
    pair_summaries: Dict[str, Dict[str, Any]] = {}
    f16_fallback_tensors: List[str] = []
    total_payload_bytes = 0
    equivalent_f16_bytes = 0
    norm_clamped_tensors = 0
    sparse_boosted_tensors = 0
    total_spectral_energy = 0.0
    kept_spectral_energy = 0.0
    pruned_ranks = 0
    pruned_tensors = 0
    sum_signal_sq = 0.0
    sum_error_sq = 0.0
    q8_refined_tensors = 0
    do_q8_equalize = bool(out_dtype == "q8_0" and q8_equalize)
    effective_q8_refine_iters = int(q8_refine_iters) if out_dtype == "q8_0" else 0

    def _finalize_pair(
        base: str,
        k_in: int,
        n_out: int,
        n_exp: int,
        source_count: int,
        a_merged: array,
        b_merged: array,
        r_merged: int,
        dims_a: List[int],
        dims_b: List[int],
    ) -> None:
        nonlocal total_payload_bytes, equivalent_f16_bytes
        nonlocal sum_signal_sq, sum_error_sq, q8_refined_tensors
        if do_q8_equalize:
            a_merged, b_merged = _equalize_q8_factors(
                a_merged, b_merged, n_out, r_merged, k_in, n_exp,
                force_pure_python=force_pure_python,
            )
        if out_dtype == "q8_0":
            (
                a_ttype, a_bytes, a_fb,
                b_ttype, b_bytes, b_fb,
                pair_sig_sq, pair_err_sq, pair_refined,
            ) = _als_refine_q8_pair(
                a_merged, b_merged, n_out, r_merged, k_in, n_exp,
                refine_iters=effective_q8_refine_iters,
                force_pure_python=force_pure_python,
            )
            if a_ttype == GGML_TYPE_Q8_0 or b_ttype == GGML_TYPE_Q8_0:
                sum_signal_sq += pair_sig_sq
                sum_error_sq += pair_err_sq
            if pair_refined:
                q8_refined_tensors += 1
        else:
            a_ttype, a_bytes, a_fb = _encode_output_tensor(
                a_merged, out_dtype, force_pure_python=force_pure_python
            )
            b_ttype, b_bytes, b_fb = _encode_output_tensor(
                b_merged, out_dtype, force_pure_python=force_pure_python
            )
        if a_fb:
            f16_fallback_tensors.append(f"{base}.lora_a")
        if b_fb:
            f16_fallback_tensors.append(f"{base}.lora_b")

        total_payload_bytes += len(a_bytes) + len(b_bytes)
        equivalent_f16_bytes += (len(a_merged) + len(b_merged)) * 2

        merged_tensors.append((f"{base}.lora_a", dims_a, a_ttype, a_bytes))
        merged_tensors.append((f"{base}.lora_b", dims_b, b_ttype, b_bytes))
        merged_ranks[base] = r_merged
        pair_summaries[base] = {
            "k_in": k_in,
            "n_out": n_out,
            "n_exp": n_exp,
            "rank": r_merged,
            "source_count": source_count,
            "effective_alpha": float(r_merged),
            "a_dtype": GGML_TYPE_NAMES[a_ttype],
            "b_dtype": GGML_TYPE_NAMES[b_ttype],
        }

    if rank_budget_mib is not None:
        # Two-pass adaptive global rank allocation across all tensors
        pending_entries: List[Dict[str, Any]] = []
        for base in all_bases:
            contributors, k_in, n_out, n_exp = _collect_pair_contributors(adapters, base)
            n_slices = n_exp if n_exp > 0 else 1

            eff_scales = [
                compute_effective_scale(pair["alpha"], pair["rank"], weight)
                for pair, weight, _p in contributors
            ]
            per_slice_svd = _compute_pair_svd_slices(
                base,
                contributors,
                eff_scales,
                method=method,
                ties_density=ties_density,
                dare_drop_rate=dare_drop_rate,
                seed=seed,
                force_pure_python=force_pure_python,
            )

            m = len(contributors)
            per_slice_svd, was_clamped, was_boosted, tensor_frob = _apply_svd_norm_and_boost(
                per_slice_svd, contributors, eff_scales, n_out, k_in, n_slices,
                sparse_layer_boost=sparse_layer_boost,
                norm_cap_ratio=norm_cap_ratio,
                force_pure_python=force_pure_python,
            )
            if was_boosted:
                sparse_boosted_tensors += 1
            if was_clamped:
                norm_clamped_tensors += 1
            if prune_threshold > 0.0 and tensor_frob < prune_threshold * 1e-2:
                pruned_tensors += 1
                continue

            avail_r = min(len(s_vals) for (_u, s_vals, _vt) in per_slice_svd)
            r_max = min(avail_r, min(n_out, k_in))
            if svd_rank is not None:
                r_max = min(r_max, svd_rank)
            if svd_energy is not None:
                r_e_max = max(
                    _select_svd_rank(s_vals, None, svd_energy, r_max)
                    for (_u, s_vals, _vt) in per_slice_svd
                )
                r_max = min(r_max, r_e_max)
            r_max = max(1, r_max)
            r_max, p_ranks = _prune_live_svd_rank(per_slice_svd, r_max, prune_threshold)
            pruned_ranks += p_ranks

            pending_entries.append({
                "base": base,
                "k_in": k_in,
                "n_out": n_out,
                "n_exp": n_exp,
                "source_count": m,
                "per_slice_svd": per_slice_svd,
                "r_max": r_max,
            })

        allocated_ranks = _allocate_rank_budget(pending_entries, rank_budget_mib, out_dtype)

        for entry in pending_entries:
            base = entry["base"]
            k_in = entry["k_in"]
            n_out = entry["n_out"]
            n_exp = entry["n_exp"]
            r_out = allocated_ranks[base]
            a_merged, b_merged, t_e, k_e = _assemble_svd_factors(
                entry["per_slice_svd"], n_out, k_in, r_out, force_pure_python=force_pure_python
            )
            total_spectral_energy += t_e
            kept_spectral_energy += k_e
            dims_a = [k_in, r_out] if n_exp == 0 else [k_in, r_out, n_exp]
            dims_b = [r_out, n_out] if n_exp == 0 else [r_out, n_out, n_exp]
            _finalize_pair(
                base, k_in, n_out, n_exp, entry["source_count"],
                a_merged, b_merged, r_out, dims_a, dims_b,
            )
    else:
        for base in all_bases:
            contributors, k_in, n_out, n_exp = _collect_pair_contributors(adapters, base)

            a_merged, b_merged, r_merged, dims_a, dims_b, stats = _compose_pair_tensors(
                base,
                contributors,
                method=method,
                ties_density=ties_density,
                dare_drop_rate=dare_drop_rate,
                seed=seed,
                svd_rank=svd_rank,
                svd_energy=svd_energy,
                norm_cap_ratio=norm_cap_ratio,
                sparse_layer_boost=sparse_layer_boost,
                prune_threshold=prune_threshold,
                force_pure_python=force_pure_python,
            )
            if stats["norm_clamped"]:
                norm_clamped_tensors += 1
            if stats["sparse_boosted"]:
                sparse_boosted_tensors += 1
            total_spectral_energy += stats["total_energy"]
            kept_spectral_energy += stats["kept_energy"]
            pruned_ranks += stats["pruned_ranks"]
            if stats["pruned_tensor"]:
                pruned_tensors += 1
                continue
            _finalize_pair(
                base, k_in, n_out, n_exp, len(contributors),
                a_merged, b_merged, r_merged, dims_a, dims_b,
            )

    unique_ranks = sorted(set(merged_ranks.values()))
    if len(unique_ranks) == 1:
        global_alpha = float(unique_ranks[0])
    elif unique_ranks:
        global_alpha = float(max(unique_ranks))
    else:
        global_alpha = 1.0

    kv_entries: List[Tuple[str, int, Any]] = [
        ("general.type", GGUF_TYPE_STRING, "adapter"),
        ("general.architecture", GGUF_TYPE_STRING, out_arch),
        ("general.alignment", GGUF_TYPE_UINT32, GGUF_DEFAULT_ALIGNMENT),
        ("adapter.type", GGUF_TYPE_STRING, "lora"),
        ("adapter.lora.alpha", GGUF_TYPE_FLOAT32, global_alpha),
    ]

    per_tensor_alpha_overrides: Dict[str, float] = {}
    for base in sorted(merged_ranks.keys()):
        r_m = float(merged_ranks[base])
        if r_m != global_alpha:
            key = f"{base}.alpha"
            kv_entries.append((key, GGUF_TYPE_FLOAT32, r_m))
            per_tensor_alpha_overrides[key] = r_m

    bytes_written = write_gguf_v3(output_path, kv_entries, merged_tensors, alignment=GGUF_DEFAULT_ALIGNMENT)
    vram_savings_pct = (
        round((1.0 - (total_payload_bytes / equivalent_f16_bytes)) * 100.0, 2)
        if equivalent_f16_bytes > 0
        else 0.0
    )
    spectral_energy_retained = (
        round(kept_spectral_energy / total_spectral_energy, 6)
        if total_spectral_energy > 0.0
        else 1.0
    )
    achieved_vram_mib = round(total_payload_bytes / (1024.0 * 1024.0), 6)

    if out_dtype == "q8_0" and sum_signal_sq > 0.0:
        q8_snr_db: Optional[float] = 10.0 * math.log10(sum_signal_sq / max(sum_error_sq, 1e-30))
        q8_rel_error: Optional[float] = math.sqrt(sum_error_sq / max(sum_signal_sq, 1e-30))
    else:
        q8_snr_db = None
        q8_rel_error = None

    return {
        "command": "merge",
        "method": method,
        "out_dtype": out_dtype,
        "ties_density": ties_density if method in ("ties", "knots") else None,
        "dare_drop_rate": dare_drop_rate if method == "dare" else None,
        "seed": seed if method == "dare" else None,
        "svd_rank": svd_rank,
        "svd_energy": svd_energy,
        "norm_cap_ratio": norm_cap_ratio,
        "sparse_layer_boost": sparse_layer_boost,
        "rank_budget_mib": rank_budget_mib,
        "prune_threshold": prune_threshold,
        "pruned_ranks": pruned_ranks,
        "pruned_tensors": pruned_tensors,
        "spectral_energy_retained": spectral_energy_retained,
        "norm_clamped_tensors": norm_clamped_tensors,
        "sparse_boosted_tensors": sparse_boosted_tensors,
        "q8_equalized": do_q8_equalize,
        "q8_refine_iters": effective_q8_refine_iters,
        "q8_refined_tensors": q8_refined_tensors,
        "q8_snr_db": q8_snr_db,
        "q8_rel_error": q8_rel_error,
        "achieved_vram_mib": achieved_vram_mib,
        "output_path": output_path,
        "bytes_written": bytes_written,
        "tensor_payload_bytes": total_payload_bytes,
        "equivalent_f16_payload_bytes": equivalent_f16_bytes,
        "estimated_vram_savings_pct": vram_savings_pct,
        "f16_fallback_tensors": f16_fallback_tensors,
        "architecture": out_arch,
        "alignment": GGUF_DEFAULT_ALIGNMENT,
        "adapter_lora_alpha": global_alpha,
        "per_tensor_alpha_overrides": per_tensor_alpha_overrides,
        "input_count": len(adapters),
        "inputs": [{"path": p, "weight": w} for p, w in parsed_specs],
        "pair_count": len(merged_ranks),
        "tensor_count": len(merged_tensors),
        "ranks": unique_ranks,
        "split_conflict_layers": split_conflict_layers,
        "pairs": pair_summaries,
    }


# ---------------------------------------------------------------------------
# Subcommand: synergy-matrix
# ---------------------------------------------------------------------------

def compute_synergy_matrix(
    specs: Sequence[str],
    *,
    force_pure_python: bool = False,
) -> Dict[str, Any]:
    """Compute pairwise cosine overlap, interference matrix, and recommended orthogonalized
    scales for a list of 2+ GGUF LoRA adapters."""
    if len(specs) < 2:
        raise ValueError(f"synergy-matrix requires at least 2 input LoRA adapters (got {len(specs)})")

    parsed_specs = [parse_lora_spec(s) for s in specs]
    adapters: List[Dict[str, Any]] = []
    for path, weight in parsed_specs:
        loaded = read_gguf_lora(path)
        loaded["weight"] = weight
        adapters.append(loaded)

    split_conflict_layers = _reconcile_fused_qkv_gate(adapters)
    all_bases = sorted({base for ad in adapters for base in ad["pairs"]})
    if not all_bases:
        raise ValueError("No LoRA tensor pairs found across input adapters")

    n = len(adapters)
    gram_global = [[0.0] * n for _ in range(n)]
    per_tensor_cosine: Dict[str, List[List[float]]] = {}

    for base in all_bases:
        present = [i for i in range(n) if base in adapters[i]["pairs"]]
        ref = adapters[present[0]]["pairs"][base]
        k_in = ref["k_in"]
        n_out = ref["n_out"]
        n_exp = ref["n_exp"]
        n_slices = n_exp if n_exp > 0 else 1

        for idx in present[1:]:
            p = adapters[idx]["pairs"][base]
            if (p["k_in"], p["n_out"], p["n_exp"]) != (k_in, n_out, n_exp):
                raise ValueError(
                    f"Shape mismatch for {base!r} in {adapters[idx]['path']!r}: "
                    f"got ({p['k_in']}, {p['n_out']}, {p['n_exp']}), "
                    f"expected ({k_in}, {n_out}, {n_exp})"
                )

        gram_base = [[0.0] * n for _ in range(n)]
        for ii, i in enumerate(present):
            pi = adapters[i]["pairs"][base]
            si = compute_effective_scale(pi["alpha"], pi["rank"], adapters[i]["weight"])
            for j in present[ii:]:
                pj = adapters[j]["pairs"][base]
                sj = compute_effective_scale(pj["alpha"], pj["rank"], adapters[j]["weight"])
                acc = 0.0
                for e in range(n_slices):
                    ai, bi = _extract_expert_slice(pi, e)
                    aj, bj = _extract_expert_slice(pj, e)
                    acc += _pair_slice_inner_product(
                        ai, bi, pi["rank"], si, aj, bj, pj["rank"], sj, n_out, k_in,
                        force_pure_python=force_pure_python,
                    )
                gram_base[i][j] = acc
                gram_base[j][i] = acc
                gram_global[i][j] += acc
                gram_global[j][i] += acc if i != j else 0.0

        # Per-tensor cosine matrix
        norms_b = [math.sqrt(max(0.0, gram_base[i][i])) for i in range(n)]
        cos_b = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                denom = norms_b[i] * norms_b[j]
                if denom > 0.0:
                    val = max(-1.0, min(1.0, gram_base[i][j] / denom))
                    cos_b[i][j] = round(val, 6)
                else:
                    cos_b[i][j] = 1.0 if (i == j and norms_b[i] > 0.0) else 0.0
        per_tensor_cosine[base] = cos_b

    norms = [math.sqrt(max(0.0, gram_global[i][i])) for i in range(n)]
    cosine_matrix = [[0.0] * n for _ in range(n)]
    interference_matrix = [[0.0] * n for _ in range(n)]
    destructive_interference_matrix = [[0.0] * n for _ in range(n)]

    off_diag_interferences: List[float] = []
    for i in range(n):
        for j in range(n):
            denom = norms[i] * norms[j]
            if denom > 0.0:
                c = max(-1.0, min(1.0, gram_global[i][j] / denom))
            else:
                c = 1.0 if (i == j and norms[i] > 0.0) else 0.0
            cosine_matrix[i][j] = round(c, 6)
            if i == j:
                interference_matrix[i][j] = 0.0
                destructive_interference_matrix[i][j] = 0.0
            else:
                interf = abs(c)
                interference_matrix[i][j] = round(interf, 6)
                destructive_interference_matrix[i][j] = round(max(0.0, -c), 6)
                off_diag_interferences.append(interf)

    _proj, _final_weights, ortho_ratios = _gram_schmidt_from_gram(gram_global)
    recommended_scales: List[Dict[str, Any]] = []
    for i, (path, weight) in enumerate(parsed_specs):
        ratio = ortho_ratios[i]
        rec_scale = weight * ratio
        recommended_scales.append({
            "index": i,
            "path": path,
            "input_weight": weight,
            "frobenius_norm": round(norms[i], 6),
            "orthogonal_ratio": round(ratio, 6),
            "recommended_scale": round(rec_scale, 6),
        })

    mean_interference = (
        sum(off_diag_interferences) / len(off_diag_interferences)
        if off_diag_interferences
        else 0.0
    )

    return {
        "command": "synergy-matrix",
        "input_count": n,
        "inputs": [{"path": p, "weight": w} for p, w in parsed_specs],
        "pair_count": len(all_bases),
        "split_conflict_layers": split_conflict_layers,
        "cosine_matrix": cosine_matrix,
        "interference_matrix": interference_matrix,
        "destructive_interference_matrix": destructive_interference_matrix,
        "mean_interference": round(mean_interference, 6),
        "synergy_score": round(1.0 - mean_interference, 6),
        "recommended_scales": recommended_scales,
        "per_tensor_cosine": per_tensor_cosine,
    }


def _format_synergy_report(result: Dict[str, Any]) -> str:
    """Format a human-readable synergy matrix report."""
    lines: List[str] = []
    n = result["input_count"]
    labels = [f"[{i}] {Path(inp['path']).name}" for i, inp in enumerate(result["inputs"])]
    lines.append(
        f"Synergy Matrix ({n} LoRAs, {result['pair_count']} target pairs, "
        f"synergy_score={result['synergy_score']:.4f}, mean_interference={result['mean_interference']:.4f})"
    )
    lines.append("Adapters:")
    for item in result["recommended_scales"]:
        lines.append(
            f"  [{item['index']}] {item['path']} (w={item['input_weight']:g}, "
            f"||dW||_F={item['frobenius_norm']:.4f})"
        )

    def _render_matrix(title: str, mat: Sequence[Sequence[float]]) -> None:
        lines.append(f"\n{title}:")
        header = "       " + " ".join(f"{f'[{j}]':>8s}" for j in range(n))
        lines.append(header)
        for i in range(n):
            row_str = " ".join(f"{mat[i][j]:8.4f}" for j in range(n))
            lines.append(f"  [{i}]  {row_str}   ({labels[i]})")

    _render_matrix("Pairwise Cosine Overlap", result["cosine_matrix"])
    _render_matrix("Interference Matrix (|cos|)", result["interference_matrix"])

    lines.append("\nRecommended Orthogonalized Scales:")
    for item in result["recommended_scales"]:
        lines.append(
            f"  [{item['index']}] {Path(item['path']).name}@{item['recommended_scale']:.4f} "
            f"(ortho_ratio={item['orthogonal_ratio']:.4f})"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Subcommand: from-safetensors
# ---------------------------------------------------------------------------

def map_hf_peft_key_to_gguf(key: str) -> Optional[Tuple[str, str, str]]:
    """Map a HuggingFace Qwen3.5/Qwen4 PEFT safetensors key to ``(gguf_name, base, role)``.

    Returns ``None`` for unrecognized/unmapped keys.
    """
    m_lm = _HF_LM_HEAD_KEY_RE.match(key)
    if m_lm:
        role = "lora_a" if m_lm.group(1) == "A" else "lora_b"
        base = "output.weight"
        return f"{base}.{role}", base, role

    m_layer = _HF_LAYER_KEY_RE.match(key)
    if m_layer:
        layer_idx = int(m_layer.group(1))
        module_path = m_layer.group(2)
        role = "lora_a" if m_layer.group(3) == "A" else "lora_b"
        gguf_suffix = HF_LAYER_MODULE_TO_GGUF.get(module_path)
        if gguf_suffix is None and module_path.endswith(".weight"):
            gguf_suffix = HF_LAYER_MODULE_TO_GGUF.get(module_path[:-7])
        if gguf_suffix is None:
            return None
        base = f"blk.{layer_idx}.{gguf_suffix}"
        return f"{base}.{role}", base, role

    return None


def read_safetensors_header(fp: BinaryIO) -> Tuple[int, Dict[str, Any]]:
    """Read a safetensors file header and return ``(data_base_offset, header_dict)``."""
    fp.seek(0)
    header_len = struct.unpack("<Q", _read_exact(fp, 8))[0]
    if header_len == 0 or header_len > 256 * 1024 * 1024:
        raise ValueError(f"Invalid safetensors header length: {header_len}")
    header_bytes = _read_exact(fp, header_len)
    header = json.loads(header_bytes.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("Safetensors header must be a JSON object")
    return 8 + header_len, header


def _safetensors_raw_to_f32_array(raw: bytes, dtype: str, n_elems: int) -> array:
    if dtype == "F16":
        return f16_bytes_to_f32_array(raw, n_elems)
    if dtype == "BF16":
        return bf16_bytes_to_f32_array(raw, n_elems)
    if dtype == "F32":
        return f32_bytes_to_f32_array(raw, n_elems)
    raise ValueError(f"Unsupported safetensors dtype {dtype!r} (expected F16, BF16, or F32)")


def _safetensors_raw_to_f16_bytes(raw: bytes, dtype: str, n_elems: int) -> bytes:
    if dtype == "F16":
        expected = n_elems * 2
        if len(raw) != expected:
            raise ValueError(f"Safetensors F16 length mismatch: expected {expected}, got {len(raw)}")
        return raw
    if dtype == "BF16":
        return f32_to_f16_bytes(bf16_bytes_to_f32_array(raw, n_elems))
    if dtype == "F32":
        return f32_to_f16_bytes(f32_bytes_to_f32_array(raw, n_elems))
    raise ValueError(f"Unsupported safetensors dtype {dtype!r} (expected F16, BF16, or F32)")


# At most 1 MiB of source data per read; never split a Q8_0 block.
_CONVERT_CHUNK_ELEMS = 8192 * Q8_0_BLOCK_ELEMS
_SAFETENSOR_WIDTH = {"F16": 2, "BF16": 2, "F32": 4}


def _safetensors_chunks(
    fp: BinaryIO, offset: int, dtype: str, n_elems: int, out_ttype: int, *,
    explicit_f16: bool, force_pure_python: bool,
) -> Iterator[bytes]:
    fp.seek(offset)
    # Q8 fallback keeps the old float32 round-trip (including NaN/inf
    # clamping), unlike explicit f16 output which preserves raw F16 bits.
    for start in range(0, n_elems, _CONVERT_CHUNK_ELEMS):
        count = min(n_elems - start, _CONVERT_CHUNK_ELEMS)
        raw = _read_exact(fp, count * _SAFETENSOR_WIDTH[dtype])
        if explicit_f16:
            yield _safetensors_raw_to_f16_bytes(raw, dtype, count)
        elif out_ttype == GGML_TYPE_Q8_0:
            yield f32_to_q8_0_bytes(
                _safetensors_raw_to_f32_array(raw, dtype, count), force_pure_python=force_pure_python
            )
        else:
            yield f32_to_f16_bytes(_safetensors_raw_to_f32_array(raw, dtype, count))
        del raw


def convert_safetensors_to_gguf(
    *,
    output_path: str,
    adapter_dir: Optional[str] = None,
    safetensors_path: Optional[str] = None,
    config_path: Optional[str] = None,
    architecture: str = "qwen4moe",
    alpha_override: Optional[float] = None,
    strict: bool = False,
    out_dtype: str = "f16",
    force_pure_python: bool = False,
) -> Dict[str, Any]:
    """Convert HuggingFace PEFT safetensors + adapter_config.json to FP16 or Q8_0 GGUF v3 LoRA."""
    if out_dtype not in VALID_OUT_DTYPES:
        raise ValueError(f"Unsupported out_dtype {out_dtype!r} (expected one of {VALID_OUT_DTYPES})")

    if adapter_dir:
        base_dir = Path(adapter_dir)
        if not safetensors_path:
            safetensors_path = str(base_dir / "adapter_model.safetensors")
        if not config_path:
            config_path = str(base_dir / "adapter_config.json")

    if not safetensors_path:
        raise ValueError("Provide an adapter directory or --safetensors path")
    if not os.path.isfile(safetensors_path):
        raise FileNotFoundError(f"Safetensors file not found: {safetensors_path}")

    config: Dict[str, Any] = {}
    if config_path:
        if not os.path.isfile(config_path):
            raise FileNotFoundError(f"adapter_config.json not found: {config_path}")
        with open(config_path, "r", encoding="utf-8") as cf:
            config = json.load(cf)
        if not isinstance(config, dict):
            raise ValueError(f"adapter_config.json must be a JSON object: {config_path}")

    if alpha_override is not None:
        if isinstance(alpha_override, bool):
            raise ValueError(f"Invalid boolean alpha_override: {alpha_override!r}")
        lora_alpha = float(alpha_override)
    elif "lora_alpha" in config:
        if isinstance(config["lora_alpha"], bool):
            raise ValueError(f"Invalid boolean lora_alpha: {config['lora_alpha']!r}")
        lora_alpha = float(config["lora_alpha"])
        if config.get("use_rslora") and config.get("r"):
            if isinstance(config["r"], bool):
                raise ValueError(f"Invalid boolean rsLoRA rank r={config['r']!r}")
            r_val = float(config["r"])
            if r_val <= 0.0 or not math.isfinite(r_val):
                raise ValueError(f"Invalid rsLoRA rank r={config['r']!r}")
            # Convert rsLoRA scaling (alpha / sqrt(r)) to equivalent standard (alpha_eff / r)
            lora_alpha = lora_alpha * math.sqrt(r_val)
    elif "r" in config:
        if isinstance(config["r"], bool):
            raise ValueError(f"Invalid boolean rank r={config['r']!r}")
        lora_alpha = float(config["r"])
    else:
        raise ValueError("Could not determine lora_alpha (missing adapter_config.json 'lora_alpha' and --alpha)")

    if not math.isfinite(lora_alpha):
        raise ValueError(f"Non-finite lora_alpha: {lora_alpha!r}")

    mapped_pairs: Dict[str, Dict[str, Any]] = {}
    skipped_keys: List[str] = []
    source_dtypes: Dict[str, int] = {}
    f16_fallback_tensors: List[str] = []

    # Validate metadata first. Emit directly into the writer's atomic
    # staging file from this same input descriptor, in GGUF output order.
    with open(safetensors_path, "rb") as fp:
        st_file_size = os.fstat(fp.fileno()).st_size
        data_base, header = read_safetensors_header(fp)
        for key in sorted(header.keys()):
            if key == "__metadata__":
                continue
            meta = header[key]
            mapped = map_hf_peft_key_to_gguf(key)
            if mapped is None:
                if strict:
                    raise ValueError(f"Unmapped HuggingFace PEFT key: {key!r}")
                skipped_keys.append(key)
                continue

            gguf_name, base, role = mapped
            if not isinstance(meta, dict):
                raise ValueError(f"Invalid safetensors tensor metadata for {key!r}")
            dtype = str(meta["dtype"]).upper()
            raw_shape = meta.get("shape")
            raw_offsets = meta.get("data_offsets")
            if (not isinstance(raw_shape, list) or not isinstance(raw_offsets, list)
                    or len(raw_offsets) != 2 or any(type(d) is not int for d in raw_shape)
                    or any(type(d) is not int for d in raw_offsets)):
                raise ValueError(f"Malformed safetensors shape/data_offsets for {key!r}")
            shape = raw_shape
            start, end = raw_offsets
            if start < 0 or end < start or data_base + end > st_file_size:
                raise ValueError(
                    f"Invalid safetensors data_offsets [{start}, {end}) for {key!r} (file size {st_file_size})"
                )
            if len(shape) not in (2, 3) or any(d <= 0 for d in shape):
                raise ValueError(f"Unsupported or non-positive tensor shape {shape} for {key!r}")
            if dtype not in _SAFETENSOR_WIDTH:
                raise ValueError(f"Unsupported safetensors dtype {dtype!r} for {key!r}")
            n_elems = math.prod(shape)
            if end - start != n_elems * _SAFETENSOR_WIDTH[dtype]:
                raise ValueError(f"Safetensors {dtype} byte length mismatch for {key!r}")

            # Q8 eligibility belongs to the entire tensor, not to each slice.
            out_ttype = GGML_TYPE_F16
            if out_dtype == "q8_0":
                if n_elems % Q8_0_BLOCK_ELEMS == 0:
                    out_ttype = GGML_TYPE_Q8_0
                else:
                    f16_fallback_tensors.append(gguf_name)
            payload = _TensorStream(
                ggml_tensor_byte_size(out_ttype, n_elems),
                _safetensors_chunks(
                    fp, data_base + start, dtype, n_elems, out_ttype,
                    explicit_f16=out_dtype == "f16", force_pure_python=force_pure_python,
                ),
            )
            source_dtypes[dtype] = source_dtypes.get(dtype, 0) + 1

            # PyTorch row-major [rank, in_dim] -> GGUF dims [in_dim, rank]
            # PyTorch row-major [out_dim, rank] -> GGUF dims [rank, out_dim]
            # (Memory layout is identical because GGML ne[0] is the contiguous innermost axis.)
            gguf_dims = list(reversed(shape))

            slot = mapped_pairs.setdefault(base, {"a": None, "b": None})
            side = "a" if role == "lora_a" else "b"
            if slot[side] is not None:
                raise ValueError(f"Multiple PEFT keys map to {gguf_name!r}")
            slot[side] = (gguf_name, gguf_dims, out_ttype, payload)

        if not mapped_pairs:
            raise ValueError(f"No supported Qwen3.5/Qwen4 LoRA tensors found in {safetensors_path!r}")

        output_tensors: List[Tuple[str, List[int], int, _TensorStream]] = []
        ranks_seen: set[int] = set()
        for base in sorted(mapped_pairs.keys()):
            slot = mapped_pairs[base]
            if slot["a"] is None or slot["b"] is None:
                raise ValueError(
                    f"Incomplete LoRA pair for {base!r} (missing {'lora_a' if slot['a'] is None else 'lora_b'})"
                )
            name_a, dims_a, ttype_a, stream_a = slot["a"]
            name_b, dims_b, ttype_b, stream_b = slot["b"]
            if len(dims_a) != len(dims_b):
                raise ValueError(f"Dimension count mismatch for {base!r}: A dims={dims_a}, B dims={dims_b}")
            if dims_a[1] != dims_b[0] or dims_a[1] <= 0:
                raise ValueError(f"Rank mismatch for {base!r}: A dims={dims_a}, B dims={dims_b}")
            if len(dims_a) == 3 and (dims_a[2] != dims_b[2] or dims_a[2] <= 0):
                raise ValueError(f"3D expert count mismatch for {base!r}: A dims={dims_a}, B dims={dims_b}")
            ranks_seen.add(dims_a[1])
            output_tensors.append((name_a, dims_a, ttype_a, stream_a))
            output_tensors.append((name_b, dims_b, ttype_b, stream_b))

        kv_entries: List[Tuple[str, int, Any]] = [
            ("general.type", GGUF_TYPE_STRING, "adapter"),
            ("general.architecture", GGUF_TYPE_STRING, architecture),
            ("general.alignment", GGUF_TYPE_UINT32, GGUF_DEFAULT_ALIGNMENT),
            ("adapter.type", GGUF_TYPE_STRING, "lora"),
            ("adapter.lora.alpha", GGUF_TYPE_FLOAT32, lora_alpha),
        ]

        # Optional per-module alpha_pattern from PEFT adapter_config.json
        alpha_pattern = config.get("alpha_pattern")
        if isinstance(alpha_pattern, dict):
            for pat_key, pat_val in sorted(alpha_pattern.items()):
                if not isinstance(pat_val, (int, float)) or isinstance(pat_val, bool) or not math.isfinite(float(pat_val)):
                    continue
                for base in sorted(mapped_pairs.keys()):
                    if pat_key in base:
                        kv_entries.append((f"{base}.alpha", GGUF_TYPE_FLOAT32, float(pat_val)))

        bytes_written = write_gguf_v3(output_path, kv_entries, output_tensors, alignment=GGUF_DEFAULT_ALIGNMENT)

    return {
        "command": "from-safetensors",
        "out_dtype": out_dtype,
        "f16_fallback_tensors": f16_fallback_tensors,
        "safetensors_path": safetensors_path,
        "config_path": config_path,
        "output_path": output_path,
        "bytes_written": bytes_written,
        "architecture": architecture,
        "alignment": GGUF_DEFAULT_ALIGNMENT,
        "adapter_lora_alpha": lora_alpha,
        "pair_count": len(mapped_pairs),
        "tensor_count": len(output_tensors),
        "ranks": sorted(ranks_seen),
        "source_dtypes": dict(sorted(source_dtypes.items())),
        "skipped_keys": skipped_keys,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mix_lora_merge.py",
        description="Algebraic GGUF LoRA composition engine (additive/TIES/DARE/orthogonal/KnOTS, SVD/budget, Q8_0, synergy-matrix) and HF PEFT converter.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_merge = sub.add_parser(
        "merge",
        help="Compose 2+ GGUF LoRA adapters into a single FP16 or Q8_0 GGUF v3 LoRA.",
    )
    p_merge.add_argument(
        "inputs",
        nargs="+",
        metavar="lora[@weight]",
        help="2+ input GGUF LoRA paths with optional @weight suffix (e.g. a.gguf@1.0 b.gguf@0.8)",
    )
    p_merge.add_argument("-o", "--output", required=True, help="Output GGUF v3 path")
    p_merge.add_argument(
        "--architecture",
        default=None,
        help="Override general.architecture metadata (default: inherited from first input or qwen4moe)",
    )
    p_merge.add_argument(
        "--method",
        choices=VALID_MERGE_METHODS,
        default="additive",
        help="Composition method: additive (default), ties, dare, orthogonal (Gram-Schmidt), or knots (order-independent joint-SVD TIES)",
    )
    p_merge.add_argument(
        "--ties-density",
        type=float,
        default=0.5,
        help="Fraction of top-magnitude delta weights kept per adapter for --method ties/knots (default: 0.5)",
    )
    p_merge.add_argument(
        "--dare-drop-rate",
        type=float,
        default=0.2,
        help="Elementwise drop probability p in [0, 1) before 1/(1-p) rescale for --method dare (default: 0.2)",
    )
    p_merge.add_argument(
        "--seed",
        type=int,
        default=42,
        help="PRNG seed for --method dare (default: 42)",
    )
    p_merge.add_argument(
        "--svd-rank",
        type=int,
        default=None,
        help="Target SVD rank cap for merged 2D & 3D MoE tensors",
    )
    p_merge.add_argument(
        "--svd-energy",
        type=float,
        default=None,
        help="Target cumulative Frobenius energy threshold in (0, 1] (e.g. 0.99) for SVD rank compression",
    )
    p_merge.add_argument(
        "--norm-cap-ratio",
        type=float,
        default=None,
        help="Cap multi-contributor merged Frobenius norm at ratio * max(||dW_i||_F) (e.g. 1.35)",
    )
    p_merge.add_argument(
        "--sparse-layer-boost",
        type=float,
        default=1.0,
        help="Scale factor for single-contributor sparse-layer tensors (default: 1.0, e.g. 1.15)",
    )
    p_merge.add_argument(
        "--rank-budget-mib",
        type=float,
        default=None,
        help="Global VRAM payload budget in MiB for adaptive per-layer SVD rank allocation",
    )
    p_merge.add_argument(
        "--no-q8-equalize",
        action="store_false",
        dest="q8_equalize",
        default=True,
        help="Disable per-rank infinity-norm equalization before Q8_0 quantization",
    )
    p_merge.add_argument(
        "--q8-refine-iters",
        type=int,
        default=2,
        help="ALS Q8_0 quantization error compensation iterations when --out-dtype q8_0 (default: 2, 0 to disable)",
    )
    p_merge.add_argument(
        "--prune-threshold",
        type=float,
        default=1e-4,
        help="Prune trailing SVD singular values < threshold * s[0] and drop near-zero tensors (default: 1e-4, 0 to disable)",
    )
    p_merge.add_argument(
        "--out-dtype",
        choices=VALID_OUT_DTYPES,
        default="f16",
        help="Output tensor dtype: f16 (default) or q8_0 (~47%% VRAM savings)",
    )
    p_merge.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON summary")

    p_syn = sub.add_parser(
        "synergy-matrix",
        help="Compute pairwise cosine overlap, interference matrix, and recommended orthogonalized scales.",
    )
    p_syn.add_argument(
        "inputs",
        nargs="+",
        metavar="lora[@weight]",
        help="2+ input GGUF LoRA paths with optional @weight suffix",
    )
    p_syn.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report")

    p_st = sub.add_parser(
        "from-safetensors",
        help="Convert a HuggingFace PEFT safetensors LoRA adapter into a strata-mix GGUF v3 LoRA.",
    )
    p_st.add_argument(
        "adapter_dir",
        nargs="?",
        default=None,
        help="Directory containing adapter_config.json and adapter_model.safetensors",
    )
    p_st.add_argument("--safetensors", default=None, help="Explicit path to adapter_model.safetensors")
    p_st.add_argument("--config", default=None, help="Explicit path to adapter_config.json")
    p_st.add_argument("-o", "--output", required=True, help="Output GGUF v3 path")
    p_st.add_argument(
        "--architecture",
        default="qwen4moe",
        help="general.architecture metadata value (default: qwen4moe)",
    )
    p_st.add_argument("--alpha", type=float, default=None, help="Override adapter.lora.alpha")
    p_st.add_argument(
        "--out-dtype",
        choices=VALID_OUT_DTYPES,
        default="f16",
        help="Output tensor dtype: f16 (default) or q8_0",
    )
    p_st.add_argument(
        "--strict",
        action="store_true",
        help="Fail if any unmapped safetensors keys are encountered",
    )
    p_st.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON summary")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "merge":
            result = merge_gguf_loras(
                args.inputs,
                args.output,
                architecture=args.architecture,
                method=args.method,
                ties_density=args.ties_density,
                dare_drop_rate=args.dare_drop_rate,
                seed=args.seed,
                svd_rank=args.svd_rank,
                svd_energy=args.svd_energy,
                norm_cap_ratio=args.norm_cap_ratio,
                sparse_layer_boost=args.sparse_layer_boost,
                q8_equalize=args.q8_equalize,
                q8_refine_iters=args.q8_refine_iters,
                prune_threshold=args.prune_threshold,
                rank_budget_mib=args.rank_budget_mib,
                out_dtype=args.out_dtype,
            )
            if args.as_json:
                print(json.dumps(result, indent=2))
            else:
                print(
                    f"Merged {result['input_count']} LoRAs ({result['method']}, {result['out_dtype']}) "
                    f"-> {result['output_path']} "
                    f"({result['pair_count']} pairs, ranks={result['ranks']}, "
                    f"alpha={result['adapter_lora_alpha']:g}, {result['bytes_written']} bytes, "
                    f"vram_savings={result['estimated_vram_savings_pct']:.1f}%)"
                )
            return 0

        if args.command == "synergy-matrix":
            result = compute_synergy_matrix(args.inputs)
            if args.as_json:
                print(json.dumps(result, indent=2))
            else:
                print(_format_synergy_report(result))
            return 0

        if args.command == "from-safetensors":
            result = convert_safetensors_to_gguf(
                output_path=args.output,
                adapter_dir=args.adapter_dir,
                safetensors_path=args.safetensors,
                config_path=args.config,
                architecture=args.architecture,
                alpha_override=args.alpha,
                strict=args.strict,
                out_dtype=args.out_dtype,
            )
            if args.as_json:
                print(json.dumps(result, indent=2))
            else:
                print(
                    f"Converted {result['safetensors_path']} -> {result['output_path']} "
                    f"({result['pair_count']} pairs, ranks={result['ranks']}, "
                    f"alpha={result['adapter_lora_alpha']:g}, {result['bytes_written']} bytes)"
                )
            return 0
    except (FileNotFoundError, ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
