#!/usr/bin/env python3
"""
convert_lmhead_lora.py — Strata PR #14 Package F2
Converts a Hugging Face PEFT safetensors LM-Head LoRA (e.g.
LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA: adapter_model.safetensors + adapter_config.json)
or a GGUF LoRA (output.weight.lora_a / output.weight.lora_b) into Strata's compact `.lhl`
binary format consumed by `engine/include/strata/kernels/lm_head_lora.hpp`.

Binary format (`.lhl`, little-endian):
  Header (28 bytes):
    char     magic[4] = "LHLR"
    uint32_t version  = 1
    uint32_t rank     = R
    uint32_t n_embd   = D
    uint32_t n_vocab  = V
    float32  alpha    = lora_alpha
    uint32_t dtype    = 0 (FP32) or 1 (FP16)
  Payload:
    A[rank, n_embd]   row-major (FP16 or FP32)
    B[n_vocab, rank]  row-major (FP16 or FP32)

Works with Python 3 standard library alone; automatically uses NumPy when available.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import struct
import sys
import tempfile
from typing import Any, BinaryIO, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    HAS_NUMPY = False

LHL_MAGIC = b"LHLR"
LHL_VERSION = 1
LHL_HEADER_FMT = "<4sIIIIfI"
LHL_HEADER_SIZE = struct.calcsize(LHL_HEADER_FMT)
assert LHL_HEADER_SIZE == 28

LHL_DTYPE_F32 = 0
LHL_DTYPE_F16 = 1

# GGUF constants
GGUF_MAGIC = b"GGUF"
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

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_BF16 = 30

_MAX_SAFETENSORS_HEADER_BYTES = 256 * 1024 * 1024
_MAX_GGUF_STR_BYTES = 16 * 1024 * 1024
_MAX_GGUF_ARRAY_COUNT = 10_000_000
_MAX_GGUF_DIMS = 8
_MAX_GGUF_NESTING = 16

_GGUF_SCALAR_FMTS: Dict[int, Tuple[str, int]] = {
    GGUF_TYPE_UINT8: ("<B", 1),
    GGUF_TYPE_INT8: ("<b", 1),
    GGUF_TYPE_UINT16: ("<H", 2),
    GGUF_TYPE_INT16: ("<h", 2),
    GGUF_TYPE_UINT32: ("<I", 4),
    GGUF_TYPE_INT32: ("<i", 4),
    GGUF_TYPE_FLOAT32: ("<f", 4),
    GGUF_TYPE_UINT64: ("<Q", 8),
    GGUF_TYPE_INT64: ("<q", 8),
    GGUF_TYPE_FLOAT64: ("<d", 8),
}


# -----------------------------------------------------------------------------
# Pure-Python IEEE-754 FP16 / BF16 / FP32 helpers (used when NumPy unavailable)
# -----------------------------------------------------------------------------
def _bf16_bytes_to_f32_list(raw: bytes) -> List[float]:
    n = len(raw) // 2
    if n == 0:
        return []
    u32_bytes = struct.pack(f"<{n}I", *(u << 16 for u in struct.unpack(f"<{n}H", raw)))
    return list(struct.unpack(f"<{n}f", u32_bytes))


def _f16_bytes_to_f32_list(raw: bytes) -> List[float]:
    n = len(raw) // 2
    return list(struct.unpack(f"<{n}e", raw))


def _f32_bytes_to_f32_list(raw: bytes) -> List[float]:
    n = len(raw) // 4
    return list(struct.unpack(f"<{n}f", raw))


def _f32_list_to_f16_bytes(vals: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vals)}e", *vals)


def _f32_list_to_f32_bytes(vals: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def _read_exact(f: BinaryIO, n: int) -> bytes:
    if n < 0:
        raise ValueError(f"Negative read length: {n}")
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF: expected {n} bytes, got {len(buf)}")
    return buf


def _validate_finite_matrix(mat: Any, name: str, out_dtype: int) -> None:
    if HAS_NUMPY:
        arr = np.asarray(mat, dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Matrix {name} contains non-finite (NaN/Inf) values")
        if out_dtype == LHL_DTYPE_F16:
            f16 = arr.astype("<f2")
            if not np.all(np.isfinite(f16)):
                raise ValueError(f"Matrix {name} overflows FP16 into Inf/NaN")
        return
    flat, _ = mat
    for v in flat:
        if not math.isfinite(v):
            raise ValueError(f"Matrix {name} contains non-finite (NaN/Inf) value")
        if out_dtype == LHL_DTYPE_F16 and abs(v) > 65504.0:
            raise ValueError(f"Matrix {name} value {v} overflows FP16")


def _decode_tensor_to_f32(raw: bytes, dtype_name: str, shape: Tuple[int, ...]) -> Any:
    """Returns a 2D numpy float32 array (if NumPy present) or flat list of floats + shape."""
    if not shape or any(d <= 0 for d in shape):
        raise ValueError(f"Invalid tensor shape: {shape}")
    elem_bytes = 4 if dtype_name == "F32" else (2 if dtype_name in ("F16", "BF16") else 0)
    if elem_bytes == 0:
        raise ValueError(f"Unsupported tensor dtype: {dtype_name}")
    n_elems = 1
    for d in shape:
        n_elems *= d
    expected_bytes = n_elems * elem_bytes
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Truncated or oversized tensor buffer for {dtype_name} shape={shape}: "
            f"expected {expected_bytes} B, got {len(raw)} B"
        )
    if HAS_NUMPY:
        if dtype_name == "F32":
            arr = np.frombuffer(raw, dtype="<f4").copy()
        elif dtype_name == "F16":
            arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        elif dtype_name == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            u32 = u16.astype(np.uint32) << 16
            arr = u32.view(np.float32).copy()
        else:
            raise ValueError(f"Unsupported tensor dtype: {dtype_name}")
        return arr.reshape(shape)
    else:
        if dtype_name == "F32":
            flat = _f32_bytes_to_f32_list(raw)
        elif dtype_name == "F16":
            flat = _f16_bytes_to_f32_list(raw)
        elif dtype_name == "BF16":
            flat = _bf16_bytes_to_f32_list(raw)
        else:
            raise ValueError(f"Unsupported tensor dtype: {dtype_name}")
        return (flat, shape)


def _transpose_2d(mat: Any) -> Any:
    if HAS_NUMPY:
        return np.ascontiguousarray(mat.T)
    flat, (rows, cols) = mat
    out = [0.0] * (rows * cols)
    for r in range(rows):
        row_off = r * cols
        for c in range(cols):
            out[c * rows + r] = flat[row_off + c]
    return (out, (cols, rows))


def _shape_of(mat: Any) -> Tuple[int, int]:
    if HAS_NUMPY:
        return (int(mat.shape[0]), int(mat.shape[1]))
    return (int(mat[1][0]), int(mat[1][1]))


def _encode_matrix(mat: Any, out_dtype: int) -> bytes:
    if HAS_NUMPY:
        arr = np.ascontiguousarray(mat, dtype=np.float32)
        if out_dtype == LHL_DTYPE_F16:
            return arr.astype("<f2").tobytes()
        return arr.astype("<f4").tobytes()
    flat, _ = mat
    if out_dtype == LHL_DTYPE_F16:
        return _f32_list_to_f16_bytes(flat)
    return _f32_list_to_f32_bytes(flat)


def _align_ab_shapes(mat_a: Any, mat_b: Any, label: str = "") -> Tuple[Any, Any, int]:
    """Ensure mat_a is [rank, n_embd] and mat_b is [n_vocab, rank], transposing if needed."""
    ra, ca = _shape_of(mat_a)
    rb, cb = _shape_of(mat_b)
    if ra != cb:
        if ca == cb:
            mat_a = _transpose_2d(mat_a)
            ra, ca = _shape_of(mat_a)
        elif ra == rb:
            mat_b = _transpose_2d(mat_b)
            rb, cb = _shape_of(mat_b)
        else:
            prefix = f"{label} " if label else ""
            raise ValueError(f"Incompatible {prefix}A/B shapes: A={_shape_of(mat_a)}, B={_shape_of(mat_b)}")
    return mat_a, mat_b, ra


# -----------------------------------------------------------------------------
# Safetensors Reader (PEFT adapter_model.safetensors + adapter_config.json)
# -----------------------------------------------------------------------------
def _select_safetensors_ab_keys(
    keys: Sequence[str],
    tensor_a_override: Optional[str] = None,
    tensor_b_override: Optional[str] = None,
) -> Tuple[str, str]:
    if tensor_a_override and tensor_b_override:
        if tensor_a_override not in keys or tensor_b_override not in keys:
            raise KeyError(
                f"Requested tensors ({tensor_a_override}, {tensor_b_override}) not found in {list(keys)}"
            )
        return tensor_a_override, tensor_b_override

    a_candidates = [
        k for k in keys
        if ("lm_head" in k or "output" in k) and ("lora_a" in k.lower() or "lora.a" in k.lower())
    ]
    b_candidates = [
        k for k in keys
        if ("lm_head" in k or "output" in k) and ("lora_b" in k.lower() or "lora.b" in k.lower())
    ]
    if not a_candidates or not b_candidates:
        raise KeyError(
            f"Could not locate lm_head lora_A / lora_B tensors in safetensors keys: {list(keys)}"
        )
    return sorted(a_candidates)[0], sorted(b_candidates)[0]


def load_from_safetensors(
    input_path: str,
    alpha_override: Optional[float] = None,
    tensor_a_override: Optional[str] = None,
    tensor_b_override: Optional[str] = None,
) -> Tuple[Any, Any, float]:
    if os.path.isdir(input_path):
        st_path = os.path.join(input_path, "adapter_model.safetensors")
        cfg_path = os.path.join(input_path, "adapter_config.json")
    else:
        st_path = input_path
        cfg_path = os.path.join(os.path.dirname(os.path.abspath(st_path)), "adapter_config.json")

    if not os.path.isfile(st_path):
        raise FileNotFoundError(f"Safetensors file not found: {st_path}")

    with open(st_path, "rb") as f:
        file_size = os.fstat(f.fileno()).st_size
        hdr_len = struct.unpack("<Q", _read_exact(f, 8))[0]
        if hdr_len == 0:
            raise ValueError(f"Empty safetensors header in {st_path}")
        if hdr_len > _MAX_SAFETENSORS_HEADER_BYTES or 8 + hdr_len > file_size:
            raise ValueError(f"Safetensors header length {hdr_len} out of bounds (file_size={file_size})")
        hdr_json = json.loads(_read_exact(f, hdr_len).decode("utf-8"))
        data_offset = 8 + hdr_len

        tensor_keys = [k for k in hdr_json.keys() if k != "__metadata__"]
        key_a, key_b = _select_safetensors_ab_keys(
            tensor_keys, tensor_a_override, tensor_b_override
        )

        def _read_one(key: str) -> Any:
            info = hdr_json[key]
            dtype_name = info["dtype"]
            shape = tuple(int(d) for d in info["shape"])
            if len(shape) != 2:
                raise ValueError(f"Expected 2D tensor for {key}, got shape {shape}")
            start, end = info["data_offsets"]
            if start < 0 or end < start or data_offset + end > file_size:
                raise ValueError(f"Invalid data_offsets for {key}: {(start, end)} (file_size={file_size})")
            f.seek(data_offset + start)
            raw = _read_exact(f, end - start)
            return _decode_tensor_to_f32(raw, dtype_name, shape)

        mat_a = _read_one(key_a)
        mat_b = _read_one(key_b)

    # PEFT convention: A is [rank, n_embd], B is [n_vocab, rank]
    mat_a, mat_b, rank = _align_ab_shapes(mat_a, mat_b)
    alpha: Optional[float] = alpha_override
    if alpha is None and os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as cf:
            cfg = json.load(cf)
            if "lora_alpha" in cfg:
                raw_alpha = cfg["lora_alpha"]
                if isinstance(raw_alpha, bool):
                    raise ValueError(f"lora_alpha must be numeric, got {raw_alpha!r}")
                alpha = float(raw_alpha)
    if alpha is None:
        alpha = float(rank)
    if isinstance(alpha, bool) or not math.isfinite(alpha):
        raise ValueError(f"lora_alpha must be finite, got {alpha!r}")

    return mat_a, mat_b, alpha


# -----------------------------------------------------------------------------
# GGUF LoRA Reader (output.weight.lora_a / output.weight.lora_b)
# -----------------------------------------------------------------------------
def _gguf_read_str(f: BinaryIO) -> str:
    n = struct.unpack("<Q", _read_exact(f, 8))[0]
    if n > _MAX_GGUF_STR_BYTES:
        raise ValueError(f"GGUF string length exceeds limit: {n}")
    return _read_exact(f, n).decode("utf-8", errors="replace")


def _gguf_read_val(f: BinaryIO, vtype: int, _depth: int = 0) -> Any:
    if _depth > _MAX_GGUF_NESTING:
        raise ValueError("GGUF metadata array nesting exceeds limit")
    scalar = _GGUF_SCALAR_FMTS.get(vtype)
    if scalar is not None:
        fmt, size = scalar
        return struct.unpack(fmt, _read_exact(f, size))[0]
    if vtype == GGUF_TYPE_BOOL:
        return bool(struct.unpack("<B", _read_exact(f, 1))[0])
    if vtype == GGUF_TYPE_STRING:
        return _gguf_read_str(f)
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        if count > _MAX_GGUF_ARRAY_COUNT:
            raise ValueError(f"GGUF array count exceeds limit: {count}")
        return [_gguf_read_val(f, elem_type, _depth + 1) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF metadata type: {vtype}")


def load_from_gguf(
    gguf_path: str,
    alpha_override: Optional[float] = None,
    tensor_a_override: Optional[str] = None,
    tensor_b_override: Optional[str] = None,
) -> Tuple[Any, Any, float]:
    with open(gguf_path, "rb") as f:
        file_size = os.fstat(f.fileno()).st_size
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic in {gguf_path}: {magic!r}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(f, 20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version: {version}")

        kv: Dict[str, Any] = {}
        for _ in range(kv_count):
            k = _gguf_read_str(f)
            vt = struct.unpack("<I", _read_exact(f, 4))[0]
            kv[k] = _gguf_read_val(f, vt)

        tensors: Dict[str, Tuple[List[int], int, int]] = {}
        for _ in range(tensor_count):
            name = _gguf_read_str(f)
            n_dims = struct.unpack("<I", _read_exact(f, 4))[0]
            if n_dims > _MAX_GGUF_DIMS:
                raise ValueError(f"Invalid GGUF n_dims={n_dims} for tensor {name}")
            dims = list(struct.unpack(f"<{n_dims}Q", _read_exact(f, 8 * n_dims)))
            ggml_type, offset = struct.unpack("<IQ", _read_exact(f, 12))
            tensors[name] = (dims, ggml_type, offset)

        alignment = int(kv.get("general.alignment", 32))
        if alignment <= 0:
            raise ValueError(f"Invalid GGUF alignment: {alignment}")
        pos = f.tell()
        data_base = ((pos + alignment - 1) // alignment) * alignment

        keys = list(tensors.keys())
        key_a, key_b = _select_safetensors_ab_keys(
            keys, tensor_a_override, tensor_b_override
        )

        ggml_type_map = {
            GGML_TYPE_F32: ("F32", 4),
            GGML_TYPE_F16: ("F16", 2),
            GGML_TYPE_BF16: ("BF16", 2),
        }

        def _read_gguf_2d(name: str) -> Any:
            dims, gtype, off = tensors[name]
            if len(dims) != 2:
                raise ValueError(f"Expected 2D GGUF tensor for {name}, got dims={dims}")
            if gtype not in ggml_type_map:
                raise ValueError(f"Unsupported GGML tensor type {gtype} for {name}")
            dtype_name, elem_bytes = ggml_type_map[gtype]
            # GGUF dims are inner-most first: ne[0] = cols, ne[1] = rows in C row-major
            rows, cols = int(dims[1]), int(dims[0])
            nbytes = rows * cols * elem_bytes
            if off < 0 or data_base + off + nbytes > file_size:
                raise IOError(
                    f"GGUF tensor {name} exceeds file bounds: offset={data_base + off}, "
                    f"nbytes={nbytes}, file_size={file_size}"
                )
            f.seek(data_base + off)
            raw = f.read(nbytes)
            if len(raw) != nbytes:
                raise IOError(f"Truncated GGUF tensor {name}: expected {nbytes}, got {len(raw)}")
            return _decode_tensor_to_f32(raw, dtype_name, (rows, cols))

        # Standard llama.cpp GGUF LoRA layout for output.weight (ne=[n_embd, n_vocab]):
        #   output.weight.lora_a: ne=[n_embd, rank]  -> C row-major [rank, n_embd]
        #   output.weight.lora_b: ne=[rank, n_vocab] -> C row-major [n_vocab, rank]
        mat_a = _read_gguf_2d(key_a)
        mat_b = _read_gguf_2d(key_b)
        mat_a, mat_b, rank = _align_ab_shapes(mat_a, mat_b, label="GGUF")
        alpha: Optional[float] = alpha_override
        if alpha is None and "adapter.lora.alpha" in kv:
            alpha = float(kv["adapter.lora.alpha"])
        if alpha is None:
            alpha = float(rank)
        if not math.isfinite(alpha):
            raise ValueError(f"lora_alpha must be finite, got {alpha!r}")

        return mat_a, mat_b, alpha


# -----------------------------------------------------------------------------
# `.lhl` Writer & Reader
# -----------------------------------------------------------------------------
def write_lhl(
    out_path: str,
    mat_a: Any,
    mat_b: Any,
    alpha: float,
    out_dtype: int = LHL_DTYPE_F16,
) -> Dict[str, Any]:
    rank_a, n_embd = _shape_of(mat_a)
    n_vocab, rank_b = _shape_of(mat_b)
    if rank_a != rank_b:
        raise ValueError(f"Rank mismatch: A has {rank_a}, B has {rank_b}")
    rank = rank_a
    if rank <= 0 or n_embd <= 0 or n_vocab <= 0:
        raise ValueError(f"Invalid LoRA dimensions: rank={rank}, n_embd={n_embd}, n_vocab={n_vocab}")
    if isinstance(alpha, bool) or not math.isfinite(float(alpha)):
        raise ValueError(f"alpha must be finite, got {alpha!r}")
    if isinstance(out_dtype, bool) or out_dtype not in (LHL_DTYPE_F32, LHL_DTYPE_F16):
        raise ValueError(f"Unsupported out_dtype: {out_dtype!r}")
    _validate_finite_matrix(mat_a, "A", out_dtype)
    _validate_finite_matrix(mat_b, "B", out_dtype)

    hdr = struct.pack(
        LHL_HEADER_FMT,
        LHL_MAGIC,
        LHL_VERSION,
        rank,
        n_embd,
        n_vocab,
        float(alpha),
        int(out_dtype),
    )
    bytes_a = _encode_matrix(mat_a, out_dtype)
    bytes_b = _encode_matrix(mat_b, out_dtype)

    abs_out = os.path.abspath(out_path)
    out_dir = os.path.dirname(abs_out)
    os.makedirs(out_dir, exist_ok=True)
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=out_dir,
            prefix=f".{os.path.basename(abs_out)}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = f.name
            f.write(hdr)
            f.write(bytes_a)
            f.write(bytes_b)
            f.flush()
        os.replace(tmp_path, abs_out)
    except BaseException:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise

    payload_bytes = len(bytes_a) + len(bytes_b)
    return {
        "path": out_path,
        "rank": rank,
        "n_embd": n_embd,
        "n_vocab": n_vocab,
        "alpha": float(alpha),
        "dtype": "fp16" if out_dtype == LHL_DTYPE_F16 else "fp32",
        "payload_bytes": payload_bytes,
        "file_bytes": LHL_HEADER_SIZE + payload_bytes,
        "payload_mib": payload_bytes / (1024.0 * 1024.0),
    }


def read_lhl(lhl_path: str) -> Tuple[Dict[str, Any], Any, Any]:
    with open(lhl_path, "rb") as f:
        hdr_bytes = f.read(LHL_HEADER_SIZE)
        if len(hdr_bytes) != LHL_HEADER_SIZE:
            raise ValueError("Truncated .lhl header")
        magic, version, rank, n_embd, n_vocab, alpha, dtype = struct.unpack(
            LHL_HEADER_FMT, hdr_bytes
        )
        if magic != LHL_MAGIC:
            raise ValueError(f"Invalid .lhl magic: {magic!r}")
        if version != LHL_VERSION:
            raise ValueError(f"Unsupported .lhl version: {version}")
        if dtype == LHL_DTYPE_F16:
            dtype_name, elem_bytes = "F16", 2
        elif dtype == LHL_DTYPE_F32:
            dtype_name, elem_bytes = "F32", 4
        else:
            raise ValueError(f"Unsupported .lhl dtype: {dtype}")

        if rank == 0 or n_embd == 0 or n_vocab == 0:
            raise ValueError(f"Invalid .lhl dimensions: rank={rank}, n_embd={n_embd}, n_vocab={n_vocab}")
        if not math.isfinite(alpha):
            raise ValueError(f"Non-finite .lhl alpha: {alpha!r}")
        bytes_a = rank * n_embd * elem_bytes
        bytes_b = n_vocab * rank * elem_bytes
        file_size = os.fstat(f.fileno()).st_size
        if LHL_HEADER_SIZE + bytes_a + bytes_b > file_size:
            raise ValueError(
                f"Truncated .lhl payload: header requires {LHL_HEADER_SIZE + bytes_a + bytes_b} B, "
                f"file is {file_size} B"
            )
        raw_a = _read_exact(f, bytes_a)
        raw_b = _read_exact(f, bytes_b)
        mat_a = _decode_tensor_to_f32(raw_a, dtype_name, (rank, n_embd))
        mat_b = _decode_tensor_to_f32(raw_b, dtype_name, (n_vocab, rank))

    meta = {
        "rank": rank,
        "n_embd": n_embd,
        "n_vocab": n_vocab,
        "alpha": alpha,
        "dtype": dtype,
    }
    return meta, mat_a, mat_b


# -----------------------------------------------------------------------------
# Reference Math & Synthetic Writers for Self-Test / C++ Cross-Validation
# -----------------------------------------------------------------------------
def _apply_lora_ref(
    mat_a: Any,
    mat_b: Any,
    h: Sequence[float],
    base_logits: Sequence[float],
    alpha: float,
    scale: float,
) -> List[float]:
    rank, n_embd = _shape_of(mat_a)
    n_vocab, _ = _shape_of(mat_b)
    if rank <= 0:
        raise ValueError(f"rank must be positive, got {rank}")
    if not (math.isfinite(float(alpha)) and math.isfinite(float(scale))):
        raise ValueError(f"alpha and scale must be finite, got alpha={alpha!r}, scale={scale!r}")
    eff_scale = float(scale) * (float(alpha) / float(rank))
    if HAS_NUMPY:
        h_arr = np.asarray(h, dtype=np.float32)
        base_arr = np.asarray(base_logits, dtype=np.float32)
        z = mat_a @ h_arr
        out = base_arr + eff_scale * (mat_b @ z)
        return out.astype(np.float32).tolist()
    flat_a, _ = mat_a
    flat_b, _ = mat_b
    z = [0.0] * rank
    for r in range(rank):
        off = r * n_embd
        acc = 0.0
        for i in range(n_embd):
            acc += flat_a[off + i] * h[i]
        z[r] = acc
    out = list(base_logits)
    for v in range(n_vocab):
        off = v * rank
        acc = 0.0
        for r in range(rank):
            acc += flat_b[off + r] * z[r]
        out[v] += eff_scale * acc
    return out


def _write_synthetic_safetensors(
    out_dir: str,
    mat_a: Any,
    mat_b: Any,
    alpha: float,
) -> str:
    rank, n_embd = _shape_of(mat_a)
    n_vocab, _ = _shape_of(mat_b)
    raw_a = _encode_matrix(mat_a, LHL_DTYPE_F32)
    raw_b = _encode_matrix(mat_b, LHL_DTYPE_F32)
    header_obj = {
        "lm_head.lora_A.weight": {
            "dtype": "F32",
            "shape": [rank, n_embd],
            "data_offsets": [0, len(raw_a)],
        },
        "lm_head.lora_B.weight": {
            "dtype": "F32",
            "shape": [n_vocab, rank],
            "data_offsets": [len(raw_a), len(raw_a) + len(raw_b)],
        },
    }
    hdr_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    st_path = os.path.join(out_dir, "adapter_model.safetensors")
    with open(st_path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(raw_a)
        f.write(raw_b)

    cfg_path = os.path.join(out_dir, "adapter_config.json")
    with open(cfg_path, "w", encoding="utf-8") as cf:
        json.dump(
            {
                "peft_type": "LORA",
                "r": rank,
                "lora_alpha": alpha,
                "target_modules": ["lm_head"],
            },
            cf,
            indent=2,
        )
    return st_path


def _write_synthetic_gguf(
    out_path: str,
    mat_a: Any,
    mat_b: Any,
    alpha: float,
) -> str:
    rank, n_embd = _shape_of(mat_a)
    n_vocab, _ = _shape_of(mat_b)
    raw_a = _encode_matrix(mat_a, LHL_DTYPE_F16)
    raw_b = _encode_matrix(mat_b, LHL_DTYPE_F16)

    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    buf = bytearray()
    buf += GGUF_MAGIC
    buf += struct.pack("<IQQ", 3, 2, 2)  # version=3, n_tensors=2, n_kv=2

    # KV 1: general.alignment = 32
    buf += _pack_str("general.alignment")
    buf += struct.pack("<II", GGUF_TYPE_UINT32, 32)
    # KV 2: adapter.lora.alpha = float(alpha)
    buf += _pack_str("adapter.lora.alpha")
    buf += struct.pack("<If", GGUF_TYPE_FLOAT32, float(alpha))

    # Tensor 1: output.weight.lora_a, ne=[n_embd, rank] (C row-major [rank, n_embd])
    off_a = 0
    off_b = ((len(raw_a) + 31) // 32) * 32
    buf += _pack_str("output.weight.lora_a")
    buf += struct.pack("<IQQIQ", 2, n_embd, rank, GGML_TYPE_F16, off_a)

    # Tensor 2: output.weight.lora_b, ne=[rank, n_vocab] (C row-major [n_vocab, rank])
    buf += _pack_str("output.weight.lora_b")
    buf += struct.pack("<IQQIQ", 2, rank, n_vocab, GGML_TYPE_F16, off_b)

    pad_hdr = ((len(buf) + 31) // 32) * 32 - len(buf)
    buf += b"\x00" * pad_hdr
    buf += raw_a
    buf += b"\x00" * (off_b - len(raw_a))
    buf += raw_b

    with open(out_path, "wb") as f:
        f.write(buf)
    return out_path


def _make_synthetic_data(
    rank: int = 29,
    n_embd: int = 128,
    n_vocab: int = 512,
    alpha: float = 29.0,
    scale: float = 1.25,
    seed: int = 20261206,
) -> Tuple[Any, Any, List[float], List[float], float, float]:
    rng = random.Random(seed)
    a_flat = [rng.uniform(-0.15, 0.15) for _ in range(rank * n_embd)]
    b_flat = [rng.uniform(-0.15, 0.15) for _ in range(n_vocab * rank)]
    h = [rng.uniform(-1.0, 1.0) for _ in range(n_embd)]
    base_logits = [rng.uniform(-3.0, 3.0) for _ in range(n_vocab)]
    if HAS_NUMPY:
        mat_a: Any = np.array(a_flat, dtype=np.float32).reshape((rank, n_embd))
        mat_b: Any = np.array(b_flat, dtype=np.float32).reshape((n_vocab, rank))
    else:
        mat_a = (a_flat, (rank, n_embd))
        mat_b = (b_flat, (n_vocab, rank))
    return mat_a, mat_b, h, base_logits, alpha, scale


def run_self_test(dump_test_dir: Optional[str] = None) -> int:
    rank, n_embd, n_vocab = 29, 128, 512
    mat_a, mat_b, h, base_logits, alpha, scale = _make_synthetic_data(
        rank=rank, n_embd=n_embd, n_vocab=n_vocab, alpha=29.0, scale=1.25
    )
    ref_logits = _apply_lora_ref(mat_a, mat_b, h, base_logits, alpha, scale)

    work_dir = dump_test_dir if dump_test_dir else tempfile.mkdtemp(prefix="lhl_selftest_")
    os.makedirs(work_dir, exist_ok=True)
    cleanup = dump_test_dir is None

    try:
        # 1. Synthetic safetensors -> .lhl (FP32 & FP16)
        st_dir = os.path.join(work_dir, "synth_peft")
        os.makedirs(st_dir, exist_ok=True)
        _write_synthetic_safetensors(st_dir, mat_a, mat_b, alpha)

        loaded_a, loaded_b, loaded_alpha = load_from_safetensors(st_dir)
        assert abs(loaded_alpha - alpha) < 1e-6, f"alpha mismatch: {loaded_alpha} vs {alpha}"

        lhl_fp32_path = os.path.join(work_dir, "lora_fp32.lhl")
        lhl_fp16_path = os.path.join(work_dir, "lora_fp16.lhl")
        info_f32 = write_lhl(lhl_fp32_path, loaded_a, loaded_b, loaded_alpha, LHL_DTYPE_F32)
        info_f16 = write_lhl(lhl_fp16_path, loaded_a, loaded_b, loaded_alpha, LHL_DTYPE_F16)

        # Reload and verify FP32 & FP16 numerical accuracy
        meta32, r_a32, r_b32 = read_lhl(lhl_fp32_path)
        meta16, r_a16, r_b16 = read_lhl(lhl_fp16_path)
        assert meta32["rank"] == rank and meta32["n_embd"] == n_embd and meta32["n_vocab"] == n_vocab
        assert meta16["rank"] == rank and meta16["n_embd"] == n_embd and meta16["n_vocab"] == n_vocab

        out_f32 = _apply_lora_ref(r_a32, r_b32, h, base_logits, meta32["alpha"], scale)
        out_f16 = _apply_lora_ref(r_a16, r_b16, h, base_logits, meta16["alpha"], scale)

        max_err_f32 = max(abs(a - b) for a, b in zip(out_f32, ref_logits))
        max_err_f16 = max(abs(a - b) for a, b in zip(out_f16, ref_logits))
        assert max_err_f32 < 1e-6, f"FP32 self-test error too high: {max_err_f32}"
        assert max_err_f16 < 1e-3, f"FP16 self-test error too high: {max_err_f16}"

        # 2. Synthetic GGUF LoRA -> .lhl (FP16)
        gguf_path = os.path.join(work_dir, "synth_lora.gguf")
        _write_synthetic_gguf(gguf_path, mat_a, mat_b, alpha)
        g_a, g_b, g_alpha = load_from_gguf(gguf_path)
        assert abs(g_alpha - alpha) < 1e-6, f"GGUF alpha mismatch: {g_alpha} vs {alpha}"
        lhl_gguf_path = os.path.join(work_dir, "lora_from_gguf_fp16.lhl")
        write_lhl(lhl_gguf_path, g_a, g_b, g_alpha, LHL_DTYPE_F16)
        meta_g, rg_a, rg_b = read_lhl(lhl_gguf_path)
        out_gguf = _apply_lora_ref(rg_a, rg_b, h, base_logits, meta_g["alpha"], scale)
        max_err_gguf = max(abs(a - b) for a, b in zip(out_gguf, ref_logits))
        assert max_err_gguf < 1e-3, f"GGUF->FP16 self-test error too high: {max_err_gguf}"

        # 3. Dump C++ cross-validation I/O fixture if requested
        if dump_test_dir:
            io_path = os.path.join(work_dir, "fixture_io.bin")
            with open(io_path, "wb") as f:
                f.write(struct.pack("<IIf", n_embd, n_vocab, float(scale)))
                f.write(struct.pack(f"<{n_embd}f", *h))
                f.write(struct.pack(f"<{n_vocab}f", *base_logits))
                f.write(struct.pack(f"<{n_vocab}f", *ref_logits))

        # 4. Verify Qwen4-35B-A3B rank=29 FP16 footprint (~13.85 MiB)
        qwen4_fp16_bytes = (29 * 2048 + 248320 * 29) * 2
        qwen4_fp16_mib = qwen4_fp16_bytes / (1024.0 * 1024.0)
        assert 13.84 <= qwen4_fp16_mib <= 13.86, f"Unexpected Qwen4 FP16 MiB: {qwen4_fp16_mib}"

        print(
            f"[PASS] convert_lmhead_lora.py --self-test "
            f"(numpy={'yes' if HAS_NUMPY else 'no'}, "
            f"fp32_max_err={max_err_f32:.2e}, "
            f"fp16_max_err={max_err_f16:.2e}, "
            f"gguf_fp16_max_err={max_err_gguf:.2e}, "
            f"qwen4_r29_fp16={qwen4_fp16_mib:.2f} MiB, "
            f"f32_bytes={info_f32['file_bytes']}, f16_bytes={info_f16['file_bytes']})"
        )
        if dump_test_dir:
            print(f"[INFO] C++ cross-validation fixtures written to: {dump_test_dir}")
        return 0
    finally:
        if cleanup:
            shutil.rmtree(work_dir, ignore_errors=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert HF safetensors or GGUF lm_head LoRA into Strata .lhl binary."
    )
    parser.add_argument(
        "input",
        nargs="?",
        help="Input PEFT directory, .safetensors file, or .gguf LoRA file.",
    )
    parser.add_argument("-o", "--output", help="Output .lhl file path.")
    parser.add_argument(
        "--dtype",
        choices=("fp16", "fp32"),
        default="fp16",
        help="Output weight storage dtype (default: fp16).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Override lora_alpha (default: read from adapter_config.json / GGUF or rank).",
    )
    parser.add_argument("--tensor-a", default=None, help="Explicit tensor name for lora_A.")
    parser.add_argument("--tensor-b", default=None, help="Explicit tensor name for lora_B.")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run synthetic safetensors & GGUF round-trip numerical self-test.",
    )
    parser.add_argument(
        "--dump-test-dir",
        default=None,
        help="Directory to write C++ cross-validation .lhl + fixture_io.bin files.",
    )
    args = parser.parse_args(argv)

    if args.self_test or args.dump_test_dir:
        return run_self_test(dump_test_dir=args.dump_test_dir)

    if not args.input or not args.output:
        parser.error("input and -o/--output are required unless --self-test is specified.")

    in_path = args.input
    if os.path.isfile(in_path) and in_path.lower().endswith(".gguf"):
        mat_a, mat_b, alpha = load_from_gguf(
            in_path,
            alpha_override=args.alpha,
            tensor_a_override=args.tensor_a,
            tensor_b_override=args.tensor_b,
        )
    else:
        mat_a, mat_b, alpha = load_from_safetensors(
            in_path,
            alpha_override=args.alpha,
            tensor_a_override=args.tensor_a,
            tensor_b_override=args.tensor_b,
        )

    out_dtype = LHL_DTYPE_F16 if args.dtype == "fp16" else LHL_DTYPE_F32
    info = write_lhl(args.output, mat_a, mat_b, alpha, out_dtype=out_dtype)
    print(
        f"[OK] Wrote {info['path']} "
        f"(rank={info['rank']}, n_embd={info['n_embd']}, n_vocab={info['n_vocab']}, "
        f"alpha={info['alpha']}, dtype={info['dtype']}, "
        f"payload={info['payload_mib']:.2f} MiB, file={info['file_bytes']} B)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
