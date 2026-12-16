#!/usr/bin/env python3
"""q4_dflash2_convert.py — RadixArk/Qwen4-35B-A3B-Dflash2 BF16 Safetensors -> DF2P v1 / GGUF v3 Q8_0 Converter.

Audited against:
  - `pengin0503/strata` (`rx7800xt-opt`, commit `142cdfe`):
      * `engine/src/core/dflash2.cpp:187-260` (DF2P v1 binary loader & Q8_0/Q4_0 upload tiling)
      * `terminal/tools/dflash2_pack.py:76-186` (reference DF2P v1 packer)
  - `RadixArk/Qwen4-35B-A3B-Dflash2` (`config.json` + 81 BF16 tensors in `model.safetensors`):
      * hidden=2048, layers=5, heads=16, kv_heads=2, head_dim=128, inter=6144, window=2048,
        rope_theta=10000000, eps=1e-6, block=8, conv_group=16, conv_kernel=2, mask_token=248077,
        rank=256, top_k=16, taps=[19,23,27,31,35], vocab=248320.

Outputs:
  - `--format df2p` (default): Native Strata `DF2P` v1 pack (header padded to 4096 B, tensors 256 B aligned).
  - `--format gguf`: Standard GGUF v3 Q8_0 file with `dflash2.*` metadata keys.
  - `--format both`: Writes both `.df2p` and `.gguf`.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

DF2P_MAGIC = b"DF2P"
DF2P_VERSION = 1
HEADER_ALIGN = 4096
TENSOR_ALIGN = 256

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8
GGML_TYPE_F32 = 0
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30

# Default Qwen4-35B-A3B DFlash 2 geometry (RadixArk/Qwen4-35B-A3B-Dflash2)
QWEN4_DF2_DEFAULTS = {
    "hidden": 2048,
    "layers": 5,
    "heads": 16,
    "kv_heads": 2,
    "head_dim": 128,
    "inter": 6144,
    "window": 2048,
    "rope_theta": 10000000.0,
    "eps": 1e-6,
    "block": 8,
    "conv_group": 16,
    "conv_kernel": 2,
    "mask_token": 248077,
    "rank": 256,
    "top_k": 16,
    "taps": "19,23,27,31,35",
    "vocab": 248320,
    "causal": 1,
    "tap_kind": "layer_input",
}


def align_up(n: int, a: int) -> int:
    return (n + a - 1) // a * a


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> uint16 BF16 (preserving NaNs without wrap-around)."""
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    nan_mask = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    bf16 = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    if np.any(nan_mask):
        bf16 = np.where(nan_mask, np.uint16(0x7FC0), bf16)
    return bf16


def quantize_q8_0(arr: np.ndarray) -> bytes:
    """Pack float32 tensor into standard GGML Q8_0 blocks (34 bytes per 32 values: fp16 scale + 32 int8)."""
    x = np.ascontiguousarray(arr, dtype=np.float32)
    if x.size == 0:
        return b""
    if x.ndim == 1:
        rows, cols = 1, x.shape[0]
    else:
        rows, cols = x.shape[0], int(np.prod(x.shape[1:]))
    if cols % 32 != 0:
        raise ValueError(f"Q8_0 requires cols % 32 == 0, got shape {x.shape}")
    max_val = 65504.0 * 127.0
    if not np.all(np.isfinite(x)):
        x = np.nan_to_num(x, nan=0.0, posinf=max_val, neginf=-max_val)
    blocks = x.reshape(rows * (cols // 32), 32)
    amax = np.max(np.abs(blocks), axis=1)
    scales = np.clip(amax / 127.0, 0.0, 65504.0).astype(np.float16)
    scales_f32 = scales.astype(np.float32)
    inv_d = np.divide(1.0, scales_f32, out=np.zeros_like(scales_f32), where=scales_f32 > 0.0)[:, None]
    qs = np.clip(np.rint(blocks * inv_d), -127, 127).astype(np.int8)

    # Interleave 2-byte fp16 scale + 32-byte int8 quants -> 34 bytes/block
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = scales.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def classify_tensor_dtype(name: str, shape: Tuple[int, ...], codebook_dtype: str = "bf16") -> str:
    """Determine target storage dtype matching Strata `dflash2.cpp` expectations."""
    if name.endswith("codebook"):
        return codebook_dtype  # bf16 (default) or q8_0
    if (
        len(shape) == 1
        or "norm" in name
        or "base_kernel" in name
        or "bias" in name
        or (len(shape) >= 2 and shape[-1] % 32 != 0)
    ):
        return "f32"
    return "q8_0"


def encode_tensor(arr: np.ndarray, dtype: str) -> bytes:
    if dtype == "f32":
        return np.ascontiguousarray(arr, dtype=np.float32).tobytes()
    if dtype == "bf16":
        return f32_to_bf16_u16(arr).tobytes()
    if dtype == "q8_0":
        return quantize_q8_0(arr)
    raise ValueError(f"Unsupported dtype: {dtype}")


def load_hf_config(model_dir: Path) -> Dict[str, object]:
    cfg = dict(QWEN4_DF2_DEFAULTS)
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        return cfg
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    dflash = raw.get("dflash_config", raw)
    mapping = {
        "hidden_size": "hidden",
        "num_hidden_layers": "layers",
        "num_attention_heads": "heads",
        "num_key_value_heads": "kv_heads",
        "head_dim": "head_dim",
        "intermediate_size": "inter",
        "sliding_window": "window",
        "rope_theta": "rope_theta",
        "rms_norm_eps": "eps",
        "block_size": "block",
        "vocab_size": "vocab",
        "mask_token_id": "mask_token",
    }
    for src_k, dst_k in mapping.items():
        if src_k in raw and raw[src_k] is not None:
            cfg[dst_k] = raw[src_k]
        elif src_k in dflash and dflash[src_k] is not None:
            cfg[dst_k] = dflash[src_k]
    taps = dflash.get("target_layer_ids") or raw.get("target_layer_ids")
    if isinstance(taps, list) and taps:
        cfg["taps"] = ",".join(str(int(x)) for x in taps)
    return cfg


def write_df2p(
    out_path: Path,
    cfg: Dict[str, object],
    tensors: Sequence[Tuple[str, str, Tuple[int, ...], bytes]],
) -> int:
    """Write Strata native DF2P v1 pack (4096 B padded header, 256 B aligned tensor blobs)."""
    lines: List[str] = []
    for k, v in cfg.items():
        lines.append(f"cfg {k} {v}")

    offsets: List[int] = []
    cur = 0
    for name, dtype, shape, blob in tensors:
        cur = align_up(cur, TENSOR_ALIGN)
        offsets.append(cur)
        rows = shape[0] if len(shape) >= 2 else 1
        cols = int(np.prod(shape[1:])) if len(shape) >= 2 else (shape[0] if len(shape) == 1 else 1)
        lines.append(f"t {name} {dtype} {rows} {cols} {cur} {len(blob)}")
        cur += len(blob)
    lines.append("end\n")

    index_bytes = "\n".join(lines).encode("utf-8")
    total_hdr = align_up(12 + len(index_bytes), HEADER_ALIGN)
    pad_len = total_hdr - (12 + len(index_bytes))
    index_padded = index_bytes + (b" " * pad_len)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(DF2P_MAGIC)
            f.write(struct.pack("<II", DF2P_VERSION, len(index_padded)))
            f.write(index_padded)
            data_start = f.tell()
            assert data_start == total_hdr
            for (_, _, _, blob), off in zip(tensors, offsets):
                target = data_start + off
                pos = f.tell()
                if pos < target:
                    f.write(b"\x00" * (target - pos))
                f.write(blob)
            final_size = f.tell()
        tmp.replace(out_path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return final_size


def read_df2p_header(path: Path) -> Tuple[Dict[str, str], List[dict], int]:
    """Validate and parse a DF2P v1 file header."""
    with open(path, "rb") as f:
        hdr = f.read(12)
        if len(hdr) != 12 or hdr[:4] != DF2P_MAGIC:
            raise ValueError(f"{path}: invalid DF2P magic")
        ver, idx_len = struct.unpack("<II", hdr[4:12])
        if ver != DF2P_VERSION:
            raise ValueError(f"{path}: unsupported DF2P version {ver}")
        if (12 + idx_len) % HEADER_ALIGN != 0:
            raise ValueError(f"{path}: unaligned header size {12 + idx_len}")
        idx_text = f.read(idx_len).decode("utf-8").strip()
    cfg: Dict[str, str] = {}
    tmeta: List[dict] = []
    for line in idx_text.splitlines():
        parts = line.strip().split()
        if not parts or parts[0] == "end":
            continue
        if parts[0] == "cfg" and len(parts) >= 3:
            cfg[parts[1]] = parts[2]
        elif parts[0] == "t" and len(parts) == 7:
            tmeta.append({
                "name": parts[1],
                "dtype": parts[2],
                "rows": int(parts[3]),
                "cols": int(parts[4]),
                "offset": int(parts[5]),
                "bytes": int(parts[6]),
            })
    return cfg, tmeta, 12 + idx_len


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_gguf(
    out_path: Path,
    cfg: Dict[str, object],
    tensors: Sequence[Tuple[str, str, Tuple[int, ...], bytes]],
) -> int:
    """Write standard GGUF v3 Q8_0 file with `dflash2.*` metadata keys."""
    kv_entries: List[bytes] = []
    for k, v in cfg.items():
        key = _gguf_str(f"dflash2.{k}")
        if isinstance(v, float):
            kv_entries.append(key + struct.pack("<If", GGUF_TYPE_FLOAT32, v))
        elif isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 0xFFFFFFFF:
            kv_entries.append(key + struct.pack("<II", GGUF_TYPE_UINT32, v))
        else:
            kv_entries.append(key + struct.pack("<I", GGUF_TYPE_STRING) + _gguf_str(str(v)))

    dtype_map = {"f32": GGML_TYPE_F32, "q8_0": GGML_TYPE_Q8_0, "bf16": GGML_TYPE_BF16}
    offsets: List[int] = []
    cur = 0
    t_info_chunks: List[bytes] = []
    for name, dtype, shape, blob in tensors:
        cur = align_up(cur, 32)
        offsets.append(cur)
        # GGUF stores dimensions in reverse (ne0 = innermost cols, ne1 = rows)
        dims = tuple(int(d) for d in reversed(shape))
        chunk = (
            _gguf_str(name)
            + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, dtype_map[dtype], cur)
        )
        t_info_chunks.append(chunk)
        cur += len(blob)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(GGUF_MAGIC)
            f.write(struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kv_entries)))
            for kv in kv_entries:
                f.write(kv)
            for ti in t_info_chunks:
                f.write(ti)
            data_start = align_up(f.tell(), 32)
            if f.tell() < data_start:
                f.write(b"\x00" * (data_start - f.tell()))
            for (_, _, _, blob), off in zip(tensors, offsets):
                target = data_start + off
                if f.tell() < target:
                    f.write(b"\x00" * (target - f.tell()))
                f.write(blob)
            final_size = f.tell()
        tmp.replace(out_path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return final_size


def _load_safetensors_numpy(sf: Path) -> Dict[str, np.ndarray]:
    """Dependency-free safetensors reader supporting BF16, F16, F32, F64."""
    weights: Dict[str, np.ndarray] = {}
    with sf.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            dt = meta["dtype"]
            shape = tuple(int(x) for x in meta["shape"])
            off0, off1 = meta["data_offsets"]
            f.seek(data_base + off0)
            raw = f.read(off1 - off0)
            if dt == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2")
                u32 = u16.astype(np.uint32) << np.uint32(16)
                arr = u32.view(np.float32).reshape(shape).copy()
            elif dt == "F16":
                arr = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape).copy()
            elif dt == "F32":
                arr = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
            elif dt == "F64":
                arr = np.frombuffer(raw, dtype="<f8").astype(np.float32).reshape(shape).copy()
            else:
                raise ValueError(f"Unsupported safetensors dtype {dt} for tensor {k}")
            weights[k] = arr
    return weights


def load_safetensors_dir(model_dir: Path) -> Dict[str, np.ndarray]:
    """Load all safetensors shards from model_dir as float32 numpy arrays."""
    st_files = sorted(model_dir.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

    try:
        from safetensors import safe_open
        use_st = True
    except ImportError:
        use_st = False

    weights: Dict[str, np.ndarray] = {}
    for sf in st_files:
        if use_st:
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in f.keys():
                    t = f.get_tensor(k)
                    weights[k] = t.float().numpy()
        else:
            weights.update(_load_safetensors_numpy(sf))
    return weights


def run_self_test() -> None:
    import tempfile

    rng = np.random.default_rng(42)
    synth = {
        "fc.weight": rng.standard_normal((64, 128), dtype=np.float32),
        "hidden_norm.weight": rng.standard_normal((64,), dtype=np.float32),
        "candidate_selector.predecessor_codebook": rng.standard_normal((128, 32), dtype=np.float32),
    }
    packed: List[Tuple[str, str, Tuple[int, ...], bytes]] = []
    for name, arr in synth.items():
        dt = classify_tensor_dtype(name, arr.shape)
        packed.append((name, dt, arr.shape, encode_tensor(arr, dt)))

    with tempfile.TemporaryDirectory() as td:
        p_df2p = Path(td) / "test.df2p"
        p_gguf = Path(td) / "test.gguf"
        sz_df2p = write_df2p(p_df2p, QWEN4_DF2_DEFAULTS, packed)
        cfg, tmeta, hdr_end = read_df2p_header(p_df2p)
        assert cfg["hidden"] == "2048" and cfg["heads"] == "16" and cfg["kv_heads"] == "2"
        assert cfg["taps"] == "19,23,27,31,35"
        assert len(tmeta) == 3 and hdr_end % HEADER_ALIGN == 0
        assert tmeta[0]["dtype"] == "q8_0" and tmeta[0]["bytes"] == (64 * 128 // 32) * 34
        sz_gguf = write_gguf(p_gguf, QWEN4_DF2_DEFAULTS, packed)
        assert p_gguf.read_bytes()[:4] == GGUF_MAGIC and sz_gguf > 0
        print(
            f"[PASS] q4_dflash2_convert self-test passed "
            f"(DF2P={sz_df2p:,} B, GGUF={sz_gguf:,} B, Q8_0 block math verified)."
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Convert RadixArk/Qwen4-35B-A3B-Dflash2 safetensors to DF2P v1 / GGUF Q8_0.")
    ap.add_argument("--input-dir", type=Path, help="Local directory containing RadixArk/Qwen4-35B-A3B-Dflash2 files")
    ap.add_argument("--out", type=Path, help="Output file path (base stem used when --format both)")
    ap.add_argument("--format", choices=["df2p", "gguf", "both"], default="df2p")
    ap.add_argument("--codebook-dtype", choices=["bf16", "q8_0"], default="bf16")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic roundtrip self-test without real weights")
    args = ap.parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0
    if not args.input_dir or not args.out:
        ap.error("--input-dir and --out are required unless --self-test is passed")

    cfg = load_hf_config(args.input_dir)
    raw_weights = load_safetensors_dir(args.input_dir)
    packed: List[Tuple[str, str, Tuple[int, ...], bytes]] = []
    for name in sorted(raw_weights.keys()):
        arr = raw_weights[name]
        dt = classify_tensor_dtype(name, arr.shape, codebook_dtype=args.codebook_dtype)
        packed.append((name, dt, arr.shape, encode_tensor(arr, dt)))

    if args.format in ("df2p", "both"):
        p = args.out if args.format == "df2p" else args.out.with_suffix(".df2p")
        sz = write_df2p(p, cfg, packed)
        read_df2p_header(p)
        print(f"[OK] Wrote DF2P v1: {p} ({sz / (1024**2):.2f} MiB, {len(packed)} tensors)")
    if args.format in ("gguf", "both"):
        p = args.out if args.format == "gguf" else args.out.with_suffix(".gguf")
        sz = write_gguf(p, cfg, packed)
        print(f"[OK] Wrote GGUF v3: {p} ({sz / (1024**2):.2f} MiB, {len(packed)} tensors)")
    return 0


if __name__ == "__main__":
    sys.exit(main())