#!/usr/bin/env python3
"""
patch_qwen4_ja_nozhleak.py — Exact w=0 (0x00) Japanese NoZhLeak audit & GGUF output.weight patcher.

Implements the mathematically safe exact-zero method (mattyatea/Qwen4-35B-A3B-UD-IQ4_XS-JA-NoZhLeak-GGUF):
  - Never adds negative vectors (which cause sign-flip Hangul leakage 2/24 -> 23/24).
  - Identifies token IDs in `tokenizer.ggml.tokens` whose decoded text contains:
      1. Non-JIS-X-0213 / Simplified-Chinese-only CJK ideographs (checked via cp932 / shift_jisx0213),
      2. Hangul syllables/jamo (U+1100..U+11FF, U+3130..U+318F, U+AC00..U+D7AF),
      3. Pure Chinese function words (e.g., 的, 了, 是, 在, 我, 有, 和, 就, 不, 人, 都, 一, 一个, 上, 也, 很, 到, 说, 要, 去, 你, 会, 着, 没有, 看, 好, 自己, 这).
  - Strictly preserves ASCII, programming symbols, Hiragana, Katakana, JIS X 0213 Kanji, and special tokens.
  - Default mode is `--dry-run`: writes a JSON audit report without touching any model file.
  - With `--apply`, creates a non-destructive copy at `--output` and zeroes the exact row byte ranges
    of `output.weight` (supports F16, BF16, F32, Q8_0, Q6_K, Q5_K, Q4_K, Q4_0 block layouts).

Usage:
  python tools/patch_qwen4_ja_nozhleak.py --input Qwen4-35B-A3B-UD-IQ4_XS.gguf --report audit.json
  python tools/patch_qwen4_ja_nozhleak.py --input Qwen4.gguf --output Qwen4-NoZhLeak.gguf --apply
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

GGUF_MAGIC = b"GGUF"

# GGML tensor type -> (block_elements, block_bytes)
GGML_TYPE_INFO: Dict[int, Tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    30: (1, 2),     # BF16
}

# Pure Simplified Chinese function tokens that never appear standalone in natural Japanese prose
PURE_ZH_FUNCTION_WORDS = {
    "的", "了", "着", "吗", "呢", "吧", "啊", "哦", "嗯", "啥",
    "这", "那", "哪", "谁", "怎么", "什么", "为什么", "因为", "所以", "但是",
    "没有", "不是", "可以", "我们", "你们", "他们", "她们", "它们", "自己", "一个",
    "如果", "虽然", "而且", "或者", "已经", "非常", "真的", "应该", "需要", "还是",
}


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=str(path.parent), delete=False) as f:
            tmp_path = f.name
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def is_hangul(ch: str) -> bool:
    cp = ord(ch)
    return (0xAC00 <= cp <= 0xD7AF) or (0x1100 <= cp <= 0x11FF) or (0x3130 <= cp <= 0x318F)


def is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF)


def in_jis_x_0213(ch: str) -> bool:
    for enc in ("shift_jisx0213", "euc_jisx0213", "cp932"):
        try:
            ch.encode(enc)
            return True
        except (UnicodeEncodeError, LookupError):
            continue
    return False


def classify_token(tok: str) -> Optional[str]:
    """Return ban category ('hangul', 'non_jis_cjk', 'zh_func') or None to keep."""
    if not tok or (tok.startswith("<|") and tok.endswith("|>")):
        return None
    # Decode common BPE space marker if present
    cleaned = tok.replace("\u0120", " ").replace("\u2581", " ").strip()
    if not cleaned:
        return None
    # Preserve pure ASCII / code tokens unconditionally
    if all(ord(c) < 128 for c in cleaned):
        return None
    for ch in cleaned:
        if is_hangul(ch):
            return "hangul"
    if cleaned in PURE_ZH_FUNCTION_WORDS:
        return "zh_func"
    for ch in cleaned:
        if is_cjk(ch) and not in_jis_x_0213(ch):
            return "non_jis_cjk"
    return None


def _read_exact(f, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF: expected {n} bytes, got {len(buf)}")
    return buf


def _read_u32(f) -> int:
    return struct.unpack("<I", _read_exact(f, 4))[0]


def _read_u64(f) -> int:
    return struct.unpack("<Q", _read_exact(f, 8))[0]


def _read_str(f) -> str:
    n = _read_u64(f)
    return _read_exact(f, n).decode("utf-8", errors="replace")


def _skip_value(f, vtype: int) -> None:
    fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vtype in fixed:
        f.seek(fixed[vtype], os.SEEK_CUR)
    elif vtype == 8:
        n = _read_u64(f)
        f.seek(n, os.SEEK_CUR)
    elif vtype == 9:
        elem_type = _read_u32(f)
        count = _read_u64(f)
        if elem_type in fixed:
            f.seek(fixed[elem_type] * count, os.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_value(f, elem_type)
    else:
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def inspect_gguf(path: Path) -> Tuple[List[str], Dict[str, dict], int]:
    """Read tokenizer.ggml.tokens and tensor headers from a GGUF v2/v3 file."""
    tokens: List[str] = []
    tensors: Dict[str, dict] = {}
    alignment = 32

    with path.open("rb") as f:
        if f.read(4) != GGUF_MAGIC:
            raise ValueError(f"{path} is not a valid GGUF file")
        version = _read_u32(f)
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version: {version}")
        n_tensors = _read_u64(f)
        n_kv = _read_u64(f)

        for _ in range(n_kv):
            key = _read_str(f)
            vtype = _read_u32(f)
            if key == "general.alignment" and vtype == 4:
                alignment = _read_u32(f)
                if alignment == 0:
                    raise ValueError("general.alignment must be > 0")
            elif key == "tokenizer.ggml.tokens" and vtype == 9:
                elem_type = _read_u32(f)
                count = _read_u64(f)
                if elem_type != 8:
                    raise ValueError("tokenizer.ggml.tokens is not a string array")
                tokens = [_read_str(f) for _ in range(count)]
            else:
                _skip_value(f, vtype)

        for _ in range(n_tensors):
            name = _read_str(f)
            n_dims = _read_u32(f)
            dims = [_read_u64(f) for _ in range(n_dims)]
            ttype = _read_u32(f)
            offset = _read_u64(f)
            tensors[name] = {"dims": dims, "type": ttype, "offset": offset}

        pos = f.tell()
        data_offset = (pos + alignment - 1) // alignment * alignment

    return tokens, tensors, data_offset


def main() -> int:
    ap = argparse.ArgumentParser(description="Exact w=0 NoZhLeak GGUF output.weight patcher for Qwen4-35B-A3B")
    ap.add_argument("--input", required=True, type=Path, help="Source GGUF model path")
    ap.add_argument("--output", type=Path, default=None, help="Destination patched GGUF path (required with --apply)")
    ap.add_argument("--report", type=Path, default=None, help="Optional JSON audit report path")
    ap.add_argument("--apply", action="store_true", help="Write patched copy (default is --dry-run)")
    args = ap.parse_args()

    tokens, tensors, data_offset = inspect_gguf(args.input)
    if not tokens:
        raise RuntimeError("tokenizer.ggml.tokens not found in GGUF")
    if "output.weight" not in tensors:
        raise RuntimeError("output.weight tensor not found in GGUF")

    out_meta = tensors["output.weight"]
    dims = out_meta["dims"]
    ttype = out_meta["type"]
    if len(dims) != 2:
        raise RuntimeError(f"Expected 2D output.weight, got dims={dims}")
    n_embd, n_vocab = int(dims[0]), int(dims[1])
    if n_embd <= 0 or n_vocab <= 0:
        raise ValueError(f"Invalid output.weight dims: n_embd={n_embd}, n_vocab={n_vocab}")
    if n_vocab != len(tokens):
        print(f"Warning: output.weight vocab ({n_vocab}) != tokenizer tokens ({len(tokens)})", file=sys.stderr)

    counts = {"hangul": 0, "non_jis_cjk": 0, "zh_func": 0}
    zero_ids: List[int] = []
    for idx, tok in enumerate(tokens[:n_vocab]):
        cat = classify_token(tok)
        if cat is not None:
            counts[cat] += 1
            zero_ids.append(idx)

    summary = {
        "input": str(args.input),
        "n_vocab": n_vocab,
        "n_embd": n_embd,
        "output_weight_type": ttype,
        "total_zeroed_rows": len(zero_ids),
        "breakdown": counts,
        "recommended_sampling": {"top_k": 20, "min_p": 0.01},
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.report:
        _atomic_write_text(
            args.report,
            json.dumps({**summary, "sample_zero_ids": zero_ids[:64]}, indent=2, ensure_ascii=False),
        )

    if not args.apply:
        print("Dry-run complete. Re-run with --apply --output <dest.gguf> to write a patched copy.")
        return 0

    if args.output is None or args.output.resolve() == args.input.resolve():
        raise ValueError("--output must point to a distinct destination path when --apply is set")
    if ttype not in GGML_TYPE_INFO:
        raise ValueError(f"Unsupported output.weight GGML type {ttype} for row-wise zeroing")

    blk_elems, blk_bytes = GGML_TYPE_INFO[ttype]
    if n_embd % blk_elems != 0:
        raise ValueError(f"n_embd ({n_embd}) not divisible by block size ({blk_elems})")
    row_bytes = (n_embd // blk_elems) * blk_bytes
    base_offset = data_offset + int(out_meta["offset"])
    required_end = base_offset + n_vocab * row_bytes
    input_size = args.input.stat().st_size
    if required_end > input_size:
        raise ValueError(f"output.weight range ({required_end}) exceeds file size ({input_size})")
    zero_row = bytes(row_bytes)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Copying {args.input} -> {args.output} ...")
    tmp_path: Optional[str] = None
    try:
        # Use copyfile into a fresh writable temp file so read-only NVMe source bits do not block r+b patching.
        with tempfile.NamedTemporaryFile(dir=str(args.output.parent), prefix=".nozhleak_", suffix=".gguf.tmp", delete=False) as tf:
            tmp_path = tf.name
        shutil.copyfile(args.input, tmp_path)
        with open(tmp_path, "r+b") as f:
            for row_id in zero_ids:
                f.seek(base_offset + row_id * row_bytes)
                f.write(zero_row)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, args.output)
    except BaseException:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise
    print(f"Patched {len(zero_ids)} rows ({len(zero_ids) * row_bytes / (1024*1024):.2f} MiB) to exact 0x00.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
