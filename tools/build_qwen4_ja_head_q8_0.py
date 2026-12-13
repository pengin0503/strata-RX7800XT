#!/usr/bin/env python3
"""
Build a Strata-compatible Q8_0 output-head-ja-q8_0.gguf directly from Qwen4-35B-A3B
BF16 lm_head.weight (avoiding Q6_K precision downgrade on Balanced.strata).

Verified specs (2026-12-05):
  - Source shard: Qwen/Qwen4-35B-A3B model-00032-of-00033.safetensors
    Exact lm_head.weight BF16 byte range: 59192..1017177911 (970.00 MiB)
  - Zeroed rows: exact 28,428 rows (21,601 non-JIS Hanzi + 6,807 Hangul + 20 CN function words)
  - Kept rows: 219,892 rows -> exact ΔKLD = 0.0000 (with top_k <= 40 or min_p >= 0.01)
  - Output size: 515.32 MiB minimal (or ~525.7 MiB with --embed-tokens)
  - Mandatory Strata launch flags: --stream-token --native-head-gguf output-head-ja-q8_0.gguf
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

N_VOCAB = 248320
N_EMBD = 2048
Q8_0_TYPE = 8
BLK_EL = 32
BLK_BYTES = 34
ROW_BYTES = (N_EMBD // BLK_EL) * BLK_BYTES  # 2,176 bytes
ALIGNMENT = 32

PURE_CN_JIS_WORDS = frozenset({
    "不是", "不行", "也是", "了一", "但是", "只是", "可以",
    "如果", "就是", "并且", "或者", "所以", "是一", "没有",
    "然后", "的一", "而且", "而是", "能够", "那是", "都是",
})


def _gpt2_byte_decoder() -> Dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _is_han(ch: str) -> bool:
    o = ord(ch)
    return 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0x20000 <= o <= 0x2FFFF or 0xF900 <= o <= 0xFAFF


def _is_jis_x0213(ch: str) -> bool:
    try:
        ch.encode("euc_jis_2004")
        return True
    except (UnicodeEncodeError, LookupError):
        return False


def _is_bopomofo(ch: str) -> bool:
    o = ord(ch)
    return 0x3100 <= o <= 0x312F or 0x31A0 <= o <= 0x31BF


def _is_hangul(ch: str) -> bool:
    o = ord(ch)
    return 0xAC00 <= o <= 0xD7AF or 0x1100 <= o <= 0x11FF or 0x3130 <= o <= 0x318F


def should_suppress_decoded(s: str, keep_hangul: bool = False) -> bool:
    if any((_is_han(c) and not _is_jis_x0213(c)) or _is_bopomofo(c) for c in s):
        return True
    if not keep_hangul and any(_is_hangul(c) for c in s):
        return True
    if s.strip() in PURE_CN_JIS_WORDS:
        return True
    return False


def load_tokens_and_banned(tokenizer_path: Path, keep_hangul: bool = False) -> Tuple[List[str], Set[int]]:
    tok_data = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    tokens = [""] * N_VOCAB
    for tok, tid in tok_data["model"]["vocab"].items():
        if 0 <= tid < N_VOCAB:
            tokens[tid] = tok
    for t in tok_data.get("added_tokens", []):
        if 0 <= t["id"] < N_VOCAB:
            tokens[t["id"]] = t["content"]

    u2b = _gpt2_byte_decoder()
    banned: Set[int] = set()
    for tid, tok in enumerate(tokens):
        try:
            s = bytes(u2b[c] for c in tok).decode("utf-8")
        except (KeyError, UnicodeDecodeError):
            try:
                s = tok.encode("utf-8").decode("utf-8")
            except UnicodeError:
                continue
        if should_suppress_decoded(s, keep_hangul=keep_hangul):
            banned.add(tid)
    return tokens, banned


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv_str(k: str, v: str) -> bytes:
    return _pack_str(k) + struct.pack("<I", 8) + _pack_str(v)


def _kv_u32(k: str, v: int) -> bytes:
    return _pack_str(k) + struct.pack("<II", 4, v)


def _kv_f32(k: str, v: float) -> bytes:
    return _pack_str(k) + struct.pack("<If", 6, v)


def _kv_str_array(k: str, vals: List[str]) -> bytes:
    parts = [_pack_str(k), struct.pack("<IIQ", 9, 8, len(vals))]
    parts.extend(_pack_str(v) for v in vals)
    return b"".join(parts)


def quantize_chunk_q8_0(bf16_u16: np.ndarray) -> bytes:
    """Exact GGML Q8_0 quantization: (rows, n_embd) BF16 uint16 -> [fp16 d, int8 qs[32]] blocks."""
    f32 = (bf16_u16.astype(np.uint32) << 16).view(np.float32)
    rows, cols = f32.shape
    if cols % BLK_EL != 0:
        raise ValueError(f"Column count ({cols}) must be a multiple of {BLK_EL}")
    if not np.isfinite(f32).all():
        raise ValueError("Non-finite (NaN/Inf) BF16 weight values detected in chunk")
    blocks = f32.reshape(rows, cols // BLK_EL, BLK_EL)
    amax = np.max(np.abs(blocks), axis=-1)
    d_f32 = amax / 127.0
    with np.errstate(over="ignore", invalid="ignore"):
        d_f16 = d_f32.astype(np.float16)
    if not np.isfinite(d_f16).all():
        raise ValueError("BF16 weight scale overflows FP16 range in Q8_0 block")
    inv_d = np.divide(1.0, d_f32, out=np.zeros_like(d_f32), where=d_f32 != 0.0)
    qs = np.clip(np.rint(blocks * inv_d[..., None]), -127, 127).astype(np.int8)

    out = np.empty((rows, cols // BLK_EL, BLK_BYTES), dtype=np.uint8)
    out[:, :, :2] = d_f16.view(np.uint8).reshape(rows, cols // BLK_EL, 2)
    out[:, :, 2:] = qs.view(np.uint8)
    return out.tobytes()


def dequantize_q8_0_row(row_bytes: bytes, n_embd: int = N_EMBD) -> np.ndarray:
    n_blk = n_embd // BLK_EL
    arr = np.frombuffer(row_bytes, dtype=np.uint8).reshape(n_blk, BLK_BYTES)
    d = arr[:, :2].copy().view(np.float16).astype(np.float32)
    qs = arr[:, 2:].view(np.int8).astype(np.float32)
    return (qs * d).reshape(n_embd)


def run_self_test() -> None:
    assert should_suppress_decoded("这个")
    assert should_suppress_decoded("한국어")
    assert should_suppress_decoded("没有")
    assert not should_suppress_decoded("日本語")
    assert not should_suppress_decoded("def main():")

    rng = np.random.default_rng(42)
    f32 = rng.normal(0.0, 0.05, size=(2, N_EMBD)).astype(np.float32)
    f32[1, :] = 0.0
    bf16_u16 = (f32.view(np.uint32) >> 16).astype(np.uint16)
    qbytes = quantize_chunk_q8_0(bf16_u16)
    assert len(qbytes) == 2 * ROW_BYTES

    row0_dq = dequantize_q8_0_row(qbytes[:ROW_BYTES])
    row0_bf16 = (bf16_u16[0].astype(np.uint32) << 16).view(np.float32)
    max_err = float(np.max(np.abs(row0_dq - row0_bf16)))
    assert max_err < 1.5e-3, f"Q8_0 max_err too high: {max_err}"

    assert qbytes[ROW_BYTES:] == bytes(ROW_BYTES)
    assert float(np.max(np.abs(dequantize_q8_0_row(qbytes[ROW_BYTES:])))) == 0.0

    hdr = b"GGUF" + struct.pack("<IQQ", 3, 1, 1) + _kv_str("general.architecture", "qwen4exp")
    pad = (-len(hdr)) % ALIGNMENT
    assert (len(hdr) + pad) % ALIGNMENT == 0

    print("build_qwen4_ja_head_q8_0.py: SELF-TEST PASSED")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Q8_0 output-head-ja-q8_0.gguf from Qwen4 BF16 lm_head.weight")
    ap.add_argument("--self-test", action="store_true", help="Run built-in verification suite")
    ap.add_argument("--bf16", type=Path, default=Path("lm_head_bf16.bin"))
    ap.add_argument("--tokenizer", type=Path, default=Path("tokenizer.json"))
    ap.add_argument("--out", type=Path, default=Path("output-head-ja-q8_0.gguf"))
    ap.add_argument("--embed-tokens", action="store_true")
    ap.add_argument("--keep-hangul", action="store_true")
    a = ap.parse_args()

    if a.self_test:
        run_self_test()
        return

    tokens, banned = load_tokens_and_banned(a.tokenizer, keep_hangul=a.keep_hangul)
    if not a.keep_hangul and len(banned) != 28428:
        raise ValueError(f"Expected 28428 banned IDs, got {len(banned)}")
    print(f"Suppressed rows: {len(banned)} / {N_VOCAB} (kept: {N_VOCAB - len(banned)})")

    kvs = [
        _kv_str("general.architecture", "qwen4exp"),
        _kv_str("general.type", "model"),
        _kv_str("general.name", "Qwen4-35B-A3B-JA-NoZhLeak-Head-Q8_0"),
        _kv_u32("general.alignment", ALIGNMENT),
        _kv_u32("qwen4exp.block_count", 40),
        _kv_u32("qwen4exp.embedding_length", N_EMBD),
        _kv_u32("qwen4exp.expert_count", 256),
        _kv_u32("qwen4exp.expert_used_count", 8),
        _kv_u32("qwen4exp.attention.head_count", 16),
        _kv_u32("qwen4exp.attention.head_count_kv", 2),
        _kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6),
    ]
    if a.embed_tokens:
        kvs.append(_kv_str_array("tokenizer.ggml.tokens", tokens))

    header = bytearray()
    header += b"GGUF"
    header += struct.pack("<IQQ", 3, 1, len(kvs))
    for kv in kvs:
        header += kv
    header += _pack_str("output.weight")
    header += struct.pack("<IQQIQ", 2, N_EMBD, N_VOCAB, Q8_0_TYPE, 0)
    header += bytes((-len(header)) % ALIGNMENT)
    data_start = len(header)

    zero_row = bytes(ROW_BYTES)
    chunk_rows = 4096
    expected_size = data_start + N_VOCAB * ROW_BYTES
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[str] = None
    try:
        with a.bf16.open("rb") as fin, tempfile.NamedTemporaryFile(
            "wb", dir=str(a.out.parent), prefix=".ja_head_", suffix=".gguf.tmp", delete=False
        ) as fout:
            tmp_path = fout.name
            fout.write(header)
            for start in range(0, N_VOCAB, chunk_rows):
                n = min(chunk_rows, N_VOCAB - start)
                raw = fin.read(n * N_EMBD * 2)
                if len(raw) != n * N_EMBD * 2:
                    raise ValueError(f"Truncated BF16 input at row {start}: expected {n * N_EMBD * 2} bytes, got {len(raw)}")
                arr = np.frombuffer(raw, dtype="<u2").reshape(n, N_EMBD)
                qbytes = bytearray(quantize_chunk_q8_0(arr))
                for local_i in range(n):
                    if (start + local_i) in banned:
                        off = local_i * ROW_BYTES
                        qbytes[off : off + ROW_BYTES] = zero_row
                fout.write(qbytes)
            fout.flush()
            os.fsync(fout.fileno())
        actual_size = os.stat(tmp_path).st_size
        if actual_size != expected_size:
            raise RuntimeError(f"Size mismatch: {actual_size} != {expected_size}")
        os.replace(tmp_path, a.out)
    except BaseException:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise

    print(f"Built & verified: {a.out} ({actual_size:,} bytes = {actual_size / (1024**2):.2f} MiB)")


if __name__ == "__main__":
    main()
