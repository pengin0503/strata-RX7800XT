#!/usr/bin/env python3
"""
tools/build_ja_soft_bias_table.py
PR #14 Package F1: Vocabulary classifier & table builder for Code-Block-Exempt
Japanese Soft logit_bias Guard (engine/include/strata/core/ja_soft_guard.hpp).

Standard-library only (Python 3.8+).
Reads either a GGUF file (v2/v3 metadata `tokenizer.ggml.tokens` without loading weights)
or a Hugging Face `tokenizer.json`, classifies non-JIS Simplified Chinese, Hangul, and
Cyrillic token IDs with zero false positives on JIS kanji / kana / ASCII code tokens,
and emits:
  1. `ja_soft_guard.hpp` JSON table (--out-json)
  2. `ja_soft_guard.hpp` binary "JASG" v1 table (--out-bin)
  3. Strata native `logit_bias` string `id:val,id:val` (--out-logit-bias)

Usage:
  python3 build_ja_soft_bias_table.py --self-test
  python3 build_ja_soft_bias_table.py --input model.gguf --penalty -3.5 \\
      --out-json ja_soft.json --out-bin ja_soft.jasg --out-logit-bias ja_soft.bias
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import tempfile
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

DEFAULT_PENALTY = -3.5
MIN_ALLOWED_PENALTY = -50.0  # Soft penalty only; never hard-ban (-100)

# GGUF metadata value type IDs (llama.cpp GGUF v2/v3 specification)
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

_GGUF_SCALAR_SIZES: Dict[int, int] = {
    GGUF_TYPE_UINT8: 1,
    GGUF_TYPE_INT8: 1,
    GGUF_TYPE_UINT16: 2,
    GGUF_TYPE_INT16: 2,
    GGUF_TYPE_UINT32: 4,
    GGUF_TYPE_INT32: 4,
    GGUF_TYPE_FLOAT32: 4,
    GGUF_TYPE_BOOL: 1,
    GGUF_TYPE_UINT64: 8,
    GGUF_TYPE_INT64: 8,
    GGUF_TYPE_FLOAT64: 8,
}


# -----------------------------------------------------------------------------
# GPT-2 / Qwen / Llama-3 Byte-Level BPE unicode <-> raw byte decoder
# -----------------------------------------------------------------------------
def _build_gpt2_byte_decoder() -> Dict[str, int]:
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


_GPT2_UNICODE_TO_BYTE = _build_gpt2_byte_decoder()
_GPT2_BYTE_TO_UNICODE = {b: ch for ch, b in _GPT2_UNICODE_TO_BYTE.items()}


def decode_byte_level_bpe(token: str) -> Optional[str]:
    """Converts a GPT-2 / Qwen byte-level BPE token string into valid UTF-8 text.

    Returns None if the token represents an incomplete/invalid UTF-8 byte fragment
    (so byte fragments are never falsely penalized).
    """
    if not token:
        return ""
    # Lone surrogates from surrogateescape represent invalid UTF-8 fragments -> exempt.
    if any(0xD800 <= ord(ch) <= 0xDFFF for ch in token):
        return None
    # If all chars exist in GPT-2 byte alphabet, reconstruct raw bytes and decode UTF-8.
    try:
        raw = bytes(_GPT2_UNICODE_TO_BYTE[ch] for ch in token)
    except KeyError:
        # Already native UTF-8 (e.g. SentencePiece or direct Unicode token)
        return token
    try:
        return raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return None


def encode_byte_level_bpe(text: str) -> str:
    """Encodes UTF-8 text into GPT-2 / Qwen byte-level BPE representation (for tests)."""
    return "".join(_GPT2_BYTE_TO_UNICODE[b] for b in text.encode("utf-8"))


# -----------------------------------------------------------------------------
# Unicode & JIS X 0208 / JIS X 0213 / CP932 Script Classification
# -----------------------------------------------------------------------------
@lru_cache(maxsize=65536)
def is_in_jis(cp: int) -> bool:
    ch = chr(cp)
    for enc in ("cp932", "euc_jp", "euc_jis_2004"):
        try:
            ch.encode(enc)
            return True
        except UnicodeEncodeError:
            pass
    return False


def is_cjk_ideograph(cp: int) -> bool:
    return (
        (0x4E00 <= cp <= 0x9FFF)       # CJK Unified Ideographs
        or (0x3400 <= cp <= 0x4DBF)    # CJK Extension A
        or (0x20000 <= cp <= 0x323AF)  # CJK Extensions B..I
    )


def is_hangul(cp: int) -> bool:
    return (
        (0xAC00 <= cp <= 0xD7A3)       # Hangul Syllables
        or (0x1100 <= cp <= 0x11FF)    # Hangul Jamo
        or (0x3130 <= cp <= 0x318F)    # Hangul Compatibility Jamo
        or (0xA960 <= cp <= 0xA97F)    # Hangul Jamo Extended-A
        or (0xD7B0 <= cp <= 0xD7FF)    # Hangul Jamo Extended-B
    )


def is_cyrillic(cp: int) -> bool:
    return (
        (0x0400 <= cp <= 0x04FF)       # Cyrillic
        or (0x0500 <= cp <= 0x052F)    # Cyrillic Supplement
        or (0x2DE0 <= cp <= 0x2DFF)    # Cyrillic Extended-A
        or (0xA640 <= cp <= 0xA69F)    # Cyrillic Extended-B
        or (0x1C80 <= cp <= 0x1C8F)    # Cyrillic Extended-C
    )


def is_special_control_token(raw_token: str) -> bool:
    if len(raw_token) >= 3:
        if (raw_token.startswith("<|") and raw_token.endswith("|>")) or (
            raw_token.startswith("<") and raw_token.endswith(">") and raw_token.isascii()
        ):
            return True
        if raw_token.startswith("[") and raw_token.endswith("]") and raw_token.isascii():
            return True
    return False


def classify_token(
    raw_token: str,
    byte_level: bool = False,
    include_non_jis_cjk: bool = True,
    include_hangul: bool = True,
    include_cyrillic: bool = True,
) -> Optional[str]:
    """Returns script category ('non_jis_cjk', 'hangul', 'cyrillic') or None if exempt."""
    # Fast path: empty or pure ASCII (both plain & GPT-2 byte-level BPE stay ASCII)
    if not raw_token or raw_token.isascii() or is_special_control_token(raw_token):
        return None

    text: Optional[str]
    if byte_level:
        text = decode_byte_level_bpe(raw_token)
        if text is None or text.isascii():
            return None
    else:
        if any(0xD800 <= ord(ch) <= 0xDFFF for ch in raw_token):
            return None
        text = raw_token.replace("\u2581", " ")
        if text.isascii():
            return None

    found_hangul = False
    found_cyrillic = False

    for ch in text:
        cp = ord(ch)
        if cp < 0x0400:
            continue
        if include_non_jis_cjk and is_cjk_ideograph(cp):
            if not is_in_jis(cp):
                return "non_jis_cjk"  # Highest priority; short-circuit immediately
        elif include_hangul and is_hangul(cp):
            found_hangul = True
        elif include_cyrillic and is_cyrillic(cp):
            found_cyrillic = True

    if found_hangul:
        return "hangul"
    if found_cyrillic:
        return "cyrillic"
    return None


# -----------------------------------------------------------------------------
# Pure-Python GGUF v2/v3 vocabulary reader
# -----------------------------------------------------------------------------
_MAX_GGUF_ARRAY_DEPTH = 8
_MAX_VOCAB_SIZE = 10_000_000


def _read_exact(f, n: int, what: str, file_size: Optional[int] = None) -> bytes:
    if n < 0 or (file_size is not None and f.tell() + n > file_size):
        raise ValueError(f"Out-of-bounds read ({n} bytes) while reading {what}")
    buf = f.read(n)
    if len(buf) < n:
        raise ValueError(f"Unexpected EOF reading {what}")
    return buf


def _seek_checked(f, offset: int, what: str, file_size: Optional[int] = None) -> None:
    target = f.tell() + offset
    if offset < 0 or (file_size is not None and target > file_size):
        raise ValueError(f"Out-of-bounds seek ({offset} bytes) while skipping {what}")
    f.seek(offset, os.SEEK_CUR)


def _read_gguf_string(f, file_size: Optional[int] = None) -> str:
    (length,) = struct.unpack("<Q", _read_exact(f, 8, "GGUF string length", file_size))
    data = _read_exact(f, length, "GGUF string payload", file_size)
    return data.decode("utf-8", errors="surrogateescape")


def _skip_gguf_value(f, vtype: int, file_size: Optional[int] = None, depth: int = 0) -> None:
    if depth > _MAX_GGUF_ARRAY_DEPTH:
        raise ValueError(f"GGUF array nesting exceeds limit ({_MAX_GGUF_ARRAY_DEPTH})")
    if vtype in _GGUF_SCALAR_SIZES:
        _seek_checked(f, _GGUF_SCALAR_SIZES[vtype], "GGUF scalar", file_size)
    elif vtype == GGUF_TYPE_STRING:
        (length,) = struct.unpack("<Q", _read_exact(f, 8, "GGUF string length", file_size))
        _seek_checked(f, length, "GGUF string payload", file_size)
    elif vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12, "GGUF array header", file_size))
        if elem_type in _GGUF_SCALAR_SIZES:
            _seek_checked(f, _GGUF_SCALAR_SIZES[elem_type] * count, "GGUF scalar array", file_size)
        else:
            for _ in range(count):
                _skip_gguf_value(f, elem_type, file_size, depth + 1)
    else:
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def load_vocab_from_gguf(path: str) -> Tuple[List[str], bool]:
    """Reads `tokenizer.ggml.tokens` and byte-level BPE flag from a GGUF v2/v3 file."""
    tokens: Optional[List[str]] = None
    tok_model: str = ""
    with open(path, "rb") as f:
        file_size = os.fstat(f.fileno()).st_size
        magic = _read_exact(f, 4, "GGUF magic", file_size)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file (bad magic {magic!r}): {path}")
        version, _tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(f, 20, "GGUF header", file_size))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version: {version}")

        for _ in range(kv_count):
            key = _read_gguf_string(f, file_size)
            (vtype,) = struct.unpack("<I", _read_exact(f, 4, "GGUF value type", file_size))
            if key == "tokenizer.ggml.model" and vtype == GGUF_TYPE_STRING:
                tok_model = _read_gguf_string(f, file_size)
            elif key == "tokenizer.ggml.tokens" and vtype == GGUF_TYPE_ARRAY:
                elem_type, count = struct.unpack("<IQ", _read_exact(f, 12, "GGUF token array header", file_size))
                if elem_type != GGUF_TYPE_STRING:
                    raise ValueError(f"Expected string array for tokenizer.ggml.tokens, got {elem_type}")
                if count > _MAX_VOCAB_SIZE:
                    raise ValueError(f"GGUF token array count {count} exceeds limit {_MAX_VOCAB_SIZE}")
                tokens = [_read_gguf_string(f, file_size) for _ in range(count)]
            else:
                _skip_gguf_value(f, vtype, file_size)

            if tokens is not None and tok_model:
                break

    if tokens is None:
        raise ValueError(f"GGUF file missing tokenizer.ggml.tokens: {path}")
    byte_level = tok_model.lower() in ("gpt2", "bpe")
    return tokens, byte_level


# -----------------------------------------------------------------------------
# Hugging Face `tokenizer.json` vocabulary reader
# -----------------------------------------------------------------------------
def _detect_byte_level_hf(data: dict) -> bool:
    for field in ("decoder", "pre_tokenizer"):
        obj = data.get(field)
        if isinstance(obj, dict):
            if obj.get("type") == "ByteLevel":
                return True
            for sub in obj.get("decoders", []) or obj.get("pretokenizers", []) or []:
                if isinstance(sub, dict) and sub.get("type") == "ByteLevel":
                    return True
    return False


def load_vocab_from_tokenizer_json(path: str) -> Tuple[List[str], bool]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    model = data.get("model", {})
    raw_vocab = model.get("vocab")
    id_to_tok: Dict[int, str] = {}

    if isinstance(raw_vocab, dict):
        for tok, idx in raw_vocab.items():
            id_to_tok[int(idx)] = str(tok)
    elif isinstance(raw_vocab, list):
        for idx, item in enumerate(raw_vocab):
            if isinstance(item, list) and item:
                id_to_tok[idx] = str(item[0])
            elif isinstance(item, str):
                id_to_tok[idx] = item
    else:
        raise ValueError(f"Unsupported model.vocab format in {path}")

    for added in data.get("added_tokens", []) or []:
        if isinstance(added, dict) and "id" in added and "content" in added:
            id_to_tok[int(added["id"])] = str(added["content"])

    if not id_to_tok:
        raise ValueError(f"Empty vocabulary in {path}")

    max_id = max(id_to_tok.keys())
    if max_id < 0 or max_id >= _MAX_VOCAB_SIZE:
        raise ValueError(f"Vocabulary max token ID {max_id} out of valid range [0, {_MAX_VOCAB_SIZE})")
    vocab = [""] * (max_id + 1)
    for idx, tok in id_to_tok.items():
        if idx >= 0:
            vocab[idx] = tok

    return vocab, _detect_byte_level_hf(data)


# -----------------------------------------------------------------------------
# Builders & Exporters
# -----------------------------------------------------------------------------
def sanitize_penalty(penalty: float) -> float:
    if isinstance(penalty, bool) or not math.isfinite(penalty) or penalty > 0.0 or penalty <= -100.0:
        raise ValueError(
            f"Soft penalty must be in ({MIN_ALLOWED_PENALTY}, 0.0], got {penalty} "
            "(hard ban -100 is forbidden for JaSoftGuard)"
        )
    return max(MIN_ALLOWED_PENALTY, float(penalty))


def build_table_from_vocab(
    vocab: Sequence[str],
    byte_level: bool = False,
    penalty: float = DEFAULT_PENALTY,
    include_non_jis_cjk: bool = True,
    include_hangul: bool = True,
    include_cyrillic: bool = True,
) -> Dict[str, object]:
    pen = sanitize_penalty(penalty)
    token_ids: List[int] = []
    counts = {"non_jis_cjk": 0, "hangul": 0, "cyrillic": 0}

    for idx, tok in enumerate(vocab):
        cat = classify_token(
            tok,
            byte_level=byte_level,
            include_non_jis_cjk=include_non_jis_cjk,
            include_hangul=include_hangul,
            include_cyrillic=include_cyrillic,
        )
        if cat is not None:
            token_ids.append(idx)
            counts[cat] += 1

    return {
        "version": 1,
        "default_penalty": pen,
        "vocab_size": len(vocab),
        "byte_level": byte_level,
        "counts": counts,
        "total_targets": len(token_ids),
        "token_ids": token_ids,
    }


def _atomic_write_bytes(path: str, payload: bytes) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".ja_soft_", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def write_json_table(table: Dict[str, object], path: str) -> None:
    payload = (json.dumps(table, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    _atomic_write_bytes(path, payload)


def write_binary_table(table: Dict[str, object], path: str) -> None:
    """Writes binary `JASG` v1 format matching strata::core::JaSoftGuard::load_table_binary."""
    token_ids: List[int] = list(table["token_ids"])  # type: ignore[arg-type]
    default_penalty = sanitize_penalty(table["default_penalty"])  # type: ignore[arg-type]
    if any(isinstance(tid, bool) or tid < 0 or tid > 0x7FFFFFFF for tid in token_ids):
        raise ValueError("token_ids must be non-negative 32-bit signed integers")
    chunks = [b"JASG", struct.pack("<IIfI", 1, 0, default_penalty, len(token_ids))]
    if token_ids:
        chunks.append(struct.pack(f"<{len(token_ids)}i", *token_ids))
    _atomic_write_bytes(path, b"".join(chunks))


def format_strata_logit_bias(token_ids: Sequence[int], penalty: float) -> str:
    pen = sanitize_penalty(penalty)
    pen_str = f"{pen:.4g}"
    return ",".join(f"{tid}:{pen_str}" for tid in token_ids)


def write_logit_bias_file(table: Dict[str, object], path: str) -> str:
    text = format_strata_logit_bias(
        table["token_ids"],  # type: ignore[arg-type]
        float(table["default_penalty"]),  # type: ignore[arg-type]
    )
    _atomic_write_bytes(path, (text + "\n").encode("utf-8"))
    return text


# -----------------------------------------------------------------------------
# Synthetic GGUF v3 writer (used by --self-test)
# -----------------------------------------------------------------------------
def _write_synthetic_gguf(path: str, tokens: Sequence[str], tok_model: str = "gpt2") -> None:
    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    with open(path, "wb") as f:
        # Magic, version=3, tensor_count=0, kv_count=2
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, 0, 2))
        # KV 1: tokenizer.ggml.model
        f.write(pack_str("tokenizer.ggml.model"))
        f.write(struct.pack("<I", GGUF_TYPE_STRING))
        f.write(pack_str(tok_model))
        # KV 2: tokenizer.ggml.tokens
        f.write(pack_str("tokenizer.ggml.tokens"))
        f.write(struct.pack("<I", GGUF_TYPE_ARRAY))
        f.write(struct.pack("<IQ", GGUF_TYPE_STRING, len(tokens)))
        for tok in tokens:
            f.write(pack_str(tok))


# -----------------------------------------------------------------------------
# Self-Test Suite (--self-test)
# -----------------------------------------------------------------------------
def run_self_test() -> int:
    print("[self-test] Running Package F1 build_ja_soft_bias_table.py verification...")

    # 1. Mixed Japanese / English / Simplified Chinese / Hangul / Cyrillic / Python code vocab
    exempt_tokens = [
        # Japanese JIS Kanji (Joyo + JIS X 0208 / 0213)
        "日本語", "時間", "開発", "会議", "写真", "東京", "高速化", "検証", "推論", "量子化",
        "関数", "配列", "変数", "制御", "品質", "維持", "構造", "回避", "固有名詞", "引用",
        # Hiragana & Katakana & JP punctuation
        "こんにちは", "ありがとう", "プログラミング", "カタカナ", "、", "。", "「」", "〜", "ー",
        # English & Python code tokens
        "def", "return", "import", "numpy", "lambda", "async", "await", "class",
        "```python", "```", "~~~", "`x`", "()", "{}", "[]", "->", "!=", "==", "x_0", "  ", "\n",
        # Special control tokens
        "<|im_start|>", "<|im_end|>", "<|endoftext|>", "[CLS]", "[SEP]",
    ]
    target_tokens_simp = [
        "这个", "我们", "为了", "说明", "请问", "错误", "时间", "运动", "网络", "验证",
        "翻译", "代码", "选择", "删除", "编辑", "检测", "测试", "报告", "继续", "步骤",
    ]
    target_tokens_hangul = [
        "안녕", "한국어", "테스트", "ㄱ", "ㅏ", "프로그램",
    ]
    target_tokens_cyrillic = [
        "Привет", "Москва", "код",
    ]

    # Check both plain UTF-8 vocab and GPT-2 byte-level BPE encoded vocab
    vocab_plain = exempt_tokens + target_tokens_simp + target_tokens_hangul + target_tokens_cyrillic
    # Add an incomplete UTF-8 byte fragment in byte-level BPE mode (must be exempt!)
    partial_utf8_bpe = _GPT2_BYTE_TO_UNICODE[0xE8] + _GPT2_BYTE_TO_UNICODE[0xBF]

    table_plain = build_table_from_vocab(vocab_plain, byte_level=False, penalty=DEFAULT_PENALTY)
    flagged_set = set(table_plain["token_ids"])  # type: ignore[arg-type]

    # Verify ZERO false positives on all exempt tokens
    false_positives = [
        (i, vocab_plain[i]) for i in range(len(exempt_tokens)) if i in flagged_set
    ]
    assert not false_positives, f"False positives on exempt tokens: {false_positives}"

    # Verify 100% recall on simplified Chinese, Hangul, Cyrillic
    expected_start = len(exempt_tokens)
    false_negatives = [
        (i, vocab_plain[i])
        for i in range(expected_start, len(vocab_plain))
        if i not in flagged_set
    ]
    assert not false_negatives, f"Missed target tokens: {false_negatives}"

    counts = table_plain["counts"]
    assert counts == {
        "non_jis_cjk": len(target_tokens_simp),
        "hangul": len(target_tokens_hangul),
        "cyrillic": len(target_tokens_cyrillic),
    }, f"Unexpected script counts: {counts}"
    print(
        f"  [PASS] Plain vocab classification: exempt={len(exempt_tokens)} (0 FP), "
        f"targets={len(flagged_set)} (100% recall: {counts})"
    )

    # 2. Byte-level BPE + GGUF v3 round-trip
    vocab_bpe = [
        tok if is_special_control_token(tok) else encode_byte_level_bpe(tok)
        for tok in vocab_plain
    ]
    vocab_bpe.append(partial_utf8_bpe)  # Incomplete UTF-8 fragment -> must be exempt!

    with tempfile.TemporaryDirectory() as tmpdir:
        gguf_path = os.path.join(tmpdir, "synthetic_test.gguf")
        _write_synthetic_gguf(gguf_path, vocab_bpe, tok_model="gpt2")
        loaded_tokens, is_bpe = load_vocab_from_gguf(gguf_path)
        assert is_bpe is True
        assert len(loaded_tokens) == len(vocab_bpe)

        table_gguf = build_table_from_vocab(loaded_tokens, byte_level=is_bpe, penalty=-3.5)
        assert set(table_gguf["token_ids"]) == flagged_set, "GGUF byte-level BPE mismatch"
        assert (len(vocab_bpe) - 1) not in table_gguf["token_ids"], "Partial UTF-8 byte wrongly flagged"
        print("  [PASS] GGUF v3 parser + GPT-2 byte-level BPE round-trip (partial UTF-8 exempt)")

        # 3. Hugging Face tokenizer.json round-trip
        tok_json_path = os.path.join(tmpdir, "tokenizer.json")
        hf_payload = {
            "version": "1.0",
            "decoder": {"type": "ByteLevel"},
            "model": {"vocab": {tok: idx for idx, tok in enumerate(vocab_bpe)}},
            "added_tokens": [],
        }
        with open(tok_json_path, "w", encoding="utf-8") as f:
            json.dump(hf_payload, f)
        hf_tokens, hf_bpe = load_vocab_from_tokenizer_json(tok_json_path)
        assert hf_bpe is True
        table_hf = build_table_from_vocab(hf_tokens, byte_level=hf_bpe, penalty=-3.5)
        assert set(table_hf["token_ids"]) == flagged_set, "tokenizer.json mismatch"
        print("  [PASS] Hugging Face tokenizer.json parser round-trip")

        # 4. Output writers (JSON, JASG binary, Strata logit_bias)
        json_out = os.path.join(tmpdir, "out.json")
        bin_out = os.path.join(tmpdir, "out.jasg")
        bias_out = os.path.join(tmpdir, "out.bias")
        write_json_table(table_gguf, json_out)
        write_binary_table(table_gguf, bin_out)
        bias_str = write_logit_bias_file(table_gguf, bias_out)

        with open(bin_out, "rb") as f:
            raw = f.read()
        magic, ver, flags, pen, cnt = struct.unpack("<4sIIfI", raw[:20])
        assert magic == b"JASG" and ver == 1 and flags == 0
        assert abs(pen - (-3.5)) < 1e-6 and cnt == len(flagged_set)
        ids_unpacked = list(struct.unpack(f"<{cnt}i", raw[20:]))
        assert ids_unpacked == table_gguf["token_ids"]

        pairs = bias_str.split(",")
        assert len(pairs) == len(flagged_set)
        for pair, expected_id in zip(pairs, table_gguf["token_ids"]):  # type: ignore[arg-type]
            tid_s, val_s = pair.split(":")
            assert int(tid_s) == expected_id
            assert abs(float(val_s) - (-3.5)) < 1e-6
            assert float(val_s) != -100.0
        print("  [PASS] JSON + JASG v1 binary + Strata logit_bias (id:val,id:val) export validation")

    print("[self-test] ALL CHECKS PASSED (0 false positives, 100% recall).")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build code-block-exempt Japanese soft logit_bias guard tables from GGUF or tokenizer.json."
    )
    parser.add_argument("--input", "-i", help="Input .gguf or tokenizer.json file")
    parser.add_argument("--penalty", type=float, default=DEFAULT_PENALTY, help="Soft penalty (default: -3.5)")
    parser.add_argument("--out-json", help="Output JSON table path for JaSoftGuard::load_table_json")
    parser.add_argument("--out-bin", help="Output binary JASG v1 table path for JaSoftGuard::load_table_binary")
    parser.add_argument("--out-logit-bias", help="Output Strata logit_bias string (id:val,id:val) path")
    parser.add_argument("--no-cyrillic", action="store_true", help="Exclude Cyrillic tokens")
    parser.add_argument("--no-hangul", action="store_true", help="Exclude Hangul tokens")
    parser.add_argument("--no-non-jis-cjk", action="store_true", help="Exclude non-JIS CJK tokens")
    parser.add_argument("--self-test", action="store_true", help="Run built-in verification suite")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if not args.input:
        parser.error("--input is required unless --self-test is specified")

    if args.input.lower().endswith(".gguf"):
        vocab, byte_level = load_vocab_from_gguf(args.input)
    else:
        vocab, byte_level = load_vocab_from_tokenizer_json(args.input)

    table = build_table_from_vocab(
        vocab,
        byte_level=byte_level,
        penalty=args.penalty,
        include_non_jis_cjk=not args.no_non_jis_cjk,
        include_hangul=not args.no_hangul,
        include_cyrillic=not args.no_cyrillic,
    )

    if args.out_json:
        write_json_table(table, args.out_json)
    if args.out_bin:
        write_binary_table(table, args.out_bin)
    if args.out_logit_bias:
        write_logit_bias_file(table, args.out_logit_bias)

    print(
        f"Classified {table['vocab_size']} tokens (byte_level={byte_level}): "
        f"{table['total_targets']} targets {table['counts']} @ penalty={table['default_penalty']}"
    )
    if not (args.out_json or args.out_bin or args.out_logit_bias):
        print(format_strata_logit_bias(table["token_ids"], float(table["default_penalty"])))  # type: ignore[arg-type]
    return 0


if __name__ == "__main__":
    sys.exit(main())
