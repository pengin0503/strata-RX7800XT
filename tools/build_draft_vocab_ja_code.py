#!/usr/bin/env python3
"""Build a PR #8282 `--draft-vocab` binary file optimized for Japanese + Code (Qwen4-35B-A3B).

Output binary format (PR #8282):
  - Headerless contiguous little-endian `uint32_t[]` (`<I`).
  - Strictly ascending, unique token IDs in `[0, vocab_size)` (`248,320` for Qwen4).

4-tier deterministic selection:
  - Tier 1: Qwen4 special tokens (`151640..151679`, `248040..248319`).
  - Tier 2: Raw byte/ASCII/Code tokens (`0..255` + printable ASCII / code delimiters).
  - Tier 3: Hiragana, Katakana, and CJK punctuation (excluding Hangul).
  - Tier 4: `cp932`-encodable JIS Kanji tokens filled up to `target_size` (default 49,152).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import struct
from typing import Any, Mapping, Sequence

QWEN4_VOCAB_SIZE = 248_320
DEFAULT_TARGET_SIZE = 49_152

_RE_HANGUL = re.compile(r"[\u1100-\u11FF\u3130-\u318F\uA960-\uA97F\uAC00-\uD7AF\uD7B0-\uD7FF]")
_RE_KANA_OR_CJK_PUNCT = re.compile(r"[\u3000-\u303F\u3040-\u309F\u30A0-\u30FF\uFF01-\uFF60\uFFE0-\uFFE6]")
_RE_CJK_IDEOGRAPH = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF]")
_RE_FULLWIDTH_HALFWIDTH = re.compile(r"[\uFF00-\uFFEF]")
_RE_HEX_BYTE_TOKEN = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")


def _is_special_qwen4_id(tid: int) -> bool:
    return (151_640 <= tid <= 151_679) or (248_040 <= tid <= 248_319)


def _is_ascii_code_piece(piece: str) -> bool:
    if not piece:
        return False
    return all(0x09 <= ord(ch) <= 0x7E or ch in "\r\n" for ch in piece)


def _is_cp932_jis(piece: str) -> bool:
    if not piece:
        return False
    try:
        piece.encode("cp932")
        return True
    except UnicodeEncodeError:
        return False


def _is_utf8_cont_or_partial(piece: str) -> bool:
    """Wave s11p53: Detect byte-fallback / partial UTF-8 / replacement pieces."""
    if not piece:
        return False
    if "\uFFFD" in piece or _RE_HEX_BYTE_TOKEN.match(piece):
        return True
    # Byte-level BPE raw continuation/lead byte markers (0x80..0xFF single-char Latin-1)
    if len(piece) == 1 and 0x80 <= ord(piece) <= 0xFF:
        return True
    return False


def verify_lossless_coverage(
    selected_ids: Sequence[int],
    id_to_piece: Mapping[int, str],
    *,
    vocab_size: int = QWEN4_VOCAB_SIZE,
) -> dict[str, Any]:
    """Wave s11p53: Verify all byte-fallback (0..255) and UTF-8 continuation pieces are retained."""
    selected_set = set(int(t) for t in selected_ids)
    missing_bytes = [tid for tid in range(min(256, vocab_size)) if tid in id_to_piece and tid not in selected_set]
    missing_utf8_cont = [
        int(tid)
        for tid, piece in id_to_piece.items()
        if 0 <= int(tid) < vocab_size and _is_utf8_cont_or_partial(str(piece)) and int(tid) not in selected_set
    ]
    missing_utf8_cont.sort()
    return {
        "lossless_ok": len(missing_bytes) == 0 and len(missing_utf8_cont) == 0,
        "missing_byte_ids": missing_bytes,
        "missing_utf8_cont_ids": missing_utf8_cont,
    }


def select_ja_code_draft_vocab(
    id_to_piece: Mapping[int, str],
    *,
    target_size: int = DEFAULT_TARGET_SIZE,
    vocab_size: int = QWEN4_VOCAB_SIZE,
    protect_utf8_cont: bool = False,
) -> list[int]:
    """Select up to `target_size` unique, ascending token IDs prioritizing JA + Code."""
    if target_size <= 0:
        raise ValueError("target_size must be > 0")
    valid_items = sorted(
        (int(tid), str(piece))
        for tid, piece in id_to_piece.items()
        if 0 <= int(tid) < vocab_size
    )

    tier1: list[int] = []
    tier1b: list[int] = []
    tier2: list[int] = []
    tier3: list[int] = []
    tier4: list[int] = []

    for tid, piece in valid_items:
        if _is_special_qwen4_id(tid):
            tier1.append(tid)
            continue
        if protect_utf8_cont and _is_utf8_cont_or_partial(piece):
            tier1b.append(tid)
            continue
        if _RE_HANGUL.search(piece):
            continue
        if tid < 256 or _is_ascii_code_piece(piece):
            tier2.append(tid)
        elif (
            (_RE_KANA_OR_CJK_PUNCT.search(piece) or (protect_utf8_cont and _RE_FULLWIDTH_HALFWIDTH.search(piece)))
            and _is_cp932_jis(piece)
        ):
            tier3.append(tid)
        elif _RE_CJK_IDEOGRAPH.search(piece) and _is_cp932_jis(piece):
            tier4.append(tid)

    selected: list[int] = []
    seen: set[int] = set()
    for bucket in (tier1, tier1b, tier2, tier3, tier4):
        for tid in bucket:
            if len(selected) >= target_size:
                break
            if tid not in seen:
                seen.add(tid)
                selected.append(tid)
        if len(selected) >= target_size:
            break

    selected.sort()
    return selected


def write_draft_vocab_bin(path: Path, token_ids: Sequence[int], *, vocab_size: int = QWEN4_VOCAB_SIZE) -> int:
    """Write headerless little-endian uint32_t[] binary file for `--draft-vocab`."""
    ids = sorted(set(int(t) for t in token_ids))
    if not ids:
        raise ValueError("token_ids must not be empty")
    if ids[0] < 0 or ids[-1] >= vocab_size:
        raise ValueError(f"Token IDs must be in [0, {vocab_size})")
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = struct.pack(f"<{len(ids)}I", *ids)
    path.write_bytes(blob)
    return len(blob)


def verify_draft_vocab_bin(path: Path, *, vocab_size: int = QWEN4_VOCAB_SIZE) -> dict[str, Any]:
    """Verify PR #8282 binary constraints (4-byte aligned, unique, strictly ascending, in-range)."""
    raw = path.read_bytes()
    if len(raw) == 0 or len(raw) % 4 != 0:
        raise ValueError(f"Invalid draft-vocab binary size: {len(raw)} bytes")
    count = len(raw) // 4
    ids = struct.unpack(f"<{count}I", raw)
    for i in range(count):
        if ids[i] >= vocab_size:
            raise ValueError(f"Token ID {ids[i]} >= vocab_size {vocab_size}")
        if i > 0 and ids[i] <= ids[i - 1]:
            raise ValueError(f"Token IDs not strictly ascending at index {i}: {ids[i-1]} -> {ids[i]}")
    return {"ok": True, "count": count, "bytes": len(raw), "min_id": ids[0], "max_id": ids[-1]}


def load_vocab_from_tokenizer_json(path: Path) -> dict[int, str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    id_to_piece: dict[int, str] = {}
    vocab = data.get("model", {}).get("vocab") if isinstance(data, dict) else None
    if isinstance(vocab, dict):
        for piece, tid in vocab.items():
            id_to_piece[int(tid)] = str(piece)
    for added in data.get("added_tokens", []) if isinstance(data, dict) else []:
        if isinstance(added, dict) and "id" in added and "content" in added:
            id_to_piece[int(added["id"])] = str(added["content"])
    return id_to_piece


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="build_draft_vocab_ja_code.py")
    parser.add_argument("--tokenizer-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target-size", type=int, default=DEFAULT_TARGET_SIZE)
    parser.add_argument("--vocab-size", type=int, default=QWEN4_VOCAB_SIZE)
    parser.add_argument("--protect-utf8-cont", action="store_true", default=False,
                        help="Wave s11p53 opt-in: protect UTF-8 continuation/byte-fallback & fullwidth/halfwidth tokens")
    parser.add_argument("--verify-lossless", action="store_true", default=False,
                        help="Wave s11p53 opt-in: verify byte-fallback & UTF-8 continuation lossless coverage")
    args = parser.parse_args(argv)

    vocab = load_vocab_from_tokenizer_json(args.tokenizer_json)
    selected = select_ja_code_draft_vocab(
        vocab,
        target_size=args.target_size,
        vocab_size=args.vocab_size,
        protect_utf8_cont=args.protect_utf8_cont,
    )
    nbytes = write_draft_vocab_bin(args.out, selected, vocab_size=args.vocab_size)
    summary = verify_draft_vocab_bin(args.out, vocab_size=args.vocab_size)
    if args.verify_lossless:
        summary.update(verify_lossless_coverage(selected, vocab, vocab_size=args.vocab_size))
    print(json.dumps({"written_bytes": nbytes, **summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
