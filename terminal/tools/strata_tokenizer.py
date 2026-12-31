"""tools/strata_tokenizer.py - the tokenizer, as the reference implementation of record.

WHY THIS EXISTS AND WHERE IT SITS.  The GGUF carries the whole tokenizer in metadata: `tokenizer.ggml.model`
= `gpt2`, 248,320 `tokens`, 247,587 `merges`, `token_type`, `pre` = `qwen35`, and a Jinja `chat_template`.
None of that needs the 35 GB of weights, so it is extracted into the pack's `tokenizer/` directory
(docs/pack-format.md §6) and this module is what reads it back.  A C++ port follows and is tested against
this one.

THE DECISIVE PROPERTY IS THE ROUND TRIP.  Byte-level BPE maps each BYTE to a printable unicode character so
that any UTF-8 input is representable with no UNK token.  Every failure mode of that mapping - the wrong
offset for a byte, a merge applied in the wrong order, a pre-tokenizer split that drops a character - still
produces plausible token ids.  `decode(encode(s)) == s` is the check that sees them, and it is exact because
the byte layer is lossless.  It is asserted over a corpus chosen to hit the boundaries: multi-byte UTF-8,
emoji (4-byte), combining marks, whitespace runs, and C0 control bytes.
"""
from __future__ import annotations
import math
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import bisect
from array import array
import heapq
from collections import OrderedDict, deque
from codecs import charmap_build, charmap_decode, charmap_encode
from itertools import islice, zip_longest
import json
import os
import pathlib
import threading
import time

import regex

# ------------------------------------------------------------------ byte <-> unicode (GPT-2 byte-level BPE)
def bytes_to_unicode() -> dict[int, str]:
    """The GPT-2 byte encoder: 256 bytes -> 256 printable characters, reversibly.

    Bytes 33..126, 161..172 and 174..255 map to themselves; the remaining 68 (space, newline, the C0
    controls and the high range that would be invisible) are shifted into 256+n so that no byte is
    unprintable.  The shift is the whole trick and getting its ORDER wrong is invisible in the output ids.
    """
    bs = (list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


BYTE_TO_UNICODE = bytes_to_unicode()
# A complete 256-character map: the same UTF-8 byte alphabet in a single C pass.
_BYTE_ALPHABET = "".join(BYTE_TO_UNICODE[b] for b in range(256))
UNICODE_TO_BYTE = {v: k for k, v in BYTE_TO_UNICODE.items()}
_BYTE_CODES = charmap_build(_BYTE_ALPHABET)

# The `qwen35` pre-tokenizer, transcribed from the ORACLE rather than from the family resemblance:
# `.ref/llama.cpp/src/llama-vocab.cpp` L396, `case LLAMA_VOCAB_PRE_TYPE_QWEN35`.  The commented-out line
# above it is the `tokenizer.json` original, and llama.cpp's active version differs from it - it spells the
# contraction classes out instead of using `(?i:...)`, which is behaviourally the same.
#
# THE `\p{M}` IS THE WHOLE POINT OF THIS BEING TRANSCRIBED.  The QWEN3 pattern two cases earlier (L389) is
# the same shape with `\p{L}` where this has `[\p{L}\p{M}]` and without `\p{M}` in the punctuation negation.
# Writing the QWEN3 pattern for `qwen35` looks right, round-trips perfectly, and is wrong: a combining mark
# is `\p{M}`, so without it the mark gets swallowed into the following punctuation run and a token like `_j`
# never forms.  It cost 3 strings out of 1875 and only `tokenize_oracle_check` could see it.

QWEN35_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


# The `deepseek-v3` pre-tokenizer (DeepSeek-V3 / V4.1; llama.cpp LLAMA_VOCAB_PRE_TYPE_DEEPSEEK3_LLM, the same regex list as
# JoyAI and Hunyuan-dense).  UNLIKE the single-pattern families it is a SEQUENCE: each pattern splits the pieces the
# one before it left (a span a pattern does not match stays a piece of its own), so digits (runs of 1..3) and CJK
# runs are cut out before the general word / punctuation / whitespace pattern sees the rest.
# Hy4-Flash (GGUF tokenizer.ggml.pre "hy_v4") splits like the deepseek3 sequence; no other name is added here (a model whose pre-tokenizer
# is another type is still refused with its name).
DEEPSEEK3_PRES = ("hy_v4",)

DEEPSEEK3_PATTERNS = (
    r"\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+"
    r"| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
)


# Inkling-2-Mini pre-tokenizer: o200k regex before byte-level BPE with ignore_merges.
O200K_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
O200K_PRES = ("o200k", "o200k_base", "gpt-4o", "inkling", "inkling2")


# The `qwen2` pre-tokenizer (Qwen2 / Qwen3-Next; llama.cpp LLAMA_VOCAB_PRE_TYPE_QWEN2,
# `.ref`-equivalent src/llama-vocab.cpp L391-398, fetched master 2026-11-12).  It is the `qwen35` pattern
# WITHOUT `p{M}`: same contraction classes, same digit/punctuation/whitespace arms.  The two families differ
# only in how combining marks group, which is exactly the difference the qwen35 note above says is invisible
# to round-tripping on ASCII-shaped text - so the rule is transcribed, not inferred, and the pack's own
# tokenizer is checked against the HF oracle's ids.  llama.cpp maps the names `qwen2`, `deepseek-r1-qwen`,
# `kormo` and `f2llmv2` to this one rule; only names we have round-tripped are claimed here.
QWEN2_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


_PRE_COMPILED: dict[str, object] = {}
_SWIFT_QWEN4_VOCAB = 248320
_SWIFT_DECIMAL_MIN = 32
_SWIFT_GROUPED_MIN = 1024
_SWIFT_ASCII_NUMBER_RUN = regex.compile(r"[0-9]{8}")
_ASCII_DECIMAL = "0123456789"
_SWIFT_GGUF_FIELDS = {
    "general.name": "Swift",
    "general.architecture": "qwen4exp",
    "qwen4exp.block_count": 41,
    "qwen4exp.nextn_predict_layers": 1,
}


def _swift_gguf_layout(md: dict) -> bool:
    return all(type(md.get(k)) is type(v) and md[k] == v for k, v in _SWIFT_GGUF_FIELDS.items())


def enable_swift_legacy_pack(tok: Tokenizer, gguf_path) -> bool:
    """Identify the current Swift shard cheaply when a first-generation pack has no receipt."""
    if (tok._swift_digits is not None or tok.pre not in ("qwen4", "qwen35")
            or len(tok.tokens) != _SWIFT_QWEN4_VOCAB or pathlib.Path(gguf_path).suffix.lower() != ".gguf"):
        return False
    from gguf_reader import GGUFFile
    path = pathlib.Path(gguf_path)
    if not path.is_file():
        return False
    md = GGUFFile.metadata_prefix(path, _SWIFT_GGUF_FIELDS.keys() | {"tokenizer.ggml.pre"}, 8192)
    return (_swift_gguf_layout(md) and md.get("tokenizer.ggml.pre") == tok.pre
            and tok.enable_swift_decimal())


def _get_pre_compiled(kind: str):
    pat = _PRE_COMPILED.get(kind)
    if pat is None:
        if kind == "deepseek3":
            pat = tuple(regex.compile(x) for x in DEEPSEEK3_PATTERNS)
        elif kind == "o200k":
            pat = regex.compile(O200K_PATTERN)
        elif kind == "qwen2":
            pat = regex.compile(QWEN2_PATTERN)
        else:
            pat = regex.compile(QWEN35_PATTERN)
        _PRE_COMPILED[kind] = pat
    return pat


def _split_at_pattern(pat, text):
    pos = 0
    for m in pat.finditer(text):
        if m.start() > pos:
            yield text[pos:m.start()]
        yield m.group()
        pos = m.end()
    if pos < len(text):
        yield text[pos:]


def _sequence_stage(pat, pieces):
    for piece in pieces:
        yield from _split_at_pattern(pat, piece)


def _sequence_iter(patterns, text: str):
    pieces = (text,)
    for pat in patterns:
        pieces = _sequence_stage(pat, pieces)
    return pieces


def _sequence_findall(patterns, text: str) -> list[str]:
    pieces = [text]
    for pat in patterns:
        pieces = [part for piece in pieces for part in _split_at_pattern(pat, piece)]
    return pieces


def _sequence_pieces(patterns, text):
    # Ordinary prompt fragments benefit from eager native regex scans.
    # Very large pretokenized runs are streamed to bound staging memory.
    return _sequence_iter(patterns, text) if len(text) >= 262144 else _sequence_findall(patterns, text)


class UnknownPreTokenizer(ValueError):
    """The model names a pre-tokenizer type this file has no splitting rule for."""


def pre_tokenizer_kind(pre) -> str | None:
    """The splitting rule `pre` (the GGUF's tokenizer.ggml.pre, or a pack's tokenizer.json "pre") stands for: "qwen35", "qwen2", "deepseek3", "o200k", or
    None for a type this file does not know.  An empty or missing value is the qwen35 default, as it always was."""
    p = "qwen35" if pre is None or pre == "" else str(pre)
    if p in ("qwen35", "qwen4"):
        # llama.cpp maps "qwen4" to the same LLAMA_VOCAB_PRE_TYPE_QWEN35 rule as "qwen35" (src/llama-vocab.cpp,
        # tokenizer_pre == "qwen4"); only ignore_merges differs, and Tokenizer sets that from `pre`.
        return "qwen35"
    if p == "qwen2":
        return "qwen2"
    if p.startswith("deepseek") or p in DEEPSEEK3_PRES:
        return "deepseek3"
    if p in O200K_PRES:
        return "o200k"
    return None


class Tokenizer:
    def __init__(self, tokens: list[str], merges: list[str], token_types: list[int] | None = None,
                 pre: str = "qwen35", special_ids: dict[str, int] | None = None,
                 ignore_merges: bool | None = None):
        self.tokens = tokens
        self.pre = pre
        self._swift_digits: dict[str, int] | None = None
        self._swift_group_split = None
        self._swift_group_iter = None
        self._swift_digit_table: bytes | None = None
        # Qwen4-35B-A3B's "qwen4" pre-tokenizer is qwen35's split rule with ignore_merges on, as llama.cpp reads it
        # (src/llama-vocab.cpp: pre_type = QWEN35; ignore_merges = true).
        if ignore_merges is not None and not isinstance(ignore_merges, bool):
            raise ValueError("BPE ignore_merges must be a boolean")
        self.ignore_merges = (pre in O200K_PRES or pre == "qwen4") if ignore_merges is None else ignore_merges
        kind = pre_tokenizer_kind(pre)
        if kind is None:
            # Not a fallback: another model's pre-tokenizer splits text differently, so encoding with the qwen35 rule would
            # change every prompt without any error (llama.cpp has one rule per `tokenizer.ggml.pre` type for the same reason).
            raise UnknownPreTokenizer("This model splits text with a rule Strata doesn't have yet (%r), so it isn't loaded: "
                                      "running it with the wrong rule would change what it reads." % (pre,))
        self.token_types = token_types
        self.special_ids = special_ids or {}
        if pre == "hy_v4":
            # Hy4-Flash packs and GGUF metadata keep fully qualified token-id keys; both entry points present the same EOS/BOS contract
            # to the server (scoped to this family: every other model keeps the dict it was given).
            self.special_ids = dict(self.special_ids)
            for name in ("bos", "eos", "padding"):
                value = self.special_ids.get(f"tokenizer.ggml.{name}_token_id")
                if value is not None:
                    self.special_ids.setdefault(name, int(value))
        self.ids = {t: i for i, t in enumerate(tokens)}
        if len(self.ids) != len(tokens):
            raise ValueError("vocabulary has duplicate tokens: %d entries, %d unique"
                             % (len(tokens), len(self.ids)))
        # Merge rules as (left, right) -> rank.  A merge list that is not a total order over its pairs, or one
        # naming a token that is not in the vocabulary, would make BPE silently produce different ids than the
        # model was trained with, so both are checked here rather than discovered as a bad answer later.
        self.ranks: dict[tuple[str, str], int] = {}
        ids_get = self.ids.get
        for i, m in enumerate(merges):
            parts = m.split(" ")
            if len(parts) != 2:
                raise ValueError("merge %d is not a pair: %r" % (i, m))
            p0, p1 = parts[0], parts[1]
            i0 = ids_get(p0)
            i1 = ids_get(p1)
            if i0 is None or i1 is None:
                raise ValueError("merge %d names a token outside the vocabulary: %r" % (i, m))
            self.ranks[(tokens[i0], tokens[i1])] = i
        compiled = _get_pre_compiled(kind)
        if kind == "deepseek3":
            self._split = lambda text, _seq=compiled: _sequence_pieces(_seq, text)
            self._stream_split = None
        else:
            self._re = compiled
            self._split = compiled.findall
            self._stream_split = compiled.finditer
        # The literals matched directly instead of being run through BPE.  GGUF token types: 3 = CONTROL,
        # 4 = USER_DEFINED.  The two classes behave DIFFERENTLY and llama.cpp's own tokenizer settled which:
        #
        #   * type 4 (USER_DEFINED: `<think>`, `<tool_call>`, `<tool_response>`, ...) is matched ALWAYS,
        #     with or without parse_special.
        #   * type 3 (CONTROL: `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, ...) is matched ONLY when
        #     parse_special is set.
        #
        # Measured, not assumed: with parse_special=False the oracle still emitted `<tool_response>` as one
        # token and mine emitted four, and the three disagreements were exactly the type-4 cases while every
        # type-3 case agreed.  Treating both classes alike costs 3 strings in 1229 and silently changes a chat
        # prompt, because `<|im_end|>` decomposed into ordinary pieces is not the token the model expects.
        self.special_tokens: dict[str, int] = {}
        if token_types:
            for i, ty in enumerate(token_types):
                if ty in (3, 4):
                    if i >= len(tokens):
                        raise ValueError("missing special token at id %d" % i)
                    # Empty placeholders decode to no bytes but matching an
                    # empty literal would inject IDs between all characters.
                    if tokens[i]:
                        self.special_tokens[tokens[i]] = i
        always = [t for t, i in self.special_tokens.items() if token_types and token_types[i] == 4]
        self.control_tokens = [t for t, i in self.special_tokens.items() if token_types and token_types[i] == 3]
        # Longest literal first, or `<|im_end|>` could match a shorter prefix of itself.  `regex.escape` so a
        # token containing regex metacharacters (several do: `<|`, `[`, `(`) is matched literally.
        self._always_re = self._alt(always)
        self._special_re = self._alt(list(self.special_tokens))
        self._always_initial = self._common_initial(always)
        self._special_initial = self._common_initial(self.special_tokens)
        # Initialize once, rather than allocating a default dict and looking it up
        # through __dict__.setdefault on each encoded segment or decoded token.
        self._piece_ids: dict[str, list[int]] = {}
        # New pieces enter the trial zone; a repeated lookup promotes them to hot,
        # and a full cache evicts trial entries before hot ones.
        # next(iter(dict)) repeatedly walks deleted slots from the start
        # under churn. Trial needs arbitrary promotion; hot is FIFO only.
        self._piece_trial: OrderedDict[str, None] = OrderedDict()
        self._piece_hot: deque[str] = deque()
        self._piece_lock = threading.Lock()  # mutations spanning the three cache dictionaries
        self._bytes_cache: dict[int, bytes] = {}
        # How far a special-token match can look ahead of where it starts (PromptEncoder's margin).
        self.max_special_len = max((len(t) for t in self.special_tokens), default=1)
        self._has_nl_special = any("\n" in t for t in self.special_tokens)
        if os.getenv("STRATA_TOKENIZER_DECIMAL_FAST") == "1":
            self.enable_decimal_fast()

    def enable_swift_decimal(self) -> bool:
        """Keep the existing measured Swift-pack activation."""
        if self.pre not in ("qwen4", "qwen35") or len(self.tokens) != _SWIFT_QWEN4_VOCAB:
            return False
        return self.enable_decimal_fast()

    def enable_decimal_fast(self) -> bool:
        """Optional equivalent accelerator selected by actual split rule and vocabulary."""
        if self._swift_digits is not None:
            return True
        if pre_tokenizer_kind(self.pre) != "qwen35" or any(
            t and t[0] in _ASCII_DECIMAL for t in self.special_tokens
        ):
            return False
        ids = {ch: self.ids[ch] for ch in _ASCII_DECIMAL if ch in self.ids}
        if len(ids) != 10:
            return False
        # The Qwen split rule emits one match per Unicode numeric character.
        # ASCII digits are identity-mapped bytes; the ten pieces cannot merge.
        self._swift_digits = ids
        # The current Swift digit IDs fit in a byte. Check the actual pack,
        # not the numerical order or contiguity of those IDs.
        self._swift_digit_table = (bytes.maketrans(b"0123456789", bytes(ids.values()))
                                   if all(0 <= i <= 255 for i in ids.values()) else None)
        # Combine only consecutive ASCII digit matches. The original \p{N}
        # alternative still handles all other Unicode numbers one at a time;
        # neither a word/mark nor a punctuation alternative can absorb a digit.
        grouped = regex.compile(QWEN35_PATTERN.replace(r"|\p{N}", r"|[0-9]+|\p{N}", 1))
        self._swift_group_split = grouped.findall
        self._swift_group_iter = grouped.finditer
        return True

    def _swift_grouped(self, text: str) -> bool:
        return (self._swift_group_split is not None and len(text) >= _SWIFT_GROUPED_MIN
                and _SWIFT_ASCII_NUMBER_RUN.search(text) is not None)

    @staticmethod
    def _alt(literals: list[str]):
        if not literals:
            return None
        return regex.compile("|".join(regex.escape(s) for s in sorted(literals, key=len, reverse=True)))

    # -------------------------------------------------------------- constructors
    @classmethod
    def _from_gguf_metadata(cls, md: dict) -> "Tokenizer":
        model = md.get("tokenizer.ggml.model")
        if model in ("plamo2", "plamo3"):
            if "tokenizer.ggml.tokens" not in md:
                raise ValueError("GGUF is missing tokenizer.ggml.tokens; it does not carry a tokenizer")
            special = {k: int(md[k]) for k in md
                       if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")}
            return Plamo3Tokenizer(
                list(md["tokenizer.ggml.tokens"]),
                list(md.get("tokenizer.ggml.scores") or []) or None,
                list(md.get("tokenizer.ggml.token_type") or []) or None,
                special,
            )
        need = ["tokenizer.ggml.tokens", "tokenizer.ggml.merges"]
        missing = [k for k in need if k not in md]
        if missing:
            raise ValueError("GGUF is missing %s; it does not carry a tokenizer" % ", ".join(missing))
        if model != "gpt2":
            raise ValueError("expected a byte-level BPE tokenizer (model 'gpt2'), got %r" % model)
        special = {k: int(md[k]) for k in md
                   if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")}
        tok = cls(list(md["tokenizer.ggml.tokens"]), list(md["tokenizer.ggml.merges"]),
                  list(md.get("tokenizer.ggml.token_type") or []) or None,
                  md.get("tokenizer.ggml.pre", "qwen35"), special)
        if _swift_gguf_layout(md):
            tok.enable_swift_decimal()
        return tok

    @classmethod
    def from_gguf(cls, path) -> "Tokenizer":
        return cls._from_gguf_metadata(_load_gguf_metadata(path))

    @classmethod
    def from_hf(cls, tokenizer_json, pre: str = "gpt-4o", special_ids: dict[str, int] | None = None) -> "Tokenizer":
        """Load a Hugging Face `tokenizer.json` (or HF directory containing `tokenizer.json`)."""
        p = pathlib.Path(tokenizer_json)
        if p.is_dir():
            p = p / "tokenizer.json"
        t = json.loads(p.read_text(encoding="utf-8"))
        m = t["model"]
        if m.get("type") != "BPE":
            raise ValueError("expected a BPE tokenizer.json, got %r" % m.get("type"))
        ids = dict(m["vocab"])
        types: dict[int, int] = {}
        for a in t.get("added_tokens", []):
            token, index = a["content"], a["id"]
            if type(index) is not int:
                raise ValueError("tokenizer.json added token ids must be integers")
            if token in ids and ids[token] != index:
                raise ValueError("tokenizer.json assigns conflicting ids to an added token")
            ids[token] = index
            types[index] = 3 if a.get("special") else 4
        if not ids:
            raise ValueError("tokenizer.json has an empty vocabulary")
        if not all(type(i) is int for i in ids.values()):
            raise ValueError("tokenizer.json token ids must be integers")
        if min(ids.values()) < 0:
            raise ValueError("tokenizer.json contains a negative token id")
        n = max(ids.values()) + 1
        # Validate density before allocating the vocabulary table. Exactly n
        # unique in-range ids imply no holes; no second holes list is needed.
        if n != len(ids):
            raise ValueError("tokenizer.json needs one distinct token per id with no holes")
        tokens: list[str | None] = [None] * n
        for tok, i in ids.items():
            if tokens[i] is not None:
                raise ValueError("duplicate tokenizer.json id %d" % i)
            tokens[i] = tok
        merges = [mg if isinstance(mg, str) else " ".join(mg) for mg in m["merges"]]
        sp = dict(special_ids or {})
        tok_cfg = p.parent / "tokenizer_config.json"
        if not sp and tok_cfg.is_file():
            try:
                tc = json.loads(tok_cfg.read_text(encoding="utf-8"))
                eos = tc.get("eos_token")
                if isinstance(eos, dict):
                    eos = eos.get("content")
                if isinstance(eos, str) and eos in ids:
                    sp["tokenizer.ggml.eos_token_id"] = int(ids[eos])
            except (OSError, json.JSONDecodeError, ValueError, TypeError, KeyError):
                pass
        return cls([str(x) for x in tokens], merges, [types.get(i, 1) for i in range(n)], pre, sp,
                   ignore_merges=m.get("ignore_merges"))

    # -------------------------------------------------------------- the algorithm
    def _bpe(self, word: str) -> list[str]:
        """Merge `word` (already byte-mapped) by LOWEST RANK first, repeatedly - not left to right.

        Applying merges in list order rather than rank order is the classic BPE bug: it produces a different
        segmentation and a plausible token count.

        A word longer than HEAP_MIN symbols (a long CJK run, a minified blob: one pre-token piece of thousands of
        bytes) goes to _bpe_heap, which applies the same merges in the same order without rescanning every pair
        after each merge (#268: that rescan is O(n^2) and took seconds on an 8K-character CJK run).
        """
        if len(word) > self.HEAP_MIN:
            return self._bpe_heap(word)
        # `self` is read ONCE, here.  #1385: an interpreter (CPython 3.14.4) was seen handing this frame an int
        # for `self` partway through the scan (`'int' object has no attribute 'ranks'`).  Nothing in this class
        # can do that (no cache, decorator, slots or callback; a thread hammering test cannot make it happen),
        # so the scan below works on a local and no longer re-reads `self` once per symbol pair.
        ranks_get = self.ranks.get
        parts = list(word)
        while len(parts) > 1:
            best, best_rank = None, None
            for i in range(len(parts) - 1):
                r = ranks_get((parts[i], parts[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = i, r
            if best is None:
                break
            parts[best:best + 2] = [parts[best] + parts[best + 1]]
        return parts

    HEAP_MIN = 64       # words up to this many symbols keep the scan above, unchanged

    def _bpe_heap(self, word: str, *, count_only=False) -> list[str] | int:
        """Lowest-rank / leftmost merge, with bounded metadata for large byte pieces.

        Heap entries need only rank and position: recomputing the current
        pair rank rejects stale entries without retaining their old symbol
        strings. An equal-ranked current pair is still a valid candidate.
        """
        n = len(word)
        if not n:
            return 0 if count_only else []
        ranks_get = self.ranks.get
        heappop, heappush = heapq.heappop, heapq.heappush
        heap = []
        left = word[0]
        for i in range(n - 1):
            right = word[i + 1]
            r = ranks_get((left, right))
            if r is not None:
                heap.append((r, i))
            left = right
        ids = self.ids
        def count_parts(parts):
            total = 0
            for part in parts:
                if part is not None:
                    if part not in ids:
                        raise KeyError("BPE produced a token outside the vocabulary: %r" % part)
                    total += 1
            return total
        if not heap:
            return count_parts(word) if count_only else list(word)
        parts = list(word)
        # Long CJK and minified files no longer need two n-sized lists of
        # boxed Python integer neighbors. Keep the small-piece path cheap.
        if n >= 8192 and n < (1 << 31):
            nxt, prv = array("i", range(1, n + 1)), array("i", range(-1, n - 1))
        else:
            nxt, prv = list(range(1, n + 1)), list(range(-1, n - 1))
        nxt[-1] = -1
        heapq.heapify(heap)
        while heap:
            rank, i = heappop(heap)
            j = nxt[i]
            left = parts[i]
            if left is None or j < 0 or ranks_get((left, parts[j])) != rank:
                continue
            right = parts[j]
            merged = left + right
            parts[i] = merged
            parts[j] = None
            k = nxt[j]
            nxt[i] = k
            if k >= 0:
                prv[k] = i
                r = ranks_get((merged, parts[k]))
                if r is not None:
                    heappush(heap, (r, i))
            p = prv[i]
            if p >= 0:
                r = ranks_get((parts[p], merged))
                if r is not None:
                    heappush(heap, (r, p))
        return count_parts(parts) if count_only else [s for s in parts if s is not None]

    PIECE_CACHE_MAX = 200_000    # pre-tokenizer pieces remembered (an agent resends its whole history every turn)
    PIECE_CACHE_MAX_LEN = 256    # skip caching giant base64 / minified blobs

    def clear_caches(self) -> None:
        """Drop cached piece encodings when a model unloads."""
        with self._piece_lock:
            self._piece_ids.clear()
            self._piece_trial.clear()
            self._piece_hot.clear()

    def _remember_piece(self, piece: str, got: list[int]) -> None:
        max_cache = self.PIECE_CACHE_MAX
        if max_cache <= 0 or len(piece) > self.PIECE_CACHE_MAX_LEN:
            return
        ids = self._piece_ids
        trial = self._piece_trial
        hot = self._piece_hot
        with self._piece_lock:
            # Two threads may merge the same cold piece outside the lock.
            # Recheck before evicting, so the later insertion cannot waste a slot.
            if piece in ids:
                return
            while len(ids) >= max_cache:
                old = trial.popitem(last=False)[0] if trial else hot.popleft()
                del ids[old]
            ids[piece] = got
            trial[piece] = None

    @staticmethod
    def _map_piece(piece: str) -> str:
        if piece.isascii():
            if len(piece) == 1:
                mapped = _BYTE_ALPHABET[ord(piece)]
            elif not piece or (piece.isprintable() and " " not in piece):
                # Visible ASCII (0x21–0x7e) is already the BPE alphabet.
                mapped = piece
            else:
                mapped = charmap_decode(piece.encode("ascii"), "strict", _BYTE_ALPHABET)[0]
        else:
            mapped = charmap_decode(piece.encode("utf-8"), "strict", _BYTE_ALPHABET)[0]
        return mapped

    def _piece_ids_miss(self, piece: str) -> list[int]:
        mapped = self._map_piece(piece)
        direct = self.ids.get(mapped) if self.ignore_merges else None
        if direct is not None:
            got = [direct]
        else:
            got = []
            ids_get = self.ids.get
            for tok in self._bpe(mapped):
                i = ids_get(tok)
                if i is None:
                    raise KeyError("BPE produced a token outside the vocabulary: %r" % tok)
                got.append(i)
        self._remember_piece(piece, got)
        return got

    def _pieces_for(self, text, grouped=False):
        if grouped:
            if len(text) >= 262144:
                return (m.group() for m in self._swift_group_iter(text))
            return self._swift_group_split(text)
        if len(text) >= 262144 and self._stream_split is not None:
            return (m.group() for m in self._stream_split(text))
        return self._split(text)

    def _large_piece_count(self, piece):
        mapped = self._map_piece(piece)
        if self.ignore_merges and mapped in self.ids:
            return 1
        if len(mapped) > self.HEAP_MIN:
            return self._bpe_heap(mapped, count_only=True)
        # Small pieces still consult the same validation and cache.
        return len(self._piece_ids_miss(piece))

    def _encode_plain(self, text: str, out: list[int] | None = None,
                      marks: list | None = None, base: int = 0) -> list[int]:
        # Special-delimited runs append directly; never make a full temporary ID list.
        if out is None:
            out = []
        digits = self._swift_digits
        if (digits is not None and len(text) >= _SWIFT_DECIMAL_MIN
                and text.isascii() and text.isdecimal()):
            table = self._swift_digit_table
            out.extend(text.encode("ascii").translate(table) if table is not None
                       else map(digits.__getitem__, text))
            return out
        # A piece's ids depend on the piece alone, so repeated pieces (most of a resent conversation) are looked up
        # instead of merged again.  The ids are the ones _bpe gives: this only skips the work.
        cache = self._piece_ids
        cache_get = cache.get
        trial = self._piece_trial
        hot = self._piece_hot
        cache_lock = self._piece_lock
        out_extend = out.extend
        miss = self._piece_ids_miss
        grouped = self._swift_grouped(text) if digits is not None else False
        table = self._swift_digit_table
        mark_lines = marks is not None and not self._has_nl_special and len(text) >= 1024
        offset, next_mark = 0, 0
        for piece in self._pieces_for(text, grouped):
            if mark_lines:
                # A complete newline piece cannot absorb the following non-space
                # character. Keep that lookahead in the reuse margin. Count grouped
                # Swift digits too, even though they bypass the usual BPE path below.
                if (offset >= next_mark and offset and text[offset - 1] == "\n"
                        and piece and (piece[0].isascii() or piece[0].isalpha()) and not piece[0].isspace()):
                    marks.append((base + offset, len(out)))
                    next_mark = offset + 512
                offset += len(piece)
            if grouped and len(piece) > 1 and piece.isascii() and piece.isdecimal():
                out_extend(piece.encode("ascii").translate(table) if table is not None and len(piece) >= 8
                           else map(digits.__getitem__, piece))
                continue
            got = cache_get(piece)
            if got is None:
                got = miss(piece)
            elif piece in trial:
                # A cache hit retains an immutable ID list even if another
                # thread evicts it. Recheck membership before moving zones.
                with cache_lock:
                    if piece in trial:
                        del trial[piece]
                        hot.append(piece)
            out_extend(got)
        return out

    def _count_plain(self, text: str) -> int:
        if (self._swift_digits is not None and len(text) >= _SWIFT_DECIMAL_MIN
                and text.isascii() and text.isdecimal()):
            return len(text)
        cache_get = self._piece_ids.get
        miss = self._piece_ids_miss
        total = 0
        grouped = self._swift_grouped(text) if self._swift_digits is not None else False
        for piece in self._pieces_for(text, grouped):
            if grouped and len(piece) > 1 and piece.isascii() and piece.isdecimal():
                total += len(piece)
                continue
            got = cache_get(piece)
            if got is None and len(piece) > max(self.PIECE_CACHE_MAX_LEN, 4096):
                total += self._large_piece_count(piece)
            else:
                total += len(got if got is not None else miss(piece))
        return total

    @staticmethod
    def _common_initial(literals):
        initials = {literal[0] for literal in literals if literal}
        return next(iter(initials)) if len(initials) == 1 else None

    def _skip_special_search(self, text: str, pat, plain) -> bool:
        if not isinstance(plain, (list, tuple)):
            return False
        initial = (self._special_initial if pat is self._special_re else
                   self._always_initial if pat is self._always_re else None)
        return initial is not None and initial not in text

    def _encode_matching(self, text: str, pat, plain=(), marks: list | None = None) -> list[int]:
        """Encode `text`, emitting any literal `pat` matches as single tokens and BPE-ing the rest.

        The split happens on the RAW text, before the byte mapping, because a special token's string is a
        literal to match rather than bytes to decompose.  Everything between the matches is tokenized
        normally - which is why a near-miss like `<|im_star` still costs ordinary tokens.  A match that starts
        inside one of the `plain` (start, end) spans is left to the text around it (#537).

        `marks`, when given, receives (end of the match in `text`, ids so far) for matches and safe line boundaries: the points where
        the encoding of a longer text with the same beginning can resume (PromptEncoder).
        """
        if pat is None:
            return self._encode_plain(text, marks=marks)
        digits = self._swift_digits
        if (digits is not None and len(text) >= _SWIFT_DECIMAL_MIN
                and (pat is self._always_re or pat is self._special_re)
                and text.isascii() and text.isdecimal()):
            table = self._swift_digit_table
            return list(text.encode("ascii").translate(table) if table is not None
                        else map(digits.__getitem__, text))
        if self._skip_special_search(text, pat, plain):
            return self._encode_plain(text, marks=marks)
        out: list[int] = []
        pos = 0
        # Matches arrive in text order. For reusable span sequences, consume each
        # span once instead of scanning the entire list for every literal match.
        # Sorting a copy handles unsorted/overlapping input without mutating it.
        # Other iterables keep the original consumption semantics below.
        span_sequence = isinstance(plain, (list, tuple)) and bool(plain)
        if span_sequence:
            spans = iter(sorted(plain))
            upcoming = next(spans, None)
            plain_end = 0
        for m in pat.finditer(text):
            start = m.start()
            if span_sequence:
                while upcoming is not None and upcoming[0] <= start:
                    plain_end = max(plain_end, upcoming[1])
                    upcoming = next(spans, None)
                if start < plain_end:
                    continue
            elif plain and any(a <= start < b for a, b in plain):
                continue
            if start > pos:
                self._encode_plain(text[pos:start], out, marks, pos)
            out.append(self.special_tokens[m.group(0)])
            pos = m.end()
            if marks is not None:
                marks.append((pos, len(out)))
        if pos < len(text):
            self._encode_plain(text[pos:], out, marks, pos)
        return out

    def encode(self, text: str, parse_special: bool = False, plain=()) -> list[int]:
        """Tokenize `text`.

        `parse_special` controls only the type-3 CONTROL literals such as `<|im_end|>`; the type-4
        USER_DEFINED ones such as `<think>` are matched either way.  See the note in `__init__`.
        `plain`: (start, end) spans of `text` that are ordinary text even where they spell a literal - a
        `</think>` quoted in a message (#537) - and are tokenized with the text around them.
        """
        return self._encode_matching(text, self._special_re if parse_special else self._always_re, plain)

    def encode_marked(self, text: str, parse_special: bool = False, plain=()) -> tuple[list[int], list[tuple[int, int]]]:
        """Return IDs and (character offset, ID count) for special tokens and safe line breaks."""
        marks: list[tuple[int, int]] = []
        return self._encode_matching(text, self._special_re if parse_special else self._always_re, plain, marks), marks

    _builtin_encode_marked = encode_marked

    def _encode_count_matching(self, text: str, pat, plain=()) -> int:
        if pat is None:
            return self._count_plain(text)
        if (self._swift_digits is not None and len(text) >= _SWIFT_DECIMAL_MIN
                and (pat is self._always_re or pat is self._special_re)
                and text.isascii() and text.isdecimal()):
            return len(text)
        if self._skip_special_search(text, pat, plain):
            return self._count_plain(text)
        total = 0
        pos = 0
        span_sequence = isinstance(plain, (list, tuple)) and bool(plain)
        if span_sequence:
            spans = iter(sorted(plain))
            upcoming = next(spans, None)
            plain_end = 0
        for m in pat.finditer(text):
            start = m.start()
            if span_sequence:
                while upcoming is not None and upcoming[0] <= start:
                    plain_end = max(plain_end, upcoming[1])
                    upcoming = next(spans, None)
                if start < plain_end:
                    continue
            elif plain and any(a <= start < b for a, b in plain):
                continue
            if start > pos:
                total += self._count_plain(text[pos:start])
            total += 1
            pos = m.end()
        if pos < len(text):
            total += self._count_plain(text[pos:])
        return total

    def encode_count(self, text: str, parse_special: bool = False, plain=()) -> int:
        """len(encode(...)) without materializing the id list."""
        return self._encode_count_matching(
            text, self._special_re if parse_special else self._always_re, plain)

    def token_bytes(self, i: int) -> bytes:
        """The raw bytes of one token (a multi-byte character can be split across tokens)."""
        cache = self._bytes_cache
        b = cache.get(i)
        if b is None:
            if i < 0 or i >= len(self.tokens):
                raise IndexError("token id %d is outside the vocabulary (%d)" % (i, len(self.tokens)))
            if self.token_types and i < len(self.token_types) and self.token_types[i] in (3, 4):
                # a special token's string is the literal text (DeepSeek's `<｜User｜>`, `｜DSML｜` hold characters outside
                # the byte alphabet); for Qwen's ASCII specials it is the same bytes the alphabet would give
                b = cache[i] = self.tokens[i].encode("utf-8")
                return b
            token = self.tokens[i]
            try:
                b = cache[i] = charmap_encode(token, "strict", _BYTE_CODES)[0]
            except UnicodeEncodeError as exc:
                ch = token[exc.start]
                raise KeyError("token %d contains a character outside the byte alphabet: %r" % (i, ch)) from None
        return b

    _builtin_token_bytes = token_bytes

    def decode(self, ids: list[int], errors: str = "replace") -> str:
        # A bytes join materializes one buffer descriptor per token. Keep
        # short decodes cheap but bound overhead on long contexts. Decode
        # once at the end so split UTF-8 and strict error offsets are exact.
        if isinstance(ids, (list, tuple)) and len(ids) < 1024:
            return b"".join(map(self.token_bytes, ids)).decode("utf-8", errors=errors)
        raw = bytearray()
        token_bytes = self.token_bytes
        if getattr(token_bytes, "__func__", None) is Tokenizer._builtin_token_bytes:
            # A warm block reads cached bytes in C; a miss takes the
            # ordinary validated lookup, in token order. Work in bounded
            # blocks so joining 1M tokens needs no 1M buffer descriptors.
            remaining = iter(ids)
            cached = self._bytes_cache.__getitem__
            while block := list(islice(remaining, 4096)):
                try:
                    data = b"".join(map(cached, block))
                except KeyError:
                    data = b"".join(map(token_bytes, block))
                raw.extend(data)
        else:
            for i in ids:
                raw.extend(token_bytes(i))
        return raw.decode("utf-8", errors=errors)


# ------------------------------------------------------------------ incremental prompts (#567)
def common_prefix_len(a: str, b: str) -> int:
    """Length of the longest common prefix, by slices (C speed) rather than a loop over characters."""
    n = min(len(a), len(b))
    # Append-only turns need no slices. For edits only slice the new
    # text, at most 64 KiB per probe even with four-byte characters.
    if n >= 4096 and (a.startswith(b) if len(a) >= len(b) else b.startswith(a)):
        return n
    lo, step = 0, 4096
    while lo < n:                                       # whole chunks first, doubling
        hi = min(n, lo + step)
        if not a.startswith(b[lo:hi], lo, hi):
            break
        lo, step = hi, min(step * 2, 16384)
    else:
        return n
    while hi - lo > 1:                                  # the first difference is in [lo, hi): bisect it
        mid = (lo + hi) // 2
        if a.startswith(b[lo:mid], lo, mid):
            lo = mid
        else:
            hi = mid
    return lo


def plain_agree_until(a, b, limit: int) -> int:
    """The first position below `limit` where the `plain` spans (#537) of two texts differ - a position inside a
    span in one and not in the other - or `limit`.  Spans are (start, end), sorted and disjoint."""
    if a is b or a == b:
        return limit
    def clip(spans):
        for x, y in spans:
            if x >= limit:
                break
            if y > x:
                yield x, min(y, limit)
    for ca, cb in zip_longest(clip(a), clip(b)):
        if ca is None or cb is None:
            return (ca or cb)[0]
        if ca != cb:
            return min(ca[0], cb[0]) if ca[0] != cb[0] else min(ca[1], cb[1])
    return limit


def _canonical_plain(plain, n):
    if not plain:
        return ()
    merged=[]
    for a,b in sorted(map(tuple,plain)):
        a,b=max(0,a),min(n,b)
        if a>=b:
            continue
        if merged and a<=merged[-1][1]:
            if b>merged[-1][1]:
                merged[-1]=(merged[-1][0],b)
        else:
            merged.append((a,b))
    return tuple(merged)


class _ResumeMarks:
    """Packed offsets/counts with a list-like append for the BPE traversal."""
    __slots__=("ends","counts","char_base","id_base")

    def __init__(self, ends=None, counts=None, char_base=0, id_base=0):
        self.ends=array("Q") if ends is None else ends
        self.counts=array("Q") if counts is None else counts
        self.char_base,self.id_base=char_base,id_base

    def append(self, pair):
        end,count=pair
        self.ends.append(self.char_base+end)
        self.counts.append(self.id_base+count)


class PromptEncoder:
    """`tok.encode(text, parse_special=True, plain=...)` for chat prompts, reusing the ids of an earlier prompt.

    A chat client sends the whole conversation every turn, and the rendered prompt of turn n+1 starts with most of
    turn n's.  Running BPE over all of it again costs hundreds of milliseconds at 100K tokens, even when the engine
    reuses the whole prefix.  Reuse the IDs through a shared special token or a safe line boundary
    and encode the rest.

    WHY THAT IS EXACT.  Encoding splits the text at special-token matches and BPE-encodes each stretch between two
    matches on its own (`_encode_matching`): nothing crosses a match.  Whether a match is taken at position q
    depends only on text[q : q + max_special_len] and on whether q lies inside a `plain` span (#537: a </think>
    quoted in a message is text).  So if the two texts agree up to L and their plain spans agree below L, every
    decision the scan makes at a position before c = the end of some match, with c + max_special_len - 1 <= L, is
    the same for both - the same matches, the same stretches, the same ids up to c - and from c the scan starts
    afresh, exactly as it does on text[c:] with the spans shifted by c.  Hence encode(new) == ids_old[:ids at c] +
    encode(new[c:]).  For a line boundary the next character must also agree. The BPE tokenizer records
    such a mark only between whole pieces after a newline followed by a non-space character, and only
    when no special token can cross that newline.

    A few recent prompts are kept (one per conversation: a prompt replaces the one it continues, that is, one whose
    text it reuses for more than half; a prompt that shares only the template's head with every entry is a new
    entry), so a second client does not evict the first.  `encode(..., store=False)` reads the kept prompts without
    writing one (a token count is not a conversation's turn).  The tokenizer needs `encode_marked` and
    `max_special_len`.
    """

    def __init__(self, tok, keep: int = 4):
        self.tok, self.keep = tok, max(1, int(keep))
        # (text, plain spans, ids, mark ends, mark counts)
        self.entries: list[tuple[str, tuple, list[int], array, array]] = []
        self.lock = threading.Lock()
        self._cold_lock = threading.Lock()
        self.last_reused = 0                            # characters taken from an earlier prompt (for tests)

    def _source(self, text, plain, promote=False):
        """Return (exact hit, source, mark index, char cut, ID cut, shifted spans).

        Count and encode must use identical margins and tie-breaking. Check
        every exact hit before probing other clients' long shared prefixes.
        """
        with self.lock:
            entries = self.entries                      # replaced, never changed in place
        for e in entries:
            if e[0] == text and e[1] == plain:
                if promote and e is not entries[0]:
                    with self.lock:
                        if any(item is e for item in self.entries):
                            self.entries = [e] + [item for item in self.entries if item is not e]
                return True, e, -1, len(text), len(e[2]), ()
        margin = max(1, self.tok.max_special_len - 1)
        src, cut_k = None, -1
        best = -1
        for e in entries:
            # Entries without a usable mark cannot supply any IDs. A tie
            # must keep the earlier entry, including on a concurrent forget.
            if not e[3] or e[3][-1] <= best or min(len(e[0]), len(text)) - margin <= best:
                continue
            same = plain_agree_until(e[1], plain, common_prefix_len(e[0], text))
            k = bisect.bisect_right(e[3], same - margin) - 1
            if k >= 0 and e[3][k] > best:
                src, cut_k, best = e, k, e[3][k]
        if src is None:
            return False, None, -1, 0, 0, plain
        rest = tuple((max(x - best, 0), y - best) for x, y in plain if y > best)
        return False, src, cut_k, best, src[4][cut_k], rest

    def encode(self, text: str, plain=(), store: bool = True) -> list[int]:
        plain = _canonical_plain(plain,len(text))
        source = self._source(text, plain, promote=store)
        if store and len(text) - source[3] > 8192:
            # Only long cache misses wait. Re-check after another request may have
            # populated the prefix. Never hold the entries lock during tokenization.
            with self._cold_lock:
                return self._encode_with(text, plain, store, self._source(text, plain, promote=True))
        return self._encode_with(text, plain, store, source)

    def _encode_with(self, text, plain, store, source):
        exact, src, cut_k, c, n, rest = source
        if exact:
            self.last_reused = c
            return list(src[2])
        # A count-only request consumes no new marks. Keep support for
        # external tokenizers whose only promised API is encode_marked.
        if not store and type(self.tok) is Tokenizer:
            tail = self.tok.encode(text[c:], parse_special=True, plain=rest)
        elif store:
            resume = _ResumeMarks(src[3][:cut_k+1] if src is not None else None,
                                  src[4][:cut_k+1] if src is not None else None,c,n)
            if (type(self.tok) is Tokenizer and
                getattr(self.tok.encode_marked,"__func__",None) is Tokenizer._builtin_encode_marked):
                # Record directly into the retained packed mark arrays, not a
                # list of Python pairs that is split/copied after encoding.
                tail = self.tok._encode_matching(text[c:],self.tok._special_re,rest,resume)
            else:
                tail, marks = self.tok.encode_marked(text[c:], parse_special=True, plain=rest)
                for mark in marks:
                    resume.append(mark)
        else:
            tail, _ = self.tok.encode_marked(text[c:], parse_special=True, plain=rest)
        if src is None:
            ids = tail
        else:
            ids = src[2][:n]
            ids.extend(tail)
        self.last_reused = c
        if not store:
            return ids
        ends,counts=resume.ends,resume.counts
        # every rendered prompt starts with the template's header, so sharing a special boundary does not make two
        # prompts one conversation: only the entry whose text is mostly reused is replaced
        old = src if src is not None and 2 * src[3][cut_k] > len(src[0]) else None
        with self.lock:
            # Another request can finish the same cold encode while we are in
            # BPE. Keep only one copy; duplicates would evict unrelated chats.
            entry = (text, plain, ids, ends, counts)
            self.entries = [entry] + [e for e in self.entries if e is not old and
                                      not (e[0] == text and e[1] == plain)][:self.keep - 1]
        return list(ids)

    def count(self, text: str, plain=()) -> int:
        """Token count of `text` with the same prefix reuse as encode(..., store=False), without copying the
        prefix's ids or storing an entry."""
        plain = _canonical_plain(plain,len(text))
        exact, _, _, c, n, rest = self._source(text, plain)
        if exact:
            self.last_reused = c
            return n
        encode_count = getattr(self.tok, "encode_count", None)
        if encode_count is not None:
            tail = encode_count(text[c:], parse_special=True, plain=rest)
        else:
            tail = len(self.tok.encode_marked(text[c:], parse_special=True, plain=rest)[0])
        self.last_reused = c
        return n + tail

    def forget(self, ids: list[int]) -> None:
        """The prompt with these ids was refused: it is not kept."""
        with self.lock:
            self.entries = [e for e in self.entries if e[2] != ids]


# ------------------------------------------------------------------ the pack's tokenizer/ directory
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


def _atomic_write_text(path: pathlib.Path, text: str, newline: str | None = None) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8", newline=newline)
        _atomic_replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _load_gguf_metadata(path) -> dict:
    tools_dir = str(pathlib.Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from gguf_reader import GGUFFile
    return GGUFFile(pathlib.Path(path)).metadata


def _write_tokenizer_pack(out_dir, tk: Tokenizer, pre_pattern_source: str, chat_template: str | None = None) -> dict:
    out = pathlib.Path(out_dir) / "tokenizer"
    out.mkdir(parents=True, exist_ok=True)
    is_o200k = pre_tokenizer_kind(tk.pre) == "o200k"
    cfg = {
        "model": "gpt2",
        "pre": tk.pre,
        "vocab_size": len(tk.tokens),
        "n_merges": len(tk.ranks),
        "special_ids": tk.special_ids,
        "add_bos_token": False,
        "ignore_merges": bool(getattr(tk, "ignore_merges", False)),
        # The pattern is SHIPPED, not recomputed by the reader: it is transcribed from llama.cpp for the
        # declared `pre` type, and a C++ port that re-derived it would be free to get `\p{M}` wrong again.
        "pre_pattern": O200K_PATTERN if is_o200k else QWEN35_PATTERN,
        "pre_pattern_source": pre_pattern_source,
    }
    if tk._swift_digits is not None:
        cfg["swift_gguf_decimal_v1"] = True
    _atomic_write_text(out / "vocab.json", json.dumps(tk.ids, ensure_ascii=False))
    _atomic_write_text(out / "merges.txt", "\n".join("%s %s" % k for k, _ in
                                                      sorted(tk.ranks.items(), key=lambda kv: kv[1])))
    _atomic_write_text(out / "token_type.json", json.dumps(tk.token_types))
    _atomic_write_text(out / "tokenizer.json", json.dumps(cfg, ensure_ascii=False, indent=1))
    if chat_template:
        _atomic_write_text(out / "chat_template.jinja", chat_template, newline="\n")
    return cfg


def extract(gguf_path, out_dir) -> dict:
    """Write the tokenizer into `<out_dir>/tokenizer/` so the engine never opens the weight shards for it."""
    md = _load_gguf_metadata(gguf_path)
    tk = Tokenizer._from_gguf_metadata(md)
    if isinstance(tk, Plamo3Tokenizer):
        # PLaMo uses scored pieces, not merge ranks. Keep the usual pack
        # filenames for discovery and preserve scores in vocabulary order.
        out = pathlib.Path(out_dir) / "tokenizer"
        vocab = {piece: i for i, piece in enumerate(tk.tokens)}
        if len(vocab) != tk.vocab_size:
            raise ValueError("PLaMo pack cannot represent duplicate vocabulary entries")
        model = md["tokenizer.ggml.model"]
        cfg = {"model": model, "pre": model, "vocab_size": tk.vocab_size,
               "n_merges": 0, "special_ids": tk.special_ids}
        out.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(out / "scores.json", json.dumps(tk.scores, allow_nan=False))
        _atomic_write_text(out / "token_type.json", json.dumps(tk.token_types))
        _atomic_write_text(out / "tokenizer.json", json.dumps(cfg, indent=1))
        if md.get("tokenizer.chat_template"):
            _atomic_write_text(out / "chat_template.jinja", md["tokenizer.chat_template"], newline="\n")
        _atomic_write_text(out / "vocab.json", json.dumps(vocab, ensure_ascii=False))
        return cfg
    is_o200k = pre_tokenizer_kind(tk.pre) == "o200k"
    source = ("o200k / Inkling-2-Mini pre_tokenizer" if is_o200k
              else ".ref/llama.cpp src/llama-vocab.cpp L396 (LLAMA_VOCAB_PRE_TYPE_QWEN35)")
    # the model's own chat template: fine-tunes change it (Swift 1.5 differs from Qwen3.8-Flash-Next's)
    return _write_tokenizer_pack(out_dir, tk, source, md.get("tokenizer.chat_template"))


def extract_hf(model_dir, out_dir, pre: str = "gpt-4o", special_ids: dict[str, int] | None = None) -> dict:
    """extract() for a model shipped as official HF files (tokenizer.json + chat_template.jinja), no GGUF."""
    src = pathlib.Path(model_dir)
    tk = Tokenizer.from_hf(src / "tokenizer.json", pre, special_ids or {})
    tpl_path = src / "chat_template.jinja"
    tpl = tpl_path.read_text(encoding="utf-8") if tpl_path.exists() else None
    return _write_tokenizer_pack(out_dir, tk, "%s/tokenizer.json pre_tokenizer" % src.name, tpl)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true", help="round-trip a corpus and report")
    args = ap.parse_args()
    cfg = extract(args.gguf, args.out)
    print("tokenizer/: vocab %d, merges %d, pre %s, specials %s"
          % (cfg["vocab_size"], cfg["n_merges"], cfg["pre"], cfg["special_ids"]))
    if args.check:
        tk = Tokenizer.from_gguf(args.gguf)
        corpus = ["", "Hello, world!", "  leading and trailing  ", "a\n\n\nb",
                  "def f(x):\n\treturn x  # comment\n", "\u4f60\u597d\uff0c\u4e16\u754c", "\u0645\u0631\u062d\u0628\u0627",
                  "\U0001f600\U0001f680\U0001f1fa\U0001f1f8", "e\u0301\u0301 combining", "\x00\x01\x7f control",
                  "\u00a0non-breaking\u00a0space", "1234567890", "MixedCASE_and-dashes", "\r\n\r\n", "\u2028\u2029",
                  "x" * 5000]
        bad = 0
        for s in corpus:
            ids = tk.encode(s)
            back = tk.decode(ids)
            if back != s:
                print("  *** ROUND TRIP FAILED *** %r -> %d ids -> %r" % (s[:40], len(ids), back[:40]))
                bad += 1
        print("round trip: %d strings, %d failed" % (len(corpus), bad))
        return 0 if bad == 0 else 1
    return 0


class Plamo3Tokenizer:
    """PLaMo 2 / PLaMo 3 backward-DP tokenizer with <0xXX> byte fallback.

    Matches pfnet/plamo-3-translate tokenization_plamo.py:
    - Backward dynamic programming minimizing (scores[i + len] - score) with longest-match tie-break
    - UTF-8 byte fallback via <0x00>..<0xFF> tokens
    - Special <|plamo:*|> control tokens (type 3) matched when parse_special=True; USER_DEFINED (type 4) always matched
    """

    _INVALID_SCORE = -20000000
    _UNKNOWN_SCORE = -10000000
    _SPECIAL_SPLIT_RE = regex.compile(r"(<\|plamo:[^|\s]{1,64}\|>)")
    _SPACES_RE = regex.compile(r" {2,}")
    _REPEAT_RE = regex.compile(r"(.)\1{3,}")

    def __init__(self, tokens: list[str], scores: list[float] | None = None,
                 token_types: list[int] | None = None,
                 special_ids: dict[str, int] | None = None):
        self.tokens = list(tokens)
        self.vocab_size = len(self.tokens)
        if scores is not None and len(scores) != self.vocab_size:
            raise ValueError(f"scores length ({len(scores)}) must match vocab_size ({self.vocab_size})")
        if token_types is not None and len(token_types) != self.vocab_size:
            raise ValueError(f"token_types length ({len(token_types)}) must match vocab_size ({self.vocab_size})")
        self.scores = list(scores) if scores is not None else [0.0] * self.vocab_size
        self.token_types = list(token_types) if token_types is not None else [1] * self.vocab_size
        self.special_ids: dict[str, int] = {}
        for k, v in (special_ids or {}).items():
            short = k.removeprefix("tokenizer.ggml.").removesuffix("_token_id")
            self.special_ids[short] = int(v)
            self.special_ids[k] = int(v)
        self.special_ids.setdefault("unk", 0)
        self.special_ids.setdefault("bos", 1)
        self.special_ids.setdefault("eos", 1)
        self.special_ids.setdefault("pad", 3)

        self._byte_ids: dict[int, int] = {}
        self._control_map: dict[str, int] = {}
        self._always_map: dict[str, int] = {}
        self._pieces: dict[str, tuple[int, int]] = {}
        lengths: dict[str, set[int]] = {}
        self._segment_cache = OrderedDict()
        self._segment_lock = threading.Lock()
        self._token_bytes: list[bytes] = [b""] * self.vocab_size

        for idx, tok in enumerate(self.tokens):
            tt = self.token_types[idx]
            if len(tok) == 6 and tok.startswith("<0x") and tok.endswith(">"):
                h = tok[3:5]
                if all(c in "0123456789abcdefABCDEF" for c in h):
                    bval = int(h, 16)
                    self._byte_ids[bval] = idx
                    self._token_bytes[idx] = bytes([bval])
                    continue
            self._token_bytes[idx] = tok.encode("utf-8", errors="replace")
            if tt == 3 or (tok.startswith("<|plamo:") and tok.endswith("|>")):
                self._control_map[tok] = idx
                if tt == 4:
                    self._always_map[tok] = idx
                continue
            if tt == 4:
                self._always_map[tok] = idx
                continue
            if tok:
                raw_score = float(self.scores[idx])
                if not math.isfinite(raw_score):
                    raise ValueError(f"non-finite score at token id {idx}: {raw_score}")
                qscore = int(round(raw_score * 10000.0))
                # Duplicate spellings prefer the highest score, then the first ID.
                prev = self._pieces.get(tok)
                if prev is None or qscore > prev[1]:
                    self._pieces[tok] = (idx, qscore)
                lengths.setdefault(tok[0], set()).add(len(tok))

        # Probe one candidate per distinct length, not every vocabulary entry
        # starting with a common character. Longer pieces win equal DP costs.
        self._lengths = {ch: sorted(sizes) for ch, sizes in lengths.items()}
        self._max_piece = max((sizes[-1] for sizes in self._lengths.values()), default=1)
        self.control_tokens = list(self._control_map)
        self.special_tokens = {**self._always_map, **self._control_map}
        self.max_special_len = max(map(len, self.special_tokens), default=1)
        self._special_re = Tokenizer._alt(list(self.special_tokens))
        self._always_re = Tokenizer._alt(list(self._always_map))

    def token_bytes(self, i: int) -> bytes:
        if not 0 <= i < self.vocab_size:
            raise IndexError(f"token id {i} is outside the vocabulary ({self.vocab_size})")
        return self._token_bytes[i]

    def _dp_chunk(self, chunk, count_only=False):
        n = len(chunk)
        if not n:
            return 0 if count_only else []
        # DP only reads at most max_piece characters ahead. The terminal
        # cost is zero and every other ring cell is overwritten before use.
        # Round up to a power of two for inexpensive wraparound.
        ring = 1 << min(n, self._max_piece).bit_length()
        mask = ring - 1
        costs = [0] * ring
        # Count-only follows the winning edge without retaining a path or
        # constructing IDs. The full encoder stores only the chosen token
        # at each position; its vocabulary spelling determines the advance.
        lengths = [0] * ring if count_only else None
        from array import array
        path = None if count_only else array("i" if self.vocab_size < (1 << 31) else "q", [0]) * n
        lookup = self._pieces.get
        possible_lengths = self._lengths.get
        for i in range(n - 1, -1, -1):
            ch = chunk[i]
            best_cost = 10**18
            best_tok = -1
            best_size = 1
            for size in possible_lengths(ch, ()):
                end = i + size
                if end > n:
                    break
                match = lookup(ch if size == 1 else chunk[i:end])
                if match is not None:
                    tid, score = match
                    cand = costs[end & mask] - score
                    if cand < best_cost or (cand == best_cost and size > best_size):
                        best_cost, best_tok, best_size = cand, tid, size
            if best_tok < 0:
                best_cost = costs[(i + 1) & mask] - self._UNKNOWN_SCORE
            costs[i & mask] = best_cost
            if count_only:
                suffix = lengths[(i + best_size) & mask]
                # A surrogate in an *unselected* DP edge must not fail a
                # successful encode. Carry the invalid-path marker instead.
                if best_tok >= 0:
                    count = 1
                else:
                    point = ord(ch)
                    count = (1 if point < 0x80 else 2 if point < 0x800 else -1 if
                             0xD800 <= point <= 0xDFFF else 3 if point < 0x10000 else 4)
                lengths[i & mask] = -1 if suffix < 0 or count < 0 else count + suffix
            else:
                path[i] = best_tok

        if count_only:
            if lengths[0] < 0:
                # Recover the exact original failing character and exception.
                return len(self._dp_chunk(chunk))
            return lengths[0]
        out = []
        i = 0
        unk = self.special_ids["unk"]
        byte_id = self._byte_ids.get
        tokens = self.tokens
        while i < n:
            tid = path[i]
            if tid >= 0:
                out.append(tid)
                i += len(tokens[tid])
            else:
                out.extend(byte_id(b, unk) for b in chunk[i].encode("utf-8"))
                i += 1
        return out

    def _encode_chunk_dp(self, chunk: str) -> list[int]:
        if len(chunk) < 4096:
            return self._encode_small_chunk(chunk)
        return self._dp_chunk(chunk)

    def _encode_small_chunk(self, chunk: str) -> list[int]:
        n = len(chunk)
        if n == 0:
            return []
        dp_cost = [10**18] * (n + 1)
        lookup = self._pieces.get
        dp_tok = [-1] * n
        dp_len = [1] * n
        dp_cost[n] = 0

        for i in range(n - 1, -1, -1):
            ch = chunk[i]
            best_cost = 10**18
            best_tok = -1
            best_size = 1
            for size in self._lengths.get(ch, ()):
                end = i + size
                if end > n:
                    break
                match = lookup(ch if size == 1 else chunk[i:end])
                if match is not None:
                    tid, score = match
                    cand = dp_cost[end] - score
                    if cand < best_cost or (cand == best_cost and size > best_size):
                        best_cost = cand
                        best_tok = tid
                        best_size = size
            if best_tok < 0:
                best_cost = dp_cost[i + 1] - self._UNKNOWN_SCORE
            dp_cost[i] = best_cost
            dp_tok[i] = best_tok
            dp_len[i] = best_size

        out: list[int] = []
        i = 0
        while i < n:
            tid = dp_tok[i]
            nxt = i + dp_len[i]
            if tid >= 0:
                out.append(tid)
            else:
                for b in chunk[i:nxt].encode("utf-8"):
                    out.append(self._byte_ids.get(b, self.special_ids["unk"]))
            i = nxt
        return out

    PIECE_CACHE_MAX = 2048
    PIECE_CACHE_MAX_LEN = 128

    def clear_caches(self) -> None:
        with self._segment_lock:
            self._segment_cache.clear()

    def _cached_chunk(self, chunk):
        # Only independently segmented DP runs can be reused; never slice a
        # long unsegmented run or reuse partial DP state across boundaries.
        if len(chunk) > self.PIECE_CACHE_MAX_LEN or self.PIECE_CACHE_MAX <= 0:
            return self._encode_chunk_dp(chunk)
        with self._segment_lock:
            value = self._segment_cache.get(chunk)
            if value is not None:
                self._segment_cache.move_to_end(chunk)
                return value
        value = tuple(self._encode_chunk_dp(chunk))
        with self._segment_lock:
            old = self._segment_cache.get(chunk)
            if old is not None:
                return old
            while len(self._segment_cache) >= self.PIECE_CACHE_MAX:
                self._segment_cache.popitem(last=False)
            self._segment_cache[chunk] = value
        return value

    def _plain_chunks(self, text: str):
        # Split around consecutive spaces (>=2) and repeated chars (>=4)
        # exactly once for both count-only and ID-producing paths.
        def segments(seg):
            if len(seg) < 4:
                if seg:
                    yield seg
                return
            spos = 0
            for rm in self._REPEAT_RE.finditer(seg):
                if rm.start() > spos:
                    yield seg[spos:rm.start()]
                yield rm.group(0)
                spos = rm.end()
            if spos < len(seg):
                yield seg[spos:]
        pos = 0
        for m in self._SPACES_RE.finditer(text):
            if m.start() > pos:
                yield from segments(text[pos:m.start()])
            yield from segments(m.group(0))
            pos = m.end()
        if pos < len(text):
            yield from segments(text[pos:])

    def _encode_plain(self, text: str, ids=None) -> list[int]:
        if ids is None:
            ids = []
        for chunk in self._plain_chunks(text):
            ids.extend(self._cached_chunk(chunk))
        return ids

    def _count_plain(self, text: str) -> int:
        return sum(self._dp_chunk(chunk, count_only=True)
                   if len(chunk) >= 4096 else len(self._cached_chunk(chunk)) for chunk in self._plain_chunks(text))

    def encode_count(self, text: str, parse_special: bool = False, plain=()) -> int:
        pat = self._special_re if parse_special else self._always_re
        if not text or pat is None:
            return self._count_plain(text)
        total, pos = 0, 0
        spans = iter(sorted(plain or ()))
        span = next(spans, None)
        for m in pat.finditer(text):
            start = m.start()
            while span and span[1] <= start:
                span = next(spans, None)
            if span and span[0] <= start:
                continue
            if start > pos:
                total += self._count_plain(text[pos:start])
            total += 1
            pos = m.end()
        if pos < len(text):
            total += self._count_plain(text[pos:])
        return total

    def encode(self, text: str, parse_special: bool = False, plain=()) -> list[int]:
        return self._encode(text, parse_special, plain, None)

    def encode_marked(self, text: str, parse_special: bool = False, plain=()):
        marks = []
        return self._encode(text, parse_special, plain, marks), marks

    def _encode(self, text, parse_special, plain, marks):
        pat = self._special_re if parse_special else self._always_re
        if not text or pat is None:
            return self._encode_plain(text)
        out: list[int] = []
        pos = 0
        spans = iter(sorted(plain or ()))
        span = next(spans, None)
        for m in pat.finditer(text):
            start = m.start()
            while span and span[1] <= start:
                span = next(spans, None)
            if span and span[0] <= start:
                continue
            if start > pos:
                self._encode_plain(text[pos:start], out)
            out.append(self.special_tokens[m.group(0)])
            pos = m.end()
            if marks is not None:
                marks.append((pos, len(out)))
        if pos < len(text):
            self._encode_plain(text[pos:], out)
        return out

    def decode(self, ids: list[int], errors: str = "replace") -> str:
        raw = bytearray()
        for tid in ids:
            if 0 <= tid < self.vocab_size:
                raw.extend(self._token_bytes[tid])
        return raw.decode("utf-8", errors=errors)


if __name__ == "__main__":
    raise SystemExit(main())
