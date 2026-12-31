"""Minimal GGUF v3 header reader - no ggml, no gguf-py.

Written because the `gguf` PyPI package cannot open this artifact: its `GGMLQuantizationType`
enum has no member for type 42 (`Q2_0`), which is newer than the library. That is itself a P0.S6
finding - the format this engine is specialized for is ahead of the standard tooling.

This is the reference implementation for `src/artifact/` (architecture §15: "GGUF v3 reader (mmap,
no ggml dependency)"). It parses the header only; tensor data is never read.
"""
from __future__ import annotations
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import dataclasses
import io
import math
import os
import stat
import pathlib
import struct
from typing import Any, Callable

GGUF_MAGIC = 0x46554747  # "GGUF" little-endian

# ggml_type values. 42 = Q2_0, the GSQ-RCO routed-expert encoding, absent from gguf-py as of 0.19.
GGML_TYPES: dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 4: "Q4_2", 5: "Q4_3", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL",
    21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64",
    28: "F64", 29: "IQ1_M", 30: "BF16", 31: "Q4_0_4_4", 32: "Q4_0_4_8", 33: "Q4_0_8_8",
    34: "TQ1_0", 35: "TQ2_0", 36: "IQ4_NL_4_4", 37: "IQ4_NL_4_8", 38: "IQ4_NL_8_8",
    39: "MXFP4", 40: "NVFP4", 41: "Q1_0", 42: "Q2_0", 43: "F8_E4M3",
    # Agention's llama.cpp fork (agentionai/llama.cpp): the APR trellis expert types (128-value blocks)
    143: "PTQ1_0", 144: "TQ2_T", 145: "TQK6", 146: "TQK7",
    # pair-trellis family added for Gyro-L (agentionai llama.cpp release/gyro-l)
    147: "TQP5", 148: "TQP6", 149: "TQP7",
}

# GGUF metadata value type ids
GGUF_META = {
    0: ("u8", 1), 1: ("i8", 1), 2: ("u16", 2), 3: ("i16", 2), 4: ("u32", 4), 5: ("i32", 4),
    6: ("f32", 4), 7: ("bool", 1), 8: ("string", None), 9: ("array", None),
    10: ("u64", 8), 11: ("i64", 8), 12: ("f64", 8),
}

# ggml block geometry for the encodings this model uses: (block elements, bytes per block)
# This is what makes a per-tensor byte count checkable, and it is the contract the kernels share.
BLOCK_GEOMETRY: dict[str, tuple[int, int]] = {
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "F64": (1, 8), "F8_E4M3": (1, 1),
    # one value per block: the ISTA-DAS DeepSeek-V4.1 first shard carries the Engram's hash parameters as integer tensors
    "I8": (1, 1), "I16": (1, 2), "I32": (1, 4), "I64": (1, 8),
    "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24),
    "Q8_0": (32, 34), "Q8_1": (32, 36),
    "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144), "Q5_K": (256, 176),
    "Q6_K": (256, 210), "Q8_K": (256, 292),
    "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ3_XXS": (256, 98), "IQ1_S": (256, 50),
    "IQ4_NL": (32, 18), "IQ3_S": (256, 110), "IQ2_S": (256, 82), "IQ4_XS": (256, 136),
    "IQ1_M": (256, 56), "Q1_0": (128, 18), "Q2_0": (64, 18), "MXFP4": (32, 17), "NVFP4": (64, 36),
    "TQ1_0": (256, 54), "TQ2_0": (256, 66),
    # fp16 scale + trellis stream (32 steps x 8 / 6 / 7 bits); PTQ1_0: 26 B of trits + fp16 scale
    "TQ2_T": (128, 34), "TQK6": (128, 26), "TQK7": (128, 30), "PTQ1_0": (128, 28),
    # TQP5/6/7: fp16 scale + 8*K bytes of a 64-step x K-bit circular stream (K = 5/6/7)
    "TQP5": (128, 42), "TQP6": (128, 50), "TQP7": (128, 58),
}


# GGUF general.file_type is a *model label*, not the per-tensor ggml_type ID.
# The app derives its display labels from this table. Unknown labels never
# imply known tensor geometry or actual hardware support.
# Source: ggml-org/llama.cpp include/llama.h and gguf-py/gguf/constants.py.
GGUF_FILE_TYPE_LABELS: dict[int, str] = {
    0:"F32", 1:"F16", 2:"Q4_0", 3:"Q4_1", 7:"Q8_0", 8:"Q5_0", 9:"Q5_1",
    10:"Q2_K", 11:"Q3_K_S", 12:"Q3_K_M", 13:"Q3_K_L", 14:"Q4_K_S", 15:"Q4_K_M",
    16:"Q5_K_S", 17:"Q5_K_M", 18:"Q6_K", 19:"IQ2_XXS", 20:"IQ2_XS", 21:"Q2_K_S",
    22:"IQ3_XS", 23:"IQ3_XXS", 24:"IQ1_S", 25:"IQ4_NL", 26:"IQ3_S", 27:"IQ3_M",
    28:"IQ2_S", 29:"IQ2_M", 30:"IQ4_XS", 31:"IQ1_M", 32:"BF16", 36:"TQ1_0",
    37:"TQ2_0", 38:"MXFP4", 39:"NVFP4", 40:"Q1_0", 41:"Q2_0", 42:"F8_E4M3",
}


# Shared bounded structural inspection policy. These limits do not admit any
# native kernel or model architecture; keep a separate native capability gate.
GGUF_LIMITS = {
    "MAX_HEADER_BYTES": 256 * 1024 * 1024,
    "MAX_METADATA_KEYS": 100_000,
    "MAX_STRING_BYTES": 8 * 1024 * 1024,
    "MAX_ARRAY_ITEMS": 2_000_000,
    "MAX_TENSORS": 2_000_000,
    "MAX_TENSOR_DIMS": 8,
    "MAX_ALIGNMENT": 2**32 - 1,  # wire field is uint32; physical bounds guard tensor payloads
}
WIRE_GEOMETRY_BY_ID = {i:(name,*BLOCK_GEOMETRY[name]) for i,name in GGML_TYPES.items() if name in BLOCK_GEOMETRY}


def wire_layout(type_id: int):
    """Exact physical wire contract; the display name cannot override its ID."""
    return WIRE_GEOMETRY_BY_ID.get(type_id)


def open_regular(path):
    """A malformed local selection must not block on a FIFO/device."""
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("GGUF source must be a regular file")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


@dataclasses.dataclass
class TensorInfo:
    name: str
    shape: list[int]
    type_id: int
    type_name: str
    offset: int

    @property
    def elements(self) -> int:
        return math.prod(self.shape)

    def expected_bytes(self) -> int | None:
        layout = wire_layout(self.type_id)
        if layout is None:
            return None
        _, block_elems, block_bytes = layout
        if not self.shape or any(d <= 0 for d in self.shape) or self.shape[0] % block_elems:
            return None
        # First-axis divisibility implies total divisibility for positive dims.
        return self.elements // block_elems * block_bytes


_META_FMT = {"u8": "B", "i8": "b", "u16": "H", "i16": "h", "u32": "I", "i32": "i",
             "f32": "f", "bool": "?", "u64": "Q", "i64": "q", "f64": "d"}


class GGUFFile:
    def __init__(self, path: pathlib.Path | None = None, *, reader=None, size: int | None = None,
                 label: str = "source", keep_metadata: Callable[[str], bool] | None = None):
        """Load the tensor directory and, by default, all metadata.

        A projection checks the format and bounds of omitted metadata without
        decoding or allocating its values. Alignment is always retained.
        """
        if (reader is None) == (path is None):
            raise ValueError("provide a local GGUF path or a sequential reader, not both")
        self.path = pathlib.Path(path) if path is not None else None
        self._streaming = reader is not None
        self.metadata: dict[str, Any] = {}
        self.tensors: list[TensorInfo] = []
        self.version = 0
        self.alignment = 32
        if self._streaming:
            if type(size) is not int or size < 0:
                raise ValueError("a GGUF stream needs the nonnegative size of the whole source")
            self._size, self._pos = size, 0
            try:
                self._parse(reader, keep_metadata)
            except (ValueError, EOFError) as e:
                raise ValueError(f"{label}: {e}") from None
            self.data_start = self._data_start
            return
        try:
            with open_regular(self.path) as fh:
                opened = os.fstat(fh.fileno())
                self._size = opened.st_size
                self._source_stamp = self._stamp(opened)
                self._pos = 0
                self._parse(fh, keep_metadata)
                if (self._stamp(os.fstat(fh.fileno())) != self._source_stamp or
                        self._stamp(self.path.stat()) != self._source_stamp):
                    raise ValueError("GGUF changed while parsing its header")
        except (ValueError, EOFError) as e:
            raise ValueError(f"{self.path.name}: {e}") from None
        self.data_start = self._data_start

    @classmethod
    def metadata_prefix(cls, path: pathlib.Path, keys: set[str], budget: int) -> dict[str, Any]:
        """Best-effort identification only, never a substitute for validating the full GGUF."""
        if not keys or not 24 <= budget <= 65536:
            return {}
        try:
            with open_regular(pathlib.Path(path)) as source:
                prefix = source.read(budget)
            with io.BytesIO(prefix) as fh:
                reader = cls.__new__(cls)
                reader._size, reader._pos = len(prefix), 0
                magic, version, _, count = reader._unpack(fh, "<IIQQ")
                if magic != GGUF_MAGIC or version not in (2, 3) or count > GGUF_LIMITS["MAX_METADATA_KEYS"]:
                    return {}
                found: dict[str, Any] = {}
                for _ in range(count):
                    key = reader._str(fh)
                    if key in keys:
                        if key in found:
                            return {}
                        found[key] = GGUFFile._value(reader, fh)
                        if keys == found.keys():
                            return found
                    else:
                        GGUFFile._value(reader, fh, False)
        except (OSError, ValueError, EOFError):
            pass
        return {}

    # ------------------------------------------------------------------ internals
    def _read(self, fh, n: int) -> bytes:
        left = min(self._size, GGUF_LIMITS["MAX_HEADER_BYTES"]) - self._pos
        if n < 0 or n > left:
            raise ValueError(f"header ends early or exceeds bound: {n:,} bytes needed at offset {self._pos:,}, {left:,} left")
        raw = fh.read(n)
        if getattr(self, "_streaming", False) and 0 < len(raw) < n:
            # A sequential/ranged source can return partial chunks, unlike a regular file.
            buf = bytearray(raw)
            while len(buf) < n:
                part = fh.read(n - len(buf))
                if not part:
                    break
                buf.extend(part)
            raw = bytes(buf)
        self._pos += len(raw)
        if len(raw) != n:
            raise ValueError(f"header ends early at offset {self._pos:,}")
        return raw

    def _unpack(self, fh, fmt: str) -> tuple:
        return struct.unpack(fmt, self._read(fh, struct.calcsize(fmt)))

    def _count(self, fh, count: int, min_bytes: int, what: str) -> int:
        left = min(self._size, GGUF_LIMITS["MAX_HEADER_BYTES"]) - self._pos
        if count < 0 or count * min_bytes > left:
            raise ValueError(f"{count:,} {what} cannot fit in the {left:,} bytes left within the header bound")
        return count

    def _skip(self, fh, n: int) -> None:
        self._count(fh, n, 1, "bytes of omitted metadata")
        if getattr(self, "_streaming", False):
            while n:
                chunk = min(n, 65536)
                self._read(fh, chunk)
                n -= chunk
        elif n:
            fh.seek(n, os.SEEK_CUR)
            self._pos += n

    def _parse(self, fh, keep_metadata=None) -> None:
        (magic,) = self._unpack(fh, "<I")
        if magic != GGUF_MAGIC:
            raise ValueError(f"not a GGUF file (magic {magic:#x})")
        self.version, n_tensors, n_kv = self._unpack(fh, "<IQQ")
        if self.version not in (2,3):
            raise ValueError(f"GGUF v{self.version}, this reader handles v2/v3")
        if n_kv > GGUF_LIMITS["MAX_METADATA_KEYS"] or n_tensors > GGUF_LIMITS["MAX_TENSORS"]:
            raise ValueError("GGUF tensor or metadata count exceeds the inspection limit")
        seen_keys = set()
        for _ in range(self._count(fh, n_kv, 12, "metadata entries")):
            key = self._str(fh, limit=65535, errors="strict")
            if not key or key in seen_keys:
                raise ValueError("duplicate or empty GGUF metadata key")
            seen_keys.add(key)
            keep = keep_metadata is None or key == "general.alignment" or keep_metadata(key)
            if keep:
                # Retain the legacy _value(fh) override hook used by GGUF
                # rewriting tools to record metadata offsets.
                self.metadata[key] = self._value(fh)
            else:
                GGUFFile._value(self, fh, False)
        for _ in range(self._count(fh, n_tensors, 24, "tensors")):           # name length, n_dims, type, offset
            name = self._str(fh, limit=1024, errors="strict")
            (n_dims,) = self._unpack(fh, "<I")
            if not 1 <= n_dims <= GGUF_LIMITS["MAX_TENSOR_DIMS"]:
                raise ValueError("GGUF tensor dimension count is invalid")
            shape = list(self._unpack(fh, f"<{n_dims}Q"))
            type_id, offset = self._unpack(fh, "<IQ")
            self.tensors.append(TensorInfo(name, shape, type_id,
                                           GGML_TYPES.get(type_id, f"type{type_id}"), offset))
        align = self.metadata.get("general.alignment")
        if align is not None:
            if type(align) is not int or not 8 <= align <= GGUF_LIMITS["MAX_ALIGNMENT"] or align % 8:
                raise ValueError("general.alignment must be a positive uint32 multiple of 8")
            self.alignment = align
        pos = self._pos
        self._data_start = (pos + self.alignment - 1) // self.alignment * self.alignment

    def _str(self, fh, *, limit=None, errors="replace") -> str:
        (n,) = self._unpack(fh, "<Q")
        if n > (GGUF_LIMITS["MAX_STRING_BYTES"] if limit is None else limit):
            raise ValueError("GGUF string exceeds bounded inspection limit")
        return self._read(fh, n).decode("utf-8", errors)

    def _meta_type(self, t: int) -> tuple[str, int | None]:
        if t not in GGUF_META:
            raise ValueError(f"unknown metadata value type {t}")
        return GGUF_META[t]

    def _strings(self, fh, count, keep):
        # Every remaining string needs at least an eight-byte length. Reading
        # that much (capped at 64 KiB) never consumes the next field or tensor.
        values = [] if keep else None
        length = struct.Struct("<Q").unpack_from
        while count:
            block = self._read(fh, min(count * 8, 65536))
            pos = 0
            while pos < len(block):
                # A prefix or its body may straddle the block boundary.
                if pos + 8 > len(block):
                    block = block[pos:] + self._read(fh, pos + 8 - len(block))
                    pos = 0
                n = length(block, pos)[0]
                pos += 8
                end = pos + n
                rem = end - len(block)
                if rem > 0 and rem > self._size - self._pos:
                    raise EOFError(f"truncated GGUF string array element ({rem} bytes remaining)")
                if keep:
                    if n > GGUF_LIMITS["MAX_STRING_BYTES"]:
                        raise ValueError(f"GGUF string array element exceeds 8 MiB limit ({n} bytes)")
                    raw = block[pos:end]
                    if rem > 0:
                        raw += self._read(fh, rem)
                    values.append(raw.decode("utf-8", "replace"))
                elif rem > 0:
                    self._skip(fh, rem)
                pos = end
                count -= 1
        return values

    def _value(self, fh, keep=True):
        (t,) = self._unpack(fh, "<I")
        name, size = self._meta_type(t)
        if name == "string":
            if keep:
                return self._str(fh)
            (n,) = self._unpack(fh, "<Q")
            self._skip(fh, n)
            return None
        if name == "array":
            et, count = self._unpack(fh, "<IQ")
            ename, esize = self._meta_type(et)
            if count > GGUF_LIMITS["MAX_ARRAY_ITEMS"]:
                raise ValueError("GGUF metadata array exceeds the inspection limit")
            if ename == "array":
                raise ValueError("nested metadata arrays are not supported")
            if ename == "string":
                self._count(fh, count, 8, "array strings")
                return self._strings(fh, count, keep)
            self._count(fh, count, esize, "array elements")
            if keep:
                return list(self._unpack(fh, f"<{count}{_META_FMT[ename]}"))
            self._skip(fh, count * esize)
            return None
        if keep:
            return self._unpack(fh, f"<{_META_FMT[name]}")[0]
        self._skip(fh, size)
        return None

    @staticmethod
    def _stamp(s):
        return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)

    def current_size(self) -> int:
        """Bind the post-inspection pathname to the opened descriptor."""
        if self.path is None:
            raise ValueError("a GGUF stream is not a verified local file")
        s = self.path.stat()
        if self._stamp(s) != self._source_stamp:
            raise ValueError("GGUF changed after metadata inspection")
        return s.st_size

    def minimum_payload_extent(self) -> tuple[int, bool]:
        """Absolute minimum size and whether every tensor extent is known.

        Unknown wire types are header-recognizable, not validated encodings.
        Their starts still need one byte and must not overlap a known range.
        Metadata-only shards need no tensor alignment padding.
        """
        if not self.tensors:
            return min(self.data_start,self._size),True
        names=set()
        ordered=True
        previous_end=0
        max_end=0
        exact=True
        for t in self.tensors:
            if not t.name or t.name in names:
                raise ValueError("duplicate or empty GGUF tensor name")
            names.add(t.name)
            if not t.shape or any(d<=0 for d in t.shape) or t.offset % self.alignment:
                raise ValueError("GGUF tensor shape or offset is invalid")
            n=t.expected_bytes()
            if n is None:
                if wire_layout(t.type_id) is not None:
                    raise ValueError("GGUF quantized first-axis row is invalid")
                n=1
                exact=False
            if t.offset < previous_end:
                ordered=False
            previous_end=t.offset+n
            max_end=max(max_end,previous_end)
        # Ordered directories need no span list/sort. Reconstruct ranges only
        # for actual nonmonotonic/overlap cases; still reject all overlaps.
        if not ordered:
            ranges=sorted((t.offset,t.offset+(t.expected_bytes() or 1)) for t in self.tensors)
            if any(ranges[i+1][0] < ranges[i][1] for i in range(len(ranges)-1)):
                raise ValueError("GGUF tensor byte ranges overlap")
        return self.data_start+max_end,exact

    # ------------------------------------------------------------------ helpers
    def by_type(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for t in self.tensors:
            out[t.type_name] = out.get(t.type_name, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def find(self, needle: str) -> list[TensorInfo]:
        return [t for t in self.tensors if needle in t.name]
