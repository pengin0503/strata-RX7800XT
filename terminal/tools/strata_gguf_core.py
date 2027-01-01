"""tools/strata_gguf_core.py - the type tables and the value packing of Strata's GGUF writer.

Written from the GGUF file description (the public Hugging Face GGUF page) and phaseA-tests/hy4gguf/FORMAT-SPEC.md Part II (section 11 for the
ids, the block table of sections 2-17 for the sizes).  What is here:

  * GGMLQuantizationType   the tensor type ids a GGUF file's tensor directory holds
  * GGML_QUANT_SIZES       (elements per block, bytes per block) of every type that has a layout
  * GGUFValueType          the 13 metadata value types, with get_type(value) (the type a Python value is written as)
  * quant_shape_to_byte_shape / quant_shape_from_byte_shape   tensor shape <-> byte shape (only the last dimension changes)
  * pack_value             one metadata value as bytes (little endian), optionally with its leading uint32 type id
  * GGUFValueAdders        the writer's typed add_* methods, a mixin that expects self.add_key_value(key, val, vtype, sub_type=None)
"""
from __future__ import annotations

import struct
from collections.abc import Sequence
from enum import IntEnum
from typing import Any


# BEGIN GENERATED GGUF WIRE GEOMETRY
class GGMLQuantizationType(IntEnum):
    F32 = 0
    F16 = 1
    Q4_0 = 2
    Q4_1 = 3
    Q5_0 = 6
    Q5_1 = 7
    Q8_0 = 8
    Q8_1 = 9
    Q2_K = 10
    Q3_K = 11
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14
    Q8_K = 15
    IQ2_XXS = 16
    IQ2_XS = 17
    IQ3_XXS = 18
    IQ1_S = 19
    IQ4_NL = 20
    IQ3_S = 21
    IQ2_S = 22
    IQ4_XS = 23
    I8 = 24
    I16 = 25
    I32 = 26
    I64 = 27
    F64 = 28
    IQ1_M = 29
    BF16 = 30
    TQ1_0 = 34
    TQ2_0 = 35
    MXFP4 = 39
    NVFP4 = 40
    Q1_0 = 41
    Q2_0 = 42
    F8_E4M3 = 43
    PTQ1_0 = 143
    TQ2_T = 144
    TQK6 = 145
    TQK7 = 146
    TQP5 = 147
    TQP6 = 148
    TQP7 = 149


GGML_QUANT_SIZES: dict[GGMLQuantizationType, tuple[int, int]] = {
    GGMLQuantizationType.F32: (1, 4),
    GGMLQuantizationType.F16: (1, 2),
    GGMLQuantizationType.Q4_0: (32, 18),
    GGMLQuantizationType.Q4_1: (32, 20),
    GGMLQuantizationType.Q5_0: (32, 22),
    GGMLQuantizationType.Q5_1: (32, 24),
    GGMLQuantizationType.Q8_0: (32, 34),
    GGMLQuantizationType.Q8_1: (32, 36),
    GGMLQuantizationType.Q2_K: (256, 84),
    GGMLQuantizationType.Q3_K: (256, 110),
    GGMLQuantizationType.Q4_K: (256, 144),
    GGMLQuantizationType.Q5_K: (256, 176),
    GGMLQuantizationType.Q6_K: (256, 210),
    GGMLQuantizationType.Q8_K: (256, 292),
    GGMLQuantizationType.IQ2_XXS: (256, 66),
    GGMLQuantizationType.IQ2_XS: (256, 74),
    GGMLQuantizationType.IQ3_XXS: (256, 98),
    GGMLQuantizationType.IQ1_S: (256, 50),
    GGMLQuantizationType.IQ4_NL: (32, 18),
    GGMLQuantizationType.IQ3_S: (256, 110),
    GGMLQuantizationType.IQ2_S: (256, 82),
    GGMLQuantizationType.IQ4_XS: (256, 136),
    GGMLQuantizationType.I8: (1, 1),
    GGMLQuantizationType.I16: (1, 2),
    GGMLQuantizationType.I32: (1, 4),
    GGMLQuantizationType.I64: (1, 8),
    GGMLQuantizationType.F64: (1, 8),
    GGMLQuantizationType.IQ1_M: (256, 56),
    GGMLQuantizationType.BF16: (1, 2),
    GGMLQuantizationType.TQ1_0: (256, 54),
    GGMLQuantizationType.TQ2_0: (256, 66),
    GGMLQuantizationType.MXFP4: (32, 17),
    GGMLQuantizationType.NVFP4: (64, 36),
    GGMLQuantizationType.Q1_0: (128, 18),
    GGMLQuantizationType.Q2_0: (64, 18),
    GGMLQuantizationType.F8_E4M3: (1, 1),
    GGMLQuantizationType.PTQ1_0: (128, 28),
    GGMLQuantizationType.TQ2_T: (128, 34),
    GGMLQuantizationType.TQK6: (128, 26),
    GGMLQuantizationType.TQK7: (128, 30),
    GGMLQuantizationType.TQP5: (128, 42),
    GGMLQuantizationType.TQP6: (128, 50),
    GGMLQuantizationType.TQP7: (128, 58),
}
# END GENERATED GGUF WIRE GEOMETRY


class GGUFValueType(IntEnum):
    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12

    @staticmethod
    def get_type(val: Any) -> "GGUFValueType":
        """the metadata type a Python value is written as: str / bytes / bytearray STRING, list ARRAY, float FLOAT32, bool BOOL (tested after float
        and before int: a bool is an int), int INT32"""
        if isinstance(val, (str, bytes, bytearray)):
            return GGUFValueType.STRING
        if isinstance(val, list):
            return GGUFValueType.ARRAY
        if isinstance(val, float):
            return GGUFValueType.FLOAT32
        if isinstance(val, bool):
            return GGUFValueType.BOOL
        if isinstance(val, int):
            return GGUFValueType.INT32
        raise ValueError(f"Unknown type: {type(val)}")


def quant_shape_to_byte_shape(shape: Sequence[int], quant_type: GGMLQuantizationType) -> tuple[int, ...]:
    """the shape of the bytes of a tensor of `shape` stored as `quant_type`: only the last dimension changes, n -> n / elements * bytes"""
    elems, nbytes = GGML_QUANT_SIZES[quant_type]
    if shape[-1] % elems != 0:
        raise ValueError(f"Quantized tensor row size ({shape[-1]}) is not a multiple of {quant_type.name} block size ({elems})")
    return (*shape[:-1], shape[-1] // elems * nbytes)


def quant_shape_from_byte_shape(shape: Sequence[int], quant_type: GGMLQuantizationType) -> tuple[int, ...]:
    """the inverse: a byte shape back to the tensor shape, n bytes -> n / bytes_per_block * elements_per_block"""
    elems, nbytes = GGML_QUANT_SIZES[quant_type]
    if shape[-1] % nbytes != 0:
        raise ValueError(f"Quantized tensor bytes per row ({shape[-1]}) is not a multiple of {quant_type.name} type size ({nbytes})")
    return (*shape[:-1], shape[-1] // nbytes * elems)


#: struct format character of every fixed-size scalar type
_SCALAR = {
    GGUFValueType.UINT8: "B",
    GGUFValueType.INT8: "b",
    GGUFValueType.UINT16: "H",
    GGUFValueType.INT16: "h",
    GGUFValueType.UINT32: "I",
    GGUFValueType.INT32: "i",
    GGUFValueType.FLOAT32: "f",
    GGUFValueType.UINT64: "Q",
    GGUFValueType.INT64: "q",
    GGUFValueType.FLOAT64: "d",
    GGUFValueType.BOOL: "?",
}


def pack_value(val: Any, vtype: GGUFValueType, add_vtype: bool, sub_type: GGUFValueType | None = None) -> bytes:
    """One metadata value as little-endian bytes.  With add_vtype the uint32 type id comes first.  Strings are a uint64 byte count and the UTF-8
    bytes (a str is encoded, bytes are taken as they are).  An array is the uint32 element type, the uint64 count and the elements (without type
    ids); the element type is sub_type when given, UINT8 for a bytes value, else the type of the first item, and then every item must have it."""
    out = bytearray()
    if add_vtype:
        out += struct.pack("<I", int(vtype))
    if vtype in _SCALAR:
        out += struct.pack("<" + _SCALAR[vtype], val)
    elif vtype == GGUFValueType.STRING:
        raw = val.encode("utf-8") if isinstance(val, str) else val
        out += struct.pack("<Q", len(raw))
        out += raw
    elif vtype == GGUFValueType.ARRAY:
        if not isinstance(val, Sequence):
            raise ValueError("Invalid GGUF metadata array, expecting sequence")
        if len(val) == 0:
            raise ValueError("Invalid GGUF metadata array. Empty array")
        if sub_type is not None:
            elem_type = sub_type
        elif isinstance(val, bytes):
            elem_type = GGUFValueType.UINT8
        else:
            elem_type = GGUFValueType.get_type(val[0])
            if not all(GGUFValueType.get_type(item) is elem_type for item in val[1:]):
                raise ValueError("All items in a GGUF array should be of the same type")
        out += struct.pack("<I", int(elem_type))
        out += struct.pack("<Q", len(val))
        code = _SCALAR.get(elem_type)
        if elem_type == GGUFValueType.UINT8 and isinstance(val, (bytes, bytearray)):
            out += val
        elif code is not None and elem_type != GGUFValueType.BOOL:
            out += struct.pack("<%d%s" % (len(val), code), *val)     # numeric: one pack call, the bytes of one pack per item
        else:
            for item in val:
                out += pack_value(item, elem_type, False)
    else:
        raise ValueError("Invalid GGUF metadata value type or value")
    return bytes(out)


class GGUFValueAdders:
    """The writer's typed add_* methods.  A class using it provides add_key_value(key, val, vtype, sub_type=None)."""

    def add_uint8(self, key: str, val: int) -> None:
        self.add_key_value(key, val, GGUFValueType.UINT8)

    def add_int8(self, key: str, val: int) -> None:
        self.add_key_value(key, val, GGUFValueType.INT8)

    def add_uint16(self, key: str, val: int) -> None:
        self.add_key_value(key, val, GGUFValueType.UINT16)

    def add_int16(self, key: str, val: int) -> None:
        self.add_key_value(key, val, GGUFValueType.INT16)

    def add_uint32(self, key: str, val: int) -> None:
        self.add_key_value(key, val, GGUFValueType.UINT32)

    def add_int32(self, key: str, val: int) -> None:
        self.add_key_value(key, val, GGUFValueType.INT32)

    def add_float32(self, key: str, val: float) -> None:
        self.add_key_value(key, val, GGUFValueType.FLOAT32)

    def add_uint64(self, key: str, val: int) -> None:
        self.add_key_value(key, val, GGUFValueType.UINT64)

    def add_int64(self, key: str, val: int) -> None:
        self.add_key_value(key, val, GGUFValueType.INT64)

    def add_float64(self, key: str, val: float) -> None:
        self.add_key_value(key, val, GGUFValueType.FLOAT64)

    def add_bool(self, key: str, val: bool) -> None:
        self.add_key_value(key, val, GGUFValueType.BOOL)

    def add_string(self, key: str, val: str) -> None:
        if not val:     # an empty string is not written
            return
        self.add_key_value(key, val, GGUFValueType.STRING)

    def add_array(self, key: str, val: Sequence[Any]) -> None:
        if len(val) == 0:   # an empty sequence is not written
            return
        self.add_key_value(key, val, GGUFValueType.ARRAY)
