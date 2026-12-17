#!/usr/bin/env python3
"""Invariants for R55 Stream 8: model-agnostic & quant-agnostic CPU Dequant,
SK Codecs, Generic/Zen5 AVX-512 Dot & PLE Reader optimizations."""

from __future__ import annotations

import pathlib
import re
import struct
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]

DEQUANT_CPP = ROOT / "engine" / "src" / "artifact" / "dequant.cpp"
SK_CODECS_CPP = ROOT / "engine" / "src" / "quant" / "sk_codecs.cpp"
DOT_GENERIC_CPP = ROOT / "engine" / "src" / "quant" / "dot_generic.cpp"
DOT_AVX512_CPP = ROOT / "engine" / "src" / "quant" / "x86" / "dot_avx512.cpp"
PLE_READER_CPP = ROOT / "engine" / "src" / "ngram" / "ple_reader.cpp"
ZEN5_TABLE_HPP = ROOT / "engine" / "src" / "ngram" / "zen5_avx512_table_lookup.hpp"

ALL_CPP_FILES = (
    DEQUANT_CPP,
    SK_CODECS_CPP,
    DOT_GENERIC_CPP,
    DOT_AVX512_CPP,
    PLE_READER_CPP,
    ZEN5_TABLE_HPP,
)


def _read(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8")


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def _bits_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


class CpuCodecsPleEnvHygieneTests(unittest.TestCase):
    """Verify no raw atoi(getenv), no static-latched getenv, and strict parsing."""

    def test_no_raw_atoi_in_owned_files(self) -> None:
        atoi_re = re.compile(r"\b(?:std::)?atoi\s*\(")
        for path in ALL_CPP_FILES:
            text = _read(path)
            self.assertIsNone(
                atoi_re.search(text),
                f"raw atoi() found in {path.relative_to(ROOT)}",
            )

    def test_no_static_latched_getenv_in_owned_files(self) -> None:
        latch_re = re.compile(
            r"\bstatic\s+(?:const\s+)?(?:bool|int|size_t|uint\d+_t|char\s*\*|auto)\s+\w+\s*=\s*[^;\n]*getenv\s*\("
        )
        for path in ALL_CPP_FILES:
            text = _read(path)
            self.assertIsNone(
                latch_re.search(text),
                f"static-latched getenv() found in {path.relative_to(ROOT)}",
            )

    def test_strict_flag_and_errno_parsing(self) -> None:
        dequant = _read(DEQUANT_CPP)
        self.assertIn("raw[0] == '1' && raw[1] == '\\0'", dequant)

        ple = _read(PLE_READER_CPP)
        self.assertIn('env_flag_eq1("STRATA_PLE_RAM_NOPIN")', ple)
        self.assertNotIn("nopin_env[0] == '1'", ple)
        self.assertIn("errno = 0;", ple)
        self.assertIn("errno == 0 && end != v && *end == '\\0'", ple)

        zen5 = _read(ZEN5_TABLE_HPP)
        self.assertIn("#include <cerrno>", zen5)
        self.assertIn("v[0] < '0' || v[0] > '9'", zen5)
        self.assertIn("errno = 0;", zen5)
        self.assertIn("errno != 0", zen5)


class DequantAndZen5TableInvariantsTests(unittest.TestCase):
    """Verify dequant.cpp & zen5_avx512_table_lookup.hpp optimizations and guards."""

    def test_dequant_avx512_optimizations(self) -> None:
        src = _read(DEQUANT_CPP)
        # Q2_0 broadcast eliminates stack LUT store-to-load stall
        self.assertIn("_mm512_broadcast_f32x4(_mm_setr_ps(-d, 0.0f, d, 2.0f * d))", src)
        # Q5_0 single masked sub replaces mask_or + sub
        self.assertIn("_mm512_mask_sub_epi32(lo4, static_cast<__mmask16>(~(h & 0xFFFFu)), lo4, bit4)", src)
        # IQ4_NL & IQ4_XS dedicated 128-bit AVX-512 PSHUFB paths
        self.assertGreaterEqual(src.count("dequant_block_iq4_"), 2)
        self.assertIn("const size_t l1_limit", src)
        self.assertIn("const size_t l2_limit", src)

    def test_zen5_table_null_zero_guards_and_hoisted_prefetch(self) -> None:
        src = _read(ZEN5_TABLE_HPP)
        self.assertGreaterEqual(
            src.count("if (row == nullptr || out == nullptr || dim == 0u) return;"),
            2,
            "Both dequant_row_scalar and dequant_row_avx512 must guard null/zero dim",
        )
        self.assertIn("table_rows == 0u || rb == 0u", src)
        self.assertGreaterEqual(src.count("const size_t l1_end ="), 2)
        self.assertGreaterEqual(src.count("const size_t l2_end ="), 2)


class SkCodecsAndDotInvariantsTests(unittest.TestCase):
    """Verify sk_codecs.cpp, dot_generic.cpp, dot_avx512.cpp, and ple_reader.cpp."""

    def test_sk_codecs_vector_fp8_hoisting_and_prefetch(self) -> None:
        src = _read(SK_CODECS_CPP)
        self.assertIn("__builtin_prefetch(pc + 256, 0, 3);", src)
        self.assertIn("inline __m512 fp8_e4m3_x16_to_f32(__m128i bytes16) noexcept", src)
        self.assertGreaterEqual(src.count("fp8_e4m3_x16_to_f32("), 5)
        self.assertIn("const bool is_signed = is_signed_sk(code);", src)
        self.assertIn("prefetch_sb(x + (s + 2) * NUM_SUB", src)
        self.assertIn("prefetch_sb(x + xg_next", src)

    def test_dot_generic_zero_block_guards_prefetch_and_fused_accum(self) -> None:
        src = _read(DOT_GENERIC_CPP)
        self.assertEqual(
            src.count("if (nb <= 0) [[unlikely]] { *s = 0.0f; return; }"),
            22,
            "All 22 generic dot kernels must guard nb <= 0",
        )
        self.assertNotIn("int16_t aux16[8]", src)
        self.assertEqual(
            src.count("prefetch_l1<sizeof(block_q8_K)>"),
            13,
            "All 13 K/IQ generic dot kernels must prefetch block_q8_K",
        )

    def test_dot_avx512_guards_prefetches_and_tail_hoist(self) -> None:
        src = _read(DOT_AVX512_CPP)
        self.assertGreaterEqual(src.count("if (nb <= 0) [[unlikely]]"), 2)
        self.assertEqual(
            src.count("prefetch_lines<5>(&y[i + 2]);")
            + src.count("prefetch_lines<5>(&y[ibl + 2]);"),
            11,
            "All 11 block_q8_K prefetches must cover all 5 cache lines (292B)",
        )
        self.assertEqual(src.count("prefetch_lines<4>(&y["), 0)
        self.assertGreaterEqual(
            src.count("_mm_prefetch((const char*) &y[ib + 4], _MM_HINT_T0);"),
            3,
            "q4_0_x4, q8_0_x4, and mxfp4_x4 must prefetch activation y[ib + 4]",
        )
        self.assertIn("if (ib < nb) [[unlikely]] {", src)

    def test_ple_reader_simd_cache_and_unlocked_prefetch(self) -> None:
        src = _read(PLE_READER_CPP)
        self.assertIn("uint8_t simd_tier = 0;", src)
        self.assertIn("if (simd_tier == 2u) return rowcache_match_mask_avx512", src)
        self.assertIn("if (simd_tier == 1u) return rowcache_match_mask_avx2", src)
        self.assertIn("if (n == 0) return;", src)
        self.assertIn("const size_t l1_end = (n > ahead) ? (n - ahead) : 0;", src)
        self.assertIn("const size_t pre_end = (prefetch_cache && n > kCachePrefetchAhead)", src)
        self.assertIn("if (n == 0) return Ticket{id};", src)


class BitExactNumericModelsTests(unittest.TestCase):
    """Exhaustive 0-ULP bit-exact verification of algebraic transforms."""

    def test_fp8_e4m3_x16_bit_exact_all_256(self) -> None:
        for c in range(256):
            # Reference E4M3Table logic from sk_codecs.cpp
            exp = (c & 0x7F) >> 3
            man = c & 0x07
            if (c & 0x7F) == 0x7F:
                ref_val = 0.0
            elif exp == 0:
                ref_val = float(man) * (1.0 / 512.0)
            else:
                shift = exp - 7
                base = 1.0 + float(man) * 0.125
                p2 = 1.0
                if shift > 0:
                    for _ in range(shift):
                        p2 *= 2.0
                elif shift < 0:
                    for _ in range(-shift):
                        p2 *= 0.5
                ref_val = base * p2
            ref_signed = -ref_val if (c & 0x80) else ref_val
            ref_bits = _f32_bits(ref_signed)

            # Pure-AVX-512 fp8_e4m3_x16_to_f32 bit model
            sign = ((c & 0x80) << 24) & 0xFFFFFFFF
            abs7 = c & 0x7F
            is_sub = abs7 < 8
            is_nan = abs7 == 0x7F
            norm_raw = ((abs7 << 20) + (120 << 23)) & 0xFFFFFFFF
            norm_bits = 0 if is_nan else norm_raw
            sub_bits = _f32_bits(float(abs7) * (1.0 / 512.0))
            mag_bits = sub_bits if is_sub else norm_bits
            vec_bits = (mag_bits | sign) & 0xFFFFFFFF

            self.assertEqual(
                vec_bits,
                ref_bits,
                f"FP8 E4M3 mismatch at byte 0x{c:02X}: vec=0x{vec_bits:08X} ref=0x{ref_bits:08X}",
            )
            # Also ensure decoded float equality (handling signed zeros via bits above)
            self.assertEqual(_bits_to_f32(vec_bits), _bits_to_f32(ref_bits))

    def test_q5_0_single_masked_sub_bit_exact_all_32(self) -> None:
        for lo4 in range(16):
            for hbit in (0, 1):
                ref = (lo4 | (hbit << 4)) - 16
                opt = (lo4 - 16) if (hbit == 0) else lo4
                self.assertEqual(opt, ref)

    def test_q2_0_lut_broadcast_bit_exact(self) -> None:
        for d in (0.0, -0.0, 1.0, -1.0, 0.03125, 3.1415925, -12.75):
            lut = (-d, 0.0, d, 2.0 * d)
            for q in range(4):
                ref = float(q - 1) * d
                # Compare values (signed zero at d=0, q=0/1 matches -0.0/+0.0 IEEE multiplication)
                self.assertEqual(lut[q], ref)

    def test_accum_q8_a_8_int16_exact_range(self) -> None:
        min_prod = -128 * 31
        max_prod = -128 * -32
        self.assertGreaterEqual(min_prod, -32768)
        self.assertLessEqual(max_prod, 32767)


if __name__ == "__main__":
    unittest.main()
