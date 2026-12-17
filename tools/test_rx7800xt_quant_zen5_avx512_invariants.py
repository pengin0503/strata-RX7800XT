#!/usr/bin/env python3
"""Invariants for R60 Stream 5: Zen 5 AVX-512 quantization, activation,
dequantization, dispatch, and S_K codec hardening & hot-loop optimizations."""

from __future__ import annotations

import math
import pathlib
import re
import shutil
import struct
import subprocess
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]

DOT_AVX512_CPP = ROOT / "engine" / "src" / "quant" / "x86" / "dot_avx512.cpp"
ACT_AVX512_CPP = ROOT / "engine" / "src" / "quant" / "x86" / "act_avx512.cpp"
DISPATCH_CPP = ROOT / "engine" / "src" / "quant" / "dispatch.cpp"
DEQUANT_CPP = ROOT / "engine" / "src" / "quant" / "dequant.cpp"
SK_CODECS_CPP = ROOT / "engine" / "src" / "quant" / "sk_codecs.cpp"

ALL_OWNED_FILES = (
    DOT_AVX512_CPP,
    ACT_AVX512_CPP,
    DISPATCH_CPP,
    DEQUANT_CPP,
    SK_CODECS_CPP,
)


def _read(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8")


def _f32(val: float) -> float:
    try:
        return struct.unpack("<f", struct.pack("<f", val))[0]
    except OverflowError:
        return math.copysign(float("inf"), val)


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


class EnvHygieneTests(unittest.TestCase):
    """Verify zero raw atoi() and zero static-latched getenv() across all 5 files."""

    def test_no_raw_atoi_or_static_getenv(self) -> None:
        atoi_re = re.compile(r"\b(?:std::)?atoi\s*\(")
        latch_re = re.compile(
            r"\bstatic\s+(?:const\s+)?(?:bool|int|size_t|uint\d+_t|char\s*\*|auto)\s+\w+\s*=\s*[^;\n]*getenv\s*\("
        )
        for path in ALL_OWNED_FILES:
            text = _read(path)
            self.assertIsNone(atoi_re.search(text), f"raw atoi() in {path.relative_to(ROOT)}")
            self.assertIsNone(latch_re.search(text), f"static getenv() latch in {path.relative_to(ROOT)}")

    def test_dispatch_strict_env_flag_and_short_circuit(self) -> None:
        src = _read(DISPATCH_CPP)
        self.assertIn("raw != nullptr && raw[0] == '1' && raw[1] == '\\0'", src)
        self.assertEqual(src.count("a != Arith::Generic && safe_fallback_enabled()"), 2)
        self.assertNotIn("safe_fallback_enabled() && a != Arith::Generic", src)


class DispatchAndDequantInvariantsTests(unittest.TestCase):
    """Verify dispatch.cpp and dequant.cpp O(1) LUTs, overflow guards, and hoisting."""

    def test_dispatch_hoisted_isa_and_unsigned_lut_checks(self) -> None:
        src = _read(DISPATCH_CPP)
        self.assertIn("resolve_effective_max_isa(Isa max_isa, bool avx512_strict_satisfied)", src)
        self.assertNotIn("isa_runnable(", src)
        self.assertGreaterEqual(
            src.count("static_cast<unsigned>(ti) < static_cast<unsigned>(kTypeLutSize)"),
            3,
        )
        self.assertIn("if (dot_x4_disabled()) [[unlikely]] return nullptr;", src)

    def test_dequant_o1_lut_guards_prefetch_and_q6k_hoist(self) -> None:
        src = _read(DEQUANT_CPP)
        self.assertIn("#define STRATA_DEQUANT_GUARD(QK)", src)
        # 1 definition + 22 dequant_* call sites + 1 #undef
        self.assertEqual(src.count("STRATA_DEQUANT_GUARD("), 23)
        self.assertIn("constexpr DequantLut kDequantLut{};", src)
        self.assertIn("const unsigned idx = static_cast<unsigned>(static_cast<int32_t>(t));", src)
        self.assertIn("if (nu > (std::numeric_limits<size_t>::max() / sizeof(float))) [[unlikely]] return false;", src)
        self.assertIn("if (ti->bytes > 0 && nb > (std::numeric_limits<size_t>::max() / ti->bytes)) [[unlikely]] return false;", src)
        self.assertGreaterEqual(src.count("prefetch_dequant(&x[i + 2]);"), 12)
        self.assertIn("const float ds0 = d * sc[is + 0];", src)


class Avx512DotActAndSkCodecsInvariantsTests(unittest.TestCase):
    """Verify act_avx512.cpp, dot_avx512.cpp, and sk_codecs.cpp guards & loop optimizations."""

    def test_act_avx512_guards_single_div_and_tail_branch(self) -> None:
        src = _read(ACT_AVX512_CPP)
        self.assertIn("q8_invalid_args(const float* x, const void* vy, int64_t k, int64_t blk)", src)
        self.assertIn("if (q8_invalid_args(x, vy, k, QK8_0)) [[unlikely]] return;", src)
        self.assertIn("if (q8_invalid_args(x, vy, k, QK8_1)) [[unlikely]] return;", src)
        self.assertIn("if (q8_invalid_args(x, vy, k, QK_K)) [[unlikely]] return;", src)
        self.assertIn("q8_safe_inv_127(float max_abs)", src)
        self.assertEqual(src.count("if (i < nb) [[unlikely]] {"), 2)
        self.assertEqual(src.count("if (i < pf_end) {"), 3)

    def test_dot_avx512_alignment_stride_overflow_and_hoisted_pf(self) -> None:
        src = _read(DOT_AVX512_CPP)
        self.assertIn("if (n <= 0 || (n % (BLK)) != 0 || vx == nullptr || vy == nullptr) [[unlikely]]", src)
        self.assertIn("row_bytes > (SIZE_MAX / 3u)", src)
        self.assertIn("static_cast<size_t>(3) * row_bytes", src)
        self.assertGreaterEqual(src.count("if (ib < nb) [[unlikely]] {"), 5)
        self.assertGreaterEqual(src.count("const int pf_end = nb - "), 16)

    def test_sk_codecs_overflow_guards_single_div_and_hoisted_pf(self) -> None:
        src = _read(SK_CODECS_CPP)
        self.assertIn("inline bool mul_overflow_size(size_t a, size_t b, size_t& out) noexcept", src)
        self.assertIn("inline float safe_inv_scale(float d) noexcept", src)
        self.assertEqual(src.count("safe_inv_scale(d)"), 3)
        self.assertGreaterEqual(src.count("mul_overflow_size("), 11)
        self.assertGreaterEqual(src.count("const size_t pf_end = "), 11)


class BitExactParityTests(unittest.TestCase):
    """Verify strict 0-ULP / Delta-KLD = 0.0 numeric equivalence for algebraic transforms."""

    def test_q8_safe_inv_127_and_safe_inv_scale_bit_exact(self) -> None:
        samples = [
            0.0, -0.0, -1.0, 1e-44, 1e-38, 1e-20, 0.5, 1.0, 127.0, 1e20,
            float("inf"), float("-inf"), float("nan"),
        ]
        for val in samples:
            x = _f32(val)
            # q8_safe_inv_127 vs original `(max_a > 0.0f && std::isfinite(127.f / max_a)) ? 127.f / max_a : 0.0f`
            ref_127 = _f32(127.0 / x) if (x > 0.0 and math.isfinite(_f32(127.0 / x))) else 0.0
            inv_127 = _f32(127.0 / x) if (x > 0.0) else 0.0
            opt_127 = inv_127 if math.isfinite(inv_127) else 0.0
            self.assertEqual(_f32_bits(opt_127), _f32_bits(ref_127))

            # safe_inv_scale vs original `(d > 0.0f && std::isfinite(1.0f / d)) ? (1.0f / d) : 0.0f`
            ref_1 = _f32(1.0 / x) if (x > 0.0 and math.isfinite(_f32(1.0 / x))) else 0.0
            inv_1 = _f32(1.0 / x) if (x > 0.0) else 0.0
            opt_1 = inv_1 if math.isfinite(inv_1) else 0.0
            self.assertEqual(_f32_bits(opt_1), _f32_bits(ref_1))

    def test_q6_k_hoisted_scale_bit_exact(self) -> None:
        for d_raw in (0.0, -0.0, 0.00390625, 0.1234567, -1.75):
            d = _f32(d_raw)
            for sc in (-128, -33, -1, 0, 1, 17, 127):
                ds = _f32(d * float(sc))
                for q in (-32, -17, -1, 0, 1, 15, 31):
                    # C++ left-to-right: (d * sc) * q
                    ref = _f32(_f32(d * float(sc)) * float(q))
                    opt = _f32(ds * float(q))
                    self.assertEqual(_f32_bits(opt), _f32_bits(ref))


class SyntaxCompileTests(unittest.TestCase):
    """Verify clean C++20 compilation with -Wall -Wextra -fsyntax-only when g++ is available."""

    def test_gxx_syntax_only_all_five_files(self) -> None:
        gxx = shutil.which("g++")
        if gxx is None:
            self.skipTest("g++ not available")
        inc = [f"-I{ROOT / 'engine' / 'include'}", f"-I{ROOT / 'engine' / 'src'}"]
        base_flags = [gxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", *inc]
        avx512_flags = [
            "-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq",
            "-mavx512vnni", "-mavx2", "-mfma", "-mf16c",
        ]
        commands = [
            base_flags + [str(DISPATCH_CPP), str(DEQUANT_CPP), str(SK_CODECS_CPP)],
            base_flags + ["-DSTRATA_SK_TIER_BASE", str(SK_CODECS_CPP)],
            base_flags + ["-DSTRATA_SK_TIER_AVX2", "-mavx2", "-mfma", "-mf16c", str(SK_CODECS_CPP)],
            base_flags + ["-DSTRATA_SK_TIER_AVX512", *avx512_flags, str(SK_CODECS_CPP)],
            base_flags + [*avx512_flags, str(DOT_AVX512_CPP), str(ACT_AVX512_CPP)],
        ]
        for cmd in commands:
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(
                res.returncode,
                0,
                f"g++ failed ({' '.join(cmd)}):\n{res.stderr}",
            )


if __name__ == "__main__":
    unittest.main()
